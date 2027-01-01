defmodule Beaver.MLIR.Target.LLVMIR do
  @moduledoc "MLIR export, native AOT compilation, concurrent cached units and atomic shared-library linking."
  alias Beaver.{Composer, MLIR, Native, Slang, Walker}
  alias MLIR.{CAPI, Context, Diagnostic, Module, Operation}
  import Bitwise

  @compile_keys ~w(triple cpu features opt_level ir_opt_level machine_opt_level pass_pipeline inliner_threshold merge_functions call_graph_profile slp_vectorization loop_vectorization pic format)a
  @native_metrics %{translate_ns: 0, opt_ns: 0, codegen_ns: 0}
  @unit_metrics Map.merge(@native_metrics, %{emit_ns: 0, lower_ns: 0})
  @spec translate(Module.t()) :: {:ok, binary()} | {:error, MLIR.diagnostics()}
  def translate(%Module{} = module) do
    Context.register_translations(MLIR.context(module))

    case CAPI.beaver_raw_translate_module_to_llvm_ir(Operation.from_module(module).ref) |> Native.check!() do
      {ir, _} when is_binary(ir) -> {:ok, ir}
      {:error, diagnostics} -> {:error, diagnostics}
    end
  end

  @spec translate!(Module.t()) :: binary()
  def translate!(module) do
    case translate(module) do
      {:ok, ir} -> ir
      {:error, ds} -> raise ArgumentError, Diagnostic.format(ds, "failed to translate module to LLVM IR")
    end
  end

  @doc "Returns the LLVM host triple, CPU name and feature string."
  @spec host_target() :: %{triple: binary(), cpu: binary(), features: binary()}
  def host_target do
    {triple, cpu, features} = CAPI.beaver_raw_llvm_host_target()
    %{triple: triple, cpu: cpu, features: features}
  end

  @doc "Returns the normalized host platform, e.g. `aarch64-macos`."
  @spec host_platform() :: String.t()
  def host_platform do
    triple = host_target().triple
    parts = String.split(triple, "-")
    arch = hd(parts)
    arch = %{"arm64" => "aarch64", "amd64" => "x86_64"}[arch] || arch

    os =
      Enum.find_value(
        [{"macos", ~w(darwin macosx)}, {"linux", ["linux"]}, {"windows", ~w(windows msvc)}, {"freebsd", ["freebsd"]}],
        fn {os, names} -> if String.contains?(triple, names), do: os end
      ) || Enum.at(parts, 2) || "unknown"

    "#{arch}-#{os}"
  end

  @doc "Returns `.dylib`, `.dll` or `.so` for the host OS."
  @spec shared_library_extension() :: String.t()
  def shared_library_extension do
    case :os.type() do
      {:unix, :darwin} -> ".dylib"
      {:win32, _} -> ".dll"
      _ -> ".so"
    end
  end

  @doc "Returns a deterministic descriptor of target, optimization, PIC and output-format settings."
  @spec target_descriptor(keyword()) :: String.t()
  def target_descriptor(opts \\ []) do
    host = host_target()

    target =
      for k <- ~w(triple cpu features)a do
        v = Keyword.get(opts, k, "")
        "#{k}=#{if v == "", do: host[k], else: v}\n"
      end

    extra = opt_descriptor(opts)

    IO.iodata_to_binary(
      target ++
        [
          "#{extra}pic=#{Keyword.get(opts, :pic, true)}\nformat=#{Keyword.get(opts, :format, :object)}\n"
        ]
    )
  end

  defp opt_descriptor(opts) do
    ir_opt = Keyword.get(opts, :ir_opt_level, Keyword.get(opts, :opt_level, 2))
    cg_opt = Keyword.get(opts, :machine_opt_level, Keyword.get(opts, :opt_level, 2))
    pipeline = Keyword.get(opts, :pass_pipeline, "")
    inliner = Keyword.get(opts, :inliner_threshold, -1)
    merge_fns = Keyword.get(opts, :merge_functions, false)
    cg_prof = Keyword.get(opts, :call_graph_profile, false)
    slp_vec = Keyword.get(opts, :slp_vectorization, true)
    loop_vec = Keyword.get(opts, :loop_vectorization, true)

    case {cg_opt, pipeline, inliner, merge_fns, cg_prof, slp_vec, loop_vec} do
      {^ir_opt, "", -1, false, false, true, true} ->
        "opt=#{ir_opt}\n"

      _ ->
        "opt=#{ir_opt}\ncg_opt=#{cg_opt}\npipeline=#{pipeline}\ninliner=#{inliner}\nmerge=#{merge_fns}\ncgp=#{cg_prof}\nslp=#{slp_vec}\nloopv=#{loop_vec}\n"
    end
  end

  @doc "Compiles MLIR or textual LLVM IR to an object (or `format: :assembly`), optionally returning timing metrics."
  @spec compile_object(Module.t() | Operation.t() | binary(), keyword()) ::
          {:ok, binary()} | {:ok, binary(), map()} | {:error, binary()}
  def compile_object(source, opts \\ []) do
    {triple, cpu, features, ir_level, cg_level, pipeline, inliner, flags, metrics?} = compile_options!(opts)
    {module, ir} = compile_source!(source)

    case CAPI.beaver_raw_compile_to_object(
           module,
           ir,
           triple,
           cpu,
           features,
           ir_level,
           cg_level,
           pipeline,
           inliner,
           flags
         ) do
      {:ok, bytes, {translate, optimize, codegen}} ->
        metrics = %{translate_ns: translate, opt_ns: optimize, codegen_ns: codegen}
        if metrics?, do: {:ok, bytes, metrics}, else: {:ok, bytes}

      error ->
        error
    end
  end

  @doc "Compiles an object, raising on failure."
  @spec compile_object!(Module.t() | Operation.t() | binary(), keyword()) :: binary()
  def compile_object!(source, opts \\ []),
    do: unwrap!(compile_object(source, Keyword.delete(opts, :return_metrics)), "compile to object")

  @doc """
  Links a list of LLVM IR or bitcode modules into one LLVM module in-process (`LLVMLinkModules2`),
  optionally internalizes all definitions not listed in `:exports`, runs whole-program LLVM IPO passes,
  and emits an object (or `:assembly` / `:llvm_ir` / `:bitcode`).
  """
  @spec link_and_compile_object([binary()], keyword()) ::
          {:ok, binary()} | {:ok, binary(), map()} | {:error, binary()}
  def link_and_compile_object(modules, opts \\ []) when is_list(modules) do
    unless modules != [] and Enum.all?(modules, &is_binary/1),
      do: raise(ArgumentError, "link_and_compile_object requires a non-empty list of LLVM IR/bitcode binaries")

    exports = opts |> Keyword.get(:exports, []) |> Enum.map(&to_string/1)
    {triple, cpu, features, ir_level, cg_level, pipeline, inliner, flags, metrics?} = compile_options!(opts)

    case CAPI.beaver_raw_link_to_object(
           modules,
           exports,
           triple,
           cpu,
           features,
           ir_level,
           cg_level,
           pipeline,
           inliner,
           flags
         ) do
      {:ok, bytes, {link_ns, optimize, codegen}} ->
        metrics = %{link_ns: link_ns, translate_ns: link_ns, opt_ns: optimize, codegen_ns: codegen}
        if metrics?, do: {:ok, bytes, metrics}, else: {:ok, bytes}

      error ->
        error
    end
  end

  @doc "Links and compiles LLVM modules, raising on failure."
  @spec link_and_compile_object!([binary()], keyword()) :: binary()
  def link_and_compile_object!(modules, opts \\ []),
    do: unwrap!(link_and_compile_object(modules, Keyword.delete(opts, :return_metrics)), "link and compile to object")

  @doc """
  Compiles MLIR or LLVM IR/bitcode to `N` linkable object binaries using LLVM whole-module
  optimization followed by Mojo-style LPT-scheduled parallel split-module code generation (each
  worker runs with its own `LLVMContext`, `TargetMachine`, and 16 MB stack).

  Extra options:
  - `:partitions` - number of object partitions (default: `Beaver.Parallel.default_concurrency(opts)`).
  - `:max_concurrency` / `:max_threads` - bounded parallel codegen workers.
  """
  @spec compile_objects(Module.t() | Operation.t() | binary(), keyword()) ::
          {:ok, [binary()]} | {:ok, [binary()], map()} | {:error, binary()}
  def compile_objects(source, opts \\ []) do
    {triple, cpu, features, ir_level, cg_level, pipeline, inliner, flags, metrics?} = compile_options!(opts)
    {partitions, threads} = parallel_codegen_options!(opts)
    {module, ir} = compile_source!(source)

    case CAPI.beaver_raw_compile_to_objects(
           module,
           ir,
           triple,
           cpu,
           features,
           ir_level,
           cg_level,
           pipeline,
           inliner,
           flags,
           partitions,
           threads
         ) do
      {:ok, objects, {translate, optimize, split, codegen}} ->
        metrics = %{
          translate_ns: translate,
          opt_ns: optimize,
          split_ns: split,
          codegen_ns: codegen,
          partitions: length(objects)
        }

        if metrics?, do: {:ok, objects, metrics}, else: {:ok, objects}

      error ->
        error
    end
  end

  @doc "Compiles MLIR or LLVM IR/bitcode to parallel object partitions, raising on failure."
  @spec compile_objects!(Module.t() | Operation.t() | binary(), keyword()) :: [binary()]
  def compile_objects!(source, opts \\ []),
    do: unwrap!(compile_objects(source, Keyword.delete(opts, :return_metrics)), "compile to parallel objects")

  @doc """
  Full-LTO link + whole-program LLVM IPO/O3 + parallel split-module object codegen.

  Links all input LLVM IR/bitcode modules, internalizes definitions not listed in `:exports`, runs
  the whole-program LLVM optimization pipeline, uniquely suffixes internal symbols to prevent
  cross-module collisions, splits the optimized module into balanced partitions, and emits each
  partition's `.o` concurrently on isolated `(LLVMContext, TargetMachine)` workers.
  """
  @spec link_and_compile_objects([binary()], keyword()) ::
          {:ok, [binary()]} | {:ok, [binary()], map()} | {:error, binary()}
  def link_and_compile_objects(modules, opts \\ []) when is_list(modules) do
    unless modules != [] and Enum.all?(modules, &is_binary/1),
      do: raise(ArgumentError, "link_and_compile_objects requires a non-empty list of LLVM IR/bitcode binaries")

    exports = opts |> Keyword.get(:exports, []) |> Enum.map(&to_string/1)
    {triple, cpu, features, ir_level, cg_level, pipeline, inliner, flags, metrics?} = compile_options!(opts)
    {partitions, threads} = parallel_codegen_options!(opts)

    case CAPI.beaver_raw_link_to_objects(
           modules,
           exports,
           triple,
           cpu,
           features,
           ir_level,
           cg_level,
           pipeline,
           inliner,
           flags,
           partitions,
           threads
         ) do
      {:ok, objects, {link_ns, optimize, split, codegen}} ->
        metrics = %{
          link_ns: link_ns,
          translate_ns: link_ns,
          opt_ns: optimize,
          split_ns: split,
          codegen_ns: codegen,
          partitions: length(objects)
        }

        if metrics?, do: {:ok, objects, metrics}, else: {:ok, objects}

      error ->
        error
    end
  end

  @doc "Full-LTO link and parallel split-module object compilation, raising on failure."
  @spec link_and_compile_objects!([binary()], keyword()) :: [binary()]
  def link_and_compile_objects!(modules, opts \\ []),
    do:
      unwrap!(
        link_and_compile_objects(modules, Keyword.delete(opts, :return_metrics)),
        "link and compile to parallel objects"
      )

  @doc """
  Mojo-style MLIR LLVM-dialect parallel module compilation: splits `module` into up to `:partitions`
  balanced MLIR slices via `MLIR.Module.split/3`, then translates each slice to LLVM IR, optimizes,
  and emits its object file concurrently on isolated `(LLVMContext, TargetMachine)` workers.

  Note: MLIR-to-LLVM translation accesses the shared `MLIRContext` read-only, so `module`'s context
  should have `thread_safe: true` (the default for `MLIR.Context.create/1`).
  """
  @spec compile_module_parallel(Module.t() | Operation.t(), keyword()) ::
          {:ok, [binary()]} | {:ok, [binary()], map()} | {:error, binary()}
  def compile_module_parallel(module_or_op, opts \\ []) do
    op = Operation.from_module(module_or_op)
    ctx = MLIR.context(op)
    Context.register_translations(ctx)
    {partitions, threads} = parallel_codegen_options!(opts)
    split_opts = Keyword.take(opts, [:unique_suffix])
    compile_opts = opts |> Keyword.take(@compile_keys) |> Keyword.put(:return_metrics, true)
    metrics? = Keyword.get(opts, :return_metrics, false)

    {slices, split_ns} = measure(fn -> Module.split(op, partitions, split_opts) end)

    try do
      result =
        Beaver.Parallel.map(
          slices,
          fn slice ->
            case compile_object(slice, compile_opts) do
              {:ok, bytes, metrics} -> {:ok, {bytes, metrics}}
              {:error, _} = err -> err
            end
          end,
          max_concurrency: threads,
          tagged: true
        )

      case result do
        {:ok, pairs} ->
          objects = Enum.map(pairs, &elem(&1, 0))

          agg =
            Enum.reduce(pairs, %{translate_ns: 0, opt_ns: 0, codegen_ns: 0}, fn {_, m}, acc ->
              %{
                translate_ns: acc.translate_ns + m.translate_ns,
                opt_ns: acc.opt_ns + m.opt_ns,
                codegen_ns: acc.codegen_ns + m.codegen_ns
              }
            end)
            |> Map.merge(%{split_ns: split_ns, partitions: length(objects)})

          if metrics?, do: {:ok, objects, agg}, else: {:ok, objects}

        {:error, reason} ->
          {:error, reason}
      end
    after
      Enum.each(slices, &Module.destroy/1)
    end
  end

  @doc "Parallel MLIR-dialect split and object compilation, raising on failure."
  @spec compile_module_parallel!(Module.t() | Operation.t(), keyword()) :: [binary()]
  def compile_module_parallel!(module_or_op, opts \\ []),
    do:
      unwrap!(
        compile_module_parallel(module_or_op, Keyword.delete(opts, :return_metrics)),
        "compile module in parallel"
      )

  @doc "Compiles textual LLVM IR to NVPTX assembly in-process."
  @spec compile_to_ptx(binary(), keyword()) :: {:ok, binary()} | {:error, binary()}
  def compile_to_ptx(ir, opts \\ []) when is_binary(ir) do
    cpu = Keyword.get(opts, :cpu, "sm_80")
    features = Keyword.get(opts, :features, "")
    unless is_binary(cpu) and is_binary(features), do: raise(ArgumentError, ":cpu and :features must be strings")
    CAPI.beaver_raw_compile_llvm_ir_to_ptx(ir, cpu, features)
  end

  @spec compile_to_ptx!(binary(), keyword()) :: binary()
  def compile_to_ptx!(ir, opts \\ []), do: unwrap!(compile_to_ptx(ir, opts), "compile LLVM IR to PTX")
  @doc "Partitions a lowered module into concurrent, optionally cached per-function object shards."
  @spec compile_functions(Module.t(), keyword()) :: {:ok, [map()]} | {:error, term()}
  def compile_functions(%Module{} = module, opts \\ []) do
    Context.register_translations(MLIR.context(module))
    root = Operation.from_module(module)
    names = Keyword.get_lazy(opts, :functions, fn -> defined_functions(module) end)
    options = Keyword.take(opts, [:cache_dir, :max_concurrency | @compile_keys]) |> Keyword.put(:input, :llvm_ir)
    prefix = ["beaver-aot-v1" | Enum.map(~w(triple cpu features)a, &Keyword.get(opts, &1, ""))]

    prefix =
      prefix ++ Enum.map([opt_level: 2, pic: true, format: :object], fn {k, v} -> "#{Keyword.get(opts, k, v)}" end)

    with {:ok, shards} <-
           gather(
             Stream.map(Enum.with_index(names), fn {name, index} ->
               extract_shard(root, name |> to_string() |> String.trim_leading("@"), index == 0, prefix)
             end)
           ),
         {:ok, compiled} <- compile_units(shards, options) do
      results =
        for unit <- compiled do
          Map.take(unit, [:object, :cached?])
          |> Map.merge(%{name: unit.id, digest: unit.key, metrics: Map.take(unit.metrics, Map.keys(@native_metrics))})
        end

      {:ok, results}
    end
  end

  @spec compile_functions!(Module.t(), keyword()) :: [map()]
  def compile_functions!(module, opts \\ []),
    do: unwrap!(compile_functions(module, opts), "compile module functions", true)

  @doc """
  Compiles `{id, key, source}` or `%{id: id, key: key, source: source, metadata: map}` units concurrently. Sources
  can be eager MLIR modules/text, LLVM IR, or callbacks of arity 0 or 1 (receiving an owned context). Verified hits
  at `<cache_dir>/objects/<key>/<key>.o` plus `manifest.json` skip both source and context creation. `:input`
  selects `:mlir`, `:llvm_ir` or `:auto`; `:lower` and `:passes` run before code generation. `:context_opts`,
  `:dialects`, `:max_concurrency` and the `compile_object/2` options are forwarded.
  """
  @spec compile_units([map() | tuple()], keyword()) :: {:ok, [map()]} | {:error, term()}
  def compile_units(units, opts \\ []) do
    units = Enum.map(units, &unit!/1)
    if opts[:cache_dir], do: File.mkdir_p!(Path.join(opts[:cache_dir], "objects"))
    concurrent(units, &compile_unit(&1, opts), opts)
  end

  @spec compile_units!([map() | tuple()], keyword()) :: [map()]
  def compile_units!(units, opts \\ []), do: unwrap!(compile_units(units, opts), "compile units", true)
  defp unit!({id, key, source}), do: unit!(%{id: id, key: key, source: source})

  defp unit!({id, key, source, weight}) when is_number(weight),
    do: unit!(%{id: id, key: key, source: source, weight: weight})

  defp unit!(%{id: id, key: key, source: source} = unit) do
    key = to_string(key)

    if key == "" or String.contains?(key, ["/", "\\", ".."]),
      do: raise(ArgumentError, "invalid unit cache key: #{inspect(key)}")

    metadata = Map.get(unit, :metadata, %{})
    unless is_map(metadata), do: raise(ArgumentError, "unit :metadata must be a map")
    weight = Map.get(unit, :weight, 0)
    unless is_number(weight), do: raise(ArgumentError, "unit :weight must be a number")
    %{id: id, key: key, source: source, metadata: metadata, weight: weight}
  end

  defp unit!(other), do: raise(ArgumentError, "invalid compilation unit specification: #{inspect(other)}")

  defp compile_unit(unit, opts) do
    {path, manifest} = unit_cache_paths(opts[:cache_dir], unit.key, format_ext(opts[:format]))
    base = Map.take(unit, [:id, :key, :metadata]) |> Map.put(:path, path)

    case read_unit_cache(path, manifest) do
      {:ok, bytes, metadata} -> unit_result(base, bytes, true, @unit_metrics, Map.merge(metadata, unit.metadata))
      :miss -> build_unit(unit, base, manifest, opts)
    end
  end

  defp format_ext(:assembly), do: ".s"
  defp format_ext(:llvm_ir), do: ".ll"
  defp format_ext(:bitcode), do: ".bc"
  defp format_ext(_), do: ".o"

  defp unit_cache_paths(nil, _key, _ext), do: {nil, nil}

  defp unit_cache_paths(cache_dir, key, ext) do
    dir = Path.join([cache_dir, "objects", key])
    {Path.join(dir, key <> ext), Path.join(dir, "manifest.json")}
  end

  defp read_unit_cache(nil, _), do: :miss

  defp read_unit_cache(path, manifest) do
    with {:ok, bytes} <- File.read(path),
         {:ok, json} <- File.read(manifest),
         {:ok, %{"sha256" => digest} = data} <- JSON.decode(json),
         true <- digest == sha256(bytes),
         metadata when is_map(metadata) <- Map.get(data, "metadata", %{}) do
      {:ok, bytes, metadata}
    else
      _ -> :miss
    end
  end

  defp build_unit(unit, base, manifest, opts) do
    case produce(unit.source, opts) do
      {:ok, bytes, metrics} ->
        if base.path do
          write_atomic!(base.path, bytes)

          data = %{
            id: to_string(unit.id),
            key: unit.key,
            sha256: sha256(bytes),
            size_bytes: byte_size(bytes),
            metadata: unit.metadata
          }

          write_atomic!(manifest, JSON.encode!(data))
        end

        unit_result(base, bytes, false, metrics, unit.metadata)

      {:error, reason} ->
        {:error, {unit.id, reason}}
    end
  rescue
    e -> {:error, {unit.id, Exception.message(e)}}
  end

  defp unit_result(base, bytes, cached?, metrics, metadata),
    do:
      {:ok,
       Map.merge(base, %{object: bytes, sha256: sha256(bytes), cached?: cached?, metrics: metrics, metadata: metadata})}

  defp produce(source, opts) when is_function(source, 1) do
    with_context(opts, fn ctx ->
      {value, elapsed} = measure(fn -> source.(ctx) end)
      codegen(value, ctx, elapsed, opts)
    end)
  end

  defp produce(source, opts) when is_function(source, 0) do
    {value, elapsed} = measure(source)
    codegen(value, nil, elapsed, opts)
  end

  defp produce(source, opts), do: codegen(source, nil, 0, opts)
  # A module returned by a context callback is owned; eager modules and zero-arity callback results are borrowed.
  defp codegen(%Module{} = module, ctx, emit_ns, opts) do
    try do
      {lowered, lower_ns} = measure(fn -> lower(module, ctx || MLIR.context(module), opts) end)
      compile_with_metrics(lowered, %{emit_ns: emit_ns, lower_ns: lower_ns}, opts)
    after
      if ctx, do: Module.destroy(module)
    end
  end

  defp codegen(text, ctx, emit_ns, opts) when is_binary(text) do
    if mlir_source?(text, ctx, opts) do
      if ctx,
        do: codegen(Module.create!(text, ctx: ctx), ctx, emit_ns, opts),
        else: with_context(opts, &codegen(Module.create!(text, ctx: &1), &1, emit_ns, opts))
    else
      compile_with_metrics(text, %{emit_ns: emit_ns, lower_ns: 0}, opts)
    end
  end

  defp mlir_source?(text, nil, opts) do
    case Keyword.get(opts, :input, :auto) do
      :mlir -> true
      :llvm_ir -> false
      :auto -> String.starts_with?(String.trim_leading(text), ["module", "\"builtin.module\""]) or lowering?(opts)
    end
  end

  defp mlir_source?(_, _, opts), do: Keyword.get(opts, :input, :auto) != :llvm_ir or lowering?(opts)
  defp lowering?(opts), do: Keyword.has_key?(opts, :lower) or Keyword.has_key?(opts, :passes)

  defp compile_with_metrics(source, metrics, opts) do
    case compile_object(source, Keyword.put(Keyword.take(opts, @compile_keys), :return_metrics, true)) do
      {:ok, bytes, native} -> {:ok, bytes, Map.merge(metrics, native)}
      error -> error
    end
  end

  defp lower(module, ctx, opts) do
    module =
      case opts[:lower] do
        nil -> module
        f when is_function(f, 1) -> f.(module)
        f when is_function(f, 2) -> f.(module, ctx)
      end

    case Keyword.get(opts, :passes, []) do
      [] ->
        module

      passes ->
        pass_opts = Keyword.get(opts, :pass_opts, [])
        Enum.reduce(passes, Composer.new(module), &Composer.append(&2, &1)) |> Composer.run!(pass_opts)
    end
  end

  defp with_context(opts, fun) do
    Context.with_context(Keyword.get(opts, :context_opts, []), fn ctx ->
      Enum.each(Keyword.get(opts, :dialects, []), &Slang.load(ctx, &1))
      fun.(ctx)
    end)
  end

  @doc """
  Atomically links file paths or compiled unit/shard maps into `output_path`. Options: `:cc` (compiler driver),
  `:ldflags`, `:libs`, and `:undefined_lookup` (macOS, default true).
  """
  @spec link_shared([Path.t() | map()], Path.t(), keyword()) :: {:ok, Path.t()} | {:error, binary()}
  def link_shared(inputs, output, opts \\ []) do
    if inputs == [], do: raise(ArgumentError, "link_shared requires at least one object input")
    output = Path.expand(output)
    dir = Path.dirname(output)
    File.mkdir_p!(dir)

    cc =
      Enum.find(
        [opts[:cc], System.get_env("CC") | Enum.map(~w(cc clang gcc), &System.find_executable/1)],
        &(is_binary(&1) and &1 != "")
      ) || raise(ArgumentError, "unable to locate a C compiler driver (:cc, $CC, cc, clang, or gcc)")

    {paths, temps} = Enum.map_reduce(inputs, [], &object_path(&1, &2, dir))
    tmp = temp_path(output)

    flags =
      if :os.type() == {:unix, :darwin},
        do:
          ["-dynamiclib"] ++
            if(Keyword.get(opts, :undefined_lookup, true), do: ["-undefined", "dynamic_lookup"], else: []),
        else: ["-shared"]

    try do
      args = flags ++ paths ++ Keyword.get(opts, :ldflags, []) ++ Keyword.get(opts, :libs, []) ++ ["-o", tmp]

      case System.cmd(cc, args, stderr_to_stdout: true) do
        {_, 0} ->
          File.rename!(tmp, output)
          {:ok, output}

        {message, code} ->
          {:error, "linker #{cc} exited with status #{code}: #{String.trim(message)}"}
      end
    after
      Enum.each([tmp | temps], &File.rm/1)
    end
  end

  @spec link_shared!([Path.t() | map()], Path.t(), keyword()) :: Path.t()
  def link_shared!(inputs, output, opts \\ []), do: unwrap!(link_shared(inputs, output, opts), "link shared library")
  defp object_path(%{path: path}, temps, dir) when is_binary(path), do: object_path(path, temps, dir)
  defp object_path(path, temps, _) when is_binary(path), do: {Path.expand(path), temps}

  defp object_path(%{object: bytes}, temps, dir) when is_binary(bytes) do
    path = temp_path(Path.join(dir, "unit.o"))
    File.write!(path, bytes)
    {path, [path | temps]}
  end

  defp object_path(other, _, _), do: raise(ArgumentError, "unsupported link_shared input: #{inspect(other)}")

  defp compile_options!(opts) do
    [triple, cpu, features] = Enum.map(~w(triple cpu features)a, &Keyword.get(opts, &1, ""))
    level = Keyword.get(opts, :opt_level, 2)
    ir_level = Keyword.get(opts, :ir_opt_level, level)
    cg_level = Keyword.get(opts, :machine_opt_level, level)
    pipeline = Keyword.get(opts, :pass_pipeline, "")
    inliner = Keyword.get(opts, :inliner_threshold, -1)
    format = Keyword.get(opts, :format, :object)

    bools =
      Enum.map(~w(pic merge_functions call_graph_profile slp_vectorization loop_vectorization)a, &bool_opt(opts, &1))

    validate_compile_options!([triple, cpu, features, pipeline], ir_level, cg_level, inliner, bools, format)
    flags = encode_compile_flags(bools, format)
    {triple, cpu, features, ir_level, cg_level, pipeline, inliner, flags, opts[:return_metrics]}
  end

  defp bool_opt(opts, key) when key in [:pic, :slp_vectorization, :loop_vectorization],
    do: Keyword.get(opts, key, true)

  defp bool_opt(opts, key), do: Keyword.get(opts, key, false)

  defp validate_compile_options!(strings, ir_level, cg_level, inliner, bools, format) do
    unless Enum.all?(strings, &is_binary/1),
      do: raise(ArgumentError, ":triple, :cpu, :features, and :pass_pipeline must be strings")

    unless ir_level in 0..3 and cg_level in 0..3 and is_integer(inliner) and Enum.all?(bools, &is_boolean/1),
      do: raise(ArgumentError, "invalid :opt_level, :pic, or pass-builder option")

    unless format in [:object, :assembly, :llvm_ir, :bitcode],
      do: raise(ArgumentError, ":format must be :object, :assembly, :llvm_ir, or :bitcode, got: #{inspect(format)}")
  end

  defp encode_compile_flags([pic, merge_fns, cg_prof, slp_vec, loop_vec], format) do
    format_flag(format) |||
      bool_bit(pic, 1) |||
      bool_bit(merge_fns, 8) |||
      bool_bit(cg_prof, 16) |||
      bool_bit(slp_vec, 0, 64) |||
      bool_bit(loop_vec, 0, 128)
  end

  defp format_flag(:assembly), do: 2
  defp format_flag(:llvm_ir), do: 4
  defp format_flag(:bitcode), do: 32
  defp format_flag(:object), do: 0

  defp bool_bit(flag, on, off \\ 0)
  defp bool_bit(true, on, _off), do: on
  defp bool_bit(false, _on, off), do: off

  defp compile_source!(%Module{} = module), do: compile_source!(Operation.from_module(module))

  defp compile_source!(%Operation{} = op) do
    Context.register_translations(MLIR.context(op))
    {op.ref, nil}
  end

  defp compile_source!(text) when is_binary(text), do: {nil, text}

  defp compile_source!(other),
    do: raise(ArgumentError, "expected MLIR.Module, MLIR.Operation, or LLVM IR binary, got: #{inspect(other)}")

  defp extract_shard(root, name, globals?, prefix) do
    case CAPI.beaver_raw_extract_function_module(root.ref, name, globals?) do
      nil ->
        {:error, "function #{name} not found or is external"}

      raw ->
        Module.with_module(Native.check!(raw), &translate_shard(&1, name, prefix))
    end
  end

  defp translate_shard(module, name, prefix) do
    case translate(module) do
      {:ok, ir} -> {:ok, {name, sha256([prefix, ir]), ir}}
      {:error, ds} -> {:error, Diagnostic.format(ds, "failed to translate function #{name}")}
    end
  end

  defp defined_functions(module) do
    for op <- Walker.operations(Module.body(module)),
        Operation.name(op) in ~w(llvm.func func.func),
        Enum.any?(Walker.regions(op), &Enum.any?(Walker.blocks(&1))),
        attr = op["sym_name"],
        not MLIR.null?(attr),
        do: attr |> MLIR.to_string() |> String.trim("\"")
  end

  defp parallel_codegen_options!(opts) do
    threads = Keyword.get(opts, :max_threads) || Beaver.Parallel.default_concurrency(opts)

    unless is_integer(threads) and threads > 0,
      do: raise(ArgumentError, ":max_threads must be a positive integer, got: #{inspect(threads)}")

    partitions =
      case Keyword.get(opts, :partitions, :auto) do
        :auto -> threads
        n when is_integer(n) and n > 0 -> n
        other -> raise ArgumentError, ":partitions must be :auto or a positive integer, got: #{inspect(other)}"
      end

    {partitions, threads}
  end

  defp concurrent(items, fun, opts) do
    weight_fn =
      cond do
        is_function(opts[:weight], 1) -> opts[:weight]
        Enum.any?(items, &(is_map(&1) and Map.get(&1, :weight, 0) > 0)) -> &Map.get(&1, :weight, 0)
        true -> nil
      end

    Beaver.Parallel.map(items, fun,
      max_concurrency: Beaver.Parallel.default_concurrency(opts),
      weight: weight_fn,
      tagged: true
    )
  end

  defp gather(results) do
    Enum.reduce_while(results, {:ok, []}, fn
      {:ok, item}, {:ok, acc} -> {:cont, {:ok, [item | acc]}}
      {:error, _} = error, _ -> {:halt, error}
    end)
    |> case do
      {:ok, items} -> {:ok, Enum.reverse(items)}
      error -> error
    end
  end

  defp unwrap!(result, label, inspect? \\ false)
  defp unwrap!({:ok, value}, _label, _inspect?), do: value

  defp unwrap!({:error, reason}, label, inspect?),
    do: raise(ArgumentError, "failed to #{label}: #{if inspect?, do: inspect(reason), else: reason}")

  defp measure(fun) do
    start = System.monotonic_time(:nanosecond)
    value = fun.()
    {value, System.monotonic_time(:nanosecond) - start}
  end

  defp sha256(bytes), do: :crypto.hash(:sha256, bytes) |> Base.encode16(case: :lower)
  defp temp_path(path), do: "#{path}.tmp-#{System.pid()}-#{System.unique_integer([:positive])}"

  defp write_atomic!(path, data) do
    bytes = IO.iodata_to_binary(data)

    unless File.read(path) == {:ok, bytes} do
      File.mkdir_p!(Path.dirname(path))
      temporary = temp_path(path)

      try do
        File.write!(temporary, bytes)
        File.rename!(temporary, path)
      after
        File.rm(temporary)
      end
    end

    path
  end
end
