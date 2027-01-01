defmodule Beaver.MLIR.Target.LLVMIR do
  @moduledoc "MLIR export, native AOT compilation, concurrent cached units and atomic shared-library linking."
  alias Beaver.{MLIR, Native}
  alias Beaver.MLIR.Target.LLVMIR.AOT
  alias MLIR.{CAPI, Context, Diagnostic, Module, Operation}
  import Bitwise

  @compile_keys ~w(triple cpu features opt_level ir_opt_level machine_opt_level pass_pipeline inliner_threshold merge_functions call_graph_profile slp_vectorization loop_vectorization pic format)a

  @doc false
  def compile_keys, do: @compile_keys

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
  defdelegate compile_functions(module, opts \\ []), to: AOT

  @doc "Partitions and compiles module functions, raising on failure."
  @spec compile_functions!(Module.t(), keyword()) :: [map()]
  defdelegate compile_functions!(module, opts \\ []), to: AOT

  @doc """
  Compiles `{id, key, source}` or `%{id: id, key: key, source: source, metadata: map}` units concurrently.

  See `Beaver.MLIR.Target.LLVMIR.AOT.compile_units/2` for full option documentation.
  """
  @spec compile_units([map() | tuple()], keyword()) :: {:ok, [map()]} | {:error, term()}
  defdelegate compile_units(units, opts \\ []), to: AOT

  @doc "Compiles units concurrently, raising on failure."
  @spec compile_units!([map() | tuple()], keyword()) :: [map()]
  defdelegate compile_units!(units, opts \\ []), to: AOT

  @doc """
  Atomically links file paths or compiled unit/shard maps into `output_path`. Options: `:cc` (compiler driver),
  `:ldflags`, `:libs`, and `:undefined_lookup` (macOS, default true).
  """
  @spec link_shared([Path.t() | map()], Path.t(), keyword()) :: {:ok, Path.t()} | {:error, binary()}
  defdelegate link_shared(inputs, output, opts \\ []), to: AOT

  @doc "Atomically links objects into a shared library, raising on failure."
  @spec link_shared!([Path.t() | map()], Path.t(), keyword()) :: Path.t()
  defdelegate link_shared!(inputs, output, opts \\ []), to: AOT

  @doc false
  def unwrap!(result, label, inspect? \\ false)
  def unwrap!({:ok, value}, _label, _inspect?), do: value

  def unwrap!({:error, reason}, label, inspect?),
    do: raise(ArgumentError, "failed to #{label}: #{if inspect?, do: inspect(reason), else: reason}")

  @doc false
  def measure(fun) do
    start = System.monotonic_time(:nanosecond)
    value = fun.()
    {value, System.monotonic_time(:nanosecond) - start}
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
end
