defmodule Beaver.Build.Compiler do
  @moduledoc """
  LLVM compiler facade over caller-supplied templates, lowering rules, graph builders and image policy.
  Inputs expose `functions` and per-function `identity`; `leaf_dependencies/2` supplies the language-specific call graph.
  Unit builders receive owned contexts. Cache keys track the protocol, generators, target and profile.
  """
  alias Beaver.{Composer, MLIR}
  alias Beaver.Build.ArtifactCache
  alias Beaver.MLIR.{ExecutionEngine, Target.LLVMIR, Template}

  @object_options ~w(triple cpu features opt_level ir_opt_level machine_opt_level pass_pipeline inliner_threshold merge_functions call_graph_profile slp_vectorization loop_vectorization pic format)a
  @aot_options [:functions, :cache_dir, :max_concurrency | @object_options]
  @metrics ~w(emit lower translate parse opt codegen)a
  defdelegate sha256(data), to: ArtifactCache, as: :digest
  defdelegate platform(), to: LLVMIR, as: :host_platform

  defmacro __using__(opts) do
    wrappers =
      for name <- ~w(compile_functions! compile_object! lower_to_llvm! jit! compile_mlir_unit! cached_object!)a do
        args = Macro.generate_arguments(if(name == :cached_object!, do: 3, else: 1), __MODULE__)

        quote do
          def unquote(name)(unquote_splicing(args), opts \\ []),
            do: Beaver.Build.Compiler.unquote(name)(@compiler, unquote_splicing(args), opts)
        end
      end

    quote do
      @compiler Map.new(unquote(opts))
      @compiler Map.update!(@compiler, :generators, &[unquote(__MODULE__) | &1])
      @compiler_image @compiler.image
      defdelegate sha256(data), to: unquote(__MODULE__)
      defdelegate platform(), to: unquote(__MODULE__)
      defdelegate target_descriptor(), to: unquote(__MODULE__)
      defdelegate build_image!(source, output, opts \\ []), to: @compiler_image
      defdelegate image_plan(source, output, opts \\ []), to: @compiler_image, as: :plan
      defdelegate link_shared!(objects, directory, symbol, opts \\ []), to: unquote(__MODULE__)

      def compiler_identity(profile \\ @compiler.default_profile),
        do: unquote(__MODULE__).compiler_identity(@compiler, profile)

      def compile_ssa_program!(ssa, opts \\ []) do
        config = Map.put(@compiler, :leaf_dependencies, &leaf_dependencies/2)
        unquote(__MODULE__).compile_ssa_program!(config, ssa, opts)
      end

      def compile_ssa_programs!(ssas, opts \\ []) when is_list(ssas) do
        config = Map.put(@compiler, :leaf_dependencies, &leaf_dependencies/2)
        unquote(__MODULE__).compile_ssa_programs!(config, ssas, opts)
      end

      unquote_splicing(wrappers)
    end
  end

  def target_descriptor do
    target = LLVMIR.host_target()
    "#{target.triple}\n#{target.cpu}\n#{target.features}\n"
  end

  def compiler_identity(config, profile) do
    sha256([
      config.protocol.digest(),
      config.patterns.declaration().pdl_sha256,
      Enum.map(config.generators, & &1.__info__(:md5)),
      LLVMIR.target_descriptor(opt_level: level(config, profile: profile)),
      "#{profile}#{config.identity}"
    ])
  end

  def compile_functions!(config, module, opts \\ []),
    do: LLVMIR.compile_functions!(as_llvm(config, module, opts), Keyword.take(opts, @aot_options))

  def compile_object!(config, module, opts \\ []),
    do: LLVMIR.compile_object!(as_llvm(config, module, opts), Keyword.take(opts, @object_options))

  def lower_to_llvm!(config, module, opts \\ []) do
    for bundle <- opts[:bundles] || [] do
      {symbol, options} = if is_tuple(bundle), do: bundle, else: {bundle, []}
      config.builder.bundle!(module, to_string(symbol), options)
    end

    verify? = Map.get(config, :verifier, true)

    module =
      if opts[config.skip_lower_option],
        do: module,
        else:
          config.patterns.lower!(module, Keyword.put_new(Keyword.take(opts, config.lower_options), :verify, verify?))

    module = run_passes!(config, module)
    if verify?, do: MLIR.verify!(module), else: module
  end

  def jit!(config, module, opts \\ []) do
    engine =
      ExecutionEngine.create!(
        as_llvm(config, module, opts),
        Keyword.take(opts, [:shared_lib_paths, :opt_level, :symbols])
      )

    if opts[:library] && opts[:runtime_namespace],
      do: config.runtime.bind_library!(engine, opts[:library], opts[:runtime_namespace]),
      else: engine
  end

  def compile_mlir_unit!(config, source, opts \\ []) do
    start = now()
    unit = compile_unit!(config, nil, "unit", config.templates.with_declarations(source), opts)
    metrics = Map.take(unit.metrics, ~w(translate_ns opt_ns codegen_ns)a)
    {unit.object, Map.put(metrics, :lower_ns, now() - start)}
  end

  def cached_object!(config, cache, key, source, opts \\ []) do
    start = now()
    unit = compile_unit!(config, cache, key, source, opts)
    %{path: unit.path, report: unit_report(unit, elapsed(start))}
  end

  def link_shared!(objects, directory, symbol, opts \\ []) do
    path = Path.join(directory, symbol <> LLVMIR.shared_library_extension())
    LLVMIR.link_shared!(objects, path, Keyword.take(opts, [:cc, :ldflags, :libs, :undefined_lookup]))
  end

  def compile_ssa_program!(config, ssa, opts \\ []) when is_map(ssa) do
    start = now()
    functions = Map.fetch!(ssa, "functions")
    profile = opts[:profile] || config.default_profile
    program_digest = sha256(:erlang.term_to_binary(ssa))
    compiler = opts[:compiler_id] || compiler_identity(config, profile)
    cache = opts[:cache_dir] || Path.expand("tmp/native-cache")
    key = &sha256([compiler, :erlang.term_to_binary(&1)])
    symbol = Template.check_ident!(opts[:symbol] || "#{config.symbol_prefix}#{program_digest}")
    whole_program = Keyword.get(opts, :whole_program, Map.get(config, :whole_program, false))
    max_conc = Beaver.Parallel.default_concurrency(opts)
    options = Keyword.put_new(opts, :max_concurrency, max_conc)

    {compiled, object_paths} =
      case whole_program do
        true ->
          prog_key = key.({:whole_program, symbol, program_digest})
          units = [{"program", prog_key, &config.builder.build_program_module!(&1, ssa, symbol)}]
          compiled = LLVMIR.compile_units!(units, unit_options(config, cache, options))
          {compiled, compiled |> Enum.map(& &1.path) |> Enum.uniq()}

        :lto ->
          {units, exports} = build_lto_units(config, ssa, functions, symbol, key, profile: profile)
          has_rt? = has_runtime_source?(config.templates)
          {merged_opts, unit_opt} = resolve_lto_opts(config, profile, options)
          bc_units = LLVMIR.compile_units!(units, lto_bc_options(config, cache, merged_opts, unit_opt, has_rt?))

          {all_bc, link_units} =
            if has_rt? do
              rt_unit = compile_runtime_bc!(config, cache, key, merged_opts, profile)
              {bc_units ++ [rt_unit], bc_units ++ [rt_unit]}
            else
              {bc_units, bc_units}
            end

          partitions = resolve_lto_partitions(merged_opts, max_conc)

          lto_key =
            key.(
              {:lto_v2, symbol, program_digest, partitions,
               LLVMIR.target_descriptor(Keyword.take(merged_opts, @object_options))}
            )

          {lto_unit, lto_paths} =
            link_lto_units!(link_units, lto_key, exports, cache, config, merged_opts, partitions, max_conc)

          {all_bc ++ [lto_unit], lto_paths}

        _ ->
          {units, _exports} = build_per_unit(config, functions, symbol, key)
          compiled = LLVMIR.compile_units!(units, unit_options(config, cache, options))
          {compiled, compiled |> Enum.map(& &1.path) |> Enum.uniq()}
      end

    meta = %{digest: program_digest, symbol: symbol, compiler: compiler, profile: profile, start: start}
    build_program_report(config, functions, meta, compiled, object_paths)
  end

  @doc """
  Compiles a batch of SSA programs in one unified bounded worker pool (eliminating inter-program
  straggler tails, deduplicating shared bitcode units across programs, and overlapping LTO
  optimization + parallel Split-CodeGen without oversubscribing CPU cores).
  """
  def compile_ssa_programs!(config, ssas, opts \\ []) when is_list(ssas) do
    whole_program = Keyword.get(opts, :whole_program, Map.get(config, :whole_program, false))

    if whole_program != :lto or length(ssas) <= 1 do
      Enum.map(ssas, &compile_ssa_program!(config, &1, opts))
    else
      compile_lto_batch!(config, ssas, opts)
    end
  end

  defp compile_lto_batch!(config, ssas, opts) do
    profile = opts[:profile] || config.default_profile
    compiler = opts[:compiler_id] || compiler_identity(config, profile)
    cache = opts[:cache_dir] || Path.expand("tmp/native-cache")
    key = &sha256([compiler, :erlang.term_to_binary(&1)])
    max_conc = Beaver.Parallel.default_concurrency(opts)
    has_rt? = has_runtime_source?(config.templates)
    {merged_opts, unit_opt} = resolve_lto_opts(config, profile, Keyword.put_new(opts, :max_concurrency, max_conc))
    prep = Enum.map(ssas, &prepare_lto_program(config, &1, key, profile))
    compiled_by_key = compile_unique_bc_units!(config, prep, cache, merged_opts, unit_opt, has_rt?)
    rt_unit = if has_rt?, do: compile_runtime_bc!(config, cache, key, merged_opts, profile)
    {prog_conc, per_threads} = batch_concurrency(prep, max_conc)
    partitions = resolve_lto_partitions(merged_opts, max_conc)
    target_desc = LLVMIR.target_descriptor(Keyword.take(merged_opts, @object_options))

    ctx = %{
      config: config,
      compiler: compiler,
      profile: profile,
      cache: cache,
      key: key,
      merged_opts: merged_opts,
      compiled_by_key: compiled_by_key,
      rt_unit: rt_unit,
      partitions: partitions,
      per_threads: per_threads,
      target_desc: target_desc
    }

    Beaver.Parallel.map!(prep, &link_batch_program!(&1, ctx),
      max_concurrency: prog_conc,
      weight: &program_block_weight/1,
      tagged: false
    )
  end

  defp resolve_lto_opts(config, profile, opts) do
    cfg_obj_opts = config |> Map.take(@object_options) |> Keyword.new()
    prof_opts = config |> Map.get(:profile_opts, %{}) |> Map.get(profile, [])
    merged_opts = cfg_obj_opts |> Keyword.merge(prof_opts) |> Keyword.merge(opts)
    {merged_opts, Keyword.get(merged_opts, :unit_opt_level, Map.get(config, :unit_opt_level, 1))}
  end

  defp lto_bc_options(config, cache, merged_opts, unit_opt, has_rt?) do
    unit_options(config, cache, merged_opts)
    |> Keyword.merge(
      format: :bitcode,
      opt_level: unit_opt,
      ir_opt_level: unit_opt,
      machine_opt_level: 0,
      slp_vectorization: false,
      loop_vectorization: false,
      import_runtime: not has_rt?
    )
  end

  defp prepare_lto_program(config, ssa, key, profile) do
    functions = Map.fetch!(ssa, "functions")
    program_digest = sha256(:erlang.term_to_binary(ssa))
    symbol = Template.check_ident!("#{config.symbol_prefix}#{program_digest}")
    {units, exports} = build_lto_units(config, ssa, functions, symbol, key, profile: profile)
    %{ssa: ssa, functions: functions, digest: program_digest, symbol: symbol, units: units, exports: exports}
  end

  defp compile_unique_bc_units!(config, prep, cache, merged_opts, unit_opt, has_rt?) do
    prep
    |> Enum.flat_map(& &1.units)
    |> Enum.uniq_by(&unit_key/1)
    |> LLVMIR.compile_units!(lto_bc_options(config, cache, merged_opts, unit_opt, has_rt?))
    |> Map.new(&{&1.key, &1})
  end

  defp batch_concurrency(prep, max_conc) do
    weights = Enum.map(prep, &program_block_weight/1)
    total_weight = max(1, Enum.sum(weights))
    max_weight = Enum.max(weights, fn -> 0 end)
    prog_conc = if max_weight * 2 >= total_weight, do: 1, else: min(length(prep), max_conc)
    {prog_conc, max(1, div(max_conc, prog_conc))}
  end

  defp program_block_weight(%{functions: functions}),
    do: Enum.reduce(functions, 0, &(&2 + length(&1["blocks"] || [])))

  defp link_batch_program!(p, ctx) do
    p_start = now()
    p_bc = Enum.map(p.units, &Map.fetch!(ctx.compiled_by_key, unit_key(&1)))
    link_units = if ctx.rt_unit, do: p_bc ++ [ctx.rt_unit], else: p_bc
    lto_key = ctx.key.({:lto_v2, p.symbol, p.digest, ctx.partitions, ctx.target_desc})

    {lto_unit, lto_paths} =
      link_lto_units!(
        link_units,
        lto_key,
        p.exports,
        ctx.cache,
        ctx.config,
        ctx.merged_opts,
        ctx.partitions,
        ctx.per_threads
      )

    meta = %{digest: p.digest, symbol: p.symbol, compiler: ctx.compiler, profile: ctx.profile, start: p_start}
    build_program_report(ctx.config, p.functions, meta, link_units ++ [lto_unit], lto_paths)
  end

  defp unit_key({_id, k, _src}), do: to_string(k)
  defp unit_key({_id, k, _src, _w}), do: to_string(k)
  defp unit_key(%{key: k}), do: to_string(k)

  defp has_runtime_source?(templates),
    do: function_exported?(templates, :runtime_source, 1) or function_exported?(templates, :runtime_source, 0)

  defp compile_runtime_bc!(config, cache, key, merged_opts, profile) do
    rt_key = key.({:runtime_bc_v2, profile})

    rt_src = fn ->
      if function_exported?(config.templates, :runtime_source, 1),
        do: config.templates.runtime_source(profile),
        else: config.templates.runtime_source()
    end

    rt_opts =
      unit_options(config, cache, merged_opts)
      |> Keyword.merge(
        format: :bitcode,
        opt_level: 0,
        ir_opt_level: 0,
        machine_opt_level: 0,
        lower: & &1
      )

    [rt_unit] = LLVMIR.compile_units!([{"runtime", rt_key, rt_src}], rt_opts)
    rt_unit
  end

  defp resolve_lto_partitions(opts, max_conc) do
    case Keyword.get(opts, :lto_partitions, :auto) do
      :auto -> min(max_conc, 4)
      n when is_integer(n) and n > 0 -> n
      other -> raise ArgumentError, ":lto_partitions must be :auto or a positive integer, got: #{inspect(other)}"
    end
  end

  defp build_program_report(config, functions, meta, compiled, object_paths) do
    %{
      program: meta.digest,
      symbol: meta.symbol,
      compiler: meta.compiler,
      target: target_descriptor(),
      profile: to_string(meta.profile),
      elapsed_ms: elapsed(meta.start),
      analysis:
        if(function_exported?(config.analysis, :compilation_summary, 1),
          do: Enum.map(functions, &{&1["identity"], config.analysis.compilation_summary(&1)}) |> Map.new(),
          else: %{}
        ),
      units: Enum.map(compiled, &[&1.id, unit_report(&1, 0.0)]),
      objects: object_paths
    }
  end

  defp build_per_unit(config, functions, symbol, key) do
    base_keys = Enum.map(functions, key)

    leaves =
      Enum.zip_with(functions, base_keys, &if(config.analysis.bounded_leaf?(&1), do: "#{config.unit_prefix}#{&2}_leaf"))

    leaf_table = List.to_tuple(leaves)

    fn_units =
      Enum.zip_with(functions, base_keys, fn function, base ->
        dependencies = config.leaf_dependencies.(function, leaf_table)
        digest = if dependencies == [], do: base, else: key.({function, dependencies})
        name = config.unit_prefix <> digest
        symbols = Enum.map(dependencies, &elem(&1, 1))
        function = Map.put(function, "leaf_symbol", config.unit_prefix <> base <> "_leaf")
        {function["identity"], digest, &config.builder.build_unit_module!(&1, function, name, leaves, symbols)}
      end)

    {names, keys} = Enum.unzip(Enum.map(fn_units, fn {_, k, _} -> {config.unit_prefix <> k, k} end))
    dispatch = {"dispatch", key.({symbol, keys}), &config.builder.build_dispatch_module!(&1, symbol, names, leaves)}
    exports = [symbol | for({l, i} <- Enum.with_index(leaves), is_binary(l), do: "#{symbol}_kernel_v1_#{i}")]
    {fn_units ++ [dispatch], exports}
  end

  defp build_lto_units(config, ssa, functions, symbol, key, opts) do
    cond do
      function_exported?(config.builder, :build_lto_units, 4) ->
        config.builder.build_lto_units(ssa, symbol, key, opts)

      function_exported?(config.builder, :build_lto_units, 3) ->
        config.builder.build_lto_units(ssa, symbol, key)

      true ->
        build_per_unit(config, functions, symbol, key)
    end
  end

  defp link_lto_units!(bc_units, lto_key, exports, cache, config, opts, partitions, max_threads) do
    dir = Path.join([cache, "objects", lto_key])
    manifest = Path.join(dir, "manifest.json")

    case read_cached_lto_parts(dir, manifest) do
      {:ok, paths, total_bytes} ->
        {lto_unit(lto_key, hd(paths), total_bytes, true, %{}), paths}

      :miss ->
        lto_opts =
          Keyword.merge(
            [
              opt_level: level(config, opts),
              pic: true,
              exports: exports,
              partitions: partitions,
              max_threads: max_threads,
              return_metrics: true
            ],
            Keyword.take(opts, @object_options)
          )

        {:ok, objects, metrics} =
          bc_units
          |> Enum.uniq_by(& &1.key)
          |> Enum.map(& &1.object)
          |> LLVMIR.link_and_compile_objects(lto_opts)

        {paths, total_bytes} = write_lto_parts!(dir, manifest, lto_key, objects)
        {lto_unit(lto_key, hd(paths), total_bytes, false, metrics), paths}
    end
  end

  defp lto_unit(key, path, size_bytes, cached?, metrics),
    do: %{
      id: "lto",
      key: key,
      path: path,
      object: <<>>,
      size_bytes: size_bytes,
      cached?: cached?,
      metrics: metrics,
      metadata: %{}
    }

  defp write_lto_parts!(dir, manifest, lto_key, objects) do
    File.mkdir_p!(dir)

    part_meta =
      objects
      |> Enum.with_index()
      |> Enum.map(fn {bytes, idx} ->
        name = "#{lto_key}_p#{idx}.o"
        path = Path.join(dir, name)
        ArtifactCache.write_atomic!(path, bytes)
        {path, %{"file" => name, "sha256" => sha256(bytes), "size_bytes" => byte_size(bytes)}}
      end)

    paths = Enum.map(part_meta, &elem(&1, 0))
    parts = Enum.map(part_meta, &elem(&1, 1))
    total_bytes = Enum.reduce(objects, 0, &(&2 + byte_size(&1)))

    ArtifactCache.write_atomic!(
      manifest,
      JSON.encode!(%{id: "lto", key: lto_key, parts: parts, size_bytes: total_bytes, metadata: %{}})
    )

    {paths, total_bytes}
  end

  defp read_cached_lto_parts(dir, manifest) do
    with {:ok, json} <- File.read(manifest),
         {:ok, %{"parts" => [_ | _] = parts}} <- JSON.decode(json),
         {:ok, paths, total} <- verify_cached_lto_parts(dir, parts) do
      {:ok, Enum.reverse(paths), total}
    else
      _ -> :miss
    end
  end

  defp verify_cached_lto_parts(dir, parts) do
    Enum.reduce_while(parts, {:ok, [], 0}, &verify_cached_lto_part(dir, &1, &2))
  end

  defp verify_cached_lto_part(dir, %{"file" => file, "sha256" => digest}, {:ok, paths, total}) do
    path = Path.join(dir, file)

    with {:ok, bytes} <- File.read(path),
         true <- sha256(bytes) == digest do
      {:cont, {:ok, [path | paths], total + byte_size(bytes)}}
    else
      _ -> {:halt, :miss}
    end
  end

  defp verify_cached_lto_part(_dir, _entry, _acc), do: {:halt, :miss}

  defp unit_report(unit, elapsed) do
    metrics = unit.metrics || %{}

    phases =
      for phase <- @metrics, into: %{"peak_rss_bytes" => 0} do
        key = :"#{phase}_ns"

        {"#{if phase == :opt, do: :optimize, else: phase}_ms",
         Map.get(metrics, key, Map.get(metrics, "#{key}", 0)) / 1.0e6}
      end

    phases =
      case Map.get(metrics, :split_ns) do
        ns when is_number(ns) -> Map.put(phases, "split_ms", ns / 1.0e6)
        _ -> phases
      end

    %{
      "key" => unit.key,
      "cache_hit" => unit.cached?,
      "elapsed_ms" => elapsed,
      "object_bytes" => Map.get(unit, :size_bytes, byte_size(unit.object)),
      "build" => phases
    }
  end

  defp compile_unit!(config, cache, key, source, opts) do
    [unit] = LLVMIR.compile_units!([{key, key, source}], unit_options(config, cache, opts))
    unit
  end

  defp unit_options(config, cache, opts) do
    extra =
      Keyword.take(
        opts,
        ~w(ir_opt_level machine_opt_level pass_pipeline inliner_threshold merge_functions call_graph_profile slp_vectorization loop_vectorization format)a
      )

    verifier = Keyword.get(opts, :verifier, Map.get(config, :verifier, true))

    dissolve = Keyword.get(opts, :dissolve, :auto)

    [
      cache_dir: cache,
      lower:
        Keyword.get(
          opts,
          :lower,
          &lower_guest!(config, &1, Keyword.get(opts, :import_runtime, true), verifier, dissolve)
        ),
      passes: Keyword.get(opts, :passes, config.passes),
      pass_opts: [verifier: verifier],
      opt_level: level(config, opts),
      pic: true,
      max_concurrency: opts[:max_concurrency] || Beaver.Parallel.default_concurrency()
    ] ++ extra
  end

  defp level(config, opts), do: config.profiles[opts[:profile]] || opts[:opt_level] || 2

  defp lower_guest!(config, module, import_runtime?, verifier, dissolve),
    do:
      module
      |> config.templates.ensure_declarations!()
      |> config.patterns.lower!(import_runtime: import_runtime?, verify: verifier, dissolve: dissolve)

  defp run_passes!(config, module) do
    verifier = Map.get(config, :verifier, true)
    Enum.reduce(config.passes, module, &Composer.append(&2, &1)) |> Composer.run!(verifier: verifier)
  end

  defp as_llvm(config, module, opts),
    do: if(opts[:already_llvm], do: module, else: lower_to_llvm!(config, module, opts))

  defp now, do: System.monotonic_time(:nanosecond)
  defp elapsed(start), do: (now() - start) / 1.0e6
end
