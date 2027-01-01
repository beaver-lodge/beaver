defmodule Beaver.Build.Image do
  @moduledoc "Cached image plans over caller-supplied preparation, analysis, compilation, linking and manifest policies."
  alias Beaver.Build.{ArtifactCache, Plan}

  def plan(source, output, opts, policy) do
    Plan.new()
    |> Plan.stage(:read, [], fn _ -> read(source, opts, policy) end)
    |> Plan.stage(:analyze, [:read], &analyze(&1.read, opts, policy))
    |> Plan.stage(:compile, [:read, :analyze], &compile(&1.read, &1.analyze, opts, policy))
    |> Plan.stage(:link, [:read, :compile], &link(&1.read, &1.compile, opts, policy))
    |> Plan.stage(:publish, [:read, :analyze, :compile, :link], &publish(&1, output, policy))
  end

  defp read(source, opts, policy) do
    programs = policy.prepare.(source)
    backend = resolve_backend!(opts)
    cache = resolve_dir(opts[:cache_dir], policy.cache_env, Path.expand("tmp/image-cache"))
    profile = opts[:profile] || :balanced
    compiler = opts[:compiler_id] || policy.compiler_id.(profile)
    analysis_id = resolve_analysis_id(policy, profile, compiler)
    source_digest = ArtifactCache.digest(JSON.encode!(programs))
    metadata = resolve_metadata(policy.metadata, programs)
    key = ArtifactCache.digest(JSON.encode!([metadata["version"], source_digest, compiler, backend]))
    bundle = ArtifactCache.bundle(Path.join([cache, "images", key]), policy.manifest, policy.checksum)
    native_cache = resolve_dir(opts[:native_cache_dir], policy.native_cache_env, Path.join(cache, "native"))
    caches = %{analysis_cache: Path.join(cache, "analysis"), native_cache: native_cache}

    identity = %{
      programs: programs,
      backend: backend,
      compiler: compiler,
      analysis_id: analysis_id,
      source: source_digest,
      key: key
    }

    bundle |> Map.merge(caches) |> Map.merge(identity) |> Map.put(:metadata, metadata)
  end

  defp resolve_backend!(opts) do
    backend = opts |> Keyword.get(:backend, :llvm) |> to_string() |> String.downcase()
    unless backend in ~w(llvm llvm_lite interp), do: raise(ArgumentError, "unsupported image backend: #{backend}")
    backend
  end

  defp resolve_dir(explicit, env_var, default), do: explicit || System.get_env(env_var) || default

  defp resolve_analysis_id(policy, profile, compiler) do
    case policy[:analysis_id] do
      nil -> compiler
      fun -> fun.(profile)
    end
  end

  defp resolve_metadata(fun, programs) when is_function(fun, 1), do: fun.(programs)
  defp resolve_metadata(fun, _programs), do: fun.()

  defp analyze(%{cached: cached}, _, _) when not is_nil(cached), do: %{programs: cached["programs"], count: 0}

  defp analyze(input, opts, policy) do
    concurrency = Beaver.Parallel.default_concurrency(opts)

    {programs, count} =
      ArtifactCache.map_json!(
        input.programs,
        input.analysis_cache,
        input.analysis_id,
        policy.ready?,
        policy.analyze,
        max_concurrency: concurrency,
        weight: &program_weight/1
      )

    %{programs: programs, count: count}
  end

  defp compile(%{cached: cached}, _, _, _) when not is_nil(cached), do: []
  defp compile(%{backend: "interp"}, _, _, _), do: []

  defp compile(input, analysis, opts, policy) do
    options = Keyword.merge(opts, cache_dir: input.native_cache, compiler_id: input.compiler)

    case policy[:compile_batch] do
      batch_fun when is_function(batch_fun, 2) ->
        batch_fun.(analysis.programs, options)

      nil ->
        programs = analysis.programs
        total_conc = Beaver.Parallel.default_concurrency(options)

        if length(programs) > 1 and total_conc > 1 do
          prog_conc = min(length(programs), total_conc)
          per_prog = max(1, div(total_conc, prog_conc))
          per_opts = Keyword.put(options, :max_concurrency, per_prog)

          Beaver.Parallel.map!(
            programs,
            &policy.compile.(&1, per_opts),
            max_concurrency: prog_conc,
            weight: &program_weight/1,
            tagged: false
          )
        else
          Enum.map(programs, &policy.compile.(&1, options))
        end
    end
  end

  defp program_weight(%{"code" => %{"functions" => fns}}) when is_list(fns), do: length(fns)
  defp program_weight(%{"ssa" => %{"functions" => fns}}) when is_list(fns), do: length(fns)
  defp program_weight(_), do: 1

  defp link(%{cached: cached}, _, _, _) when not is_nil(cached), do: cached["artifact"]
  defp link(%{backend: "interp"}, _, _, _), do: %{"backend" => "interp"}

  defp link(input, reports, opts, policy) do
    objects = reports |> Enum.flat_map(& &1.objects) |> Enum.uniq() |> Enum.sort()
    library = policy.link.(objects, input.directory, "program-#{input.key}", opts)

    %{
      "backend" => "llvm",
      "library" => Path.basename(library),
      "sha256" => ArtifactCache.digest(File.read!(library)),
      "target" => policy.target.(),
      "symbols" => Enum.map(reports, & &1.symbol)
    }
  end

  defp publish(%{read: input, analyze: analysis, compile: compilation, link: artifact}, output, policy) do
    manifest =
      input.cached ||
        Map.merge(input.metadata, %{
          "identity" => policy.identity_prefix <> input.key,
          "compiler" => input.compiler,
          "source" => input.source,
          "artifact" => artifact,
          "programs" => Map.get(policy, :export, &Function.identity/1).(analysis.programs)
        })

    artifacts = if name = artifact["library"], do: [{name, artifact["sha256"]}], else: []
    image = ArtifactCache.publish_bundle!(input, output, manifest, artifacts)

    report = %{
      "identity" => manifest["identity"],
      "backend" => artifact["backend"],
      "image" => image,
      "image_cache_hit" => not is_nil(input.cached),
      "analyzed_programs" => analysis.count,
      "compilation" => Enum.map(compilation, &Map.delete(&1, :objects))
    }

    Map.merge(report, policy.report.(manifest))
  end
end
