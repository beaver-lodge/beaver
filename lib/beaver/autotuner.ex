defmodule Beaver.Autotuner do
  @moduledoc """
  OTP-native bounded parallel & distributed autotuner for Beaver 2.0
  (RFC 0001 Decision D & Phase 3).

  Evaluates candidate compiler configurations (e.g., `Beaver.LLVM.Lite` pass/opt
  levels or `BeaverMLIR.Schedule` GPU tile/warp grids) concurrently under a
  `Task.Supervisor` with:

  - Bounded concurrency (`Beaver.Parallel.default_concurrency/1`)
  - Optional distributed BEAM node round-robin dispatch (`nodes: [node(), ...]`)
  - Per-candidate timeout circuit breaking (`Task.shutdown(task, :brutal_kill)`)
  - Crash & exception isolation (failed candidates yield structured `%Beaver.Build.Diagnostic{}`)
  - Deterministic digest-verified caching via `Beaver.Build.ArtifactCache`
  - Deterministic leaderboard & JSON report generation
  """

  alias Beaver.Build.{ArtifactCache, Diagnostic}
  alias Beaver.{Core, Parallel}
  alias Beaver.LLVM.Lite

  @type candidate_result :: %{
          index: non_neg_integer(),
          config: term(),
          status: :ok | :timeout | :error,
          score: number() | nil,
          metrics: map(),
          cached?: boolean(),
          elapsed_ns: non_neg_integer(),
          node: node(),
          error: Diagnostic.t() | nil
        }

  @type report :: %{
          objective: :minimize | :maximize,
          best: candidate_result() | nil,
          ranked: [candidate_result()],
          results: [candidate_result()],
          summary: %{
            total: non_neg_integer(),
            ok: non_neg_integer(),
            cache_hits: non_neg_integer(),
            timeouts: non_neg_integer(),
            failures: non_neg_integer(),
            elapsed_ms: non_neg_integer()
          }
        }

  @doc """
  Evaluates `candidates` using `evaluator.(candidate)` under bounded concurrency,
  returning a deterministic autotuning report.

  `evaluator` must return one of:
  - `{:ok, score}` where `score` is a number
  - `{:ok, score, metrics_map}`
  - `{:error, %Beaver.Build.Diagnostic{} | term()}`

  Options:
  - `:max_concurrency` - max concurrent candidate tasks (defaults to `Beaver.Parallel.default_concurrency/1`)
  - `:timeout_ms` - per-candidate circuit-breaker timeout in ms (default `10_000`)
  - `:nodes` - list of target BEAM nodes for round-robin dispatch (default `[node()]`)
  - `:task_supervisor` - existing `Task.Supervisor` pid or registered name (optional)
  - `:objective` - `:minimize` (default) or `:maximize`
  - `:cache_dir` - directory for `Beaver.Build.ArtifactCache` persistent JSON caching (optional)
  - `:cache_key` - problem/revision term mixed into cache digests (default `"default"`)
  """
  @spec tune(Enumerable.t(), (term() -> term()), keyword()) :: report()
  def tune(candidates, evaluator, opts \\ []) when is_function(evaluator, 1) and is_list(opts) do
    t0 = System.monotonic_time(:millisecond)
    list = Enum.to_list(candidates)
    objective = normalize_objective(Keyword.get(opts, :objective, :minimize))
    timeout_ms = Keyword.get(opts, :timeout_ms, 10_000)
    max_concurrency = Parallel.default_concurrency(opts)
    nodes = normalize_nodes(Keyword.get(opts, :nodes, [node()]))
    cache_ctx = build_cache_ctx(opts)

    raw_results =
      case list do
        [] ->
          []

        _ ->
          with_task_supervisor(Keyword.get(opts, :task_supervisor), fn sup ->
            ctx = %{
              sup: sup,
              evaluator: evaluator,
              timeout_ms: timeout_ms,
              max_concurrency: min(max_concurrency, length(list)),
              nodes: nodes,
              cache: cache_ctx
            }

            run_pool(Enum.with_index(list), ctx)
          end)
      end

    build_report(raw_results, objective, System.monotonic_time(:millisecond) - t0)
  end

  @doc """
  End-to-end Beaver 2.0 autotuning helper over MoonBit `Beaver.Core` + `Beaver.LLVM.Lite`.

  Emits LLVM IR once per unique `optimize` flag via `Beaver.Core`, then autotunes
  `configs` (e.g., `[%{opt_level: 0}, %{opt_level: 1}, %{opt_level: 2}, %{opt_level: 3}]`)
  through `Beaver.LLVM.Lite.compile_object/3`.

  Options:
  - `:score_by` - `:code_size` (default), `:compile_ns`, or a 3-arity function
    `(obj_bytes, metrics, config) -> number()`
  - `:core_worker` / `:llvm_worker` - reuse existing worker pids/names (optional)
  - `:llvm_lib` - explicit `libLLVM` path passed to `Beaver.LLVM.Lite` if starting a worker
  - Plus all `tune/3` options (`:max_concurrency`, `:timeout_ms`, `:cache_dir`, `:cache_key`, `:objective`)
  """
  @spec tune_llvm_lite(binary() | map(), [map()], keyword()) :: {:ok, report()} | {:error, Diagnostic.t()}
  def tune_llvm_lite(bvir_or_mod, configs, opts \\ []) when is_list(configs) and is_list(opts) do
    bvir = if is_binary(bvir_or_mod), do: bvir_or_mod, else: Core.BVIR.encode(bvir_or_mod)
    score_by = Keyword.get(opts, :score_by, :code_size)

    with_workers(opts, fn core_worker, llvm_worker ->
      do_tune_llvm_lite(core_worker, llvm_worker, bvir, configs, score_by, opts)
    end)
  end

  defp do_tune_llvm_lite(core_worker, llvm_worker, bvir, configs, score_by, opts) do
    with {:ok, ir_by_opt} <- emit_ir_variants(core_worker, bvir, configs) do
      tune_opts =
        opts
        |> Keyword.put_new(:cache_key, {:llvm_lite, ArtifactCache.digest(bvir), score_by_key(score_by)})
        |> Keyword.take([:max_concurrency, :timeout_ms, :nodes, :task_supervisor, :objective, :cache_dir, :cache_key])

      evaluator = fn config -> eval_llvm_config(llvm_worker, ir_by_opt, config, score_by) end
      {:ok, tune(configs, evaluator, tune_opts)}
    end
  end

  @doc "Encodes an autotuner report into deterministic JSON for CI artifacts or dashboards."
  @spec format_report(report()) :: String.t()
  def format_report(report) when is_map(report) do
    %{
      "objective" => Atom.to_string(report.objective),
      "summary" => stringify_keys(report.summary),
      "best" => if(report.best, do: encode_result(report.best), else: nil),
      "ranked" => Enum.map(report.ranked, &encode_result/1),
      "results" => Enum.map(report.results, &encode_result/1)
    }
    |> JSON.encode!()
  end

  # --- Bounded Task.Supervisor pool with per-candidate timeout & crash isolation ---

  defp run_pool(indexed_candidates, ctx) do
    {cached_done, to_run} = partition_cached(indexed_candidates, ctx.cache)
    state = %{pending: to_run, active: %{}, done: cached_done, ctx: ctx}
    state |> fill_slots() |> collect_loop() |> Enum.sort_by(& &1.index)
  end

  defp partition_cached(indexed, nil), do: {[], indexed}

  defp partition_cached(indexed, cache_ctx) do
    Enum.split_with(indexed, fn {config, _idx} ->
      cache_hit?(cache_ctx, config)
    end)
    |> then(fn {hits, misses} ->
      hit_results = Enum.map(hits, fn {config, idx} -> read_cached_result(cache_ctx, config, idx) end)
      {hit_results, misses}
    end)
  end

  defp fill_slots(%{pending: []} = state), do: state

  defp fill_slots(%{active: active, ctx: %{max_concurrency: max_c}} = state)
       when map_size(active) >= max_c,
       do: state

  defp fill_slots(%{pending: [{config, idx} | rest], active: active, ctx: ctx} = state) do
    target_node = Enum.at(ctx.nodes, rem(idx, length(ctx.nodes)))
    t0 = System.monotonic_time(:nanosecond)
    task = start_candidate_task(ctx.sup, target_node, ctx.evaluator, config)
    timer = Process.send_after(self(), {:candidate_timeout, task.ref}, ctx.timeout_ms)

    entry = %{index: idx, config: config, task: task, node: target_node, t0: t0, timer: timer}
    fill_slots(%{state | pending: rest, active: Map.put(active, task.ref, entry)})
  end

  defp collect_loop(%{active: active, done: done}) when map_size(active) == 0, do: done

  defp collect_loop(%{active: active, done: done, ctx: ctx} = state) do
    receive do
      {ref, raw_return} when is_map_key(active, ref) ->
        {entry, rest_active} = Map.pop!(active, ref)
        cleanup_entry(entry, true)
        result = normalize_return(entry, raw_return, ctx.cache)
        %{state | active: rest_active, done: [result | done]} |> fill_slots() |> collect_loop()

      {:DOWN, ref, :process, _pid, reason} when is_map_key(active, ref) ->
        {entry, rest_active} = Map.pop!(active, ref)
        cleanup_entry(entry, false)
        result = crashed_result(entry, reason)
        %{state | active: rest_active, done: [result | done]} |> fill_slots() |> collect_loop()

      {:candidate_timeout, ref} when is_map_key(active, ref) ->
        {entry, rest_active} = Map.pop!(active, ref)
        _ = Task.shutdown(entry.task, :brutal_kill)
        flush_ref(ref)
        result = timeout_result(entry, ctx.timeout_ms)
        %{state | active: rest_active, done: [result | done]} |> fill_slots() |> collect_loop()

      {:candidate_timeout, _stale_ref} ->
        collect_loop(state)
    end
  end

  defp start_candidate_task(sup, target_node, evaluator, config) do
    if target_node == node() do
      Task.Supervisor.async_nolink(sup, fn -> evaluator.(config) end)
    else
      Task.Supervisor.async_nolink({sup, target_node}, fn -> evaluator.(config) end)
    end
  end

  defp cleanup_entry(%{task: %{ref: ref}, timer: timer}, demonitor?) do
    Process.cancel_timer(timer)
    if demonitor?, do: Process.demonitor(ref, [:flush])
    flush_timeout(ref)
  end

  defp flush_ref(ref) do
    receive do
      {^ref, _} -> flush_ref(ref)
      {:DOWN, ^ref, :process, _, _} -> flush_ref(ref)
    after
      0 -> :ok
    end
  end

  defp flush_timeout(ref) do
    receive do
      {:candidate_timeout, ^ref} -> :ok
    after
      0 -> :ok
    end
  end

  defp normalize_return(entry, {:ok, score}, cache_ctx) when is_number(score) do
    normalize_return(entry, {:ok, score, %{}}, cache_ctx)
  end

  defp normalize_return(entry, {:ok, score, metrics}, cache_ctx) when is_number(score) and is_map(metrics) do
    elapsed_ns = System.monotonic_time(:nanosecond) - entry.t0
    maybe_write_cache(cache_ctx, entry.config, score, metrics, elapsed_ns)

    %{
      index: entry.index,
      config: entry.config,
      status: :ok,
      score: score,
      metrics: metrics,
      cached?: false,
      elapsed_ns: elapsed_ns,
      node: entry.node,
      error: nil
    }
  end

  defp normalize_return(entry, {:error, %Diagnostic{} = diag}, _cache_ctx) do
    error_result(entry, diag)
  end

  defp normalize_return(entry, {:error, reason}, _cache_ctx) do
    diag = %Diagnostic{
      code: :candidate_failed,
      stage: :autotuner,
      message: format_reason(reason)
    }

    error_result(entry, diag)
  end

  defp normalize_return(entry, other, _cache_ctx) do
    diag = %Diagnostic{
      code: :invalid_evaluator_return,
      stage: :autotuner,
      message: "expected {:ok, score} | {:ok, score, metrics} | {:error, reason}, got: #{inspect(other)}"
    }

    error_result(entry, diag)
  end

  defp crashed_result(entry, reason) do
    diag = %Diagnostic{
      code: :candidate_crashed,
      stage: :autotuner,
      message: "candidate evaluation crashed: #{format_reason(reason)}"
    }

    error_result(entry, diag)
  end

  defp timeout_result(entry, timeout_ms) do
    diag = %Diagnostic{
      code: :timeout,
      stage: :autotuner,
      message: "candidate timed out after #{timeout_ms} ms and was terminated",
      details: %{timeout_ms: timeout_ms}
    }

    %{
      index: entry.index,
      config: entry.config,
      status: :timeout,
      score: nil,
      metrics: %{},
      cached?: false,
      elapsed_ns: System.monotonic_time(:nanosecond) - entry.t0,
      node: entry.node,
      error: diag
    }
  end

  defp error_result(entry, diag) do
    %{
      index: entry.index,
      config: entry.config,
      status: :error,
      score: nil,
      metrics: %{},
      cached?: false,
      elapsed_ns: System.monotonic_time(:nanosecond) - entry.t0,
      node: entry.node,
      error: diag
    }
  end

  # --- ArtifactCache integration ---

  defp build_cache_ctx(opts) do
    case Keyword.get(opts, :cache_dir) do
      nil -> nil
      dir when is_binary(dir) -> %{dir: dir, key: Keyword.get(opts, :cache_key, "default")}
    end
  end

  defp cache_paths(%{dir: dir, key: key}, config) do
    hash =
      {key, config}
      |> :erlang.term_to_binary([:deterministic])
      |> ArtifactCache.digest()

    base = Path.join(dir, hash)
    {base <> ".json", base <> ".sha256"}
  end

  defp cache_hit?(cache_ctx, config) do
    {data_path, sha_path} = cache_paths(cache_ctx, config)
    File.regular?(data_path) and File.regular?(sha_path)
  end

  defp read_cached_result(cache_ctx, config, idx) do
    {data_path, sha_path} = cache_paths(cache_ctx, config)
    cached = ArtifactCache.read_json!(data_path, sha_path)

    %{
      index: idx,
      config: config,
      status: :ok,
      score: Map.fetch!(cached, "score"),
      metrics: Map.get(cached, "metrics", %{}),
      cached?: true,
      elapsed_ns: Map.get(cached, "elapsed_ns", 0),
      node: node(),
      error: nil
    }
  end

  defp maybe_write_cache(nil, _config, _score, _metrics, _elapsed_ns), do: :ok

  defp maybe_write_cache(cache_ctx, config, score, metrics, elapsed_ns) do
    {data_path, sha_path} = cache_paths(cache_ctx, config)

    payload = %{
      "score" => score,
      "metrics" => sanitize_json(metrics),
      "elapsed_ns" => elapsed_ns
    }

    _ = ArtifactCache.write_json!(data_path, sha_path, payload)
    :ok
  end

  # --- Report assembly ---

  defp build_report(results, objective, elapsed_ms) do
    ranked =
      results
      |> Enum.filter(&(&1.status == :ok))
      |> Enum.sort_by(fn r ->
        sort_score = if objective == :maximize, do: -r.score, else: r.score
        {sort_score, r.index}
      end)

    %{
      objective: objective,
      best: List.first(ranked),
      ranked: ranked,
      results: results,
      summary: %{
        total: length(results),
        ok: length(ranked),
        cache_hits: Enum.count(results, & &1.cached?),
        timeouts: Enum.count(results, &(&1.status == :timeout)),
        failures: Enum.count(results, &(&1.status == :error)),
        elapsed_ms: elapsed_ms
      }
    }
  end

  # --- LLVM-Lite autotuning helpers ---

  defp with_workers(opts, fun) do
    {core_worker, stop_core?} = acquire_worker(opts[:core_worker], fn -> Core.start_link() end)

    llvm_start = fn ->
      llvm_opts = Keyword.take(opts, [:llvm_lib])
      Lite.start_link(llvm_opts)
    end

    {llvm_worker, stop_llvm?} = acquire_worker(opts[:llvm_worker], llvm_start)

    try do
      fun.(core_worker, llvm_worker)
    after
      if stop_llvm?, do: Lite.stop(llvm_worker)
      if stop_core?, do: Core.stop(core_worker)
    end
  end

  defp acquire_worker(nil, start_fn) do
    {:ok, pid} = start_fn.()
    {pid, true}
  end

  defp acquire_worker(existing, _start_fn), do: {existing, false}

  defp emit_ir_variants(core_worker, bvir, configs) do
    flags = configs |> Enum.map(&Map.get(&1, :core_optimize, true)) |> Enum.uniq()

    Enum.reduce_while(flags, {:ok, %{}}, fn opt_flag, {:ok, acc} ->
      case Core.emit_llvm_ir(core_worker, bvir, optimize: opt_flag) do
        {:ok, emitted} -> {:cont, {:ok, Map.put(acc, opt_flag, emitted)}}
        {:error, _} = err -> {:halt, err}
      end
    end)
  end

  defp eval_llvm_config(llvm_worker, ir_by_opt, config, score_by) do
    opt_flag = Map.get(config, :core_optimize, true)
    emitted = Map.fetch!(ir_by_opt, opt_flag)

    compile_opts =
      [
        opt_level: Map.get(config, :opt_level, 2),
        pic: Map.get(config, :pic, true),
        return_metrics: true
      ]
      |> maybe_put_opt(:pass_pipeline, Map.get(config, :pass_pipeline))
      |> maybe_put_opt(:triple, Map.get(config, :triple))

    case Lite.compile_object(llvm_worker, emitted.llvm_ir, compile_opts) do
      {:ok, obj_bytes, llvm_metrics} ->
        metrics =
          Map.merge(llvm_metrics, %{
            code_size: byte_size(obj_bytes),
            folded_ops: emitted.folded_ops,
            removed_dead_ops: emitted.removed_dead_ops
          })

        {:ok, compute_score(score_by, obj_bytes, metrics, config), metrics}

      {:error, _} = err ->
        err
    end
  end

  defp compute_score(:code_size, obj_bytes, _metrics, _config), do: byte_size(obj_bytes)

  defp compute_score(:compile_ns, _obj_bytes, metrics, _config) do
    Map.get(metrics, :parse_ns, 0) + Map.get(metrics, :opt_ns, 0) + Map.get(metrics, :codegen_ns, 0)
  end

  defp compute_score(fun, obj_bytes, metrics, config) when is_function(fun, 3) do
    fun.(obj_bytes, metrics, config)
  end

  defp score_by_key(fun) when is_function(fun, 3), do: :custom_fn
  defp score_by_key(atom) when is_atom(atom), do: atom

  defp maybe_put_opt(opts, _key, nil), do: opts
  defp maybe_put_opt(opts, key, val), do: Keyword.put(opts, key, val)

  # --- General helpers ---

  defp with_task_supervisor(nil, fun) do
    {:ok, sup} = Task.Supervisor.start_link()

    try do
      fun.(sup)
    after
      if Process.alive?(sup), do: Supervisor.stop(sup, :normal)
    end
  end

  defp with_task_supervisor(existing, fun), do: fun.(existing)

  defp normalize_objective(:minimize), do: :minimize
  defp normalize_objective(:maximize), do: :maximize

  defp normalize_objective(other) do
    raise ArgumentError, ":objective must be :minimize or :maximize, got: #{inspect(other)}"
  end

  defp normalize_nodes([]), do: [node()]
  defp normalize_nodes(nodes) when is_list(nodes), do: nodes

  defp format_reason(reason) when is_binary(reason), do: reason
  defp format_reason(reason), do: inspect(reason)

  defp encode_result(r) do
    %{
      "index" => r.index,
      "config" => sanitize_json(r.config),
      "status" => Atom.to_string(r.status),
      "score" => r.score,
      "metrics" => sanitize_json(r.metrics),
      "cached" => r.cached?,
      "elapsed_ns" => r.elapsed_ns,
      "node" => Atom.to_string(r.node),
      "error" => encode_error(r.error)
    }
  end

  defp encode_error(nil), do: nil

  defp encode_error(%Diagnostic{} = d) do
    %{
      "code" => Atom.to_string(d.code),
      "stage" => Atom.to_string(d.stage),
      "message" => d.message
    }
  end

  defp stringify_keys(map) when is_map(map) do
    Map.new(map, fn {k, v} -> {to_string(k), v} end)
  end

  defp sanitize_json(v) when is_binary(v) or is_number(v) or is_boolean(v) or is_nil(v), do: v
  defp sanitize_json(v) when is_atom(v), do: Atom.to_string(v)
  defp sanitize_json(v) when is_list(v), do: Enum.map(v, &sanitize_json/1)

  defp sanitize_json(%{__struct__: _} = struct) do
    struct |> Map.from_struct() |> sanitize_json()
  end

  defp sanitize_json(map) when is_map(map) do
    Map.new(map, fn {k, v} -> {to_string(k), sanitize_json(v)} end)
  end

  defp sanitize_json(other), do: inspect(other)
end
