defmodule Beaver.Parallel do
  @moduledoc """
  Bounded parallel execution primitives for MLIR and LLVM compilation, modeled after Modular/Mojo's
  `Support/Compiler/Threading.h` and `SplitPlanner`:

  - Single unified concurrency policy (`default_concurrency/1`) respecting `:max_concurrency`,
    `BEAVER_MAX_CONCURRENCY`, `BTT_NATIVE_JOBS`, and `:beaver` application config so compilation
    never oversubscribes interactive hosts.
  - Deterministic input-order results with optional **LPT (Longest Processing Time first)** makespan
    scheduling (`weight: fn item -> number end`), launching the heaviest compilation units first while
    restoring original order on completion.
  - Thread-count-independent interleaved chunking (`map_chunks/3`, `kMaxParallelChunks = 512`) so
    reductions produce identical results across core counts.
  """

  @max_parallel_chunks 512

  @doc """
  Resolves the bounded concurrency limit for compilation work.

  Precedence:
  1. `opts[:max_concurrency]` (positive integer)
  2. `BEAVER_MAX_CONCURRENCY` or `BTT_NATIVE_JOBS` environment variable
  3. `Application.get_env(:beaver, :max_concurrency)`
  4. Half of `System.schedulers_online/0`, clamped to `2..8` (at least 1 on 1-core hosts).
  """
  @spec default_concurrency(keyword()) :: pos_integer()
  def default_concurrency(opts \\ []) when is_list(opts) do
    case Keyword.get(opts, :max_concurrency) do
      n when is_integer(n) and n > 0 ->
        n

      nil ->
        env_concurrency() || app_concurrency() || host_default_concurrency()

      other ->
        raise ArgumentError, ":max_concurrency must be a positive integer, got: #{inspect(other)}"
    end
  end

  defp env_concurrency do
    case System.get_env("BEAVER_MAX_CONCURRENCY") || System.get_env("BTT_NATIVE_JOBS") do
      nil ->
        nil

      raw ->
        case Integer.parse(String.trim(raw)) do
          {n, ""} when n > 0 -> n
          _ -> nil
        end
    end
  end

  defp app_concurrency do
    case Application.get_env(:beaver, :max_concurrency) do
      n when is_integer(n) and n > 0 -> n
      _ -> nil
    end
  end

  defp host_default_concurrency do
    sched = System.schedulers_online()
    if sched <= 1, do: 1, else: min(max(div(sched, 2), 2), 8)
  end

  @doc """
  Maps `items` through `fun` concurrently under a bounded worker limit, returning `{:ok, results}`
  in original input order or `{:error, reason}` on the first failure.

  `fun` may return `{:ok, value}` / `{:error, reason}` (when `tagged: true`, the default) or raw
  values (when `tagged: false`).

  Options:
  - `:max_concurrency` - maximum parallel tasks (defaults to `default_concurrency/0`).
  - `:weight` - optional `fn item -> number end` for Mojo-style LPT (largest-first) scheduling.
  - `:tagged` - when `true` (default), expects `{:ok, v} | {:error, r}` from `fun`; when `false`,
    wraps every return value as `{:ok, v}`.
  - `:timeout` - per-task timeout (default `:infinity`).
  """
  @spec map(Enumerable.t(), (term() -> term()), keyword()) :: {:ok, [term()]} | {:error, term()}
  def map(items, fun, opts \\ []) when is_function(fun, 1) and is_list(opts) do
    list = Enum.to_list(items)
    concurrency = default_concurrency(opts)
    tagged? = Keyword.get(opts, :tagged, true)
    weight_fn = Keyword.get(opts, :weight)
    timeout = Keyword.get(opts, :timeout, :infinity)

    cond do
      list == [] -> {:ok, []}
      concurrency == 1 or match?([_], list) -> run_sequential(list, fun, tagged?)
      true -> run_parallel(list, fun, concurrency, tagged?, weight_fn, timeout)
    end
  end

  defp run_parallel(list, fun, concurrency, tagged?, weight_fn, timeout) do
    scheduled = schedule_items(list, weight_fn)
    worker = fn {item, idx} -> {idx, invoke_worker(item, fun, tagged?)} end

    scheduled
    |> Task.async_stream(worker,
      max_concurrency: min(concurrency, length(list)),
      ordered: false,
      timeout: timeout
    )
    |> collect_parallel_results()
  end

  defp schedule_items(list, weight_fn) when is_function(weight_fn, 1) do
    list |> Enum.with_index() |> Enum.sort_by(fn {item, idx} -> {-weight_fn.(item), idx} end)
  end

  defp schedule_items(list, _weight_fn), do: Enum.with_index(list)

  defp invoke_worker(item, fun, tagged?) do
    raw = fun.(item)
    if tagged?, do: raw, else: {:ok, raw}
  rescue
    e -> {:error, {e, __STACKTRACE__}}
  end

  defp collect_parallel_results(stream) do
    stream
    |> Enum.reduce_while({:ok, []}, fn
      {:ok, {idx, {:ok, value}}}, {:ok, acc} -> {:cont, {:ok, [{idx, value} | acc]}}
      {:ok, {_idx, {:error, reason}}}, _acc -> {:halt, {:error, reason}}
      {:exit, reason}, _acc -> {:halt, {:error, reason}}
    end)
    |> case do
      {:ok, pairs} -> {:ok, pairs |> Enum.sort_by(&elem(&1, 0)) |> Enum.map(&elem(&1, 1))}
      {:error, _} = err -> err
    end
  end

  @doc "Maps `items` concurrently (untagged `fun`), raising on error."
  @spec map!(Enumerable.t(), (term() -> term()), keyword()) :: [term()]
  def map!(items, fun, opts \\ []) when is_function(fun, 1) and is_list(opts) do
    case map(items, fun, Keyword.put_new(opts, :tagged, false)) do
      {:ok, results} -> results
      {:error, {exception, stacktrace}} when is_exception(exception) -> reraise(exception, stacktrace)
      {:error, reason} -> raise RuntimeError, "parallel map failed: #{inspect(reason)}"
    end
  end

  @doc "Runs `fun` over `items` concurrently for side effects, returning `:ok`."
  @spec each!(Enumerable.t(), (term() -> any()), keyword()) :: :ok
  def each!(items, fun, opts \\ []) when is_function(fun, 1) and is_list(opts) do
    _ = map!(items, fun, opts)
    :ok
  end

  @doc """
  Interleaved strided-chunk parallel map (modeled after Mojo's `parallelMapChunks` with
  `kMaxParallelChunks = 512`).

  Splits `items` into `n = min(length(items), max_chunks)` strided chunks where chunk `c` receives
  indices `c, c + n, c + 2n, ...`, calls `chunk_fun.(chunk_items)` concurrently, and returns the
  per-chunk results in deterministic chunk index order `0..(n - 1)`. Because chunk assignment depends
  only on `length(items)` and `max_chunks` (never on worker count), merging chunk results produces
  deterministic output regardless of thread count.
  """
  @spec map_chunks(Enumerable.t(), ([term()] -> term()), keyword()) :: [term()]
  def map_chunks(items, chunk_fun, opts \\ []) when is_function(chunk_fun, 1) and is_list(opts) do
    list = Enum.to_list(items)
    len = length(list)

    if len == 0 do
      []
    else
      max_chunks = Keyword.get(opts, :max_chunks, @max_parallel_chunks)

      unless is_integer(max_chunks) and max_chunks > 0,
        do: raise(ArgumentError, ":max_chunks must be a positive integer, got: #{inspect(max_chunks)}")

      num_chunks = min(len, max_chunks)
      buckets = :erlang.make_tuple(num_chunks, [])

      buckets =
        list
        |> Enum.with_index()
        |> Enum.reduce(buckets, fn {item, i}, acc ->
          c = rem(i, num_chunks)
          put_elem(acc, c, [item | elem(acc, c)])
        end)

      chunks = for c <- 0..(num_chunks - 1), do: Enum.reverse(elem(buckets, c))
      map!(chunks, chunk_fun, Keyword.put(opts, :tagged, false))
    end
  end

  defp run_sequential(list, fun, tagged?) do
    Enum.reduce_while(list, {:ok, []}, fn item, {:ok, acc} ->
      res = if tagged?, do: fun.(item), else: {:ok, fun.(item)}

      case res do
        {:ok, v} -> {:cont, {:ok, [v | acc]}}
        {:error, _} = err -> {:halt, err}
      end
    end)
    |> case do
      {:ok, acc} -> {:ok, Enum.reverse(acc)}
      err -> err
    end
  end
end
