defmodule Beaver.Debug.Bisect do
  @moduledoc """
  Automated binary-search bisection for MLIR pass pipelines and action-traced
  transformations.

  - `bisect_pipeline/2,3` clones the input IR on each probe and binary-searches
    the shortest pass prefix of a `Beaver.Composer` pipeline that violates a
    predicate (default: `Beaver.MLIR.verify/1`), isolating the exact culprit pass
    without mutating the caller's IR.
  - `bisect_actions/4` uses `Beaver.MLIR.ActionTracing` `:limit` counters to
    binary-search the exact N-th MLIR action (for example `"pass-execution"` or
    `"apply-pattern"`) where an invariant transitions from passing to failing.
  """

  alias Beaver.{Composer, MLIR}
  alias Beaver.MLIR.{ActionTracing, CAPI, Context, Diagnostic, Operation}
  alias Beaver.MLIR.Transform.FixedPoint

  defmodule PipelineResult do
    @moduledoc "Result of `Beaver.Debug.Bisect.bisect_pipeline/2,3`."
    alias Beaver.Debug.Bisect
    @enforce_keys [:status, :total_passes, :probes]
    defstruct [
      :status,
      :failing_index,
      :failing_pass,
      :total_passes,
      :probes,
      :failure,
      :before_ir,
      :after_ir
    ]

    @type status() :: :found | :never_fails | :fails_initially
    @type t() :: %__MODULE__{
            status: status(),
            failing_index: non_neg_integer() | nil,
            failing_pass: String.t() | nil,
            total_passes: non_neg_integer(),
            probes: non_neg_integer(),
            failure: term(),
            before_ir: String.t() | nil,
            after_ir: String.t() | nil
          }

    @doc "Converts the pipeline bisection result into a JSON-encodable map."
    @spec to_map(t()) :: map()
    def to_map(%__MODULE__{} = result) do
      %{
        "status" => Atom.to_string(result.status),
        "failing_index" => result.failing_index,
        "failing_pass" => result.failing_pass,
        "total_passes" => result.total_passes,
        "probes" => result.probes,
        "failure" => Bisect.json_safe(result.failure),
        "before_ir" => result.before_ir,
        "after_ir" => result.after_ir
      }
    end
  end

  defmodule ActionResult do
    @moduledoc "Result of `Beaver.Debug.Bisect.bisect_actions/4`."
    alias Beaver.Debug.Bisect
    @enforce_keys [:status, :tag, :total_actions, :probes]
    defstruct [
      :status,
      :tag,
      :total_actions,
      :failing_action_index,
      :failing_action,
      :probes,
      :failure
    ]

    @type status() :: :found | :never_fails | :fails_initially | :no_actions
    @type t() :: %__MODULE__{
            status: status(),
            tag: String.t(),
            total_actions: non_neg_integer(),
            failing_action_index: non_neg_integer() | nil,
            failing_action: map() | nil,
            probes: non_neg_integer(),
            failure: term()
          }

    @doc "Converts the action bisection result into a JSON-encodable map."
    @spec to_map(t()) :: map()
    def to_map(%__MODULE__{} = result) do
      %{
        "status" => Atom.to_string(result.status),
        "tag" => result.tag,
        "total_actions" => result.total_actions,
        "failing_action_index" => result.failing_action_index,
        "failing_action" => result.failing_action,
        "probes" => result.probes,
        "failure" => Bisect.json_safe(result.failure)
      }
    end
  end

  @type predicate_outcome() :: :ok | true | :error | false | {:error, term()} | {:fail, term()}
  @type pipeline_predicate() :: (Operation.t() -> predicate_outcome())

  @doc """
  Binary-searches `composer.passes` to isolate the first pass whose execution
  causes `predicate.(op)` (or pass execution itself) to fail.

  Does not mutate `composer.op`; every probe runs on a cloned operation that is
  destroyed immediately afterward.

  Options:
  - `:execution` - `:native` (default) or `:beam`.
  - `:verifier` - forwarded to `Beaver.Composer.run/2` (default `true`).
  - `:max_ir_lines` - line cap for `before_ir` and `after_ir` snapshots (default `80`).
  """
  @spec bisect_pipeline(Composer.t()) :: PipelineResult.t()
  def bisect_pipeline(%Composer{} = composer), do: bisect_pipeline(composer, &default_verify_predicate/1, [])

  @spec bisect_pipeline(Composer.t(), keyword() | pipeline_predicate()) :: PipelineResult.t()
  def bisect_pipeline(%Composer{} = composer, opts) when is_list(opts),
    do: bisect_pipeline(composer, &default_verify_predicate/1, opts)

  def bisect_pipeline(%Composer{} = composer, predicate) when is_function(predicate, 1),
    do: bisect_pipeline(composer, predicate, [])

  @spec bisect_pipeline(Composer.t(), pipeline_predicate(), keyword()) :: PipelineResult.t()
  def bisect_pipeline(%Composer{} = composer, predicate, opts)
      when is_function(predicate, 1) and is_list(opts) do
    if is_nil(composer.op),
      do: raise(ArgumentError, "bisect_pipeline requires a Composer with an IR operation/module")

    opts = Keyword.validate!(opts, execution: :native, verifier: true, max_ir_lines: 80)
    root_op = Operation.from_module(composer.op)
    passes = composer.passes
    total = length(passes)

    env = %{
      composer: composer,
      root_op: root_op,
      passes: passes,
      labels: Enum.map(passes, &pass_label/1),
      predicate: predicate,
      run_opts: Keyword.take(opts, [:execution, :verifier]),
      max_lines: opts[:max_ir_lines]
    }

    case probe_prefix(env, []) do
      {:fail, reason, after_ir} ->
        %PipelineResult{
          status: :fails_initially,
          total_passes: total,
          probes: 1,
          failure: reason,
          after_ir: after_ir
        }

      {:ok, initial_ir} ->
        if total == 0 do
          %PipelineResult{status: :never_fails, total_passes: 0, probes: 1}
        else
          bisect_pipeline_non_empty(env, initial_ir)
        end
    end
  end

  @doc """
  Binary-searches MLIR actions matching `tag` (for example `"pass-execution"` or
  `"apply-pattern"`) using `Beaver.MLIR.ActionTracing` `:limit` controls.

  `run_fn` is a 0-arity function that creates or clones fresh IR under `ctx`,
  runs the transformation, evaluates the invariant, cleans up its temporary IR,
  and returns `:ok | true` on pass or `:error | false | {:error, reason} | {:fail, reason}` on fail.
  """
  @spec bisect_actions(Context.t(), String.t(), (-> predicate_outcome()), keyword()) :: ActionResult.t()
  def bisect_actions(%Context{} = ctx, tag, run_fn, opts \\ [])
      when is_binary(tag) and is_function(run_fn, 0) and is_list(opts) do
    _opts = Keyword.validate!(opts, [])

    case probe_action_limit(ctx, tag, 0, run_fn) do
      {{:fail, reason}, _events} ->
        %ActionResult{status: :fails_initially, tag: tag, total_actions: 0, probes: 1, failure: reason}

      {:ok, _events} ->
        {full_outcome, full_events} = probe_action_limit(ctx, tag, nil, run_fn)
        before_events = Enum.filter(full_events, &(&1["phase"] == "before" and &1["tag"] == tag))
        total = length(before_events)

        case {full_outcome, total} do
          {:ok, _} ->
            %ActionResult{status: :never_fails, tag: tag, total_actions: total, probes: 2}

          {{:fail, reason}, 0} ->
            %ActionResult{status: :no_actions, tag: tag, total_actions: 0, probes: 2, failure: reason}

          {{:fail, reason}, _} ->
            action_env = %{ctx: ctx, tag: tag, run_fn: run_fn}
            state = search_action_limit(action_env, %{lo: 0, hi: total, probes: 2, failure: reason})
            idx = state.hi - 1

            %ActionResult{
              status: :found,
              tag: tag,
              total_actions: total,
              failing_action_index: idx,
              failing_action: Enum.at(before_events, idx),
              probes: state.probes,
              failure: state.failure
            }
        end
    end
  end

  @doc false
  def json_safe(map) when is_map(map) and not is_struct(map),
    do: Map.new(map, fn {k, v} -> {to_string(k), json_safe(v)} end)

  def json_safe(list) when is_list(list), do: Enum.map(list, &json_safe/1)
  def json_safe(v) when is_binary(v) or is_number(v) or is_boolean(v) or is_nil(v), do: v
  def json_safe(v) when is_atom(v), do: Atom.to_string(v)
  def json_safe(v), do: inspect(v)

  defp bisect_pipeline_non_empty(env, initial_ir) do
    total = length(env.passes)

    case probe_prefix(env, env.passes) do
      {:ok, _ir} ->
        %PipelineResult{status: :never_fails, total_passes: total, probes: 2}

      {:fail, full_reason, full_ir} ->
        init_state = %{
          lo: 0,
          hi: total,
          probes: 2,
          failure: full_reason,
          before_ir: initial_ir,
          after_ir: full_ir
        }

        state = search_prefix(env, init_state)
        failing_index = state.hi - 1

        %PipelineResult{
          status: :found,
          failing_index: failing_index,
          failing_pass: Enum.at(env.labels, failing_index),
          total_passes: total,
          probes: state.probes,
          failure: state.failure,
          before_ir: state.before_ir,
          after_ir: state.after_ir
        }
    end
  end

  defp search_prefix(_env, %{lo: lo, hi: hi} = state) when hi - lo <= 1, do: state

  defp search_prefix(env, %{lo: lo, hi: hi, probes: probes} = state) do
    mid = div(lo + hi, 2)
    prefix = Enum.take(env.passes, mid)

    next_state =
      case probe_prefix(env, prefix) do
        {:ok, mid_ir} ->
          %{state | lo: mid, probes: probes + 1, before_ir: mid_ir}

        {:fail, mid_reason, mid_ir} ->
          %{state | hi: mid, probes: probes + 1, failure: mid_reason, after_ir: mid_ir}
      end

    search_prefix(env, next_state)
  end

  defp probe_prefix(%{composer: %Composer{} = composer} = env, prefix) do
    clone = Operation.clone(env.root_op)

    try do
      run_result =
        if prefix == [] do
          {:ok, clone, []}
        else
          Composer.run(%Composer{composer | op: clone, passes: prefix}, env.run_opts)
        end

      evaluate_probe_result(run_result, clone, env)
    after
      Operation.destroy(clone)
    end
  end

  defp evaluate_probe_result({:error, diagnostics}, clone, env),
    do: {:fail, Diagnostic.to_maps(diagnostics), snapshot(clone, env.max_lines)}

  defp evaluate_probe_result({:ok, _op, _diagnostics}, clone, env) do
    case normalize_outcome(env.predicate.(clone)) do
      :ok -> {:ok, snapshot(clone, env.max_lines)}
      {:fail, reason} -> {:fail, reason, snapshot(clone, env.max_lines)}
    end
  end

  defp search_action_limit(_env, %{lo: lo, hi: hi} = state) when hi - lo <= 1, do: state

  defp search_action_limit(env, %{lo: lo, hi: hi, probes: probes} = state) do
    mid = div(lo + hi, 2)

    next_state =
      case probe_action_limit(env.ctx, env.tag, mid, env.run_fn) do
        {:ok, _events} -> %{state | lo: mid, probes: probes + 1}
        {{:fail, reason}, _events} -> %{state | hi: mid, probes: probes + 1, failure: reason}
      end

    search_action_limit(env, next_state)
  end

  defp probe_action_limit(ctx, tag, limit, run_fn) do
    attach_opts = [tags: [tag], drain_interval_ms: nil]
    attach_opts = if is_nil(limit), do: attach_opts, else: Keyword.put(attach_opts, :limit, %{tag => limit})
    session = ActionTracing.attach(ctx, attach_opts)

    try do
      outcome = normalize_outcome(run_fn.())
      events = ActionTracing.drain(session)
      {outcome, events}
    after
      ActionTracing.detach(session)
    end
  end

  defp default_verify_predicate(op) do
    case MLIR.verify(op) do
      {:ok, _} -> :ok
      {:error, diagnostics} -> {:fail, Diagnostic.to_maps(diagnostics)}
      :null -> {:fail, :null}
    end
  end

  defp normalize_outcome(:ok), do: :ok
  defp normalize_outcome(true), do: :ok
  defp normalize_outcome(:error), do: {:fail, :error}
  defp normalize_outcome(false), do: {:fail, false}
  defp normalize_outcome({:error, reason}), do: {:fail, reason}
  defp normalize_outcome({:fail, reason}), do: {:fail, reason}

  defp normalize_outcome(other),
    do: raise(ArgumentError, "invalid bisect predicate outcome: #{inspect(other)}")

  defp snapshot(op, max_lines) do
    case MLIR.to_string(op, generic: true) do
      text when is_binary(text) ->
        lines = String.split(text, "\n")

        if length(lines) > max_lines do
          kept = lines |> Enum.take(max_lines) |> Enum.join("\n")
          "#{kept}\n... (#{length(lines) - max_lines} more lines truncated)"
        else
          text
        end

      _ ->
        nil
    end
  end

  defp pass_label(str) when is_binary(str), do: str
  defp pass_label(%FixedPoint{name: name}), do: "fixed_point:#{name}"
  defp pass_label(%MLIR.Pass{} = pass), do: pass |> CAPI.beaverPassGetArgument() |> MLIR.to_string()

  defp pass_label({op_name, passes}) when is_binary(op_name) and is_list(passes),
    do: "nested(#{op_name}:#{length(passes)})"

  defp pass_label({arg, op_name, _fun}), do: "#{arg}@#{op_name}"
  defp pass_label(mod) when is_atom(mod), do: inspect(mod)
  defp pass_label(other), do: inspect(other)
end
