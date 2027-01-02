defmodule Beaver.Composer.Trace do
  @moduledoc """
  Structured, capturable per-stage execution traces for `Beaver.Composer`.

  Unlike `Composer.run(print: true)` (which writes MLIR directly to native stderr),
  `Beaver.Composer.trace/2` records each stage's duration, deep structural
  fingerprint, operation count delta, structured diagnostics, optional optimization
  remarks, and bounded IR snapshots without flooding context windows.
  """

  alias Beaver.{Composer, MLIR, Walker}
  alias Beaver.MLIR.{CAPI, Diagnostic, Operation, OptimizationRemarks}
  alias Beaver.MLIR.Transform.FixedPoint

  defmodule Step do
    @moduledoc "A single recorded stage in a `Beaver.Composer.Trace`."
    @enforce_keys [:index, :label, :status, :changed?, :duration_us]
    defstruct [
      :index,
      :label,
      :status,
      :changed?,
      :duration_us,
      :fingerprint_before,
      :fingerprint_after,
      :op_count_before,
      :op_count_after,
      :before_ir,
      :after_ir,
      diagnostics: []
    ]

    @type t() :: %__MODULE__{
            index: non_neg_integer(),
            label: String.t(),
            status: :ok | :error,
            changed?: boolean(),
            duration_us: non_neg_integer(),
            fingerprint_before: non_neg_integer() | nil,
            fingerprint_after: non_neg_integer() | nil,
            op_count_before: non_neg_integer() | nil,
            op_count_after: non_neg_integer() | nil,
            before_ir: String.t() | nil,
            after_ir: String.t() | nil,
            diagnostics: [Diagnostic.Entry.t()]
          }

    @doc "Converts a trace step into a JSON-encodable map."
    @spec to_map(t()) :: map()
    def to_map(%__MODULE__{} = step) do
      %{
        "index" => step.index,
        "label" => step.label,
        "status" => Atom.to_string(step.status),
        "changed" => step.changed?,
        "duration_us" => step.duration_us,
        "fingerprint_before" => step.fingerprint_before,
        "fingerprint_after" => step.fingerprint_after,
        "op_count_before" => step.op_count_before,
        "op_count_after" => step.op_count_after,
        "before_ir" => step.before_ir,
        "after_ir" => step.after_ir,
        "diagnostics" => Diagnostic.to_maps(step.diagnostics)
      }
    end
  end

  @enforce_keys [:status, :ir, :changed?, :total_duration_us]
  defstruct [
    :status,
    :ir,
    :changed?,
    :total_duration_us,
    :failure_step,
    steps: [],
    diagnostics: [],
    remarks: []
  ]

  @type snapshot_mode() :: :on_failure | :changed | :all | :none
  @type t() :: %__MODULE__{
          status: :ok | :error,
          ir: Composer.operation(),
          changed?: boolean(),
          total_duration_us: non_neg_integer(),
          failure_step: non_neg_integer() | nil,
          steps: [Step.t()],
          diagnostics: [Diagnostic.Entry.t()],
          remarks: [map()]
        }

  @doc """
  Runs `composer` stage-by-stage and returns a `%Beaver.Composer.Trace{}`.

  Options:
  - `:execution` - `:native` (default) or `:beam`.
  - `:verifier` - `true` (default), `false`, or `:pipeline` (BEAM mode).
  - `:snapshot` - when to retain bounded IR snapshots per step: `:on_failure` (default),
    `:changed`, `:all`, or `:none`.
  - `:max_ir_lines` - line limit for retained IR snapshots (default `80`).
  - `:generic` - use generic MLIR syntax for success snapshots (default `false`; failure
    after-snapshots always fall back to generic printing for safety).
  - `:remarks` - when `true`, attaches `MLIR.OptimizationRemarks` around the trace and
    collects emitted remarks (default `false`).
  - `:analysis_session` - forwarded to `Beaver.Composer.run/2`.
  """
  @spec run(Composer.t() | Composer.operation(), keyword()) :: t()
  def run(composer_or_op, opts \\ []) when is_list(opts) do
    composer = Composer.new(composer_or_op)
    if is_nil(composer.op), do: raise(ArgumentError, "Composer.trace/2 requires an operation or module")

    opts =
      Keyword.validate!(opts,
        execution: :native,
        verifier: true,
        snapshot: :on_failure,
        max_ir_lines: 80,
        generic: false,
        remarks: false,
        analysis_session: nil
      )

    validate_snapshot!(opts[:snapshot])
    root_op = Operation.from_module(composer.op)
    ctx = composer.ctx || MLIR.context(root_op)
    remarks_ref = if opts[:remarks], do: OptimizationRemarks.attach(ctx), else: nil

    start_us = System.monotonic_time(:microsecond)

    try do
      {status, failure_step, steps, diagnostics} = run_steps(composer, root_op, opts)
      total_duration_us = max(System.monotonic_time(:microsecond) - start_us, 0)
      remarks = drain_remarks(ctx, remarks_ref)
      changed? = Enum.any?(steps, & &1.changed?)

      %__MODULE__{
        status: status,
        ir: composer.op,
        changed?: changed?,
        total_duration_us: total_duration_us,
        failure_step: failure_step,
        steps: steps,
        diagnostics: diagnostics,
        remarks: remarks
      }
    rescue
      exception ->
        if remarks_ref, do: OptimizationRemarks.finalize(ctx)
        reraise exception, __STACKTRACE__
    end
  end

  @doc "Converts a trace into a JSON-encodable map (omitting the opaque `:ir` handle)."
  @spec to_map(t()) :: map()
  def to_map(%__MODULE__{} = trace) do
    %{
      "status" => Atom.to_string(trace.status),
      "changed" => trace.changed?,
      "total_duration_us" => trace.total_duration_us,
      "failure_step" => trace.failure_step,
      "steps" => Enum.map(trace.steps, &Step.to_map/1),
      "diagnostics" => Diagnostic.to_maps(trace.diagnostics),
      "remarks" => trace.remarks
    }
  end

  defp run_steps(%Composer{} = composer, root_op, opts) do
    run_opts =
      opts
      |> Keyword.take([:execution, :verifier, :analysis_session])
      |> Enum.reject(fn {_k, v} -> is_nil(v) end)

    composer.passes
    |> Enum.with_index()
    |> Enum.reduce_while({:ok, nil, [], []}, fn {pass, index}, {:ok, nil, steps, diags} ->
      step = execute_step(composer, root_op, pass, index, run_opts, opts)
      next_steps = [step | steps]
      next_diags = diags ++ step.diagnostics

      if step.status == :ok do
        {:cont, {:ok, nil, next_steps, next_diags}}
      else
        {:halt, {:error, index, next_steps, next_diags}}
      end
    end)
    |> then(fn {status, failure_step, steps, diags} ->
      {status, failure_step, Enum.reverse(steps), diags}
    end)
  end

  defp execute_step(%Composer{} = composer, root_op, pass, index, run_opts, opts) do
    snapshot_mode = opts[:snapshot]
    max_lines = opts[:max_ir_lines]
    generic? = opts[:generic]

    label = pass_label(pass)
    fp_before = Operation.deep_fingerprint(root_op)
    count_before = root_op |> Walker.find_ops(:all) |> length()
    before_candidate = if snapshot_mode != :none, do: snapshot_ir(root_op, generic?, max_lines), else: nil

    step_start = System.monotonic_time(:microsecond)
    result = Composer.run(%Composer{composer | passes: [pass]}, run_opts)
    duration_us = max(System.monotonic_time(:microsecond) - step_start, 0)

    fp_after = Operation.deep_fingerprint(root_op)
    count_after = root_op |> Walker.find_ops(:all) |> length()
    changed? = fp_before != fp_after

    {status, raw_diags} =
      case result do
        {:ok, _op, raw} -> {:ok, raw}
        {:error, raw} -> {:error, raw}
      end

    {before_ir, after_ir} =
      select_snapshots(snapshot_mode, status, changed?, before_candidate, root_op, generic?, max_lines)

    %Step{
      index: index,
      label: label,
      status: status,
      changed?: changed?,
      duration_us: duration_us,
      fingerprint_before: fp_before,
      fingerprint_after: fp_after,
      op_count_before: count_before,
      op_count_after: count_after,
      before_ir: before_ir,
      after_ir: after_ir,
      diagnostics: Diagnostic.to_entries(raw_diags)
    }
  end

  defp select_snapshots(:none, _status, _changed?, _before, _op, _generic?, _max_lines), do: {nil, nil}

  defp select_snapshots(_mode, :error, _changed?, before_ir, op, _generic?, max_lines),
    do: {before_ir, snapshot_ir(op, true, max_lines)}

  defp select_snapshots(:all, :ok, _changed?, before_ir, op, generic?, max_lines),
    do: {before_ir, snapshot_ir(op, generic?, max_lines)}

  defp select_snapshots(:changed, :ok, true, before_ir, op, generic?, max_lines),
    do: {before_ir, snapshot_ir(op, generic?, max_lines)}

  defp select_snapshots(_mode, :ok, _changed?, _before, _op, _generic?, _max_lines), do: {nil, nil}

  defp snapshot_ir(op, generic?, max_lines) do
    case MLIR.to_string(op, generic: generic?) do
      text when is_binary(text) -> truncate_lines(text, max_lines)
      _ -> nil
    end
  end

  defp truncate_lines(text, max_lines) do
    lines = String.split(text, "\n")

    if length(lines) > max_lines do
      kept = lines |> Enum.take(max_lines) |> Enum.join("\n")
      "#{kept}\n... (#{length(lines) - max_lines} more lines truncated)"
    else
      text
    end
  end

  defp drain_remarks(_ctx, nil), do: []

  defp drain_remarks(ctx, ref) do
    OptimizationRemarks.finalize(ctx)
    OptimizationRemarks.drain(ref)
  end

  defp validate_snapshot!(mode) when mode in [:on_failure, :changed, :all, :none], do: :ok

  defp validate_snapshot!(other),
    do: raise(ArgumentError, "invalid :snapshot mode #{inspect(other)}, expected :on_failure, :changed, :all, or :none")

  defp pass_label(str) when is_binary(str), do: str
  defp pass_label(%FixedPoint{name: name}), do: "fixed_point:#{name}"
  defp pass_label(%MLIR.Pass{} = pass), do: pass |> CAPI.beaverPassGetArgument() |> MLIR.to_string()

  defp pass_label({op_name, passes}) when is_binary(op_name) and is_list(passes),
    do: "nested(#{op_name}:#{length(passes)})"

  defp pass_label({arg, op_name, _fun}), do: "#{arg}@#{op_name}"
  defp pass_label(mod) when is_atom(mod), do: inspect(mod)
  defp pass_label(other), do: inspect(other)
end
