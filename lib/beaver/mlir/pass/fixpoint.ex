defmodule Beaver.MLIR.Pass.Fixpoint do
  @moduledoc """
  Fixpoint orchestrator for Elixir-side MLIR transformation passes.

  Repeatedly runs an ordered sequence of passes until a complete iteration produces zero changes
  or `:max_iters` is reached, with optional per-pass IR verification and timing reports.

  Each pass entry may be `{name, fun}` or `fun` (arity 1 receiving `ir`). A pass callback may
  return:
  - `boolean()` (`true` = changed, `false` = unchanged)
  - `:changed` | `:unchanged`
  - `{boolean() | :changed | :unchanged, next_ir}`
  """

  alias Beaver.MLIR

  @type pass_result() :: boolean() | :changed | :unchanged | {boolean() | :changed | :unchanged, term()}
  @type pass_fun() :: (term() -> pass_result())
  @type pass_spec() :: pass_fun() | {atom() | String.t(), pass_fun()}

  @doc """
  Runs `passes` on `ir` until convergence or `:max_iters`.

  Options:
  - `:max_iters` - maximum number of fixpoint rounds (default `8`).
  - `:verify_each?` - call `Beaver.MLIR.verify!/1` after every pass that reports a change (default `false`).
  - `:verify_final?` - call `Beaver.MLIR.verify!/1` once after convergence (default `false`).
  - `:return_report?` - return `{ir, report}` instead of `ir` (default `false`).
  """
  @spec run!(term(), [pass_spec()], keyword()) :: term() | {term(), map()}
  def run!(ir, passes, opts \\ []) when is_list(passes) and is_list(opts) do
    max_iters = validate_max_iters!(Keyword.get(opts, :max_iters, 8))
    verify_each? = Keyword.get(opts, :verify_each?, false)
    verify_final? = Keyword.get(opts, :verify_final?, false)
    return_report? = Keyword.get(opts, :return_report?, false)

    named_passes = normalize_passes(passes)
    init_stats = Map.new(named_passes, fn {name, _} -> {name, %{name: name, runs: 0, changes: 0, elapsed_us: 0}} end)
    started = System.monotonic_time(:microsecond)

    {final_ir, iters, converged?, total_changes, stats} =
      iterate(ir, named_passes, 0, max_iters, 0, init_stats, verify_each?)

    if verify_final?, do: MLIR.verify!(final_ir)

    if return_report? do
      total_ms = (System.monotonic_time(:microsecond) - started) / 1000.0
      pass_list = Enum.map(named_passes, fn {name, _} -> format_pass_stat(Map.fetch!(stats, name)) end)

      report = %{
        iterations: iters,
        converged?: converged?,
        total_changes: total_changes,
        total_ms: total_ms,
        passes: pass_list
      }

      {final_ir, report}
    else
      final_ir
    end
  end

  defp validate_max_iters!(n) when is_integer(n) and n > 0, do: n

  defp validate_max_iters!(other),
    do: raise(ArgumentError, ":max_iters must be a positive integer, got: #{inspect(other)}")

  defp normalize_passes(passes) do
    passes
    |> Enum.with_index()
    |> Enum.map(fn
      {{name, fun}, _idx} when is_function(fun, 1) -> {name, fun}
      {fun, idx} when is_function(fun, 1) -> {:"pass_#{idx}", fun}
      {other, _idx} -> raise ArgumentError, "invalid fixpoint pass specification: #{inspect(other)}"
    end)
  end

  defp iterate(ir, _passes, iter, max_iters, total_changes, stats, _verify_each?) when iter >= max_iters do
    {ir, iter, false, total_changes, stats}
  end

  defp iterate(ir, passes, iter, max_iters, total_changes, stats, verify_each?) do
    {next_ir, round_changes, next_stats} = run_round(ir, passes, stats, verify_each?)

    if round_changes == 0 do
      {next_ir, iter + 1, true, total_changes, next_stats}
    else
      iterate(next_ir, passes, iter + 1, max_iters, total_changes + round_changes, next_stats, verify_each?)
    end
  end

  defp run_round(ir, passes, stats, verify_each?) do
    Enum.reduce(passes, {ir, 0, stats}, fn {name, fun}, {cur_ir, changes, acc_stats} ->
      t0 = System.monotonic_time(:microsecond)
      {changed?, next_ir} = decode_pass_result(fun.(cur_ir), cur_ir)
      dt = System.monotonic_time(:microsecond) - t0

      if changed? and verify_each?, do: MLIR.verify!(next_ir)
      delta = if changed?, do: 1, else: 0
      updated_stats = update_pass_stat(acc_stats, name, delta, dt)
      {next_ir, changes + delta, updated_stats}
    end)
  end

  defp decode_pass_result(true, cur_ir), do: {true, cur_ir}
  defp decode_pass_result(false, cur_ir), do: {false, cur_ir}
  defp decode_pass_result(:changed, cur_ir), do: {true, cur_ir}
  defp decode_pass_result(:unchanged, cur_ir), do: {false, cur_ir}
  defp decode_pass_result({flag, next_ir}, _cur_ir) when flag in [true, :changed], do: {true, next_ir}
  defp decode_pass_result({flag, next_ir}, _cur_ir) when flag in [false, :unchanged], do: {false, next_ir}

  defp decode_pass_result(other, _cur_ir) do
    raise ArgumentError, "invalid fixpoint pass return value: #{inspect(other)}"
  end

  defp update_pass_stat(stats, name, delta, dt) do
    Map.update!(stats, name, fn s ->
      %{s | runs: s.runs + 1, changes: s.changes + delta, elapsed_us: s.elapsed_us + dt}
    end)
  end

  defp format_pass_stat(%{name: name, runs: runs, changes: changes, elapsed_us: us}) do
    %{name: name, runs: runs, changes: changes, elapsed_ms: us / 1000.0}
  end
end
