defmodule Beaver.Build.Metrics do
  @moduledoc """
  Structured build-time, cache-hit, and artifact-size metrics derived from
  `Beaver.Build.Compiler` program reports.

  Provides a consistent, backend-agnostic summary for multi-objective profiling (compile latency,
  incremental cache hit rate, and native object/library size).
  """

  @phase_keys ~w(translate_ms optimize_ms codegen_ms split_ms emit_ms)

  @doc """
  Summarizes a single program report returned by `Beaver.Build.Compiler.compile_ssa_program!/3`.

  Options:
  - `:artifact_path` - optional linked output path whose on-disk byte size is recorded as `:artifact_bytes`.
  """
  @spec summarize_program(map(), keyword()) :: map()
  def summarize_program(report, opts \\ []) when is_map(report) and is_list(opts) do
    summarize_batch([report], opts)
  end

  @doc """
  Aggregates build metrics across a list of program reports returned by
  `Beaver.Build.Compiler.compile_ssa_programs!/3`.

  Options:
  - `:artifact_path` - optional linked output path whose on-disk byte size is recorded as `:artifact_bytes`.
  - `:wall_ms` - optional externally measured wall-clock milliseconds (defaults to sum of program `elapsed_ms`).
  """
  @spec summarize_batch([map()], keyword()) :: map()
  def summarize_batch(reports, opts \\ []) when is_list(reports) and is_list(opts) do
    units = Enum.flat_map(reports, &extract_unit_reports/1)
    units_total = length(units)
    cache_hits = Enum.count(units, &(&1["cache_hit"] == true))
    object_bytes = Enum.reduce(units, 0, &(&2 + (&1["object_bytes"] || 0)))

    elapsed_ms =
      Keyword.get_lazy(opts, :wall_ms, fn ->
        Enum.reduce(reports, 0.0, &(&2 + (&1[:elapsed_ms] || &1["elapsed_ms"] || 0.0)))
      end)

    phases = sum_phases(units)
    artifact_bytes = read_artifact_bytes(opts[:artifact_path])

    %{
      programs: length(reports),
      elapsed_ms: elapsed_ms,
      units_total: units_total,
      cache_hits: cache_hits,
      cache_misses: units_total - cache_hits,
      cache_hit_rate: if(units_total == 0, do: 0.0, else: cache_hits / units_total),
      object_bytes: object_bytes,
      artifact_bytes: artifact_bytes,
      phases: phases
    }
  end

  defp extract_unit_reports(report) do
    units = Map.get(report, :units) || Map.get(report, "units") || []

    Enum.map(units, fn
      [_id, detail] when is_map(detail) -> detail
      detail when is_map(detail) -> detail
    end)
  end

  defp sum_phases(units) do
    init = Map.new(@phase_keys, &{String.to_atom(&1), 0.0})
    Enum.reduce(units, init, &accumulate_unit_phases/2)
  end

  defp accumulate_unit_phases(unit, acc) do
    build = unit["build"] || %{}

    Enum.reduce(@phase_keys, acc, fn key, inner ->
      val = Map.get(build, key, 0.0)
      if is_number(val), do: Map.update!(inner, String.to_atom(key), &(&1 + val)), else: inner
    end)
  end

  defp read_artifact_bytes(nil), do: nil

  defp read_artifact_bytes(path) when is_binary(path) do
    case File.stat(path) do
      {:ok, %{size: size}} -> size
      _ -> nil
    end
  end
end
