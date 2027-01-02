alias Beaver.MLIR.CAPI

defmodule Beaver.MLIR.Diagnostic do
  @moduledoc "This module provides functions to work with MLIR diagnostics."
  use Kinda.ResourceKind, raw_module: CAPI.Raw, codec: Beaver.Native
  alias Beaver.MLIR

  @mlir_severity_levels [:error, :warning, :note, :remark]

  defmodule Entry do
    @moduledoc "A structured, JSON-encodable representation of an MLIR diagnostic."
    @enforce_keys [:severity, :location, :message]
    defstruct [:severity, :location, :message, notes: []]

    @type t() :: %__MODULE__{
            severity: atom(),
            location: String.t(),
            message: String.t(),
            notes: [t()]
          }

    @doc "Converts a diagnostic entry and its nested notes into a JSON-encodable map."
    @spec to_map(t()) :: map()
    def to_map(%__MODULE__{} = entry) do
      %{
        "severity" => Atom.to_string(entry.severity),
        "location" => entry.location,
        "message" => entry.message,
        "notes" => Enum.map(entry.notes, &to_map/1)
      }
    end
  end

  @doc """
  Returns the severity level of a diagnostic.

  If the MLIR severity level is not recognized, it returns `:unknown`.
  """
  def severity(i) when is_integer(i), do: Enum.at(@mlir_severity_levels, i) || :unknown

  def severity(%__MODULE__{} = diagnostic),
    do: CAPI.mlirDiagnosticGetSeverity(diagnostic) |> Beaver.Native.to_term() |> severity()

  defdelegate detach(ctx, handler_id), to: CAPI, as: :mlirContextDetachDiagnosticHandler

  @doc "Converts diagnostic locations to strings so the tree is safe beyond context lifetime."
  def process(diagnostics) when is_list(diagnostics), do: Enum.map(diagnostics, &process_diagnostic/1)

  @doc "Converts raw diagnostic tuples or entries into structured `Beaver.MLIR.Diagnostic.Entry` structs."
  @spec to_entries(list()) :: [Entry.t()]
  def to_entries(diagnostics) when is_list(diagnostics), do: Enum.map(diagnostics, &to_entry/1)

  @doc "Converts raw diagnostic tuples or entries into JSON-encodable maps."
  @spec to_maps(list()) :: [map()]
  def to_maps(diagnostics) when is_list(diagnostics), do: diagnostics |> to_entries() |> Enum.map(&Entry.to_map/1)

  defp to_entry(%Entry{} = entry), do: entry

  defp to_entry({severity, loc, message, nested}) do
    %Entry{
      severity: normalize_severity(severity),
      location: normalize_location(loc),
      message: to_string(message),
      notes: Enum.map(nested, &to_entry/1)
    }
  end

  defp normalize_severity(s) when is_atom(s), do: s
  defp normalize_severity(i) when is_integer(i), do: severity(i)
  defp normalize_severity(_other), do: :unknown

  defp normalize_location(loc) when is_binary(loc), do: loc
  defp normalize_location(loc), do: MLIR.to_string(loc)

  defp process_diagnostic({severity, loc, message, nested}) do
    loc = normalize_location(loc)
    {severity, loc, message, Enum.map(nested, &process_diagnostic/1)}
  end

  def walk(%Entry{severity: severity, location: loc, message: message, notes: notes}, acc, fun),
    do: walk({severity, loc, message, notes}, acc, fun)

  def walk({_, _, _, []} = diagnostic, acc, fun), do: fun.(diagnostic, acc)

  def walk({_, _, _, nested} = diagnostic, acc, fun) do
    acc = fun.(diagnostic, acc)
    Enum.reduce(nested, acc, fn d, acc -> walk(d, acc, fun) end)
  end

  def format(diagnostics, prefix \\ "") do
    diagnostics
    |> Enum.reduce(prefix, fn diagnostic, acc ->
      {str, _} = walk(diagnostic, {acc, 0}, &format_diagnostic/2)
      str
    end)
  end

  defp format_diagnostic({_, loc, message, _}, {str, level}) do
    indent = String.duplicate(" ", level * 2)
    formatted_message = String.replace(message, ~r"\n", "\n#{indent}  ")
    {"#{str}\n#{indent}at #{loc}: #{formatted_message}", level + 1}
  end

  def emit(ctx, msg),
    do: MLIR.StringRef.with_ref(msg, &CAPI.mlirEmitError(ctx, MLIR.StringRef.data(&1)))
end
