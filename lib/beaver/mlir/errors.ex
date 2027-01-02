defmodule Beaver.MLIR.ParseError do
  @moduledoc """
  Structured exception raised when parsing an MLIR type, attribute, or module fails.

  Carries the failing input string and structured `Beaver.MLIR.Diagnostic.Entry` diagnostics
  so callers and automated agents can inspect failures without scraping raw stderr.
  """
  alias Beaver.MLIR.Diagnostic

  defexception [:kind, :input, :reason, diagnostics: []]

  @type kind() :: :type | :attribute | :module
  @type t() :: %__MODULE__{
          kind: kind() | nil,
          input: String.t() | nil,
          reason: term(),
          diagnostics: [Diagnostic.Entry.t()]
        }

  @impl true
  def message(%__MODULE__{} = error) do
    kind = error.kind || :mlir
    prefix = "fail to parse #{kind}: #{inspect(error.input)}"
    prefix = if is_nil(error.reason), do: prefix, else: prefix <> " (#{inspect(error.reason)})"

    case error.diagnostics do
      [] -> prefix
      diagnostics -> Diagnostic.format(diagnostics, prefix)
    end
  end

  @doc "Converts the parse error into a JSON-encodable map."
  @spec to_map(t()) :: map()
  def to_map(%__MODULE__{} = error) do
    %{
      "error" => "parse_error",
      "kind" => error.kind && Atom.to_string(error.kind),
      "input" => error.input,
      "message" => message(error),
      "diagnostics" => Diagnostic.to_maps(error.diagnostics)
    }
  end
end

defmodule Beaver.MLIR.VerificationError do
  @moduledoc """
  Structured exception raised when `Beaver.MLIR.verify!/1` fails.

  Carries structured diagnostics, the offending operation name when identifiable, an optional
  ODS schema hint, and a bounded generic-format IR excerpt.
  """
  alias Beaver.MLIR.Diagnostic

  defexception [:operation, :ods_hint, :ir, :reason, diagnostics: []]

  @type t() :: %__MODULE__{
          operation: String.t() | nil,
          ods_hint: String.t() | nil,
          ir: String.t() | nil,
          reason: term(),
          diagnostics: [Diagnostic.Entry.t()]
        }

  @impl true
  def message(%__MODULE__{reason: :null}) do
    "MLIR operation verification failed because the operation is null. " <>
      "Maybe it is parsed from an ill-formed text format? Please have a look at the diagnostic output above by MLIR C++"
  end

  def message(%__MODULE__{} = error) do
    base =
      case error.diagnostics do
        [] -> "MLIR operation verification failed"
        diagnostics -> Diagnostic.format(diagnostics, "MLIR operation verification failed")
      end

    base
    |> append_section("ODS schema hint", error.ods_hint)
    |> append_section("IR excerpt (generic)", error.ir)
  end

  @doc "Converts the verification error into a JSON-encodable map."
  @spec to_map(t()) :: map()
  def to_map(%__MODULE__{} = error) do
    %{
      "error" => "verification_error",
      "operation" => error.operation,
      "ods_hint" => error.ods_hint,
      "ir" => error.ir,
      "message" => message(error),
      "diagnostics" => Diagnostic.to_maps(error.diagnostics)
    }
  end

  defp append_section(text, _label, nil), do: text
  defp append_section(text, _label, ""), do: text
  defp append_section(text, label, body), do: "#{text}\n\n#{label}:\n#{body}"
end
