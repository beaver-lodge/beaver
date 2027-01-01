defmodule Beaver.Build.Diagnostic do
  @moduledoc """
  Structured, JSON-serializable diagnostic returned by Beaver 2.0 out-of-proc workers
  and pluggable backends (`Beaver.LLVM.Lite`, `Beaver.Build.Worker`).
  """

  @enforce_keys [:code, :stage, :message]
  defstruct [:code, :stage, :message, details: %{}, recoverable: true]

  @type code() ::
          :invalid_arg
          | :lib_load_failed
          | :missing_symbol
          | :unsupported_version
          | :ir_parse_failed
          | :ir_verify_failed
          | :target_error
          | :passes_failed
          | :emit_failed
          | :io_error
          | :oom
          | :invalid_frame
          | :invalid_op
          | :forbidden
          | :timeout
          | :worker_crashed
          | :worker_spawn_failed
          | :protocol_error
          | :unknown_error

  @type t() :: %__MODULE__{
          code: code(),
          stage: atom(),
          message: String.t(),
          details: map(),
          recoverable: boolean()
        }

  @code_map %{
    "invalid_arg" => :invalid_arg,
    "lib_load_failed" => :lib_load_failed,
    "missing_symbol" => :missing_symbol,
    "unsupported_version" => :unsupported_version,
    "ir_parse_failed" => :ir_parse_failed,
    "ir_verify_failed" => :ir_verify_failed,
    "target_error" => :target_error,
    "passes_failed" => :passes_failed,
    "emit_failed" => :emit_failed,
    "io_error" => :io_error,
    "oom" => :oom,
    "invalid_frame" => :invalid_frame,
    "invalid_op" => :invalid_op,
    "forbidden" => :forbidden,
    "timeout" => :timeout,
    "worker_crashed" => :worker_crashed,
    "worker_spawn_failed" => :worker_spawn_failed,
    "protocol_error" => :protocol_error
  }

  @stage_map %{
    "llvm_lite" => :llvm_lite,
    "worker" => :worker,
    "core" => :core,
    "mlir" => :mlir,
    "build" => :build
  }

  @doc "Builds a `%Beaver.Build.Diagnostic{}` from a decoded JSON error map."
  @spec from_json(map()) :: t()
  def from_json(map) when is_map(map) do
    %__MODULE__{
      code: Map.get(@code_map, to_string(map["code"] || ""), :unknown_error),
      stage: Map.get(@stage_map, to_string(map["stage"] || ""), :worker),
      message: to_string(map["message"] || "unknown native error"),
      details: Map.get(map, "details", %{}),
      recoverable: Map.get(map, "recoverable", true)
    }
  end

  @doc "Converts a diagnostic into a plain JSON-encodable map."
  @spec to_map(t()) :: map()
  def to_map(%__MODULE__{} = diag) do
    %{
      "code" => Atom.to_string(diag.code),
      "stage" => Atom.to_string(diag.stage),
      "message" => diag.message,
      "details" => diag.details,
      "recoverable" => diag.recoverable
    }
  end

  @doc "Formats a diagnostic as a single human-readable line."
  @spec format(t()) :: String.t()
  def format(%__MODULE__{code: code, stage: stage, message: message}) do
    "[#{stage}/#{code}] #{message}"
  end
end
