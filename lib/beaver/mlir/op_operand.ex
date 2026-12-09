defmodule Beaver.MLIR.OpOperand do
  @moduledoc "This module defines functions working with MLIR #{__MODULE__ |> Module.split() |> List.last()}."
  use Kinda.ResourceKind, raw_module: Beaver.MLIR.CAPI.Raw, codec: Beaver.Native
  alias Beaver.MLIR
  alias Beaver.MLIR.CAPI
  @doc "Returns the operation that owns this operand use."
  @spec owner(t()) :: MLIR.Operation.t()
  def owner(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_op_operand_owner(ref)
  @doc "Returns the value currently referenced by this operand use."
  @spec value(t()) :: MLIR.Value.t()
  defdelegate value(op_operand), to: CAPI, as: :mlirOpOperandGetValue
  @doc "Returns the operand position within the owner operation."
  @spec operand_number(t()) :: non_neg_integer()
  def operand_number(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_op_operand_number(ref)
end
