alias Beaver.Native

defmodule Beaver.MLIR.Value do
  @moduledoc """
  MLIR SSA values: block arguments or operation results. Conditional use replacement traverses uses on a worker and
  dispatches predicates to the calling BEAM process through `Kinda.CallbackRuntime`.
  """
  alias Beaver.MLIR.CAPI
  alias Beaver.MLIR
  alias Kinda.CallbackRuntime
  use Kinda.ResourceKind, raw_module: Beaver.MLIR.CAPI.Raw, codec: Native
  def argument?(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_value_is_argument(ref)
  @doc "Returns whether the value is an operation result."
  def result?(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_value_is_result(ref)
  @doc "Returns the defining operation, or an error for a block argument."
  def owner(%__MODULE__{ref: ref}) do
    case CAPI.beaver_raw_value_owner(ref) do
      nil -> {:error, "not a result"}
      op -> {:ok, op}
    end
  end

  @doc "Returns the defining operation; raises for a block argument."
  def owner!(%__MODULE__{ref: ref}) do
    case CAPI.beaver_raw_value_owner(ref) do
      nil -> raise ArgumentError, "not a result"
      op -> op
    end
  end

  @doc "Returns the owning block of a block argument, or `{:error, reason}` for an operation result."
  @spec owner_block(t()) :: {:ok, MLIR.Block.t()} | {:error, String.t()}
  def owner_block(%__MODULE__{ref: ref}) do
    case CAPI.beaver_raw_value_owner_block(ref) do
      nil -> {:error, "not a block argument"}
      blk -> {:ok, blk}
    end
  end

  @doc "Returns the owning block of a block argument; raises for an operation result."
  @spec owner_block!(t()) :: MLIR.Block.t()
  def owner_block!(%__MODULE__{ref: ref}) do
    case CAPI.beaver_raw_value_owner_block(ref) do
      nil -> raise ArgumentError, "not a block argument"
      blk -> blk
    end
  end

  @doc "Returns the block where `value` is defined (owner block for block arguments, or parent block of defining op for results)."
  @spec parent_block(t()) :: MLIR.Block.t() | nil
  def parent_block(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_value_parent_block(ref)

  @doc "Returns the printed type string of `value` via a fast native path."
  @spec type_string(t()) :: String.t()
  def type_string(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_value_type_string(ref)

  @doc "Returns all operand uses of `value` as a list."
  @spec uses_list(t()) :: [MLIR.OpOperand.t()]
  def uses_list(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_value_uses(ref)

  @doc "Returns `true` if `value` has at least one use."
  @spec has_uses?(t()) :: boolean()
  def has_uses?(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_value_has_uses(ref)

  @doc "Returns the defining operation, or `nil` for a block argument."
  @spec defining_op(t()) :: MLIR.Operation.t() | nil
  def defining_op(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_value_owner(ref)

  @doc "Returns all operations that use `value` (one entry per operand use)."
  @spec users(t()) :: [MLIR.Operation.t()]
  def users(%__MODULE__{} = value) do
    value |> uses_list() |> Enum.map(&MLIR.OpOperand.owner/1)
  end

  @doc "Returns the number of operand uses of `value`."
  @spec use_count(t()) :: non_neg_integer()
  def use_count(%__MODULE__{} = value), do: value |> uses_list() |> length()

  @doc "Returns `true` if `value` has exactly one operand use."
  @spec has_one_use?(t()) :: boolean()
  def has_one_use?(%__MODULE__{} = value), do: match?([_], uses_list(value))

  @doc "Returns the unique user operation if `value` has exactly one use, otherwise `nil`."
  @spec single_user(t()) :: MLIR.Operation.t() | nil
  def single_user(%__MODULE__{} = value) do
    case uses_list(value) do
      [only] -> MLIR.OpOperand.owner(only)
      _ -> nil
    end
  end

  @doc "Returns `true` if every use of `value` belongs to `block`."
  @spec used_only_in_block?(t(), MLIR.Block.t()) :: boolean()
  def used_only_in_block?(%__MODULE__{} = value, %MLIR.Block{} = block) do
    target_id = MLIR.identity(block)

    Enum.all?(uses_list(value), fn use_op ->
      owner_block = use_op |> MLIR.OpOperand.owner() |> MLIR.Operation.block()
      owner_block != nil and MLIR.identity(owner_block) == target_id
    end)
  end

  @doc "Returns the value's type."
  defdelegate type(value), to: CAPI, as: :mlirValueGetType

  @doc "Updates `value`'s type in place (resolving string or deferred types) and returns `value`."
  @spec set_type(t(), MLIR.Type.t() | String.t() | Beaver.Deferred.t()) :: t()
  def set_type(%__MODULE__{} = value, type) do
    resolved =
      case type do
        %MLIR.Type{} = t -> t
        s when is_binary(s) -> MLIR.Type.get(s, ctx: MLIR.context(value))
        other -> Beaver.Deferred.resolve(other, MLIR.context(value))
      end

    :ok = CAPI.mlirValueSetType(value, resolved)
    value
  end

  @doc "Returns the source location carried by this value."
  defdelegate location(value), to: CAPI, as: :mlirValueGetLocation

  @doc """
  Sets a block argument's location and returns the value. Operation results inherit their operation's location and
  cannot be set independently.
  """
  @spec set_location(t(), MLIR.Location.source()) :: t()
  def set_location(%__MODULE__{} = value, loc) do
    unless argument?(value), do: raise(ArgumentError, "only block argument locations can be set")
    loc = MLIR.Location.resolve(loc, MLIR.context(value))
    :ok = CAPI.mlirBlockArgumentSetLocation(value, loc)
    value
  end

  @doc """
  Replaces uses whose `MLIR.OpOperand` predicate returns `true` on the calling BEAM process. Native traversal waits
  outside the scheduler through Kinda's callback runtime. Both values must share a context with thread-safe locking.
  Exceptions are re-raised with their stacktrace after traversal stops; replacements already accepted remain
  applied.
  """
  @spec replace_uses_with_if(t(), t(), (MLIR.OpOperand.t() -> boolean())) :: :ok
  def replace_uses_with_if(%__MODULE__{} = from, %__MODULE__{ref: replacement}, predicate)
      when is_function(predicate, 1) do
    id =
      CAPI.beaver_raw_execution_worker(MLIR.context(from).ref, :replace_uses, {from.ref, replacement, predicate}, false)

    await_conditional_replacement(id, nil)
  end

  defp await_conditional_replacement(id, exception) do
    receive do
      {:filter, token, {^id, predicate}, _dispatcher, op_operand_ref} ->
        outcome =
          CallbackRuntime.invoke(
            token,
            fn -> invoke_replace_predicate(predicate, op_operand_ref, exception) end,
            &CAPI.beaver_raw_callback_reply/2
          )

        await_conditional_replacement(id, exception || callback_exception(outcome))

      {^id, {{:ok, :ok}, nil}} ->
        finish_conditional_replacement(exception)

      {^id, {{:error, reason}, nil}} ->
        finish_conditional_replacement(
          exception || {:exception, :error, RuntimeError.exception(Atom.to_string(reason)), []}
        )
    end
  end

  defp invoke_replace_predicate(_predicate, _op_operand_ref, exception)
       when not is_nil(exception), do: {:error, :aborted}

  defp invoke_replace_predicate(predicate, op_operand_ref, nil) do
    op_operand = Native.check!(op_operand_ref)

    case predicate.(op_operand) do
      true -> {:ok, :replace}
      false -> {:error, :keep}
      other -> raise ArgumentError, "replacement predicate must return a boolean, got: #{inspect(other)}"
    end
  end

  defp callback_exception({:exception, _kind, _reason, _stacktrace} = exception), do: exception
  defp callback_exception(_outcome), do: nil
  defp finish_conditional_replacement(nil), do: :ok

  defp finish_conditional_replacement({:exception, kind, reason, stacktrace}),
    do: :erlang.raise(kind, reason, stacktrace)
end
