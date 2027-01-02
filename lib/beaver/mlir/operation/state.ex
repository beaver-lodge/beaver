alias Beaver.MLIR.{Attribute, Location, Operation, StringRef, Type}
alias Beaver.{Changeset, Deferred, Native}

defmodule Beaver.MLIR.Operation.State do
  @moduledoc false

  use Kinda.ResourceKind, raw_module: Beaver.MLIR.CAPI.Raw, codec: Native

  alias Beaver.MLIR
  alias Beaver.MLIR.CAPI

  defp prepare(%Changeset{location: %Location{} = loc, context: nil} = changeset),
    do: %Changeset{changeset | context: MLIR.context(loc)}

  defp prepare(%Changeset{location: nil, context: ctx} = changeset) when not is_nil(ctx),
    do: %Changeset{changeset | location: Location.unknown(ctx: ctx)}

  defp prepare(%Changeset{location: %kind{} = loc, context: %MLIR.Context{} = ctx} = changeset)
       when kind in [Deferred, Location], do: %Changeset{changeset | location: Deferred.resolve(loc, ctx)}

  defp add_attributes(state, [], _op_name), do: state

  defp add_attributes(%Operation.State{} = state, attr_kw, op_name)
       when is_list(attr_kw) do
    ctx = CAPI.beaverOperationStateGetContext(state)

    attr_list =
      for {k, v} <- attr_kw do
        attr = resolve_attribute!(ctx, op_name, k, v)
        CAPI.mlirNamedAttributeGet(CAPI.mlirIdentifierGet(ctx, Atom.to_string(k)), attr)
      end

    add(state, attr_list, MLIR.NamedAttribute, :mlirOperationStateAddAttributes)
  end

  defp resolve_attribute!(ctx, _op_name, _k, v) when is_binary(v),
    do: Attribute.get(v, ctx: ctx)

  defp resolve_attribute!(_ctx, op_name, k, %Type{} = type) do
    if MLIR.null?(type),
      do: raise(ArgumentError, "null type passed for attribute #{inspect(k)} on #{op_name}")

    Attribute.type(type)
  end

  defp resolve_attribute!(_ctx, op_name, k, %Attribute{} = attr) do
    if MLIR.null?(attr),
      do: raise(ArgumentError, "null attribute passed for #{inspect(k)} on #{op_name}")

    attr
  end

  defp resolve_attribute!(_ctx, op_name, k, v),
    do: raise(ArgumentError, "attribute not supported on #{op_name}: #{inspect({k, v})}")

  defp add_results(%Operation.State{} = state, [], _op_name), do: state

  defp add_results(%Operation.State{} = state, :infer, _op_name),
    do: state |> tap(&CAPI.mlirOperationStateEnableResultTypeInference(Native.ptr(&1)))

  defp add_results(%Operation.State{} = state, types, op_name)
       when is_list(types) do
    context = CAPI.beaverOperationStateGetContext(state)

    types =
      types
      |> Enum.map(&Deferred.resolve(&1, context))
      |> Enum.map(&resolve_result_type!(context, op_name, &1))

    add(state, types, Type, :mlirOperationStateAddResults)
  end

  defp resolve_result_type!(context, _op_name, t) when is_binary(t), do: Type.get(t, ctx: context)

  defp resolve_result_type!(_context, op_name, %Type{} = t) do
    if MLIR.null?(t), do: raise(ArgumentError, "null result type passed to #{op_name}")
    t
  end

  defp resolve_result_type!(_context, op_name, other),
    do: raise(ArgumentError, "invalid result type on #{op_name}: #{inspect(other)}")

  defp add_regions(%Operation.State{} = state, empty) when empty in [[], nil], do: state

  defp add_regions(%Operation.State{} = state, regions) when is_list(regions) do
    Enum.each(regions, fn
      %MLIR.Region{} -> :ok
      other -> raise "not a region: #{inspect(other)}"
    end)

    add(state, regions, MLIR.Region, :mlirOperationStateAddOwnedRegions)
  end

  defp add(state, [], _kind, _function), do: state

  defp add(%Operation.State{} = state, values, kind, function) when is_list(values) do
    apply(CAPI, function, [Native.ptr(state), length(values), Native.array(values, kind)])
    state
  end

  @doc "Creates a new operation state in MLIR CAPI."
  def create(%Changeset{} = changeset) do
    changeset = changeset |> Changeset.reorder_operands() |> prepare()
    ctx = changeset.context || MLIR.context(changeset.location)

    CAPI.mlirIdentifierGet(ctx, StringRef.arg(changeset.name))
    |> CAPI.mlirIdentifierStr()
    |> CAPI.mlirOperationStateGet(changeset.location)
    |> add_attributes(changeset.attributes, changeset.name)
    |> add(changeset.operands, MLIR.Value, :mlirOperationStateAddOperands)
    |> add(changeset.successors, MLIR.Block, :mlirOperationStateAddSuccessors)
    |> add_regions(changeset.regions)
    |> add_results(changeset.results, changeset.name)
  end
end
