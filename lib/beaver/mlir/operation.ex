alias Beaver.MLIR.{Attribute, CAPI, Location, StringRef}
alias Beaver.Native

defmodule Beaver.MLIR.Operation do
  @moduledoc "Creates, inspects and modifies MLIR operations."
  alias Beaver.MLIR
  alias __MODULE__.State
  alias Beaver.Changeset
  import CAPI
  @behaviour Access
  use Kinda.ResourceKind, raw_module: CAPI.Raw, codec: Native

  def create(%Beaver.SSA{} = ssa) do
    filler = if is_function(ssa.filler, 0), do: [ssa.filler], else: []
    changeset = %Changeset{name: ssa.op, location: ssa.loc || Location.unknown(), context: ssa.ctx}

    Enum.reduce(ssa.arguments ++ filler, changeset, &Changeset.add_argument(&2, &1))
    |> then(fn changeset -> Enum.reduce(ssa.results, changeset, &Changeset.add_result(&2, &1)) end)
    |> State.create()
    |> create()
    |> tap(&Beaver.MLIR.InsertionPoint.insert_operation(ssa.ip, &1))
  end

  def create(%Changeset{} = c), do: c |> State.create() |> create
  def create(%State{} = state), do: beaverOperationCreate(state)
  def results(%__MODULE__{} = op), do: Beaver.Walker.results(op)
  def results({:deferred, {_func_name, _arguments}} = deferred), do: deferred
  def name(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_op_name(ref)
  defdelegate location(op), to: CAPI, as: :mlirOperationGetLocation
  @doc "Sets an operation's location and returns the operation."
  @spec set_location(__MODULE__.t(), Location.source()) :: __MODULE__.t()
  def set_location(%__MODULE__{} = op, loc) do
    loc = Location.resolve(loc, MLIR.context(op))
    :ok = mlirOperationSetLocation(op, loc)
    op
  end

  defdelegate parent(op), to: CAPI, as: :mlirOperationGetParentOperation
  defdelegate destroy(op), to: CAPI, as: :mlirOperationDestroy
  defdelegate clone(op), to: CAPI, as: :mlirOperationClone
  @doc "Returns the block containing `op`, or `nil` if `op` is detached."
  @spec block(t()) :: MLIR.Block.t() | nil
  def block(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_op_block(ref)
  @doc "Returns the parent operation of `op`, or `nil` if `op` is top-level."
  @spec parent_op(t()) :: t() | nil
  def parent_op(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_op_parent(ref)
  @doc "Returns the next operation in the same block, or `nil` at the end of the block."
  @spec next_in_block(t()) :: t() | nil
  def next_in_block(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_op_next(ref)
  @doc "Returns the top-most ancestor operation containing `op` (or `op` itself if top-level)."
  @spec root(t()) :: t()
  def root(%__MODULE__{} = op) do
    case parent_op(op) do
      nil -> op
      parent -> root(parent)
    end
  end

  @doc "Returns the nearest enclosing operation (including `op`) that has a `SymbolTable`, or `nil`."
  @spec enclosing_symbol_table(t()) :: t() | nil
  def enclosing_symbol_table(%__MODULE__{} = op) do
    sym_table = mlirSymbolTableCreate(op)

    if MLIR.null?(sym_table) do
      case parent_op(op) do
        nil -> nil
        parent -> enclosing_symbol_table(parent)
      end
    else
      mlirSymbolTableDestroy(sym_table)
      op
    end
  end

  @doc """
  Copies attributes from `src` to `dst`, returning `dst`.

  Options: * `:only` - list of attribute names (atoms or strings) to include. * `:except` - list of attribute names
  (atoms or strings) to exclude.
  """
  @spec copy_attributes(t(), t(), keyword()) :: t()
  def copy_attributes(%__MODULE__{} = src, %__MODULE__{} = dst, opts \\ []) when is_list(opts) do
    only_set = opts[:only] && MapSet.new(opts[:only], &Kernel.to_string/1)
    except_set = MapSet.new(Keyword.get(opts, :except, []), &Kernel.to_string/1)

    for {id, attr} <- Beaver.Walker.attributes(src) do
      key = MLIR.to_string(id)

      if (is_nil(only_set) or MapSet.member?(only_set, key)) and not MapSet.member?(except_set, key) do
        put_attribute(dst, key, attr)
      end
    end

    dst
  end

  @doc "Returns all operation properties as an attribute, or nil if there are none."
  def properties(%__MODULE__{} = op), do: op |> beaverOperationGetProperties() |> nil_if_null()

  @doc """
  Replaces properties from their attribute representation, preserving discardable attributes. Failed conversion
  leaves the original properties unchanged.
  """
  def put_properties(%__MODULE__{} = op, properties) do
    ctx = MLIR.context(op)
    properties = Beaver.Deferred.resolve(properties, ctx)
    {result, diagnostics} = beaverOperationSetPropertiesWithDiagnostics(ctx, op, properties)
    if MLIR.LogicalResult.success?(result), do: {:ok, op}, else: {:error, diagnostics}
  end

  defdelegate result(op, pos), to: CAPI, as: :mlirOperationGetResult
  @typedoc "Options shared by structural equivalence and structural hashing."
  @type equivalence_option() ::
          {:ignore_locations, boolean()}
          | {:ignore_discardable_attributes, boolean()}
          | {:ignore_properties, boolean()}
          | {:ignore_commutativity, boolean()}
  @type equivalence_options() :: [equivalence_option()]
  @equivalence_flags %{
    ignore_locations: 1,
    ignore_discardable_attributes: 2,
    ignore_properties: 4,
    ignore_commutativity: 8
  }
  @doc """
  Tests structural equivalence, including locations, discardable attributes, properties and commutative operand
  ordering unless ignored via options. `ignore_commutativity: true` makes operand comparison order-sensitive,
  following MLIR's `IgnoreCommutativity` flag.
  """
  @spec equivalent?(__MODULE__.t(), __MODULE__.t(), equivalence_options()) :: boolean()
  def equivalent?(%__MODULE__{} = lhs, %__MODULE__{} = rhs, opts \\ []),
    do: mlirOperationIsStructurallyEquivalent(lhs, rhs, encode_equivalence_options(opts)) |> Native.to_term()

  @doc """
  Computes MLIR's structural hash using the options of `equivalent?/3`. Equivalent operations have equal hashes; the
  converse is not guaranteed. MLIR hashes external operands by identity and omits results and regions: use this for
  bucketing before equivalence checks, not as a content digest.
  """
  @spec structural_hash(__MODULE__.t(), equivalence_options()) :: non_neg_integer()
  def structural_hash(%__MODULE__{} = op, opts \\ []),
    do: beaverOperationStructuralHashValue(op, encode_equivalence_options(opts)) |> Native.to_term()

  @doc """
  Computes a fast deep structural fingerprint over an operation and all nested regions, blocks, SSA wiring, types and
  attributes. Optionally ignores a single root discardable attribute (e.g. a revision counter).
  """
  @spec deep_fingerprint(__MODULE__.t() | MLIR.Module.t(), String.t()) :: non_neg_integer()
  def deep_fingerprint(op_or_module, ignore_root_attr \\ "") do
    op = from_module(op_or_module)
    beaverOperationDeepFingerprint(op, MLIR.StringRef.create(ignore_root_attr)) |> Native.to_term()
  end

  defp encode_equivalence_options(opts) do
    unless Keyword.keyword?(opts), do: raise(ArgumentError, "operation equivalence options must be a keyword list")

    Enum.reduce(opts, 0, fn
      {key, enabled}, flags when is_map_key(@equivalence_flags, key) and is_boolean(enabled) ->
        if enabled, do: Bitwise.bor(flags, Map.fetch!(@equivalence_flags, key)), else: flags

      {key, enabled}, _flags when is_map_key(@equivalence_flags, key) ->
        raise ArgumentError, "expected a boolean for #{inspect(key)}, got: #{inspect(enabled)}"

      {key, _enabled}, _flags ->
        raise ArgumentError, "unsupported operation equivalence option: #{inspect(key)}"
    end)
  end

  def from_module(%MLIR.Module{} = module), do: mlirModuleGetOperation(module)
  def from_module(%__MODULE__{} = op), do: op
  defp normalize_results([result]), do: result
  defp normalize_results(results), do: results

  @doc """
  Evaluates SSA, returning the operation for zero results, the value for one, or a list for multiple results. `{:op,
  types}` additionally returns the operation, preserving a result list when `types` is a list.
  """
  def eval_ssa(%Beaver.SSA{results: types} = ssa) do
    ssa =
      case types do
        [{:op, types}] -> %Beaver.SSA{ssa | results: List.wrap(types)}
        _ -> ssa
      end

    op = create(ssa)
    results = op |> results() |> Enum.to_list()

    case {types, results} do
      {[{:op, types}], _} when is_list(types) -> {op, results}
      {[{:op, _}], _} -> {op, normalize_results(results)}
      {_, []} -> op
      {_, _} -> normalize_results(results)
    end
  end

  @impl Access
  def fetch(op, attribute) do
    case attribute(op, attribute) do
      nil -> :error
      %Attribute{} = value -> {:ok, value}
    end
  end

  @impl Access
  def get_and_update(op, attribute, function) do
    attr = attribute(op, attribute)

    case function.(attr) do
      {_current_value, new_value} -> put_attribute(op, attribute, new_value)
      :pop -> remove_attribute(op, attribute)
    end

    {attr, op}
  end

  @impl Access
  def pop(op, attribute) do
    {:ok, attr} = fetch(op, attribute)
    remove_attribute(op, attribute)
    {attr, op}
  end

  @doc "Returns whether the operation schema declares an inherent attribute name."
  @spec inherent_attribute?(t(), String.t() | atom()) :: boolean()
  def inherent_attribute?(%__MODULE__{} = op, name),
    do: beaverOperationHasInherentAttributeByName(op, StringRef.create(name)) |> Native.to_term()

  @doc "Returns an attached inherent attribute, or `nil` when it is absent."
  @spec inherent_attribute(t(), String.t() | atom()) :: Attribute.t() | nil
  def inherent_attribute(%__MODULE__{} = op, name),
    do: op |> beaverOperationGetInherentAttributeByName(StringRef.create(name)) |> nil_if_null()

  @doc "Sets an attribute declared by the operation schema."
  @spec put_inherent_attribute(t(), String.t() | atom(), term()) :: :ok
  def put_inherent_attribute(%__MODULE__{} = op, name, value) do
    unless inherent_attribute?(op, name),
      do: raise(ArgumentError, "#{inspect(name)} is not an inherent attribute of #{op |> name()}")

    mlirOperationSetInherentAttributeByName(
      op,
      StringRef.create(name),
      Beaver.Deferred.resolve(value, MLIR.context(op))
    )
  end

  @doc "Returns a discardable metadata attribute, or `nil` when it is absent."
  @spec discardable_attribute(t(), String.t() | atom()) :: Attribute.t() | nil
  def discardable_attribute(%__MODULE__{} = op, name),
    do: op |> mlirOperationGetDiscardableAttributeByName(StringRef.create(name)) |> nil_if_null()

  @doc "Sets discardable metadata, rejecting names owned by the operation schema."
  @spec put_discardable_attribute(t(), String.t() | atom(), term()) :: :ok
  def put_discardable_attribute(%__MODULE__{} = op, name, value) do
    if inherent_attribute?(op, name),
      do: raise(ArgumentError, "#{inspect(name)} is inherent to #{op |> name()} and cannot be discardable")

    mlirOperationSetDiscardableAttributeByName(
      op,
      StringRef.create(name),
      Beaver.Deferred.resolve(value, MLIR.context(op))
    )
  end

  @doc "Removes discardable metadata and reports whether it existed."
  @spec remove_discardable_attribute(t(), String.t() | atom()) :: boolean()
  def remove_discardable_attribute(%__MODULE__{ref: ref}, name) when is_binary(name),
    do: CAPI.beaver_raw_op_remove_discardable_attr(ref, name)

  def remove_discardable_attribute(%__MODULE__{ref: ref}, name),
    do: CAPI.beaver_raw_op_remove_discardable_attr(ref, Kernel.to_string(name))

  @doc "Reads an attribute through its schema-defined semantic path."
  @spec attribute(t(), String.t() | atom()) :: Attribute.t() | nil
  def attribute(%__MODULE__{ref: ref}, name) when is_binary(name),
    do: CAPI.beaver_raw_op_get_attr(ref, name)

  def attribute(%__MODULE__{ref: ref}, name),
    do: CAPI.beaver_raw_op_get_attr(ref, Kernel.to_string(name))

  @doc "Returns `true` if `op` has an inherent or discardable attribute with `name`."
  @spec has_attribute?(t(), String.t() | atom()) :: boolean()
  def has_attribute?(%__MODULE__{ref: ref}, name) when is_binary(name),
    do: CAPI.beaver_raw_op_has_attr(ref, name)

  def has_attribute?(%__MODULE__{ref: ref}, name),
    do: CAPI.beaver_raw_op_has_attr(ref, Kernel.to_string(name))

  @doc "Reads and decodes an attribute value in a single native call, returning `default` (default `nil`) if absent."
  @spec attribute_value(t(), String.t() | atom(), term()) :: term()
  def attribute_value(%__MODULE__{ref: ref}, name, default \\ nil) do
    key = if is_binary(name), do: name, else: Kernel.to_string(name)

    case CAPI.beaver_raw_op_get_attr_value(ref, key) do
      :__beaver_unsupported_attr__ -> raise CondClauseError, term: nil
      nil -> default
      val -> val
    end
  end

  @doc "Sets an attribute through its schema-defined semantic path."
  @spec put_attribute(t(), String.t() | atom(), term()) :: :ok
  def put_attribute(%__MODULE__{ref: ref} = op, name, value) do
    key = if is_binary(name), do: name, else: Kernel.to_string(name)
    %Attribute{ref: attr_ref} = Beaver.Deferred.resolve(value, MLIR.context(op))
    CAPI.beaver_raw_op_set_attr(ref, key, attr_ref)
  end

  @doc "Removes an attribute through its schema-defined semantic path."
  @spec remove_attribute(t(), String.t() | atom()) :: boolean() | :ok
  def remove_attribute(%__MODULE__{ref: ref}, name) when is_binary(name),
    do: CAPI.beaver_raw_op_remove_attr(ref, name)

  def remove_attribute(%__MODULE__{ref: ref}, name),
    do: CAPI.beaver_raw_op_remove_attr(ref, Kernel.to_string(name))

  defp nil_if_null(attribute), do: if(MLIR.null?(attribute), do: nil, else: attribute)

  def with_symbol_table(%__MODULE__{} = op, fun),
    do: Beaver.Native.with_resource(mlirSymbolTableCreate(op), &mlirSymbolTableDestroy/1, fun)

  @doc "Returns an enumerable of all SSA operands consumed by `op`."
  defdelegate operands(op), to: Beaver.Walker
  @doc "Returns the `index`-th SSA operand of `op`."
  @spec operand(t(), non_neg_integer()) :: MLIR.Value.t()
  def operand(%__MODULE__{} = op, index) when is_integer(index) and index >= 0,
    do: mlirOperationGetOperand(op, index)

  @doc "Replaces the `index`-th SSA operand of `op` with `value`, returning `op`."
  @spec set_operand(t(), non_neg_integer(), MLIR.Value.t()) :: t()
  def set_operand(%__MODULE__{} = op, index, %MLIR.Value{} = value) when is_integer(index) and index >= 0 do
    mlirOperationSetOperand(op, index, value)
    op
  end

  @doc "Replaces all SSA operands of `op` with `values`, returning `op`."
  @spec set_operands(t(), [MLIR.Value.t()]) :: t()
  def set_operands(%__MODULE__{} = op, values) when is_list(values) do
    mlirOperationSetOperands(op, length(values), Native.array(values, MLIR.Value))
    op
  end

  @doc """
  Maps every operand of `op` through `fun` (or a map keyed by `MLIR.identity/1`) and updates
  only the changed operand positions in place. Returns the number of replaced operands.
  """
  @spec replace_operands(t(), (MLIR.Value.t() -> MLIR.Value.t()) | %{optional(non_neg_integer()) => MLIR.Value.t()}) ::
          non_neg_integer()
  def replace_operands(%__MODULE__{} = op, replacements) when is_map(replacements) do
    replace_operands(op, fn val -> Map.get(replacements, MLIR.identity(val), val) end)
  end

  def replace_operands(%__MODULE__{} = op, fun) when is_function(fun, 1) do
    op
    |> operands_list()
    |> Enum.with_index()
    |> Enum.reduce(0, fn {val, idx}, count ->
      next = fun.(val)

      if MLIR.identity(next) == MLIR.identity(val) do
        count
      else
        set_operand(op, idx, next)
        count + 1
      end
    end)
  end

  @doc "Returns the `index`-th region attached to `op` (defaults to region `0`)."
  @spec region(t(), non_neg_integer()) :: MLIR.Region.t()
  def region(%__MODULE__{} = op, index \\ 0) when is_integer(index) and index >= 0,
    do: mlirOperationGetRegion(op, index)

  @doc "Returns an enumerable of all regions attached to `op`."
  defdelegate regions(op), to: Beaver.Walker

  @doc "Returns the blocks of `op`'s `region_index`-th region as a list (defaults to region `0`)."
  @spec blocks(t(), non_neg_integer()) :: [MLIR.Block.t()]
  def blocks(%__MODULE__{ref: ref}, region_index \\ 0),
    do: CAPI.beaver_raw_op_blocks(ref, region_index)

  @doc "Returns all SSA operands consumed by `op` as a list."
  @spec operands_list(t()) :: [MLIR.Value.t()]
  def operands_list(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_op_operands(ref)

  @doc "Returns all SSA results produced by `op` as a list."
  @spec results_list(t()) :: [MLIR.Value.t()]
  def results_list(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_op_results(ref)

  @doc "Returns all successor blocks of `op` as a list."
  @spec successors_list(t()) :: [MLIR.Block.t()]
  def successors_list(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_op_successors(ref)

  @doc "Moves `op` immediately before `before_op` in `before_op`'s block, returning `op`."
  @spec move_before(t(), t()) :: t()
  def move_before(%__MODULE__{} = op, %__MODULE__{} = before_op) do
    mlirOperationMoveBefore(op, before_op)
    op
  end

  @doc "Moves `op` immediately after `after_op` in `after_op`'s block, returning `op`."
  @spec move_after(t(), t()) :: t()
  def move_after(%__MODULE__{} = op, %__MODULE__{} = after_op) do
    mlirOperationMoveAfter(op, after_op)
    op
  end

  @doc "Unlinks `op` from its parent block without destroying it, returning `op`."
  @spec remove_from_parent(t()) :: t()
  def remove_from_parent(%__MODULE__{} = op) do
    mlirOperationRemoveFromParent(op)
    op
  end

  @doc "Erases unreachable blocks from `op`'s `region_index`-th region (default `0`), returning `op`."
  @spec erase_unreachable_blocks(t(), non_neg_integer()) :: t()
  def erase_unreachable_blocks(%__MODULE__{} = op, region_index \\ 0) do
    MLIR.Region.erase_unreachable_blocks(region(op, region_index))
    op
  end

  @doc "Returns the types of all SSA results produced by `op`."
  @spec result_types(t()) :: [MLIR.Type.t()]
  def result_types(%__MODULE__{} = op), do: op |> results_list() |> Enum.map(&MLIR.Value.type/1)
  @doc "Returns the types of all SSA operands consumed by `op`."
  @spec operand_types(t()) :: [MLIR.Type.t()]
  def operand_types(%__MODULE__{} = op), do: op |> operands_list() |> Enum.map(&MLIR.Value.type/1)
  @doc "Returns whether the operation is a terminator."
  def terminator?(%__MODULE__{} = op), do: MLIR.Trait.has?(op, :terminator)

  def implements_interface?(%__MODULE__{} = op, interface_id),
    do: mlirOperationImplementsInterface(op, interface_id) |> Native.to_term()

  def infer_type?(%__MODULE__{} = op), do: implements_interface?(op, mlirInferTypeOpInterfaceTypeID())
  def infer_shaped?(%__MODULE__{} = op), do: implements_interface?(op, mlirInferShapedTypeOpInterfaceTypeID())
end
