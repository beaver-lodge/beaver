alias Beaver.MLIR.{CAPI, Location, Type}
alias Beaver.{Deferred, Native}

defmodule Beaver.MLIR.Block do
  @moduledoc "This module defines functions working with MLIR #{__MODULE__ |> Module.split() |> List.last()}."
  alias Beaver.MLIR
  use Kinda.ResourceKind, raw_module: CAPI.Raw, codec: Native

  defp do_add_args!(block, ctx, default_loc, {type, loc}) do
    loc = if is_struct(type, Deferred) and is_nil(loc), do: default_loc, else: Deferred.resolve(loc, ctx)

    type =
      if is_binary(type), do: Type.get(type, ctx: ctx), else: Deferred.resolve(type, ctx)

    CAPI.mlirBlockAddArgument(block, type, loc)
  end

  defp do_add_args!(block, ctx, default_loc, type), do: do_add_args!(block, ctx, default_loc, {type, default_loc})
  @type arg_type :: Type.t() | String.t()
  @type arg :: {arg_type(), Location.t()} | arg_type()
  @spec add_args!(__MODULE__.t(), list(arg), Keyword.t()) :: [MLIR.Value.t()]
  @doc "Adds arguments to `block` and returns their `MLIR.Value` handles."
  def add_args!(block, args, opts \\ []) when is_list(args) do
    if args == [] do
      []
    else
      ctx = infer_arg_context!(block, args, opts)

      default_loc =
        case opts[:location] do
          nil -> CAPI.mlirLocationUnknownGet(ctx)
          loc -> Location.resolve(loc, ctx)
        end

      for arg <- args, do: do_add_args!(block, ctx, default_loc, arg)
    end
  end

  @doc "Adds a single argument to `block` and returns its `MLIR.Value` handle."
  @spec add_arg!(t(), arg(), keyword()) :: MLIR.Value.t()
  def add_arg!(%__MODULE__{} = block, arg, opts \\ []) do
    [val] = add_args!(block, [arg], opts)
    val
  end

  @doc "Adds `{name, type}` named arguments to `block` and returns a `%{name => MLIR.Value.t()}` map."
  @spec add_named_args!(t(), [{atom() | String.t(), arg()}], keyword()) :: %{
          optional(atom() | String.t()) => MLIR.Value.t()
        }
  def add_named_args!(%__MODULE__{} = block, named_specs, opts \\ []) when is_list(named_specs) do
    {names, specs} = Enum.unzip(named_specs)
    values = add_args!(block, specs, opts)
    Map.new(Enum.zip(names, values))
  end

  defp infer_arg_context!(block, args, opts) do
    ctx =
      Deferred.context(opts) ||
        (opts[:location] && match?(%Location{}, opts[:location]) && MLIR.context(opts[:location])) ||
        Enum.find_value(args, fn
          t = %Type{} -> MLIR.context(t)
          {t = %Type{}, _} -> MLIR.context(t)
          {_, l = %Location{}} -> MLIR.context(l)
          _ -> nil
        end) ||
        then(parent_operation(block), &(&1 && MLIR.context(&1)))

    if !ctx, do: raise("Requires MLIR Context to add arguments. Otherwise, use types or locations already created.")
    ctx
  end

  def get_arg!(%__MODULE__{} = block, index), do: CAPI.mlirBlockGetArgument(block, index)
  @doc "Returns all block arguments as a list of `MLIR.Value` handles."
  @spec arguments(t()) :: [MLIR.Value.t()]
  def arguments(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_block_args(ref)
  @doc "Returns all operations inside `block` as a list."
  @spec operations_list(t()) :: [MLIR.Operation.t()]
  def operations_list(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_block_ops(ref)
  @doc "Returns an enumerable of operations inside `block`."
  @spec operations(t()) :: Enumerable.t()
  def operations(%__MODULE__{} = block), do: Beaver.Walker.operations(block)

  @doc "Returns the block's first operation, or nil if empty."
  @spec first_operation(t()) :: MLIR.Operation.t() | nil
  def first_operation(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_block_first_op(ref)

  @doc "Returns the block's terminator, or nil if absent."
  @spec terminator(t()) :: MLIR.Operation.t() | nil
  def terminator(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_block_terminator(ref)

  for {name, suffix, type, doc} <- [
        {:parent_operation, "ParentOperation", MLIR.Operation, "parent operation, or nil if detached"},
        {:parent_region, "ParentRegion", MLIR.Region, "parent region, or nil if detached"}
      ] do
    @doc "Returns the block's #{doc}."
    @spec unquote(name)(t()) :: unquote(type).t() | nil
    def unquote(name)(%__MODULE__{} = block) do
      entity = CAPI.unquote(:"mlirBlockGet#{suffix}")(block)
      unless MLIR.null?(entity), do: entity
    end
  end

  def create(arg_loc_pairs \\ []) when is_list(arg_loc_pairs) do
    {args, locs} = Enum.unzip(arg_loc_pairs)
    create(args, locs)
  end

  def create(args, [_ | _] = opts) when is_list(args) and is_tuple(hd(opts)) and is_atom(elem(hd(opts), 0)) do
    block = create([], [])
    if args != [], do: add_args!(block, args, opts)
    block
  end

  def create(args, locs) when is_list(args) and is_list(locs) do
    if length(args) != length(locs),
      do: raise("Different length of block args and types. Make sure the block/1 macro in call within mlir/1 macro")

    len = length(args)
    args = args |> Native.array(Type)
    locs = locs |> Native.array(Location)
    CAPI.mlirBlockCreate(len, args, locs)
  end

  @doc "Returns `true` if two `MLIR.Block` handles refer to the same underlying block."
  @spec equal?(t(), t()) :: boolean()
  def equal?(%__MODULE__{ref: a}, %__MODULE__{ref: b}), do: CAPI.beaver_raw_entity_equal(:block, a, b)
  defdelegate destroy(blk), to: CAPI, as: :mlirBlockDestroy
  defdelegate append(blk, op), to: CAPI, as: :mlirBlockAppendOwnedOperation

  @doc "Inserts owned operation `op` into `block` immediately before `ref_op` (or at the start if `ref_op` is `nil`), returning `op`."
  @spec insert_before(t(), MLIR.Operation.t() | nil, MLIR.Operation.t()) :: MLIR.Operation.t()
  def insert_before(%__MODULE__{} = block, nil, %MLIR.Operation{} = op) do
    case first_operation(block) do
      nil -> append(block, op)
      first -> CAPI.mlirBlockInsertOwnedOperationBefore(block, first, op)
    end

    op
  end

  def insert_before(%__MODULE__{} = block, %MLIR.Operation{} = ref_op, %MLIR.Operation{} = op) do
    CAPI.mlirBlockInsertOwnedOperationBefore(block, ref_op, op)
    op
  end

  @doc "Inserts owned operation `op` at the beginning of `block`, returning `op`."
  @spec prepend(t(), MLIR.Operation.t()) :: MLIR.Operation.t()
  def prepend(%__MODULE__{} = block, %MLIR.Operation{} = op), do: insert_before(block, nil, op)

  @doc "Erases the block argument at `index`, returning `block`."
  @spec erase_argument(t(), non_neg_integer()) :: t()
  def erase_argument(%__MODULE__{} = block, index) when is_integer(index) and index >= 0 do
    CAPI.mlirBlockEraseArgument(block, index)
    block
  end

  @doc "Erases block arguments at `indices` (safely in descending order), returning `block`."
  @spec erase_arguments(t(), Enumerable.t()) :: t()
  def erase_arguments(%__MODULE__{} = block, indices) do
    indices
    |> Enum.uniq()
    |> Enum.sort(:desc)
    |> Enum.each(&CAPI.mlirBlockEraseArgument(block, &1))

    block
  end

  @doc "Erases all block arguments from `block`, returning `block`."
  @spec clear_arguments(t()) :: t()
  def clear_arguments(%__MODULE__{} = block) do
    count = length(arguments(block))
    if count > 0, do: erase_arguments(block, 0..(count - 1))
    block
  end

  @doc "Returns the number of CFG predecessors branching to `block`."
  @spec num_predecessors(t()) :: non_neg_integer()
  def num_predecessors(%__MODULE__{} = block), do: CAPI.mlirBlockGetNumPredecessors(block) |> Native.to_term()

  @doc "Returns the `index`-th CFG predecessor block of `block`."
  @spec predecessor(t(), non_neg_integer()) :: t()
  def predecessor(%__MODULE__{} = block, index) when is_integer(index) and index >= 0,
    do: CAPI.mlirBlockGetPredecessor(block, index)

  @doc "Returns all CFG predecessor blocks of `block` as a list."
  @spec predecessors(t()) :: [t()]
  def predecessors(%__MODULE__{} = block) do
    case num_predecessors(block) do
      0 -> []
      n -> for i <- 0..(n - 1), do: predecessor(block, i)
    end
  end

  @doc "Detaches `block` from its parent region without destroying it, returning `block`."
  @spec detach(t()) :: t()
  def detach(%__MODULE__{} = block) do
    CAPI.mlirBlockDetach(block)
    block
  end

  @doc "Inserts detached `new_block` into `ref_block`'s parent region immediately after `ref_block`, returning `new_block`."
  @spec insert_after(t(), t()) :: t()
  def insert_after(%__MODULE__{} = ref_block, %__MODULE__{} = new_block),
    do: MLIR.Region.insert_after(parent_region(ref_block), ref_block, new_block)

  @doc "Detaches `block` and moves it immediately after `ref_block` in `ref_block`'s parent region, returning `block`."
  @spec move_after(t(), t()) :: t()
  def move_after(%__MODULE__{} = block, %__MODULE__{} = ref_block) do
    block |> detach()
    insert_after(ref_block, block)
  end
end
