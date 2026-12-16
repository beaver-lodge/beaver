defmodule Beaver.MLIR.Safepoint do
  @moduledoc """
  Unified native safepoint liveness analysis, conflict-free frame slot coloring, resumable CFG state-machine lowering,
  two-stage cold-spill / custom-ABI resumable expansion, C++ SSA dominance repair, and bounded-leaf fast-path cloning.
  """
  alias Beaver.{Composer, MLIR, Native, Walker}
  alias Beaver.MLIR.{Attribute, Block, CAPI, IRRewriter, Operation, Region, RewriterBase, SymbolTable, Value}

  @type safepoint_entry() :: %{
          id: non_neg_integer(),
          operation: Operation.t(),
          live_values: [Value.t()],
          slots: [non_neg_integer()]
        }
  @type analysis_result() :: %{
          slot_count: non_neg_integer(),
          slot_types: [MLIR.Type.t()],
          value_slots: %{Value.t() => non_neg_integer()},
          safepoints: [safepoint_entry()]
        }
  @type restore_path() :: {Block.t(), [Value.t()], [Value.t()]}
  @type dominance_repair_result() :: %{
          repaired_count: non_neg_integer(),
          unpromoted?: boolean()
        }
  @type resumable_point() :: Operation.t() | {term(), Operation.t()}
  @type expand_result() :: %{
          restores: %{optional(term()) => restore_path()},
          repaired_count: non_neg_integer(),
          unpromoted?: boolean()
        }
  @type safepoint_matcher() ::
          Operation.t()
          | String.t()
          | atom()
          | {String.Chars.t(), String.Chars.t()}
          | (Operation.t() -> as_boolean(term()))
  @type safepoint_spec() :: safepoint_matcher() | [safepoint_matcher()]
  @doc "Computes live-across-safepoint SSA values inside `func_op` and assigns conflict-free frame slots."
  @spec analyze(Operation.t(), safepoint_spec(), keyword()) :: analysis_result()
  def analyze(%Operation{} = func_op, safepoints, opts \\ []) when is_list(opts) do
    exclude_entry_args = Keyword.get(opts, :exclude_entry_args, false)
    ops = resolve_ops(func_op, safepoints)
    CAPI.beaver_raw_safepoint_analyze(func_op.ref, Enum.map(ops, & &1.ref), exclude_entry_args) |> decode()
  end

  @doc """
  Lowers func_op in place to a resumable CFG. `:safepoints` accepts op names, @callee selectors, predicates,
  operations, or mixed lists (default `["coro.suspend"]`). `:state_arg` is the resume argument index (0);
  nil emits a coro.state placeholder. `:frame_arg` optionally supplies a !llvm.ptr argument for native frame
  GEP/store/load; otherwise `:save_op`/`:load_op` select placeholders (coro.save/coro.load).
  `:slot_stride` is :auto for ABI-aligned offsets or a fixed positive byte stride.
  `:return_frame_bytes` adds the frame size to the success tuple (default false).
  """
  @spec lower_resumable(Operation.t(), keyword()) ::
          {:ok, Operation.t()} | {:ok, Operation.t(), non_neg_integer()} | {:error, term()}
  def lower_resumable(%Operation{} = func_op, opts \\ []) when is_list(opts) do
    safepoint_spec = Keyword.get(opts, :safepoints, ["coro.suspend"])
    save_op = Keyword.get(opts, :save_op, "coro.save") |> to_string()
    load_op = Keyword.get(opts, :load_op, "coro.load") |> to_string()
    state_arg = normalize_optional_index!(Keyword.get(opts, :state_arg, 0), :state_arg)
    frame_arg = normalize_optional_index!(Keyword.get(opts, :frame_arg, nil), :frame_arg)
    slot_stride = normalize_slot_stride!(Keyword.get(opts, :slot_stride, :auto))
    ops = resolve_ops(func_op, safepoint_spec)

    try do
      {:ok, frame_bytes} =
        CAPI.beaver_raw_safepoint_lower_resumable(
          func_op.ref,
          Enum.map(ops, & &1.ref),
          save_op,
          load_op,
          {state_arg, frame_arg, slot_stride}
        )

      if Keyword.get(opts, :promote, true) and
           Enum.any?(Walker.find_ops(func_op, ["llvm.alloca"]), &(&1["beaver.recovery_slot"] != nil)) do
        func_op |> Composer.append("sroa,mem2reg") |> Composer.run!(verifier: false)
      end

      if Keyword.get(opts, :return_frame_bytes, false), do: {:ok, func_op, frame_bytes}, else: {:ok, func_op}
    rescue
      e -> {:error, e}
    end
  end

  @doc "Lowers `func_op` in-place into a resumable state-machine CFG, raising on failure."
  @spec lower_resumable!(Operation.t(), keyword()) :: Operation.t() | {Operation.t(), non_neg_integer()}
  def lower_resumable!(%Operation{} = func_op, opts \\ []) do
    case lower_resumable(func_op, opts) do
      {:ok, op} -> op
      {:ok, op, frame_bytes} -> {op, frame_bytes}
      {:error, reason} -> raise ArgumentError, "failed to lower resumable CFG: #{inspect(reason)}"
    end
  end

  @doc """
  Repairs non-dominating SSA uses across resumable recovery edges inside `func_op` using Beaver's native C++ dominance
  and liveness engine.

  Each entry in `restores` is `{restore_block, hot_values, cold_values}` mapping original SSA values to their restored
  counterparts along that cold recovery path. Automatically inverts `arith.extui`/`llvm.zext` (`i1 -> iN`), reconstructs
  complete `!llvm.struct<...>` aggregates from extracted fields, and rematerializes pure defining expressions while
  rejecting side-effecting calls and alloca-backed loads.

  Options:
  - `:promote` — run MLIR `sroa,mem2reg` when repaired values are within `:promote_threshold` (default `true`)
  - `:promote_threshold` — maximum repaired values promoted in MLIR before deferring to LLVM (default `64`)
  - `:slot_attr` — unit discardable attribute used to verify MLIR promotion (default `"beaver.recovery_slot"`)
  - `:rewriter` — optional `RewriterBase.t()` whose insertion point is cleared before running passes
  """
  @spec repair_dominance!(Operation.t(), [restore_path()], keyword()) :: dominance_repair_result()
  def repair_dominance!(%Operation{} = func_op, restores, opts \\ []) when is_list(restores) and is_list(opts) do
    promote? = Keyword.get(opts, :promote, true)
    promote_threshold = Keyword.get(opts, :promote_threshold, 64)
    slot_attr = Keyword.get(opts, :slot_attr, "beaver.recovery_slot") |> to_string()
    effective_threshold = if promote?, do: promote_threshold, else: 0
    encoded = Enum.map(restores, &encode_restore_path/1)

    CAPI.beaver_raw_safepoint_repair_dominance(func_op.ref, encoded, effective_threshold, slot_attr)
    |> finalize_dominance_repair!(func_op, promote?, promote_threshold, slot_attr, opts)
  end

  defp encode_restore_path({%Block{} = block, hot, cold}) when is_list(hot) and is_list(cold),
    do: {block.ref, Enum.map(hot, & &1.ref), Enum.map(cold, & &1.ref)}

  defp finalize_dominance_repair!({:ok, 0}, _func_op, _promote?, _threshold, _slot_attr, _opts),
    do: %{repaired_count: 0, unpromoted?: false}

  defp finalize_dominance_repair!({:ok, repaired_count}, func_op, true, threshold, slot_attr, opts)
       when repaired_count <= threshold do
    promote_recovery_slots!(func_op, slot_attr, opts)
    %{repaired_count: repaired_count, unpromoted?: false}
  end

  defp finalize_dominance_repair!({:ok, repaired_count}, _func_op, _promote?, _threshold, _slot_attr, _opts),
    do: %{repaired_count: repaired_count, unpromoted?: true}

  defp finalize_dominance_repair!({:error, reason}, _func_op, _promote?, _threshold, _slot_attr, _opts),
    do: raise(RuntimeError, to_string(reason))

  defp promote_recovery_slots!(func_op, slot_attr, opts) do
    if rw = opts[:rewriter], do: RewriterBase.clear_insertion_point(rw)
    func_op |> Composer.append("sroa,mem2reg") |> Composer.run!(verifier: false)

    if slot_attr != "" and
         Enum.any?(Walker.find_ops(func_op, ["llvm.alloca"]), &(&1[slot_attr] != nil)) do
      raise RuntimeError, "MLIR failed to promote a recovery slot"
    end
  end

  @doc """
  Expands arbitrary resumable anchors (conditional cold-spill polls, resume-only anchors, or unconditional suspends)
  into split hot/restore/resume CFG paths, wires entry dispatch, repairs non-dominating SSA uses via
  `repair_dominance!/3`, and optionally erases unreachable blocks.

  `points` is a list of `{state_id, op}` tuples or bare `op` handles (assigned 1-based IDs).

  Options:
  - `:on_restore` — `(map() -> {[Value.t()], [Value.t()]})` emitting cold restore values into `restore`
    (default returns `{[], []}`). If `restore` has no terminator afterward, `cf.br ^resume` is appended.
  - `:on_hot` — `(map() -> {:branch, Block.t()} | :erase | :handled)` handling the hot path at `op`
    (default `{:branch, resume}`). `{:branch, target}` erases `op` and branches `block -> target`;
    `:erase` erases `op` without adding a branch; `:handled` leaves `op` and `block` as modified.
  - `:dispatch_op` — optional marker op in entry block to split into `start` and pass to `:on_dispatch`
  - `:on_dispatch` — callback wiring entry dispatch given `%{start, targets, restores, rewriter}` plus
    `:op` (when `:dispatch_op` is set) or `:dispatch_block` (when prepending a fresh entry dispatch block)
  - `:state_arg` — optional entry argument index for default `cf.switch` dispatch when `:dispatch_op` is omitted
  - `:rewriter` — optional `RewriterBase.t()` to reuse instead of allocating a temporary `IRRewriter`
  - `:erase_unreachable` — erase unreachable blocks after dominance repair (default `true`)
  - Plus `:promote`, `:promote_threshold`, `:slot_attr` forwarded to `repair_dominance!/3`.
  """
  @spec expand_resumable!(Operation.t(), [resumable_point()], keyword()) :: expand_result()
  def expand_resumable!(%Operation{} = func_op, points, opts \\ []) when is_list(points) and is_list(opts) do
    with_rewriter(func_op, opts[:rewriter], fn rw ->
      normalized = normalize_resumable_points(points)

      callbacks = %{
        on_restore: Keyword.get(opts, :on_restore, fn _ -> {[], []} end),
        on_hot: Keyword.get(opts, :on_hot, fn %{resume: resume} -> {:branch, resume} end)
      }

      dispatch_prep = prepare_resumable_dispatch!(func_op, rw, opts)
      entry_block = func_op |> Operation.region() |> Region.first_block()
      entry_info = %{entry_block: entry_block, entry_args: Block.arguments(entry_block)}
      restores = Map.new(normalized, &expand_resumable_point!(func_op, &1, entry_info, callbacks, rw))

      wire_resumable_dispatch!(func_op, dispatch_prep, restores, rw, opts)
      repair_opts = Keyword.put(opts, :rewriter, rw)

      %{repaired_count: repaired_count, unpromoted?: unpromoted?} =
        repair_dominance!(func_op, Map.values(restores), repair_opts)

      if Keyword.get(opts, :erase_unreachable, true), do: Operation.erase_unreachable_blocks(func_op)
      %{restores: restores, repaired_count: repaired_count, unpromoted?: unpromoted?}
    end)
  end

  defp expand_resumable_point!(func_op, {id, %Operation{} = op}, entry_info, callbacks, rw) do
    block = Operation.block(op)
    region = Block.parent_region(block)
    resume = split_block_after!(block, op)
    restore = Region.append_block(region, [])

    point_ctx =
      Map.merge(entry_info, %{
        id: id,
        op: op,
        block: block,
        resume: resume,
        restore: restore,
        rewriter: rw
      })

    RewriterBase.set_insertion_point_to_end(rw, restore)
    {hot_vals, cold_vals} = callbacks.on_restore.(point_ctx)
    ensure_restore_branch!(rw, func_op, restore, resume)
    RewriterBase.set_insertion_point_to_end(rw, block)
    finalize_hot_path!(callbacks.on_hot.(point_ctx), rw, func_op, block, op)
    {id, {restore, hot_vals, cold_vals}}
  end

  defp ensure_restore_branch!(rw, func_op, restore, resume) do
    if Block.terminator(restore) == nil do
      RewriterBase.set_insertion_point_to_end(rw, restore)
      RewriterBase.emit_op(rw, func_op, "cf.br", [{resume, []}])
    end
  end

  defp finalize_hot_path!({:branch, %Block{} = target}, rw, func_op, block, op) do
    RewriterBase.erase_op(rw, op)
    RewriterBase.set_insertion_point_to_end(rw, block)
    RewriterBase.emit_op(rw, func_op, "cf.br", [{target, []}])
  end

  defp finalize_hot_path!(:erase, rw, _func_op, _block, op), do: RewriterBase.erase_op(rw, op)
  defp finalize_hot_path!(:handled, _rw, _func_op, _block, _op), do: :ok

  defp finalize_hot_path!(other, _rw, _func_op, _block, _op),
    do: raise(ArgumentError, "invalid :on_hot return value: #{inspect(other)}")

  defp with_rewriter(_func_op, %RewriterBase{} = rw, fun), do: fun.(rw)
  defp with_rewriter(func_op, nil, fun), do: IRRewriter.with_rewriter(MLIR.context(func_op), fun)

  defp normalize_resumable_points(points) do
    points
    |> Enum.with_index(1)
    |> Enum.map(fn
      {{id, %Operation{} = op}, _idx} -> {id, op}
      {%Operation{} = op, idx} -> {idx, op}
      {other, _idx} -> raise ArgumentError, "invalid resumable point: #{inspect(other)}"
    end)
  end

  defp split_block_after!(%Block{} = block, %Operation{} = op) do
    continuation = Block.create()
    Block.insert_after(block, continuation)
    [_ | tail] = Enum.drop_while(Block.operations_list(block), &(not MLIR.equal?(&1, op)))

    for moved <- tail do
      Operation.remove_from_parent(moved)
      Block.append(continuation, moved)
    end

    continuation
  end

  defp prepare_resumable_dispatch!(func_op, rw, opts) do
    cond do
      dispatch_op = opts[:dispatch_op] ->
        {:dispatch_op, dispatch_op}

      is_function(opts[:on_dispatch], 1) or not is_nil(opts[:state_arg]) ->
        region = Operation.region(func_op)
        start = Region.first_block(region)
        orig_args = Block.arguments(start)
        ctx = MLIR.context(func_op)
        dispatch_block = Block.create()
        Region.insert_before(region, start, dispatch_block)
        new_args = Block.add_args!(dispatch_block, Enum.map(orig_args, &Value.type/1), ctx: ctx)

        for {old_arg, new_arg} <- Enum.zip(orig_args, new_args),
            do: RewriterBase.replace_all_uses_with(rw, old_arg, new_arg)

        Block.clear_arguments(start)
        {:prepended, dispatch_block, start}

      true ->
        :none
    end
  end

  defp wire_resumable_dispatch!(func_op, dispatch_prep, restores, rw, opts) do
    case_targets = for({id, {restore, _, _}} <- Enum.sort(restores), id != 0, do: {id, restore})

    case dispatch_prep do
      {:dispatch_op, dispatch_op} ->
        start = split_block_after!(Operation.block(dispatch_op), dispatch_op)
        targets = [{0, start} | case_targets]

        case opts[:on_dispatch] do
          on_dispatch when is_function(on_dispatch, 1) ->
            on_dispatch.(%{op: dispatch_op, start: start, targets: targets, restores: restores, rewriter: rw})

          nil ->
            state_arg = normalize_optional_index!(Keyword.get(opts, :state_arg, 0), :state_arg)
            dispatch_block = Operation.block(dispatch_op)
            RewriterBase.erase_op(rw, dispatch_op)
            emit_default_dispatch!(rw, func_op, dispatch_block, state_arg, start, case_targets)
        end

      {:prepended, dispatch_block, start} ->
        targets = [{0, start} | case_targets]

        case opts[:on_dispatch] do
          on_dispatch when is_function(on_dispatch, 1) ->
            on_dispatch.(%{
              dispatch_block: dispatch_block,
              start: start,
              targets: targets,
              restores: restores,
              rewriter: rw
            })

          nil ->
            state_arg = normalize_optional_index!(opts[:state_arg], :state_arg)
            emit_default_dispatch!(rw, func_op, dispatch_block, state_arg, start, case_targets)
        end

      :none ->
        :ok
    end
  end

  defp emit_default_dispatch!(rw, func_op, dispatch_block, state_arg, start, case_targets) do
    ctx = MLIR.context(func_op)

    flag =
      Enum.at(Block.arguments(dispatch_block), state_arg) ||
        raise(ArgumentError, "invalid :state_arg #{state_arg} for dispatch block")

    flag_type_str = Value.type(flag) |> MLIR.to_string()
    RewriterBase.set_insertion_point_to_end(rw, dispatch_block)

    if case_targets == [] do
      RewriterBase.emit_op(rw, func_op, "cf.br", [{start, []}])
    else
      {values, blocks} = Enum.unzip(case_targets)
      case_edges = Enum.map(blocks, &{&1, []})

      case_values =
        Attribute.get("dense<[#{Enum.join(values, ", ")}]> : vector<#{length(values)}x#{flag_type_str}>", ctx: ctx)

      attrs = [
        operandSegmentSizes: Attribute.dense_array([1, 0, 0], Native.I32, ctx: ctx),
        case_operand_segments: Attribute.dense_array(List.duplicate(0, length(blocks)), Native.I32, ctx: ctx),
        case_values: case_values
      ]

      RewriterBase.emit_op(rw, func_op, "cf.switch", [flag, {start, []} | case_edges] ++ attrs)
    end
  end

  @doc """
  Returns `true` when `func_op` has an acyclic CFG (no block back-edges and no `scf.while`/`scf.for` loops), zero
  non-poll suspend operations, and total poll cost `<= :max_work` (default `32`).
  """
  @spec bounded_leaf?(Operation.t(), keyword()) :: boolean()
  def bounded_leaf?(%Operation{} = func_op, opts \\ []) when is_list(opts) do
    poll_specs = op_specs(opts, :poll_ops, :poll, "coro.poll")
    suspend_specs = op_specs(opts, :suspend_ops, :safepoints, "coro.suspend")
    loop_ops = Keyword.get(opts, :loop_ops, ["scf.while", "scf.for"]) |> List.wrap()
    cost_attr = Keyword.get(opts, :cost_attr, "cost") |> to_string()
    max_work = Keyword.get(opts, :max_work, 32)

    with [region] <- func_op |> Walker.regions() |> Enum.to_list(),
         blocks when blocks != [] <- region |> Walker.blocks() |> Enum.to_list(),
         true <- acyclic_cfg?(blocks),
         [] <- resolve_ops(func_op, loop_ops),
         [] <- resolve_ops(func_op, suspend_specs) do
      Enum.reduce(resolve_ops(func_op, poll_specs), 0, &(&2 + poll_op_cost(&1, cost_attr))) <= max_work
    else
      _ -> false
    end
  end

  defp op_specs(opts, primary, fallback, default),
    do: opts |> Keyword.get(primary, Keyword.get(opts, fallback, [default])) |> List.wrap()

  defp acyclic_cfg?(blocks) do
    Native.with_resource(:digraph.new([:private]), &:digraph.delete/1, fn graph ->
      indexed = Enum.with_index(blocks)
      for {_, index} <- indexed, do: :digraph.add_vertex(graph, index)

      for {block, index} <- indexed,
          term = Block.terminator(block),
          term != nil,
          successor <- Walker.successors(term),
          target = Enum.find_index(blocks, &Block.equal?(&1, successor)),
          target != nil,
          do: :digraph.add_edge(graph, index, target)

      :digraph_utils.is_acyclic(graph)
    end)
  end

  @doc """
  Optionally clones a bounded-leaf fast-path sibling (`<sym>_leaf` with poll safepoints folded away) and optionally
  lowers `func_op` in-place via `lower_resumable!/2` (`lower_resumable: true` by default).

  Accepts `(func_op, opts)`, `(module_or_container, func_op, opts)`, or `(module_or_container, sym_name, opts)`.
  """
  @spec bundle_leaf!(MLIR.Module.t() | Operation.t(), keyword() | Operation.t() | String.Chars.t(), keyword()) :: map()
  def bundle_leaf!(func_or_module, sym_or_opts \\ [], opts \\ [])
  def bundle_leaf!(%Operation{} = func_op, opts, []) when is_list(opts), do: do_bundle_leaf!(func_op, opts)
  def bundle_leaf!(_module_or_op, %Operation{} = func_op, opts) when is_list(opts), do: do_bundle_leaf!(func_op, opts)

  def bundle_leaf!(module_or_op, sym_name, opts) when is_list(opts) do
    root_op = Operation.from_module(module_or_op)
    clean_sym = sym_name |> to_string() |> String.trim_leading("@")

    func_op =
      Operation.with_symbol_table(root_op, fn st ->
        found = SymbolTable.lookup(st, clean_sym)
        if MLIR.null?(found), do: raise(ArgumentError, "function @#{clean_sym} not found in symbol table")
        found
      end)

    do_bundle_leaf!(func_op, opts)
  end

  defp do_bundle_leaf!(%Operation{} = func_op, opts) do
    poll_specs = op_specs(opts, :poll_ops, :poll, "coro.poll")
    suspend_specs = op_specs(opts, :suspend_ops, :safepoints, "coro.suspend")
    eligible? = bounded_leaf?(func_op, opts)
    if opts[:require_leaf] && not eligible?, do: raise(ArgumentError, "function is not a bounded leaf")
    {leaf_op, leaf_sym} = if eligible?, do: create_folded_leaf_clone!(func_op, poll_specs, opts), else: {nil, nil}

    {lowered_op, frame_bytes} =
      if Keyword.get(opts, :lower_resumable, true) do
        lower_opts = Keyword.put_new(opts, :safepoints, Enum.uniq(poll_specs ++ suspend_specs))
        lower_resumable!(func_op, Keyword.put(lower_opts, :return_frame_bytes, true))
      else
        {func_op, 0}
      end

    %{
      function: lowered_op,
      leaf_function: leaf_op,
      leaf_symbol: leaf_sym,
      bounded_leaf?: eligible?,
      frame_bytes: frame_bytes
    }
  end

  defp create_folded_leaf_clone!(%Operation{} = func_op, poll_names, opts) do
    ctx = MLIR.context(func_op)
    orig_sym = Attribute.value(func_op["sym_name"])

    leaf_sym =
      Keyword.get_lazy(opts, :leaf_name, fn -> orig_sym <> "_leaf" end) |> to_string() |> String.trim_leading("@")

    leaf = lookup_existing_leaf(func_op, leaf_sym) || clone_leaf!(func_op, leaf_sym, poll_names, opts, ctx)
    {leaf, leaf_sym}
  end

  defp clone_leaf!(func, name, polls, opts, ctx) do
    clone = Operation.clone(func)
    Operation.put_attribute(clone, :sym_name, Attribute.string(name, ctx: ctx))
    callback = opts[:fold_poll]
    fold = if is_function(callback, 2), do: callback, else: &fold_poll_op!(&1, clone, &2)

    IRRewriter.with_rewriter(ctx, fn rw ->
      insert = fn -> RewriterBase.insert(rw, clone) end
      if Operation.block(func), do: RewriterBase.with_insertion_point(rw, {:after, func}, insert)
      Enum.each(resolve_ops(clone, polls), &fold.(rw, &1))
    end)

    clone
  end

  defp lookup_existing_leaf(func, sym) do
    if root = Operation.enclosing_symbol_table(func) do
      Operation.with_symbol_table(root, &lookup_leaf(&1, sym))
    end
  end

  defp lookup_leaf(st, sym) do
    op = SymbolTable.lookup(st, sym)
    unless MLIR.null?(op), do: op
  end

  defp fold_poll_op!(rw, enclosing_func, poll_op) do
    case Enum.to_list(Operation.results(poll_op)) do
      [] ->
        RewriterBase.erase_op(rw, poll_op)

      [res] ->
        res_type = Value.type(res)
        const_op = if Operation.name(enclosing_func) == "llvm.func", do: "llvm.mlir.constant", else: "arith.constant"

        RewriterBase.with_insertion_point(rw, {:before, poll_op}, fn ->
          zero_attr = Attribute.integer(res_type, 0)
          false_val = RewriterBase.emit(rw, poll_op, const_op, [value: zero_attr], res_type)
          RewriterBase.replace_op(rw, poll_op, false_val)
        end)

      _ ->
        raise ArgumentError,
              "cannot automatically fold multi-result poll op #{Operation.name(poll_op)}; pass :fold_poll callback"
    end
  end

  defp poll_op_cost(%Operation{} = op, cost_attr),
    do: attr_int_cost(Operation.attribute(op, cost_attr)) || operand_const_cost(op) || 1

  defp operand_const_cost(%Operation{} = op) do
    with %MLIR.Value{} = val <- Enum.at(Operation.operands(op), 0),
         {:ok, def_op} <- Value.owner(val),
         true <- Operation.name(def_op) in ["arith.constant", "llvm.mlir.constant"] do
      attr_int_cost(Operation.attribute(def_op, "value"))
    else
      _ -> nil
    end
  end

  defp attr_int_cost(nil), do: nil

  defp attr_int_cost(%MLIR.Attribute{} = attr) do
    if Attribute.integer?(attr) do
      val = Attribute.value(attr)
      if is_integer(val) and val >= 0, do: val, else: nil
    else
      parse_non_neg_int(MLIR.to_string(attr))
    end
  end

  defp parse_non_neg_int(text) do
    case Integer.parse(text) do
      {n, _} when n >= 0 -> n
      _ -> nil
    end
  end

  defp normalize_optional_index!(nil, _key), do: -1
  defp normalize_optional_index!(idx, _key) when is_integer(idx) and idx >= 0, do: idx
  defp normalize_optional_index!(other, key), do: raise(ArgumentError, "invalid #{inspect(key)}: #{inspect(other)}")
  defp normalize_slot_stride!(:auto), do: 0
  defp normalize_slot_stride!(n) when is_integer(n) and n >= 0, do: n
  defp normalize_slot_stride!(other), do: raise(ArgumentError, "invalid :slot_stride: #{inspect(other)}")
  @doc false
  def resolve_ops(%Operation{} = _func_op, []), do: []

  def resolve_ops(%Operation{} = func_op, specs) when is_list(specs) do
    {explicit_ops, matchers} = Enum.split_with(specs, &match?(%Operation{}, &1))
    preds = Enum.map(matchers, &spec_predicate!/1)

    matched =
      if preds == [],
        do: [],
        else: Walker.find_ops(func_op, fn op -> Enum.any?(preds, & &1.(op)) end, exclude_root: true)

    explicit_ops ++ matched
  end

  def resolve_ops(%Operation{} = func_op, spec), do: resolve_ops(func_op, [spec])
  defp spec_predicate!(fun) when is_function(fun, 1), do: fn op -> if(fun.(op), do: true, else: false) end
  defp spec_predicate!("@" <> callee) when callee != "", do: fn op -> op_callee_symbol(op) == callee end

  defp spec_predicate!({op_name, callee}) do
    expected_op = to_string(op_name)
    expected_callee = callee |> to_string() |> String.trim_leading("@")
    fn op -> Operation.name(op) == expected_op and op_callee_symbol(op) == expected_callee end
  end

  defp spec_predicate!(op_name) when is_binary(op_name) or is_atom(op_name) do
    expected_op = to_string(op_name)
    fn op -> Operation.name(op) == expected_op end
  end

  defp spec_predicate!(other), do: raise(ArgumentError, "invalid safepoint operation spec: #{inspect(other)}")

  defp op_callee_symbol(%Operation{} = op) do
    attr = Operation.attribute(op, "callee")

    cond do
      is_nil(attr) -> nil
      Attribute.flat_symbol_ref?(attr) -> Attribute.value(attr)
      Attribute.string?(attr) -> attr |> Attribute.value() |> String.trim_leading("@")
      true -> nil
    end
  end

  @doc false
  def decode({slot_count, raw_slot_types, raw_value_slots, raw_entries}) do
    %{
      slot_count: slot_count,
      slot_types: Enum.map(raw_slot_types, &Native.check!/1),
      value_slots: Map.new(raw_value_slots, fn {val, slot} -> {Native.check!(val), slot} end),
      safepoints:
        Enum.map(raw_entries, fn {id, op, live_values, slots} ->
          %{id: id, operation: Native.check!(op), live_values: Enum.map(live_values, &Native.check!/1), slots: slots}
        end)
    }
  end
end
