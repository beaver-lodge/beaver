defmodule Beaver.MLIR.CFG do
  @moduledoc """
  Snapshot control-flow graph, Cooper-Harvey-Kennedy dominator tree, natural loop analysis,
  dominator-scoped traversal, and `cf` terminator rewriting helpers over MLIR regions.

  Building a pure Elixir snapshot once per pass avoids repeated CAPI round-trips while letting
  SSA optimization passes (GVN/CSE, LICM, jump threading, path-sensitive fact propagation)
  leverage immutable scoped environments during dominator-tree walks.
  """

  alias Beaver.MLIR
  alias Beaver.MLIR.{Attribute, Block, Operation, Region, RewriterBase}
  alias Beaver.Native

  @type block_index() :: non_neg_integer()
  @type block_ref() :: Block.t() | block_index()
  @type edge() :: {Block.t(), [MLIR.Value.t()]}

  defstruct blocks: {},
            count: 0,
            index_of: %{},
            preds: {},
            succs: {},
            backedges: [],
            idom: {},
            dom_children: %{}

  @type t() :: %__MODULE__{
          blocks: tuple(),
          count: non_neg_integer(),
          index_of: %{optional(non_neg_integer()) => block_index()},
          preds: tuple(),
          succs: tuple(),
          backedges: [{block_index(), block_index()}],
          idom: tuple(),
          dom_children: %{optional(block_index()) => [block_index()]}
        }

  @doc """
  Computes a CFG snapshot and immediate dominator tree for an operation's region, an `MLIR.Region`,
  or an explicit list of `MLIR.Block`s.

  Options:
  - `:region` - region index when given an `MLIR.Operation` (default `0`).
  - `:order` - `:rpo` (default for operations/regions, reachable blocks in reverse post-order) or
    `:raw` (physical block order; always used when passing an explicit block list).
  """
  @spec analyze(Operation.t() | Region.t() | [Block.t()], keyword()) :: t()
  def analyze(target, opts \\ []) when is_list(opts) do
    order = resolve_blocks(target, opts)
    build_graph(order) |> attach_dom_tree()
  end

  @doc "Returns reachable blocks of a region in Reverse Post-Order starting from the entry block."
  @spec rpo_blocks(Operation.t() | Region.t(), non_neg_integer()) :: [Block.t()]
  def rpo_blocks(target, region_index \\ 0)

  def rpo_blocks(%Operation{} = op, region_index) do
    op |> Operation.blocks(region_index) |> rpo_from_blocks()
  end

  def rpo_blocks(%Region{} = region, _region_index) do
    region |> Region.blocks() |> rpo_from_blocks()
  end

  @doc "Returns the block at `index` in `cfg`."
  @spec block(t(), block_index()) :: Block.t()
  def block(%__MODULE__{blocks: blocks}, index) when is_integer(index), do: elem(blocks, index)

  @doc "Returns the 0-based index of `block` in `cfg`, or `nil` if not present."
  @spec index(t(), Block.t()) :: block_index() | nil
  def index(%__MODULE__{index_of: idx_of}, %Block{} = blk), do: Map.get(idx_of, MLIR.identity(blk))

  @doc "Returns predecessor block indices for `block_or_idx`."
  @spec predecessors(t(), block_ref()) :: [block_index()]
  def predecessors(%__MODULE__{preds: preds} = cfg, block_or_idx), do: elem(preds, resolve_index!(cfg, block_or_idx))

  @doc "Returns successor block indices for `block_or_idx`."
  @spec successors(t(), block_ref()) :: [block_index()]
  def successors(%__MODULE__{succs: succs} = cfg, block_or_idx), do: elem(succs, resolve_index!(cfg, block_or_idx))

  @doc "Returns the immediate dominator index of `block_or_idx`, or `nil` if unreachable/root."
  @spec idom(t(), block_ref()) :: block_index() | nil
  def idom(%__MODULE__{idom: idom} = cfg, block_or_idx) do
    idx = resolve_index!(cfg, block_or_idx)

    case elem(idom, idx) do
      p when p >= 0 and p != idx -> p
      _ -> nil
    end
  end

  @doc "Returns `true` if block `a` dominates block `b` in `cfg`."
  @spec dominates?(t(), block_ref(), block_ref()) :: boolean()
  def dominates?(%__MODULE__{idom: idom} = cfg, a, b) do
    ai = resolve_index!(cfg, a)
    bi = resolve_index!(cfg, b)
    dominates_index?(ai, bi, idom)
  end

  @doc "Returns the `MapSet` of block indices in the dominator subtree rooted at `block_or_idx`."
  @spec dom_subtree(t(), block_ref()) :: MapSet.t(block_index())
  def dom_subtree(%__MODULE__{dom_children: children} = cfg, block_or_idx) do
    collect_subtree(resolve_index!(cfg, block_or_idx), children, MapSet.new())
  end

  @doc "Returns the `MapSet` of block indices reachable from `roots` (a block/index or list thereof)."
  @spec reachable(t(), block_ref() | [block_ref()]) :: MapSet.t(block_index())
  def reachable(%__MODULE__{succs: succs} = cfg, roots) do
    worklist = roots |> List.wrap() |> Enum.map(&resolve_index!(cfg, &1))
    collect_reachable(worklist, succs, MapSet.new())
  end

  @doc "Returns `true` if the CFG or operation contains any CFG backedge."
  @spec has_backedge?(t() | Operation.t() | Region.t() | [Block.t()]) :: boolean()
  def has_backedge?(%__MODULE__{backedges: backedges}), do: backedges != []
  def has_backedge?(target), do: target |> analyze() |> has_backedge?()

  @doc """
  Computes natural loops grouped by loop header index.

  Multi-latch backedges sharing the same header are merged into a single loop `MapSet`.
  Returns `%{header_index => MapSet.t(block_index)}`.
  """
  @spec natural_loops(t()) :: %{optional(block_index()) => MapSet.t(block_index())}
  def natural_loops(%__MODULE__{count: 0}), do: %{}

  def natural_loops(%__MODULE__{preds: preds, backedges: backedges}) do
    backedges
    |> Enum.group_by(&elem(&1, 1), &elem(&1, 0))
    |> Map.new(fn {hdr, tails} ->
      {hdr, collect_natural_loop(tails, preds, MapSet.new([hdr]))}
    end)
  end

  @doc "Returns the `MapSet` of all block indices belonging to any natural loop."
  @spec loop_blocks(t()) :: MapSet.t(block_index())
  def loop_blocks(%__MODULE__{} = cfg) do
    cfg
    |> natural_loops()
    |> Map.values()
    |> Enum.reduce(MapSet.new(), &MapSet.union/2)
  end

  @doc "Maps each loop block index to the smallest natural loop `MapSet` containing it."
  @spec innermost_loops(t()) :: %{optional(block_index()) => MapSet.t(block_index())}
  def innermost_loops(%__MODULE__{} = cfg) do
    cfg
    |> natural_loops()
    |> Map.values()
    |> Enum.reduce(%{}, &assign_innermost_loop/2)
  end

  @doc "Returns incoming CFG edge counts per block identity across `cfg` or a list of blocks."
  @spec pred_counts(t() | [Block.t()]) :: %{optional(non_neg_integer()) => non_neg_integer()}
  def pred_counts(%__MODULE__{count: 0}), do: %{}

  def pred_counts(%__MODULE__{count: n, blocks: blocks, preds: preds}) do
    for i <- 0..(n - 1), into: %{} do
      {MLIR.identity(elem(blocks, i)), length(elem(preds, i))}
    end
  end

  def pred_counts(blocks) when is_list(blocks) do
    Enum.reduce(blocks, %{}, fn blk, acc ->
      succs = block_successors(blk)
      Enum.reduce(succs, acc, &Map.update(&2, MLIR.identity(&1), 1, fn c -> c + 1 end))
    end)
  end

  @doc """
  Walks the dominator tree in pre-order DFS, threading an immutable scoped environment `env`
  (automatically restored on subtree exit) and a persistent accumulator `acc`.

  `fun` receives `(block, idx, env, acc)` and returns `{child_env, next_acc}`.
  Returns the final `acc`.
  """
  @spec walk_dom_tree(t(), env, acc, (Block.t(), block_index(), env, acc -> {env, acc})) :: acc
        when env: var, acc: var
  def walk_dom_tree(%__MODULE__{count: 0}, _env, acc, _fun), do: acc

  def walk_dom_tree(%__MODULE__{} = cfg, env, acc, fun) when is_function(fun, 4) do
    do_walk_dom(cfg, 0, env, acc, fun)
  end

  @doc """
  Rebuilds a `cf.br`, `cf.cond_br`, or `cf.switch` terminator with `new_edges` (each `{dest_block, args}`),
  preserving any attributes listed in `opts[:preserve_attrs]`, and safely erases the old terminator.

  Returns the newly inserted terminator `MLIR.Operation`.
  """
  @spec rebuild_terminator!(RewriterBase.rewriter_like(), Operation.t(), [edge()], keyword()) :: Operation.t()
  def rebuild_terminator!(rewriter, %Operation{} = term, new_edges, opts \\ []) when is_list(new_edges) do
    base = RewriterBase.to_base(rewriter)
    RewriterBase.set_insertion_point_before(base, term)
    new_term = emit_rebuilt_terminator(base, term, Operation.name(term), new_edges)
    preserve_terminator_attrs(term, new_term, Keyword.get(opts, :preserve_attrs, []))
    RewriterBase.erase_safe!(base, term)
    new_term
  end

  @doc """
  Replaces `term` with an unconditional `cf.br dest_block(args)` and safely erases `term`.

  Options:
  - `:preserve_attrs` - list of attribute names to copy from `term` to the new `cf.br`.
  """
  @spec replace_with_branch!(RewriterBase.rewriter_like(), Operation.t(), Block.t(), [MLIR.Value.t()], keyword()) ::
          Operation.t()
  def replace_with_branch!(rewriter, %Operation{} = term, %Block{} = dest, args \\ [], opts \\ []) do
    base = RewriterBase.to_base(rewriter)
    RewriterBase.set_insertion_point_before(base, term)
    new_term = RewriterBase.emit_op(base, term, "cf.br", [{dest, args}])
    preserve_terminator_attrs(term, new_term, Keyword.get(opts, :preserve_attrs, []))
    RewriterBase.erase_safe!(base, term)
    new_term
  end

  @doc """
  Prunes unused block arguments on non-entry blocks whose predecessors are all `cf.br`, `cf.cond_br`,
  or `cf.switch`, updating predecessor edges and erasing the unused block arguments.

  Options:
  - `:region` - region index when given an `MLIR.Operation` (default `0`).
  - `:keep_block?` - predicate `fn block -> boolean end` for blocks whose arguments must stay intact.
  - `:preserve_attrs` - terminator attribute names preserved when rewriting predecessor branches.

  Returns the number of pruned block arguments.
  """
  @spec prune_unused_block_args!(RewriterBase.rewriter_like(), Operation.t() | Region.t(), keyword()) ::
          non_neg_integer()
  def prune_unused_block_args!(rewriter, target, opts \\ []) when is_list(opts) do
    blocks = resolve_raw_blocks(target, Keyword.get(opts, :region, 0))
    keep_block? = Keyword.get(opts, :keep_block?, fn _ -> false end)
    preserve = Keyword.get(opts, :preserve_attrs, [])

    case blocks do
      [_entry | rest] -> do_prune_unused_args(rewriter, blocks, rest, keep_block?, preserve)
      _ -> 0
    end
  end

  # --- Private helpers ---

  defp resolve_blocks(blocks, _opts) when is_list(blocks), do: blocks

  defp resolve_blocks(target, opts) do
    region_idx = Keyword.get(opts, :region, 0)

    case Keyword.get(opts, :order, :rpo) do
      :rpo -> rpo_blocks(target, region_idx)
      :raw -> resolve_raw_blocks(target, region_idx)
    end
  end

  defp resolve_raw_blocks(%Operation{} = op, region_idx), do: Operation.blocks(op, region_idx)
  defp resolve_raw_blocks(%Region{} = region, _region_idx), do: Region.blocks(region)

  defp rpo_from_blocks([]), do: []

  defp rpo_from_blocks([entry | _]) do
    {_seen, post_order} = dfs_post_order(entry, MapSet.new(), [])
    post_order
  end

  defp dfs_post_order(blk, seen, acc) do
    id = MLIR.identity(blk)

    if MapSet.member?(seen, id) do
      {seen, acc}
    else
      seen = MapSet.put(seen, id)
      {seen, acc} = Enum.reduce(block_successors(blk), {seen, acc}, &dfs_post_order(&1, elem(&2, 0), elem(&2, 1)))
      {seen, [blk | acc]}
    end
  end

  defp build_graph(order) do
    n = length(order)
    blocks = List.to_tuple(order)
    idx_of = order |> Enum.with_index() |> Map.new(fn {b, i} -> {MLIR.identity(b), i} end)
    {preds, succs, backedges} = collect_edges(n, blocks, idx_of)
    %__MODULE__{blocks: blocks, count: n, index_of: idx_of, preds: preds, succs: succs, backedges: backedges}
  end

  defp collect_edges(0, _blocks, _idx_of), do: {{}, {}, []}

  defp collect_edges(n, blocks, idx_of) do
    init = {Tuple.duplicate([], n), Tuple.duplicate([], n), []}

    {preds, succs, backedges} =
      Enum.reduce(0..(n - 1), init, fn i, acc ->
        blk = elem(blocks, i)
        Enum.reduce(block_successors(blk), acc, &record_edge(i, &1, idx_of, &2))
      end)

    succs = for i <- 0..(n - 1), do: Enum.reverse(elem(succs, i))
    {preds, List.to_tuple(succs), backedges}
  end

  defp record_edge(i, succ, idx_of, {preds, succs, backedges}) do
    case Map.get(idx_of, MLIR.identity(succ)) do
      nil ->
        {preds, succs, backedges}

      j ->
        preds = put_elem(preds, j, [i | elem(preds, j)])
        succs = put_elem(succs, i, [j | elem(succs, i)])
        backedges = if j <= i, do: [{i, j} | backedges], else: backedges
        {preds, succs, backedges}
    end
  end

  defp attach_dom_tree(%__MODULE__{count: 0} = cfg), do: cfg

  defp attach_dom_tree(%__MODULE__{count: n, preds: preds} = cfg) do
    idom = compute_idom(n, preds)
    children = build_dom_children(n, idom)
    %{cfg | idom: idom, dom_children: children}
  end

  defp compute_idom(n, preds) do
    init = put_elem(Tuple.duplicate(-1, n), 0, 0)
    refine_idom(init, n, preds)
  end

  defp refine_idom(idom, n, preds) do
    {next, changed?} = Enum.reduce(1..(n - 1)//1, {idom, false}, &update_block_idom(&1, preds, &2))
    if changed?, do: refine_idom(next, n, preds), else: next
  end

  defp update_block_idom(b, preds, {id, ch}) do
    case Enum.filter(elem(preds, b), &(elem(id, &1) != -1)) do
      [] ->
        {id, ch}

      [first | rest] ->
        new_d = Enum.reduce(rest, first, &idom_intersect(&2, &1, id))
        if new_d != elem(id, b), do: {put_elem(id, b, new_d), true}, else: {id, ch}
    end
  end

  defp idom_intersect(a, b, _idom) when a == b, do: a
  defp idom_intersect(a, b, idom) when a > b, do: idom_intersect(elem(idom, a), b, idom)
  defp idom_intersect(a, b, idom), do: idom_intersect(a, elem(idom, b), idom)

  defp build_dom_children(n, idom) do
    Enum.reduce(1..(n - 1)//1, %{}, fn i, acc ->
      p = elem(idom, i)
      if p >= 0, do: Map.update(acc, p, [i], &[i | &1]), else: acc
    end)
    |> Map.new(fn {k, vs} -> {k, Enum.reverse(vs)} end)
  end

  defp dominates_index?(a, b, _idom) when a == b, do: true
  defp dominates_index?(a, b, _idom) when b <= a or b <= 0, do: false

  defp dominates_index?(a, b, idom) do
    p = elem(idom, b)
    if p < 0 or p == b, do: false, else: dominates_index?(a, p, idom)
  end

  defp collect_subtree(idx, children, acc) do
    acc = MapSet.put(acc, idx)
    Enum.reduce(Map.get(children, idx, []), acc, &collect_subtree(&1, children, &2))
  end

  defp collect_reachable([], _succs, seen), do: seen

  defp collect_reachable([cur | rest], succs, seen) do
    if MapSet.member?(seen, cur) do
      collect_reachable(rest, succs, seen)
    else
      collect_reachable(elem(succs, cur) ++ rest, succs, MapSet.put(seen, cur))
    end
  end

  defp collect_natural_loop([], _preds, seen), do: seen

  defp collect_natural_loop([cur | rest], preds, seen) do
    if MapSet.member?(seen, cur) do
      collect_natural_loop(rest, preds, seen)
    else
      collect_natural_loop(elem(preds, cur) ++ rest, preds, MapSet.put(seen, cur))
    end
  end

  defp assign_innermost_loop(loop_set, acc) do
    sz = MapSet.size(loop_set)
    Enum.reduce(loop_set, acc, &put_smaller_loop(&1, loop_set, sz, &2))
  end

  defp put_smaller_loop(bid, loop_set, sz, acc) do
    case Map.get(acc, bid) do
      nil -> Map.put(acc, bid, loop_set)
      prev -> if sz < MapSet.size(prev), do: Map.put(acc, bid, loop_set), else: acc
    end
  end

  defp do_walk_dom(cfg, idx, env, acc, fun) do
    {child_env, acc} = fun.(elem(cfg.blocks, idx), idx, env, acc)
    children = Map.get(cfg.dom_children, idx, [])
    Enum.reduce(children, acc, &do_walk_dom(cfg, &1, child_env, &2, fun))
  end

  defp resolve_index!(%__MODULE__{count: n}, idx) when is_integer(idx) and idx >= 0 and idx < n, do: idx

  defp resolve_index!(%__MODULE__{index_of: idx_of}, %Block{} = blk) do
    case Map.get(idx_of, MLIR.identity(blk)) do
      nil -> raise ArgumentError, "block is not part of this CFG snapshot"
      idx -> idx
    end
  end

  defp block_successors(blk) do
    case Block.terminator(blk) do
      nil -> []
      term -> Operation.successors_list(term)
    end
  end

  defp emit_rebuilt_terminator(base, term, "cf.br", [edge]) do
    RewriterBase.emit_op(base, term, "cf.br", [edge])
  end

  defp emit_rebuilt_terminator(base, term, "cf.cond_br", [t_edge, f_edge] = edges) do
    [cond_v | _] = Operation.operands_list(term)
    ctx = MLIR.context(term)
    sizes = Attribute.dense_array([1, length(elem(t_edge, 1)), length(elem(f_edge, 1))], Native.I32, ctx: ctx)
    RewriterBase.emit_op(base, term, "cf.cond_br", [cond_v | edges] ++ [operandSegmentSizes: sizes])
  end

  defp emit_rebuilt_terminator(base, term, "cf.switch", [{_def_blk, def_args} = def_edge | case_edges]) do
    [flag | _] = Operation.operands_list(term)
    ctx = MLIR.context(term)
    case_arg_lens = Enum.map(case_edges, &length(elem(&1, 1)))
    total_case_args = Enum.sum(case_arg_lens)

    attrs = [
      operandSegmentSizes: Attribute.dense_array([1, length(def_args), total_case_args], Native.I32, ctx: ctx),
      case_operand_segments: Attribute.dense_array(case_arg_lens, Native.I32, ctx: ctx),
      case_values: term["case_values"]
    ]

    RewriterBase.emit_op(base, term, "cf.switch", [flag, def_edge | case_edges] ++ attrs)
  end

  defp emit_rebuilt_terminator(_base, _term, op_name, _edges) do
    raise ArgumentError, "rebuild_terminator! supports cf.br, cf.cond_br, and cf.switch, got: #{op_name}"
  end

  defp preserve_terminator_attrs(_src, _dst, []), do: :ok
  defp preserve_terminator_attrs(src, dst, attrs), do: Operation.copy_attributes(src, dst, only: attrs)

  defp do_prune_unused_args(rewriter, all_blocks, candidates, keep_block?, preserve) do
    drops_by_block = collect_unused_arg_drops(candidates, all_blocks, keep_block?)

    if map_size(drops_by_block) == 0 do
      0
    else
      rewrite_predecessors_for_drops!(rewriter, all_blocks, drops_by_block, preserve)
      erase_dropped_block_args!(candidates, drops_by_block)
    end
  end

  defp collect_unused_arg_drops(candidates, all_blocks, keep_block?) do
    supported_preds = supported_target_blocks(all_blocks)

    for blk <- candidates,
        bid = MLIR.identity(blk),
        not keep_block?.(blk),
        MapSet.member?(supported_preds, bid),
        drops = unused_arg_indices(blk),
        drops != [],
        into: %{},
        do: {bid, drops}
  end

  defp supported_target_blocks(all_blocks) do
    {ok, bad} = Enum.reduce(all_blocks, {MapSet.new(), MapSet.new()}, &classify_term_targets/2)
    MapSet.difference(ok, bad)
  end

  defp classify_term_targets(blk, {ok, bad}) do
    case Block.terminator(blk) do
      nil ->
        {ok, bad}

      term ->
        supported? = Operation.name(term) in ~w(cf.br cf.cond_br cf.switch)
        ids = Enum.map(Operation.successors_list(term), &MLIR.identity/1)

        if supported?,
          do: {Enum.reduce(ids, ok, &MapSet.put(&2, &1)), bad},
          else: {ok, Enum.reduce(ids, bad, &MapSet.put(&2, &1))}
    end
  end

  defp unused_arg_indices(blk) do
    blk
    |> Block.arguments()
    |> Enum.with_index()
    |> Enum.flat_map(fn {arg, idx} -> if MLIR.Value.has_uses?(arg), do: [], else: [idx] end)
  end

  defp rewrite_predecessors_for_drops!(rewriter, all_blocks, drops_by_block, preserve) do
    Enum.each(all_blocks, &maybe_rewrite_pred_for_drops!(&1, rewriter, drops_by_block, preserve))
  end

  defp maybe_rewrite_pred_for_drops!(blk, rewriter, drops_by_block, preserve) do
    with term when not is_nil(term) <- Block.terminator(blk),
         true <- Enum.any?(Operation.successors_list(term), &Map.has_key?(drops_by_block, MLIR.identity(&1))) do
      new_edges = term |> terminator_edges() |> Enum.map(&prune_edge_args(&1, drops_by_block))
      rebuild_terminator!(rewriter, term, new_edges, preserve_attrs: preserve)
    end
  end

  defp prune_edge_args({dst, args}, drops_by_block) do
    case Map.get(drops_by_block, MLIR.identity(dst)) do
      nil -> {dst, args}
      drop_indices -> {dst, drop_at_indices(args, MapSet.new(drop_indices))}
    end
  end

  defp terminator_edges(term) do
    succs = Operation.successors_list(term)
    operands = Operation.operands_list(term)

    case Operation.name(term) do
      "cf.br" ->
        [{hd(succs), operands}]

      "cf.cond_br" ->
        [1, t_len, f_len] = Attribute.dense_i32_array_values(term["operandSegmentSizes"])
        [t_blk, f_blk] = succs
        {t_args, rest} = Enum.split(tl(operands), t_len)
        [{t_blk, t_args}, {f_blk, Enum.take(rest, f_len)}]

      "cf.switch" ->
        [1, def_len, _] = Attribute.dense_i32_array_values(term["operandSegmentSizes"])
        case_lens = Attribute.dense_i32_array_values(term["case_operand_segments"])
        [def_blk | case_blks] = succs
        {def_args, rest} = Enum.split(tl(operands), def_len)
        {case_arg_lists, _} = Enum.map_reduce(case_lens, rest, &Enum.split(&2, &1))
        [{def_blk, def_args} | Enum.zip(case_blks, case_arg_lists)]
    end
  end

  defp drop_at_indices(list, drop_set) do
    list
    |> Enum.with_index()
    |> Enum.flat_map(fn {item, idx} -> if MapSet.member?(drop_set, idx), do: [], else: [item] end)
  end

  defp erase_dropped_block_args!(candidates, drops_by_block) do
    Enum.reduce(candidates, 0, fn blk, total ->
      case Map.get(drops_by_block, MLIR.identity(blk)) do
        nil ->
          total

        drops ->
          Block.erase_arguments(blk, drops)
          total + length(drops)
      end
    end)
  end
end
