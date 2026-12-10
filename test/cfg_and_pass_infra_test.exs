defmodule Beaver.CFGAndPassInfraTest do
  use ExUnit.Case, async: true

  alias Beaver.{MLIR, Walker}
  alias Beaver.MLIR.{Block, CFG, Context, IRBatch, IRRewriter, Module, Operation, RewriterBase, SymbolTable, Value}
  alias Beaver.MLIR.IRBatch.Expressions, as: E
  alias Beaver.MLIR.Pass.Fixpoint

  @loop_and_diamond_mlir """
  module {
    func.func @nested(%n: i64, %flag: i1) -> i64 {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      cf.br ^outer(%c0 : i64)
    ^outer(%i: i64):
      %cond_o = arith.cmpi slt, %i, %n : i64
      cf.cond_br %cond_o, ^inner(%c0, %i : i64, i64), ^exit(%i : i64)
    ^inner(%j: i64, %acc: i64):
      %cond_i = arith.cmpi slt, %j, %n : i64
      cf.cond_br %cond_i, ^inner_step, ^outer_latch
    ^inner_step:
      %j1 = arith.addi %j, %c1 : i64
      %acc1 = arith.addi %acc, %c1 : i64
      cf.br ^inner(%j1, %acc1 : i64, i64)
    ^outer_latch:
      %i1 = arith.addi %i, %c1 : i64
      cf.cond_br %flag, ^outer(%i1 : i64), ^alt_latch
    ^alt_latch:
      cf.br ^outer(%i1 : i64)
    ^exit(%res: i64):
      return %res : i64
    }
  }
  """

  test "CFG.analyze computes RPO, dominator tree, natural loops, innermost loops, and scoped dom-tree walks" do
    Context.with_context(fn ctx ->
      Module.with_module(ctx, @loop_and_diamond_mlir, fn module ->
        [func] = Walker.find_ops(module, ["func.func"])
        cfg = CFG.analyze(func)

        assert cfg.count == 7
        assert CFG.has_backedge?(cfg)
        assert CFG.has_backedge?(func)
        assert CFG.idom(cfg, 0) == nil

        # Entry dominates every reachable block.
        for idx <- 0..(cfg.count - 1) do
          assert CFG.dominates?(cfg, 0, idx)
        end

        assert MapSet.size(CFG.dom_subtree(cfg, 0)) == 7
        assert MapSet.size(CFG.reachable(cfg, 0)) == 7

        loops = CFG.natural_loops(cfg)
        # Outer loop (multi-latch: ^outer_latch and ^alt_latch) + inner loop (^inner_step).
        assert map_size(loops) == 2

        loop_sizes = loops |> Map.values() |> Enum.map(&MapSet.size/1) |> Enum.sort()
        assert loop_sizes == [2, 5]

        innermost = CFG.innermost_loops(cfg)
        assert map_size(innermost) == 5
        assert Enum.count(Map.values(innermost), &(MapSet.size(&1) == 2)) == 2

        counts = CFG.pred_counts(cfg)
        assert map_size(counts) == 7

        # Scoped dom-tree walk must isolate sibling environments while propagating parent bindings.
        depths =
          CFG.walk_dom_tree(cfg, 0, %{}, fn _blk, idx, depth, acc ->
            {depth + 1, Map.put(acc, idx, depth)}
          end)

        assert depths[0] == 0
        assert map_size(depths) == 7
      end)
    end)
  end

  test "CFG.rebuild_terminator!, replace_with_branch!, and prune_unused_block_args! preserve valid MLIR" do
    mlir = """
    module {
      func.func @prune_me(%a: i64, %b: i64, %c: i1) -> i64 {
        cf.cond_br %c, ^join(%a, %b : i64, i64), ^other(%b, %a : i64, i64) {my.tag = "keep"}
      ^other(%x: i64, %unused_o: i64):
        cf.br ^join(%x, %unused_o : i64, i64)
      ^join(%used: i64, %unused_j: i64):
        return %used : i64
      }
    }
    """

    Context.with_context(fn ctx ->
      Module.with_module(ctx, mlir, fn module ->
        [func] = Walker.find_ops(module, ["func.func"])

        pruned =
          IRRewriter.with_rewriter(ctx, fn r ->
            CFG.prune_unused_block_args!(r, func, preserve_attrs: ["my.tag"])
          end)

        # %unused_j is pruned first, leaving %unused_o unused if run again; in one pass %unused_j is dropped.
        assert pruned >= 1
        assert MLIR.verify!(module)

        [entry | _] = Operation.blocks(func)
        cond_term = Block.terminator(entry)
        assert Operation.attribute_value(cond_term, "my.tag") == "keep"

        # Now replace cond_br with unconditional branch to ^join.
        [_entry, _other, join_blk] = Operation.blocks(func)
        [a_arg | _] = Block.arguments(entry)

        IRRewriter.with_rewriter(ctx, fn r ->
          new_br = CFG.replace_with_branch!(r, cond_term, join_blk, [a_arg], preserve_attrs: ["my.tag"])
          assert Operation.name(new_br) == "cf.br"
          assert Operation.attribute_value(new_br, "my.tag") == "keep"
        end)

        assert MLIR.verify!(module)
      end)
    end)
  end

  test "CFG.rebuild_terminator! handles cf.switch cleanly" do
    mlir = """
    module {
      func.func @sw(%k: i32, %x: i64) -> i64 {
        cf.switch %k : i32, [
          default: ^def(%x : i64),
          0: ^c0(%x : i64),
          1: ^c1(%x : i64)
        ]
      ^def(%v0: i64):
        return %v0 : i64
      ^c0(%v1: i64):
        return %v1 : i64
      ^c1(%v2: i64):
        return %v2 : i64
      }
    }
    """

    Context.with_context(fn ctx ->
      Module.with_module(ctx, mlir, fn module ->
        [func] = Walker.find_ops(module, ["func.func"])
        [entry, def_blk, c0_blk, c1_blk] = Operation.blocks(func)
        [_k, x] = Block.arguments(entry)
        term = Block.terminator(entry)

        IRRewriter.with_rewriter(ctx, fn r ->
          rebuilt = CFG.rebuild_terminator!(r, term, [{def_blk, [x]}, {c1_blk, [x]}, {c0_blk, [x]}])
          assert Operation.name(rebuilt) == "cf.switch"
        end)

        assert MLIR.verify!(module)
      end)
    end)
  end

  test "Value, Operation, SymbolTable convenience sugar and RewriterBase.emit_expr/staged_rewrite" do
    spec = %{
      name: "calc",
      inputs: [a: :i64, b: :i64],
      results: [:i64],
      blocks: [
        %{
          name: :entry,
          body: [
            %{name: "arith.muli", operands: [:a, :b], results: [:i64], attributes: [], bind: :dead},
            %{name: "arith.addi", operands: [:a, :b], results: [:i64], attributes: [], bind: :sum},
            %{
              name: "func.call",
              operands: [:sum],
              results: [:i64],
              attributes: [callee: {:flat_symbol, "external_helper"}],
              bind: :ext
            },
            %{name: "func.return", operands: [:ext], results: [], attributes: [], bind: nil}
          ]
        }
      ]
    }

    Context.with_context(fn ctx ->
      module = IRBatch.build_module!(ctx, [spec], verify: false)

      try do
        # SymbolTable.declare_called_functions! infers @external_helper automatically.
        SymbolTable.declare_called_functions!(module)
        assert MLIR.verify!(module)
        sigs = SymbolTable.function_signatures(module)
        assert sigs["external_helper"] == {["i64"], ["i64"]}

        [func | _] = Enum.filter(Walker.find_ops(module, ["func.func"]), &(Operation.blocks(&1) != []))
        [entry] = Operation.blocks(func)
        [dead_op, sum_op, call_op, _ret_op] = Block.operations_list(entry)
        [sum_val] = Operation.results_list(sum_op)
        [a_val, b_val] = Block.arguments(entry)

        assert Value.defining_op(sum_val) |> MLIR.identity() == MLIR.identity(sum_op)
        assert Value.defining_op(a_val) == nil
        assert Value.has_one_use?(sum_val)
        assert Value.use_count(sum_val) == 1
        assert Value.single_user(sum_val) |> MLIR.identity() == MLIR.identity(call_op)
        assert length(Value.users(sum_val)) == 1
        assert Value.used_only_in_block?(sum_val, entry)
        assert Operation.attribute_value(call_op, "callee") == "external_helper"
        assert Operation.attribute_value(call_op, "missing_attr", :fallback) == :fallback

        # RewriterBase.staged_rewrite safely removes dead ops while emit_expr evaluates deferred IRBatch expressions.
        IRRewriter.with_rewriter(ctx, fn r ->
          removed =
            RewriterBase.staged_rewrite(
              r,
              Block.operations_list(entry),
              fn op ->
                case Operation.results_list(op) do
                  [res] -> if not Value.has_uses?(res) and Operation.name(op) == "arith.muli", do: op
                  _ -> nil
                end
              end,
              fn op, rw -> RewriterBase.erase_safe!(rw, op) end
            )

          assert removed == 1
          assert dead_op != nil

          RewriterBase.set_insertion_point_before(r, sum_op)
          expr = E.select(E.cmp(:sgt, a_val, b_val), E.add(a_val, E.int(1)), E.sub(b_val, E.int(1)))
          replacement = RewriterBase.emit_expr(r, sum_op, expr)
          RewriterBase.replace_and_erase!(r, sum_op, replacement)
        end)

        assert MLIR.verify!(module)

        # Operation.replace_operands swaps operands cleanly.
        [new_call] = Walker.find_ops(module, ["func.call"])
        [orig_arg] = Operation.operands_list(new_call)
        replaced = Operation.replace_operands(new_call, %{MLIR.identity(orig_arg) => a_val})
        assert replaced == 1
        assert MLIR.verify!(module)
      after
        Module.destroy(module)
      end
    end)
  end

  test "Pass.Fixpoint drives iterative passes to convergence and reports per-pass stats" do
    spec = %{
      name: "dead_chain",
      inputs: [x: :i64],
      results: [:i64],
      blocks: [
        %{
          name: :entry,
          body: [
            %{name: "arith.addi", operands: [:x, :x], results: [:i64], attributes: [], bind: :d1},
            %{name: "arith.addi", operands: [:d1, :x], results: [:i64], attributes: [], bind: :d2},
            %{name: "func.return", operands: [:x], results: [], attributes: [], bind: nil}
          ]
        }
      ]
    }

    Context.with_context(fn ctx ->
      Module.with_module(IRBatch.build_module!(ctx, [spec]), fn module ->
        # Each round deletes at most one unused arith.addi, requiring 2 change rounds + 1 fixed-point round.
        erase_one_dead = fn mod ->
          dead =
            mod
            |> Walker.find_ops(["arith.addi"])
            |> Enum.find(fn op ->
              [res] = Operation.results_list(op)
              not Value.has_uses?(res)
            end)

          if dead do
            IRRewriter.with_rewriter(ctx, &RewriterBase.erase_safe!(&1, dead))
            :changed
          else
            :unchanged
          end
        end

        {_mod, report} =
          Fixpoint.run!(module, [{:dce_one, erase_one_dead}],
            max_iters: 6,
            verify_each?: true,
            verify_final?: true,
            return_report?: true
          )

        assert report.converged?
        assert report.iterations == 3
        assert report.total_changes == 2

        assert [%{name: :dce_one, runs: 3, changes: 2}] =
                 Enum.map(report.passes, &Map.take(&1, [:name, :runs, :changes]))

        assert Walker.find_ops(module, ["arith.addi"]) == []
      end)
    end)
  end

  test "Pass.Fixpoint honors max_iters limit when passes never converge" do
    {val, report} =
      Fixpoint.run!(0, [{:inc, fn n -> {:changed, n + 1} end}], max_iters: 3, return_report?: true)

    assert val == 3
    refute report.converged?
    assert report.iterations == 3
    assert report.total_changes == 3
  end
end
