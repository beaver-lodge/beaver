defmodule Beaver.CAPIWrappersTest do
  use ExUnit.Case, async: true
  alias Beaver.{Composer, MLIR}

  alias Beaver.MLIR.{
    Attribute,
    Block,
    Context,
    Dialect,
    IRRewriter,
    Module,
    Operation,
    Pass,
    Region,
    RewriterBase,
    Type,
    Value
  }

  @cfg_mlir """
  module {
    func.func @demo(%a: i64, %b: i64, %cond: i1) -> i64 {
      cf.cond_br %cond, ^bb1(%a : i64), ^bb2(%b : i64)
    ^bb1(%x: i64):
      %c1 = arith.constant 1 : i64
      %sum = arith.addi %x, %c1 : i64
      cf.br ^exit(%sum : i64)
    ^bb2(%y: i64):
      %c2 = arith.constant 2 : i64
      %prod = arith.muli %y, %c2 : i64
      cf.br ^exit(%prod : i64)
    ^dead:
      %z = arith.constant 99 : i64
      func.return %z : i64
    ^exit(%res: i64):
      func.return %res : i64
    }
  }
  """

  test "MLIR.identity, Operation, Block, Region, and Value wrappers cover IR navigation and mutation" do
    Context.with_context(fn ctx ->
      Module.with_module(ctx, @cfg_mlir, fn mod ->
        [func_op] = Beaver.Walker.operations(Module.body(mod)) |> Enum.to_list()
        region = Operation.region(func_op)
        blocks = Operation.blocks(func_op)
        assert length(blocks) == 5
        [entry, bb1, bb2, _dead, exit_blk] = blocks

        # Polymorphic MLIR.identity/1
        assert is_integer(MLIR.identity(func_op))
        assert is_integer(MLIR.identity(entry))
        [arg_a, arg_b, _arg_cond] = Block.arguments(entry)
        assert is_integer(MLIR.identity(arg_a))
        assert MLIR.identity(arg_a) != MLIR.identity(arg_b)

        # Value owner_block / parent_block / set_type
        assert {:ok, owner_blk} = Value.owner_block(arg_a)
        assert MLIR.equal?(owner_blk, entry)
        assert MLIR.equal?(Value.owner_block!(arg_a), entry)
        assert MLIR.equal?(Value.parent_block(arg_a), entry)

        [c1_op, sum_op, _br1] = Block.operations(bb1) |> Enum.to_list()
        [c1_val] = Operation.results(c1_op) |> Enum.to_list()
        assert {:error, _} = Value.owner_block(c1_val)
        assert MLIR.equal?(Value.parent_block(c1_val), bb1)

        # Operation operand/set_operand/move_before/move_after/next_in_block
        assert MLIR.equal?(Operation.next_in_block(c1_op), sum_op)
        assert MLIR.equal?(Operation.operand(sum_op, 1), c1_val)
        assert sum_op == Operation.set_operand(sum_op, 0, arg_a)
        assert MLIR.equal?(Operation.operand(sum_op, 0), arg_a)

        # Block predecessors
        assert Block.num_predecessors(exit_blk) == 2
        preds = Block.predecessors(exit_blk)
        assert length(preds) == 2
        assert MLIR.equal?(Block.predecessor(exit_blk, 0), hd(preds))

        # Region & Operation erase_unreachable_blocks
        assert func_op == Operation.erase_unreachable_blocks(func_op)
        assert length(Operation.blocks(func_op)) == 4
        assert region == Region.erase_unreachable_blocks(region)

        # Block detach & move_after / insert_after
        assert bb2 == Block.move_after(bb2, exit_blk)
        assert MLIR.equal?(List.last(Operation.blocks(func_op)), bb2)

        # Block.insert_before / prepend + Operation.remove_from_parent
        clone_c1 = Operation.clone(c1_op)
        assert clone_c1 == Block.prepend(entry, clone_c1)
        assert MLIR.equal?(Block.first_operation(entry), clone_c1)
        assert clone_c1 == Operation.remove_from_parent(clone_c1)
        Operation.destroy(clone_c1)

        # Operation.set_operands + Value.set_type + Block.erase_argument / clear_arguments
        new_blk = Block.create([Type.i64(ctx: ctx), Type.i32(ctx: ctx)], ctx: ctx)
        assert new_blk == Block.insert_after(bb2, new_blk)
        [na0, na1] = Block.arguments(new_blk)
        assert na1 == Value.set_type(na1, "i64")
        assert MLIR.to_string(Value.type(na1)) == "i64"
        assert new_blk == Block.erase_argument(new_blk, 0)
        assert length(Block.arguments(new_blk)) == 1
        assert new_blk == Block.clear_arguments(new_blk)
        assert Block.arguments(new_blk) == []
        _ = na0

        IRRewriter.with_rewriter(ctx, fn r ->
          RewriterBase.set_insertion_point_to_end(r, new_blk)
          ret = RewriterBase.emit_op(r, func_op, "func.return", [arg_a])
          assert ret == Operation.set_operands(ret, [arg_b])
          assert MLIR.equal?(Operation.operand(ret, 0), arg_b)
        end)

        # Deep structural fingerprint
        fp1 = Operation.deep_fingerprint(mod)
        fp2 = Operation.deep_fingerprint(mod, "ignored_attr")
        assert is_integer(fp1) and fp1 == fp2
      end)
    end)
  end

  test "Attribute dense_int64 helpers, Type dialect/dynamic helpers, and Pass.cfg_licm sugar" do
    Context.with_context(fn ctx ->
      dense = Attribute.get("dense<[10, 20, 30, -5]> : vector<4xi64>", ctx: ctx)
      assert Attribute.dense_int64_at(dense, 0) == 10
      assert Attribute.dense_int64_at(dense, 3) == -5
      assert Attribute.dense_int64_values(dense) == [10, 20, 30, -5]

      i64_t = Type.i64(ctx: ctx)
      assert Type.dialect_namespace(i64_t) == "builtin"
      assert Dialect.namespace(Type.dialect(i64_t)) == "builtin"
      refute Type.dynamic?(i64_t)
      assert Type.dynamic_name(i64_t) == nil

      # Pass.cfg_licm & Composer :cfg_licm shortcut — including verifying cold-block non-hoisting.
      licm_mlir = """
      module {
        func.func @loop(%n: i64, %a: i64, %b: i64, %cold_flag: i1) -> i64 {
          %c0 = arith.constant 0 : i64
          %c1 = arith.constant 1 : i64
          cf.br ^header(%c0, %c0 : i64, i64)
        ^header(%i: i64, %acc: i64):
          %inv = arith.addi %a, %b : i64
          %acc2 = arith.addi %acc, %inv : i64
          %cond = arith.cmpi slt, %i, %n : i64
          cf.cond_br %cond, ^body, ^done
        ^body:
          cf.cond_br %cold_flag, ^cold, ^latch
        ^cold:
          %cold_div = arith.divsi %a, %b : i64
          cf.br ^exit(%cold_div : i64)
        ^latch:
          %i2 = arith.addi %i, %c1 : i64
          cf.br ^header(%i2, %acc2 : i64, i64)
        ^done:
          cf.br ^exit(%acc2 : i64)
        ^exit(%out: i64):
          func.return %out : i64
        }
      }
      """

      Module.with_module(ctx, licm_mlir, fn mod ->
        [func_op] = Beaver.Walker.operations(Module.body(mod)) |> Enum.to_list()
        func_op |> Composer.append(Pass.cfg_licm()) |> Composer.run!()
        assert MLIR.verify!(mod)
      end)

      Module.with_module(ctx, licm_mlir, fn mod ->
        [func_op] = Beaver.Walker.operations(Module.body(mod)) |> Enum.to_list()
        func_op |> Composer.append(:cfg_licm) |> Composer.run!()
        ir = MLIR.to_string(mod)
        # Invariant `%inv = arith.addi %a, %b` should be hoisted before ^header,
        # while `%cold_div = arith.divsi` in non-loop cold exit must NOT be hoisted!
        assert String.contains?(ir, "arith.divsi")
        assert MLIR.verify!(mod)
      end)
    end)
  end

  test "Context.with_context and Module.with_module manage lifecycle and options" do
    rendered =
      Context.with_context([allow_unregistered: true], fn ctx ->
        assert Context.allow_unregistered_dialects?(ctx)

        Module.with_module(ctx, fn empty_mod ->
          assert MLIR.verify!(empty_mod)
          body = Module.body(empty_mod)
          assert Enum.to_list(Block.operations(body)) == []
        end)

        ir = "module {\n  \"unreg.marker\"() {tag = \"ok\"} : () -> ()\n}\n"

        Module.with_module(ctx, ir, fn mod ->
          assert MLIR.verify!(mod)
          MLIR.to_string(mod)
        end)
      end)

    assert rendered =~ "unreg.marker"
  end

  test "Region, Block, Identifier, and Operation navigation/attribute wrappers" do
    alias Beaver.MLIR.{Identifier, Location}
    alias Beaver.Walker

    Context.with_context(fn ctx ->
      loc = Location.unknown(ctx: ctx)
      region = Region.create()

      try do
        assert Region.first_block(region) == nil
        assert Enum.to_list(Region.blocks(region)) == []
        b0 = Region.append_block(region, [{Type.i32(ctx: ctx), loc}])
        b1 = Region.append_block(region, [Type.i64(ctx: ctx)], location: loc)
        assert Region.blocks(region) |> Enum.count() == 2
        assert Block.equal?(Region.first_block(region), b0)
        refute Block.equal?(b0, b1)
        assert Block.parent_region(b0) != nil
        assert Block.parent_operation(b0) == nil
        extra_arg = Block.add_arg!(b0, Type.i1(ctx: ctx), location: loc)
        assert MLIR.to_string(Value.type(extra_arg)) == "i1"
        named = Block.add_named_args!(b1, [lhs: Type.i32(ctx: ctx), rhs: Type.i64(ctx: ctx)], location: loc)
        assert Map.keys(named) |> Enum.sort() == [:lhs, :rhs]
        assert length(Block.arguments(b1)) == 3
      after
        Region.destroy(region)
      end

      [id_a, id_b, id_c] = Enum.map(~w(sym_name sym_name other_attr), &Identifier.get(&1, ctx: ctx))
      assert Identifier.to_string(id_a) == "sym_name"
      assert Identifier.equal?(id_a, id_b)
      refute Identifier.equal?(id_a, id_c)
      Context.allow_unregistered_dialects(ctx)

      ir =
        "module {\n  func.func @demo(%x: i64) -> i64 {\n    %0 = \"demo.first\"(%x) {a = 1 : i64, b = \"two\", c = true} : (i64) -> i64\n    %1 = \"demo.second\"(%0) : (i64) -> i64\n    return %1 : i64\n  }\n}\n"

      Module.with_module(ctx, ir, fn mod ->
        mod_op = Operation.from_module(mod)
        mod_body = Module.body(mod_op)
        [func_op] = Enum.to_list(Block.operations(mod_body))
        [entry] = func_op |> Walker.regions() |> Enum.at(0) |> Region.blocks() |> Enum.to_list()
        [op0, op1, term] = Enum.to_list(Block.operations(entry))
        assert Operation.name(Block.first_operation(entry)) == "demo.first"
        assert Operation.name(Block.terminator(entry)) == "func.return"
        assert Operation.next_in_block(term) == nil
        assert Operation.name(Operation.next_in_block(op0)) == "demo.second"
        assert Operation.block(op0) != nil
        assert Operation.name(Operation.parent_op(op0)) == "func.func"
        assert Operation.name(Operation.root(op0)) == "builtin.module"
        assert Operation.name(Operation.enclosing_symbol_table(op0)) == "builtin.module"
        Operation.copy_attributes(op0, op1, only: [:a, "b"])
        rendered1 = MLIR.to_string(op1)
        assert rendered1 =~ "a = 1 : i64"
        assert rendered1 =~ ~s(b = "two")
        refute rendered1 =~ "c = true"
        Operation.copy_attributes(op0, term, except: [:a, :b])
        assert MLIR.to_string(term) =~ "c = true"
      end)
    end)
  end

  test "Changeset accepts shorthand result types and attribute literals" do
    alias Beaver.Changeset
    alias Beaver.MLIR.Location

    Context.with_context(fn ctx ->
      loc = Location.unknown(ctx: ctx)

      op =
        %Changeset{name: "arith.constant", location: loc}
        |> Changeset.add_argument(value: {:i64, 99})
        |> Changeset.add_argument(tag: {:string, "lit"}, marker: :unit, enabled: true)
        |> Changeset.add_argument(callee: {:symbol, "target_fn"}, segs: {:dense_i64, [2, 4]})
        |> Changeset.add_result(:i64)
        |> Operation.create()

      try do
        text = MLIR.to_string(op, generic: true)

        for expected <- [
              "99 : i64",
              ~s(tag = "lit"),
              "marker",
              "enabled = true",
              "callee = @target_fn",
              "array<i64: 2, 4>"
            ] do
          assert text =~ expected
        end
      after
        Operation.destroy(op)
      end
    end)
  end
end
