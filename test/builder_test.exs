defmodule BuilderTest do
  use Beaver.Case, async: true
  alias Beaver.Builder
  alias Beaver.MLIR.Dialect.{Arith, Func}

  @moduletag :smoke

  test "builds verified func.func with regions and blocks without macros", %{ctx: ctx} do
    ir_text =
      Builder.with_module(ctx, [strict?: true], fn b, mod ->
        Builder.op(b, &Func.func/0,
          attrs: [
            sym_name: {:string, "add_one"},
            function_type: {:type, "(i32) -> i32"}
          ],
          regions: [
            fn rb, reg ->
              Builder.block(rb, reg, ["i32"], fn bb, [arg0] ->
                one = Builder.op(bb, &Arith.constant/0, attrs: [value: {:i32, 1}], results: [:i32])
                sum = Builder.op(bb, "arith.addi", operands: [lhs: arg0, rhs: one], results: :infer)
                Builder.op(bb, "func.return", operands: [sum])
              end)
            end
          ]
        )

        mod |> MLIR.verify!() |> MLIR.to_string()
      end)

    assert ir_text =~ "func.func @add_one"
    assert ir_text =~ "arith.constant 1 : i32"
    assert ir_text =~ "arith.addi"
    assert ir_text =~ "return"
  end

  test "strict mode catches ODS operand and inference mismatches before CAPI", %{ctx: ctx} do
    Builder.with_module(ctx, [strict?: true], fn b, _mod ->
      c = Builder.op(b, "arith.constant", attrs: [value: {:i32, 7}], results: [:i32])

      assert_raise ArgumentError, ~r/strict ODS validation failed for arith\.addi/, fn ->
        Builder.op(b, "arith.addi", operands: [c], results: [:i32])
      end

      assert_raise ArgumentError, ~r/unknown_operand/, fn ->
        Builder.op(b, "arith.addi", operands: [lhs: c, wrong_name: c], results: [:i32])
      end
    end)
  end

  test "supports return modes :op, :values, and :both", %{ctx: ctx} do
    Builder.with_module(ctx, fn b, mod ->
      {op, [val]} = Builder.op(b, "arith.constant", attrs: [value: {:i32, 5}], results: [:i32], return: :both)
      assert %MLIR.Operation{} = op
      assert %MLIR.Value{} = val
      assert MLIR.Operation.name(op) == "arith.constant"

      op_only = Builder.op(b, "arith.addi", operands: [val, val], results: [:i32], return: :op)
      assert %MLIR.Operation{} = op_only

      vals = Builder.op(b, "arith.addi", operands: [val, val], results: [:i32], return: :values)
      assert [%MLIR.Value{}] = vals
      MLIR.verify!(mod)
    end)
  end

  test "Beaver.with_ir/2 parses or creates scoped modules cleanly" do
    text =
      Beaver.with_ir("module { func.func @id(%x: i32) -> i32 { return %x : i32 } }", fn _ctx, mod ->
        mod |> MLIR.verify!() |> MLIR.to_string()
      end)

    assert text =~ "func.func @id"

    empty_text =
      Beaver.with_ir(fn _ctx, mod ->
        mod |> MLIR.verify!() |> MLIR.to_string()
      end)

    assert empty_text =~ "module"
  end
end
