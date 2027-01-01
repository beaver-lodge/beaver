defmodule WalkerTest do
  use Beaver.Case, async: true

  test "access", %{ctx: ctx} do
    m = Beaver.Dummy.func_of_3_blocks(ctx)
    f = m |> MLIR.Module.body() |> Beaver.Walker.operations() |> Enum.at(0)
    sym_name = MLIR.SymbolTable.attribute_name()

    assert Beaver.Walker.attributes(f)[sym_name] |> to_string() ==
             Beaver.Walker.attributes(f)[to_string(sym_name)] |> to_string()

    assert nil == Beaver.Walker.attributes(f)[:foo]
    r0 = Beaver.Walker.regions(f)[0]
    b0 = Beaver.Walker.blocks(r0)[0]
    assert "arith.constant" = Beaver.Walker.operations(b0)[0] |> MLIR.Operation.name()
    b1 = Beaver.Walker.blocks(r0)[1]
    a = Beaver.Walker.arguments(b1)[0]
    assert %MLIR.OpOperand{} = Beaver.Walker.uses(a)[0]

    for walker <- [Beaver.Walker.blocks(r0), Beaver.Walker.operations(b0), Beaver.Walker.arguments(b1)] do
      items = Enum.to_list(walker)
      assert Enum.zip(walker, items) |> Enum.all?(fn {a, b} -> MLIR.equal?(a, b) end)
      assert length(Enum.slice(walker, 0, 2)) == min(2, length(items))
      assert Enum.reduce_while(walker, 0, fn _, n -> {:halt, n + 1} end) == 1
      reducer = fn item, acc -> {:suspend, [item | acc]} end
      assert {:suspended, [], resume} = Enumerable.reduce(walker, {:suspend, []}, reducer)
      assert {:suspended, [first], resume} = resume.({:cont, []})
      assert MLIR.equal?(first, hd(items))
      assert {:halted, :stopped} = resume.({:halt, :stopped})
    end
  end

  test "Walker.find_ops filters by name, set, and predicate with exclude_root", %{ctx: ctx} do
    alias Beaver.MLIR.{Module, Operation}
    alias Beaver.Walker

    ir =
      "module {\n  func.func @f(%a: i64, %b: i64) -> i64 {\n    %c = arith.constant 5 : i64\n    %s = arith.addi %a, %b : i64\n    %m = arith.muli %s, %c : i64\n    return %m : i64\n  }\n}\n"

    Module.with_module(ctx, ir, fn mod ->
      assert length(Walker.find_ops(mod, "arith.addi")) == 1
      assert length(Walker.find_ops(mod, ["arith.addi", "arith.muli"])) == 2
      [func_op] = Walker.find_ops(mod, "func.func")
      refute Enum.any?(Walker.find_ops(func_op, :all, exclude_root: true), &(Operation.name(&1) == "func.func"))
      assert Enum.any?(Walker.find_ops(func_op, :all, exclude_root: false), &(Operation.name(&1) == "func.func"))
      arith_ops = Walker.find_ops(func_op, fn op -> String.starts_with?(Operation.name(op), "arith.") end)
      assert length(arith_ops) == 3
    end)
  end
end
