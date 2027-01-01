defmodule SymbolTableTest do
  use Beaver.Case, async: true
  @moduletag :smoke
  test "accesses semantic symbol visibility", %{ctx: ctx} do
    module = MLIR.Module.create!("module { func.func private @example() { return } }", ctx: ctx)
    symbol = module |> MLIR.Module.body() |> Beaver.Walker.operations() |> Enum.fetch!(0)
    assert MLIR.SymbolTable.default_visibility_attribute_name() == :sym_visibility
    assert MLIR.SymbolTable.visibility(symbol) == :private
    assert :ok = MLIR.SymbolTable.set_visibility(symbol, :nested)
    assert MLIR.SymbolTable.visibility(symbol) == :nested
    assert :ok = MLIR.SymbolTable.set_visibility(symbol, :public)
    assert MLIR.SymbolTable.visibility(symbol) == :public
    refute MLIR.to_string(symbol) =~ "sym_visibility"
  end

  test "rejects unknown visibility", %{ctx: ctx} do
    module = MLIR.Module.create!("module { func.func @example() { return } }", ctx: ctx)
    symbol = module |> MLIR.Module.body() |> Beaver.Walker.operations() |> Enum.fetch!(0)

    assert_raise ArgumentError, "invalid symbol visibility: :package", fn ->
      apply(MLIR.SymbolTable, :set_visibility, [symbol, :package])
    end
  end

  test "declaration and transitive import conflicts leave the target unchanged", %{ctx: ctx} do
    source =
      "module { func.func @entry(%x: i64) -> i64 { %r = func.call @helper(%x) : (i64) -> i64 return %r : i64 } func.func private @helper(%x: i64) -> i64 { return %x : i64 } }"

    target = "module { func.func private @entry(i64) -> i64 func.func private @helper(i32) -> i32 }"

    MLIR.Module.with_module(ctx, source, fn source ->
      MLIR.Module.with_module(ctx, target, fn target ->
        before = MLIR.to_string(target)
        types = [{"new", {["i64"], ["i64"]}}, {"helper", {["i64"], ["i64"]}}]
        assert_raise ArgumentError, fn -> MLIR.SymbolTable.check_declarations!(target, types) end
        assert_raise ArgumentError, fn -> MLIR.SymbolTable.ensure_declarations!(target, types) end

        assert_raise ArgumentError, fn ->
          MLIR.Module.import_symbols!(target, source, symbols: ["entry"], verify_type: true)
        end

        assert MLIR.to_string(target) == before

        assert_raise ArgumentError, fn ->
          MLIR.SymbolTable.ensure_declarations!(target, [{"new", "() -> i32"}, {"new", "() -> i64"}])
        end

        assert MLIR.to_string(target) == before
        MLIR.SymbolTable.ensure_declarations!(target, [{"new", "() -> i32"}])
        assert MLIR.SymbolTable.function_signatures(target)["new"] == {[], ["i32"]}
      end)
    end)
  end

  test "SymbolTable.ensure_declaration! idempotently inserts external function declarations", %{ctx: ctx} do
    MLIR.Module.with_module("module {}", [ctx: ctx], fn module ->
      decl1 = MLIR.SymbolTable.ensure_declaration!(module, "@ext_fn", "(i64) -> i32")
      decl2 = MLIR.SymbolTable.ensure_declaration!(module, "ext_fn", "(i64) -> i32")
      assert MLIR.equal?(decl1, decl2)
      assert MLIR.to_string(module) =~ "func.func private @ext_fn(i64) -> i32"
    end)
  end
end
