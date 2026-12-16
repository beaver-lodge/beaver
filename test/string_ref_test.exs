defmodule StringRefTest do
  use Beaver.Case, async: true
  @moduletag :smoke
  test "StringRef" do
    for _ <- 1..1_000 do
      s = "hello world"
      r = MLIR.StringRef.create(s)
      assert s == MLIR.to_string(r)
      assert s == to_string(r)
    end
  end

  test "StringRef length" do
    for size <- 1..1000 do
      :rand.seed(:exsss, {100, 101, 102})
      s = 0..size |> Enum.shuffle() |> List.to_string()
      r = MLIR.StringRef.create(s)
      assert s == MLIR.to_string(r)
      assert byte_size(s) == MLIR.StringRef.length(r)
    end
  end

  describe "printer" do
    test "collect string ref", %{ctx: ctx} do
      {:ok, txt} =
        Beaver.Printer.run(fn cb, ud ->
          MLIR.Location.file(name: "1", line: 2, column: 3, ctx: ctx) |> MLIR.CAPI.mlirLocationPrint(cb, ud)
        end)

      assert ~s{loc("1":2:3)} == txt

      {attr, "1 : i64"} =
        Beaver.Printer.run(fn cb, ud ->
          MLIR.Attribute.get("1", ctx: ctx) |> tap(&MLIR.CAPI.mlirAttributePrint(&1, cb, ud))
        end)

      refute MLIR.null?(attr)
    end

    test "flush only once", %{ctx: ctx} do
      {sp, user_data} = Beaver.Printer.create()

      MLIR.Location.file(name: "1", line: 2, column: 3, ctx: ctx)
      |> MLIR.CAPI.mlirLocationPrint(Beaver.Printer.callback(), user_data)

      assert ~s{loc("1":2:3)} == Beaver.Printer.flush(sp)
      assert_raise Kinda.CallError, ~r"Already flushed", fn -> Beaver.Printer.flush(sp) end
    end
  end

  test "CAPI StringRef parameters accept Elixir binaries zero-copy", %{ctx: ctx} do
    id = MLIR.CAPI.mlirIdentifierGet(ctx, "zero_copy_ident")
    assert "zero_copy_ident" == MLIR.to_string(id)

    empty_id = MLIR.CAPI.mlirIdentifierGet(ctx, "")
    assert "" == MLIR.to_string(empty_id)

    ty = MLIR.CAPI.mlirTypeParseGet(ctx, "i64")
    assert "i64" == MLIR.to_string(ty)

    attr = MLIR.CAPI.mlirStringAttrGet(ctx, "hello zero copy")
    assert ~s{"hello zero copy"} == MLIR.to_string(attr)

    mod = MLIR.Module.create!("module {}", ctx: ctx)
    assert MLIR.to_string(mod) =~ "module"
    MLIR.Module.destroy(mod)
  end

  test "StringRef.create resources are reclaimed by BEAM GC" do
    before = :erlang.memory(:binary)

    Task.async(fn ->
      payload = :binary.copy("a", 512 * 1024)

      for _ <- 1..256 do
        r = MLIR.StringRef.create(payload)
        assert MLIR.StringRef.length(r) == 512 * 1024
      end
    end)
    |> Task.await(15_000)

    :erlang.garbage_collect()
    after_mem = :erlang.memory(:binary)
    # 256 * 512KB = 128MB allocated; without enif_release_resource this leaks >= 128MB permanently.
    assert after_mem - before < 32 * 1024 * 1024
  end
end
