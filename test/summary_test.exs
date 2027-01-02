defmodule SummaryTest do
  use Beaver.Case, async: true
  alias Beaver.MLIR.Summary

  @moduletag :smoke

  @sample_ir """
  module {
    func.func @add(%a: i32, %b: i32) -> i32 {
      %0 = arith.addi %a, %b : i32
      return %0 : i32
    }
    func.func private @helper(%x: f32) -> f32 {
      %0 = arith.addf %x, %x : f32
      return %0 : f32
    }
  }
  """

  test "summarize/2 produces compact JSON-encodable structure with dialect allowlist check", %{ctx: ctx} do
    MLIR.Module.with_module(ctx, @sample_ir, fn mod ->
      summary = Summary.summarize(mod, allowed_dialects: ["builtin", "func"])
      assert summary["root_op"] == "builtin.module"
      assert is_integer(summary["fingerprint"])
      assert summary["total_ops"] >= 7
      assert summary["dialects"]["arith"] == 2
      assert summary["dialects"]["func"] == 4
      assert summary["ops"]["arith.addi"] == 1
      assert length(summary["symbols"]) == 2
      assert Enum.any?(summary["symbols"], &(&1["name"] == "add" and &1["visibility"] == "public"))
      assert Enum.any?(summary["symbols"], &(&1["name"] == "helper" and &1["visibility"] == "private"))
      assert length(summary["disallowed_ops"]) == 2

      assert {:ok, _decoded} = summary |> JSON.encode!() |> JSON.decode()

      formatted = Summary.format(summary)
      assert formatted =~ "Root: builtin.module"
      assert formatted =~ "@add"
      assert formatted =~ "Disallowed ops (2)"
    end)
  end

  test "excerpt/2 extracts a single symbol, matching op name, or line-bounded window", %{ctx: ctx} do
    MLIR.Module.with_module(ctx, @sample_ir, fn mod ->
      assert {:ok, sym_excerpt} = Summary.excerpt(mod, symbol: "@helper")
      assert sym_excerpt["target"] == "@helper"
      assert sym_excerpt["text"] =~ "arith.addf"
      refute sym_excerpt["text"] =~ "arith.addi"
      refute sym_excerpt["truncated"]

      assert {:error, _} = Summary.excerpt(mod, symbol: "@missing")

      assert {:ok, op_excerpt} = Summary.excerpt(mod, op_name: "arith.addi")
      assert op_excerpt["text"] =~ "arith.addi"

      assert {:ok, bounded} = Summary.excerpt(mod, max_lines: 3)
      assert bounded["truncated"]
      assert bounded["shown_lines"] == 3
      assert bounded["text"] =~ "more lines truncated"
    end)
  end
end
