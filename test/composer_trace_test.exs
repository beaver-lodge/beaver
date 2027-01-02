defmodule ComposerTraceTest do
  use Beaver.Case, async: true
  alias Beaver.Composer
  alias Beaver.Composer.Trace

  @moduletag :smoke

  @foldable_ir """
  module {
    func.func @fold() -> i32 {
      %c1 = arith.constant 1 : i32
      %c2 = arith.constant 2 : i32
      %sum = arith.addi %c1, %c2 : i32
      return %sum : i32
    }
  }
  """

  test "captures per-stage fingerprints, timings, changes, and JSON-safe maps", %{ctx: ctx} do
    MLIR.Module.with_module(ctx, @foldable_ir, fn mod ->
      trace =
        mod
        |> Composer.append("canonicalize")
        |> Composer.append("cse")
        |> Composer.trace(snapshot: :changed)

      assert %Trace{status: :ok, changed?: true, failure_step: nil} = trace
      assert [step0, step1] = trace.steps
      assert step0.label == "canonicalize"
      assert step0.status == :ok
      assert step0.changed?
      assert step0.op_count_after < step0.op_count_before
      assert is_binary(step0.before_ir)
      assert is_binary(step0.after_ir)
      assert step0.after_ir =~ "arith.constant 3 : i32"

      assert step1.label == "cse"
      assert step1.status == :ok
      refute step1.changed?
      assert is_nil(step1.after_ir)

      encoded = trace |> Trace.to_map() |> JSON.encode!() |> JSON.decode!()
      assert encoded["status"] == "ok"
      assert length(encoded["steps"]) == 2
    end)
  end

  test "captures failure step, structured diagnostics, and pre/post IR snapshots on error", %{ctx: ctx} do
    MLIR.Module.with_module(ctx, @foldable_ir, fn mod ->
      failing_pass =
        {"break-ir", "builtin.module",
         fn _op ->
           raise "intentional pass failure"
         end}

      trace =
        mod
        |> Composer.append("canonicalize")
        |> Composer.append(failing_pass)
        |> Composer.append("cse")
        |> Composer.trace(execution: :beam, snapshot: :on_failure)

      assert trace.status == :error
      assert trace.failure_step == 1
      assert length(trace.steps) == 2

      [ok_step, err_step] = trace.steps
      assert ok_step.status == :ok
      assert is_nil(ok_step.before_ir)

      assert err_step.status == :error
      assert is_binary(err_step.before_ir)
      assert is_binary(err_step.after_ir)
      assert [%MLIR.Diagnostic.Entry{severity: :error} | _] = err_step.diagnostics
    end)
  end
end
