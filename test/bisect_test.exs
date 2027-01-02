defmodule BisectTest do
  use Beaver.Case, async: true
  alias Beaver.Composer
  alias Beaver.Debug.Bisect

  @moduletag :smoke

  @sample_ir """
  module {
    func.func @f(%a: i32) -> i32 {
      %c1 = arith.constant 1 : i32
      %c2 = arith.constant 2 : i32
      %k = arith.addi %c1, %c2 : i32
      %res = arith.addi %a, %k : i32
      return %res : i32
    }
  }
  """

  test "bisect_pipeline/3 isolates the first pass violating a predicate without mutating input IR", %{ctx: ctx} do
    MLIR.Module.with_module(ctx, @sample_ir, fn mod ->
      original_fp = MLIR.Operation.deep_fingerprint(mod)

      tag_pass = fn attr_name ->
        {"tag-#{attr_name}", "builtin.module",
         fn op ->
           MLIR.Operation.put_attribute(op, attr_name, MLIR.Attribute.unit(ctx: ctx))
           :ok
         end}
      end

      composer =
        mod
        |> Composer.append(tag_pass.("beaver.step0"))
        |> Composer.append(tag_pass.("beaver.step1"))
        |> Composer.append(tag_pass.("beaver.bad_step"))
        |> Composer.append(tag_pass.("beaver.step3"))

      predicate = fn op ->
        if MLIR.Operation.has_attribute?(op, "beaver.bad_step"),
          do: {:fail, "unexpected bad_step attribute"},
          else: :ok
      end

      result = Bisect.bisect_pipeline(composer, predicate, execution: :beam)

      assert %Bisect.PipelineResult{status: :found} = result
      assert result.failing_index == 2
      assert result.failing_pass == "tag-beaver.bad_step@builtin.module"
      assert result.total_passes == 4
      assert result.failure == "unexpected bad_step attribute"
      assert is_binary(result.before_ir)
      assert is_binary(result.after_ir)
      assert result.after_ir =~ "bad_step"
      refute result.before_ir =~ "bad_step"

      # Original module must remain untouched.
      assert MLIR.Operation.deep_fingerprint(mod) == original_fp

      encoded = result |> Bisect.PipelineResult.to_map() |> JSON.encode!() |> JSON.decode!()
      assert encoded["status"] == "found"
      assert encoded["failing_index"] == 2
    end)
  end

  test "bisect_pipeline/3 reports :never_fails and :fails_initially", %{ctx: ctx} do
    MLIR.Module.with_module(ctx, @sample_ir, fn mod ->
      composer = mod |> Composer.append("canonicalize") |> Composer.append("cse")

      never = Bisect.bisect_pipeline(composer, fn _op -> :ok end)
      assert never.status == :never_fails

      initial = Bisect.bisect_pipeline(composer, fn _op -> {:fail, "broken from start"} end)
      assert initial.status == :fails_initially
      assert initial.failure == "broken from start"
    end)
  end

  test "bisect_actions/4 isolates the exact MLIR action index using ActionTracing limits", %{ctx: ctx} do
    run_fn = fn ->
      MLIR.Module.with_module(ctx, @sample_ir, fn mod ->
        mod
        |> Composer.append("cse")
        |> Composer.append("canonicalize")
        |> Composer.append("cse")
        |> Composer.run!()

        text = MLIR.to_string(mod)

        if String.contains?(text, "arith.constant 3 : i32") do
          {:fail, "constant folded into 3"}
        else
          :ok
        end
      end)
    end

    result = Bisect.bisect_actions(ctx, "pass-execution", run_fn)

    assert %Bisect.ActionResult{status: :found, tag: "pass-execution"} = result
    assert result.total_actions >= 2
    assert is_integer(result.failing_action_index)
    assert result.failing_action_index >= 1
    assert is_map(result.failing_action)
    assert result.failing_action["tag"] == "pass-execution"
    assert result.failure == "constant folded into 3"

    encoded = result |> Bisect.ActionResult.to_map() |> JSON.encode!() |> JSON.decode!()
    assert encoded["status"] == "found"
    assert encoded["tag"] == "pass-execution"
  end
end
