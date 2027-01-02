defmodule CanonicalizeSlangTest do
  use Beaver.Case, async: true
  import ExUnit.CaptureLog
  alias Beaver.MLIR.{Canonicalization, CAPI, Context, PatternRewriter, Region, RewriterBase, Trait}

  @moduletag :smoke

  test "Slang canonicalize hooks run automatically in MLIR's standard canonicalize pass", %{ctx: ctx} do
    assert Enum.map(CanonicalizeSlang.__slang_canonicalizers__(), &elem(&1, 0)) == [
             "identity",
             "neg",
             "pdl_add",
             "native_rsub",
             "table_id"
           ]

    assert CanonicalizeSlang |> then(&Beaver.Slang.load(ctx, &1)) |> MLIR.LogicalResult.success?()

    ir = """
    module {
      func.func @f(%a: i32, %b: i32) -> i32 {
        %0 = "canonicalize_slang.identity"(%a) : (i32) -> i32
        %1 = "canonicalize_slang.neg"(%0) : (i32) -> i32
        %2 = "canonicalize_slang.neg"(%1) : (i32) -> i32
        %3 = "canonicalize_slang.pdl_add"(%2, %b) : (i32, i32) -> i32
        %4 = "canonicalize_slang.native_rsub"(%3, %a) : (i32, i32) -> i32
        %5 = "canonicalize_slang.table_id"(%4) : (i32) -> i32
        return %5 : i32
      }
    }
    """

    module = ir |> MLIR.Module.create!(ctx: ctx) |> MLIR.verify!()
    module |> Beaver.Composer.append(MLIR.Transform.canonicalize()) |> Beaver.Composer.run!()
    rendered = MLIR.to_string(module)

    refute rendered =~ "canonicalize_slang.identity"
    refute rendered =~ "canonicalize_slang.neg"
    refute rendered =~ "canonicalize_slang.pdl_add"
    refute rendered =~ "canonicalize_slang.native_rsub"
    refute rendered =~ "canonicalize_slang.table_id"
    assert rendered =~ "arith.addi"
    assert rendered =~ "arith.subi"
  end

  test "runtime attach, replace, clear, and context destruction manage hook lifetimes cleanly" do
    ctx = Context.create()
    Beaver.Slang.load(ctx, CanonicalizeSlang)

    first =
      Canonicalization.attach(ctx, "canonicalize_slang.dynamic_target", fn _pattern, op, rewriter, state ->
        input = CAPI.mlirOperationGetOperand(op, 0)
        RewriterBase.replace_op_with_values(PatternRewriter.as_base(rewriter), op, [input])
        {:ok, state}
      end)

    first_monitor = Process.monitor(first.pid)

    ir = """
    module {
      func.func @g(%x: i32) -> i32 {
        %0 = "canonicalize_slang.dynamic_target"(%x) : (i32) -> i32
        return %0 : i32
      }
    }
    """

    mod1 = MLIR.Module.create!(ir, ctx: ctx) |> MLIR.verify!()
    mod1 |> Beaver.Composer.append(MLIR.Transform.canonicalize()) |> Beaver.Composer.run!()
    refute MLIR.to_string(mod1) =~ "canonicalize_slang.dynamic_target"
    MLIR.Module.destroy(mod1)

    # Replacing the hook immediately releases the previous attachment process.
    second =
      Canonicalization.attach(ctx, "canonicalize_slang.dynamic_target", fn _patterns -> :ok end)

    second_monitor = Process.monitor(second.pid)
    assert_receive {:DOWN, ^first_monitor, :process, _, :normal}, 1_000
    assert Process.alive?(second.pid)

    # Clearing the hook releases the current attachment and leaves the op untouched.
    assert :ok = Canonicalization.clear(ctx, "canonicalize_slang.dynamic_target")
    assert_receive {:DOWN, ^second_monitor, :process, _, :normal}, 1_000

    mod2 = MLIR.Module.create!(ir, ctx: ctx) |> MLIR.verify!()
    mod2 |> Beaver.Composer.append(MLIR.Transform.canonicalize()) |> Beaver.Composer.run!()
    assert MLIR.to_string(mod2) =~ "canonicalize_slang.dynamic_target"
    MLIR.Module.destroy(mod2)

    # Re-attach and verify context destruction tears down the attachment process.
    third = Canonicalization.attach(ctx, "canonicalize_slang.dynamic_target", fn _patterns, _ctx -> :ok end)
    third_monitor = Process.monitor(third.pid)
    Context.destroy(ctx)
    assert_receive {:DOWN, ^third_monitor, :process, _, reason} when reason in [:normal, :noproc], 1_000
  end

  test "rejects static or unregistered operations for canonicalization hooks and dynamic traits", %{ctx: ctx} do
    assert_raise ArgumentError, ~r/not a registered dynamic operation/, fn ->
      Canonicalization.attach(ctx, "arith.addi", fn _patterns -> :ok end)
    end

    assert_raise ArgumentError, ~r/not a registered dynamic operation/, fn ->
      Canonicalization.clear(ctx, "nonexistent.op")
    end

    assert_raise ArgumentError, ~r/not a registered dynamic operation/, fn ->
      Trait.attach(ctx, "arith.addi", :terminator)
    end
  end

  test "canonicalization callback exceptions become diagnostics without crashing the BEAM", %{ctx: ctx} do
    Beaver.Slang.load(ctx, CanonicalizeSlang)

    Canonicalization.attach(ctx, "canonicalize_slang.dynamic_target", fn _patterns, _ctx ->
      raise "expected canonicalize boom"
    end)

    module =
      """
      module {
        func.func @h(%x: i32) -> i32 {
          %0 = "canonicalize_slang.dynamic_target"(%x) : (i32) -> i32
          return %0 : i32
        }
      }
      """
      |> MLIR.Module.create!(ctx: ctx)
      |> MLIR.verify!()

    log =
      capture_log(fn ->
        module |> Beaver.Composer.append(MLIR.Transform.canonicalize()) |> Beaver.Composer.run!()
      end)

    assert log =~ "expected canonicalize boom"
    assert MLIR.to_string(module) =~ "canonicalize_slang.dynamic_target"
  end

  test "recursive_memory_effects built-in dynamic trait propagates region side effects", %{ctx: ctx} do
    Beaver.Slang.load(ctx, CanonicalizeSlang)
    assert Trait.has?(ctx, "canonicalize_slang.scope", :recursive_memory_effects)

    ir = """
    module {
      "canonicalize_slang.scope"() ({
      ^bb0:
        "canonicalize_slang.pure_leaf"() : () -> ()
      }) : () -> ()
      "canonicalize_slang.scope"() ({
      ^bb0:
        "canonicalize_slang.write_leaf"() : () -> ()
      }) : () -> ()
    }
    """

    module = ir |> MLIR.Module.create!(ctx: ctx) |> MLIR.verify!()
    module |> Beaver.Composer.append(MLIR.Transform.canonicalize()) |> Beaver.Composer.run!()
    rendered = MLIR.to_string(module, generic: true)

    refute rendered =~ "canonicalize_slang.pure_leaf"
    assert rendered =~ "canonicalize_slang.write_leaf"
    assert length(Beaver.Walker.find_ops(module, "canonicalize_slang.scope")) == 1
  end

  test "Region.parent_op/1 returns the owning op for attached regions and nil for detached regions", %{ctx: ctx} do
    detached = Region.create()
    assert Region.parent_op(detached) == nil
    Region.destroy(detached)

    module =
      """
      module {
        func.func @parent_check() {
          return
        }
      }
      """
      |> MLIR.Module.create!(ctx: ctx)
      |> MLIR.verify!()

    [func_op] = Beaver.Walker.find_ops(module, "func.func")
    region = CAPI.mlirOperationGetRegion(func_op, 0)
    parent = Region.parent_op(region)
    assert MLIR.equal?(parent, func_op)
  end
end
