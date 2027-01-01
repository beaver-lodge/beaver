defmodule NativePatternTest do
  use Beaver.Case, async: true
  import ExUnit.CaptureLog
  alias Beaver.MLIR.Dialect.{Arith, Func}
  alias Beaver.Pattern.Native
  require Native

  defmodule TestNativePatterns do
    use Beaver.Pattern.Native
    alias Beaver.MLIR.Dialect.Arith

    defrewrite fold_const_add(operation, rewriter, _state),
      root: Arith.addi(),
      operands: [lhs, rhs],
      results: [_result],
      attributes: [],
      benefit: 2 do
      base = MLIR.PatternRewriter.as_base(rewriter)
      ctx = MLIR.context(operation)

      with {:ok, lhs_operation} <- MLIR.Value.owner(lhs),
           {:ok, rhs_operation} <- MLIR.Value.owner(rhs),
           "arith.constant" <- MLIR.Operation.name(lhs_operation),
           "arith.constant" <- MLIR.Operation.name(rhs_operation),
           {:ok, lhs_value_attribute} <- MLIR.Operation.fetch(lhs_operation, "value"),
           {:ok, rhs_value_attribute} <- MLIR.Operation.fetch(rhs_operation, "value") do
        lhs_value = MLIR.Attribute.value(lhs_value_attribute)
        rhs_value = MLIR.Attribute.value(rhs_value_attribute)

        mlir ctx: ctx, ip: base do
          replacement = Arith.constant(value: Attribute.integer(Type.i64(), lhs_value + rhs_value)) >>> Type.i64()
          MLIR.RewriterBase.replace_op(base, operation, [replacement])
        end

        :ok
      else
        _ -> :no_match
      end
    end

    defrewrite match_with_attrs(operation, rewriter, state),
      root: Arith.constant(),
      operands: [],
      results: [_result],
      attributes: [value: value_attribute] do
      {test_pid, count} = state

      if MLIR.Attribute.value(value_attribute) == 300 do
        base = MLIR.PatternRewriter.as_base(rewriter)
        ctx = MLIR.context(operation)

        mlir ctx: ctx, ip: base do
          replacement = Arith.constant(value: Attribute.integer(Type.i64(), 999)) >>> Type.i64()
          MLIR.RewriterBase.replace_op(base, operation, [replacement])
        end

        {:ok, {test_pid, count + 1}}
      else
        {:error, {test_pid, count}}
      end
    end

    defrewrite invalid_outcome(_operation, _rewriter, _state), root: Arith.constant() do
      :invalid_outcome_value
    end

    defrewrite raise_in_callback(_operation, _rewriter, state), root: Arith.addi() do
      raise "native rewrite boom: #{inspect(state)}"
    end

    defrewrite probe_borrowed_rewriter(_operation, rewriter, state), root: Arith.addi() do
      {test_pid, count} = state
      %MLIR.PatternRewriter{} = rewriter
      %MLIR.RewriterBase{} = MLIR.PatternRewriter.as_base(rewriter)
      send(test_pid, {:rewriter_usable_in_callback, self()})
      {:error, {test_pid, count + 1}}
    end
  end

  defmodule MismatchPatterns do
    use Beaver.Pattern.Native

    defrewrite expect_three_operands(_operation, _rewriter, test_pid), root: "arith.addi", operands: [_a, _b, _c] do
      send(test_pid, :unexpected_operand_match)
      :no_match
    end

    defrewrite expect_missing_attribute(_operation, _rewriter, test_pid),
      root: "arith.addi",
      attributes: [non_existent_attribute_xyz: _value] do
      send(test_pid, :unexpected_attribute_match)
      :no_match
    end
  end

  defmodule StateTracker do
    def construct(state), do: state
    def destruct({test_pid, final_state}), do: send(test_pid, {:destruct_state, final_state})
  end

  defp create_add_ir(ctx, lhs, rhs) do
    function_module ctx, test_func(function_type: Type.function([], [Type.i64()])) do
      block do
        lhs = Arith.constant(value: Attribute.integer(Type.i64(), lhs)) >>> Type.i64()
        rhs = Arith.constant(value: Attribute.integer(Type.i64(), rhs)) >>> Type.i64()
        result = Arith.addi(lhs, rhs) >>> Type.i64()
        Func.return(result) >>> []
      end
    end
    |> MLIR.verify!()
  end

  test "descriptor defaults, validation, and builder options" do
    descriptor = TestNativePatterns.fold_const_add()
    assert %Beaver.Pattern.Native.Descriptor{} = descriptor
    assert descriptor.name == :fold_const_add
    assert descriptor.root == "arith.addi"
    assert descriptor.benefit == 2
    assert descriptor.init_state == nil
    overridden = TestNativePatterns.fold_const_add(benefit: 10, init_state: :custom)
    assert overridden.benefit == 10
    assert overridden.init_state == :custom

    assert_raise ArgumentError, ~r/unsupported native rewrite builder options/, fn ->
      TestNativePatterns.fold_const_add(unknown: true)
    end

    assert_raise ArgumentError, ~r/non-negative integer/, fn -> TestNativePatterns.fold_const_add(benefit: -1) end
  end

  test "invalid declarations fail while the macro is expanded" do
    missing_root =
      quote(
        do:
          Native.defrewrite broken(operation, rewriter, state) do
            {operation, rewriter, state}
          end
      )

    assert_raise ArgumentError, ~r/requires the :root option/, fn -> Macro.expand_once(missing_root, __ENV__) end

    invalid_operands =
      quote do
        Native.defrewrite broken(operation, rewriter, state), root: "arith.addi", operands: :not_a_list do
          {operation, rewriter, state}
        end
      end

    assert_raise ArgumentError, ~r/:operands must be a literal list pattern/, fn ->
      Macro.expand_once(invalid_operands, __ENV__)
    end

    destructured_argument =
      quote(
        do:
          Native.defrewrite broken(operation, rewriter, {_pid, _count}), root: "arith.addi" do
            :no_match
          end
      )

    assert_raise ArgumentError, ~r/callback arguments must be variables/, fn ->
      Macro.expand_once(destructured_argument, __ENV__)
    end
  end

  test "binds operands and results and rewrites through the native callback", %{ctx: ctx} do
    ir = create_add_ir(ctx, 10, 20)

    MLIR.Rewrite.apply_patterns!(ir, [TestNativePatterns.fold_const_add()],
      enable_folding: false,
      enable_constant_cse: false
    )

    assert_constant(ir, 30)
    MLIR.verify!(ir)
  end

  test "operand and missing-attribute mismatches are no-match", %{ctx: ctx} do
    ir = create_add_ir(ctx, 5, 15)

    MLIR.Rewrite.apply_patterns!(
      ir,
      [
        MismatchPatterns.expect_three_operands(init_state: self()),
        MismatchPatterns.expect_missing_attribute(init_state: self())
      ],
      enable_folding: false,
      enable_constant_cse: false
    )

    assert Enum.any?(function_operations(ir), &(MLIR.Operation.name(&1) == Arith.addi()))
    refute_received :unexpected_operand_match
    refute_received :unexpected_attribute_match
    MLIR.verify!(ir)
  end

  test "construct, state transitions, and destruct use the existing lifecycle", %{ctx: ctx} do
    ir = create_add_ir(ctx, 100, 200)
    set = MLIR.RewritePatternSet.create(ctx)

    descriptor =
      TestNativePatterns.match_with_attrs(
        init_state: {self(), 0},
        construct: &StateTracker.construct/1,
        destruct: &StateTracker.destruct/1
      )

    MLIR.RewritePatternSet.add(set, descriptor, ctx: ctx)
    frozen_set = MLIR.RewritePatternSet.freeze(set)
    MLIR.Rewrite.apply_patterns!(ir, frozen_set)
    MLIR.FrozenRewritePatternSet.threaded_destroy(ctx, frozen_set)
    assert_received {:destruct_state, 1}
    MLIR.verify!(ir)
  end

  test "callback exceptions become native no-match failures", %{ctx: ctx} do
    ir = create_add_ir(ctx, 1, 2)

    log =
      capture_log(fn ->
        MLIR.Rewrite.apply_patterns!(ir, [TestNativePatterns.raise_in_callback(init_state: :test_state)],
          enable_folding: false,
          enable_constant_cse: false
        )
      end)

    assert log =~ "native rewrite boom: :test_state"
    assert Enum.any?(function_operations(ir), &(MLIR.Operation.name(&1) == Arith.addi()))
    MLIR.verify!(ir)
  end

  test "borrowed rewriter is used during callback work without escaping", %{ctx: ctx} do
    ir = create_add_ir(ctx, 3, 4)

    descriptor =
      TestNativePatterns.probe_borrowed_rewriter(
        init_state: {self(), 0},
        destruct: fn {test_pid, count} -> send(test_pid, {:probe_destruct, count}) end
      )

    MLIR.Rewrite.apply_patterns!(ir, [descriptor], enable_folding: false, enable_constant_cse: false)
    assert_received {:rewriter_usable_in_callback, callback_pid}
    refute callback_pid == self()
    assert_received {:probe_destruct, 1}
  end

  test "unsupported outcomes raise before crossing the native boundary", %{ctx: ctx} do
    descriptor = TestNativePatterns.invalid_outcome()
    ir = create_add_ir(ctx, 1, 2)
    constant = Enum.find(function_operations(ir), &(MLIR.Operation.name(&1) == Arith.constant()))

    assert_raise RuntimeError, ~r/unsupported outcome/, fn ->
      descriptor.match_and_rewrite.(nil, constant, nil, :initial_state)
    end
  end

  test "a descriptor can be added directly to a rewrite pattern set", %{ctx: ctx} do
    ir = create_add_ir(ctx, 7, 8)
    set = MLIR.RewritePatternSet.create(ctx)
    MLIR.RewritePatternSet.add(set, TestNativePatterns.fold_const_add(), ctx: ctx)
    MLIR.Rewrite.apply_patterns!(ir, set, enable_folding: false, enable_constant_cse: false)
    assert_constant(ir, 15)
    MLIR.verify!(ir)
  end

  test "Program :replace_op rewrites ops with 0 callbacks", %{ctx: ctx} do
    alias Beaver.MLIR.Context
    alias Beaver.MLIR.Conversion.Plan
    alias Beaver.Pattern.Native.Program

    Context.allow_unregistered_dialects(ctx)

    swap_sub =
      Program.new("custom.rsub",
        operands: 2,
        results: 1,
        rewrite: {:replace_op, "arith.subi", operands: [1, 0], copy_attributes: [:tag], attributes: [rewritten: "true"]}
      )

    func_convert =
      Program.new("custom.func",
        rewrite:
          {:replace_op, "func.func",
           operands: [], result_types: [], copy_attributes: [:sym_name], regions: :move, convert_function_type: true}
      )

    ret_convert = Program.new("custom.return", rewrite: {:replace_op, "func.return", result_types: []})

    plan =
      Plan.new(mode: :full)
      |> Plan.add_legal_dialects(~w(builtin func arith))
      |> Plan.add_illegal_dialect("custom")
      |> Plan.add_conversion_map(["i32"], "i64", recursive: true)
      |> Plan.add_structural_type_conversions([:func])
      |> Plan.add_pattern(swap_sub, version: "1.0")
      |> Plan.add_pattern(func_convert, version: "1.0")
      |> Plan.add_pattern(ret_convert, version: "1.0")

    ir =
      "module {\n  \"custom.func\"() ({\n  ^bb0(%arg0: i32, %arg1: i32):\n    %0 = \"custom.rsub\"(%arg0, %arg1) {tag = \"keep_me\"} : (i32, i32) -> i32\n    \"custom.return\"(%0) : (i32) -> ()\n  }) {sym_name = \"compute\", function_type = (i32, i32) -> i32} : () -> ()\n}\n"

    Beaver.MLIR.Module.with_module(ir, [ctx: ctx], fn module ->
      assert {{:ok, ^module, []}, receipt} = Plan.profile(plan, module)
      assert receipt["beam"]["callback_count"] == 0
      assert MLIR.verify!(module)
      ir_text = MLIR.to_string(module)
      assert ir_text =~ "func.func @compute(%arg0: i64, %arg1: i64) -> i64"
      assert ir_text =~ "arith.subi %arg1, %arg0"
      assert ir_text =~ ~s(tag = "keep_me") and ir_text =~ "rewritten = true"
      refute ir_text =~ "custom."
    end)
  end

  test "Program copy_attributes {:except, _}, {:symbol_ref, _}, and convert_function_type: :infer run with 0 BEAM callbacks",
       %{ctx: ctx} do
    alias Beaver.MLIR.{Context, Module}
    alias Beaver.MLIR.Conversion.Plan
    alias Beaver.Pattern.Native.Program

    Context.allow_unregistered_dialects(ctx)

    fn_prog =
      Program.new("guest.func",
        rewrite:
          {:replace_op, "func.func",
           operands: [],
           result_types: [],
           copy_attributes: {:except, [:guest_meta]},
           regions: :move,
           convert_function_type: :infer}
      )

    call_prog =
      Program.new("guest.call",
        rewrite:
          {:replace_op, "func.call",
           copy_attributes: {:except, [:target_sym, :drop_tag]}, attributes: [callee: {:symbol_ref, :target_sym}]}
      )

    ret_prog = Program.new("guest.return", rewrite: {:replace_op, "func.return", result_types: []})

    plan =
      Plan.new(mode: :full)
      |> Plan.add_legal_dialects(["builtin", "func", "arith"])
      |> Plan.add_illegal_dialects(["guest"])
      |> Plan.add_conversion_map(["i32"], "i64", recursive: true)
      |> Plan.add_structural_type_conversions([:func])
      |> Plan.add_pattern(fn_prog, version: "1.0")
      |> Plan.add_pattern(call_prog, version: "1.0")
      |> Plan.add_pattern(ret_prog, version: "1.0")

    ir =
      "module {\n  func.func private @helper(i64) -> i64\n  \"guest.func\"() ({\n  ^bb0(%x: i32):\n    %y = \"guest.call\"(%x) {target_sym = \"helper\", drop_tag = 99 : i64, keep_note = \"preserved\"} : (i32) -> i32\n    \"guest.return\"(%y) : (i32) -> ()\n  }) {sym_name = \"entry\", guest_meta = \"stripped\"} : () -> ()\n}\n"

    Module.with_module(ctx, ir, fn mod ->
      assert {{:ok, ^mod, []}, receipt} = Plan.profile(plan, mod)
      assert receipt["beam"]["callback_count"] == 0
      assert {:ok, ^mod, []} = Plan.finish(plan, mod)
      assert MLIR.verify!(mod)
      rendered = MLIR.to_string(mod)

      assert rendered =~ "func.func @entry(%arg0: i64) -> i64"
      assert rendered =~ "call @helper(%arg0)"
      assert rendered =~ ~s(keep_note = "preserved")
      refute rendered =~ "guest_meta"
      refute rendered =~ "drop_tag"
      refute rendered =~ "target_sym"
    end)
  end

  defp assert_constant(ir, expected) do
    assert Enum.any?(function_operations(ir), fn operation ->
             if MLIR.Operation.name(operation) == Arith.constant() do
               {:ok, attribute} = MLIR.Operation.fetch(operation, "value")
               MLIR.Attribute.value(attribute) == expected
             end
           end)
  end

  defp function_operations(ir) do
    ir
    |> MLIR.Module.body()
    |> Beaver.Walker.operations()
    |> Enum.at(0)
    |> MLIR.Dialect.Func.entry_block()
    |> Beaver.Walker.operations()
    |> Enum.to_list()
  end
end
