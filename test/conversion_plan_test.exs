defmodule Beaver.MLIR.CounterPlanTest do
  use Beaver.Slang, name: "counter_plan_test"
  alias Beaver.MLIR.Type
  defop inc(value = Type.i32()), do: [Type.i32()]
end

defmodule Beaver.MLIR.ConversionPlanNativePatterns do
  use Beaver.Pattern.Native
  alias Beaver.MLIR

  defrewrite erase_drop(operation, rewriter, owner), root: "plan_native.drop" do
    send(owner, :native_plan_rewrite)
    rewriter |> MLIR.PatternRewriter.as_base() |> MLIR.RewriterBase.erase_op(operation)
    :ok
  end
end

defmodule Beaver.MLIR.ConversionPlanTest do
  use Beaver.Case, async: true
  alias Beaver.MLIR.{Attribute, Context, Conversion, ConversionPatternRewriter, LogicalResult, Operation}
  alias Beaver.MLIR.{RewriterBase, Type, Value}
  alias Conversion.Plan
  alias Beaver.MLIR.ConversionPlanNativePatterns
  import Beaver.ConversionHelpers

  test "1:N conversion preserves switch case and default operand groups", %{ctx: ctx} do
    source = "!llvm.struct<(i64, f32)>"
    pair = Type.get(source, ctx: ctx)
    fields = [Type.i64(ctx: ctx), Type.f32(ctx: ctx)]

    module =
      MLIR.Module.create!(
        """
        module {
          func.func private @bounce(%p: #{source}) -> #{source} {
            return %p : #{source}
          }
          func.func @route(%flag: i32, %pair: #{source}) -> #{source} {
            %called = call @bounce(%pair) : (#{source}) -> #{source}
            cf.switch %flag : i32, [default: ^default(%called : #{source}), 0: ^zero(%pair, %called : #{source}, #{source})]
          ^default(%a: #{source}):
            return %a : #{source}
          ^zero(%b: #{source}, %c: #{source}):
            return %c : #{source}
          }
        }
        """,
        ctx: ctx
      )

    MLIR.Module.with_module(module, fn module ->
      Plan.new()
      |> Plan.add_legal_dialects(~w(builtin llvm arith))
      |> Plan.add_1_to_n_conversion(fn t -> if MLIR.equal?(t, pair), do: fields, else: [t] end,
        version: "switch-fields"
      )
      |> Plan.add_structural_type_conversions([:func, :cf])
      |> Plan.run!(module)

      MLIR.verify!(module)
      text = MLIR.to_string(module)
      assert text =~ "i32, %arg1: i64, %arg2: f32"
      assert text =~ "i64, f32, i64, f32"
      refute text =~ "!llvm.struct"
    end)
  end

  test "lowers a Slang dialect using Plan and reuses the Plan across fresh MLIR contexts" do
    plan =
      Plan.new(mode: :full, folding_mode: :after_patterns, build_materializations: true, timeout: 5000)
      |> Plan.add_legal_dialects(~w(builtin func arith))
      |> Plan.add_illegal_dialect("counter_plan_test")
      |> Plan.add_conversion(fn type -> type end, version: "1.0")
      |> Plan.add_conversion_pattern(
        "counter_plan_test.inc",
        fn operation, [input], rewriter ->
          base = ConversionPatternRewriter.as_base(rewriter)
          type = Value.type(input)
          location = Operation.location(operation)
          RewriterBase.set_insertion_point_before(base, operation)
          one = insert(base, "arith.constant", location, [value: Attribute.integer(type, 1)], type)
          add = insert(base, "arith.addi", location, [input, Operation.result(one, 0)], type)
          ConversionPatternRewriter.replace_op(rewriter, operation, add)
          :ok
        end,
        version: "1.0"
      )

    for driver <- [:run, :run!] do
      Beaver.Native.with_resource(Context.create(), &Context.destroy/1, fn ctx ->
        assert Beaver.Slang.load(ctx, Beaver.MLIR.CounterPlanTest) |> LogicalResult.success?()

        module =
          "module {\n  func.func @increment(%arg0: i32) -> i32 {\n    %0 = \"counter_plan_test.inc\"(%arg0) : (i32) -> i32\n    return %0 : i32\n  }\n}\n"
          |> MLIR.Module.create!(ctx: ctx)

        Beaver.MLIR.Module.with_module(module, fn module ->
          if driver == :run do
            assert {:ok, ^module, _diagnostics} = Plan.run(plan, module)
            Beaver.Composer.append(module, "convert-arith-to-llvm,convert-func-to-llvm") |> Beaver.Composer.run!()
            assert MLIR.to_string(module) =~ "llvm.func"
          else
            assert ^module = Plan.run!(plan, module)
            assert MLIR.to_string(module) =~ "arith.addi"
          end

          refute MLIR.to_string(module) =~ "counter_plan_test.inc"
        end)
      end)
    end
  end

  test "composes with a Native rewrite descriptor without another pattern language", %{ctx: ctx} do
    Context.allow_unregistered_dialects(ctx)
    owner = self()

    descriptor =
      ConversionPlanNativePatterns.erase_drop(
        init_state: owner,
        destruct: fn pid -> send(pid, :native_plan_pattern_destroyed) end
      )

    plan =
      Plan.new(mode: :full, timeout: 1_000)
      |> Plan.add_legal_dialect("builtin")
      |> Plan.add_illegal_dialect("plan_native")
      |> Plan.add_pattern(descriptor, version: "1.0")

    module = MLIR.Module.create!(~s[module { "plan_native.drop"() : () -> () }], ctx: ctx)
    assert {:ok, ^module, []} = Plan.run(plan, module)
    assert_receive :native_plan_rewrite
    assert_receive :native_plan_pattern_destroyed
    refute MLIR.to_string(module) =~ "plan_native.drop"

    assert List.last(Plan.declaration(plan).entries) == %{
             kind: :add_pattern,
             name: :erase_drop,
             root: "plan_native.drop",
             benefit: 1,
             version: "1.0"
           }

    MLIR.Module.destroy(module)
  end

  test "materializes a pattern population callback once per run", %{ctx: ctx} do
    owner = self()

    plan =
      Plan.new(mode: :full)
      |> Plan.add_legal_dialect("builtin")
      |> Plan.add_pattern_population(
        fn patterns, converter ->
          send(owner, {:populated, patterns, converter})
          :ok
        end,
        version: "1.0"
      )

    module = MLIR.Module.create!("module {}", ctx: ctx)
    assert {:ok, ^module, []} = Plan.run(plan, module)
    assert_receive {:populated, %MLIR.RewritePatternSet{}, %MLIR.TypeConverter{}}
    assert List.last(Plan.declaration(plan).entries) == %{kind: :add_pattern_population, version: "1.0"}
    MLIR.Module.destroy(module)
  end

  test "pattern population fails closed on an invalid outcome", %{ctx: ctx} do
    plan =
      Plan.new(mode: :full)
      |> Plan.add_legal_dialect("builtin")
      |> Plan.add_pattern_population(fn _patterns, _converter -> :ignored end)

    module = MLIR.Module.create!("module {}", ctx: ctx)
    assert_raise ArgumentError, ~r/pattern population must return :ok/, fn -> Plan.run(plan, module) end
    MLIR.Module.destroy(module)
  end

  test "full vs partial mode in Plan", %{ctx: ctx} do
    Context.allow_unregistered_dialects(ctx)
    partial_plan = Plan.new(mode: :partial, timeout: 1_000) |> Plan.add_legal_dialect("builtin")
    module = MLIR.Module.create!(~s[module { "foo.unknown"() : () -> () }], ctx: ctx)
    assert {:ok, ^module, []} = Plan.run(partial_plan, module)
    MLIR.Module.destroy(module)
    full_plan = Plan.new(mode: :full, timeout: 1_000) |> Plan.add_legal_dialect("builtin")
    full_module = MLIR.Module.create!(~s[module { "foo.unknown"() : () -> () }], ctx: ctx)
    assert {:error, %Conversion.Error{mode: :full, diagnostics: diagnostics} = error} = Plan.run(full_plan, full_module)
    assert diagnostics != []
    assert Exception.message(error) =~ "foo.unknown"
    MLIR.Module.destroy(full_module)
  end

  @materialization_callbacks %{
    conversion: :add_conversion,
    one_to_n: :add_1_to_n_conversion,
    source_materialization: :add_source_materialization,
    target_materialization: :add_target_materialization,
    one_to_n_target_materialization: :add_1_to_n_target_materialization
  }
  for kind <- [:source, :target, :one_to_n] do
    @tag materialization: kind
    test "#{kind} materialization runs through Plan", %{ctx: ctx, materialization: kind} do
      Context.allow_unregistered_dialects(ctx)
      fixture = materialization_fixture(ctx, kind)
      mode = if kind == :target, do: :partial, else: :full

      plan =
        Plan.new(mode: mode, timeout: 1_000, build_materializations: true)
        |> Plan.add_legal_dialects(fixture.dialects)
        |> Plan.add_illegal_dialect("foo")
        |> Plan.add_legal_ops(fixture.legal_ops)

      plan =
        Enum.reduce(fixture.callbacks, plan, fn {key, callback}, plan ->
          apply(Plan, Map.fetch!(@materialization_callbacks, key), [plan, callback, [version: "1.0"]])
        end)

      plan = Plan.add_conversion_pattern(plan, fixture.root, fixture.rewrite, [version: "1.0"] ++ fixture.pattern_opts)

      MLIR.Module.with_module(fixture.module, fn module ->
        assert {:ok, ^module, []} = Plan.run(plan, module)
        assert_materialized(module, kind)
      end)
    end
  end

  test "an erasing 1:N conversion supplies an empty operand range", %{ctx: ctx} do
    Context.allow_unregistered_dialects(ctx)
    owner = self()
    i32 = Type.i32(ctx: ctx)

    plan =
      Plan.new(mode: :full, timeout: 1_000)
      |> Plan.add_legal_dialect("builtin")
      |> Plan.add_legal_ops(~w(foo.producer foo.sink_legal))
      |> Plan.add_illegal_op("foo.sink")
      |> Plan.add_1_to_n_conversion(fn type -> if MLIR.equal?(type, i32), do: [], else: [type] end, version: "1.0")
      |> Plan.add_conversion_pattern(
        "foo.sink",
        fn operation, [converted], rewriter ->
          send(owner, {:erased_operand_count, length(converted)})
          base = ConversionPatternRewriter.as_base(rewriter)
          insert(base, "foo.sink_legal", Operation.location(operation), [])
          ConversionPatternRewriter.erase_op(rewriter, operation)
          :ok
        end,
        one_to_n: true,
        version: "1.0"
      )

    module = materialization_module(ctx, :target)
    assert {:ok, ^module, []} = Plan.run(plan, module)
    assert_receive {:erased_operand_count, 0}
    assert MLIR.to_string(module) =~ ~s["foo.sink_legal"()]
    refute MLIR.to_string(module) =~ ~s["foo.sink"(]
    MLIR.Module.destroy(module)
  end

  test "cleanup on conversion failure, callback exception, and callback timeout", %{ctx: ctx} do
    Context.allow_unregistered_dialects(ctx)

    for scenario <- [:illegal, :exception, :timeout] do
      plan =
        Plan.new(mode: :full, timeout: if(scenario == :timeout, do: 50, else: 1_000))
        |> Plan.add_legal_dialect("builtin")
        |> add_lifetime_probe()

      plan =
        if scenario == :illegal do
          Plan.add_illegal_dialect(plan, "foo")
        else
          Plan.add_dynamically_legal_op(plan, "foo.dynamic", fn _ ->
            if scenario == :exception, do: raise("legality error in plan")
            Process.sleep(200)
            :legal
          end)
        end

      module = MLIR.Module.create!(~s[module { "foo.dynamic"() : () -> () }], ctx: ctx)

      Beaver.MLIR.Module.with_module(module, fn module ->
        assert {:error, %Conversion.Error{mode: :full} = error} = Plan.run(plan, module)

        if scenario == :exception do
          assert {:exception, :error, %RuntimeError{message: "legality error in plan"}, _} =
                   error.callback_failure
        end
      end)
    end
  end

  test "Plan.declaration/1 and compile/runtime option validation", %{ctx: ctx} do
    for {options, message} <- [
          {[invalid_opt: 123], ~r/unsupported Plan options/},
          {[mode: :invalid], ~r/:mode must be :full, :partial or :analysis/},
          {[timeout: -10], ~r/:timeout must be a non-negative integer/},
          {[folding_mode: :invalid], ~r/unsupported conversion folding mode/},
          {[build_materializations: 123], ~r/build_materializations must be boolean/}
        ] do
      assert_raise ArgumentError, message, fn -> Plan.new(options) end
    end

    # Option validation in builder functions
    plan = Plan.new()

    assert_raise ArgumentError, ~r/unsupported add_conversion_pattern options/, fn ->
      Plan.add_conversion_pattern(plan, "foo.op", fn _, _, _ -> :ok end, invalid: true)
    end

    assert_raise ArgumentError, ~r/unsupported add_pattern options/, fn ->
      Plan.add_pattern(
        plan,
        %Beaver.Pattern.Native.Descriptor{
          name: :dummy,
          root: "arith.addi",
          match_and_rewrite: fn _, _, _, _ -> {:ok, nil} end
        },
        benefit: 2
      )
    end

    assert_raise ArgumentError, ~r/unsupported add_pattern_population options/, fn ->
      Plan.add_pattern_population(plan, fn _, _ -> :ok end, invalid: true)
    end

    # Plan.declaration/1 structure assertion
    declared_plan =
      Plan.new(mode: :full, folding_mode: :before_patterns, timeout: 2_000)
      |> Plan.add_legal_dialect("builtin")
      |> Plan.add_illegal_op("foo.bar")
      |> Plan.add_dynamically_legal_op("foo.dynamic", fn _ -> :legal end, version: "2.1")
      |> Plan.add_conversion(fn t -> t end)
      |> Plan.add_conversion_map(["i32", "index"], "i64")
      |> Plan.add_conversion_pattern("foo.pattern", fn _, _, _ -> :ok end, benefit: 2, version: "1.0")

    assert Plan.declaration(declared_plan) == %{
             mode: :full,
             folding_mode: :before_patterns,
             timeout: 2_000,
             build_materializations: nil,
             entries: [
               %{kind: :add_legal_dialect, dialect: "builtin"},
               %{kind: :add_illegal_op, op: "foo.bar"},
               %{kind: :add_dynamically_legal_op, op: "foo.dynamic", version: "2.1"},
               %{kind: :add_conversion, version: :unversioned},
               %{kind: :add_conversion_map, source_types: ["i32", "index"], target_type: "i64"},
               %{
                 kind: :add_conversion_pattern,
                 root: "foo.pattern",
                 benefit: 2,
                 one_to_n: false,
                 timeout: nil,
                 version: "1.0"
               }
             ]
           }

    nil_timeout_plan =
      Plan.new(timeout: nil) |> Plan.add_legal_dialect("builtin") |> add_lifetime_probe(timeout: nil, version: "1.0")

    empty_module = MLIR.Module.create!("module {}", ctx: ctx)
    assert {:ok, ^empty_module, []} = Plan.run(nil_timeout_plan, empty_module)
    MLIR.Module.destroy(empty_module)
  end

  test "TypeConverter recursive conversion map rewrites nested composite types", %{ctx: ctx} do
    alias Beaver.MLIR.TypeConverter

    TypeConverter.with(fn converter ->
      TypeConverter.add_conversion_map(converter, [Type.i32(ctx: ctx)], Type.i64(ctx: ctx), recursive: true)

      {:ok, converted_struct} =
        TypeConverter.convert(converter, Type.get("!llvm.struct<(i32, !llvm.array<2 x i32>)>", ctx: ctx))

      assert MLIR.to_string(converted_struct) == "!llvm.struct<(i64, array<2 x i64>)>"

      {:ok, converted_fn} =
        TypeConverter.convert(converter, Type.get("(i32, memref<4xi32>) -> (i32, vector<2xi32>)", ctx: ctx))

      assert MLIR.to_string(converted_fn) == "(i64, memref<4xi64>) -> (i64, vector<2xi64>)"
    end)
  end

  test "Plan.add_structural_type_conversions converts func, cf, and scf signatures and control flow with 0 callbacks",
       %{ctx: ctx} do
    alias Beaver.Pattern.Native.Program

    Context.allow_unregistered_dialects(ctx)

    plan =
      Plan.new(mode: :full)
      |> Plan.add_legal_dialects(~w(builtin arith))
      |> Plan.add_illegal_op("custom.Wrap")
      |> Plan.add_conversion_map(["i32"], "i64", recursive: true)
      |> Plan.add_structural_type_conversions([:func, :cf, :scf])
      |> Plan.add_pattern(Program.new("custom.Wrap", rewrite: {:operand, 0}), version: "1.0")

    ir =
      "module {\n  func.func private @helper(i32) -> i32\n" <>
        "  func.func @branch_and_if(%cond: i1, %x: i32) -> i32 {\n    %0 = scf.if %cond -> (i32) {\n      %wrapped = \"custom.Wrap\"(%x) : (i32) -> i32\n      scf.yield %wrapped : i32\n    } else {\n      %called = func.call @helper(%x) : (i32) -> i32\n      scf.yield %called : i32\n    }\n    cf.br ^bb1(%0 : i32)\n  ^bb1(%merged: i32):\n    return %merged : i32\n  }\n}\n"

    MLIR.Module.with_module(ir, [ctx: ctx], fn module ->
      assert {{:ok, ^module, []}, receipt} = Plan.profile(plan, module)
      assert receipt["beam"]["callback_count"] == 0
      assert MLIR.verify!(module)
      rendered = MLIR.to_string(module)
      assert rendered =~ "func.func private @helper(i64) -> i64"
      assert rendered =~ "func.func @branch_and_if(%arg0: i1, %arg1: i64) -> i64"
      assert rendered =~ "scf.if %arg0 -> (i64)" and rendered =~ "cf.br ^bb1(%0 : i64)"
      refute rendered =~ "custom.Wrap"
    end)
  end

  test "lowers C ABI aggregate calls with zero BEAM callbacks", %{ctx: ctx} do
    Context.allow_unregistered_dialects(ctx)

    plan =
      Plan.new(mode: :full)
      |> Plan.add_legal_dialects(~w(builtin llvm))
      |> Plan.add_illegal_dialect("guest_abi")
      |> Plan.add_c_abi_call_pattern("guest_abi.value_add", "llvm.call",
        callee: "@guest_c_value_add",
        return_type: "i32",
        params: [{:in, "i64"}, {:aggregate, "i64"}, {:aggregate, "i64"}, {:out, "i64"}],
        version: "1.0"
      )

    ir =
      "module {\n  llvm.func @caller(%rt: i64, %lhs: i64, %rhs: i64) -> i64 {\n    %status, %out = \"guest_abi.value_add\"(%rt, %lhs, %rhs) : (i64, i64, i64) -> (i32, i64)\n    llvm.return %out : i64\n  }\n}\n"

    MLIR.Module.with_module(ir, [ctx: ctx], fn module ->
      assert {{:ok, ^module, []}, receipt} = Plan.profile(plan, module)
      assert receipt["beam"]["callback_count"] == 0
      assert MLIR.verify!(module)
      ir_text = MLIR.to_string(module)
      assert ir_text =~ "llvm.func @guest_c_value_add(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32"
      assert ir_text =~ "llvm.intr.stacksave" and ir_text =~ "llvm.alloca" and ir_text =~ "llvm.store"

      assert ir_text =~ "llvm.call @guest_c_value_add" and ir_text =~ "llvm.load" and
               ir_text =~ "llvm.intr.stackrestore"

      refute ir_text =~ "guest_abi.value_add"
    end)
  end

  test "RewriterBase emit, scf_if, pack_struct, unpack_struct, and SymbolTable.ensure_declaration!", %{ctx: ctx} do
    alias Beaver.MLIR.{Module, RewriterBase, SymbolTable}
    alias Beaver.MLIR.ConversionPatternRewriter, as: CPR

    Context.allow_unregistered_dialects(ctx)

    plan =
      Plan.new(mode: :partial)
      |> Plan.add_legal_dialects(["builtin", "func", "arith", "scf", "llvm"])
      |> Plan.add_illegal_op("demo.select_and_roundtrip")
      |> Plan.add_conversion_pattern("demo.select_and_roundtrip", fn op, [cond_v, a_v, b_v], rw ->
        helper_ref =
          SymbolTable.ensure_declaration!(op, "ext_helper", "(i64) -> i64", op: "func.func", visibility: "private")

        assert MLIR.to_string(helper_ref) =~ "func.func private @ext_helper(i64) -> i64"

        assert_raise ArgumentError, ~r/already declared with incompatible function_type/, fn ->
          SymbolTable.ensure_declaration!(op, "ext_helper", "(i32) -> i32", op: "func.func", verify_type: true)
        end

        then_branch = fn rw, loc -> [CPR.emit(rw, loc, "arith.addi", [a_v, a_v], [:i64])] end

        else_branch = fn rw, loc ->
          c10 = CPR.emit(rw, loc, "arith.constant", [value: {:i64, 10}], [:i64])
          [CPR.emit(rw, loc, "arith.addi", [b_v, c10], [:i64])]
        end

        [selected] = CPR.scf_if(rw, op, cond_v, [:i64], then_branch, else_branch)
        tag = RewriterBase.emit(rw, op, "arith.constant", [value: {:i32, 7}], [:i32])
        struct_ty = "!llvm.struct<(i64, i32)>"
        packed = CPR.pack_struct(rw, op, struct_ty, [selected, tag])
        [unpacked_val, _unpacked_tag] = CPR.unpack_struct(rw, op, packed, 2)
        CPR.replace_op(rw, op, [unpacked_val])
        :ok
      end)

    ir =
      "module {\n  func.func @run(%flag: i1, %a: i64, %b: i64) -> i64 {\n    %r = \"demo.select_and_roundtrip\"(%flag, %a, %b) : (i1, i64, i64) -> i64\n    return %r : i64\n  }\n}\n"

    Module.with_module(ctx, ir, fn mod ->
      assert {:ok, ^mod, []} = Plan.run(plan, mod)
      assert MLIR.verify!(mod)
      rendered = MLIR.to_string(mod)

      for expected <- ["func.func private @ext_helper(i64) -> i64", "scf.if", "llvm.insertvalue", "llvm.extractvalue"] do
        assert rendered =~ expected
      end

      refute rendered =~ "demo.select_and_roundtrip"
    end)
  end

  test "multi-root 4-arity conversion callback, Plan.finish residual cast detection, and c_abi_call verify_declaration",
       %{ctx: ctx} do
    alias Beaver.MLIR.{Module, TypeConverter}
    alias Beaver.MLIR.ConversionPatternRewriter, as: CPR

    Context.allow_unregistered_dialects(ctx)

    plan =
      Plan.new(mode: :partial)
      |> Plan.add_legal_dialects(["builtin", "func", "arith"])
      |> Plan.add_illegal_ops(["my.double_a", "my.double_b"])
      |> Plan.add_conversion_map(["i32"], "i64")
      |> Plan.add_structural_type_conversions([:func])
      |> Plan.add_conversion_pattern(["my.double_a", "my.double_b"], fn op, [v], rw, converter ->
        [orig_res_ty] = Operation.result_types(op)
        target_ty = TypeConverter.convert!(converter, orig_res_ty)
        sum = CPR.emit(rw, op, "arith.addi", [v, v], [target_ty])
        CPR.replace_op(rw, op, [sum])
        :ok
      end)

    ir =
      "module {\n  func.func @calc(%x: i32) -> i32 {\n    %0 = \"my.double_a\"(%x) : (i32) -> i32\n    %1 = \"my.double_b\"(%0) : (i32) -> i32\n    return %1 : i32\n  }\n}\n"

    Module.with_module(ctx, ir, fn mod ->
      assert ^mod = Plan.finish!(plan, mod)
      assert MLIR.to_string(mod) =~ "func.func @calc(%arg0: i64) -> i64"
    end)

    residual_ir =
      "module {\n  func.func @leftover(%x: i32) -> i64 {\n    %c = builtin.unrealized_conversion_cast %x : i32 to i64\n    return %c : i64\n  }\n}\n"

    Module.with_module(ctx, residual_ir, fn mod ->
      assert {:error, msg} = Plan.finish(Plan.new(mode: :partial), mod)
      assert msg =~ "residual builtin.unrealized_conversion_cast"
    end)

    abi_plan =
      Plan.new(mode: :full)
      |> Plan.add_legal_dialects(["builtin", "llvm"])
      |> Plan.add_illegal_dialect("ext")
      |> Plan.add_c_abi_call_pattern("ext.op", "llvm.call",
        callee: "@runtime_fn",
        return_type: "i32",
        params: [{:in, "i64"}],
        verify_declaration: true
      )

    mismatch_ir =
      "module {\n  llvm.func @runtime_fn(!llvm.ptr) -> i64\n  llvm.func @entry(%x: i64) -> i32 {\n    %s = \"ext.op\"(%x) : (i64) -> i32\n    llvm.return %s : i32\n  }\n}\n"

    Module.with_module(ctx, mismatch_ir, fn mod -> assert {:error, _diagnostics} = Plan.run(abi_plan, mod) end)
  end

  defp add_lifetime_probe(plan, opts \\ []) do
    Plan.add_conversion_pattern(
      plan,
      "plan.never",
      fn _operation, _operands, _rewriter -> :no_match end,
      Keyword.put_new(opts, :version, "lifetime-probe")
    )
  end
end
