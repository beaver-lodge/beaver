defmodule SlangCompleteTest.HygienicMacroHelper do
  @moduledoc false
  defmacro def_pinned_unary_op(op_name) do
    quote do
      Beaver.Slang.defop(unquote(op_name)(input = ^i64_or_i32),
        results: [output: ^i64_or_i32],
        layer: :frontend,
        metadata: %{wrapped: true}
      )
    end
  end
end

defmodule SlangCompleteTest.LayeredSlangDialect do
  @moduledoc false
  use Beaver.Slang, name: "layered_slang"
  import SlangCompleteTest.HygienicMacroHelper

  defconstraint i64_or_i32 do
    any_of([Beaver.MLIR.Type.i64(), Beaver.MLIR.Type.i32()])
  end

  def_pinned_unary_op(:box_int)

  Beaver.Slang.defops(
    [
      {:add, [lhs: :i64, rhs: :i64], [sum: :i64], [], [layer: :core, metadata: %{opcode: 1}]},
      {:widen, [val: :i64_or_i32], [out: :i64], [], [layer: :core, metadata: %{opcode: 3}]},
      {:const_int, [], [out: :i64], [value: "#builtin.integer"], layer: :core, metadata: %{opcode: 2}},
      %{
        name: :halt,
        operands: [code: :i32],
        results: [],
        traits: [:terminator],
        layer: :exit,
        metadata: %{exit_kind: :halt}
      }
    ],
    layer: :default_layer,
    metadata: %{suite: :layered}
  )
end

defmodule SlangCompleteTest do
  use Beaver.Case, async: true
  @moduletag :smoke
  @valid_module "module {\n  \"complete_slang.scope\"() ({\n  ^bb0:\n  }) {label = \"ok\"} : () -> ()\n}\n"
  test "emits a complete, named IRDL schema", %{ctx: ctx} do
    schema = CompleteSlang.__slang_dialect__(ctx) |> MLIR.verify!()
    rendered = MLIR.to_string(schema, generic: true)
    assert rendered =~ ~s{"irdl.all_of"}
    assert rendered =~ ~s{base_name = "!builtin.integer"}
    assert rendered =~ ~s{base_name = "#builtin.string"}
    assert rendered =~ ~s{base_ref = @complete_slang::@token}
    assert rendered =~ ~s{names = ["element"]}
    assert rendered =~ ~s{names = ["item"]}
    assert rendered =~ ~s{names = ["value"]}
    assert rendered =~ ~s{sym_name = "produce_integer"}
    assert rendered =~ ~s{names = ["head", "tail", "fallback"]}
    assert rendered =~ ~s{names = ["input"]}
    assert rendered =~ ~s{names = ["output"]}

    assert rendered =~ ~s{variadicity_array[single, variadic, optional]} or
             rendered =~ ~s{variadicity_array[<single>, <variadic>, <optional>]}

    assert rendered =~ ~s{variadicity_array[optional]} or rendered =~ ~s{variadicity_array[<optional>]}
    assert rendered =~ ~s{"irdl.attributes"}
    assert rendered =~ ~s{attributeValueNames = ["label"]}
    assert rendered =~ ~s{"irdl.regions"}
    assert rendered =~ ~s{names = ["body"]}
  end

  test "loads types, attributes, operation attributes, regions, and dynamic traits", %{ctx: ctx} do
    assert CompleteSlang.__slang_traits__() == [
             {"scope", [:isolated_from_above, :no_terminator]},
             {"yield", [:terminator]}
           ]

    assert CompleteSlang |> then(&Beaver.Slang.load(ctx, &1)) |> MLIR.LogicalResult.success?()
    assert MLIR.Context.terminator?(ctx, "complete_slang.yield")
    type = CompleteSlang.box(MLIR.Type.i32()) |> Beaver.Deferred.resolve(ctx)
    attribute = CompleteSlang.direction(MLIR.Attribute.string("left")) |> Beaver.Deferred.resolve(ctx)
    refute MLIR.null?(type)
    refute MLIR.null?(attribute)
    assert MLIR.to_string(type) == "!complete_slang.box<i32>"
    assert MLIR.to_string(attribute) == ~s{#complete_slang.direction<"left">}
    assert @valid_module |> MLIR.Module.create!(ctx: ctx) |> MLIR.verify?()

    assert_raise ArgumentError, ~r/expected base attribute 'builtin.string'/, fn ->
      ~S[module { "complete_slang.scope"() ({ ^bb0: }) {label = 42 : i32} : () -> () }] |> MLIR.Module.create!(ctx: ctx)
    end
  end

  test "enforces isolated-from-above and terminator semantics", %{ctx: ctx} do
    Beaver.Slang.load(ctx, CompleteSlang)

    assert_raise ArgumentError, ~r/using value defined outside the region/, fn ->
      "module {\n  func.func @bad(%arg0: i32) {\n    \"complete_slang.scope\"() ({\n    ^bb0:\n      \"complete_slang.consume\"(%arg0) : (i32) -> ()\n    }) {label = \"bad\"} : () -> ()\n    return\n  }\n}\n"
      |> MLIR.Module.create!(ctx: ctx)
    end

    assert_raise ArgumentError, ~r/must be the last operation in the parent block/, fn ->
      "module {\n  \"complete_slang.scope\"() ({\n  ^bb0:\n    \"complete_slang.yield\"() : () -> ()\n    \"complete_slang.yield\"() : () -> ()\n  }) {label = \"bad\"} : () -> ()\n}\n"
      |> MLIR.Module.create!(ctx: ctx)
    end
  end

  test "round-trips a dynamic dialect through text and bytecode", %{ctx: ctx} do
    Beaver.Slang.load(ctx, CompleteSlang)
    original = MLIR.Module.create!(@valid_module, ctx: ctx) |> MLIR.verify!()
    text_roundtrip = original |> MLIR.to_string(generic: true) |> MLIR.Module.create!(ctx: ctx) |> MLIR.verify!()
    bytecode = MLIR.Bytecode.write!(text_roundtrip)
    fresh_ctx = MLIR.Context.create()
    on_exit(fn -> MLIR.Context.destroy(fresh_ctx) end)
    refute MLIR.Context.terminator?(fresh_ctx, "complete_slang.yield")
    assert CompleteSlang |> then(&Beaver.Slang.load(fresh_ctx, &1)) |> MLIR.LogicalResult.success?()
    assert MLIR.Context.terminator?(fresh_ctx, "complete_slang.yield")
    bytecode_roundtrip = bytecode |> MLIR.Bytecode.read!(ctx: fresh_ctx) |> MLIR.verify!()
    assert MLIR.to_string(bytecode_roundtrip, generic: true) == MLIR.to_string(original, generic: true)
  end

  test "reports invalid constraints at their Slang declaration", %{ctx: ctx} do
    Code.compile_string(
      ~S"""
      defmodule InvalidSlangSourceLocation do
        use Beaver.Slang, name: "invalid_slang_source_location"
        deftype broken(value = base("invalid"))
      end
      """,
      "/tmp/invalid_slang_source_location.ex"
    )

    {:error, diagnostics} = apply(InvalidSlangSourceLocation, :__slang_dialect__, [ctx]) |> MLIR.verify()
    message = MLIR.Diagnostic.format(diagnostics)
    assert message =~ "/tmp/invalid_slang_source_location.ex:3"
    assert message =~ "the base type or attribute name should start with '!' or '#'"
  end

  test "loads hygienic macro-pinned and table-driven Slang ops, exposes schema digest, and verifies layers",
       %{ctx: ctx} do
    alias Beaver.MLIR.{Context, Module}
    alias Beaver.Slang
    alias SlangCompleteTest.LayeredSlangDialect, as: Dialect

    digest = Dialect.__slang_schema_digest__()
    assert String.starts_with?(digest, "sha256:") and byte_size(digest) == 71
    assert Slang.schema_digest(Dialect) == digest
    qualified = &Enum.map(&1, fn name -> "layered_slang." <> name end)
    assert Dialect.__slang_operations__() == qualified.(~w(box_int add widen const_int halt))
    assert Dialect.__slang_operations__(:core) == qualified.(~w(add widen const_int))
    assert Dialect.__slang_operations__(:frontend) == ["layered_slang.box_int"]
    assert Dialect.__slang_operations__(:exit) == ["layered_slang.halt"]
    assert Dialect.__slang_layer__("box_int") == :frontend
    assert Dialect.__slang_layer__(:add) == :core
    assert Dialect.__slang_metadata__("add") == %{suite: :layered, opcode: 1}
    assert Dialect.__slang_metadata__("box_int") == %{wrapped: true}
    assert Slang.load(ctx, Dialect) |> MLIR.LogicalResult.success?()
    assert Context.terminator?(ctx, "layered_slang.halt")

    frontend_ir =
      "module {\n  func.func @with_frontend(%x: i64, %code: i32) {\n    %0 = \"layered_slang.box_int\"(%x) : (i64) -> i64\n    %w = \"layered_slang.widen\"(%code) : (i32) -> i64\n    %1 = \"layered_slang.const_int\"() {value = 5 : i64} : () -> i64\n    %2 = \"layered_slang.add\"(%0, %w) : (i64, i64) -> i64\n    %3 = \"layered_slang.add\"(%2, %1) : (i64, i64) -> i64\n    \"layered_slang.halt\"(%code) : (i32) -> ()\n  }\n}\n"

    Module.with_module(ctx, frontend_ir, fn mod ->
      assert MLIR.verify!(mod)
      assert ^mod = Slang.verify_layers!(mod, Dialect, allow: [:frontend, :core, :exit])
      assert :ok = Slang.verify_layers(mod, Dialect, [:frontend, :core, :exit])

      assert {:error, [%{operation: "layered_slang.box_int", layer: :frontend}]} =
               Slang.verify_layers(mod, Dialect, allow: [:core, :exit])

      assert {:error, [%{operation: "layered_slang.halt", layer: :exit}]} =
               Slang.verify_layers(mod, Dialect, forbid: [:exit])

      assert_raise ArgumentError, ~r/layer verification failed/, fn ->
        Slang.verify_layers!(mod, Dialect, allow: [:core, :exit])
      end
    end)
  end
end
