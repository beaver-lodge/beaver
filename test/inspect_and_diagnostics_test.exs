defmodule InspectAndDiagnosticsTest do
  use Beaver.Case, async: true
  import ExUnit.CaptureIO
  alias Beaver.MLIR.{Attribute, Diagnostic, ODS, ParseError, Type, VerificationError}
  alias Beaver.MLIR.Dialect.Arith

  @moduletag :smoke

  describe "structured diagnostics and null-safe parsing" do
    test "Type.parse/2 and Attribute.parse/2 return structured diagnostic entries on error", %{ctx: ctx} do
      assert {:ok, %Type{}} = Type.parse("i32", ctx: ctx)
      assert {:error, [%Diagnostic.Entry{severity: :error} = entry | _]} = Type.parse("not_a_type<>", ctx: ctx)
      assert is_binary(entry.location)
      assert is_binary(entry.message)

      map = Diagnostic.Entry.to_map(entry)
      assert map["severity"] == "error"
      assert is_list(map["notes"])
      assert {:ok, _decoded} = map |> JSON.encode!() |> JSON.decode()

      assert {:ok, %Attribute{}} = Attribute.parse("42 : i32", ctx: ctx)
      assert {:error, [%Diagnostic.Entry{severity: :error} | _]} = Attribute.parse("invalid_attr", ctx: ctx)
    end

    test "Type.get/2 raises ParseError with captured MLIR diagnostics", %{ctx: ctx} do
      error =
        assert_raise ParseError, fn ->
          Type.get("tensor<invalid>", ctx: ctx)
        end

      assert error.kind == :type
      assert error.input == "tensor<invalid>"
      assert [%Diagnostic.Entry{severity: :error} | _] = error.diagnostics
      assert Exception.message(error) =~ "fail to parse type"
      assert ParseError.to_map(error)["error"] == "parse_error"
    end

    test "Operation.State rejects invalid binary types and attributes with diagnostics instead of null handles", %{
      ctx: ctx
    } do
      assert_raise ParseError, ~r/fail to parse type/, fn ->
        mlir ctx: ctx do
          module do
            Arith.constant(value: ~a{1 : i32}) >>> "not_a_real_type"
          end
        end
      end

      assert_raise ArgumentError, ~r/fail to parse attribute/, fn ->
        mlir ctx: ctx do
          module do
            Arith.constant(value: "not_a_valid_attr") >>> ~t{i32}
          end
        end
      end
    end

    test "MLIR.verify!/1 raises VerificationError with structured diagnostics, ODS hint, and generic IR", %{ctx: ctx} do
      ir =
        mlir ctx: ctx do
          module do
            c = Arith.constant(value: ~a{1 : i32}) >>> ~t{i32}
            Arith.addi(c, c) >>> ~t{f32}
          end
        end

      try do
        error =
          assert_raise VerificationError, fn ->
            MLIR.verify!(ir)
          end

        assert error.operation == "arith.addi"
        assert [%Diagnostic.Entry{severity: :error} | _] = error.diagnostics
        assert is_binary(error.ods_hint)
        assert error.ods_hint =~ "arith.addi"
        assert error.ods_hint =~ "result_type_inference"
        assert is_binary(error.ir)
        assert error.ir =~ "arith.addi"

        msg = Exception.message(error)
        assert msg =~ "MLIR operation verification failed"
        assert msg =~ "ODS schema hint"
        assert VerificationError.to_map(error)["operation"] == "arith.addi"
      after
        MLIR.Module.destroy(ir)
      end
    end

    test "ODS.Dump.validate_args/2 catches operand, result, and inference mismatches" do
      assert {:ok, :valid} = ODS.Dump.validate_args("arith.addi", %{operands: [:a, :b], results: [:i32]})
      assert {:ok, :valid} = ODS.Dump.validate_args("arith.addi", %{operands: [lhs: :a, rhs: :b], results: :infer})

      assert {:error, issues} =
               ODS.Dump.validate_args("arith.addi", %{operands: [lhs: :a, bogus: :b], results: [:i32]})

      assert Enum.any?(issues, &(&1["kind"] == "unknown_operand" and &1["operand"] == "bogus"))
      assert Enum.any?(issues, &(&1["kind"] == "missing_operand" and &1["operand"] == "rhs"))

      assert {:error, arity_issues} = ODS.Dump.validate_args("arith.addi", %{operands: [:only_one], results: [:i32]})
      assert Enum.any?(arity_issues, &(&1["kind"] == "operand_arity_mismatch"))

      assert {:ok, :unknown_op} = ODS.Dump.validate_args("nonexistent.custom_op", %{operands: []})
    end
  end

  describe "Beaver.Inspect and mix beaver.inspect" do
    test "inspects built-in ODS ops, passes, APIs, and Slang dialects" do
      assert {:ok, schema} = Beaver.Inspect.op("arith.cmpi")
      assert schema["name"] == "arith.cmpi"
      assert schema["elixir_module"] == "Beaver.MLIR.Dialect.Arith"
      assert schema["elixir_function"] == "cmpi"
      assert is_list(schema["operands"])
      assert is_binary(schema["example"])

      arith_ops = Beaver.Inspect.ops(dialect: "arith", search: "add", limit: 5)
      assert Enum.any?(arith_ops, &(&1["name"] == "arith.addi"))
      assert length(arith_ops) <= 5

      passes = Beaver.Inspect.passes(search: "canonicalize")
      assert Enum.any?(passes, &(&1["argument"] == "canonicalize"))

      apis = Beaver.Inspect.api(module: Beaver.MLIR.RewriterBase, search: "replace_op")
      assert [%{"module" => "Beaver.MLIR.RewriterBase", "functions" => funs}] = apis
      assert Enum.any?(funs, &(&1["name"] == "replace_op"))

      assert {:ok, slang_info} = Beaver.Inspect.slang(CanonicalizeSlang, irdl: true)
      assert slang_info["dialect"] == "canonicalize_slang"
      assert is_binary(slang_info["irdl"])
      assert Enum.any?(slang_info["operations"], &(&1["name"] == "canonicalize_slang.neg" and &1["canonicalize"]))
    end

    test "mix beaver.inspect produces valid JSON across subcommands" do
      op_json = capture_io(fn -> Mix.Tasks.Beaver.Inspect.run(["op", "arith.addi", "--json"]) end)
      assert %{"name" => "arith.addi", "elixir_function" => "addi"} = JSON.decode!(op_json)

      ops_json =
        capture_io(fn -> Mix.Tasks.Beaver.Inspect.run(["ops", "--dialect", "arith", "--limit", "3", "--json"]) end)

      ops = JSON.decode!(ops_json)
      assert is_list(ops) and length(ops) <= 3

      pass_json = capture_io(fn -> Mix.Tasks.Beaver.Inspect.run(["pass", "--search", "cse", "--json"]) end)
      assert Enum.any?(JSON.decode!(pass_json), &(&1["argument"] == "cse"))

      api_json =
        capture_io(fn ->
          Mix.Tasks.Beaver.Inspect.run(["api", "Beaver.Inspect", "--search", "slang", "--json"])
        end)

      assert [%{"module" => "Beaver.Inspect"}] = JSON.decode!(api_json)

      slang_json = capture_io(fn -> Mix.Tasks.Beaver.Inspect.run(["slang", "CanonicalizeSlang", "--json"]) end)
      assert %{"dialect" => "canonicalize_slang"} = JSON.decode!(slang_json)
    end
  end
end
