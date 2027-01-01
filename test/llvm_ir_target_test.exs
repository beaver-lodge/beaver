defmodule Beaver.MLIR.Target.LLVMIRTest do
  use Beaver.Case, async: true
  alias Beaver.MLIR.Target.LLVMIR
  @moduletag :smoke
  test "exports an LLVM dialect module as LLVM IR text", %{ctx: ctx} do
    module =
      "module {\n  llvm.func @answer() -> i32 {\n    %answer = llvm.mlir.constant(42 : i32) : i32\n    llvm.return %answer : i32\n  }\n}\n"
      |> MLIR.Module.create!(ctx: ctx)

    assert {:ok, llvm_ir} = LLVMIR.translate(module)
    assert llvm_ir =~ "define i32 @answer()"
    assert llvm_ir =~ "ret i32 42"
    assert LLVMIR.translate!(module) == llvm_ir
  end

  test "returns diagnostics for a module that is not lowered to LLVM dialect", %{ctx: ctx} do
    module =
      "module {\n  func.func @answer() -> i32 {\n    %answer = arith.constant 42 : i32\n    return %answer : i32\n  }\n}\n"
      |> MLIR.Module.create!(ctx: ctx)

    assert {:error, diagnostics} = LLVMIR.translate(module)
    assert diagnostics != []
    assert_raise ArgumentError, ~r/failed to translate module to LLVM IR/, fn -> LLVMIR.translate!(module) end
  end

  test "can repeatedly translate the same module", %{ctx: ctx} do
    module = MLIR.Module.create!("module { llvm.func @noop() { llvm.return } }", ctx: ctx)

    for _ <- 1..20 do
      assert {:ok, llvm_ir} = LLVMIR.translate(module)
      assert llvm_ir =~ "define void @noop()"
    end
  end

  test "compiles LLVM IR to NVPTX assembly in-process" do
    llvm_ir = """
    define void @kernel() {
      ret void
    }
    """

    assert {:ok, ptx} = LLVMIR.compile_to_ptx(llvm_ir, cpu: "sm_80")
    assert ptx =~ ".target sm_80"
    assert ptx =~ "kernel"
    assert {:error, message} = LLVMIR.compile_to_ptx("not LLVM IR")
    assert message != ""
  end

  test "compiles MLIR module to native object and assembly", %{ctx: ctx} do
    target = LLVMIR.host_target()
    assert is_binary(target.triple) and byte_size(target.triple) > 0 and is_binary(target.cpu)

    ir =
      "module {\n  llvm.func @add_i64(%a: i64, %b: i64) -> i64 {\n    %sum = llvm.add %a, %b : i64\n    llvm.return %sum : i64\n  }\n}\n"

    MLIR.Module.with_module(ir, [ctx: ctx], fn module ->
      assert {:ok, obj_bytes, metrics} = LLVMIR.compile_object(module, opt_level: 2, return_metrics: true)
      assert byte_size(obj_bytes) > 64 and metrics.translate_ns > 0 and metrics.codegen_ns > 0
      assert {:ok, asm_text} = LLVMIR.compile_object(module, format: :assembly, opt_level: 1)
      assert asm_text =~ "add_i64"
    end)
  end

  @tag :tmp_dir
  test "compile_functions shards and caches objects", %{ctx: ctx, tmp_dir: tmp_dir} do
    ir =
      "module {\n  llvm.mlir.global external @shared_bias(10 : i64) : i64\n  llvm.func @double(%x: i64) -> i64 {\n    %two = llvm.mlir.constant(2 : i64) : i64\n    %r = llvm.mul %x, %two : i64\n    llvm.return %r : i64\n  }\n  llvm.func @double_plus_one(%x: i64) -> i64 {\n    %d = llvm.call @double(%x) : (i64) -> i64\n    %one = llvm.mlir.constant(1 : i64) : i64\n    %r = llvm.add %d, %one : i64\n    llvm.return %r : i64\n  }\n}\n"

    MLIR.Module.with_module(ir, [ctx: ctx], fn module ->
      shards1 = LLVMIR.compile_functions!(module, cache_dir: tmp_dir, opt_level: 2)
      assert Enum.map(shards1, & &1.name) == ["double", "double_plus_one"]
      assert Enum.all?(shards1, &(not &1.cached? and byte_size(&1.object) > 64))
      shards2 = LLVMIR.compile_functions!(module, cache_dir: tmp_dir, opt_level: 2)
      assert Enum.all?(shards2, & &1.cached?)
      assert Enum.map(shards1, & &1.digest) == Enum.map(shards2, & &1.digest)
      [object | _] = Path.wildcard(Path.join(tmp_dir, "objects/*/*.o"))
      File.write!(object, "corrupt")
      recovered = LLVMIR.compile_functions!(module, cache_dir: tmp_dir, opt_level: 2)
      assert Enum.count(recovered, & &1.cached?) == 1
      assert Enum.map(recovered, & &1.object) == Enum.map(shards1, & &1.object)
      File.rm_rf!(tmp_dir)
    end)
  end

  @tag :tmp_dir
  test "binds aliased native symbols from linked shared library", %{ctx: ctx, tmp_dir: tmp_dir} do
    alias Beaver.MLIR.ExecutionEngine

    lib_ir =
      "module {\n  llvm.func @native_impl_run(%x: i32) -> i32 {\n    %ten = llvm.mlir.constant(10 : i32) : i32\n    %res = llvm.add %x, %ten : i32\n    llvm.return %res : i32\n  }\n}\n"

    obj_path = Path.join(tmp_dir, "impl.o")
    dylib_path = Path.join(tmp_dir, "libimpl" <> LLVMIR.shared_library_extension())

    MLIR.Module.with_module(lib_ir, [ctx: ctx], fn lib_module ->
      File.write!(obj_path, LLVMIR.compile_object!(lib_module))
    end)

    {_, 0} = System.cmd("cc", ["-shared", "-o", dylib_path, obj_path])

    caller_ir =
      "module {\n  func.func private @aliased_kernel(i32) -> i32\n" <>
        "  func.func @entry(%x: i32) -> i32 attributes {llvm.emit_c_interface} {\n    %r = func.call @aliased_kernel(%x) : (i32) -> i32\n    return %r : i32\n  }\n}\n"

    caller_module =
      MLIR.Module.create!(caller_ir, ctx: ctx)
      |> Beaver.Composer.append("convert-func-to-llvm")
      |> Beaver.Composer.run!()

    MLIR.Module.with_module(caller_module, fn caller_module ->
      assert ExecutionEngine.lookup_library_symbol(dylib_path, "nonexistent_symbol") == :error
      jit = ExecutionEngine.create!(caller_module, symbols: %{"aliased_kernel" => {dylib_path, "native_impl_run"}})

      Beaver.Native.with_resource(jit, &ExecutionEngine.destroy/1, fn jit ->
        arg = Beaver.Native.I32.make(32)
        ret = Beaver.Native.I32.make(0)
        ExecutionEngine.invoke!(jit, "entry", [arg], ret)
        assert Beaver.Native.to_term(ret) == 42
      end)
    end)
  end

  @tag :tmp_dir
  test "compile_units! skips source callbacks on warm hit, recovers missing .o, links shared library, and binds fallback symbols",
       %{ctx: ctx, tmp_dir: tmp_dir} do
    alias Beaver.{Composer, Native}
    alias Beaver.MLIR.{ExecutionEngine, Module}

    platform = LLVMIR.host_platform()
    assert platform =~ "-"
    shared_ext = LLVMIR.shared_library_extension()
    assert shared_ext in [".dylib", ".so", ".dll"]
    desc1 = LLVMIR.target_descriptor(opt_level: 2)
    desc2 = LLVMIR.target_descriptor(opt_level: 2)
    desc3 = LLVMIR.target_descriptor(opt_level: 0)
    assert desc1 == desc2 and desc1 != desc3
    counter = :atomics.new(2, signed: false)
    cache_dir = Path.join(tmp_dir, "unit_cache")

    units =
      for {id, name, op, constant, index} <- [
            {"math_add", "unit_add_ten", "add", 10, 1},
            {"math_mul", "unit_mul_three", "mul", 3, 2}
          ] do
        %{
          id: id,
          key: "v1_#{id}",
          source: fn ->
            :atomics.add(counter, index, 1)

            "module {\n  llvm.func @#{name}(%x: i32) -> i32 {\n    %c = llvm.mlir.constant(#{constant} : i32) : i32\n    %r = llvm.#{op} %x, %c : i32\n    llvm.return %r : i32\n  }\n}\n"
          end
        }
      end

    cold = LLVMIR.compile_units!(units, cache_dir: cache_dir, opt_level: 2)
    assert for(i <- 1..2, do: :atomics.get(counter, i)) == [1, 1]
    assert Enum.map(cold, & &1.cached?) == [false, false]
    assert Enum.all?(cold, &(File.regular?(&1.path) and byte_size(&1.object) > 64))
    assert File.regular?(Path.join([cache_dir, "objects", "v1_math_add", "manifest.json"]))

    warm = LLVMIR.compile_units!(units, cache_dir: cache_dir, opt_level: 2)
    assert for(i <- 1..2, do: :atomics.get(counter, i)) == [1, 1]
    assert Enum.map(warm, & &1.cached?) == [true, true]
    assert Enum.map(warm, & &1.sha256) == Enum.map(cold, & &1.sha256)

    File.rm!(Enum.at(warm, 1).path)
    recovered = LLVMIR.compile_units!(units, cache_dir: cache_dir, opt_level: 2)
    assert for(i <- 1..2, do: :atomics.get(counter, i)) == [1, 2]
    assert Enum.map(recovered, & &1.cached?) == [true, false]

    shared_path = Path.join(tmp_dir, "libmath_units" <> shared_ext)
    assert ^shared_path = LLVMIR.link_shared!(recovered, shared_path)
    assert File.regular?(shared_path)

    caller_ir =
      "module {\n  func.func private @ext_add(i32) -> i32\n  func.func private @ext_mul(i32) -> i32\n  func.func @pipeline(%x: i32) -> i32 attributes {llvm.emit_c_interface} {\n    %a = func.call @ext_add(%x) : (i32) -> i32\n    %b = func.call @ext_mul(%a) : (i32) -> i32\n    return %b : i32\n  }\n}\n"

    Module.with_module(ctx, caller_ir, fn mod ->
      mod = Composer.append(mod, "convert-func-to-llvm") |> Composer.run!()

      symbols = %{
        "ext_add" => {shared_path, ["nonexistent_add_sym", "unit_add_ten"]},
        "ext_mul" => {shared_path, ["missing_a", "missing_b", "unit_mul_three"]}
      }

      ExecutionEngine.with_jit(mod, [symbols: symbols], fn jit ->
        ret = Native.I32.make(0)
        ExecutionEngine.invoke!(jit, "pipeline", [Native.I32.make(4)], ret)
        assert Native.to_term(ret) == 42
      end)
    end)
  end
end
