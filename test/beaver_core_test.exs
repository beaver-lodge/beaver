defmodule Beaver.CoreTest do
  use ExUnit.Case, async: true

  import Beaver.Core.DSL

  alias Beaver.Build.Diagnostic
  alias Beaver.Core
  alias Beaver.Core.BVIR
  alias Beaver.LLVM.Lite

  defp tmp_dir!(prefix) do
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  test "pure-Elixir BVIR1 roundtrip and corrupt frame rejection require zero NIFs" do
    mod =
      bvir_module "pure_elixir_demo" do
        bvir_fn "add_ten", [a: :i64, b: :i64], :i64 do
          c10 = const_int(10) >>> :i64
          sum = add(a, b) >>> :i64
          out = add(sum, c10) >>> :i64
          ret(out)
        end
      end

    bin = BVIR.encode(mod)
    assert <<"BVIR1", 1::16-big-unsigned, 0::16-big-unsigned, _::binary>> = bin
    assert {:ok, ^mod} = BVIR.decode(bin)
    assert {:error, msg} = BVIR.decode("XVIR1" <> <<1::16, 0::16>>)
    assert String.contains?(msg, "magic")
    assert {:error, _} = BVIR.decode(binary_part(bin, 0, 12))
  end

  @tag :unix
  @tag :moon
  test "MoonBit beaver-core verifies, analyzes CFG/dominators/liveness/safepoints, and optimizes BVIR1" do
    {:ok, core} = Core.start_link()
    on_exit(fn -> if Process.alive?(core), do: Core.stop(core) end)

    assert {:ok, version} = Core.ping(core)
    assert String.contains?(version, "moonbit")

    # Build a 2-block function with constant folding (2 + 3), dead op, and safepoint poll
    f = new_function("coro_worker", [:i64, :i64], [:i64])
    {bb1, [], f} = add_block(f)
    {[c2], f} = push_op(f, 0, {:const_int, 2}, [], [:i64])
    {[c3], f} = push_op(f, 0, {:const_int, 3}, [], [:i64])
    {[c5], f} = push_op(f, 0, :add, [c2, c3], [:i64])
    {_dead, f} = push_op(f, 0, :mul, [0, 1], [:i64])
    {[], f} = push_op(f, 0, {:safepoint_poll, 1}, [], [])
    f = set_terminator(f, 0, {:jump, bb1, []})
    {[ab], f} = push_op(f, bb1, :add, [0, 1], [:i64])
    {[res], f} = push_op(f, bb1, :add, [ab, c5], [:i64])
    f = set_terminator(f, bb1, {:return, [res]})
    mod = %{name: "coro_mod", functions: [f]}

    assert {:ok, analysis} = Core.verify_and_analyze(core, mod)
    assert analysis["diagnostics"] == []
    assert [fn_info] = analysis["functions"]
    assert fn_info["rpo"] == [0, 1]
    assert fn_info["idom"] == [0, 0]
    assert fn_info["known_constants"] == 3
    assert fn_info["safepoints"]["frame_size"] == 3

    assert {:ok, xform} = Core.transform(core, mod)
    assert xform.folded_ops == 1
    assert xform.removed_dead_ops == 3
    assert {:ok, decoded_opt} = BVIR.decode(xform.bvir)
    assert [opt_fn] = decoded_opt.functions
    # Entry block retains only folded constant c5 and side-effectful SafepointPoll(1)
    assert length(hd(opt_fn.blocks).ops) == 2

    # Verifier rejects ill-typed return cleanly
    bad_fn = new_function("bad_fn", [:i32], [:i64]) |> set_terminator(0, {:return, [0]})
    bad_mod = %{name: "bad", functions: [bad_fn]}
    assert {:error, %Diagnostic{code: :ir_verify_failed, stage: :core}} = Core.verify_and_analyze(core, bad_mod)
  end

  @tag :unix
  @tag :moon
  test "MoonBit ABI generator emits deterministic FNV-1a fingerprint and compilable C11 static assert" do
    {:ok, core} = Core.start_link()
    on_exit(fn -> if Process.alive?(core), do: Core.stop(core) end)

    fields = [tag: :i8, len: :i64, flags: :i32]
    assert {:ok, abi1} = Core.abi_struct(core, "FrameHeader", fields)
    assert {:ok, abi2} = Core.abi_struct(core, "FrameHeader", fields)
    assert abi1["fingerprint"] == abi2["fingerprint"]
    assert abi1["total_size"] == 24
    assert abi1["align"] == 8
    assert String.contains?(abi1["llvm"], "%struct.FrameHeader = type { i8, i64, i32 }")
    assert String.contains?(abi1["elixir"], "defmodule Beaver.ABI.FrameHeader")
    assert String.contains?(abi1["js_wasm"], "export const FrameHeader_ABI")

    # Compile the generated C11 header with real host cc to validate _Static_assert(sizeof(...) == 24)
    dir = tmp_dir!("beaver_core_abi_c11")
    c_file = Path.join(dir, "abi_check.c")

    File.write!(c_file, """
    #include <stdint.h>
    #{abi1["c11"]}
    int main(void) { return (int)sizeof(FrameHeader_t) == 24 ? 0 : 1; }
    """)

    cc = System.get_env("CC") || "cc"
    exe = Path.join(dir, "abi_check")
    {out, rc} = System.cmd(cc, ["-std=c11", c_file, "-o", exe], stderr_to_stdout: true)
    assert rc == 0, "C11 ABI check failed to compile:\n#{out}"
    assert {"", 0} = System.cmd(exe, [])
  end

  @tag :unix
  @tag :moon
  @tag :llvm_lite
  test "end-to-end zero-MLIR pipeline: Elixir >>> DSL -> BVIR1 -> MoonBit beaver-core -> llvm-lite -> native execution" do
    {:ok, core} = Core.start_link()
    {:ok, llvm} = Lite.start_link()
    on_exit(fn -> if Process.alive?(core), do: Core.stop(core) end)
    on_exit(fn -> if Process.alive?(llvm), do: Lite.stop(llvm) end)

    mod =
      bvir_module "e2e_zero_mlir" do
        bvir_fn "beaver2_compute", [a: :i64, b: :i64], :i64 do
          k1 = const_int(6) >>> :i64
          k2 = const_int(7) >>> :i64
          k42 = mul(k1, k2) >>> :i64
          sum = add(a, b) >>> :i64
          out = add(sum, k42) >>> :i64
          ret(out)
        end
      end

    dir = tmp_dir!("beaver_core_e2e")
    obj_path = Path.join(dir, "e2e.o")

    assert {:ok, emitted} = Core.emit_llvm_ir(core, mod)
    assert String.contains?(emitted.llvm_ir, "Generated by MoonLLVM")
    assert String.contains?(emitted.llvm_ir, "42")

    assert {:ok, obj_bytes, metrics} =
             Core.compile_to_object(core, llvm, mod, out_path: obj_path, opt_level: 2)

    assert byte_size(obj_bytes) > 64
    # Constant folding collapses 6 * 7 -> 42 and removes k1, k2
    assert metrics.folded_ops == 1
    assert metrics.removed_dead_ops == 2

    driver_c = Path.join(dir, "driver.c")
    exe = Path.join(dir, "driver")

    File.write!(driver_c, """
    #include <stdint.h>
    #include <stdio.h>
    extern int64_t beaver2_compute(int64_t a, int64_t b);
    int main(void) {
      printf("%lld\\n", (long long)beaver2_compute(10, 8));
      return 0;
    }
    """)

    cc = System.get_env("CC") || "cc"
    {out, rc} = System.cmd(cc, [driver_c, obj_path, "-o", exe], stderr_to_stdout: true)
    assert rc == 0, "linking failed:\n#{out}"
    {run_out, 0} = System.cmd(exe, [])
    # 10 + 8 + (6 * 7) = 60
    assert String.trim(run_out) == "60"

    # Also verify MLIR text interop output
    assert {:ok, mlir_text} = Core.emit_mlir_text(core, mod)
    assert String.contains?(mlir_text, "func.func @beaver2_compute")
  end

  @tag :unix
  @tag :moon
  @tag :llvm_lite
  test "100-function SSA module cold-compiles through beaver-core -> beaver-llvm-lite cleanly" do
    {:ok, core} = Core.start_link()
    {:ok, llvm} = Lite.start_link()
    on_exit(fn -> if Process.alive?(core), do: Core.stop(core) end)
    on_exit(fn -> if Process.alive?(llvm), do: Lite.stop(llvm) end)

    funcs =
      for i <- 0..99 do
        f = new_function("beaver_bench_fn_#{i}", [:i64, :i64], [:i64])
        {[c], f} = push_op(f, 0, {:const_int, i + 1}, [], [:i64])
        {[s], f} = push_op(f, 0, :add, [0, 1], [:i64])
        {[r], f} = push_op(f, 0, :add, [s, c], [:i64])
        set_terminator(f, 0, {:return, [r]})
      end

    mod = %{name: "bench_100", functions: funcs}
    assert {:ok, bytes, metrics} = Core.compile_to_object(core, llvm, mod, opt_level: 2)
    assert metrics.functions == 100
    assert byte_size(bytes) > 1024
  end
end
