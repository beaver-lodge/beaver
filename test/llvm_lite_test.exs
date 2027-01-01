defmodule Beaver.LLVM.LiteTest do
  use ExUnit.Case, async: true

  @moduletag :unix

  alias Beaver.Build.Diagnostic
  alias Beaver.LLVM.Lite

  @sample_ll """
  define i64 @beaver_lite_sum(i64 %a, i64 %b) {
  entry:
    %r = add i64 %a, %b
    ret i64 %r
  }
  """

  @broken_ll """
  define i64 @beaver_lite_broken(i64 %a) {
  entry:
    ret i32 %a
  }
  """

  defp tmp_dir!(prefix) do
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  defp discover_host_libllvms do
    priv_lib =
      case :code.priv_dir(:beaver) do
        dir when is_list(dir) -> Path.join([List.to_string(dir), "lib", "libLLVM.so"])
        _ -> nil
      end

    syspath = System.get_env("LLVM_SYSPATH")

    candidates = [
      System.get_env("BEAVER_LLVM_LIB"),
      syspath && Path.join(syspath, "lib/libLLVM.so"),
      syspath && Path.join(syspath, "lib/libLLVM.dylib"),
      "/usr/lib/x86_64-linux-gnu/libLLVM-24.so",
      "/usr/lib/x86_64-linux-gnu/libLLVM-21.so",
      "/usr/lib/x86_64-linux-gnu/libLLVM-20.so",
      "/usr/lib/x86_64-linux-gnu/libLLVM-19.so",
      "/usr/lib/x86_64-linux-gnu/libLLVM-18.so",
      "/opt/homebrew/opt/llvm/lib/libLLVM.dylib",
      Path.expand("~/garage/llvm-prebuilt/lib/libLLVM-24.so"),
      Path.expand("~/garage/llvm-prebuilt/lib/libLLVM.dylib"),
      priv_lib
    ]

    candidates
    |> Enum.filter(&(is_binary(&1) and &1 != "" and File.exists?(&1)))
    |> Enum.uniq()
  end

  defp link_and_run_sum!(obj_path, dir) do
    driver_c = Path.join(dir, "driver.c")
    exe_path = Path.join(dir, "driver_bin")

    File.write!(driver_c, """
    #include <stdint.h>
    #include <stdio.h>
    extern int64_t beaver_lite_sum(int64_t a, int64_t b);
    int main(void) {
      printf("%lld\\n", (long long)beaver_lite_sum(19, 23));
      return 0;
    }
    """)

    cc = System.get_env("CC") || "cc"
    {compile_out, compile_rc} = System.cmd(cc, [driver_c, obj_path, "-o", exe_path], stderr_to_stdout: true)
    assert compile_rc == 0, "linking emitted object failed:\n#{compile_out}"

    {run_out, run_rc} = System.cmd(exe_path, [], stderr_to_stdout: true)
    assert run_rc == 0
    assert String.trim(run_out) == "42"
  end

  @tag :llvm_lite
  test "verifies valid and invalid LLVM IR and compiles object and assembly" do
    {:ok, worker} = Lite.start_link()
    on_exit(fn -> if Process.alive?(worker), do: Lite.stop(worker) end)

    assert :ok = Lite.ping(worker)
    assert {:ok, info} = Lite.host_target(worker)
    assert is_binary(info.triple) and byte_size(info.triple) > 0
    {major, _minor, _patch} = info.llvm_version
    assert major == 0 or (major >= 18 and major <= 24)

    assert :ok = Lite.verify_ir(worker, @sample_ll)
    assert {:error, %Diagnostic{code: code, stage: :llvm_lite}} = Lite.verify_ir(worker, @broken_ll)
    assert code in [:ir_parse_failed, :ir_verify_failed]

    assert {:ok, asm} = Lite.compile_object(worker, @sample_ll, format: :assembly, opt_level: 2)
    assert String.contains?(asm, "beaver_lite_sum")

    dir = tmp_dir!("beaver_llvm_lite_single")
    obj_path = Path.join(dir, "sum.o")

    assert {:ok, bytes, metrics} =
             Lite.compile_object(worker, @sample_ll, out_path: obj_path, opt_level: 2, return_metrics: true)

    assert byte_size(bytes) > 64
    assert is_integer(metrics.parse_ns) and is_integer(metrics.codegen_ns)
    link_and_run_sum!(obj_path, dir)
  end

  test "rejects nonexistent or corrupt BEAVER_LLVM_LIB with structured diagnostic (no silent fallback)" do
    dir = tmp_dir!("beaver_llvm_lite_bad_env")
    corrupt = Path.join(dir, "corrupt_libLLVM.so")
    File.write!(corrupt, "not a valid shared library\n")

    for bad_path <- ["/nonexistent/beaver/libLLVM-99.so", corrupt] do
      {:ok, worker} = Lite.start_link(env: [{"BEAVER_LLVM_LIB", bad_path}])
      on_exit(fn -> if Process.alive?(worker), do: Lite.stop(worker) end)

      assert {:error, %Diagnostic{code: :lib_load_failed, stage: :llvm_lite, message: msg}} =
               Lite.host_target(worker)

      assert String.contains?(msg, "BEAVER_LLVM_LIB")
      assert {:error, %Diagnostic{code: :lib_load_failed}} = Lite.verify_ir(worker, @sample_ll)
    end
  end

  @tag :llvm_lite
  test "single beaver-llvm-lite binary compiles and links across every detected host libLLVM version" do
    libs = discover_host_libllvms()
    assert libs != [], "expected at least one libLLVM (18..24) on host"

    dir = tmp_dir!("beaver_llvm_lite_matrix")

    for {lib_path, idx} <- Enum.with_index(libs) do
      {:ok, worker} = Lite.start_link(lib_path: lib_path)
      on_exit(fn -> if Process.alive?(worker), do: Lite.stop(worker) end)

      assert {:ok, info} = Lite.host_target(worker)
      assert info.lib_path == lib_path
      sub = Path.join(dir, "v#{idx}")
      File.mkdir_p!(sub)
      obj_path = Path.join(sub, "sum.o")
      assert {:ok, bytes} = Lite.compile_object(worker, @sample_ll, out_path: obj_path, opt_level: 2)
      assert byte_size(bytes) > 64
      link_and_run_sum!(obj_path, sub)
    end
  end

  @tag :llvm_lite
  test "compiles a parallel batch of modules and links them into a runnable binary" do
    {:ok, worker} = Lite.start_link()
    on_exit(fn -> if Process.alive?(worker), do: Lite.stop(worker) end)

    dir = tmp_dir!("beaver_llvm_lite_batch")
    count = 12

    jobs =
      for i <- 0..(count - 1) do
        ll = """
        define i64 @beaver_batch_fn_#{i}(i64 %x) {
          %r = add i64 %x, #{i + 1}
          ret i64 %r
        }
        """

        {ll, Path.join(dir, "unit_#{i}.o")}
      end

    assert {:ok, results} = Lite.compile_batch(worker, jobs, max_threads: 4, opt_level: 2)
    assert length(results) == count

    for r <- results do
      assert File.regular?(r.out_path)
      assert File.stat!(r.out_path).size > 64
    end

    decls = Enum.map_join(0..(count - 1), "\n", &"extern int64_t beaver_batch_fn_#{&1}(int64_t);")
    calls = Enum.map_join(0..(count - 1), " + ", &"beaver_batch_fn_#{&1}(0)")
    driver_c = Path.join(dir, "batch_driver.c")
    exe_path = Path.join(dir, "batch_bin")

    File.write!(driver_c, """
    #include <stdint.h>
    #include <stdio.h>
    #{decls}
    int main(void) {
      int64_t total = #{calls};
      printf("%lld\\n", (long long)total);
      return 0;
    }
    """)

    cc = System.get_env("CC") || "cc"
    obj_paths = Enum.map(results, & &1.out_path)
    {out, rc} = System.cmd(cc, [driver_c | obj_paths] ++ ["-o", exe_path], stderr_to_stdout: true)
    assert rc == 0, "linking batch objects failed:\n#{out}"

    {run_out, run_rc} = System.cmd(exe_path, [], stderr_to_stdout: true)
    assert run_rc == 0
    # sum(1..12) == 78
    assert String.trim(run_out) == "78"
  end
end
