defmodule BeaverMLIRTest do
  use ExUnit.Case, async: true

  alias BeaverMLIR.Schedule

  test "optional package has zero Kinda or legacy CAPI callback dependencies" do
    assert BeaverMLIR.has_legacy_capi_dependency?() == false
    mix_source = File.read!(Path.expand("../mix.exs", __DIR__))
    refute String.contains?(mix_source, ":kinda")
    refute String.contains?(mix_source, "callback_bridge")
    refute String.contains?(mix_source, "capi_manifest")
  end

  test "validates schedules, generates deterministic digests, and emits MLIR Transform text" do
    assert {:ok, s1} =
             Schedule.new(
               name: "matmul_v1",
               target: :triton,
               tile_sizes: [32, 32, 16],
               num_warps: 4,
               num_stages: 3,
               sm_arch: "sm_90"
             )

    assert {:ok, s2} =
             Schedule.new(%{
               "name" => "matmul_v1",
               "target" => "triton",
               "tile_sizes" => [32, 32, 16],
               "num_warps" => 4,
               "num_stages" => 3,
               "sm_arch" => "sm_90"
             })

    assert Schedule.digest(s1) == Schedule.digest(s2)
    mlir = Schedule.to_transform_mlir(s1)
    assert String.contains?(mlir, "transform.named_sequence @__transform_main")
    assert String.contains?(mlir, "tiles=[32, 32, 16]")

    assert {:error, %{code: :invalid_schedule}} = Schedule.new(target: :unknown_gpu)
    assert {:error, %{code: :invalid_schedule}} = Schedule.new(target: :cuda, num_warps: 0)
    assert {:error, %{code: :invalid_schedule}} = Schedule.new(target: :triton, tile_sizes: [-4])
  end

  test "expands deterministic autotuning grids across tile, warp, and stage dimensions" do
    assert {:ok, grid} =
             BeaverMLIR.expand_grid(
               [name: "gemm", target: :triton, sm_arch: "sm_80"],
               tile_sizes: [[16, 16], [32, 32]],
               num_warps: [2, 4],
               num_stages: [2, 3]
             )

    assert length(grid) == 8
    digests = Enum.map(grid, &Schedule.digest/1)
    assert length(Enum.uniq(digests)) == 8
  end

  test "run_gpu_schedule classifies BVIR1 vs MLIR text and supports pluggable runners" do
    bvir_payload = <<"BVIR1", 1::16-big, 0::16-big, "demo">>
    mlir_payload = "module { func.func @k() { return } }"

    runner = fn req, sched ->
      {:ok,
       %{
         artifact: "PTX(#{req.input_format}:#{sched.sm_arch}:#{inspect(sched.tile_sizes)})",
         profile: %{"compile_ms" => 1.5, "registers" => 48}
       }}
    end

    assert {:ok, r1} =
             BeaverMLIR.run_gpu_schedule(
               bvir_payload,
               [name: "k1", target: :cuda, tile_sizes: [16, 16], sm_arch: "sm_89"],
               runner: runner
             )

    assert r1.input_format == :bvir1
    assert r1.artifact == "PTX(bvir1:sm_89:[16, 16])"
    assert r1.profile["registers"] == 48

    assert {:ok, r2} =
             BeaverMLIR.run_gpu_schedule(mlir_payload, [name: "k2", target: :transform], runner: runner)

    assert r2.input_format == :mlir_text
    assert r1.digest != r2.digest

    assert {:error, %{code: :worker_not_configured}} =
             BeaverMLIR.run_gpu_schedule(mlir_payload, target: :cuda)
  end

  @tag :unix
  test "out-of-proc worker handles framed IPC, crash isolation, and real SIGKILL timeout cancellation" do
    tmp_dir = Path.join(System.tmp_dir!(), "beaver_mlir_worker_#{System.unique_integer([:positive])}")
    File.mkdir_p!(tmp_dir)
    on_exit(fn -> File.rm_rf(tmp_dir) end)

    python = System.find_executable("python3")
    assert is_binary(python), "python3 required for unix framed worker harness test"

    script = Path.join(tmp_dir, "mock_mlir_worker.py")

    File.write!(script, """
    import base64, json, struct, sys, time

    mode = sys.argv[1] if len(sys.argv) > 1 else "ok"
    hdr = sys.stdin.buffer.read(4)
    if len(hdr) != 4:
        sys.exit(2)
    (n,) = struct.unpack(">I", hdr)
    body = sys.stdin.buffer.read(n)
    if mode == "crash":
        sys.exit(134)
    if mode == "hang":
        time.sleep(30)
    reply = json.dumps({
        "ok": True,
        "artifact_b64": base64.b64encode(b"MOCK_CUBIN_" + bytes([body[0]])).decode("ascii"),
        "profile": {"bytes_in": len(body)}
    }).encode("utf-8")
    sys.stdout.buffer.write(struct.pack(">I", len(reply)) + reply)
    sys.stdout.buffer.flush()
    """)

    mlir = "module { func.func @gpu_kernel() { return } }"

    assert {:ok, res} =
             BeaverMLIR.run_gpu_schedule(mlir, [name: "ok_run", target: :cuda],
               worker_executable: python,
               worker_args: [script, "ok"]
             )

    assert res.artifact == <<"MOCK_CUBIN_", 4>>
    assert res.profile["bytes_in"] > 0

    assert {:error, %{code: :worker_crashed, details: %{exit_status: 134}}} =
             BeaverMLIR.run_gpu_schedule(mlir, [name: "crash_run", target: :cuda],
               worker_executable: python,
               worker_args: [script, "crash"]
             )

    t0 = System.monotonic_time(:millisecond)

    assert {:error, %{code: :timeout}} =
             BeaverMLIR.run_gpu_schedule(mlir, [name: "hang_run", target: :cuda, timeout_ms: 150],
               worker_executable: python,
               worker_args: [script, "hang"]
             )

    elapsed = System.monotonic_time(:millisecond) - t0
    assert elapsed < 1_000
  end
end
