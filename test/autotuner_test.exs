defmodule Beaver.AutotunerTest do
  use ExUnit.Case, async: false

  import Beaver.Core.DSL
  import ExUnit.CaptureLog

  alias Beaver.Autotuner
  alias Beaver.Build.Diagnostic

  @tag :smoke
  test "evaluates candidates concurrently, ranks deterministically, and hits ArtifactCache on repeat runs" do
    cache_dir = Path.join(System.tmp_dir!(), "beaver_autotuner_cache_#{System.unique_integer([:positive])}")
    on_exit(fn -> File.rm_rf(cache_dir) end)

    counter = :atomics.new(1, [])

    candidates = [
      %{tile: 16, warps: 2},
      %{tile: 32, warps: 4},
      %{tile: 64, warps: 4},
      %{tile: 128, warps: 8}
    ]

    evaluator = fn %{tile: t, warps: w} ->
      :atomics.add(counter, 1, 1)
      # Prefer tile=64, warps=4 (lowest latency = 12.0 us)
      score = abs(t - 64) + w * 3.0
      {:ok, score, %{throughput_gflops: 1000.0 / max(score, 1.0)}}
    end

    report1 =
      Autotuner.tune(candidates, evaluator,
        max_concurrency: 2,
        cache_dir: cache_dir,
        cache_key: "matmul_v1"
      )

    assert report1.summary.total == 4
    assert report1.summary.ok == 4
    assert report1.summary.cache_hits == 0
    assert report1.best.config == %{tile: 64, warps: 4}
    assert report1.best.score == 12.0
    assert :atomics.get(counter, 1) == 4

    # Second run must serve every candidate from ArtifactCache with 0 evaluator invocations.
    report2 =
      Autotuner.tune(candidates, evaluator,
        max_concurrency: 2,
        cache_dir: cache_dir,
        cache_key: "matmul_v1"
      )

    assert report2.summary.cache_hits == 4
    assert report2.best.config == %{tile: 64, warps: 4}
    assert report2.best.cached? == true
    assert :atomics.get(counter, 1) == 4

    # JSON serialization stays valid and deterministic
    json = Autotuner.format_report(report2)
    assert {:ok, decoded} = JSON.decode(json)
    assert decoded["summary"]["cache_hits"] == 4
    assert decoded["best"]["config"]["tile"] == 64
  end

  @tag :smoke
  test "isolates crashes, error returns, and per-candidate timeout circuit breakers" do
    candidates = [
      %{id: :fast_good, mode: :ok, score: 5.0},
      %{id: :slow_hang, mode: :hang},
      %{id: :raises, mode: :raise},
      %{id: :exits, mode: :exit},
      %{id: :returns_error, mode: :error},
      %{id: :better_good, mode: :ok, score: 2.5}
    ]

    evaluator = fn
      %{mode: :ok, score: s} -> {:ok, s, %{ok: true}}
      %{mode: :hang} -> Process.sleep(10_000)
      %{mode: :raise} -> raise "simulated kernel compile exception"
      %{mode: :exit} -> exit(:simulated_worker_abort)
      %{mode: :error} -> {:error, %Diagnostic{code: :invalid_schedule, stage: :beaver_mlir, message: "bad tile"}}
    end

    t0 = System.monotonic_time(:millisecond)

    {report, _log} =
      with_log(fn ->
        Autotuner.tune(candidates, evaluator, max_concurrency: 4, timeout_ms: 500)
      end)

    elapsed = System.monotonic_time(:millisecond) - t0

    assert elapsed < 3_000
    assert report.summary.total == 6
    assert report.summary.ok == 2
    assert report.summary.timeouts == 1
    assert report.summary.failures == 3
    assert report.best.config.id == :better_good
    assert report.best.score == 2.5

    timeout_entry = Enum.find(report.results, &(&1.config.id == :slow_hang))
    assert timeout_entry.status == :timeout
    assert timeout_entry.error.code == :timeout

    crash_entry = Enum.find(report.results, &(&1.config.id == :exits))
    assert crash_entry.status == :error
    assert crash_entry.error.code == :candidate_crashed
  end

  @tag :unix
  @tag :moon
  @tag :llvm_lite
  test "autotunes a real zero-MLIR DSL module across LLVM-Lite optimization levels with caching" do
    cache_dir = Path.join(System.tmp_dir!(), "beaver_llvm_tune_#{System.unique_integer([:positive])}")
    on_exit(fn -> File.rm_rf(cache_dir) end)

    mod =
      bvir_module "autotune_kernel" do
        bvir_fn "poly", [x: :i64], :i64 do
          c2 = const_int(2) >>> :i64
          c3 = const_int(3) >>> :i64
          c5 = const_int(5) >>> :i64
          t0 = add(c2, c3) >>> :i64
          t1 = mul(x, t0) >>> :i64
          t2 = add(t1, c5) >>> :i64
          ret(t2)
        end
      end

    configs = [
      %{opt_level: 0, core_optimize: false},
      %{opt_level: 1, core_optimize: true},
      %{opt_level: 2, core_optimize: true},
      %{opt_level: 3, core_optimize: true}
    ]

    assert {:ok, report1} =
             Autotuner.tune_llvm_lite(mod, configs,
               score_by: :code_size,
               max_concurrency: 2,
               cache_dir: cache_dir
             )

    assert report1.summary.total == 4
    assert report1.summary.ok == 4
    assert report1.summary.failures == 0
    assert report1.best.score > 0

    assert {:ok, report2} =
             Autotuner.tune_llvm_lite(mod, configs,
               score_by: :code_size,
               max_concurrency: 2,
               cache_dir: cache_dir
             )

    assert report2.summary.cache_hits == 4
    assert report2.best.config == report1.best.config
  end
end
