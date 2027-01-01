defmodule Beaver.Build.WorkerIsolationTest do
  use ExUnit.Case, async: true

  @moduletag :unix

  alias Beaver.Build.Diagnostic
  alias Beaver.LLVM.Lite

  @sample_ll """
  define i64 @beaver_isolated_ok() {
    ret i64 7
  }
  """

  defp os_pid_alive?(pid) when is_integer(pid) and pid > 0 do
    case :os.type() do
      {:win32, _} -> false
      _ -> match?({_, 0}, System.cmd("kill", ["-0", Integer.to_string(pid)], stderr_to_stdout: true))
    end
  end

  test "fault injection is forbidden unless explicitly enabled" do
    {:ok, worker} = Lite.start_link()
    on_exit(fn -> if Process.alive?(worker), do: Lite.stop(worker) end)

    assert {:error, %Diagnostic{code: :forbidden}} = Lite.inject_fault(worker, :abort)
    assert :ok = Lite.ping(worker)
  end

  @tag :llvm_lite
  test "survives 10 consecutive native crashes and SIGKILL timeouts and succeeds on the 11th job" do
    {:ok, worker} = Lite.start_link(allow_fault_injection: true)
    on_exit(fn -> if Process.alive?(worker), do: Lite.stop(worker) end)

    assert :ok = Lite.ping(worker)
    killed_pids = []

    # 5 real abort() crashes + 5 real infinite-loop SIGKILL timeouts (RFC 0001 Section 5)
    killed_pids =
      Enum.reduce(1..5, killed_pids, fn _idx, acc ->
        assert {:error, %Diagnostic{code: :worker_crashed, stage: :worker, recoverable: true, details: details}} =
                 Lite.inject_fault(worker, :abort)

        if is_integer(details[:os_pid]), do: [details[:os_pid] | acc], else: acc
      end)

    killed_pids =
      Enum.reduce(1..5, killed_pids, fn _idx, acc ->
        t0 = System.monotonic_time(:millisecond)

        assert {:error, %Diagnostic{code: :timeout, stage: :worker, recoverable: true, details: details}} =
                 Lite.inject_fault(worker, :hang, timeout: 120)

        elapsed = System.monotonic_time(:millisecond) - t0
        # Must return within 200 ms of the 120 ms timeout deadline (RFC 0001 Section 5).
        assert elapsed < 320, "expected timeout recovery within < 320 ms, got #{elapsed} ms"

        if is_integer(details[:os_pid]), do: [details[:os_pid] | acc], else: acc
      end)

    # Confirm none of the crashed/killed OS child processes remain alive.
    Process.sleep(20)

    for pid <- killed_pids do
      refute os_pid_alive?(pid), "expected terminated worker OS PID #{pid} to be dead"
    end

    stats = Lite.stats(worker)
    assert stats.crashes == 5
    assert stats.timeouts == 5

    # 11th healthy job must seamlessly respawn and succeed on the exact same worker.
    assert {:ok, bytes} = Lite.compile_object(worker, @sample_ll, opt_level: 1)
    assert byte_size(bytes) > 64
  end
end
