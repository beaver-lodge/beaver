defmodule BeaverMLIR.Worker do
  @moduledoc """
  Out-of-process isolated execution harness for L2b MLIR / Triton / CUDA native
  worker binaries (RFC 0001 Decision B).

  Executes each request in an isolated OS process with real `SIGKILL` timeout
  cancellation so native MLIR/LLVM/CUDA assertion crashes or deadlocks never
  bring down the BEAM VM.
  """

  @doc """
  Runs an external executable with `{:packet, 4}` framed stdin/stdout IPC under a
  strict OS timeout. On timeout, kills the OS process via `SIGKILL` and returns
  a structured `:timeout` diagnostic map.
  """
  @spec run_framed(Path.t(), [String.t()], binary(), pos_integer()) :: {:ok, binary()} | {:error, map()}
  def run_framed(executable, args, payload, timeout_ms)
      when is_binary(executable) and is_list(args) and is_binary(payload) and
             is_integer(timeout_ms) and timeout_ms > 0 do
    case resolve_executable(executable) do
      {:error, _} = err ->
        err

      {:ok, resolved} ->
        port =
          Port.open({:spawn_executable, resolved}, [
            :binary,
            :exit_status,
            :use_stdio,
            {:packet, 4},
            {:args, args}
          ])

        os_pid = port_os_pid(port)
        Port.command(port, payload)
        await_response(port, os_pid, timeout_ms)
    end
  end

  defp await_response(port, os_pid, timeout_ms) do
    receive do
      {^port, {:data, response}} ->
        safe_close(port)
        {:ok, response}

      {^port, {:exit_status, status}} ->
        {:error,
         %{
           code: :worker_crashed,
           stage: :beaver_mlir,
           message: "beaver_mlir worker exited unexpectedly with status #{status}",
           details: %{exit_status: status}
         }}
    after
      timeout_ms ->
        kill_port(port, os_pid)

        {:error,
         %{
           code: :timeout,
           stage: :beaver_mlir,
           message: "beaver_mlir worker timed out after #{timeout_ms} ms and was terminated",
           details: %{timeout_ms: timeout_ms, os_pid: os_pid}
         }}
    end
  end

  defp resolve_executable(path) do
    cond do
      File.exists?(path) ->
        {:ok, path}

      found = System.find_executable(path) ->
        {:ok, found}

      true ->
        {:error,
         %{
           code: :worker_not_found,
           stage: :beaver_mlir,
           message: "beaver_mlir worker executable not found: #{path}"
         }}
    end
  end

  defp port_os_pid(port) do
    case Port.info(port, :os_pid) do
      {:os_pid, pid} -> pid
      _ -> nil
    end
  end

  defp kill_port(port, os_pid) do
    safe_close(port)

    if is_integer(os_pid) and match?({:unix, _}, :os.type()) do
      if kill_bin = System.find_executable("kill") do
        _ = System.cmd(kill_bin, ["-9", Integer.to_string(os_pid)], stderr_to_stdout: true)
      end
    end

    drain_port(port)
  end

  defp safe_close(port) do
    if Port.info(port) != nil do
      Port.close(port)
    end
  rescue
    ArgumentError -> :ok
  end

  defp drain_port(port) do
    receive do
      {^port, _} -> drain_port(port)
    after
      0 -> :ok
    end
  end
end
