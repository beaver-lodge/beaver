defmodule Beaver.Build.Worker do
  @moduledoc """
  Supervised out-of-process native worker over Erlang `Port` (`{:packet, 4}`).

  Isolates native backend assertions, segfaults, OOM kills, and runaway passes
  in a separate OS process so the host BEAM VM never crashes (`erl_crash.dump`)
  and timeouts perform real OS `SIGKILL` cancellation rather than leaking native
  threads (see RFC 0001).

  After a crash or timeout the worker automatically respawns a clean OS child on
  the next request and returns a structured `{:error, %Beaver.Build.Diagnostic{}}`.
  """

  use GenServer
  alias Beaver.Build.Diagnostic

  @default_timeout_ms 30_000

  defstruct [
    :executable,
    :args,
    :env,
    :port,
    :os_pid,
    requests: 0,
    crashes: 0,
    timeouts: 0,
    spawns: 0
  ]

  @type option() ::
          {:executable, Path.t()}
          | {:args, [String.t()]}
          | {:env, [{String.t(), String.t() | false}]}
          | {:lazy, boolean()}
          | {:name, GenServer.name()}

  @doc "Starts a managed out-of-proc worker."
  @spec start_link([option()]) :: GenServer.on_start()
  def start_link(opts) when is_list(opts) do
    {name, opts} = Keyword.pop(opts, :name)
    gen_opts = if name, do: [name: name], else: []
    GenServer.start_link(__MODULE__, opts, gen_opts)
  end

  @doc "Stops the worker and terminates any running OS child."
  @spec stop(GenServer.server()) :: :ok
  def stop(server), do: GenServer.stop(server, :normal)

  @doc "Returns worker lifecycle counters and current OS PID (or `nil`)."
  @spec stats(GenServer.server()) :: map()
  def stats(server), do: GenServer.call(server, :stats)

  @doc """
  Sends a binary request frame to the worker and awaits a single response frame.

  Options:
  - `:timeout` — request timeout in milliseconds (default: `30_000`). When
    exceeded, the OS child process is terminated via `SIGKILL` and the call
    returns `{:error, %Beaver.Build.Diagnostic{code: :timeout}}`.
  """
  @spec request(GenServer.server(), binary(), keyword()) ::
          {:ok, binary()} | {:error, Diagnostic.t()}
  def request(server, payload, opts \\ []) when is_binary(payload) and is_list(opts) do
    timeout = Keyword.get(opts, :timeout, @default_timeout_ms)

    unless is_integer(timeout) and timeout > 0 do
      raise ArgumentError, ":timeout must be a positive integer (ms), got: #{inspect(timeout)}"
    end

    # Allow generous GenServer call margin above the worker-side kill deadline.
    GenServer.call(server, {:request, payload, timeout}, timeout + 5_000)
  end

  @impl true
  def init(opts) do
    executable = Keyword.fetch!(opts, :executable) |> to_string()
    args = opts |> Keyword.get(:args, []) |> Enum.map(&to_string/1)
    env = opts |> Keyword.get(:env, []) |> normalize_env()
    lazy? = Keyword.get(opts, :lazy, true)

    state = %__MODULE__{
      executable: executable,
      args: args,
      env: env
    }

    if lazy? do
      {:ok, state}
    else
      case spawn_port(state) do
        {:ok, next} -> {:ok, next}
        {:error, _diag} -> {:ok, state}
      end
    end
  end

  @impl true
  def handle_call(:stats, _from, state) do
    info = %{
      os_pid: state.os_pid,
      requests: state.requests,
      crashes: state.crashes,
      timeouts: state.timeouts,
      spawns: state.spawns
    }

    {:reply, info, state}
  end

  def handle_call({:request, payload, timeout}, _from, state) do
    case ensure_port(state) do
      {:error, diag} ->
        {:reply, {:error, diag}, state}

      {:ok, active} ->
        next = %{active | requests: active.requests + 1}
        {reply, final_state} = execute_frame(next, payload, timeout)
        {:reply, reply, final_state}
    end
  end

  @impl true
  def handle_info({port, {:exit_status, _status}}, %{port: port} = state) do
    {:noreply, %{state | port: nil, os_pid: nil, crashes: state.crashes + 1}}
  end

  def handle_info({:EXIT, port, _reason}, %{port: port} = state) do
    {:noreply, %{state | port: nil, os_pid: nil}}
  end

  def handle_info(_msg, state), do: {:noreply, state}

  @impl true
  def terminate(_reason, state) do
    kill_port(state.port, state.os_pid)
    :ok
  end

  defp ensure_port(%{port: port} = state) when is_port(port) do
    if Port.info(port) != nil do
      {:ok, state}
    else
      spawn_port(%{state | port: nil, os_pid: nil})
    end
  end

  defp ensure_port(state), do: spawn_port(state)

  defp spawn_port(state) do
    if File.exists?(state.executable) do
      port_opts = [
        :binary,
        {:packet, 4},
        :exit_status,
        :use_stdio,
        {:args, state.args},
        {:env, state.env}
      ]

      port = Port.open({:spawn_executable, state.executable}, port_opts)
      os_pid = extract_os_pid(port)
      {:ok, %{state | port: port, os_pid: os_pid, spawns: state.spawns + 1}}
    else
      diag = %Diagnostic{
        code: :worker_spawn_failed,
        stage: :worker,
        message: "worker executable not found: #{state.executable}",
        details: %{executable: state.executable},
        recoverable: false
      }

      {:error, diag}
    end
  rescue
    error ->
      diag = %Diagnostic{
        code: :worker_spawn_failed,
        stage: :worker,
        message: "failed to spawn worker #{state.executable}: #{Exception.message(error)}",
        details: %{executable: state.executable},
        recoverable: true
      }

      {:error, diag}
  end

  defp execute_frame(%{port: port, os_pid: os_pid} = state, payload, timeout) do
    Port.command(port, payload)

    receive do
      {^port, {:data, response}} ->
        {{:ok, response}, state}

      {^port, {:exit_status, status}} ->
        diag = %Diagnostic{
          code: :worker_crashed,
          stage: :worker,
          message: "native worker exited unexpectedly with status #{status}",
          details: %{exit_status: status, os_pid: os_pid},
          recoverable: true
        }

        {{:error, diag}, %{state | port: nil, os_pid: nil, crashes: state.crashes + 1}}
    after
      timeout ->
        kill_port(port, os_pid)
        drain_port_messages(port)

        diag = %Diagnostic{
          code: :timeout,
          stage: :worker,
          message: "native worker timed out after #{timeout} ms and was terminated (SIGKILL)",
          details: %{timeout_ms: timeout, os_pid: os_pid},
          recoverable: true
        }

        {{:error, diag}, %{state | port: nil, os_pid: nil, timeouts: state.timeouts + 1}}
    end
  end

  defp extract_os_pid(port) do
    case Port.info(port, :os_pid) do
      {:os_pid, pid} -> pid
      _ -> nil
    end
  end

  defp kill_port(port, os_pid) do
    if is_integer(os_pid) and os_pid > 0 do
      kill_os_pid(os_pid)
    end

    if is_port(port) and Port.info(port) != nil do
      try do
        Port.close(port)
      catch
        :error, :badarg -> :ok
      end
    end
  end

  defp kill_os_pid(os_pid) do
    case :os.type() do
      {:win32, _} ->
        System.cmd("taskkill", ["/F", "/PID", Integer.to_string(os_pid)], stderr_to_stdout: true)

      _ ->
        System.cmd("kill", ["-9", Integer.to_string(os_pid)], stderr_to_stdout: true)
    end
  rescue
    _ -> :ok
  end

  defp drain_port_messages(port) do
    receive do
      {^port, _} -> drain_port_messages(port)
    after
      0 -> :ok
    end
  end

  defp normalize_env(env) do
    Enum.map(env, fn
      {k, false} -> {String.to_charlist(to_string(k)), false}
      {k, v} -> {String.to_charlist(to_string(k)), String.to_charlist(to_string(v))}
    end)
  end
end
