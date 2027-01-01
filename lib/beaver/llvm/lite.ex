defmodule Beaver.LLVM.Lite do
  @moduledoc """
  Beaver 2.0 L2a lightweight CPU LLVM backend (`dlopen(libLLVM 18..24)`).

  Compiles textual LLVM IR (`.ll`) to PIC object files or assembly in an isolated
  out-of-process worker (`Beaver.Build.Worker`) with zero compile-time LLVM
  headers, zero CMake, and zero locked prebuilt `llvm/eudsl` rpath coupling.

  Library resolution follows RFC 0001 Decision C:
  1. Explicit `:lib_path` option (fail-fast if invalid).
  2. `BEAVER_LLVM_LIB` environment variable (fail-fast if invalid; never silently falls back).
  3. `LLVM_PREFIX` environment variable (`$LLVM_PREFIX/lib/libLLVM.{so,dylib}`).
  4. Standard system `libLLVM` 18..24 search paths.
  """

  alias Beaver.Build.{Diagnostic, Worker}

  @op_ping 1
  @op_info 2
  @op_verify 3
  @op_compile 4
  @op_compile_batch 5
  @op_fault 9

  @type worker_option() ::
          {:lib_path, Path.t() | nil}
          | {:env, [{String.t(), String.t() | false}]}
          | {:executable, Path.t()}
          | {:allow_fault_injection, boolean()}
          | {:name, GenServer.name()}

  @doc "Starts an isolated out-of-proc `beaver-llvm-lite` worker."
  @spec start_link([worker_option()]) :: GenServer.on_start()
  def start_link(opts \\ []) when is_list(opts) do
    executable = Keyword.get_lazy(opts, :executable, &ensure_binary!/0)
    lib_path = Keyword.get(opts, :lib_path)
    args = if lib_path && lib_path != "", do: ["--worker", "--lib", lib_path], else: ["--worker"]

    base_env = Keyword.get(opts, :env, []) |> maybe_put_priv_fallback_env()

    env =
      if Keyword.get(opts, :allow_fault_injection, false) do
        [{"BEAVER_WORKER_ALLOW_FAULT_INJECTION", "1"} | base_env]
      else
        base_env
      end

    worker_opts =
      [executable: executable, args: args, env: env, lazy: true] ++
        Keyword.take(opts, [:name])

    Worker.start_link(worker_opts)
  end

  @doc "Stops a running `Beaver.LLVM.Lite` worker."
  @spec stop(GenServer.server()) :: :ok
  def stop(worker), do: Worker.stop(worker)

  @doc "Returns worker lifecycle counters and OS PID."
  @spec stats(GenServer.server()) :: map()
  def stats(worker), do: Worker.stats(worker)

  @doc "Liveness check against the resident worker."
  @spec ping(GenServer.server(), keyword()) :: :ok | {:error, Diagnostic.t()}
  def ping(worker, opts \\ []) do
    case call_json(worker, <<@op_ping>>, opts) do
      {:ok, %{"pong" => true}} -> :ok
      {:error, _} = err -> err
    end
  end

  @doc "Queries host target triple, CPU, features, and loaded `libLLVM` version/path."
  @spec host_target(GenServer.server(), keyword()) :: {:ok, map()} | {:error, Diagnostic.t()}
  def host_target(worker, opts \\ []) do
    case call_json(worker, <<@op_info>>, opts) do
      {:ok, map} ->
        {:ok,
         %{
           triple: map["triple"],
           cpu: map["cpu"],
           features: map["features"],
           lib_path: map["lib_path"],
           llvm_version: {map["llvm_major"], map["llvm_minor"], map["llvm_patch"]}
         }}

      {:error, _} = err ->
        err
    end
  end

  @doc "Parses and verifies textual LLVM IR without emitting machine code."
  @spec verify_ir(GenServer.server(), binary(), keyword()) :: :ok | {:error, Diagnostic.t()}
  def verify_ir(worker, ll_text, opts \\ []) when is_binary(ll_text) do
    payload = <<@op_verify, encode_bytes(ll_text)::binary>>

    case call_json(worker, payload, opts) do
      {:ok, _} -> :ok
      {:error, _} = err -> err
    end
  end

  @doc """
  Compiles textual LLVM IR to an object file (or assembly) via the isolated worker.

  Options:
  - `:out_path` — destination file path (when omitted, reads bytes into memory and cleans temp file)
  - `:opt_level` — `0..3` (default `2`)
  - `:pic` — boolean (default `true`)
  - `:format` — `:object` (default) or `:assembly`
  - `:triple`, `:cpu`, `:features`, `:pass_pipeline` — optional string overrides
  - `:return_metrics` — boolean (default `false`); returns `{:ok, bytes, metrics}` when true
  - `:timeout` — worker request timeout in ms (default `30_000`)
  """
  @spec compile_object(GenServer.server(), binary(), keyword()) ::
          {:ok, binary()} | {:ok, binary(), map()} | {:error, Diagnostic.t()}
  def compile_object(worker, ll_text, opts \\ []) when is_binary(ll_text) and is_list(opts) do
    {out_path, cleanup?} = resolve_out_path(opts)
    payload = <<@op_compile, encode_compile_item(ll_text, out_path, opts)::binary>>

    try do
      case call_json(worker, payload, opts) do
        {:ok, map} ->
          bytes = File.read!(out_path)
          metrics = %{parse_ns: map["parse_ns"], opt_ns: map["opt_ns"], codegen_ns: map["codegen_ns"]}
          if Keyword.get(opts, :return_metrics, false), do: {:ok, bytes, metrics}, else: {:ok, bytes}

        {:error, _} = err ->
          err
      end
    after
      if cleanup?, do: File.rm(out_path)
    end
  end

  @doc """
  Compiles a list of `{ll_text, out_path}` or `{ll_text, out_path, unit_opts}`
  units in parallel using the worker's native LPT-scheduled pthread pool.
  """
  @spec compile_batch(GenServer.server(), [tuple()], keyword()) ::
          {:ok, [map()]} | {:error, Diagnostic.t()}
  def compile_batch(worker, jobs, opts \\ []) when is_list(jobs) and is_list(opts) do
    max_threads = Keyword.get(opts, :max_threads, Beaver.Parallel.default_concurrency(opts))
    default_opts = Keyword.drop(opts, [:max_threads, :timeout])

    encoded_jobs =
      jobs
      |> Enum.map(fn
        {ll_text, out_path} ->
          encode_compile_item(ll_text, out_path, default_opts)

        {ll_text, out_path, unit_opts} ->
          encode_compile_item(ll_text, out_path, Keyword.merge(default_opts, unit_opts))
      end)
      |> IO.iodata_to_binary()

    payload = <<@op_compile_batch, max_threads::16-big-unsigned, length(jobs)::32-big-unsigned, encoded_jobs::binary>>

    case call_json(worker, payload, opts) do
      {:ok, %{"results" => results}} ->
        normalized =
          Enum.map(results, fn r ->
            %{
              out_path: r["out_path"],
              parse_ns: r["parse_ns"],
              opt_ns: r["opt_ns"],
              codegen_ns: r["codegen_ns"]
            }
          end)

        {:ok, normalized}

      {:error, _} = err ->
        err
    end
  end

  @doc false
  @spec inject_fault(GenServer.server(), :abort | :hang, keyword()) :: {:error, Diagnostic.t()}
  def inject_fault(worker, mode, opts \\ []) when mode in [:abort, :hang] do
    code = if mode == :abort, do: 1, else: 2
    call_json(worker, <<@op_fault, code>>, opts)
  end

  @doc """
  Returns the path to the `beaver-llvm-lite` worker executable, compiling it on
  demand with the host C compiler (`cc`) when missing or stale.
  """
  @spec ensure_binary!(keyword()) :: Path.t()
  def ensure_binary!(opts \\ []) do
    src_dir = Keyword.get_lazy(opts, :source_dir, &source_dir/0)
    out_dir = Keyword.get_lazy(opts, :build_dir, &default_build_dir/0)
    bin_path = Path.join(out_dir, "beaver-llvm-lite")

    if needs_build?(src_dir, bin_path) do
      build_binary!(src_dir, out_dir, bin_path)
    end

    bin_path
  end

  @doc "Locates the `backends/llvm-lite` source directory."
  @spec source_dir() :: Path.t()
  def source_dir do
    candidates = [
      Path.expand("../../../backends/llvm-lite", __DIR__),
      Path.join(File.cwd!(), "backends/llvm-lite")
    ]

    Enum.find(candidates, &File.dir?/1) ||
      raise "could not locate backends/llvm-lite source directory"
  end

  defp default_build_dir do
    case System.get_env("BEAVER_LLVM_LITE_BUILD_DIR") do
      nil -> Path.join(source_dir(), "build")
      "" -> Path.join(source_dir(), "build")
      dir -> Path.expand(dir)
    end
  end

  defp needs_build?(src_dir, bin_path) do
    case File.stat(bin_path, time: :posix) do
      {:error, _} -> true
      {:ok, %{mtime: bin_mtime}} -> any_source_newer?(src_dir, bin_mtime)
    end
  end

  defp any_source_newer?(src_dir, bin_mtime) do
    sources = [
      Path.join(src_dir, "include/beaver_llvm_lite.h"),
      Path.join(src_dir, "src/beaver_llvm_lite.c"),
      Path.join(src_dir, "src/worker_main.c")
    ]

    Enum.any?(sources, fn path ->
      match?({:ok, %{mtime: mtime}} when mtime > bin_mtime, File.stat(path, time: :posix))
    end)
  end

  defp build_binary!(src_dir, out_dir, bin_path) do
    File.mkdir_p!(out_dir)
    cc = System.get_env("CC") || "cc"
    tmp_bin = "#{bin_path}.tmp.#{System.unique_integer([:positive])}"
    include_dir = Path.join(src_dir, "include")
    core_c = Path.join(src_dir, "src/beaver_llvm_lite.c")
    main_c = Path.join(src_dir, "src/worker_main.c")

    args = [
      "-std=c11",
      "-O2",
      "-Wall",
      "-Wextra",
      "-fPIC",
      "-I",
      include_dir,
      core_c,
      main_c,
      "-o",
      tmp_bin,
      "-ldl",
      "-lpthread"
    ]

    case System.cmd(cc, args, stderr_to_stdout: true) do
      {_, 0} ->
        File.rename!(tmp_bin, bin_path)
        :ok

      {output, status} ->
        File.rm(tmp_bin)
        raise "failed to compile beaver-llvm-lite with #{cc} (exit #{status}):\n#{output}"
    end
  end

  defp call_json(worker, payload, opts) do
    case Worker.request(worker, payload, Keyword.take(opts, [:timeout])) do
      {:ok, json_bin} -> decode_worker_json(json_bin)
      {:error, _} = err -> err
    end
  end

  defp decode_worker_json(json_bin) do
    case JSON.decode(json_bin) do
      {:ok, %{"ok" => true} = map} ->
        {:ok, map}

      {:ok, %{"ok" => false} = map} ->
        {:error, Diagnostic.from_json(map)}

      {:ok, other} ->
        {:error,
         %Diagnostic{
           code: :protocol_error,
           stage: :llvm_lite,
           message: "unexpected worker response: #{inspect(other)}"
         }}

      {:error, reason} ->
        {:error,
         %Diagnostic{
           code: :protocol_error,
           stage: :llvm_lite,
           message: "invalid JSON from worker: #{inspect(reason)}"
         }}
    end
  end

  defp encode_compile_item(ll_text, out_path, opts) do
    opt_level = Keyword.get(opts, :opt_level, 2)
    pic = if Keyword.get(opts, :pic, true), do: 1, else: 0
    format = if Keyword.get(opts, :format, :object) == :assembly, do: 1, else: 0
    triple = to_string(Keyword.get(opts, :triple, ""))
    cpu = to_string(Keyword.get(opts, :cpu, ""))
    features = to_string(Keyword.get(opts, :features, ""))
    pipeline = to_string(Keyword.get(opts, :pass_pipeline, ""))

    <<
      opt_level::8,
      pic::8,
      format::8,
      encode_bytes(out_path)::binary,
      encode_bytes(triple)::binary,
      encode_bytes(cpu)::binary,
      encode_bytes(features)::binary,
      encode_bytes(pipeline)::binary,
      encode_bytes(ll_text)::binary
    >>
  end

  defp encode_bytes(bin) when is_binary(bin) do
    <<byte_size(bin)::32-big-unsigned, bin::binary>>
  end

  defp maybe_put_priv_fallback_env(env) do
    if List.keymember?(env, "BEAVER_LLVM_FALLBACK_LIB", 0) do
      env
    else
      case priv_libllvm_path() do
        nil -> env
        path -> [{"BEAVER_LLVM_FALLBACK_LIB", path} | env]
      end
    end
  end

  defp priv_libllvm_path do
    case :code.priv_dir(:beaver) do
      dir when is_list(dir) ->
        lib_name = if match?({:unix, :darwin}, :os.type()), do: "libLLVM.dylib", else: "libLLVM.so"
        candidate = Path.join([List.to_string(dir), "lib", lib_name])
        if File.regular?(candidate), do: candidate, else: nil

      _ ->
        nil
    end
  end

  defp resolve_out_path(opts) do
    case Keyword.get(opts, :out_path) do
      nil ->
        ext = if Keyword.get(opts, :format, :object) == :assembly, do: ".s", else: ".o"
        name = "beaver_llvm_lite_#{System.unique_integer([:positive])}#{ext}"
        {Path.join(System.tmp_dir!(), name), true}

      path ->
        {Path.expand(path), false}
    end
  end
end
