defmodule Beaver.Core do
  @moduledoc """
  Beaver 2.0 L1 client over the MoonBit `beaver-core` out-of-process worker
  (`core/cmd/beaver_core`, RFC 0001 Phase 2).

  Provides zero-MLIR, zero-LLVM verification, CFG/Dominator/Liveness/Constant/Safepoint
  analysis, constant folding + DCE optimization, Single Source of Truth ABI
  fingerprinting (FNV-1a 64-bit), and direct `.ll` / MLIR text emission over
  `BVIR1` and `{:packet, 4}` framed IPC.
  """

  alias Beaver.Build.{Diagnostic, Worker}
  alias Beaver.Core.BVIR
  alias Beaver.LLVM.Lite

  @op_ping 1
  @op_verify_and_analyze 2
  @op_transform 3
  @op_emit_llvm_ir 4
  @op_emit_mlir_text 5
  @op_abi_struct 6

  @analysis_all 31

  @doc "Starts an isolated MoonBit `beaver-core` resident worker."
  @spec start_link(keyword()) :: GenServer.on_start()
  def start_link(opts \\ []) when is_list(opts) do
    executable = Keyword.get_lazy(opts, :executable, &ensure_binary!/0)
    worker_opts = [executable: executable, args: ["--worker"], lazy: true] ++ Keyword.take(opts, [:name])
    Worker.start_link(worker_opts)
  end

  @doc "Stops a running `Beaver.Core` worker."
  @spec stop(GenServer.server()) :: :ok
  def stop(worker), do: Worker.stop(worker)

  @doc "Liveness check returning `{:ok, version_string}`."
  @spec ping(GenServer.server(), keyword()) :: {:ok, String.t()} | {:error, Diagnostic.t()}
  def ping(worker, opts \\ []) do
    case call_json(worker, <<@op_ping>>, opts) do
      {:ok, %{"pong" => true, "version" => version}} -> {:ok, version}
      {:error, _} = err -> err
    end
  end

  @doc """
  Verifies a `BVIR1` binary (or Elixir module map) and runs requested zero-MLIR analyses.

  `analyses_mask` bitmask (default `31` = all):
  - `1` = CFG/RPO
  - `2` = Dominators (`idom`)
  - `4` = Liveness (`live_in` / `live_out`)
  - `8` = Constants
  - `16` = Safepoints (`frame_size` + `sites`)
  """
  @spec verify_and_analyze(GenServer.server(), binary() | map(), keyword()) ::
          {:ok, map()} | {:error, Diagnostic.t()}
  def verify_and_analyze(worker, bvir_or_mod, opts \\ []) do
    bvir = ensure_bvir(bvir_or_mod)
    mask = Keyword.get(opts, :analyses_mask, @analysis_all)
    call_json(worker, <<@op_verify_and_analyze, mask::32-big-unsigned, bvir::binary>>, opts)
  end

  @doc "Runs MoonBit constant folding and DCE, returning transformed `BVIR1` bytes and pass metrics."
  @spec transform(GenServer.server(), binary() | map(), keyword()) ::
          {:ok, map()} | {:error, Diagnostic.t()}
  def transform(worker, bvir_or_mod, opts \\ []) do
    bvir = ensure_bvir(bvir_or_mod)

    case call_json(worker, <<@op_transform, 0::32-big-unsigned, bvir::binary>>, opts) do
      {:ok, %{"bvir_hex" => hex} = map} ->
        {:ok, out_bvir} = Base.decode16(hex, case: :lower)

        {:ok,
         %{
           bvir: out_bvir,
           folded_ops: map["folded_ops"],
           removed_dead_ops: map["removed_dead_ops"]
         }}

      {:error, _} = err ->
        err
    end
  end

  @doc "Verifies, optionally optimizes, and emits textual LLVM IR (`.ll`) directly from `BVIR1`."
  @spec emit_llvm_ir(GenServer.server(), binary() | map(), keyword()) ::
          {:ok, map()} | {:error, Diagnostic.t()}
  def emit_llvm_ir(worker, bvir_or_mod, opts \\ []) do
    bvir = ensure_bvir(bvir_or_mod)
    opt_flag = if Keyword.get(opts, :optimize, true), do: 1, else: 0

    case call_json(worker, <<@op_emit_llvm_ir, opt_flag::8, bvir::binary>>, opts) do
      {:ok, map} ->
        {:ok,
         %{
           llvm_ir: map["llvm_ir"],
           folded_ops: map["folded_ops"],
           removed_dead_ops: map["removed_dead_ops"],
           functions: map["functions"]
         }}

      {:error, _} = err ->
        err
    end
  end

  @doc "Verifies, optionally optimizes, and emits textual MLIR for optional L2b `beaver-mlir` interop."
  @spec emit_mlir_text(GenServer.server(), binary() | map(), keyword()) ::
          {:ok, String.t()} | {:error, Diagnostic.t()}
  def emit_mlir_text(worker, bvir_or_mod, opts \\ []) do
    bvir = ensure_bvir(bvir_or_mod)
    opt_flag = if Keyword.get(opts, :optimize, true), do: 1, else: 0

    case call_json(worker, <<@op_emit_mlir_text, opt_flag::8, bvir::binary>>, opts) do
      {:ok, %{"mlir_text" => text}} -> {:ok, text}
      {:error, _} = err -> err
    end
  end

  @doc """
  Computes Single Source of Truth `StructLayout` offsets, alignment, 64-bit FNV-1a
  fingerprint, and multi-target codegen (LLVM, C11, Elixir, JS/WASM) in MoonBit.
  """
  @spec abi_struct(GenServer.server(), String.t(), [{atom() | String.t(), atom()}], keyword()) ::
          {:ok, map()} | {:error, Diagnostic.t()}
  def abi_struct(worker, name, fields, opts \\ []) when is_binary(name) and is_list(fields) do
    packed = if Keyword.get(opts, :packed, false), do: 1, else: 0

    encoded_fields =
      fields
      |> Enum.map(fn {fname, ty} ->
        fstr = to_string(fname)
        <<byte_size(fstr)::32-big-unsigned, fstr::binary, BVIR.type_tag(ty)::8>>
      end)
      |> IO.iodata_to_binary()

    payload =
      <<
        @op_abi_struct,
        packed::8,
        byte_size(name)::32-big-unsigned,
        name::binary,
        length(fields)::32-big-unsigned,
        encoded_fields::binary
      >>

    call_json(worker, payload, opts)
  end

  @doc """
  Full zero-MLIR Beaver 2.0 pipeline: `BVIR1` → MoonBit `beaver-core` (verify + optimize + `.ll`)
  → `Beaver.LLVM.Lite` (`dlopen(libLLVM 18..24)` → PIC `.o`).
  """
  @spec compile_to_object(GenServer.server(), GenServer.server(), binary() | map(), keyword()) ::
          {:ok, binary(), map()} | {:error, Diagnostic.t()}
  def compile_to_object(core_worker, llvm_worker, bvir_or_mod, opts \\ []) do
    t0 = System.monotonic_time(:nanosecond)

    with {:ok, emitted} <- emit_llvm_ir(core_worker, bvir_or_mod, Keyword.take(opts, [:optimize, :timeout])),
         t1 = System.monotonic_time(:nanosecond),
         {:ok, obj_bytes, llvm_metrics} <-
           Lite.compile_object(llvm_worker, emitted.llvm_ir, Keyword.put(opts, :return_metrics, true)) do
      metrics =
        Map.merge(llvm_metrics, %{
          core_ns: t1 - t0,
          folded_ops: emitted.folded_ops,
          removed_dead_ops: emitted.removed_dead_ops,
          functions: emitted.functions
        })

      {:ok, obj_bytes, metrics}
    end
  end

  @doc "Returns the path to the native MoonBit `beaver_core.exe` binary, building it via `moon` if needed."
  @spec ensure_binary!(keyword()) :: Path.t()
  def ensure_binary!(opts \\ []) do
    core_dir = Keyword.get_lazy(opts, :core_dir, &core_dir/0)
    bin_path = Path.join(core_dir, "_build/native/release/build/cmd/beaver_core/beaver_core.exe")

    if not File.exists?(bin_path) do
      build_binary!(core_dir, bin_path)
    end

    bin_path
  end

  @doc "Locates the MoonBit `core/` workspace directory."
  @spec core_dir() :: Path.t()
  def core_dir do
    candidates = [
      Path.expand("../../core", __DIR__),
      Path.join(File.cwd!(), "core")
    ]

    Enum.find(candidates, &File.dir?/1) || raise "could not locate core/ MoonBit workspace"
  end

  defp build_binary!(core_dir, bin_path) do
    moon = find_moon!()

    case System.cmd(moon, ["build", "--target", "native", "--release", "cmd/beaver_core"],
           cd: core_dir,
           stderr_to_stdout: true
         ) do
      {_, 0} ->
        unless File.exists?(bin_path), do: raise("moon build succeeded but #{bin_path} is missing")
        :ok

      {output, status} ->
        raise "failed to build MoonBit beaver-core (exit #{status}):\n#{output}"
    end
  end

  defp find_moon! do
    fallback = Path.expand("~/.moon/bin/moon")

    cond do
      exe = System.find_executable("moon") -> exe
      File.exists?(fallback) -> fallback
      true -> raise "MoonBit `moon` executable not found in PATH or ~/.moon/bin/moon"
    end
  end

  defp ensure_bvir(bin) when is_binary(bin), do: bin
  defp ensure_bvir(mod) when is_map(mod), do: BVIR.encode(mod)

  defp call_json(worker, payload, opts) do
    case Worker.request(worker, payload, Keyword.take(opts, [:timeout])) do
      {:ok, json_bin} -> decode_json(json_bin)
      {:error, _} = err -> err
    end
  end

  defp decode_json(json_bin) do
    case JSON.decode(json_bin) do
      {:ok, %{"ok" => true} = map} -> {:ok, map}
      {:ok, %{"ok" => false} = map} -> {:error, Diagnostic.from_json(map)}
      {:ok, other} -> {:error, %Diagnostic{code: :protocol_error, stage: :core, message: inspect(other)}}
      {:error, reason} -> {:error, %Diagnostic{code: :protocol_error, stage: :core, message: inspect(reason)}}
    end
  end
end
