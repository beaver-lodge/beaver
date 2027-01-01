defmodule BeaverMLIR do
  @moduledoc """
  Optional Beaver 2.0 L2b package (`:beaver_mlir`) for MLIR Transform, Triton,
  and CUDA GPU schedule lowering (RFC 0001 Phase 3).

  Implements coarse-grained `bvr_run_gpu_schedule(mlir_or_bvir, schedule_spec)`
  over either a pluggable runner callback or an isolated out-of-process worker
  (`BeaverMLIR.Worker`), with zero `Kinda`, zero `callback_bridge`, and zero raw
  `MlirContext` pointer sharing.
  """

  alias BeaverMLIR.{Schedule, Worker}

  @op_run_gpu_schedule 4
  @bvir_magic "BVIR1"

  @type input_format :: :bvir1 | :mlir_text

  @type run_result :: %{
          artifact: binary(),
          profile: map(),
          digest: String.t(),
          input_format: input_format(),
          schedule: Schedule.t()
        }

  @doc "Explicit marker confirming `:beaver_mlir` has zero legacy Kinda / CAPI callback dependencies."
  @spec has_legacy_capi_dependency?() :: false
  def has_legacy_capi_dependency?, do: false

  @doc """
  Coarse-grained L2b schedule execution entry point (`bvr_run_gpu_schedule`).

  Accepts:
  - `payload`: either a `BVIR1` binary (starting with `\"BVIR1\"`) or textual MLIR.
  - `schedule_or_attrs`: a `%BeaverMLIR.Schedule{}` struct, map, or keyword list.
  - `opts`:
    - `:runner` - optional 2-arity function `(request_map, schedule) -> {:ok, %{artifact: bin, profile: map}} | {:error, map}`
      for in-test or custom MLIR/Triton driver bindings.
    - `:worker_executable` - path to a `{:packet, 4}` framed `beaver-mlir-worker` executable
      (defaults to `BEAVER_MLIR_WORKER` env var).
    - `:worker_args` - list of CLI arguments passed to the worker (default `["--worker"]`).
    - `:timeout_ms` - override schedule timeout in milliseconds.
  """
  @spec run_gpu_schedule(binary(), Schedule.t() | keyword() | map(), keyword()) ::
          {:ok, run_result()} | {:error, map()}
  def run_gpu_schedule(payload, schedule_or_attrs, opts \\ [])
      when is_binary(payload) and is_list(opts) do
    with {:ok, input_format} <- classify_payload(payload),
         {:ok, schedule} <- coerce_schedule(schedule_or_attrs),
         {:ok, raw} <- dispatch_schedule(payload, input_format, schedule, opts) do
      digest = request_digest(payload, schedule)

      {:ok,
       %{
         artifact: Map.fetch!(raw, :artifact),
         profile: Map.get(raw, :profile, %{}),
         digest: digest,
         input_format: input_format,
         schedule: schedule
       }}
    end
  end

  @doc """
  Expands a keyword/map parameter grid into a deterministic list of validated
  `%BeaverMLIR.Schedule{}` candidates ready for `Beaver.Autotuner`.

  Supported grid dimensions:
  - `:tile_sizes` - list of tile lists, e.g. `[[16, 16], [32, 32], [64, 32]]`
  - `:num_warps` - list of warp counts, e.g. `[2, 4, 8]`
  - `:num_stages` - list of pipeline stages, e.g. `[2, 3]`
  - `:sm_arch` - single string or list of SM architectures
  """
  @spec expand_grid(keyword() | map(), keyword() | map()) :: {:ok, [Schedule.t()]} | {:error, map()}
  def expand_grid(base_attrs, grid_axes) when is_list(base_attrs),
    do: expand_grid(Map.new(base_attrs), grid_axes)

  def expand_grid(base_attrs, grid_axes) when is_list(grid_axes),
    do: expand_grid(base_attrs, Map.new(grid_axes))

  def expand_grid(base_attrs, grid_axes) when is_map(base_attrs) and is_map(grid_axes) do
    tile_choices = Map.get(grid_axes, :tile_sizes, [Map.get(base_attrs, :tile_sizes, [])])
    warp_choices = Map.get(grid_axes, :num_warps, [Map.get(base_attrs, :num_warps, 4)])
    stage_choices = Map.get(grid_axes, :num_stages, [Map.get(base_attrs, :num_stages, 2)])
    arch_choices = List.wrap(Map.get(grid_axes, :sm_arch, Map.get(base_attrs, :sm_arch, "sm_80")))
    base_name = Map.get(base_attrs, :name, "gpu_schedule")

    combos =
      for tiles <- tile_choices,
          warps <- warp_choices,
          stages <- stage_choices,
          arch <- arch_choices do
        %{
          tile_sizes: tiles,
          num_warps: warps,
          num_stages: stages,
          sm_arch: arch
        }
      end

    combos
    |> Enum.with_index()
    |> Enum.reduce_while({:ok, []}, fn {combo, idx}, {:ok, acc} ->
      attrs =
        base_attrs
        |> Map.merge(combo)
        |> Map.put(:name, "#{base_name}_#{idx}")

      case Schedule.new(attrs) do
        {:ok, sched} -> {:cont, {:ok, [sched | acc]}}
        {:error, _} = err -> {:halt, err}
      end
    end)
    |> case do
      {:ok, list} -> {:ok, Enum.reverse(list)}
      {:error, _} = err -> err
    end
  end

  @doc "Computes a deterministic SHA-256 digest over `(payload, schedule)`."
  @spec request_digest(binary(), Schedule.t()) :: String.t()
  def request_digest(payload, %Schedule{} = schedule) when is_binary(payload) do
    :crypto.hash(:sha256, [payload, "|", Schedule.digest(schedule)])
    |> Base.encode16(case: :lower)
  end

  @doc "Encodes a `bvr_run_gpu_schedule` request frame for `{:packet, 4}` worker IPC."
  @spec encode_worker_frame(binary(), input_format(), Schedule.t()) :: binary()
  def encode_worker_frame(payload, input_format, %Schedule{} = schedule) do
    format_tag = if input_format == :bvir1, do: 1, else: 2
    spec_json = Schedule.to_json(schedule)

    <<
      @op_run_gpu_schedule::8,
      format_tag::8,
      byte_size(spec_json)::32-big-unsigned,
      spec_json::binary,
      byte_size(payload)::32-big-unsigned,
      payload::binary
    >>
  end

  defp classify_payload(<<@bvir_magic, _rest::binary>>), do: {:ok, :bvir1}

  defp classify_payload(text) when is_binary(text) do
    if String.valid?(text) and String.trim(text) != "" do
      {:ok, :mlir_text}
    else
      {:error,
       %{
         code: :invalid_payload,
         stage: :beaver_mlir,
         message: "payload must be a valid BVIR1 binary or non-empty UTF-8 MLIR text"
       }}
    end
  end

  defp coerce_schedule(%Schedule{} = s), do: Schedule.validate(s)
  defp coerce_schedule(attrs) when is_list(attrs) or is_map(attrs), do: Schedule.new(attrs)

  defp coerce_schedule(other) do
    {:error,
     %{
       code: :invalid_schedule,
       stage: :beaver_mlir,
       message: "expected %BeaverMLIR.Schedule{}, map, or keyword list, got: #{inspect(other)}"
     }}
  end

  defp dispatch_schedule(payload, input_format, schedule, opts) do
    case Keyword.get(opts, :runner) do
      runner when is_function(runner, 2) ->
        run_with_callback(runner, payload, input_format, schedule)

      nil ->
        run_with_worker(payload, input_format, schedule, opts)

      other ->
        {:error,
         %{
           code: :invalid_runner,
           stage: :beaver_mlir,
           message: "expected :runner to be a 2-arity function, got: #{inspect(other)}"
         }}
    end
  end

  defp run_with_callback(runner, payload, input_format, schedule) do
    request = %{
      payload: payload,
      input_format: input_format,
      transform_mlir: Schedule.to_transform_mlir(schedule),
      schedule_json: Schedule.to_json(schedule)
    }

    case runner.(request, schedule) do
      {:ok, %{artifact: artifact} = res} when is_binary(artifact) ->
        {:ok, res}

      {:error, reason} when is_map(reason) ->
        {:error, reason}

      {:error, reason} ->
        {:error, %{code: :runner_error, stage: :beaver_mlir, message: inspect(reason)}}

      other ->
        {:error, %{code: :invalid_runner_response, stage: :beaver_mlir, message: inspect(other)}}
    end
  end

  defp run_with_worker(payload, input_format, schedule, opts) do
    worker_exe = Keyword.get(opts, :worker_executable) || System.get_env("BEAVER_MLIR_WORKER")

    if is_binary(worker_exe) and byte_size(worker_exe) > 0 do
      frame = encode_worker_frame(payload, input_format, schedule)
      args = Keyword.get(opts, :worker_args, ["--worker"])
      timeout_ms = Keyword.get(opts, :timeout_ms, schedule.timeout_ms)

      with {:ok, resp_bin} <- Worker.run_framed(worker_exe, args, frame, timeout_ms) do
        decode_worker_response(resp_bin)
      end
    else
      {:error,
       %{
         code: :worker_not_configured,
         stage: :beaver_mlir,
         message: "no MLIR/Triton worker configured; pass :runner, :worker_executable, or set BEAVER_MLIR_WORKER"
       }}
    end
  end

  defp decode_worker_response(resp_bin) do
    case JSON.decode(resp_bin) do
      {:ok, %{"ok" => true, "artifact_b64" => b64} = map} ->
        case Base.decode64(b64) do
          {:ok, artifact} ->
            {:ok, %{artifact: artifact, profile: Map.get(map, "profile", %{})}}

          :error ->
            {:error, %{code: :protocol_error, stage: :beaver_mlir, message: "invalid base64 artifact in worker reply"}}
        end

      {:ok, %{"ok" => false} = map} ->
        {:error,
         %{
           code: String.to_atom(Map.get(map, "code", "worker_error")),
           stage: :beaver_mlir,
           message: Map.get(map, "message", "beaver_mlir worker returned failure"),
           details: map
         }}

      {:ok, other} ->
        {:error, %{code: :protocol_error, stage: :beaver_mlir, message: inspect(other)}}

      {:error, reason} ->
        {:error, %{code: :protocol_error, stage: :beaver_mlir, message: inspect(reason)}}
    end
  end
end
