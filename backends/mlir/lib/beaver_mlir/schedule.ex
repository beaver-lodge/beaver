defmodule BeaverMLIR.Schedule do
  @moduledoc """
  Immutable GPU / MLIR Transform / Triton schedule specification for the optional
  Beaver 2.0 L2b (`beaver_mlir`) backend (RFC 0001 Decision B & D).
  """

  @supported_targets [:transform, :triton, :cuda]

  @enforce_keys [:name, :target]
  defstruct [
    :name,
    :target,
    sequence: "__transform_main",
    tile_sizes: [],
    num_warps: 4,
    num_stages: 2,
    sm_arch: "sm_80",
    timeout_ms: 15_000,
    extra: %{}
  ]

  @type target :: :transform | :triton | :cuda

  @type t :: %__MODULE__{
          name: String.t(),
          target: target(),
          sequence: String.t(),
          tile_sizes: [pos_integer()],
          num_warps: pos_integer(),
          num_stages: pos_integer(),
          sm_arch: String.t(),
          timeout_ms: pos_integer(),
          extra: map()
        }

  @doc "Builds and validates a `%BeaverMLIR.Schedule{}` from a keyword list or map."
  @spec new(keyword() | map()) :: {:ok, t()} | {:error, map()}
  def new(attrs) when is_list(attrs), do: attrs |> Map.new() |> new()

  def new(attrs) when is_map(attrs) do
    schedule = %__MODULE__{
      name: fetch_attr(attrs, :name, "default_schedule"),
      target: attrs |> fetch_attr(:target, :transform) |> normalize_target(),
      sequence: fetch_attr(attrs, :sequence, "__transform_main"),
      tile_sizes: fetch_attr(attrs, :tile_sizes, []),
      num_warps: fetch_attr(attrs, :num_warps, 4),
      num_stages: fetch_attr(attrs, :num_stages, 2),
      sm_arch: fetch_attr(attrs, :sm_arch, "sm_80"),
      timeout_ms: fetch_attr(attrs, :timeout_ms, 15_000),
      extra: fetch_attr(attrs, :extra, %{})
    }

    validate(schedule)
  end

  @doc "Validates a `%BeaverMLIR.Schedule{}`."
  @spec validate(t()) :: {:ok, t()} | {:error, map()}
  def validate(%__MODULE__{} = s) do
    validators = [
      fn -> check_non_empty_string(s.name, ":name") end,
      fn -> check_target(s.target) end,
      fn -> check_non_empty_string(s.sequence, ":sequence") end,
      fn -> check_tile_sizes(s.tile_sizes) end,
      fn -> check_int_range(s.num_warps, 1, 32, ":num_warps") end,
      fn -> check_int_range(s.num_stages, 1, 16, ":num_stages") end,
      fn -> check_pos_int(s.timeout_ms, ":timeout_ms") end,
      fn -> check_non_empty_string(s.sm_arch, ":sm_arch") end,
      fn -> check_extra(s.extra) end
    ]

    case Enum.find_value(validators, & &1.()) do
      nil -> {:ok, s}
      error -> error
    end
  end

  @doc "Computes a deterministic lowercase SHA-256 hex digest for cache keying."
  @spec digest(t()) :: String.t()
  def digest(%__MODULE__{} = s) do
    payload =
      {
        :beaver_mlir_schedule_v1,
        s.name,
        s.target,
        s.sequence,
        s.tile_sizes,
        s.num_warps,
        s.num_stages,
        s.sm_arch,
        Enum.sort(Map.to_list(s.extra))
      }

    :crypto.hash(:sha256, :erlang.term_to_binary(payload, [:deterministic]))
    |> Base.encode16(case: :lower)
  end

  @doc "Encodes the schedule specification as a canonical JSON object string."
  @spec to_json(t()) :: String.t()
  def to_json(%__MODULE__{} = s) do
    %{
      "name" => s.name,
      "target" => Atom.to_string(s.target),
      "sequence" => s.sequence,
      "tile_sizes" => s.tile_sizes,
      "num_warps" => s.num_warps,
      "num_stages" => s.num_stages,
      "sm_arch" => s.sm_arch,
      "timeout_ms" => s.timeout_ms,
      "digest" => digest(s),
      "extra" => s.extra
    }
    |> JSON.encode!()
  end

  @doc """
  Renders a deterministic MLIR Transform dialect named sequence implementing
  the schedule's tile/canonicalization parameters.
  """
  @spec to_transform_mlir(t()) :: String.t()
  def to_transform_mlir(%__MODULE__{} = s) do
    tile_attr =
      case s.tile_sizes do
        [] ->
          ""

        tiles ->
          list = Enum.map_join(tiles, ", ", &Integer.to_string/1)
          "    // target=#{s.target} arch=#{s.sm_arch} warps=#{s.num_warps} stages=#{s.num_stages} tiles=[#{list}]\n"
      end

    """
    module attributes {transform.with_named_sequence} {
      transform.named_sequence @#{s.sequence}(%root: !transform.any_op) {
    #{tile_attr}    transform.apply_patterns to %root {
          transform.apply_patterns.canonicalization
        } : !transform.any_op
        transform.yield
      }
    }
    """
  end

  defp fetch_attr(attrs, key, default) do
    case Map.fetch(attrs, key) do
      {:ok, val} when not is_nil(val) -> val
      _ -> Map.get(attrs, Atom.to_string(key), default)
    end
  end

  defp check_non_empty_string(val, _field) when is_binary(val) and byte_size(val) > 0, do: nil
  defp check_non_empty_string(_val, field), do: invalid("schedule #{field} must be a non-empty string")

  defp check_target(target) when target in @supported_targets, do: nil

  defp check_target(target),
    do: invalid("unsupported target #{inspect(target)}; expected one of #{inspect(@supported_targets)}")

  defp check_tile_sizes(sizes) do
    if valid_tile_sizes?(sizes), do: nil, else: invalid("schedule :tile_sizes must be a list of positive integers")
  end

  defp check_int_range(val, min, max, _field) when is_integer(val) and val >= min and val <= max, do: nil
  defp check_int_range(_val, min, max, field), do: invalid("schedule #{field} must be an integer in #{min}..#{max}")

  defp check_pos_int(val, _field) when is_integer(val) and val > 0, do: nil
  defp check_pos_int(_val, field), do: invalid("schedule #{field} must be a positive integer")

  defp check_extra(val) when is_map(val), do: nil
  defp check_extra(_val), do: invalid("schedule :extra must be a map")

  defp normalize_target("transform"), do: :transform
  defp normalize_target("triton"), do: :triton
  defp normalize_target("cuda"), do: :cuda
  defp normalize_target(atom) when is_atom(atom), do: atom
  defp normalize_target(other), do: other

  defp valid_tile_sizes?(sizes) when is_list(sizes) do
    Enum.all?(sizes, fn x -> is_integer(x) and x > 0 end)
  end

  defp valid_tile_sizes?(_), do: false

  defp invalid(message) do
    {:error, %{code: :invalid_schedule, stage: :beaver_mlir, message: message}}
  end
end
