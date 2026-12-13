alias Beaver.Native

defmodule Beaver.MLIR.StringRef do
  @moduledoc """
  This module defines functions working with MLIR #{__MODULE__ |> Module.split() |> List.last()}.

  call `Kernel.to_string/1` on a `StringRef` to get its content as Elixir bitstring.
  """
  alias Beaver.MLIR
  alias Beaver.MLIR.CAPI
  use Kinda.ResourceKind, raw_module: Beaver.MLIR.CAPI.Raw, codec: Native

  @doc """
  Create a BEAM-managed null-terminated C string copy from an Elixir bitstring and wrap it as an MLIR `StringRef`.

  The underlying resource is released automatically when garbage collected by BEAM. Callers extracting raw
  pointers (`data/1`) or storing the `StringRef` in a C struct must keep the `StringRef` alive (or intern it via
  `MLIR.Identifier`) for the duration of native use.
  """
  def create(value) when is_binary(value), do: %__MODULE__{ref: CAPI.beaver_raw_get_string_ref(value)}
  def create(%__MODULE__{} = sr), do: sr
  def create(%MLIR.Identifier{} = id), do: id |> MLIR.CAPI.mlirIdentifierStr()
  def create(value), do: value |> Kernel.to_string() |> create()

  @doc """
  Normalizes a string-like argument for synchronous CAPI calls that accept an `MlirStringRef`.

  Elixir binaries pass directly to the NIF via zero-copy `enif_inspect_binary` without allocating a
  `StringRef` resource. Only use this for calls that consume the `StringRef` before returning.
  """
  def arg(value) when is_binary(value), do: value
  def arg(%__MODULE__{} = sr), do: sr
  def arg(%MLIR.Identifier{} = id), do: MLIR.CAPI.mlirIdentifierStr(id)
  def arg(value), do: Kernel.to_string(value)
  @doc "Creates a `StringRef`, runs `fun.(ref)`, and keeps `ref` alive until `fun` returns."
  def with_ref(value, fun) when is_function(fun, 1) do
    ref = create(value)
    res = fun.(ref)
    :erlang.phash2(ref, 1)
    res
  end

  @doc "Creates a `Native.array` of `StringRef`s, runs `fun.(array)`, and keeps all refs alive until `fun` returns."
  def with_array(values, opts \\ [], fun) when is_list(values) and is_function(fun, 1) do
    refs = Enum.map(values, &create/1)
    res = refs |> Native.array(__MODULE__, opts) |> fun.()
    :erlang.phash2(refs, 1)
    res
  end

  @doc "Get the length of the StringRef as Erlang integer."
  def length(%__MODULE__{} = str), do: CAPI.beaverStringRefGetLength(str) |> Native.to_term()
  @doc "Get the data of the StringRef as an array pointer of unsigned 8-bit integers."
  def data(%__MODULE__{} = str),
    do: CAPI.beaverStringRefGetData(str) |> then(&%Native.Array{ref: &1, element_kind: Native.U8})
end
