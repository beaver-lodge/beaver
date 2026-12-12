defmodule Beaver.MLIR.IRBatch.Globals do
  @moduledoc """
  Declarative `llvm.mlir.global` specification builders for `Beaver.MLIR.IRBatch.build_module/3`
  and `Beaver.MLIR.IRBatch.build_global/3`.

  Covers constant byte buffers, dense integer arrays, zero-initialized globals, and constant
  pointer/dispatch tables without hand-writing MLIR global syntax.
  """

  @int_types %{
    i8: {"i8", 1},
    i16: {"i16", 2},
    i32: {"i32", 4},
    i64: {"i64", 8}
  }

  @doc """
  Builds a constant `!llvm.array<N x i8>` global specification from raw `binary`.

  Options:
  - `:linkage` - LLVM linkage string/atom (default `:internal`).
  - `:constant` - boolean (default `true`).
  - `:alignment` - optional byte alignment integer.
  - `:addr_space` - address space integer (default `0`).
  """
  @spec bytes(String.Chars.t(), binary(), keyword()) :: map()
  def bytes(name, binary, opts \\ []) when is_binary(binary) and is_list(opts) do
    base_global(name, "!llvm.array<#{byte_size(binary)} x i8>", opts)
    |> Map.put(:value, binary)
  end

  @doc """
  Builds a constant `!llvm.array<N x T>` global initialized with a dense integer vector.

  `elem_type` must be one of `:i8`, `:i16`, `:i32`, `:i64`. Defaults `:alignment` to the natural
  element width unless explicitly overridden.
  """
  @spec int_array(String.Chars.t(), :i8 | :i16 | :i32 | :i64, [integer()], keyword()) :: map()
  def int_array(name, elem_type, values, opts \\ []) when is_list(values) and is_list(opts) do
    {ty_str, default_align} = fetch_int_type!(elem_type)
    len = length(values)
    opts = Keyword.put_new(opts, :alignment, default_align)
    dense = "dense<[#{Enum.map_join(values, ", ", &Integer.to_string/1)}]> : tensor<#{len}x#{ty_str}>"

    base_global(name, "!llvm.array<#{len} x #{ty_str}>", opts)
    |> Map.put(:value, {:parse, dense})
  end

  @doc """
  Builds a zero-initialized `llvm.mlir.global` of `type` using a body (`llvm.mlir.zero` + `llvm.return`).
  """
  @spec zeroed(String.Chars.t(), atom() | String.t(), keyword()) :: map()
  def zeroed(name, type, opts \\ []) when is_list(opts) do
    body = [
      %{name: "llvm.mlir.zero", operands: [], results: [type], attributes: [], bind: :z},
      %{name: "llvm.return", operands: [:z], results: [], attributes: [], bind: nil}
    ]

    base_global(name, type, Keyword.put_new(opts, :constant, false))
    |> Map.put(:body, body)
  end

  @doc """
  Builds a constant `!llvm.array<N x ptr>` global table populated with addresses of `symbols`
  (`llvm.mlir.addressof` + `llvm.insertvalue` + `llvm.return`), suitable for jump or dispatch tables.
  """
  @spec ptr_table(String.Chars.t(), [String.Chars.t()], keyword()) :: map()
  def ptr_table(name, symbols, opts \\ []) when is_list(symbols) and is_list(opts) do
    len = length(symbols)
    arr_type = "!llvm.array<#{len} x ptr>"
    opts = Keyword.put_new(opts, :alignment, 8)
    body = build_ptr_table_body(arr_type, symbols)

    base_global(name, arr_type, opts)
    |> Map.put(:body, body)
  end

  defp base_global(name, type, opts) do
    spec = %{
      kind: :global,
      name: to_string(name),
      type: type,
      linkage: to_string(Keyword.get(opts, :linkage, :internal)),
      constant: Keyword.get(opts, :constant, true),
      addr_space: Keyword.get(opts, :addr_space, 0)
    }

    case Keyword.get(opts, :alignment) do
      nil -> spec
      align -> Map.put(spec, :alignment, align)
    end
  end

  defp fetch_int_type!(elem_type) do
    case Map.fetch(@int_types, elem_type) do
      {:ok, pair} -> pair
      :error -> raise ArgumentError, "unsupported int_array element type #{inspect(elem_type)}"
    end
  end

  defp build_ptr_table_body(arr_type, []) do
    [
      %{name: "llvm.mlir.undef", operands: [], results: [arr_type], attributes: [], bind: :arr_0},
      %{name: "llvm.return", operands: [:arr_0], results: [], attributes: [], bind: nil}
    ]
  end

  defp build_ptr_table_body(arr_type, symbols) do
    init = [%{name: "llvm.mlir.undef", operands: [], results: [arr_type], attributes: [], bind: :arr_0}]

    {ops, last} =
      symbols
      |> Enum.with_index()
      |> Enum.reduce({init, :arr_0}, fn {sym, idx}, {acc, prev} ->
        ptr = :"p_#{idx}"
        next = :"arr_#{idx + 1}"
        sym_name = sym |> to_string() |> String.trim_leading("@")

        addr_op = %{
          name: "llvm.mlir.addressof",
          operands: [],
          results: [:ptr],
          attributes: [global_name: {:symbol, sym_name}],
          bind: ptr
        }

        ins_op = %{
          name: "llvm.insertvalue",
          operands: [prev, ptr],
          results: [arr_type],
          attributes: [position: {:dense_i64, [idx]}],
          bind: next
        }

        {acc ++ [addr_op, ins_op], next}
      end)

    ops ++ [%{name: "llvm.return", operands: [last], results: [], attributes: [], bind: nil}]
  end
end
