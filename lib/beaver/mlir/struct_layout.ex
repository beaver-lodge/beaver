defmodule Beaver.MLIR.StructLayout do
  @moduledoc """
  Declarative LLVM struct layout descriptors with symbolic field addressing for `IRBatch`.

  Eliminates hardcoded numeric GEP indices across FFI descriptors, VM frames, runtime headers,
  and kernel parameter blocks. Can be used either dynamically via `new/2` or statically via
  `use Beaver.MLIR.StructLayout`:

      defmodule MyApp.FrameLayout do
        use Beaver.MLIR.StructLayout,
          fields: [ptr: :ptr, len: :i64, flags: :i32]
      end

      MyApp.FrameLayout.type()
      #=> "!llvm.struct<(ptr, i64, i32)>"

      {vals, b} = MyApp.FrameLayout.load_fields(b, :frame_ptr, [:ptr, :len])
      b = MyApp.FrameLayout.store_fields(b, :frame_ptr, len: new_len, flags: f)
  """

  alias Beaver.MLIR.IRBatch.Builder, as: B
  alias Beaver.MLIR.IRBatch.Expressions, as: E

  @type field_name() :: atom() | String.t()
  @type field_type() :: atom() | String.t()

  defstruct [:type, :packed?, :fields, :by_name]

  @type t() :: %__MODULE__{
          type: String.t(),
          packed?: boolean(),
          fields: [{field_name(), field_type(), non_neg_integer()}],
          by_name: %{optional(field_name()) => {non_neg_integer(), field_type()}}
        }

  defmacro __using__(opts) do
    quote bind_quoted: [opts: opts] do
      fields = Keyword.fetch!(opts, :fields)
      layout = Beaver.MLIR.StructLayout.new(fields, Keyword.drop(opts, [:fields]))
      @struct_layout layout

      def layout, do: @struct_layout
      def type, do: @struct_layout.type
      def fields, do: @struct_layout.fields
      def field_names, do: Beaver.MLIR.StructLayout.field_names(@struct_layout)
      def field_index!(name), do: Beaver.MLIR.StructLayout.field_index!(@struct_layout, name)
      def field_type!(name), do: Beaver.MLIR.StructLayout.field_type!(@struct_layout, name)
      def gep(base, name), do: Beaver.MLIR.StructLayout.gep(@struct_layout, base, name)
      def load(base, name, attrs \\ []), do: Beaver.MLIR.StructLayout.load(@struct_layout, base, name, attrs)

      def load_fields(builder, base, names, attrs \\ []),
        do: Beaver.MLIR.StructLayout.load_fields(@struct_layout, builder, base, names, attrs)

      def store_field(builder, base, name, value, attrs \\ []),
        do: Beaver.MLIR.StructLayout.store_field(@struct_layout, builder, base, name, value, attrs)

      def store_fields(builder, base, pairs, attrs \\ []),
        do: Beaver.MLIR.StructLayout.store_fields(@struct_layout, builder, base, pairs, attrs)

      def gep_spec(bind, base, name), do: Beaver.MLIR.StructLayout.gep_spec(@struct_layout, bind, base, name)

      def load_specs(base, bindings, attrs \\ []),
        do: Beaver.MLIR.StructLayout.load_specs(@struct_layout, base, bindings, attrs)

      def store_specs(base, pairs, attrs \\ []),
        do: Beaver.MLIR.StructLayout.store_specs(@struct_layout, base, pairs, attrs)
    end
  end

  @doc """
  Constructs a `%Beaver.MLIR.StructLayout{}` from an ordered list of `{field_name, field_type}` pairs.

  Options:
  - `:packed` - whether to emit `!llvm.struct<packed (...)>` (default `false`).
  - `:name` - optional identified struct name (e.g. `"my.frame"` emits `!llvm.struct<"my.frame", (...)>`).
  """
  @spec new([{field_name(), field_type()}], keyword()) :: t()
  def new(fields, opts \\ []) when is_list(fields) and is_list(opts) do
    if fields == [], do: raise(ArgumentError, "StructLayout requires at least one field")
    packed? = Keyword.get(opts, :packed, false)
    name = Keyword.get(opts, :name)

    indexed =
      fields
      |> Enum.with_index()
      |> Enum.map(fn {{fname, ftype}, idx} -> {fname, ftype, idx} end)

    by_name = build_index_map!(indexed)
    rendered_types = Enum.map_join(indexed, ", ", fn {_, ftype, _} -> format_type(ftype) end)
    type = format_struct_type(name, packed?, rendered_types)

    %__MODULE__{type: type, packed?: packed?, fields: indexed, by_name: by_name}
  end

  @doc "Returns the ordered list of field names."
  @spec field_names(t()) :: [field_name()]
  def field_names(%__MODULE__{fields: fields}), do: Enum.map(fields, &elem(&1, 0))

  @doc "Returns the 0-based field index for `name`, raising `ArgumentError` if unknown."
  @spec field_index!(t(), field_name()) :: non_neg_integer()
  def field_index!(%__MODULE__{} = layout, name), do: elem(field_spec!(layout, name), 0)

  @doc "Returns the field type for `name`, raising `ArgumentError` if unknown."
  @spec field_type!(t(), field_name()) :: field_type()
  def field_type!(%__MODULE__{} = layout, name), do: elem(field_spec!(layout, name), 1)

  @doc "Returns `{index, type}` for `name`, raising `ArgumentError` if unknown."
  @spec field_spec!(t(), field_name()) :: {non_neg_integer(), field_type()}
  def field_spec!(%__MODULE__{by_name: by_name}, name) do
    case Map.fetch(by_name, name) do
      {:ok, spec} -> spec
      :error -> raise ArgumentError, "unknown struct field #{inspect(name)}, known: #{inspect(Map.keys(by_name))}"
    end
  end

  @doc "Returns a deferred `IRBatch.Expressions` GEP expression for `field_name` on `base`."
  def gep(%__MODULE__{type: struct_type} = layout, base, field_name) do
    E.struct_gep(base, struct_type, field_index!(layout, field_name))
  end

  @doc "Returns a deferred `IRBatch.Expressions` load expression for `field_name` on `base`."
  def load(%__MODULE__{type: struct_type} = layout, base, field_name, attrs \\ []) do
    {idx, ftype} = field_spec!(layout, field_name)
    E.struct_load(base, struct_type, idx, ftype, attrs)
  end

  @doc "Loads multiple named fields from `base` via `IRBatch.Builder`, returning `{values, builder}`."
  @spec load_fields(t(), B.t(), term(), [field_name()], keyword()) :: {[term()], B.t()}
  def load_fields(%__MODULE__{} = layout, %B{} = builder, base, names, attrs \\ []) when is_list(names) do
    {base_val, builder} = B.emit(builder, base)
    exprs = Enum.map(names, &load(layout, base_val, &1, attrs))
    B.emit(builder, exprs)
  end

  @doc "Stores `value` into `field_name` on `base` via `IRBatch.Builder`, returning the updated builder."
  @spec store_field(t(), B.t(), term(), field_name(), term(), keyword()) :: B.t()
  def store_field(%__MODULE__{type: struct_type} = layout, %B{} = builder, base, field_name, value, attrs \\ []) do
    idx = field_index!(layout, field_name)
    E.struct_store(builder, base, struct_type, idx, value, attrs)
  end

  @doc "Stores multiple `{field_name, value}` pairs into `base` via `IRBatch.Builder`, returning the updated builder."
  @spec store_fields(t(), B.t(), term(), [{field_name(), term()}], keyword()) :: B.t()
  def store_fields(%__MODULE__{} = layout, %B{} = builder, base, pairs, attrs \\ []) when is_list(pairs) do
    {base_val, builder} = B.emit(builder, base)

    Enum.reduce(pairs, builder, fn {fname, val}, acc ->
      store_field(layout, acc, base_val, fname, val, attrs)
    end)
  end

  @doc "Builds a raw `IRBatch` operation spec for a symbolic field GEP."
  def gep_spec(%__MODULE__{type: struct_type} = layout, bind, base, field_name) do
    idx = field_index!(layout, field_name)

    %{
      name: "llvm.getelementptr",
      operands: [base],
      results: [:ptr],
      attributes: [elem_type: {:type, struct_type}, rawConstantIndices: {:dense_i32, [0, idx]}],
      bind: bind
    }
  end

  @doc """
  Builds raw `IRBatch` GEP + `llvm.load` op specs for `[{bind, field_name}, ...]`.
  Groups all GEPs before loads to preserve clean scheduling and readable IR.
  """
  def load_specs(%__MODULE__{} = layout, base, bindings, attrs \\ []) when is_list(bindings) do
    entries =
      Enum.with_index(bindings, fn {bind, fname}, i ->
        {idx, ftype} = field_spec!(layout, fname)
        {"__sl_gep_#{bind}_#{i}", bind, idx, ftype}
      end)

    geps = Enum.map(entries, fn {ptr, _bind, idx, _ft} -> raw_gep(layout.type, ptr, base, idx) end)

    loads =
      Enum.map(entries, fn {ptr, bind, _idx, ftype} ->
        %{name: "llvm.load", operands: [ptr], results: [ftype], attributes: attrs, bind: bind}
      end)

    geps ++ loads
  end

  @doc """
  Builds raw `IRBatch` GEP + `llvm.store` op specs for `[{field_name, value}, ...]`.
  Groups all GEPs before stores.
  """
  def store_specs(%__MODULE__{} = layout, base, pairs, attrs \\ []) when is_list(pairs) do
    entries =
      Enum.with_index(pairs, fn {fname, val}, i ->
        idx = field_index!(layout, fname)
        {"__sl_st_#{fname}_#{i}", val, idx}
      end)

    geps = Enum.map(entries, fn {ptr, _val, idx} -> raw_gep(layout.type, ptr, base, idx) end)

    stores =
      Enum.map(entries, fn {ptr, val, _idx} ->
        %{name: "llvm.store", operands: [val, ptr], results: [], attributes: attrs, bind: nil}
      end)

    geps ++ stores
  end

  defp raw_gep(struct_type, bind, base, idx) do
    %{
      name: "llvm.getelementptr",
      operands: [base],
      results: [:ptr],
      attributes: [elem_type: {:type, struct_type}, rawConstantIndices: {:dense_i32, [0, idx]}],
      bind: bind
    }
  end

  defp build_index_map!(indexed) do
    Enum.reduce(indexed, %{}, fn {fname, ftype, idx}, acc ->
      if Map.has_key?(acc, fname), do: raise(ArgumentError, "duplicate struct field #{inspect(fname)}")
      Map.put(acc, fname, {idx, ftype})
    end)
  end

  defp format_type(:ptr), do: "!llvm.ptr"
  defp format_type(t) when is_atom(t), do: Atom.to_string(t)
  defp format_type(t) when is_binary(t), do: t

  defp format_struct_type(nil, false, body), do: "!llvm.struct<(#{body})>"
  defp format_struct_type(nil, true, body), do: "!llvm.struct<packed (#{body})>"
  defp format_struct_type(name, false, body), do: "!llvm.struct<#{inspect(to_string(name))}, (#{body})>"
  defp format_struct_type(name, true, body), do: "!llvm.struct<#{inspect(to_string(name))}, packed (#{body})>"
end
