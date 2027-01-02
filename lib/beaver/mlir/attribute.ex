alias Beaver.MLIR.{Attribute, CAPI, NamedAttribute, StringRef, Type}
alias Beaver.{Deferred, Native}

defmodule Beaver.MLIR.Attribute do
  @moduledoc "This module defines functions parsing and creating attributes in MLIR."
  import CAPI
  @behaviour Access
  alias Beaver.MLIR
  import Beaver.Sigils
  use Kinda.ResourceKind, raw_module: CAPI.Raw, codec: Native

  defp raise_with_diagnostics(attr_str, diagnostics) do
    case diagnostics do
      [] ->
        raise ArgumentError, "fail to parse attribute: #{attr_str}"

      diagnostics when is_list(diagnostics) ->
        raise ArgumentError, MLIR.Diagnostic.format(diagnostics, "fail to parse attribute")
    end
  end

  @doc """
  Parses an MLIR attribute string, returning `{:ok, attribute}` or `{:error, diagnostics}`.

  When `:ctx` is omitted, returns a `%Beaver.Deferred{}` value.
  """
  @spec parse(String.t(), keyword()) ::
          {:ok, t()} | {:error, [MLIR.Diagnostic.Entry.t()]} | Deferred.t()
  def parse(attr_str, opts \\ []) when is_binary(attr_str) do
    Deferred.from_opts(opts, fn ctx ->
      {attr, diagnostics} = mlirAttributeParseGetWithDiagnostics(ctx, ctx, attr_str)

      if MLIR.null?(attr),
        do: {:error, MLIR.Diagnostic.to_entries(diagnostics)},
        else: {:ok, attr}
    end)
  end

  def get(attr_str, opts \\ []) when is_binary(attr_str) do
    Deferred.from_opts(opts, fn ctx ->
      {attr, diagnostics} = mlirAttributeParseGetWithDiagnostics(ctx, ctx, attr_str)
      if MLIR.null?(attr), do: raise_with_diagnostics(attr_str, diagnostics), else: attr
    end)
  end

  defp truthy_elements(elements), do: Enum.map(elements, &if(&1, do: 1, else: 0))

  defp dense_elements_splat_get(shaped_type, value, ctx) do
    element_type = Type.element_type(shaped_type)

    cond do
      match?(%Attribute{}, value) ->
        mlirDenseElementsAttrSplatGet(shaped_type, value)

      is_boolean(value) ->
        mlirDenseElementsAttrBoolSplatGet(shaped_type, value)

      Type.integer?(element_type) ->
        {suffix, _kind} = integer_storage(element_type)
        apply(CAPI, :"mlirDenseElementsAttr#{suffix}SplatGet", [shaped_type, value])

      MLIR.equal?(element_type, Type.f(32, ctx: ctx)) ->
        mlirDenseElementsAttrFloatSplatGet(shaped_type, value)

      MLIR.equal?(element_type, Type.f(64, ctx: ctx)) ->
        mlirDenseElementsAttrDoubleSplatGet(shaped_type, value)

      true ->
        raise ArgumentError, "unsupported splat value type"
    end
  end

  defp string_elements?(elements) do
    (Enum.all?(elements, &is_binary/1) or Enum.all?(elements, &match?(%StringRef{}, &1))) and not Enum.empty?(elements)
  end

  defp attr_elements?(elements), do: Enum.all?(elements, &match?(%Attribute{}, &1)) and not Enum.empty?(elements)
  @doc false
  def integer_storage(element_type) do
    width = Type.width(element_type)

    if Type.unsigned?(element_type),
      do: {"UInt#{width}", :"Elixir.Beaver.Native.U#{width}"},
      else: {"Int#{width}", :"Elixir.Beaver.Native.I#{width}"}
  end

  defp dense_numeric_elements(shaped_type, count, elements, {suffix, kind}),
    do: apply(CAPI, :"mlirDenseElementsAttr#{suffix}Get", [shaped_type, count, Native.array(elements, kind)])

  defp float_storage(element_type) do
    case Type.width(element_type) do
      32 -> {"Float", Native.F32}
      64 -> {"Double", Native.F64}
    end
  end

  defp dense_elements_get(shaped_type, num_elements, elements) do
    element_type = Type.element_type(shaped_type)

    cond do
      Type.opaque?(element_type) or string_elements?(elements) ->
        StringRef.with_array(elements, [mut: true], &mlirDenseElementsAttrStringGet(shaped_type, num_elements, &1))

      attr_elements?(elements) ->
        attrs = Native.array(elements, Attribute)
        mlirDenseElementsAttrGet(shaped_type, num_elements, attrs)

      MLIR.equal?(element_type, Type.i1()) ->
        elements = truthy_elements(elements)
        mlirDenseElementsAttrBoolGet(shaped_type, num_elements, Native.array(elements, Native.CInt))

      Type.integer?(element_type) ->
        dense_numeric_elements(shaped_type, num_elements, elements, integer_storage(element_type))

      MLIR.equal?(element_type, Type.index()) ->
        mlirDenseElementsAttrUInt64Get(shaped_type, num_elements, Native.array(elements, Native.U64))

      Type.float?(element_type) ->
        dense_numeric_elements(shaped_type, num_elements, elements, float_storage(element_type))

      true ->
        raise ArgumentError,
              "unsupported element type #{MLIR.to_string(element_type)}"
    end
  end

  def dense_elements(elements_or_value, shaped_type \\ {:i, 8}, opts \\ [])

  def dense_elements(elements, {t, width}, opts) when is_binary(elements) and t in [:i, :f] and is_integer(width) do
    Deferred.from_opts(opts, fn ctx ->
      et = apply(Type, t, [width, [ctx: ctx]])

      StringRef.with_ref(elements, fn str ->
        Type.ranked_tensor!([byte_size(elements)], et)
        |> mlirDenseElementsAttrRawBufferGet(StringRef.length(str), StringRef.data(str) |> Native.Array.as_opaque())
      end)
    end)
  end

  def dense_elements(elements_or_value, shaped_type, opts) when is_list(elements_or_value) do
    Deferred.from_opts(opts, fn ctx ->
      shaped_type =
        case Deferred.resolve(shaped_type, ctx) do
          {:ok, %Type{} = t} -> t
          %Type{} = t -> t
        end

      elements = elements_or_value |> Enum.map(&Deferred.resolve(&1, ctx))
      num_elements = length(elements)
      shaped_type_num_elements = beaverShapedTypeGetNumElements(shaped_type) |> Native.to_term()

      if shaped_type_num_elements != num_elements and num_elements != 1 do
        raise ArgumentError,
              "number of elements #{num_elements} does not match shaped type #{shaped_type_num_elements}"
      end

      dense_elements_get(shaped_type, num_elements, elements)
    end)
  end

  def dense_elements(value, shaped_type, opts) do
    Deferred.from_opts(opts, fn ctx ->
      value = Deferred.resolve(value, ctx)
      shaped_type = Deferred.resolve(shaped_type, ctx)
      dense_elements_splat_get(shaped_type, value, ctx)
    end)
  end

  def array(elements, opts \\ []) when is_list(elements) do
    Deferred.from_opts(opts, fn ctx ->
      mlirArrayAttrGet(
        ctx,
        length(elements),
        elements |> Enum.map(&Deferred.resolve(&1, ctx)) |> Native.array(Attribute)
      )
    end)
  end

  defp dense_array_getter(Native.Bool), do: &mlirDenseBoolArrayGet/3
  defp dense_array_getter(Native.I8), do: &mlirDenseI8ArrayGet/3
  defp dense_array_getter(Native.I16), do: &mlirDenseI16ArrayGet/3
  defp dense_array_getter(Native.I32), do: &mlirDenseI32ArrayGet/3
  defp dense_array_getter(Native.I64), do: &mlirDenseI64ArrayGet/3
  defp dense_array_getter(Native.F32), do: &mlirDenseF32ArrayGet/3
  defp dense_array_getter(Native.F64), do: &mlirDenseF64ArrayGet/3

  def dense_array(elements, type, opts \\ []) when is_list(elements) do
    getter = dense_array_getter(type)

    {elements, type} =
      case type do
        Native.Bool -> {Enum.map(elements, &if(&1, do: 1, else: 0)), Native.CInt}
        _ -> {elements, type}
      end

    Deferred.from_opts(opts, fn ctx -> getter.(ctx, length(elements), Native.array(elements, type)) end)
  end

  def dictionary(elements, opts \\ []) when is_list(elements) do
    elements =
      elements
      |> Enum.map(fn
        %NamedAttribute{} = na -> na
        {name, attr} -> NamedAttribute.get(name, attr)
      end)

    Deferred.from_opts(opts, fn ctx ->
      mlirDictionaryAttrGet(
        ctx,
        length(elements),
        elements |> Enum.map(&Deferred.resolve(&1, ctx)) |> Native.array(NamedAttribute)
      )
    end)
  end

  def string(str, opts \\ [])

  def string(str, opts) when is_binary(str),
    do: Deferred.from_opts(opts, &CAPI.beaver_raw_string_attr(&1.ref, str))

  def string(str, opts),
    do: Deferred.from_opts(opts, &mlirStringAttrGet(&1, StringRef.arg(str)))

  def type(%Deferred{} = type), do: Deferred.defer(&type(Deferred.resolve(type, &1)))
  def type(%Type{} = t), do: mlirTypeAttrGet(t)

  defp composite(%Type{} = t, validate, get) when is_function(validate, 1) and is_function(get, 1),
    do: if(validate.(t), do: get.(t), else: raise(ArgumentError, "incompatible type #{to_string(t)}"))

  defp composite(%Deferred{} = type, validate, get),
    do: Deferred.defer(&composite(Deferred.resolve(type, &1), validate, get))

  def integer(t, value) when is_integer(value),
    do: composite(t, &(Type.integer?(&1) or Type.index?(&1)), &mlirIntegerAttrGet(&1, value))

  def float(t, value) when is_float(value),
    do: composite(t, &Type.float?/1, &mlirFloatAttrDoubleGet(MLIR.context(&1), &1, value))

  def bool(value, opts \\ []) do
    Deferred.from_opts(opts, fn ctx ->
      value =
        case value do
          true -> 1
          false -> 0
        end

      mlirBoolAttrGet(ctx, value)
    end)
  end

  def affine_map(%Deferred{} = map), do: Deferred.defer(&affine_map(Deferred.resolve(map, &1)))
  def affine_map(%MLIR.AffineMap{} = map), do: mlirAffineMapAttrGet(map)
  def unit(opts \\ []), do: Deferred.from_opts(opts, &mlirUnitAttrGet(&1))

  def flat_symbol_ref(symbol, opts \\ []) do
    symbol = StringRef.arg(symbol)
    Deferred.from_opts(opts, &mlirFlatSymbolRefAttrGet(&1, symbol))
  end

  def symbol_ref(symbol, nested_symbols \\ [], opts \\ []) do
    symbol = StringRef.arg(symbol)

    Deferred.from_opts(
      opts,
      fn ctx ->
        nested_arr =
          nested_symbols
          |> Enum.map(fn
            s when is_binary(s) -> flat_symbol_ref(s, ctx: ctx)
            %Attribute{} = s -> s
          end)
          |> Native.array(Attribute)

        mlirSymbolRefAttrGet(ctx, symbol, length(nested_symbols), nested_arr)
      end
    )
  end

  def index(value, opts \\ []) when is_integer(value),
    do: Deferred.from_opts(opts, fn ctx -> Deferred.resolve(~a{#{value} : index}, ctx) end)

  def null(), do: mlirAttributeGetNull()

  for {f, "mlirAttributeIsA" <> type_name, 1} <-
        CAPI.__info__(:functions) |> Enum.map(fn {f, a} -> {f, Atom.to_string(f), a} end) do
    helper_name = type_name |> Macro.underscore()
    @doc "calls `Beaver.MLIR.CAPI.#{f}/1` to check if it is #{type_name} attribute"
    def unquote(:"#{helper_name}?")(%__MODULE__{} = attr),
      do: unquote(f)(attr) |> Native.to_term()
  end

  defguardp is_index_or_name(key) when is_integer(key) or is_binary(key) or is_atom(key)
  @impl Access
  def fetch(attr, key) when is_index_or_name(key),
    do: __MODULE__.Accessor.new(attr) |> __MODULE__.Accessor.fetch(attr, key)

  @impl Access
  def get_and_update(attr, key, fun) when is_index_or_name(key),
    do: __MODULE__.Accessor.new(attr) |> __MODULE__.Accessor.get_and_update(attr, key, fun)

  @impl Access
  def pop(attr, key) when is_index_or_name(key) do
    if Attribute.dense_elements?(attr), do: raise(ArgumentError, "cannot pop from dense elements attribute")
    __MODULE__.Accessor.new(attr) |> __MODULE__.Accessor.pop(attr, key)
  end

  @doc "Get the value of the attribute. The return type depends on the attribute type:"
  def value(%__MODULE__{ref: ref}) do
    case CAPI.beaver_raw_attr_value(ref) do
      :__beaver_unsupported_attr__ -> raise CondClauseError, term: nil
      val -> val
    end
  end

  def strided_layout(offset, strides, opts \\ []) do
    Deferred.from_opts(opts, fn ctx ->
      mlirStridedLayoutAttrGet(
        ctx,
        MLIR.ShapedType.to_dynamic_magic_number(offset, :offset),
        length(strides),
        Native.array(Enum.map(strides, &MLIR.ShapedType.to_dynamic_magic_number(&1, :stride)), Native.I64)
      )
    end)
  end

  @doc "Returns the `index`-th signed 64-bit integer element of a dense elements attribute."
  @spec dense_int64_at(t(), non_neg_integer()) :: integer()
  def dense_int64_at(%__MODULE__{} = attr, index) when is_integer(index) and index >= 0,
    do: mlirDenseElementsAttrGetInt64Value(attr, index) |> Native.to_term()

  @doc "Returns all signed 64-bit integer elements of a dense elements attribute as a list."
  @spec dense_int64_values(t()) :: [integer()]
  def dense_int64_values(%__MODULE__{ref: ref}), do: CAPI.beaver_raw_attr_dense_i64_values(ref)

  @doc "Returns all signed 32-bit integer elements of a dense i32 array attribute (`array<i32: ...>`) as a list."
  @spec dense_i32_array_values(t()) :: [integer()]
  def dense_i32_array_values(%__MODULE__{} = attr) do
    case mlirDenseArrayGetNumElements(attr) |> Native.to_term() do
      0 -> []
      n -> Enum.map(0..(n - 1), &(mlirDenseI32ArrayGetElement(attr, &1) |> Native.to_term()))
    end
  end

  @doc "Returns all signed 64-bit integer elements of a dense i64 array attribute (`array<i64: ...>`) as a list."
  @spec dense_i64_array_values(t()) :: [integer()]
  def dense_i64_array_values(%__MODULE__{} = attr) do
    case mlirDenseArrayGetNumElements(attr) |> Native.to_term() do
      0 -> []
      n -> Enum.map(0..(n - 1), &(mlirDenseI64ArrayGetElement(attr, &1) |> Native.to_term()))
    end
  end
end
