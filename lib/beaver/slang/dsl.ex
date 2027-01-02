defmodule Beaver.Slang.DSL do
  @moduledoc """
  Compile-time macro expansion, introspection AST generation, and table-driven
  `defops` compilation for `Beaver.Slang`.
  """

  alias Beaver.MLIR.Attribute

  @variadic_tags [:variadic, :optional, :single]
  @external_interfaces ~w(memory_effects conditionally_speculatable transform_op pattern_descriptor)a
  @table_builtin_types ~w(i1 i8 i16 i32 i64 i128 index f16 bf16 f32 f64)a

  @doc false
  def creator_env, do: quote(do: Kernel.var!(slang_internal_env))

  @doc false
  def introspection_ast(dialect, ops, metadata) do
    full_names = Enum.map(ops, &(dialect <> "." <> &1))
    layers = metadata |> Enum.map(&elem(&1, 1)) |> Enum.reject(&is_nil/1) |> Enum.uniq()
    lookup = Map.new(metadata, fn {name, layer, meta} -> {name, {layer, meta}} end)
    info = introspection_lookup_ast(dialect, lookup)

    quote do
      @doc "Returns a deterministic SHA-256 digest of the canonicalized IRDL dialect schema."
      def __slang_schema_digest__, do: Beaver.Slang.schema_digest(__MODULE__)
      @doc "Returns the full names of all declared operations."
      def __slang_operations__, do: unquote(full_names)
      @doc "Returns full operation names belonging to a layer."
      def __slang_operations__(layer),
        do: for({name, ^layer, _} <- unquote(Macro.escape(metadata)), do: unquote(dialect) <> "." <> name)

      @doc "Returns unique non-nil operation layers in declaration order."
      def __slang_layers__, do: unquote(Macro.escape(layers))
      @doc "Returns an operation's layer, or nil if unknown."
      def __slang_layer__(name), do: elem(__slang_info__(name), 0)
      @doc "Returns an operation's metadata, or an empty map if unknown."
      def __slang_metadata__(name), do: elem(__slang_info__(name), 1)
      unquote(info)
    end
  end

  @doc false
  def gen_creator(op, args_op, call, do_block, opts) do
    {name, args} = call |> Macro.decompose_call()
    name = Atom.to_string(name)
    creator = String.to_atom("create_" <> name)
    attr_name = String.to_atom("__slang__" <> "#{op}" <> "__")
    args_var_ast = get_args_as_vars(args)
    argument_names = normalize_names!(args, opts[:argument_names], Atom.to_string(args_op))
    {result_ast, result_names} = normalize_results_ast(do_block, opts[:result_names])
    result_ast = Macro.postwalk(result_ast, &transform_defop_pins/1)
    {attribute_values, attribute_names} = split_attributes(opts[:attributes])
    {region_values, region_names} = split_named_values(opts[:regions], "region", nil)

    {argument_names, result_names, attribute_names, region_names} =
      uniquify_declaration_names(argument_names, result_names, attribute_names, region_names)

    {input_constrains, _} = constraint_bindings(args, 0)
    {attribute_constraints, attribute_vars} = constraint_bindings(attribute_values, length(args))

    creator_opts =
      opts
      |> Keyword.drop(~w(argument_names result_names attributes regions traits interfaces canonicalize layer metadata)a)
      |> Keyword.merge(
        argument_names: argument_names,
        result_names: result_names,
        attribute_names: attribute_names,
        region_names: region_names
      )

    traits = Beaver.MLIR.Trait.normalize!(opts[:traits])
    interfaces = normalize_interfaces!(opts[:interfaces])

    regions_ast =
      if region_values == [] do
        []
      else
        quote(do: Beaver.Slang.gen_region(unquote(region_values), block, ctx, Kernel.var!(slang_internal_source_loc)))
      end

    quote do
      Module.put_attribute(__MODULE__, unquote(attr_name), unquote(name))
      @__slang__creator__ {unquote(op), __MODULE__, unquote(creator)}
      unquote_splicing(emit_op_meta_attrs_ast(op, name, opts, traits, interfaces))

      def unquote(creator)(opts) do
        Beaver.Slang.run_creator(
          unquote(name),
          unquote(op),
          unquote(args_op),
          fn block, ctx ->
            alias Beaver.MLIR
            alias Beaver.MLIR.{Attribute, ODS, Type}
            import Beaver.Sigils

            Kernel.var!(slang_internal_source_loc) =
              Beaver.Slang.constraint_location(unquote(Macro.escape(creator_opts)), ctx)

            Kernel.var!(slang_internal_env) = [ip: block, ctx: ctx, loc: Kernel.var!(slang_internal_source_loc)]
            _ = {block, ctx, Kernel.var!(slang_internal_env)}
            unquote_splicing(input_constrains)
            unquote_splicing(attribute_constraints)
            regions = unquote(regions_ast)

            {[unquote_splicing(args_var_ast)], unquote(result_ast), [unquote_splicing(attribute_vars)], regions}
          end,
          opts ++ unquote(Macro.escape(creator_opts))
        )
      end
    end
  end

  @doc false
  def gen_create_element_creator(element, call, opts, caller) do
    {name, args} = call |> Macro.decompose_call()
    opts = Keyword.validate!(opts, [:parameter_names])
    source = %{file: caller.file, line: caller.line}

    [
      gen_creator(element, :parameters, call, nil,
        need_variadicity: false,
        argument_names: opts[:parameter_names],
        source: source
      ),
      quote do
        def unquote(name)(unquote_splicing(get_args_as_vars(args)), opts \\ []) do
          {:parametric, Attribute.symbol_ref(@__slang_dialect_name__, [to_string(unquote(name))]),
           [unquote_splicing(get_args_as_vars(args))],
           Beaver.Slang.create_constrained_element(
             unquote(element),
             @__slang_dialect_name__,
             "#{unquote(name)}",
             [unquote_splicing(get_args_as_vars(args))],
             opts
           )}
        end
      end
    ]
  end

  @doc false
  def gen_constraint(call, block) do
    {name, args} = call |> Macro.decompose_call()
    if args != [], do: raise(ArgumentError, "named Slang constraints do not accept arguments")
    alias_name = get_alias_name(name)
    block = block |> Macro.postwalk(&transform_defop_pins/1)

    quote do
      @slang_alias unquote(alias_name)
      def unquote(alias_name)(opts) do
        alias Beaver.MLIR
        alias Beaver.MLIR.{Attribute, ODS, Type}
        import Beaver.Sigils
        ctx = opts[:ctx]
        ip = Beaver.Deferred.fetch_insertion_point(opts)
        Kernel.var!(slang_internal_source_loc) = Beaver.Slang.constraint_location(opts, ctx)
        Kernel.var!(slang_internal_env) = [ip: ip, ctx: ctx, loc: Kernel.var!(slang_internal_source_loc)]
        _ = Kernel.var!(slang_internal_env)
        unquote(block[:do]) |> Beaver.Slang.create_parametric(Kernel.var!(slang_internal_env))
      end
    end
  end

  @doc false
  def compile_or_expand_table_op!(entry, shared_opts, source, local_elements) do
    {op_name, operands, results, attributes, op_opts} = unpack_table_op!(entry)
    merged_opts = merge_table_op_opts(shared_opts, op_opts)

    if is_nil(merged_opts[:regions]) and is_list(operands) and is_list(results) and is_list(attributes || []) do
      with {:ok, op_specs, op_names} <-
             compile_table_items(operands, merged_opts[:operand_names], "operands", local_elements),
           {:ok, res_specs, res_names} <-
             compile_table_items(results, merged_opts[:result_names], "result", local_elements),
           {:ok, attr_specs, attr_names} <- compile_table_attrs(attributes || [], local_elements) do
        emit_table_op_ast(
          op_name,
          {op_specs, res_specs, attr_specs},
          {op_names, res_names, attr_names},
          merged_opts,
          source
        )
      else
        :fallback -> expand_table_op!(entry, shared_opts)
      end
    else
      expand_table_op!(entry, shared_opts)
    end
  end

  @doc false
  def __normalize_op_metadata__!(nil), do: %{}
  def __normalize_op_metadata__!(%{} = map), do: map
  def __normalize_op_metadata__!(kw) when is_list(kw), do: Map.new(kw)

  def __normalize_op_metadata__!(other),
    do: raise(ArgumentError, "operation :metadata must be a map or keyword list, got: #{inspect(other)}")

  defp introspection_lookup_ast(dialect, lookup) do
    if map_size(lookup) == 0 do
      quote(
        do:
          defp __slang_info__(_name) do
            {nil, %{}}
          end
      )
    else
      quote do
        defp __slang_info__(name) do
          short = String.replace_prefix(to_string(name), unquote(dialect <> "."), "")
          Map.get(unquote(Macro.escape(lookup)), short, {nil, %{}})
        end
      end
    end
  end

  defp get_alias_name(def_name), do: String.to_atom("alias_" <> Atom.to_string(def_name))

  defp transform_defop_pins({:^, _line1, [{name, _line2, ctx}]}) when is_atom(name) and is_atom(ctx) do
    alias_name = get_alias_name(name)
    quote(do: unquote(alias_name)(unquote(creator_env())))
  end

  defp transform_defop_pins({:=, _line0, [_var, {:=, _line1, _right2}]} = ast), do: ast

  defp transform_defop_pins({:=, _line0, [var, right]}) do
    quote(do: unquote(var) = Beaver.Slang.create_constraint(unquote(right), unquote(creator_env())))
  end

  defp transform_defop_pins(ast), do: ast

  defp get_slang_arg_ast(i), do: {"slang_internal_arg#{i}" |> String.to_atom(), [], nil}
  defp constraint_binding({name, _, ctx} = ast, _) when is_atom(name) and is_atom(ctx), do: {nil, ast}
  defp constraint_binding({:=, _, [var, _]} = ast, _), do: {ast, var}

  defp constraint_binding({tag, {name, _, ctx}} = ast, _)
       when tag in @variadic_tags and is_atom(name) and is_atom(ctx), do: {ast, ast}

  defp constraint_binding(ast, index) do
    var = get_slang_arg_ast(index)
    binding = quote(do: unquote(var) = Beaver.Slang.create_constraint(unquote(ast), unquote(creator_env())))
    {binding, var}
  end

  defp get_args_as_vars(args),
    do: Enum.with_index(args, fn ast, index -> elem(constraint_binding(ast, index), 1) end)

  defp declaration_name({:=, _, [var, _]}, index, prefix), do: declaration_name(var, index, prefix)

  defp declaration_name({tag, value}, index, prefix) when tag in @variadic_tags,
    do: declaration_name(value, index, prefix)

  defp declaration_name({name, _, ctx}, _index, _prefix) when is_atom(name) and is_atom(ctx), do: Atom.to_string(name)
  defp declaration_name(_ast, index, prefix), do: "#{prefix}_#{index + 1}"

  defp normalize_names!(asts, nil, prefix) do
    asts
    |> Enum.with_index()
    |> Enum.map(fn {ast, index} -> declaration_name(ast, index, prefix) end)
    |> uniquify_names()
  end

  defp normalize_names!(asts, names, _prefix) when is_list(names) do
    names = Enum.map(names, &normalize_name!/1)

    if length(asts) != length(names),
      do: raise(ArgumentError, "expected #{length(asts)} names, got #{length(names)}: #{inspect(names)}")

    if length(Enum.uniq(names)) != length(names),
      do: raise(ArgumentError, "Slang declaration names must be unique: #{inspect(names)}")

    names
  end

  defp normalize_names!(_asts, names, _prefix),
    do: raise(ArgumentError, "expected a list of Slang declaration names, got: #{inspect(names)}")

  defp normalize_name!(name) when is_atom(name), do: Atom.to_string(name)
  defp normalize_name!(name) when is_binary(name) and name != "", do: name

  defp normalize_name!(name),
    do: raise(ArgumentError, "expected a non-empty atom or string name, got: #{inspect(name)}")

  defp uniquify_names(names) do
    {names, _used} =
      Enum.map_reduce(names, MapSet.new(), fn name, used ->
        unique_name = available_name(name, used, 1)
        {unique_name, MapSet.put(used, unique_name)}
      end)

    names
  end

  defp available_name(name, used, suffix) do
    candidate = if suffix == 1, do: name, else: "#{name}_#{suffix}"
    if MapSet.member?(used, candidate), do: available_name(name, used, suffix + 1), else: candidate
  end

  defp uniquify_declaration_names(arg_names, result_names, attribute_names, region_names) do
    names = uniquify_names(arg_names ++ result_names ++ attribute_names ++ region_names)
    {arg_names, names} = Enum.split(names, length(arg_names))
    {result_names, names} = Enum.split(names, length(result_names))
    {attribute_names, region_names} = Enum.split(names, length(attribute_names))
    {arg_names, result_names, attribute_names, region_names}
  end

  defp split_named_values(nil, _prefix, _explicit_names), do: {[], []}

  defp split_named_values(values, prefix, explicit_names) when is_list(values) do
    if named_value_keyword?(values) do
      if explicit_names,
        do: raise(ArgumentError, "cannot combine named #{prefix} entries with an explicit #{prefix}_names option")

      {Enum.map(values, &elem(&1, 1)), Enum.map(values, &(&1 |> elem(0) |> normalize_name!()))}
    else
      {values, normalize_names!(values, explicit_names, prefix)}
    end
  end

  defp split_named_values(value, prefix, explicit_names) do
    values = [value]
    {values, normalize_names!(values, explicit_names, prefix)}
  end

  defp named_value_keyword?(values) do
    Keyword.keyword?(values) and Enum.all?(values, fn {name, _value} -> name not in @variadic_tags end)
  end

  defp normalize_results_ast({:__block__, meta, expressions}, explicit_names) do
    {result_expression, result_names} = normalize_results_ast(List.last(expressions), explicit_names)
    expressions = List.replace_at(expressions, -1, result_expression)
    {{:__block__, meta, expressions}, result_names}
  end

  defp normalize_results_ast(results, explicit_names) do
    {result_values, result_names} = split_named_values(results, "result", explicit_names)
    {quote(do: [unquote_splicing(result_values)]), result_names}
  end

  defp split_attributes(nil), do: {[], []}

  defp split_attributes(attributes) when is_list(attributes) do
    if Keyword.keyword?(attributes),
      do: {Enum.map(attributes, &elem(&1, 1)), Enum.map(attributes, &(&1 |> elem(0) |> normalize_name!()))},
      else: raise(ArgumentError, "operation attributes must be a keyword list of name: constraint entries")
  end

  defp split_attributes(attributes),
    do: raise(ArgumentError, "operation attributes must be a keyword list, got: #{Macro.to_string(attributes)}")

  defp constraint_bindings(values, offset) do
    values
    |> Macro.postwalk(&transform_defop_pins/1)
    |> Enum.with_index(offset)
    |> Enum.map(fn {ast, i} -> constraint_binding(ast, i) end)
    |> Enum.unzip()
  end

  defp normalize_interfaces!(nil), do: []

  defp normalize_interfaces!(interfaces) when is_list(interfaces) do
    unless Keyword.keyword?(interfaces), do: raise(ArgumentError, ":interfaces must be a keyword list")
    unsupported = Keyword.keys(interfaces) -- @external_interfaces
    if unsupported != [], do: raise(ArgumentError, "unsupported Slang interfaces: #{inspect(unsupported)}")
    interfaces
  end

  defp normalize_interfaces!(other),
    do: raise(ArgumentError, ":interfaces must be a keyword list, got: #{inspect(other)}")

  defp emit_table_op_ast(
         op_name,
         {op_specs, res_specs, attr_specs},
         {op_names, res_names, attr_names},
         merged_opts,
         source
       ) do
    name = Atom.to_string(op_name)
    {op_names, res_names, attr_names, region_names} = uniquify_declaration_names(op_names, res_names, attr_names, [])

    creator_opts = [
      return_op: :results,
      need_variadicity: true,
      source: source,
      argument_names: op_names,
      result_names: res_names,
      attribute_names: attr_names,
      region_names: region_names
    ]

    traits = Beaver.MLIR.Trait.normalize!(merged_opts[:traits])
    interfaces = normalize_interfaces!(merged_opts[:interfaces])
    spec = {name, op_specs, res_specs, attr_specs, creator_opts}

    quote do
      Module.put_attribute(__MODULE__, :__slang__operation__, unquote(name))
      @__slang__creator__ {:table_op, __MODULE__, unquote(Macro.escape(spec))}
      unquote_splicing(emit_op_meta_attrs_ast(:operation, name, merged_opts, traits, interfaces))
    end
  end

  defp emit_op_meta_attrs_ast(op, name, opts, traits, interfaces) do
    meta =
      if op == :operation do
        [
          quote do
            @__slang__op_meta__ {unquote(name), unquote(opts[:layer]),
                                 Beaver.Slang.__normalize_op_metadata__!(unquote(opts[:metadata]))}
          end
        ]
      else
        []
      end

    extras =
      for {key, values} <- [__slang__trait__: traits, __slang__interface__: interfaces], values != [] do
        quote(do: Module.put_attribute(__MODULE__, unquote(key), {unquote(name), unquote(values)}))
      end

    canonicalizer =
      if op == :operation and not is_nil(opts[:canonicalize]) do
        [
          quote do
            @__slang__canonicalizer__ {unquote(name),
                                       Beaver.Slang.__normalize_canonicalizer__!(unquote(opts[:canonicalize]))}
          end
        ]
      else
        []
      end

    meta ++ extras ++ canonicalizer
  end

  defp split_table_named_items(items, explicit_names) do
    if items != [] and named_value_keyword?(items) do
      if explicit_names, do: raise(ArgumentError, "cannot combine named defops items with explicit *_names option")
      {:named, Enum.map(items, &elem(&1, 1)), Enum.map(items, &elem(&1, 0))}
    else
      {:positional, items, explicit_names}
    end
  end

  defp compile_table_items(items, explicit_names, prefix, local_elements) do
    {raw_specs, names} =
      case split_table_named_items(items, explicit_names) do
        {:named, vals, keys} ->
          {vals, Enum.map(keys, &normalize_name!/1)}

        {:positional, vals, nil} ->
          {vals, Enum.with_index(vals, fn _, i -> "#{prefix}_#{i + 1}" end) |> uniquify_names()}

        {:positional, vals, names} ->
          {vals, normalize_names!(vals, names, prefix)}
      end

    case compile_table_constraint_list(raw_specs, local_elements) do
      {:ok, specs} -> {:ok, specs, names}
      :fallback -> :fallback
    end
  end

  defp compile_table_attrs(attrs, local_elements) do
    names = Enum.map(attrs, fn {k, _} -> normalize_name!(k) end)
    raw_specs = Enum.map(attrs, &elem(&1, 1))

    case compile_table_constraint_list(raw_specs, local_elements) do
      {:ok, specs} -> {:ok, specs, names}
      :fallback -> :fallback
    end
  end

  defp compile_table_constraint_list(list, local_elements) do
    Enum.reduce_while(list, {:ok, []}, fn item, {:ok, acc} ->
      case compile_table_constraint(item, local_elements) do
        {:ok, spec} -> {:cont, {:ok, [spec | acc]}}
        :fallback -> {:halt, :fallback}
      end
    end)
    |> case do
      {:ok, rev} -> {:ok, Enum.reverse(rev)}
      :fallback -> :fallback
    end
  end

  defp compile_table_constraint(:any, _local), do: {:ok, :any}
  defp compile_table_constraint(type, _local) when type in @table_builtin_types, do: {:ok, {:builtin_type, type}}
  defp compile_table_constraint(pin, _local) when is_atom(pin) and pin not in [true, false, nil], do: {:ok, {:pin, pin}}
  defp compile_table_constraint({:pin, pin}, _local) when is_atom(pin), do: {:ok, {:pin, pin}}
  defp compile_table_constraint({:type, str}, _local) when is_binary(str), do: {:ok, {:type, str}}

  defp compile_table_constraint(str, _local) when is_binary(str) do
    if String.starts_with?(str, ["#", "!"]) and not String.contains?(str, "<"),
      do: {:ok, {:base_name, str}},
      else: {:ok, {:type, str}}
  end

  defp compile_table_constraint({tag, inner}, local) when tag in @variadic_tags do
    with {:ok, spec} <- compile_table_constraint(inner, local), do: {:ok, {tag, spec}}
  end

  defp compile_table_constraint({:base, str}, _local) when is_binary(str), do: {:ok, {:base_name, str}}

  defp compile_table_constraint({:base, {name, _, args}}, local) when is_atom(name) and is_list(args) do
    s = Atom.to_string(name)
    if MapSet.member?(local, s), do: {:ok, {:base_ref, s}}, else: :fallback
  end

  defp compile_table_constraint({comb, list}, local) when comb in [:any_of, :all_of] and is_list(list) do
    with {:ok, specs} <- compile_table_constraint_list(list, local), do: {:ok, {comb, specs}}
  end

  defp compile_table_constraint({:is, inner}, local) do
    case compile_table_constraint(inner, local) do
      {:ok, spec} when elem(spec, 0) in [:builtin_type, :type] -> {:ok, {:is, spec}}
      _ -> :fallback
    end
  end

  defp compile_table_constraint(_other, _local), do: :fallback

  defp expand_table_op!(entry, shared_opts) do
    {op_name, operands, results, attributes, op_opts} = unpack_table_op!(entry)
    merged_opts = merge_table_op_opts(shared_opts, op_opts)
    {operand_asts, explicit_op_names} = expand_table_items!(operands, merged_opts[:operand_names])
    {result_asts, explicit_res_names} = expand_table_items!(results, merged_opts[:result_names])

    attr_asts =
      Enum.map(attributes || [], fn {k, v} ->
        {if(is_atom(k), do: k, else: String.to_atom(to_string(k))), expand_table_constraint(v)}
      end)

    call_ast = {op_name, [], operand_asts}

    defop_opts =
      merged_opts
      |> Keyword.put(:results, result_asts)
      |> maybe_put_kw(:operand_names, explicit_op_names)
      |> maybe_put_kw(:result_names, explicit_res_names)
      |> maybe_put_kw(:attributes, if(attr_asts == [], do: merged_opts[:attributes], else: attr_asts))

    quote(do: Beaver.Slang.defop(unquote(call_ast), unquote(defop_opts)))
  end

  defp merge_table_op_opts(shared_opts, op_opts) do
    merged = Keyword.merge(shared_opts, op_opts)

    case {shared_opts[:metadata], op_opts[:metadata]} do
      {s_meta, o_meta} when not is_nil(s_meta) and not is_nil(o_meta) ->
        Keyword.put(merged, :metadata, quote(do: Map.merge(Map.new(unquote(s_meta)), Map.new(unquote(o_meta)))))

      _ ->
        merged
    end
  end

  defp maybe_put_kw(kw, _key, nil), do: kw
  defp maybe_put_kw(kw, key, val), do: Keyword.put(kw, key, val)
  defp unpack_table_op!({:{}, _, fields}), do: unpack_table_op!(List.to_tuple(fields))
  defp unpack_table_op!({:%{}, _, kvs}), do: unpack_table_op!(kvs)

  defp unpack_table_op!(tuple) when is_tuple(tuple) and tuple_size(tuple) in 3..5 do
    [name, operands, results | tail] = Tuple.to_list(tuple)
    [attributes, opts | _] = tail ++ [[], []]
    {to_op_atom!(name), operands, results, attributes, opts}
  end

  defp unpack_table_op!(%{} = map), do: unpack_table_op!(Map.to_list(map))

  defp unpack_table_op!(kw) when is_list(kw) do
    {to_op_atom!(Keyword.fetch!(kw, :name)), Keyword.get(kw, :operands, []), Keyword.get(kw, :results, []),
     Keyword.get(kw, :attributes, []), Keyword.drop(kw, [:name, :operands, :results, :attributes])}
  end

  defp unpack_table_op!(other),
    do: raise(ArgumentError, "invalid Slang defops specification: #{inspect(other)}")

  defp to_op_atom!(a) when is_atom(a), do: a
  defp to_op_atom!(s) when is_binary(s) and s != "", do: String.to_atom(s)

  defp expand_table_items!(items, explicit_names) when is_list(items) do
    case split_table_named_items(items, explicit_names) do
      {:named, vals, keys} -> {Enum.map(vals, &expand_table_constraint/1), Enum.map(keys, &to_string/1)}
      {:positional, vals, names} -> {Enum.map(vals, &expand_table_constraint/1), names}
    end
  end

  defp expand_table_constraint(:any), do: quote(do: Beaver.Slang.any())

  defp expand_table_constraint(type) when type in @table_builtin_types,
    do: quote(do: Beaver.MLIR.Type.unquote(type)())

  defp expand_table_constraint(pin) when is_atom(pin) and pin not in [true, false, nil],
    do: expand_table_constraint({:pin, pin})

  defp expand_table_constraint({:pin, pin}) when is_atom(pin), do: {:^, [], [{pin, [], nil}]}
  defp expand_table_constraint({:type, str}) when is_binary(str), do: quote(do: Beaver.MLIR.Type.get(unquote(str)))

  defp expand_table_constraint(str) when is_binary(str) do
    if String.starts_with?(str, ["#", "!"]) and not String.contains?(str, "<"),
      do: quote(do: Beaver.Slang.base(unquote(str))),
      else: quote(do: Beaver.MLIR.Type.get(unquote(str)))
  end

  defp expand_table_constraint({tag, inner}) when tag in @variadic_tags do
    expanded = expand_table_constraint(inner)
    quote(do: Beaver.Slang.unquote(tag)(unquote(expanded)))
  end

  defp expand_table_constraint({:base, inner}), do: quote(do: Beaver.Slang.base(unquote(inner)))

  defp expand_table_constraint({comb, list}) when comb in [:any_of, :all_of] and is_list(list) do
    expanded = Enum.map(list, &expand_table_constraint/1)
    quote(do: Beaver.Slang.unquote(comb)(unquote(expanded)))
  end

  defp expand_table_constraint({:is, inner}), do: quote(do: Beaver.Slang.is(unquote(inner)))
  defp expand_table_constraint(ast), do: ast
end
