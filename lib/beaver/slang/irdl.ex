defmodule Beaver.Slang.IRDL do
  @moduledoc """
  IRDL schema emission, constraint construction, bytecode caching, and runtime
  dialect loading for `Beaver.Slang`.
  """

  use Beaver
  alias Beaver.MLIR.{Attribute, CAPI, Dialect.IRDL, StringRef}
  alias Beaver.{Deferred, Native}

  @variadic_tags [:variadic, :optional, :single]

  @doc false
  def create_constraint({variadic_tag, v}, opts) when variadic_tag in @variadic_tags,
    do: {variadic_tag, create_constraint(v, opts)}

  def create_constraint(%MLIR.Value{} = v, _opts), do: v
  def create_constraint(t, opts), do: create_is(t, opts)

  @doc false
  def create_any(opts) do
    Deferred.from_opts(opts, fn ctx ->
      mlir ctx: ctx, ip: Deferred.fetch_insertion_point(opts) do
        loc = constraint_location(opts, ctx)
        IRDL.any(loc) >>> ~t{!irdl.attribute}
      end
    end)
  end

  @doc false
  def create_is(t, opts) do
    Deferred.from_opts(opts, fn ctx ->
      mlir ctx: ctx, ip: Deferred.fetch_insertion_point(opts) do
        loc = constraint_location(opts, ctx)
        IRDL.is([loc, expected: t]) >>> ~t{!irdl.attribute}
      end
    end)
  end

  @doc false
  def create_combine(kind, types, opts) when kind in [:any_of, :all_of] do
    Deferred.from_opts(opts, fn ctx ->
      ip = Deferred.fetch_insertion_point(opts)
      loc = constraint_location(opts, ctx)
      local = [ctx: ctx, ip: ip, loc: loc]
      constraints = for type <- types, do: create_constraint(type, local)

      mlir ctx: ctx, ip: ip do
        case kind do
          :any_of -> IRDL.any_of([loc | constraints]) >>> ~t{!irdl.attribute}
          :all_of -> IRDL.all_of([loc | constraints]) >>> ~t{!irdl.attribute}
        end
      end
    end)
  end

  @doc false
  def create_base({:parametric, symbol, _values, _element}, opts), do: create_base({:base_ref, symbol}, opts)
  def create_base(name, opts) when is_binary(name), do: create_base({:base_name, Attribute.string(name)}, opts)

  def create_base({key, value}, opts) when key in [:base_ref, :base_name] do
    Deferred.from_opts(opts, fn ctx ->
      mlir ctx: ctx, ip: Deferred.fetch_insertion_point(opts) do
        loc = constraint_location(opts, ctx)
        IRDL.base([loc, {key, Deferred.resolve(value, ctx)}]) >>> ~t{!irdl.attribute}
      end
    end)
  end

  @doc false
  def create_parametric({:parametric, symbol, values, _}, opts) do
    Deferred.from_opts(opts, fn ctx ->
      mlir ctx: ctx, ip: Deferred.fetch_insertion_point(opts) do
        loc = constraint_location(opts, ctx)
        IRDL.parametric([loc | values], base_type: symbol) >>> ~t{!irdl.attribute}
      end
    end)
  end

  def create_parametric(v, _opts), do: v

  @doc false
  def create_constrained_element(element, dialect, name, params, opts \\ []) do
    Deferred.from_opts(opts, fn ctx ->
      params =
        params
        |> Enum.map(&Deferred.resolve(&1, ctx))
        |> Enum.map(fn
          %MLIR.Type{} = t -> Attribute.type(t)
          %Attribute{} = a -> a
        end)
        |> Attribute.array(ctx: ctx)

      apply(
        CAPI,
        case element do
          :attribute -> :beaverIRDLGetDefinedAttr
          :type -> :beaverIRDLGetDefinedType
        end,
        [StringRef.arg(dialect), StringRef.arg(name), params]
      )
    end)
  end

  @doc false
  def constraint_location(opts, ctx), do: opts[:loc] || source_location(opts, ctx)

  @doc false
  def gen_region(regions, block, ctx, loc), do: regions |> List.wrap() |> Enum.map(&do_gen_region(&1, block, ctx, loc))

  @doc false
  # Build constraint groups in an owned region, then attach the enclosing IRDL declaration.
  def run_creator(name, op, args_op, constrain_f, opts) do
    Deferred.from_opts(opts, fn ctx ->
      location = source_location(opts, ctx)
      region = MLIR.Region.create()
      block = MLIR.Block.create()
      MLIR.Region.append(region, block)
      local = [ctx: ctx, ip: block, loc: location]

      try do
        {args, ret, attributes, regions} = constrain_f.(block, ctx)

        groups = [
          {args_op, args, opts[:argument_names], opts},
          {opts[:return_op], ret, opts[:result_names], opts},
          {:attributes, attributes, opts[:attribute_names], []},
          {:regions, regions, opts[:region_names], []}
        ]

        for {group, descriptors, names, variadic_opts} <- groups,
            values = strip_variadicity(descriptors),
            values != [] do
          if is_nil(group), do: raise(CaseClauseError, term: {group, descriptors, values})
          values = if group == opts[:return_op], do: Enum.map(values, &create_constraint(&1, local)), else: values
          emit_declaration(group, values, names, local, get_variadicity(descriptors, variadic_opts))
        end
      catch
        kind, reason ->
          MLIR.Region.destroy(region)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end

      emit_declaration(op, [region], [], Keyword.put(local, :ip, Deferred.fetch_insertion_point(opts)),
        sym_name: Attribute.string(name, ctx: ctx)
      )
    end)
  end

  @doc false
  def create_dialect(name, creators, opts) do
    Deferred.from_opts(opts, fn ctx ->
      mlir ctx: ctx do
        module do
          IRDL.dialect sym_name: ~a/#{name}/s do
            region do
              block _dialect() do
                for creator <- creators do
                  run_dialect_creator(creator, ctx: Beaver.Env.context(), ip: Beaver.Env.block())
                end
              end
            end
          end >>> []
        end
      end
    end)
  end

  @doc false
  def run_table_op(mod, {name, op_specs, res_specs, attr_specs, creator_opts}, opts) do
    run_creator(
      name,
      :operation,
      :operands,
      fn block, ctx ->
        loc = constraint_location(creator_opts, ctx)
        env = [ip: block, ctx: ctx, loc: loc]
        args = Enum.map(op_specs, &eval_table_constraint(&1, mod, env))
        rets = Enum.map(res_specs, &eval_table_constraint(&1, mod, env))
        attrs = Enum.map(attr_specs, &eval_table_constraint(&1, mod, env))
        {args, rets, attrs, []}
      end,
      opts ++ creator_opts
    )
  end

  @doc """
  Loads a Slang dialect module into an MLIR context, caching verified IRDL bytecode per
  compiled module MD5 and attaching declared traits and external interfaces.
  """
  def load(ctx, mod) when is_atom(mod) do
    dialect_name = mod.__slang_dialect_name__()

    if dynamic_dialect_loaded?(ctx, dialect_name) do
      CAPI.beaverLogicalResultSuccess()
    else
      bytecode = cached_irdl_bytecode(mod)
      result = load_cached_irdl(ctx, bytecode)

      if MLIR.LogicalResult.success?(result) do
        Beaver.MLIR.Trait.attach_all(ctx, dialect_name, mod.__slang_traits__())
        Beaver.MLIR.ExternalInterface.attach_all(ctx, dialect_name, mod.__slang_interfaces__())
        Beaver.MLIR.Canonicalization.attach_all(ctx, dialect_name, mod.__slang_canonicalizers__())
      end

      result
    end
  end

  @doc false
  def with_verified_irdl_module(mod, fun) do
    MLIR.Context.with_context(fn ctx ->
      mod
      |> apply(:__slang_dialect__, [ctx])
      |> Beaver.MLIR.Transform.canonicalize()
      |> Beaver.Composer.run!()
      |> MLIR.verify!()
      |> MLIR.Module.with_module(fun)
    end)
  end

  @doc false
  def fetch_revision(key, revision, build) do
    cache_key = {__MODULE__, key}
    cache_rev = {__MODULE__.__info__(:md5), revision}

    case :persistent_term.get(cache_key, nil) do
      {^cache_rev, value} -> value
      _ -> tap(build.(), &:persistent_term.put(cache_key, {cache_rev, &1}))
    end
  end

  defp emit_declaration(op, values, names, opts, extra) do
    n = Enum.count(values, &match?(%MLIR.Value{}, &1))

    if length(names) != n,
      do: raise(ArgumentError, "#{op} declares #{length(names)} names for #{n} constraints: #{inspect(names)}")

    key = if op == :attributes, do: :attributeValueNames, else: :names

    attributes =
      if op in [:operands, :results, :parameters, :regions, :attributes],
        do: [{key, Attribute.array(Enum.map(names, &Attribute.string/1))}],
        else: []

    MLIR.Operation.create(%Beaver.SSA{
      op: "irdl.#{op}",
      arguments: values ++ attributes ++ extra,
      ctx: opts[:ctx],
      ip: opts[:ip],
      loc: opts[:loc]
    })
  end

  defp get_variadicity(values, opts) do
    if opts[:need_variadicity] do
      tags =
        Enum.map(List.wrap(values), fn
          {tag, _} when tag in @variadic_tags -> %{single: 0, optional: 1, variadic: 2}[tag]
          _ -> 0
        end)

      data = Native.array(tags, Native.I32)
      [variadicity: Deferred.defer(&CAPI.beaverIRDLVariadicityArrayAttrGet(&1, length(tags), data))]
    else
      []
    end
  end

  defp strip_variadicity(values) do
    values
    |> List.wrap()
    |> Enum.map(fn
      {variadic_tag, v} when variadic_tag in @variadic_tags -> v
      v -> v
    end)
  end

  defp source_location(opts, ctx) do
    case opts[:source] do
      %{file: file, line: line} -> Deferred.resolve(MLIR.Location.file(name: file, line: line), ctx)
      _ -> Deferred.resolve(MLIR.Location.unknown(), ctx)
    end
  end

  defp normalize_region_descriptor(:any), do: %{args: nil, size: nil}
  defp normalize_region_descriptor({:sized, size}) when is_integer(size) and size > 0, do: %{args: nil, size: size}

  defp normalize_region_descriptor({:region, opts}) when is_list(opts) do
    opts = Keyword.validate!(opts, [:args, :size])
    args = if is_nil(opts[:args]), do: nil, else: List.wrap(opts[:args])
    size = opts[:size]

    unless is_nil(size) or (is_integer(size) and size > 0),
      do: raise(ArgumentError, "expected region size to be a positive integer, got: #{inspect(size)}")

    %{args: args, size: size}
  end

  defp build_region_arguments(%{args: args, size: size}, block, ctx, loc) do
    constrained_args? = not is_nil(args)
    args = for arg <- args || [], do: create_constraint(arg, ip: block, ctx: ctx, loc: loc)

    attrs =
      if is_nil(size), do: [], else: [numberOfBlocks: Deferred.resolve(Attribute.integer(MLIR.Type.i32(), size), ctx)]

    attrs =
      if constrained_args?, do: attrs ++ [constrainedArguments: Deferred.resolve(Attribute.unit(), ctx)], else: attrs

    args ++ attrs
  end

  defp do_gen_region(region, block, ctx, loc) do
    region_args = region |> normalize_region_descriptor() |> build_region_arguments(block, ctx, loc)

    %Beaver.SSA{
      arguments: region_args,
      results: [Deferred.resolve(~t{!irdl.region}, ctx)],
      ip: block,
      ctx: ctx,
      loc: loc,
      evaluator: &MLIR.Operation.eval_ssa/1
    }
    |> IRDL.region()
  end

  defp run_dialect_creator({:table_op, m, spec}, local_opts), do: run_table_op(m, spec, local_opts)
  defp run_dialect_creator({_type, m, f}, local_opts), do: apply(m, f, [local_opts])

  defp eval_table_constraint(:any, _mod, env), do: create_any(env)

  defp eval_table_constraint({:builtin_type, type}, _mod, env),
    do: create_constraint(apply(MLIR.Type, type, []), env)

  defp eval_table_constraint({:pin, atom}, mod, env),
    do: apply(mod, String.to_atom("alias_" <> Atom.to_string(atom)), [env])

  defp eval_table_constraint({:type, str}, _mod, env), do: create_constraint(MLIR.Type.get(str), env)
  defp eval_table_constraint({:base_name, str}, _mod, env), do: create_base(str, env)

  defp eval_table_constraint({:base_ref, elem_name}, mod, env) do
    sym = Attribute.symbol_ref(mod.__slang_dialect_name__(), [elem_name])
    create_base({:base_ref, sym}, env)
  end

  defp eval_table_constraint({tag, inner}, mod, env) when tag in @variadic_tags,
    do: {tag, eval_table_constraint(inner, mod, env)}

  defp eval_table_constraint({comb, list}, mod, env) when comb in [:any_of, :all_of],
    do: create_combine(comb, Enum.map(list, &eval_table_constraint(&1, mod, env)), env)

  defp eval_table_constraint({:is, {:builtin_type, type}}, _mod, env),
    do: create_is(apply(MLIR.Type, type, []), env)

  defp eval_table_constraint({:is, {:type, str}}, _mod, env),
    do: create_is(MLIR.Type.get(str), env)

  defp cached_irdl_bytecode(mod) do
    fetch_revision({:irdl_bytecode, mod}, mod.__info__(:md5), fn ->
      with_verified_irdl_module(mod, &MLIR.Bytecode.write!/1)
    end)
  end

  defp load_cached_irdl(ctx, bytecode) do
    mod = CAPI.mlirModuleCreateParse(ctx, StringRef.arg(bytecode))
    if MLIR.null?(mod), do: raise(ArgumentError, "failed to parse cached IRDL bytecode")
    Native.with_resource(mod, &MLIR.Module.destroy/1, &CAPI.mlirLoadIRDLDialects/1)
  end

  defp dynamic_dialect_loaded?(ctx, dialect_name) do
    dialect = CAPI.mlirContextGetLoadedDialect(ctx, StringRef.arg(dialect_name))

    if CAPI.beaverIsNullDialect(dialect) |> Beaver.Native.to_term() do
      false
    else
      unless CAPI.mlirDialectIsAExtensibleDialect(dialect) |> Beaver.Native.to_term() do
        raise ArgumentError,
              "cannot load Slang dialect #{inspect(dialect_name)}: " <>
                "a non-extensible dialect with that namespace is already loaded"
      end

      true
    end
  end
end
