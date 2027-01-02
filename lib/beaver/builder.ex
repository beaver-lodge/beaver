defmodule Beaver.Builder do
  @moduledoc """
  Explicit, macro-free builder for MLIR modules, regions, blocks, and operations.

  Unlike the `Beaver.mlir/2` macro, `Beaver.Builder` threads `%Beaver.Builder{}`
  explicitly without `Kernel.var!` scope injection. Helper functions can be split
  and composed normally, gradual type checking sees plain function calls, and
  `strict?: true` validates operation arguments against `Beaver.MLIR.ODS.Dump`
  before calling MLIR CAPI.

  ## Example

      MLIR.Context.with_context(fn ctx ->
        Beaver.Builder.with_module(ctx, fn b, mod ->
          c = Beaver.Builder.op(b, "arith.constant", attrs: [value: {:i32, 40}], results: [:i32])
          _sum = Beaver.Builder.op(b, "arith.addi", operands: [c, c], results: [:i32])
          mod |> MLIR.verify!() |> MLIR.to_string()
        end)
      end)
  """

  alias Beaver.MLIR
  alias Beaver.MLIR.{Block, Context, Location, Module, ODS, Operation, PatternRewriter, Region, RewriterBase}

  @enforce_keys [:ctx]
  defstruct [:ctx, :ip, :loc, strict?: false]

  @type insertion_point() :: Block.t() | PatternRewriter.t() | RewriterBase.t() | nil
  @type op_target() :: String.t() | (-> String.t())
  @type return_mode() :: :auto | :op | :values | :both

  @type t() :: %__MODULE__{
          ctx: Context.t(),
          ip: insertion_point(),
          loc: Location.t() | nil,
          strict?: boolean()
        }

  @doc """
  Creates a new builder bound to `ctx` and an optional insertion point `ip`.

  Options:
  - `:loc` - default `MLIR.Location` or location source for created operations.
  - `:strict?` - when `true`, validates operands, results, and regions against `Beaver.MLIR.ODS.Dump`
    before constructing an operation (default `false`).
  """
  @spec new(Context.t(), insertion_point(), keyword()) :: t()
  def new(%Context{} = ctx, ip \\ nil, opts \\ []) when is_list(opts) do
    opts = Keyword.validate!(opts, loc: nil, strict?: false)
    validate_ip!(ip)
    strict? = Keyword.fetch!(opts, :strict?)
    unless is_boolean(strict?), do: raise(ArgumentError, ":strict? must be a boolean, got: #{inspect(strict?)}")

    loc = resolve_optional_loc(ctx, Keyword.fetch!(opts, :loc))
    %__MODULE__{ctx: ctx, ip: ip, loc: loc, strict?: strict?}
  end

  @doc "Returns a builder updated with insertion point `ip`."
  @spec at(t(), insertion_point()) :: t()
  def at(%__MODULE__{} = builder, ip) do
    validate_ip!(ip)
    %__MODULE__{builder | ip: ip}
  end

  @doc "Returns a builder updated with default location `loc`."
  @spec with_location(t(), Location.source() | nil) :: t()
  def with_location(%__MODULE__{ctx: ctx} = builder, loc) do
    %__MODULE__{builder | loc: resolve_optional_loc(ctx, loc)}
  end

  @doc "Enables or disables strict ODS pre-validation on `builder`."
  @spec strict(t(), boolean()) :: t()
  def strict(%__MODULE__{} = builder, enabled \\ true) when is_boolean(enabled) do
    %__MODULE__{builder | strict?: enabled}
  end

  @doc """
  Creates an empty `MLIR.Module`, invokes `fun` with a builder positioned at the
  module body block, and returns the module.

  `fun` may have arity 1 (`fn builder -> ... end`) or arity 2 (`fn builder, module -> ... end`).
  If `fun` raises, the created module is destroyed automatically.
  """
  @spec module(Context.t(), keyword(), (t() -> any()) | (t(), Module.t() -> any())) :: Module.t()
  def module(%Context{} = ctx, opts \\ [], fun) when is_list(opts) and (is_function(fun, 1) or is_function(fun, 2)) do
    mod = Module.empty(ctx: ctx, location: opts[:loc])
    builder = new(ctx, Module.body(mod), Keyword.take(opts, [:loc, :strict?]))

    try do
      invoke_module_fun(fun, builder, mod)
      mod
    rescue
      exception ->
        Module.destroy(mod)
        reraise exception, __STACKTRACE__
    end
  end

  @doc """
  Creates an empty `MLIR.Module`, runs `fun.(builder, module)` (or `fun.(builder)`),
  destroys the module afterward, and returns `fun`'s return value.
  """
  @spec with_module(Context.t(), keyword(), (t() -> result) | (t(), Module.t() -> result)) :: result when result: var
  def with_module(%Context{} = ctx, opts \\ [], fun)
      when is_list(opts) and (is_function(fun, 1) or is_function(fun, 2)) do
    mod = Module.empty(ctx: ctx, location: opts[:loc])
    builder = new(ctx, Module.body(mod), Keyword.take(opts, [:loc, :strict?]))

    Module.with_module(mod, fn m ->
      invoke_module_fun(fun, builder, m)
    end)
  end

  @doc """
  Creates a detached `MLIR.Region`, populates it via `fun`, and returns the region.

  `fun` may accept `(builder, region)` or `(region)`. If `fun` raises, the region
  is destroyed before re-raising.
  """
  @spec region(t(), (t(), Region.t() -> any()) | (Region.t() -> any())) :: Region.t()
  def region(%__MODULE__{} = builder, fun) when is_function(fun, 1) or is_function(fun, 2) do
    reg = Region.create()

    try do
      if is_function(fun, 2), do: fun.(builder, reg), else: fun.(reg)
      reg
    rescue
      exception ->
        Region.destroy(reg)
        reraise exception, __STACKTRACE__
    end
  end

  @doc """
  Appends a block with `arg_types` to `region`, invokes `fun` with a builder
  positioned inside that block, and returns the block.

  `fun` may accept `(block_builder, block_args)` or `(block_builder)`.
  """
  @spec block(t(), Region.t(), [Block.arg()], (t(), [MLIR.Value.t()] -> any()) | (t() -> any())) :: Block.t()
  def block(%__MODULE__{ctx: ctx, loc: loc} = builder, %Region{} = reg, arg_types \\ [], fun)
      when is_list(arg_types) and (is_function(fun, 1) or is_function(fun, 2)) do
    block_opts = [ctx: ctx] ++ if(loc, do: [location: loc], else: [])
    blk = Region.append_block(reg, arg_types, block_opts)
    block_builder = at(builder, blk)

    if is_function(fun, 2) do
      fun.(block_builder, Block.arguments(blk))
    else
      fun.(block_builder)
    end

    blk
  end

  @doc """
  Creates and inserts an MLIR operation without macros.

  `op_name` may be a fully-qualified operation name string (such as `"arith.addi"`)
  or a 0-arity dialect function (such as `&Beaver.MLIR.Dialect.Arith.addi/0`).

  Options:
  - `:operands` - positional list of values or keyword list of named operands.
  - `:attrs` - keyword list of attributes, types, strings, or changeset shorthands (e.g. `{:i32, 42}`).
  - `:results` - list of types/shorthands, single type/shorthand, or `:infer`.
  - `:successors` - list of successor blocks or `{block, args}` tuples.
  - `:regions` - list of `%MLIR.Region{}` or region callbacks `(builder, region) -> any()` / `(region) -> any()`.
  - `:loc` - overrides the builder's default location.
  - `:return` - `:auto` (default), `:op`, `:values`, or `:both` (`{op, values}`).
  - `:strict?` - overrides the builder's `strict?` flag for this call.
  """
  @spec op(t(), op_target(), keyword()) ::
          Operation.t() | MLIR.Value.t() | [MLIR.Value.t()] | {Operation.t(), [MLIR.Value.t()]}
  def op(%__MODULE__{} = builder, op_target, opts \\ []) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        operands: [],
        attrs: [],
        results: [],
        successors: [],
        regions: [],
        loc: nil,
        return: :auto,
        strict?: builder.strict?
      )

    op_name = resolve_op_name!(op_target)
    operands = List.wrap(opts[:operands])
    attrs = opts[:attrs]
    results = normalize_results_opt(opts[:results])
    successors = List.wrap(opts[:successors])
    region_specs = List.wrap(opts[:regions])
    return_mode = validate_return_mode!(opts[:return])

    unless Keyword.keyword?(attrs), do: raise(ArgumentError, ":attrs must be a keyword list, got: #{inspect(attrs)}")

    if opts[:strict?], do: validate_ods!(op_name, operands, results, region_specs)

    built_regions = build_regions(builder, region_specs)
    loc = resolve_op_loc(builder, opts[:loc])

    ssa = %Beaver.SSA{
      op: op_name,
      arguments: operands ++ attrs ++ successors ++ built_regions,
      results: List.wrap(results),
      ip: builder.ip,
      ctx: builder.ctx,
      loc: loc
    }

    created = Operation.create(ssa)
    format_return(created, return_mode)
  end

  defp invoke_module_fun(fun, builder, mod) when is_function(fun, 2), do: fun.(builder, mod)
  defp invoke_module_fun(fun, builder, _mod) when is_function(fun, 1), do: fun.(builder)

  defp validate_ip!(nil), do: :ok
  defp validate_ip!(%Block{}), do: :ok
  defp validate_ip!(%PatternRewriter{}), do: :ok
  defp validate_ip!(%RewriterBase{}), do: :ok

  defp validate_ip!(other),
    do: raise(ArgumentError, "invalid insertion point: #{inspect(other)}")

  defp resolve_optional_loc(_ctx, nil), do: nil
  defp resolve_optional_loc(ctx, loc), do: Location.resolve(loc, ctx)

  defp resolve_op_loc(%__MODULE__{ctx: ctx, loc: default_loc}, nil),
    do: default_loc || Location.unknown(ctx: ctx)

  defp resolve_op_loc(%__MODULE__{ctx: ctx}, loc), do: Location.resolve(loc, ctx)

  defp resolve_op_name!(name) when is_binary(name), do: name
  defp resolve_op_name!(fun) when is_function(fun, 0), do: fun.()

  defp resolve_op_name!(other),
    do: raise(ArgumentError, "op target must be a binary name or 0-arity dialect function, got: #{inspect(other)}")

  defp normalize_results_opt(:infer), do: :infer
  defp normalize_results_opt(results), do: List.wrap(results)

  defp validate_return_mode!(mode) when mode in [:auto, :op, :values, :both], do: mode

  defp validate_return_mode!(other),
    do: raise(ArgumentError, "invalid :return mode #{inspect(other)}, expected :auto, :op, :values, or :both")

  defp validate_ods!(op_name, operands, results, region_specs) do
    case ODS.Dump.validate_args(op_name, %{operands: operands, results: results, regions: region_specs}) do
      {:ok, _} ->
        :ok

      {:error, issues} ->
        hint = ODS.Dump.format_hint(op_name)
        details = Enum.map_join(issues, "\n", &"  - #{JSON.encode!(&1)}")
        msg = "strict ODS validation failed for #{op_name}:\n#{details}"
        msg = if hint, do: msg <> "\n\nODS schema hint:\n" <> hint, else: msg
        raise ArgumentError, msg
    end
  end

  defp build_regions(builder, region_specs) do
    {regions, _owned} =
      Enum.reduce(region_specs, {[], []}, fn spec, {acc, owned} ->
        build_region_entry(builder, spec, acc, owned)
      end)

    Enum.reverse(regions)
  end

  defp build_region_entry(builder, spec, acc, owned) do
    case spec do
      %Region{} = reg ->
        {[reg | acc], owned}

      fun when is_function(fun, 1) or is_function(fun, 2) ->
        reg = region(builder, fun)
        {[reg | acc], [reg | owned]}

      other ->
        raise ArgumentError, "invalid region specification: #{inspect(other)}"
    end
  rescue
    exception ->
      Enum.each(owned, &Region.destroy/1)
      reraise exception, __STACKTRACE__
  end

  defp format_return(op, :op), do: op
  defp format_return(op, :values), do: op |> Operation.results() |> Enum.to_list()
  defp format_return(op, :both), do: {op, op |> Operation.results() |> Enum.to_list()}

  defp format_return(op, :auto) do
    case op |> Operation.results() |> Enum.to_list() do
      [] -> op
      [single] -> single
      many -> many
    end
  end
end
