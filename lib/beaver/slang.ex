defmodule Beaver.Slang do
  @moduledoc """
  Defines extensible MLIR dialects in Elixir and compiles their schemas to
  [IRDL](https://mlir.llvm.org/docs/Dialects/IRDL/).

  Slang supports named type and attribute parameters, named operation operands, results, attributes and regions,
  reusable constraints, `any_of`, `all_of` and `base` constraints, and optional or variadic operands and results.
  Built-in and callback-backed custom operation traits can be attached when the dialect is loaded.

  Schema construction and runtime interface attachment are separate: `__slang_dialect__/1` builds the inspectable
  IRDL module, while `load/2` verifies and registers that module before attaching traits. See the [Slang
  guide](slang.html) for a complete dialect and the supported syntax.
  """

  alias Beaver.MLIR
  alias Beaver.Slang.{DSL, IRDL, Layers}

  @callback __slang_dialect__(ctx :: Beaver.MLIR.Context.t()) :: Beaver.MLIR.Module.t()
  @callback __slang_traits__() :: [{String.t(), [Beaver.MLIR.Trait.declaration()]}]
  @callback __slang_interfaces__() :: [{String.t(), keyword()}]
  @callback __slang_canonicalizers__() :: [{String.t(), Beaver.MLIR.Canonicalization.declaration()}]
  @callback __slang_dialect_name__() :: String.t()
  @callback __slang_schema_digest__() :: String.t()

  @doc "Registers the dialect declarations and imports the Slang macros."
  defmacro __using__(opts) do
    name = opts |> Keyword.fetch!(:name)

    quote do
      @behaviour Beaver.Slang
      @before_compile Beaver.Slang
      import Beaver.Slang, only: :macros
      @__slang_dialect_name__ unquote(name)
      for kind <- ~w(operation creator type trait interface canonicalizer op_meta) do
        Module.register_attribute(__MODULE__, String.to_atom("__slang__#{kind}__"), accumulate: true)
      end
    end
  end

  @doc false
  defmacro __before_compile__(env) do
    attrs = &Elixir.Module.get_attribute(env.module, &1)
    dialect = attrs.(:__slang_dialect_name__)
    ops = Enum.reverse(attrs.(:__slang__operation__) || [])
    metadata = Enum.reverse(attrs.(:__slang__op_meta__) || [])
    introspection = DSL.introspection_ast(dialect, ops, metadata)

    quote do
      @doc false
      def __slang_dialect__(ctx),
        do: Beaver.Slang.create_dialect(@__slang_dialect_name__, Enum.reverse(@__slang__creator__), ctx: ctx)

      @doc false
      def __slang_traits__, do: Enum.reverse(@__slang__trait__)
      @doc false
      def __slang_interfaces__, do: Enum.reverse(@__slang__interface__)
      @doc false
      def __slang_canonicalizers__, do: Enum.reverse(@__slang__canonicalizer__)
      @doc false
      def __slang_dialect_name__, do: @__slang_dialect_name__
      unquote(introspection)
      use Beaver.MLIR.Dialect, dialect: unquote(dialect), ops: unquote(ops)
    end
  end

  @doc "Defines a type in the dialect."
  defmacro deftype(call, opts \\ []), do: DSL.gen_create_element_creator(:type, call, opts, __CALLER__)

  @doc "Defines an attribute in the dialect."
  defmacro defattr(call, opts \\ []), do: DSL.gen_create_element_creator(:attribute, call, opts, __CALLER__)

  @doc "Defines an operation and generates its creator function."
  defmacro defop(call, block \\ nil) do
    block =
      Keyword.validate!(
        block || [],
        ~w(do results result_names operand_names attributes regions traits interfaces canonicalize layer metadata)a
      )

    if Keyword.has_key?(block, :do) and Keyword.has_key?(block, :results),
      do: raise(ArgumentError, "defop accepts either a do block or :results, not both")

    results = Keyword.get(block, :results, block[:do])
    options = Keyword.take(block, ~w(result_names attributes regions traits interfaces canonicalize layer metadata)a)

    DSL.gen_creator(
      :operation,
      :operands,
      call,
      results,
      [
        return_op: :results,
        need_variadicity: true,
        argument_names: block[:operand_names],
        source: %{file: __CALLER__.file, line: __CALLER__.line}
      ] ++ options
    )
  end

  @doc """
  Defines multiple operations declaratively from a table of specs without manual AST construction.

  Each entry in `specs` may be `{name, operands, results}`, `{name, operands, results, attributes}`, `{name,
  operands, results, attributes, op_opts}`, or a keyword/map spec. Constraint atoms like `:tv` expand to pinned
  named constraints `^tv`, and `{:variadic, c}` / `{:optional, c}` / `{:base, b}` / `:any` expand to the
  corresponding Slang constraint forms.
  """
  defmacro defops(specs, shared_opts \\ []) do
    expanded_specs = Macro.expand(specs, __CALLER__)
    expanded_shared = Macro.expand(shared_opts, __CALLER__)

    unless is_list(expanded_specs),
      do: raise(ArgumentError, "defops expects a list of operation specifications, got: #{Macro.to_string(specs)}")

    local_elements =
      MapSet.new(
        (Module.get_attribute(__CALLER__.module, :__slang__type__) || []) ++
          (Module.get_attribute(__CALLER__.module, :__slang__attribute__) || [])
      )

    source = %{file: __CALLER__.file, line: __CALLER__.line}
    decls = Enum.map(expanded_specs, &DSL.compile_or_expand_table_op!(&1, expanded_shared, source, local_elements))

    quote do
      (unquote_splicing(decls))
    end
  end

  @doc """
  Defines a reusable named constraint.

  Reference it from another declaration with `^name`.
  """
  defmacro defconstraint(call, block), do: DSL.gen_constraint(call, block)

  @doc """
  Defines a reusable named constraint.

  `defalias` is retained as a concise spelling of `defconstraint`.
  """
  defmacro defalias(call, block), do: DSL.gen_constraint(call, block)

  @doc "Generates an `irdl.any_of` constraint."
  defmacro any_of(types),
    do: quote(do: Beaver.Slang.create_combine(:any_of, unquote(types), unquote(DSL.creator_env())))

  @doc "Generates an `irdl.all_of` constraint."
  defmacro all_of(types),
    do: quote(do: Beaver.Slang.create_combine(:all_of, unquote(types), unquote(DSL.creator_env())))

  @doc """
  Generates an `irdl.base` constraint from a base name or a Slang type/attribute.

  Base names use upstream IRDL spelling such as `"!builtin.integer"` or `"#builtin.string"`.
  """
  defmacro base(base), do: quote(do: Beaver.Slang.create_base(unquote(base), unquote(DSL.creator_env())))

  @doc "Marks an operand or result constraint as variadic."
  defmacro variadic(constraint), do: quote(do: {:variadic, unquote(constraint)})

  @doc "Marks an operand or result constraint as optional."
  defmacro optional(constraint), do: quote(do: {:optional, unquote(constraint)})

  @doc "Marks an operand or result constraint as a required singleton."
  defmacro single(constraint), do: quote(do: {:single, unquote(constraint)})

  @doc "Generates an `irdl.is` constraint, typically for a type."
  defmacro is(type), do: quote(do: Beaver.Slang.create_is(unquote(type), unquote(DSL.creator_env())))

  @doc "Generates an `irdl.any` constraint."
  defmacro any(), do: quote(do: Beaver.Slang.create_any(unquote(DSL.creator_env())))

  @doc """
  This function loads the MLIR dialect into the MLIR context. It invokes the internal function of the provided
  module to create the dialect's IRDL module and performs additional MLIR transformations and verification.
  """
  defdelegate load(ctx, mod), to: IRDL

  @doc """
  Computes (and caches per compiled module MD5 via `:persistent_term`) a deterministic `"sha256:..."` digest of
  `mod`'s canonicalized IRDL schema, traits, and interface keys.
  """
  @spec schema_digest(module()) :: String.t()
  defdelegate schema_digest(mod), to: Layers

  @doc """
  Verifies that every operation belonging to `dialect_mod` inside `ir` satisfies the given layer rule (either an
  enumerable of allowed layers or `[allow: layers, forbid: layers]`).
  """
  @spec verify_layers(MLIR.Module.t() | MLIR.Operation.t(), module(), Enumerable.t() | keyword()) ::
          :ok | {:error, [%{operation: String.t(), layer: term()}]}
  defdelegate verify_layers(ir, dialect_mod, rule), to: Layers

  @doc "Verifies dialect operation layers via `verify_layers/3`, returning `ir` or raising `ArgumentError`."
  @spec verify_layers!(MLIR.Module.t() | MLIR.Operation.t(), module(), Enumerable.t() | keyword()) ::
          MLIR.Module.t() | MLIR.Operation.t()
  defdelegate verify_layers!(ir, dialect_mod, rule), to: Layers

  # --- Internal macro expansion runtime hooks ---

  @doc false
  defdelegate create_constraint(t, opts), to: IRDL
  @doc false
  defdelegate create_any(opts), to: IRDL
  @doc false
  defdelegate create_is(t, opts), to: IRDL
  @doc false
  defdelegate create_combine(kind, types, opts), to: IRDL
  @doc false
  defdelegate create_base(base, opts), to: IRDL
  @doc false
  defdelegate create_parametric(v, opts), to: IRDL
  @doc false
  defdelegate create_constrained_element(element, dialect, name, params, opts \\ []), to: IRDL
  @doc false
  defdelegate create_dialect(name, creators, opts), to: IRDL
  @doc false
  defdelegate run_creator(name, op, args_op, constrain_f, opts), to: IRDL
  @doc false
  defdelegate run_table_op(mod, spec, opts), to: IRDL
  @doc false
  defdelegate gen_region(regions, block, ctx, loc), to: IRDL
  @doc false
  defdelegate constraint_location(opts, ctx), to: IRDL
  @doc false
  defdelegate __normalize_op_metadata__!(meta), to: DSL
  @doc false
  defdelegate __normalize_canonicalizer__!(spec), to: MLIR.Canonicalization, as: :normalize!
end
