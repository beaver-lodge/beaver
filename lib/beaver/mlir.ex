alias Beaver.MLIR.{Diagnostic, RewritePatternSet}
alias Beaver.Native

defmodule Beaver.MLIR do
  alias Beaver.MLIR.{Attribute, Type, Operation, Rewrite}
  alias Beaver.MLIR
  alias Beaver.Deferred
  import Beaver.MLIR.CAPI
  alias Beaver.MLIR.CAPI

  @moduledoc """
  Core functionality for working with MLIR.

  This module serves as the primary interface for MLIR operations and entities in Beaver. It provides:

  - String conversion utilities for debugging and serialization
  - Null checking for safe operation handling
  - Context and location retrieval for MLIR entities

  ## Printing Operations

  When converting operations to strings, you can specify the output format:
  - `generic: true` - Uses MLIR's generic format
  - `generic: false` - Uses MLIR's specialized format
  - `bytecode: true` - Uses MLIR's bytecode format

  The default format may vary between MLIR versions, so explicitly specify the format
  when consistent output is required.

  ## Inspecting MLIR Entities
  Beaver doesn't implement `Inspect` protocol for MLIR entities because the output might be too verbose and can crash the BEAM if invalid entities are passed. Use `Beaver.MLIR.to_string/2` to convert entities to inspect it.

  ## Null Safety

  Many MLIR operations can return null values. Use `null?/1` to safely check entities
  before performing operations that require non-null values.

  ## Name spaces to include different kinds of CAPI delegates
  - `Beaver.MLIR.***`: APIs related to lifecycle, including creating and destroying MLIR entities.
  - `Beaver.MLIR`: APIs like `Beaver.MLIR.dump!/1` or `Beaver.MLIR.null?/1`. These are standard features generally expected in any MLIR tools.
  """
  defp extract_entity_name(m) do
    ["Beaver", "MLIR", entity_name] = m |> Module.split()
    entity_name
  end

  alias Beaver.MLIR.{
    Module,
    Value,
    Attribute,
    Type,
    Block,
    Region,
    SymbolTable,
    Location,
    Operation,
    AffineMap,
    Dialect,
    OpPassManager,
    PassManager,
    Identifier,
    ExecutionEngine
  }

  @doc "Get the MLIR context of an MLIR entity."
  for {mod, fun} <- [
        {Operation, :mlirOperationGetContext},
        {Attribute, :mlirAttributeGetContext},
        {Type, :mlirTypeGetContext},
        {Value, :mlirValueGetContext},
        {Module, :mlirModuleGetContext},
        {Location, :mlirLocationGetContext},
        {Dialect, :mlirDialectGetContext},
        {Identifier, :mlirIdentifierGetContext},
        {AffineMap, :mlirAffineMapGetContext},
        {Diagnostic, :mlirDiagnosticGetLocation}
      ],
      mod != Diagnostic do
    def context(%unquote(mod){} = entity), do: CAPI.unquote(fun)(entity)
  end

  def context(%m{} = entity) do
    entity_name = extract_entity_name(m)
    apply(CAPI, :"mlir#{entity_name}GetContext", [entity])
  end

  @doc "Get the MLIR location of an MLIR entity."
  for {mod, fun} <- [
        {Operation, :mlirOperationGetLocation},
        {Value, :mlirValueGetLocation},
        {Diagnostic, :mlirDiagnosticGetLocation}
      ] do
    def location(%unquote(mod){} = entity), do: CAPI.unquote(fun)(entity)
  end

  def location(%m{} = entity) do
    entity_name = extract_entity_name(m)
    apply(CAPI, :"mlir#{entity_name}GetLocation", [entity])
  end

  @doc "Compare two MLIR entities."
  for {mod, kind} <- [
        {Operation, :operation},
        {Block, :block},
        {Value, :value},
        {Attribute, :attribute},
        {Type, :type},
        {Region, :region},
        {MLIR.Context, :context},
        {Location, :location},
        {Dialect, :dialect},
        {Identifier, :identifier}
      ] do
    def equal?(%unquote(mod){ref: a}, %unquote(mod){ref: b}),
      do: CAPI.beaver_raw_entity_equal(unquote(kind), a, b)
  end

  def equal?(%m{} = a, %m{} = b) do
    entity_name = extract_entity_name(m)
    apply(CAPI, :"mlir#{entity_name}Equal", [a, b]) |> Native.to_term()
  end

  def equal?(%Deferred{} = a, b) do
    ctx = context(b)
    equal?(Beaver.Deferred.resolve(a, ctx), b)
  end

  def equal?(a, %Deferred{} = b) do
    ctx = context(a)
    equal?(a, Beaver.Deferred.resolve(b, ctx))
  end

  @doc """
  Returns an opaque integer identity key for an MLIR `Value`, `Block`, `Operation`, or `Context`
  suitable for use in `Map` keys, `Registry` keys, and `MapSet` membership checks.
  """
  @spec identity(Value.t() | Block.t() | Operation.t() | MLIR.Context.t()) :: non_neg_integer()
  def identity(%Value{ref: ref}), do: CAPI.beaver_raw_value_identity(ref)
  def identity(%Block{ref: ref}), do: CAPI.beaver_raw_block_identity(ref)
  def identity(%Operation{ref: ref}), do: CAPI.beaver_raw_op_identity(ref)
  def identity(%MLIR.Context{ref: ref}), do: CAPI.beaver_raw_context_identity(ref)

  @type nullable() ::
          Attribute.t()
          | Value.t()
          | Type.t()
          | Operation.t()
          | Module.t()
          | Block.t()
          | Region.t()
          | SymbolTable.t()
          | Dialect.t()
          | ExecutionEngine.t()
          | MLIR.DynamicOpDefinition.t()
  @doc """
  Check if an MLIR entity is null.

  To prevent crashing the BEAM, it is encouraged to use this function to check if an entity is null before calling
  functions that require a non-null entity.
  """
  @spec null?(nullable()) :: boolean()
  for {mod, kind} <- [
        {Operation, :operation},
        {Block, :block},
        {Value, :value},
        {Attribute, :attribute},
        {Type, :type},
        {Region, :region},
        {Module, :module},
        {MLIR.OpOperand, :op_operand},
        {SymbolTable, :symbol_table},
        {Location, :location},
        {MLIR.Context, :context},
        {Dialect, :dialect},
        {MLIR.DialectRegistry, :dialect_registry},
        {ExecutionEngine, :execution_engine},
        {MLIR.DynamicOpDefinition, :dynamic_op_definition}
      ] do
    def null?(%unquote(mod){ref: ref}), do: CAPI.beaver_raw_entity_is_null(unquote(kind), ref)
  end

  def null?(%MLIR.StringRef{}), do: false
  def null?(%Identifier{}), do: false
  def null?(%AffineMap{}), do: false
  def null?(%OpPassManager{}), do: false
  def null?(%MLIR.Diagnostic{}), do: false

  def null?(%m{} = entity) do
    entity_name = extract_entity_name(m)
    f = :"beaverIsNull#{entity_name}"
    function_exported?(CAPI, f, 1) && apply(CAPI, f, [entity]) |> Native.to_term()
  end

  defp not_null_run(%m{} = entity, dumper) do
    entity_name = extract_entity_name(m)
    if null?(entity), do: {:error, "#{entity_name} is null"}, else: dumper.(entity)
  end

  @type printable() ::
          Attribute.t()
          | Value.t()
          | Type.t()
          | Operation.t()
          | AffineMap.t()
          | Location.t()
          | OpPassManager.t()
          | PassManager.t()
          | Module.t()
          | Identifier.t()
  @type dump_opts :: [generic: boolean()]
  @type print_opts :: [
          generic: boolean(),
          bytecode: boolean(),
          bytecode_version: integer(),
          ctx: Deferred.context_arg()
        ]
  @type null_safe_result(t) :: t | {:error, String.t()}
  @spec dump(printable(), dump_opts()) :: null_safe_result(:ok)
  @spec dump!(printable(), dump_opts()) :: printable()
  @doc """
  Dump MLIR element to stdio.

  This will call the printer registered in C/C++. Note that the outputs wouldn't go through Erlang's IO system, so
  it's not possible to capture the output in Elixir. If you need to capture the output, use `to_string/1` instead.
  """
  def dump(mlir, opts \\ [])
  def dump(%Beaver.MLIR.Module{} = mlir, opts), do: mlirModuleGetOperation(mlir) |> dump(opts)

  def dump(%Operation{} = mlir, opts) do
    if opts[:generic],
      do: not_null_run(mlir, &beaverOperationDumpGeneric/1),
      else: not_null_run(mlir, &mlirOperationDump/1)
  end

  def dump(%m{} = entity, _opts) do
    entity_name = extract_entity_name(m)
    not_null_run(entity, &apply(CAPI, :"mlir#{entity_name}Dump", [&1]))
  end

  @doc "Dump MLIR element to stdio and raise an error if it fails."
  def dump!(mlir, opts \\ [])

  def dump!(mlir, opts) do
    case dump(mlir, opts) do
      :ok -> mlir
      {:error, msg} -> raise msg
    end
  end

  @spec to_string(printable() | Deferred.contextual(printable()), print_opts()) :: null_safe_result(String.t())
  @doc """
  Print MLIR element or StringRef as Elixir binary string.

  When printing an operation, it is recommended to use `generic: false` or `generic: true` to explicitly specify the
  format if your usage requires consistent output. If not specified, the default behavior is subject to change
  according to the MLIR version.

  Pass `debug_info: true` to include location and debug information (for example the `#llvm.di_subprogram`
  attributes attached by `Beaver.MLIR.Debug`) in the printed output. The output remains valid, parseable MLIR text.
  """
  def to_string(mlir, opts \\ [])

  def to_string(%Operation{ref: ref}, opts) do
    operation = %Operation{ref: ref}

    if opts[:debug_info] do
      flags = CAPI.mlirOpPrintingFlagsCreate()

      try do
        CAPI.mlirOpPrintingFlagsEnableDebugInfo(flags, true, false)

        {_, text} =
          Beaver.Printer.run(fn callback, user_data ->
            CAPI.mlirOperationPrintWithFlags(operation, flags, callback, user_data)
          end)

        text
      after
        CAPI.mlirOpPrintingFlagsDestroy(flags)
      end
    else
      cond do
        opts[:bytecode] == true and opts[:bytecode_version] ->
          MLIR.Bytecode.write!(operation, desired_emit_version: opts[:bytecode_version])

        opts[:bytecode] ->
          :Bytecode

        opts[:generic] == false ->
          :Specialized

        opts[:generic] == true ->
          :Generic

        true ->
          nil
      end
      |> then(fn
        bytecode when is_binary(bytecode) -> bytecode
        suffix -> apply(CAPI, :"beaver_raw_to_string_Operation#{suffix}", [ref])
      end)
    end
  end

  def to_string(%Beaver.MLIR.Module{} = module, opts), do: module |> Operation.from_module() |> to_string(opts)
  def to_string(%PassManager{} = pm, _opts), do: pm |> mlirPassManagerGetAsOpPassManager() |> __MODULE__.to_string()
  def to_string(%Deferred{} = deferred, opts), do: Deferred.resolve(deferred, Deferred.context(opts)) |> to_string(opts)
  def to_string(%MLIR.StringRef{ref: ref}, _opts), do: CAPI.beaver_raw_to_string_StringRef(ref)

  def to_string(%Type{ref: ref}, _opts) do
    if CAPI.beaver_raw_entity_is_null(:type, ref),
      do: {:error, "Type is null"},
      else: CAPI.beaver_raw_type_to_string_fast(ref)
  end

  def to_string(%Attribute{ref: ref}, _opts) do
    if CAPI.beaver_raw_entity_is_null(:attribute, ref),
      do: {:error, "Attribute is null"},
      else: CAPI.beaver_raw_to_string_Attribute(ref)
  end

  def to_string(%Value{ref: ref}, _opts) do
    if CAPI.beaver_raw_entity_is_null(:value, ref),
      do: {:error, "Value is null"},
      else: CAPI.beaver_raw_to_string_Value(ref)
  end

  def to_string(%Identifier{ref: ref}, _opts), do: CAPI.beaver_raw_to_string_Identifier(ref)

  def to_string(%Location{ref: ref}, _opts) do
    if CAPI.beaver_raw_entity_is_null(:location, ref),
      do: {:error, "Location is null"},
      else: CAPI.beaver_raw_to_string_Location(ref)
  end

  def to_string(%m{} = entity, _opts) do
    entity_name = extract_entity_name(m)
    not_null_run(entity, &apply(CAPI, :"beaver_raw_to_string_#{entity_name}", [&1.ref]))
  end

  @type verifiable() :: Operation.t() | Module.t()
  @type diagnostic() :: Rewrite.diagnostic()
  @type diagnostics() :: Rewrite.diagnostics()
  @type verify_result(t) :: {:ok, t} | :null | {:error, diagnostics()}
  @type verify_summary() :: boolean()
  @type rewrite_pattern_input() :: Rewrite.pattern_list() | MLIR.FrozenRewritePatternSet.t() | RewritePatternSet.t()
  @type apply_option() ::
          {:debug, boolean()}
          | {:ctx, Deferred.context_arg()}
          | {:analysis_session, MLIR.AnalysisSession.t()}
          | Rewrite.config_option()
  @type apply_opts() :: [apply_option()] | Rewrite.config_callback() | nil
  @type apply_error() :: String.t()
  @type apply_outcome(t) :: {:ok, t} | {:error, apply_error()}
  @spec verify!(verifiable()) :: verifiable()
  def verify!(op) do
    case verify(op) do
      {:ok, op} ->
        op

      :null ->
        raise Beaver.MLIR.VerificationError, reason: :null

      {:error, diagnostics} ->
        entries = Diagnostic.to_entries(diagnostics)
        offending_op = offending_operation_name(entries, op)

        raise Beaver.MLIR.VerificationError,
          operation: offending_op,
          ods_hint: MLIR.ODS.Dump.format_hint(offending_op),
          ir: generic_ir_excerpt(op, 40),
          diagnostics: entries
    end
  end

  defp offending_operation_name(entries, op) do
    from_diag =
      Enum.find_value(entries, fn %Diagnostic.Entry{message: msg} ->
        case Regex.run(~r/'([a-zA-Z0-9_]+\.[a-zA-Z0-9_.]+)'\s+op\b/, msg) do
          [_, name] -> name
          _ -> nil
        end
      end)

    from_diag || Operation.name(Operation.from_module(op))
  end

  defp generic_ir_excerpt(op, max_lines) do
    case to_string(op, generic: true) do
      text when is_binary(text) ->
        lines = String.split(text, "\n")

        if length(lines) > max_lines do
          kept = lines |> Enum.take(max_lines) |> Enum.join("\n")
          "#{kept}\n... (#{length(lines) - max_lines} more lines truncated)"
        else
          text
        end

      _ ->
        nil
    end
  end

  @spec verify(verifiable()) :: verify_result(verifiable())
  @spec verify(verifiable(), keyword()) :: verify_result(verifiable())
  @doc """
  Verifies IR using `strategy: :worker` (default), `:dirty`, or `:auto`. Automatic mode uses dirty CPU schedulers
  only before any BEAM-backed external interface/trait has been registered in the context; otherwise it uses
  workers. Register dialects and callbacks before sharing a context across executions.
  """
  def verify(op, opts \\ []) do
    if null?(op) do
      :null
    else
      ctx = MLIR.context(op)

      {is_success, diagnostics} =
        Beaver.Execution.run(
          ctx,
          :verify,
          {MLIR.Operation.from_module(op).ref, Keyword.get(opts, :recursive, true)},
          opts
        )

      if Native.to_term(is_success), do: {:ok, op}, else: {:error, diagnostics}
    end
  end

  @spec verify?(verifiable()) :: verify_summary()
  def verify?(op), do: match?({:ok, _}, verify(op))
  @apply_default_opts [debug: false]
  @doc """
  Apply patterns on a container (region, operation, module). It returns the container if it succeeds otherwise it
  raises.
  """
  @spec apply!(verifiable(), rewrite_pattern_input(), apply_opts()) :: verifiable()
  def apply!(op, patterns, opts \\ @apply_default_opts) do
    case apply_(op, patterns, opts) do
      {:ok, module} -> module
      {:error, msg} -> raise msg
    end
  end

  @doc """
  Apply patterns on a container (operation, module). It is named `apply_` with a underscore to avoid name collision
  with `Kernel.apply/2` Pass `:analysis_session` to invalidate cached analyses around the rewrite.
  """
  @spec apply_(verifiable(), rewrite_pattern_input(), apply_opts()) :: apply_outcome(verifiable())
  def apply_(op, patterns, opts \\ @apply_default_opts)

  def apply_(op, %kind{} = patterns, opts)
      when kind in [MLIR.FrozenRewritePatternSet, RewritePatternSet] do
    MLIR.verify!(op)
    execution_opts = if is_list(opts), do: Keyword.take(opts, [:analysis_session]), else: []
    {result, diagnostics} = Rewrite.apply_patterns(op, patterns, rewrite_config_input(opts), execution_opts)

    if MLIR.LogicalResult.success?(result),
      do: {:ok, op},
      else: {:error, Diagnostic.format(diagnostics, "failed to apply pattern set.")}
  end

  def apply_(op, patterns, opts) do
    ctx = MLIR.Operation.from_module(op) |> MLIR.context()
    opts = Keyword.put_new(opts, :ctx, ctx)
    {set, pdl_mod} = RewritePatternSet.with_pdl_patterns(patterns, opts)
    frozen_set = set |> RewritePatternSet.freeze()

    try do
      apply_(op, frozen_set, opts)
    after
      MLIR.Module.destroy(pdl_mod)
      MLIR.FrozenRewritePatternSet.destroy(frozen_set)
    end
  end

  defp rewrite_config_input(nil), do: nil
  defp rewrite_config_input(callback) when is_function(callback, 1), do: callback

  defp rewrite_config_input(opts) when is_list(opts) do
    Keyword.take(opts, ~w(max_iterations max_num_rewrites use_top_down_traversal enable_folding enable_constant_cse)a)
  end
end

for m <- [
      Beaver.MLIR.Module,
      Beaver.MLIR.Attribute,
      Beaver.MLIR.Type,
      Beaver.MLIR.Value,
      Beaver.MLIR.Operation,
      Beaver.MLIR.AffineMap,
      Beaver.MLIR.Location,
      Beaver.MLIR.OpPassManager,
      Beaver.MLIR.PassManager,
      Beaver.MLIR.Identifier,
      Diagnostic,
      Beaver.MLIR.StringRef
    ] do
  defimpl String.Chars, for: m do
    defdelegate to_string(mlir), to: Beaver.MLIR
  end
end
