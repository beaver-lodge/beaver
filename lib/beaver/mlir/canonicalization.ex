alias Beaver.MLIR.{CAPI, Context, ExternalInterface, Location, RewritePatternSet}
alias Beaver.Native

defmodule Beaver.MLIR.Canonicalization do
  @moduledoc """
  Attaches canonicalization pattern hooks to dynamically defined MLIR operations.

  Once attached on an `MLIR.Context`, MLIR's standard `canonicalize` pass invokes the hook when populating
  canonicalization patterns for the operation. Hooks accept a populate callback (`(patterns, ctx)` or
  `(patterns)`), an Elixir rewrite function (`(pattern, op, rewriter, state)`), a pattern module, a native
  pattern program or descriptor, a `{:pdl, ...}` entry, or a non-empty list of pattern entries.

  The `RewritePatternSet` passed to a callback is borrowed and valid only until the callback returns. Replacing
  or clearing a hook, or destroying its `MLIR.Context`, releases the native state and stops the attachment
  process.
  """

  alias Beaver.MLIR
  alias Kinda.CallbackRuntime
  require Logger

  @type populate_callback ::
          (RewritePatternSet.t() -> any())
          | (RewritePatternSet.t(), Context.t() -> any())
  @type pattern_entry ::
          Beaver.Pattern.Native.Program.t()
          | Beaver.Pattern.Native.Descriptor.t()
          | {:pdl, MLIR.Module.t() | MLIR.Operation.t() | binary() | [function()]}
          | MLIR.Rewrite.match_and_rewrite()
          | module()
          | {term(), MLIR.Rewrite.match_and_rewrite() | module() | Beaver.Pattern.Native.Descriptor.t()}
  @type declaration :: populate_callback() | pattern_entry() | [pattern_entry()]

  defguardp is_module_atom(value) when is_atom(value) and not is_nil(value) and not is_boolean(value)

  @doc false
  def normalize!(nil), do: nil
  def normalize!(spec), do: tap(spec, &validate_spec!/1)

  @doc """
  Attaches or replaces the canonicalization hook for a registered dynamic operation.

  Accepts a `:timeout` option in milliseconds (default 30 seconds).
  """
  @spec attach(Context.t(), String.t(), declaration(), keyword()) :: ExternalInterface.Attachment.t()
  def attach(%Context{} = ctx, op_name, spec, opts \\ []) when is_binary(op_name) and is_list(opts) do
    ensure_dynamic_op!(ctx, op_name)
    populate = to_populate_callback!(op_name, spec)
    timeout_ms = Beaver.Execution.callback_timeout!(opts)

    attachment = %ExternalInterface.Attachment{
      pid: nil,
      id: nil,
      interface: :canonicalization,
      operation_name: op_name
    }

    ExternalInterface.start(
      ctx,
      attachment,
      fn -> CAPI.beaver_raw_dynamic_op_set_canonicalization_patterns(ctx, op_name, populate, timeout_ms) end,
      &dispatch(&1, op_name)
    )
  end

  @doc "Clears any canonicalization hook attached to a registered dynamic operation."
  @spec clear(Context.t(), String.t()) :: :ok
  def clear(%Context{} = ctx, op_name) when is_binary(op_name) do
    ensure_dynamic_op!(ctx, op_name)
    CAPI.beaver_raw_dynamic_op_set_canonicalization_patterns(ctx, op_name, nil, 0)
  end

  @doc "Attaches all declared canonicalization hooks for operations in a dynamic dialect."
  @spec attach_all(Context.t(), String.t(), [{String.t(), declaration()}], keyword()) :: [
          ExternalInterface.Attachment.t()
        ]
  def attach_all(%Context{} = ctx, dialect, declarations, opts \\ [])
      when is_binary(dialect) and is_list(declarations) do
    for {operation, spec} <- declarations do
      attach(ctx, "#{dialect}.#{operation}", spec, opts)
    end
  end

  defp ensure_dynamic_op!(ctx, op_name) do
    op_def = CAPI.mlirDynamicOpDefinitionLookup(op_name, ctx)

    if MLIR.null?(op_def) do
      raise ArgumentError, "cannot configure canonicalization hook: #{op_name} is not a registered dynamic operation"
    end

    op_def
  end

  defp validate_spec!(spec) when is_list(spec) and spec != [], do: Enum.each(spec, &validate_entry!/1)
  defp validate_spec!(spec), do: validate_entry!(spec)

  defp validate_entry!(entry) do
    unless valid_entry?(entry), do: raise_invalid_entry!(entry)
  end

  defp raise_invalid_entry!(entry) do
    raise ArgumentError,
          "invalid canonicalization declaration: #{inspect(entry)}; expected a populate callback (arity 1 or 2), " <>
            "match_and_rewrite/4, pattern module, native pattern program/descriptor, {:pdl, ...}, or non-empty list"
  end

  defp valid_entry?(fun) when is_function(fun, 1) or is_function(fun, 2) or is_function(fun, 4), do: true
  defp valid_entry?(%kind{}) when kind in [Beaver.Pattern.Native.Program, Beaver.Pattern.Native.Descriptor], do: true
  defp valid_entry?({:pdl, _pdl}), do: true
  defp valid_entry?({_root, pattern}), do: valid_rooted_pattern?(pattern)
  defp valid_entry?(mod) when is_module_atom(mod), do: true
  defp valid_entry?(_other), do: false

  defp valid_rooted_pattern?(%Beaver.Pattern.Native.Descriptor{}), do: true
  defp valid_rooted_pattern?(pattern) when is_function(pattern, 4) or is_module_atom(pattern), do: true
  defp valid_rooted_pattern?(_other), do: false

  defp to_populate_callback!(op_name, spec) when is_list(spec) and spec != [] do
    adders = Enum.map(spec, &compile_entry!(op_name, &1))

    fn patterns, ctx ->
      Enum.each(adders, & &1.(patterns, ctx))
      :ok
    end
  end

  defp to_populate_callback!(op_name, spec), do: compile_entry!(op_name, spec)

  defp compile_entry!(_op_name, fun) when is_function(fun, 2), do: fun
  defp compile_entry!(_op_name, fun) when is_function(fun, 1), do: fn patterns, _ctx -> fun.(patterns) end
  defp compile_entry!(op_name, fun) when is_function(fun, 4), do: &add_pattern(&1, op_name, fun, &2)

  defp compile_entry!(_op_name, %kind{} = entry)
       when kind in [Beaver.Pattern.Native.Program, Beaver.Pattern.Native.Descriptor],
       do: fn patterns, ctx -> RewritePatternSet.add(patterns, entry, ctx: ctx) end

  defp compile_entry!(_op_name, {:pdl, pdl}),
    do: fn patterns, ctx -> RewritePatternSet.add_pdl(patterns, pdl, ctx: ctx) end

  defp compile_entry!(_op_name, {root, pattern}), do: compile_rooted!(root, pattern)
  defp compile_entry!(op_name, mod) when is_module_atom(mod), do: compile_module!(op_name, mod)
  defp compile_entry!(_op_name, other), do: raise_invalid_entry!(other)

  defp compile_rooted!(root, %Beaver.Pattern.Native.Descriptor{} = descriptor),
    do: &add_pattern(&1, root, descriptor, &2)

  defp compile_rooted!(root, pattern) when is_function(pattern, 4), do: &add_pattern(&1, root, pattern, &2)

  defp compile_rooted!(root, mod) when is_module_atom(mod) do
    unless Code.ensure_loaded?(mod) and function_exported?(mod, :match_and_rewrite, 4) do
      raise ArgumentError, "#{inspect(mod)} must implement match_and_rewrite/4"
    end

    &add_pattern(&1, root, mod, &2)
  end

  defp compile_rooted!(_root, other), do: raise_invalid_entry!(other)

  defp compile_module!(op_name, mod) do
    Code.ensure_loaded?(mod)

    cond do
      function_exported?(mod, :populate_canonicalization_patterns, 2) ->
        &mod.populate_canonicalization_patterns/2

      function_exported?(mod, :populate_canonicalization_patterns, 1) ->
        fn patterns, _ctx -> mod.populate_canonicalization_patterns(patterns) end

      function_exported?(mod, :match_and_rewrite, 4) ->
        &add_pattern(&1, op_name, mod, &2)

      true ->
        raise ArgumentError,
              "#{inspect(mod)} must implement populate_canonicalization_patterns/2, " <>
                "populate_canonicalization_patterns/1, or match_and_rewrite/4"
    end
  end

  defp add_pattern(patterns, root, pattern, ctx) do
    RewritePatternSet.add(patterns, root, pattern, ctx: ctx)
    :ok
  end

  defp dispatch({:get_canonicalization_patterns, token, callback, _id, patterns, ctx}, op_name) do
    patterns = Native.check!(patterns)
    ctx = Native.check!(ctx)

    outcome =
      CallbackRuntime.invoke(
        token,
        fn -> callback.(patterns, ctx) |> normalize_void_result() end,
        &CAPI.beaver_raw_callback_reply/2,
        &diagnose(&1, ctx, op_name)
      )

    {:handled, ExternalInterface.callback_failure(outcome)}
  end

  defp dispatch(_message, _op_name), do: :unhandled

  defp normalize_void_result({:error, _reason} = error), do: error
  defp normalize_void_result(_value), do: {:ok, :ok}

  defp diagnose(outcome, ctx, op_name) do
    message =
      case outcome do
        {:exception, kind, reason, stacktrace} ->
          "canonicalization hook for #{op_name} raised:\n" <> Exception.format(kind, reason, stacktrace)

        {:error, reason} ->
          "canonicalization hook for #{op_name} failed: #{inspect(reason)}"

        _ ->
          nil
      end

    if message do
      Location.unknown(ctx: ctx) |> MLIR.Diagnostic.emit(message)
      Logger.error(message)
    end
  end
end
