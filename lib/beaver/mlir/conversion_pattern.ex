alias Beaver.MLIR.RewritePatternSet

defmodule Beaver.MLIR.ConversionPattern do
  @moduledoc """
  Callback-backed dialect conversion patterns.

  `add/5` creates a pattern and immediately transfers its ownership to the rewrite pattern set, so a standalone
  native pattern cannot be leaked.
  """
  use Kinda.ResourceKind, raw_module: Beaver.MLIR.CAPI.Raw, codec: Beaver.Native
  alias Beaver.MLIR
  @callback_envelope :beaver_conversion_pattern_callback
  @type callback() :: (MLIR.Operation.t(), [MLIR.Value.t()] | [[MLIR.Value.t()]], MLIR.ConversionPatternRewriter.t() ->
                         :ok | :no_match | {:error, term()})
  @spec add(RewritePatternSet.t(), String.Chars.t(), MLIR.TypeConverter.t(), callback(), keyword()) ::
          RewritePatternSet.t()
  def add(
        %RewritePatternSet{} = set,
        root_name,
        %MLIR.TypeConverter{} = converter,
        callback,
        opts \\ []
      )
      when is_function(callback, 3) do
    do_add(set, root_name, converter, callback, opts)
  end

  @doc false
  def add_slot(
        %RewritePatternSet{} = set,
        root_name,
        %MLIR.TypeConverter{} = converter,
        {:beaver_cb_slot, _} = slot,
        opts \\ []
      ) do
    do_add(set, root_name, converter, slot, opts)
  end

  defp do_add(
         %RewritePatternSet{ref: set_ref} = set,
         root_name,
         %MLIR.TypeConverter{registration: registration},
         callback,
         opts
       ) do
    case Keyword.keys(opts) -- [:ctx, :benefit, :one_to_n, :timeout] do
      [] -> :ok
      unsupported -> raise ArgumentError, "unsupported ConversionPattern options: #{inspect(unsupported)}"
    end

    %MLIR.Context{ref: context_ref} = Keyword.get(opts, :ctx) || raise ArgumentError, "option :ctx is required"
    benefit = Keyword.get(opts, :benefit, 1)
    one_to_n = Keyword.get(opts, :one_to_n, false)
    timeout_ms = Beaver.Execution.callback_timeout!(opts)
    unless is_integer(benefit) and benefit >= 0, do: raise(ArgumentError, ":benefit must be a non-negative integer")
    unless is_boolean(one_to_n), do: raise(ArgumentError, ":one_to_n must be boolean")

    :ok =
      MLIR.CAPI.beaver_raw_conversion_pattern_add(
        set_ref,
        to_string(root_name),
        benefit,
        context_ref,
        registration,
        {@callback_envelope, to_string(root_name), callback},
        one_to_n,
        timeout_ms
      )

    set
  end

  @doc false
  @spec unwrap_callback(term()) :: {String.t() | nil, callback() | {:beaver_cb_slot, non_neg_integer()}}
  def unwrap_callback({@callback_envelope, root_name, {:beaver_cb_slot, _} = slot})
      when is_binary(root_name), do: {root_name, slot}

  def unwrap_callback({@callback_envelope, root_name, callback})
      when is_binary(root_name) and is_function(callback, 3), do: {root_name, callback}

  def unwrap_callback(callback) when is_function(callback, 3), do: {nil, callback}
end
