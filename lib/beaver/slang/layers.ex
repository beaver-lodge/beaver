defmodule Beaver.Slang.Layers do
  @moduledoc """
  Deterministic IRDL schema digest computation and dialect operation layer
  verification for `Beaver.Slang`.
  """

  alias Beaver.MLIR
  alias Beaver.Slang.IRDL

  @doc """
  Computes (and caches per compiled module MD5 via `:persistent_term`) a deterministic `"sha256:..."` digest of
  `mod`'s canonicalized IRDL schema, traits, and interface keys.
  """
  @spec schema_digest(module()) :: String.t()
  def schema_digest(mod) when is_atom(mod),
    do: IRDL.fetch_revision(mod, mod.__info__(:md5), fn -> compute_schema_digest(mod) end)

  @doc """
  Verifies that every operation belonging to `dialect_mod` inside `ir` satisfies the given layer rule (either an
  enumerable of allowed layers or `[allow: layers, forbid: layers]`).
  """
  @spec verify_layers(MLIR.Module.t() | MLIR.Operation.t(), module(), Enumerable.t() | keyword()) ::
          :ok | {:error, [%{operation: String.t(), layer: term()}]}
  def verify_layers(ir, dialect_mod, rule) when is_atom(dialect_mod) do
    prefix = dialect_mod.__slang_dialect_name__() <> "."
    {allow_set, forbid_set} = parse_layer_rule(rule)

    violations =
      ir
      |> Beaver.Walker.find_ops(fn op -> String.starts_with?(MLIR.Operation.name(op), prefix) end)
      |> Enum.flat_map(&layer_violation(dialect_mod, &1, allow_set, forbid_set))

    if violations == [], do: :ok, else: {:error, violations}
  end

  @doc "Verifies dialect operation layers via `verify_layers/3`, returning `ir` or raising `ArgumentError`."
  @spec verify_layers!(MLIR.Module.t() | MLIR.Operation.t(), module(), Enumerable.t() | keyword()) ::
          MLIR.Module.t() | MLIR.Operation.t()
  def verify_layers!(ir, dialect_mod, rule) do
    case verify_layers(ir, dialect_mod, rule) do
      :ok ->
        ir

      {:error, violations} ->
        summary =
          violations
          |> Enum.map(fn %{operation: name, layer: l} -> "#{name} (layer: #{inspect(l)})" end)
          |> Enum.uniq()
          |> Enum.join(", ")

        raise ArgumentError,
              "layer verification failed for #{inspect(dialect_mod)} (#{inspect(rule)}): #{summary}"
    end
  end

  defp compute_schema_digest(mod) do
    ir_text = IRDL.with_verified_irdl_module(mod, &MLIR.to_string(&1, generic: true))

    trait_summary =
      Enum.map(mod.__slang_traits__(), fn {op, decls} ->
        {op,
         Enum.map(decls, fn
           {id, kw} when is_list(kw) -> {id, Keyword.keys(kw)}
           builtin -> builtin
         end)}
      end)

    iface_summary = Enum.map(mod.__slang_interfaces__(), fn {op, kw} -> {op, Keyword.keys(kw)} end)
    canon_summary = Enum.map(mod.__slang_canonicalizers__(), &elem(&1, 0))

    summary =
      if canon_summary == [],
        do: {trait_summary, iface_summary},
        else: {trait_summary, iface_summary, canon_summary}

    hash =
      :crypto.hash(:sha256, [ir_text, :erlang.term_to_binary(summary)])
      |> Base.encode16(case: :lower)

    "sha256:" <> hash
  end

  defp parse_layer_rule(rule) when is_list(rule) do
    if Keyword.keyword?(rule) and (Keyword.has_key?(rule, :allow) or Keyword.has_key?(rule, :forbid)) do
      {optional_map_set(Keyword.fetch(rule, :allow)), optional_map_set(Keyword.fetch(rule, :forbid)) || MapSet.new()}
    else
      {MapSet.new(rule), MapSet.new()}
    end
  end

  defp parse_layer_rule(rule), do: {MapSet.new(rule), MapSet.new()}
  defp optional_map_set({:ok, list}), do: MapSet.new(list)
  defp optional_map_set(:error), do: nil

  defp layer_violation(dialect_mod, op, allow_set, forbid_set) do
    op_name = MLIR.Operation.name(op)
    layer = dialect_mod.__slang_layer__(op_name)
    if layer_allowed?(layer, allow_set, forbid_set), do: [], else: [%{operation: op_name, layer: layer}]
  end

  defp layer_allowed?(layer, nil, forbid_set), do: not MapSet.member?(forbid_set, layer)

  defp layer_allowed?(layer, allow_set, forbid_set),
    do: MapSet.member?(allow_set, layer) and not MapSet.member?(forbid_set, layer)
end
