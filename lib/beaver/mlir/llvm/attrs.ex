defmodule Beaver.MLIR.LLVM.Attrs do
  @moduledoc """
  Orthogonal constructors for LLVM-dialect function attributes (`llvm.linkage`, `llvm.passthrough`,
  `llvm.memory_effects`, `llvm.cconv`) compatible with `Beaver.MLIR.IRBatch`.

  Replaces brittle inline `#llvm.*` attribute string concatenation with validated symbolic options:

      LLVM.Attrs.func(linkage: :linkonce_odr, inline: :cold, memory: :read_only, nounwind: true)
  """

  @linkages ~w(private internal available_externally linkonce weak common appending extern_weak linkonce_odr weak_odr external)a
  @calling_convs ~w(ccc fastcc coldcc tailcc swiftcc preserve_mostcc preserve_allcc)a

  @memory_effects %{
    none:
      "#llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>",
    readnone:
      "#llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>",
    read_only:
      "#llvm.memory_effects<other = read, argMem = read, inaccessibleMem = read, errnoMem = read, targetMem0 = read, targetMem1 = read>",
    readonly:
      "#llvm.memory_effects<other = read, argMem = read, inaccessibleMem = read, errnoMem = read, targetMem0 = read, targetMem1 = read>",
    write_only:
      "#llvm.memory_effects<other = write, argMem = write, inaccessibleMem = write, errnoMem = write, targetMem0 = write, targetMem1 = write>",
    argmem_read:
      "#llvm.memory_effects<other = none, argMem = read, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>",
    argmem_readwrite:
      "#llvm.memory_effects<other = none, argMem = readwrite, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>",
    inaccessible_only:
      "#llvm.memory_effects<other = none, argMem = none, inaccessibleMem = readwrite, errnoMem = none, targetMem0 = none, targetMem1 = none>"
  }

  @doc """
  Builds an `IRBatch`-compatible attribute keyword list for a function definition or declaration.

  Options:
  - `:linkage` - one of `#{inspect(@linkages)}`
  - `:inline` - `:always`, `:never` / `:noinline`, `:cold` (`["noinline", "cold"]`), or `:hint` (`["inlinehint"]`)
  - `:memory` - `:none` / `:readnone`, `:read_only` / `:readonly`, `:write_only`, `:argmem_read`,
    `:argmem_readwrite`, or `:inaccessible_only`
  - `:nounwind` - boolean; appends `"nounwind"` to `"llvm.passthrough"` when `true`
  - `:passthrough` - extra string list merged into `"llvm.passthrough"`
  - `:calling_conv` - one of `#{inspect(@calling_convs)}`
  """
  @spec func(keyword()) :: keyword()
  def func(opts \\ []) when is_list(opts) do
    []
    |> maybe_put(:"llvm.linkage", opts[:linkage], &linkage/1)
    |> maybe_put(:"llvm.memory_effects", opts[:memory], &memory_effects/1)
    |> maybe_put(:"llvm.cconv", opts[:calling_conv], &calling_conv/1)
    |> maybe_put_passthrough(opts)
  end

  @doc "Returns an `IRBatch` `{:parse, ...}` attribute for `#llvm.linkage<...>`."
  @spec linkage(atom()) :: {:parse, String.t()}
  def linkage(kind) when kind in @linkages, do: {:parse, "#llvm.linkage<#{kind}>"}

  def linkage(other),
    do: raise(ArgumentError, "unsupported LLVM linkage #{inspect(other)}, expected one of #{inspect(@linkages)}")

  @doc "Returns an `IRBatch` `{:parse, ...}` attribute for `#llvm.memory_effects<...>`."
  @spec memory_effects(atom()) :: {:parse, String.t()}
  def memory_effects(kind) do
    case Map.fetch(@memory_effects, kind) do
      {:ok, rendered} ->
        {:parse, rendered}

      :error ->
        raise ArgumentError,
              "unsupported LLVM memory_effects #{inspect(kind)}, expected one of #{inspect(Map.keys(@memory_effects))}"
    end
  end

  @doc "Returns an `IRBatch` `{:parse, ...}` attribute for `#llvm.cconv<...>`."
  @spec calling_conv(atom()) :: {:parse, String.t()}
  def calling_conv(kind) when kind in @calling_convs, do: {:parse, "#llvm.cconv<#{kind}>"}

  def calling_conv(other),
    do:
      raise(
        ArgumentError,
        "unsupported LLVM calling_conv #{inspect(other)}, expected one of #{inspect(@calling_convs)}"
      )

  defp maybe_put(attrs, _key, nil, _builder), do: attrs
  defp maybe_put(attrs, key, value, builder), do: attrs ++ [{key, builder.(value)}]

  defp maybe_put_passthrough(attrs, opts) do
    tags =
      inline_tags(opts[:inline]) ++
        if(opts[:nounwind], do: ["nounwind"], else: []) ++
        Enum.map(List.wrap(opts[:passthrough]), &to_string/1)

    case Enum.uniq(tags) do
      [] ->
        attrs

      list ->
        encoded = Enum.map_join(list, ", ", &inspect/1)
        attrs ++ [{:"llvm.passthrough", {:parse, "[#{encoded}]"}}]
    end
  end

  defp inline_tags(nil), do: []
  defp inline_tags(:always), do: ["alwaysinline"]
  defp inline_tags(:alwaysinline), do: ["alwaysinline"]
  defp inline_tags(:never), do: ["noinline"]
  defp inline_tags(:noinline), do: ["noinline"]
  defp inline_tags(:cold), do: ["noinline", "cold"]
  defp inline_tags(:hint), do: ["inlinehint"]

  defp inline_tags(other),
    do: raise(ArgumentError, "unsupported :inline mode #{inspect(other)}, expected :always | :never | :cold | :hint")
end
