defmodule Beaver.MLIR.Summary do
  @moduledoc """
  Token-efficient structural summaries and bounded IR excerpts for MLIR modules
  and operations.

  Full MLIR dumps can exceed thousands of lines; `summarize/2` provides a compact,
  JSON-encodable overview (deep fingerprint, dialect and op histograms, symbol
  signatures, and optional dialect-allowlist violations), while `excerpt/2`
  drills into a single symbol, operation name, or line-bounded window.
  """

  alias Beaver.{MLIR, Walker}
  alias Beaver.MLIR.{Attribute, Operation, SymbolTable}

  @doc """
  Computes a compact, JSON-encodable structural summary of `op_or_module`.

  Options:
  - `:allowed_dialects` - optional list of permitted dialect names (strings or atoms).
    Operations from other dialects are collected under `"disallowed_ops"`.
  - `:max_disallowed` - maximum disallowed operation records to include (default `50`).
  - `:ignore_root_attr` - optional root discardable attribute ignored by `deep_fingerprint/2`.
  """
  @spec summarize(MLIR.Module.t() | Operation.t(), keyword()) :: map()
  def summarize(op_or_module, opts \\ []) when is_list(opts) do
    opts = Keyword.validate!(opts, allowed_dialects: nil, max_disallowed: 50, ignore_root_attr: "")
    root = Operation.from_module(op_or_module)
    all_ops = Walker.find_ops(root, :all)

    {dialects, op_counts} = count_dialects_and_ops(all_ops)
    symbols = summarize_symbols(root)

    base = %{
      "root_op" => Operation.name(root),
      "fingerprint" => Operation.deep_fingerprint(root, opts[:ignore_root_attr]),
      "total_ops" => length(all_ops),
      "dialects" => dialects,
      "ops" => op_counts,
      "symbols" => symbols
    }

    case opts[:allowed_dialects] do
      nil ->
        base

      allowed when is_list(allowed) ->
        allowed_set = MapSet.new(allowed, &to_string/1)
        disallowed = collect_disallowed(all_ops, allowed_set, opts[:max_disallowed])
        Map.put(base, "disallowed_ops", disallowed)
    end
  end

  @doc """
  Formats a summary map returned by `summarize/2` into a compact plain-text skeleton.
  """
  @spec format(map()) :: String.t()
  def format(%{"root_op" => root_op} = summary) do
    dialects =
      summary["dialects"]
      |> Enum.sort_by(fn {d, c} -> {-c, d} end)
      |> Enum.map_join(", ", fn {d, c} -> "#{d}=#{c}" end)

    symbol_lines = format_symbols(summary["symbols"])
    disallowed_section = format_disallowed(summary["disallowed_ops"])

    ([
       "Root: #{root_op} | ops=#{summary["total_ops"]} | fingerprint=#{summary["fingerprint"]}",
       "Dialects: #{if(dialects == "", do: "none", else: dialects)}",
       "Symbols (#{length(summary["symbols"])}):"
     ] ++ symbol_lines ++ disallowed_section)
    |> Enum.join("\n")
  end

  defp format_symbols([]), do: ["  (none)"]
  defp format_symbols(symbols), do: Enum.map(symbols, &format_symbol/1)

  defp format_symbol(sym) do
    sig = if sym["function_type"], do: " #{sym["function_type"]}", else: ""
    "  @#{sym["name"]} [#{sym["op"]}, #{sym["visibility"]}, ops=#{sym["op_count"]}]#{sig}"
  end

  defp format_disallowed(nil), do: []
  defp format_disallowed([]), do: ["Disallowed ops: none"]

  defp format_disallowed(disallowed) do
    lines = Enum.map(disallowed, &"  - #{&1["op"]} at #{&1["location"]}")
    ["Disallowed ops (#{length(disallowed)}):" | lines]
  end

  @doc """
  Extracts a bounded IR text excerpt from `op_or_module`.

  Options:
  - `:symbol` - extract only the named symbol from the root symbol table (e.g. `"@add"` or `"add"`).
  - `:op_name` - extract only operations matching this op name (capped by `:limit`, default `10`).
  - `:max_lines` - maximum lines to include in `"text"` (default `60`).
  - `:generic` - print in generic MLIR format when `true` (default `false`).
  - `:debug_info` - include MLIR locations/debug info when `true` (default `false`).
  - `:limit` - maximum matched operations when `:op_name` is set (default `10`).
  """
  @spec excerpt(MLIR.Module.t() | Operation.t(), keyword()) :: {:ok, map()} | {:error, String.t()}
  def excerpt(op_or_module, opts \\ []) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        symbol: nil,
        op_name: nil,
        max_lines: 60,
        generic: false,
        debug_info: false,
        limit: 10
      )

    root = Operation.from_module(op_or_module)
    print_opts = Keyword.take(opts, [:generic, :debug_info])

    cond do
      opts[:symbol] != nil ->
        excerpt_symbol(root, opts[:symbol], print_opts, opts[:max_lines])

      opts[:op_name] != nil ->
        excerpt_ops(root, to_string(opts[:op_name]), print_opts, opts[:limit], opts[:max_lines])

      true ->
        {:ok, build_excerpt(MLIR.to_string(root, print_opts), Operation.name(root), opts[:max_lines])}
    end
  end

  defp count_dialects_and_ops(ops) do
    Enum.reduce(ops, {%{}, %{}}, fn op, {dialects, counts} ->
      name = Operation.name(op)
      dialect = op_dialect(name)
      {Map.update(dialects, dialect, 1, &(&1 + 1)), Map.update(counts, name, 1, &(&1 + 1))}
    end)
  end

  defp summarize_symbols(root) do
    for region <- Walker.regions(root),
        block <- Walker.blocks(region),
        op <- Walker.operations(block),
        sym_name = symbol_name(op),
        not is_nil(sym_name) do
      nested_ops = Walker.find_ops(op, :all)
      nested_dialects = nested_ops |> Enum.map(&op_dialect(Operation.name(&1))) |> Enum.uniq() |> Enum.sort()

      %{
        "name" => sym_name,
        "op" => Operation.name(op),
        "visibility" => Atom.to_string(SymbolTable.visibility(op)),
        "function_type" => function_type_string(op),
        "op_count" => length(nested_ops),
        "dialects" => nested_dialects
      }
    end
  end

  defp symbol_name(op) do
    case Operation.attribute(op, :sym_name) do
      nil -> nil
      attr -> Attribute.value(attr) |> to_string()
    end
  end

  defp function_type_string(op) do
    case Operation.attribute(op, :function_type) do
      nil -> nil
      attr -> MLIR.to_string(attr)
    end
  end

  defp collect_disallowed(ops, allowed_set, max_disallowed) do
    ops
    |> Enum.reject(&MapSet.member?(allowed_set, op_dialect(Operation.name(&1))))
    |> Enum.take(max_disallowed)
    |> Enum.map(fn op ->
      %{
        "op" => Operation.name(op),
        "dialect" => op_dialect(Operation.name(op)),
        "location" => op |> Operation.location() |> MLIR.to_string()
      }
    end)
  end

  defp excerpt_symbol(root, symbol, print_opts, max_lines) do
    clean = symbol |> to_string() |> String.trim_leading("@")
    st = SymbolTable.create(root)

    if MLIR.null?(st) do
      {:error, "#{Operation.name(root)} does not have a SymbolTable"}
    else
      lookup_symbol_excerpt(st, root, clean, print_opts, max_lines)
    end
  end

  defp lookup_symbol_excerpt(st, root, clean, print_opts, max_lines) do
    found = SymbolTable.lookup(st, clean)

    if MLIR.null?(found) do
      {:error, "symbol @#{clean} not found in #{Operation.name(root)}"}
    else
      {:ok, build_excerpt(MLIR.to_string(found, print_opts), "@#{clean}", max_lines)}
    end
  after
    SymbolTable.destroy(st)
  end

  defp excerpt_ops(root, op_name, print_opts, limit, max_lines) do
    matched = root |> Walker.find_ops([op_name]) |> Enum.take(limit)

    case matched do
      [] ->
        {:error, "no operations named #{inspect(op_name)} found in #{Operation.name(root)}"}

      ops ->
        combined = Enum.map_join(ops, "\n", &MLIR.to_string(&1, print_opts))
        {:ok, build_excerpt(combined, op_name, max_lines)}
    end
  end

  defp build_excerpt(text, target, max_lines) when is_binary(text) do
    lines = String.split(text, "\n")
    total = length(lines)

    if total > max_lines do
      shown = Enum.take(lines, max_lines)
      truncated_text = Enum.join(shown, "\n") <> "\n... (#{total - max_lines} more lines truncated)"

      %{
        "target" => target,
        "text" => truncated_text,
        "truncated" => true,
        "total_lines" => total,
        "shown_lines" => max_lines
      }
    else
      %{
        "target" => target,
        "text" => text,
        "truncated" => false,
        "total_lines" => total,
        "shown_lines" => total
      }
    end
  end

  defp op_dialect(name) do
    case String.split(name, ".", parts: 2) do
      [dialect, _short] -> dialect
      [only] -> only
    end
  end
end
