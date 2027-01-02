defmodule Beaver.MLIR.ODS.Dump do
  @moduledoc """
  This module provides functionality for working with MLIR ODS (Operation Definition Specification) dumps.
  It allows looking up operation definitions by name and generating documentation for them.

  The module loads ODS dump data on demand and provides functions to:
  - Look up operations by their fully qualified names (e.g. "affine.for")
  - Generate documentation for operations including their attributes, operands, and results
  - Check if an operation supports result type inference

  Each operation record also carries the enriched facts extracted from the
  TableGen ODS records: `native_class_name`, `traits`, `regions` (name +
  variadic), `builders` (declared builder parameter types), `assembly_format`,
  `has_folder`, and `properties` (name, constraint, storage/interface types and
  default value). Properties are distinct from discardable attributes.

  Operations can be looked up using `lookup/1`, and documentation can be generated using `gen_doc/1`.
  """
  alias Beaver.MLIR.Dialect.Registry

  @cache_key {__MODULE__, :operations}
  @external_resource Application.app_dir(:beaver, "priv/generated/ods_dump.json")
  @on_load :clear_cache
  @doc false
  def clear_cache do
    :persistent_term.erase(@cache_key)
    :ok
  end

  @doc "Lookup an operation by name (e.g. \"affine.for\")."
  def lookup(op) do
    case Map.fetch(operations(), op) do
      {:ok, found} -> {:ok, found}
      :error -> {:error, "failed to find ODS dump of #{inspect(op)}"}
    end
  end

  @doc "Returns the cached map of all ODS operation definitions keyed by full op name."
  @spec all() :: %{optional(String.t()) => map()}
  def all, do: operations()

  @doc """
  Lists ODS operation records, optionally filtered by `:dialect`, `:search`, and `:limit`.
  """
  @spec list(keyword()) :: [map()]
  def list(opts \\ []) when is_list(opts) do
    dialect = opts[:dialect] && to_string(opts[:dialect])
    search = opts[:search] && String.downcase(to_string(opts[:search]))
    limit = opts[:limit]

    operations()
    |> Map.values()
    |> Enum.filter(&matches_filter?(&1, dialect, search))
    |> Enum.sort_by(& &1["name"])
    |> maybe_take(limit)
  end

  @doc """
  Returns a normalized, JSON-encodable schema map for an ODS operation, including
  its Beaver Elixir dialect module/function names and a minimal usage hint.
  """
  @spec schema(String.t()) :: {:ok, map()} | {:error, String.t()}
  def schema(op_name) when is_binary(op_name) do
    with {:ok, raw} <- lookup(op_name) do
      {:ok, build_schema(raw)}
    end
  end

  @doc """
  Formats a compact multi-line schema hint for an ODS operation, or `nil` when not found.
  """
  @spec format_hint(String.t() | map() | nil) :: String.t() | nil
  def format_hint(nil), do: nil

  def format_hint(op_name) when is_binary(op_name) do
    case schema(op_name) do
      {:ok, info} -> format_hint(info)
      {:error, _} -> nil
    end
  end

  def format_hint(%{"name" => name} = info) do
    elixir_call = "#{info["elixir_module"]}.#{info["elixir_function"]}"
    operands = format_decls(info["operands"])
    results = format_decls(info["results"])
    attrs = format_decls((info["attributes"] || []) ++ (info["properties"] || []))
    regions = format_regions(info["regions"])
    infer = if info["result_type_inference"], do: "yes (:infer supported)", else: "no"

    [
      "  op: #{name} (#{elixir_call})",
      "  operands: #{operands}",
      "  results: #{results} | result_type_inference: #{infer}",
      if(attrs != "none", do: "  attributes/properties: #{attrs}"),
      if(regions != "none", do: "  regions: #{regions}")
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n")
  end

  @doc """
  Validates candidate operation arguments against the ODS schema for `op_name`.

  Returns `{:ok, :valid}`, `{:ok, :unknown_op}`, or `{:error, issues}` where each issue is
  a structured map describing the mismatch. Discardable attributes are always permitted.
  """
  @spec validate_args(String.t(), map()) :: {:ok, :valid | :unknown_op} | {:error, [map()]}
  def validate_args(op_name, args) when is_binary(op_name) and is_map(args) do
    case lookup(op_name) do
      {:error, _} ->
        {:ok, :unknown_op}

      {:ok, op} ->
        issues =
          []
          |> validate_operands(op, Map.get(args, :operands, []))
          |> validate_results(op, Map.get(args, :results, []))
          |> validate_regions(op, Map.get(args, :regions, []))

        if issues == [], do: {:ok, :valid}, else: {:error, Enum.reverse(issues)}
    end
  end

  defp operations do
    case :persistent_term.get(@cache_key, :not_loaded) do
      :not_loaded -> load_operations()
      operations -> operations
    end
  end

  defp load_operations do
    operations =
      :beaver
      |> Application.app_dir("priv/generated/ods_dump.json")
      |> File.read!()
      |> JSON.decode!()
      |> Map.fetch!("dialects")
      |> Enum.flat_map(&Map.fetch!(&1, "operations"))
      |> Map.new(fn %{"name" => name} = op ->
        validate_operand_names!(op)
        {name, op}
      end)

    :persistent_term.put(@cache_key, operations)
    operations
  end

  defp validate_operand_names!(%{"name" => name} = op) do
    # Give anonymous operands temporary sequential names so multiple anonymous
    # operands are not mistaken for duplicate named operands.
    {operands, _} =
      Enum.map_reduce(op["operands"] || [], 0, fn operand, index ->
        if operand["name"] == "", do: {Map.put(operand, "name", "arg#{index}"), index + 1}, else: {operand, index}
      end)

    duplicates =
      operands
      |> Enum.map(& &1["name"])
      |> Enum.frequencies()
      |> Enum.filter(fn {_operand_name, count} -> count > 1 end)
      |> Enum.map(&elem(&1, 0))

    if duplicates != [],
      do: raise("Duplicate operand names found in ODS dump for operation '#{name}': #{inspect(duplicates)}")
  end

  defp fmt_constraint(constraint),
    do: if(String.contains?(constraint, "anonymous"), do: "anonymous/composite constraint", else: "`#{constraint}`")

  defp fmt_name(""), do: "anonymous"
  defp fmt_name(name), do: "`#{name}`"

  defp gen_if_exist(op, key) do
    decls = op[key]

    if decls do
      """

      ## #{String.capitalize(key)}
      #{Enum.map_join(decls, "\n", &"- #{fmt_name(&1["name"])} - #{&1["kind"]}, #{fmt_constraint(&1["constraint"])}, #{&1["description"]}")}
      """
    else
      ""
    end
  end

  @doc false
  def gen_doc(%{"name" => name} = op) do
    summary = op["summary"]
    description = op["description"]
    description = Regex.replace(~r{\(\.\./(.+?)\.md}, description, "(https://mlir.llvm.org/docs/\\1")
    description = Regex.replace(~r{\(\.\./(.+?)\/\#}, description, "(https://mlir.llvm.org/docs/\\1")
    description = Regex.replace(~r{\((.+?)\.md}, description, "(https://mlir.llvm.org/docs/Dialects/\\1")
    description = description |> String.replace("(Builtin/#", "(https://mlir.llvm.org/docs/Dialects/Builtin/#")
    summary = if summary != "", do: " - #{summary}", else: ""

    description =
      if description != "",
        do: """
        ## Description
        #{description}
        """,
        else: ""

    result_type_inference =
      if result_type_inference?(op), do: "This op has support for result type inference.", else: ""

    """
    `#{name}`#{summary}

    #{result_type_inference}
    """ <>
      gen_if_exist(op, "attributes") <> gen_if_exist(op, "operands") <> gen_if_exist(op, "results") <> description
  end

  def gen_doc(op) do
    case lookup(op) do
      {:ok, %{} = found} -> gen_doc(found)
      _ -> false
    end
  end

  def result_type_inference?(%{"result_type_inference" => result_type_inference}), do: result_type_inference

  def result_type_inference?(op) do
    case lookup(op) do
      {:ok, %{} = found} -> result_type_inference?(found)
      _ -> false
    end
  end

  defp matches_filter?(op, dialect, search) do
    name = op["name"] || ""
    dialect_ok? = is_nil(dialect) or String.starts_with?(name, dialect <> ".")

    search_ok? =
      is_nil(search) or
        String.contains?(String.downcase(name), search) or
        String.contains?(String.downcase(op["summary"] || ""), search)

    dialect_ok? and search_ok?
  end

  defp maybe_take(list, limit) when is_integer(limit) and limit >= 0, do: Enum.take(list, limit)
  defp maybe_take(list, _limit), do: list

  defp build_schema(%{"name" => name} = op) do
    {dialect, short_name} = split_op_name(name)
    elixir_module = "Beaver.MLIR.Dialect." <> Registry.normalize_dialect_name(dialect)
    elixir_function = short_name |> Registry.normalize_op_name() |> Atom.to_string()

    %{
      "name" => name,
      "dialect" => dialect,
      "elixir_module" => elixir_module,
      "elixir_function" => elixir_function,
      "summary" => op["summary"] || "",
      "result_type_inference" => op["result_type_inference"] == true,
      "has_folder" => op["has_folder"] == true,
      "assembly_format" => op["assembly_format"],
      "native_class_name" => op["native_class_name"],
      "operands" => op["operands"] || [],
      "results" => op["results"] || [],
      "attributes" => op["attributes"] || [],
      "properties" => op["properties"] || [],
      "regions" => op["regions"] || [],
      "traits" => op["traits"] || [],
      "example" => build_example(elixir_module, elixir_function, op)
    }
  end

  defp split_op_name(name) do
    case String.split(name, ".", parts: 2) do
      [dialect, short] -> {dialect, short}
      [only] -> {"builtin", only}
    end
  end

  defp build_example(elixir_module, elixir_function, op) do
    alias_name = elixir_module |> String.split(".") |> List.last()
    args = Enum.join(example_operand_args(op) ++ example_attr_args(op), ", ")
    results_str = example_results(op)

    if (op["regions"] || []) != [] do
      "#{alias_name}.#{elixir_function} [#{args}] do\n" <>
        "  region do\n    block do\n      ...\n    end\n  end\nend >>> #{results_str}"
    else
      "#{alias_name}.#{elixir_function}(#{args}) >>> #{results_str}"
    end
  end

  defp example_operand_args(op) do
    op
    |> Map.get("operands", [])
    |> Enum.with_index()
    |> Enum.map(fn {decl, idx} -> example_arg_name(decl["name"], idx) end)
  end

  defp example_arg_name(name, idx) when name in [nil, ""], do: "arg#{idx}"
  defp example_arg_name(name, _idx), do: Macro.underscore(name)

  defp example_attr_args(op) do
    (Map.get(op, "attributes", []) ++ Map.get(op, "properties", []))
    |> Enum.filter(&(&1["kind"] != "Optional"))
    |> Enum.take(3)
    |> Enum.map(fn decl -> "#{Macro.underscore(decl["name"] || "attr")}: ~a{...}" end)
  end

  defp example_results(%{"result_type_inference" => true}), do: ":infer"
  defp example_results(%{"results" => [_ | _]}), do: "~t{...}"
  defp example_results(_op), do: "[]"

  defp format_decls(nil), do: "none"
  defp format_decls([]), do: "none"

  defp format_decls(decls) do
    Enum.map_join(decls, ", ", fn decl ->
      label = if decl["name"] in [nil, ""], do: "anonymous", else: decl["name"]
      kind = decl["kind"] || "Property"
      "#{label}:#{kind}(#{decl["constraint"] || "any"})"
    end)
  end

  defp format_regions(nil), do: "none"
  defp format_regions([]), do: "none"

  defp format_regions(regions) do
    Enum.map_join(regions, ", ", fn region ->
      label = if region["name"] in [nil, ""], do: "region", else: region["name"]
      if region["variadic"], do: "#{label} (variadic)", else: label
    end)
  end

  defp validate_operands(issues, op, operands) when is_list(operands) do
    decls = op["operands"] || []

    if Keyword.keyword?(operands) and operands != [] do
      validate_named_operands(issues, op["name"], decls, operands)
    else
      validate_positional_operands(issues, op["name"], decls, operands)
    end
  end

  defp validate_operands(issues, _op, _operands), do: issues

  defp validate_named_operands(issues, op_name, decls, operands) do
    decl_names = Enum.map(decls, &(&1["name"] || ""))
    decl_keys = MapSet.new(decl_names, &Macro.underscore/1)
    provided_keys = Enum.map(operands, fn {k, _} -> k |> to_string() |> Macro.underscore() end)

    issues =
      provided_keys
      |> Enum.reject(&MapSet.member?(decl_keys, &1))
      |> Enum.reduce(issues, fn unknown, acc ->
        [
          %{
            "kind" => "unknown_operand",
            "op" => op_name,
            "operand" => unknown,
            "expected" => decl_names
          }
          | acc
        ]
      end)

    provided_set = MapSet.new(provided_keys)

    decls
    |> Enum.filter(&(&1["kind"] == "Single" and &1["name"] not in [nil, ""]))
    |> Enum.reduce(issues, fn decl, acc ->
      key = Macro.underscore(decl["name"])

      if MapSet.member?(provided_set, key) do
        acc
      else
        [%{"kind" => "missing_operand", "op" => op_name, "operand" => decl["name"]} | acc]
      end
    end)
  end

  defp validate_positional_operands(issues, op_name, decls, operands) do
    flexible? = Enum.any?(decls, &(&1["kind"] in ["Optional", "Variadic"]))

    if not flexible? and length(operands) != length(decls) do
      [
        %{
          "kind" => "operand_arity_mismatch",
          "op" => op_name,
          "expected" => length(decls),
          "actual" => length(operands)
        }
        | issues
      ]
    else
      issues
    end
  end

  defp validate_results(issues, op, :infer) do
    if op["result_type_inference"] == true do
      issues
    else
      [
        %{
          "kind" => "result_type_inference_unsupported",
          "op" => op["name"],
          "message" => "#{op["name"]} does not declare InferTypeOpInterface in ODS"
        }
        | issues
      ]
    end
  end

  defp validate_results(issues, op, results) when is_list(results) do
    decls = op["results"] || []
    flexible? = Enum.any?(decls, &(&1["kind"] in ["Optional", "Variadic"]))

    if not flexible? and length(results) != length(decls) do
      [
        %{
          "kind" => "result_arity_mismatch",
          "op" => op["name"],
          "expected" => length(decls),
          "actual" => length(results)
        }
        | issues
      ]
    else
      issues
    end
  end

  defp validate_results(issues, _op, _results), do: issues

  defp validate_regions(issues, op, regions) when is_list(regions) do
    decls = op["regions"] || []
    variadic? = Enum.any?(decls, &(&1["variadic"] == true))

    if not variadic? and length(regions) != length(decls) do
      [
        %{
          "kind" => "region_arity_mismatch",
          "op" => op["name"],
          "expected" => length(decls),
          "actual" => length(regions)
        }
        | issues
      ]
    else
      issues
    end
  end

  defp validate_regions(issues, _op, _regions), do: issues
end
