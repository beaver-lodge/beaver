defmodule Beaver.Inspect do
  @moduledoc """
  Machine-readable introspection over MLIR ODS operations, built-in passes,
  public Beaver APIs, and `Beaver.Slang` dynamic dialects.

  Designed for CLI inspection (`mix beaver.inspect`), tooling, and AI coding
  agents so signatures and schemas can be queried directly instead of guessed
  from compile-time generated modules.
  """

  alias Beaver.MLIR
  alias Beaver.MLIR.Dialect.Registry
  alias Beaver.MLIR.ODS

  @default_pass_modules [Beaver.MLIR.Transform, Beaver.MLIR.Conversion]

  @doc """
  Looks up the schema of an MLIR operation by its fully-qualified name (for
  example `"arith.cmpi"`).

  Pass `slang: [MyDialect]` to fall back to `Beaver.Slang` modules when the op
  is not present in the built-in ODS dump.
  """
  @spec op(String.t(), keyword()) :: {:ok, map()} | {:error, String.t()}
  def op(op_name, opts \\ []) when is_binary(op_name) and is_list(opts) do
    case ODS.Dump.schema(op_name) do
      {:ok, schema} -> {:ok, schema}
      {:error, _} = err -> find_slang_op(op_name, Keyword.get(opts, :slang, []), err)
    end
  end

  @doc """
  Lists ODS operations as compact summary maps, optionally filtered by
  `:dialect`, `:search`, and `:limit`.
  """
  @spec ops(keyword()) :: [map()]
  def ops(opts \\ []) when is_list(opts) do
    opts
    |> ODS.Dump.list()
    |> Enum.map(fn raw ->
      name = raw["name"]
      {dialect, short} = split_op_name(name)
      mod = Registry.normalize_dialect_name(dialect)
      fun = short |> Registry.normalize_op_name() |> Atom.to_string()

      %{
        "name" => name,
        "dialect" => dialect,
        "elixir" => "#{mod}.#{fun}",
        "summary" => raw["summary"] || "",
        "result_type_inference" => raw["result_type_inference"] == true
      }
    end)
  end

  @doc """
  Lists built-in MLIR passes exposed by `Beaver.MLIR.Transform` and
  `Beaver.MLIR.Conversion`.

  Options:
  - `:modules` - pass provider modules to inspect (defaults to `[Beaver.MLIR.Transform, Beaver.MLIR.Conversion]`).
  - `:search` - case-insensitive substring filter over argument, function name, pass name, or description.
  - `:limit` - maximum number of results.
  """
  @spec passes(keyword()) :: [map()]
  def passes(opts \\ []) when is_list(opts) do
    modules = Keyword.get(opts, :modules, @default_pass_modules)
    search = opts[:search] && String.downcase(to_string(opts[:search]))

    modules
    |> Enum.flat_map(&module_passes/1)
    |> Enum.filter(&pass_matches?(&1, search))
    |> Enum.sort_by(&{&1["argument"], &1["elixir_module"]})
    |> maybe_take(opts[:limit])
  end

  @doc """
  Inspects public Beaver modules and their exported functions.

  Options:
  - `:module` - exact module atom/string or prefix string (for example `"Beaver.MLIR.RewriterBase"`).
  - `:search` - case-insensitive substring filter across module name, function name, and doc summary.
  - `:include_capi` - include `Beaver.MLIR.CAPI.*` modules when `true` (default `false`).
  - `:limit` - maximum number of modules to return.
  """
  @spec api(keyword()) :: [map()]
  def api(opts \\ []) when is_list(opts) do
    include_capi? = Keyword.get(opts, :include_capi, false)
    module_filter = normalize_module_filter(opts[:module])
    search = opts[:search] && String.downcase(to_string(opts[:search]))

    candidate_modules(module_filter, include_capi?)
    |> Enum.map(&inspect_module_api(&1, search))
    |> Enum.reject(&is_nil/1)
    |> Enum.sort_by(& &1["module"])
    |> maybe_take(opts[:limit])
  end

  @doc """
  Inspects a `Beaver.Slang` dialect module, returning its dialect name, schema
  digest, layers, operations, traits, interfaces, canonicalizers, and optional
  IRDL text (`irdl: true`).
  """
  @spec slang(module() | String.t(), keyword()) :: {:ok, map()} | {:error, String.t()}
  def slang(module_or_name, opts \\ []) when is_list(opts) do
    with {:ok, mod} <- resolve_module(module_or_name),
         :ok <- ensure_slang_module(mod) do
      dialect = mod.__slang_dialect_name__()
      traits_by_op = index_by_full_name(mod.__slang_traits__(), dialect)
      interfaces_by_op = index_by_full_name(mod.__slang_interfaces__(), dialect)
      canonicalizers_by_op = index_by_full_name(mod.__slang_canonicalizers__(), dialect)

      operations =
        for full_name <- mod.__slang_operations__() do
          %{
            "name" => full_name,
            "layer" => stringify_optional(mod.__slang_layer__(full_name)),
            "metadata" => sanitize_json(mod.__slang_metadata__(full_name)),
            "traits" => summarize_traits(Map.get(traits_by_op, full_name, [])),
            "interfaces" => Map.get(interfaces_by_op, full_name, []) |> Keyword.keys() |> Enum.map(&Atom.to_string/1),
            "canonicalize" => Map.has_key?(canonicalizers_by_op, full_name)
          }
        end

      info = %{
        "module" => inspect(mod),
        "dialect" => dialect,
        "schema_digest" => mod.__slang_schema_digest__(),
        "layers" => Enum.map(mod.__slang_layers__(), &stringify_optional/1),
        "operations" => operations
      }

      info = if Keyword.get(opts, :irdl, false), do: Map.put(info, "irdl", render_slang_irdl(mod)), else: info
      {:ok, info}
    end
  end

  @doc "Validates candidate op arguments against ODS definitions. See `Beaver.MLIR.ODS.Dump.validate_args/2`."
  @spec validate_op_args(String.t(), map()) :: {:ok, :valid | :unknown_op} | {:error, [map()]}
  defdelegate validate_op_args(op_name, args), to: ODS.Dump, as: :validate_args

  defp find_slang_op(_op_name, [], err), do: err

  defp find_slang_op(op_name, slang_modules, err) do
    Enum.find_value(slang_modules, err, fn mod ->
      with {:ok, info} <- slang(mod),
           op when not is_nil(op) <- Enum.find(info["operations"], &(&1["name"] == op_name)) do
        {:ok, Map.merge(op, %{"dialect" => info["dialect"], "slang_module" => info["module"]})}
      else
        _ -> nil
      end
    end)
  end

  defp split_op_name(name) do
    case String.split(name, ".", parts: 2) do
      [dialect, short] -> {dialect, short}
      [only] -> {"builtin", only}
    end
  end

  defp module_passes(mod) do
    Code.ensure_loaded(mod)

    case Code.fetch_docs(mod) do
      {:docs_v1, _, _, _, _, _, docs} ->
        docs
        |> Enum.flat_map(&extract_pass_doc(mod, &1))

      _ ->
        []
    end
  end

  defp extract_pass_doc(mod, {{:function, fun, 0}, _line, _sig, %{"en" => doc}, _meta}) do
    case parse_pass_doc(doc) do
      {:ok, arg_name, pass_name, description} ->
        [
          %{
            "argument" => arg_name,
            "pass_name" => pass_name,
            "elixir_module" => inspect(mod),
            "elixir_function" => Atom.to_string(fun),
            "description" => description
          }
        ]

      :error ->
        []
    end
  end

  defp extract_pass_doc(_mod, _entry), do: []

  defp parse_pass_doc(doc) do
    with [_, arg_name] <- Regex.run(~r/### Argument name in MLIR CLI\s+`([^`]+)`/, doc),
         [_, pass_name] <- Regex.run(~r/### Pass name in TableGen\s+`([^`]+)`/, doc) do
      description = doc |> String.split("### Argument name in MLIR CLI", parts: 2) |> hd() |> String.trim()
      {:ok, arg_name, pass_name, description}
    else
      _ -> :error
    end
  end

  defp pass_matches?(_pass, nil), do: true

  defp pass_matches?(pass, search) do
    Enum.any?(
      [pass["argument"], pass["pass_name"], pass["elixir_function"], pass["description"]],
      &String.contains?(String.downcase(&1 || ""), search)
    )
  end

  defp normalize_module_filter(nil), do: nil
  defp normalize_module_filter(mod) when is_atom(mod), do: inspect(mod)
  defp normalize_module_filter(mod) when is_binary(mod), do: String.trim_leading(mod, "Elixir.")

  defp candidate_modules(module_filter, include_capi?) do
    loaded_beaver_modules()
    |> Enum.filter(&module_matches?(&1, module_filter, include_capi?))
  end

  defp loaded_beaver_modules do
    case Application.spec(:beaver, :modules) do
      mods when is_list(mods) and mods != [] -> mods
      _ -> :code.all_loaded() |> Enum.map(&elem(&1, 0))
    end
  end

  defp module_matches?(mod, module_filter, include_capi?) do
    name = inspect(mod)
    beaver? = name == "Beaver" or String.starts_with?(name, "Beaver.")
    capi_ok? = include_capi? or not String.starts_with?(name, "Beaver.MLIR.CAPI")
    filter_ok? = is_nil(module_filter) or name == module_filter or String.starts_with?(name, module_filter <> ".")
    beaver? and capi_ok? and filter_ok?
  end

  defp inspect_module_api(mod, search) do
    Code.ensure_loaded(mod)
    mod_name = inspect(mod)

    case Code.fetch_docs(mod) do
      {:docs_v1, _, _, _, :hidden, _, _} ->
        nil

      {:docs_v1, _, _, _, mod_doc, _, docs} ->
        summary = first_doc_line(mod_doc)
        mod_matches? = is_nil(search) or String.contains?(String.downcase(mod_name), search)
        functions = extract_public_functions(docs, if(mod_matches?, do: nil, else: search))

        if mod_matches? or functions != [] do
          %{"module" => mod_name, "summary" => summary, "functions" => functions}
        else
          nil
        end

      _ ->
        nil
    end
  end

  defp extract_public_functions(docs, search) do
    docs
    |> Enum.flat_map(fn
      {{kind, name, arity}, _line, _sig, doc, _meta}
      when kind in [:function, :macro] and doc != :hidden ->
        summary = first_doc_line(doc)

        if is_nil(search) or
             String.contains?(String.downcase(Atom.to_string(name)), search) or
             String.contains?(String.downcase(summary), search) do
          [%{"name" => Atom.to_string(name), "arity" => arity, "kind" => Atom.to_string(kind), "doc" => summary}]
        else
          []
        end

      _ ->
        []
    end)
    |> Enum.sort_by(&{&1["name"], &1["arity"]})
  end

  defp first_doc_line(%{"en" => text}) when is_binary(text) do
    text |> String.trim() |> String.split("\n", parts: 2) |> hd() |> String.trim()
  end

  defp first_doc_line(_), do: ""

  defp resolve_module(mod) when is_atom(mod) do
    case Code.ensure_loaded(mod) do
      {:module, loaded} -> {:ok, loaded}
      {:error, reason} -> {:error, "could not load module #{inspect(mod)}: #{inspect(reason)}"}
    end
  end

  defp resolve_module(name) when is_binary(name) do
    trimmed = String.trim_leading(name, "Elixir.")
    mod = Module.safe_concat(["Elixir" | String.split(trimmed, ".")])
    resolve_module(mod)
  rescue
    ArgumentError -> {:error, "unknown module #{inspect(name)}"}
  end

  defp ensure_slang_module(mod) do
    if function_exported?(mod, :__slang_dialect_name__, 0) and
         function_exported?(mod, :__slang_operations__, 0) do
      :ok
    else
      {:error, "#{inspect(mod)} is not a Beaver.Slang dialect module"}
    end
  end

  defp index_by_full_name(entries, dialect) do
    prefix = dialect <> "."

    Map.new(entries, fn {name, value} ->
      key = if String.starts_with?(name, prefix), do: name, else: prefix <> name
      {key, value}
    end)
  end

  defp render_slang_irdl(mod) do
    MLIR.Context.with_context(fn ctx ->
      MLIR.Module.with_module(mod.__slang_dialect__(ctx), fn irdl_mod ->
        MLIR.to_string(irdl_mod)
      end)
    end)
  end

  defp summarize_traits(traits) do
    Enum.map(traits, fn
      atom when is_atom(atom) -> Atom.to_string(atom)
      {name, _opts} when is_atom(name) or is_binary(name) -> to_string(name)
      other -> inspect(other)
    end)
  end

  defp stringify_optional(nil), do: nil
  defp stringify_optional(v) when is_atom(v), do: Atom.to_string(v)
  defp stringify_optional(v), do: to_string(v)

  defp sanitize_json(map) when is_map(map) do
    Map.new(map, fn {k, v} -> {to_string(k), sanitize_json(v)} end)
  end

  defp sanitize_json(list) when is_list(list), do: Enum.map(list, &sanitize_json/1)
  defp sanitize_json(v) when is_binary(v) or is_number(v) or is_boolean(v) or is_nil(v), do: v
  defp sanitize_json(v) when is_atom(v), do: Atom.to_string(v)
  defp sanitize_json(v), do: inspect(v)

  defp maybe_take(list, limit) when is_integer(limit) and limit >= 0, do: Enum.take(list, limit)
  defp maybe_take(list, _limit), do: list
end
