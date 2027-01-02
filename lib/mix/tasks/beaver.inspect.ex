defmodule Mix.Tasks.Beaver.Inspect do
  @shortdoc "Inspect MLIR ODS ops, passes, public Beaver APIs, and Slang dialects"

  @moduledoc """
  Inspects Beaver's compile-time generated MLIR surface in human-readable or
  JSON format.

  ## Usage

      mix beaver.inspect op arith.cmpi [--json]
      mix beaver.inspect ops [--dialect arith] [--search add] [--limit 20] [--json]
      mix beaver.inspect pass [--search gpu] [--limit 20] [--json]
      mix beaver.inspect api [Beaver.MLIR.RewriterBase] [--search replace] [--limit 20] [--include-capi] [--json]
      mix beaver.inspect slang MyDialect [--irdl] [--json]
  """

  use Mix.Task
  alias Beaver.MLIR.ODS.Dump

  @switches [
    json: :boolean,
    dialect: :string,
    search: :string,
    limit: :integer,
    irdl: :boolean,
    include_capi: :boolean
  ]

  @impl Mix.Task
  def run(args) do
    ensure_beaver_started()
    {switches, positional} = OptionParser.parse!(args, strict: @switches)
    json? = Keyword.get(switches, :json, false)

    case dispatch(positional, switches) do
      {:ok, kind, payload} ->
        IO.puts(format_output(kind, payload, json?))

      {:error, reason} ->
        Mix.raise(reason)
    end
  end

  defp ensure_beaver_started do
    unless List.keymember?(Application.started_applications(), :beaver, 0) do
      Mix.Task.run("app.start")
    end
  end

  defp dispatch(["op", op_name], _switches) do
    case Beaver.Inspect.op(op_name) do
      {:ok, schema} -> {:ok, :op, schema}
      {:error, reason} -> {:error, reason}
    end
  end

  defp dispatch(["ops"], switches) do
    opts = Keyword.take(switches, [:dialect, :search, :limit])
    {:ok, :ops, Beaver.Inspect.ops(opts)}
  end

  defp dispatch(["pass"], switches) do
    opts = Keyword.take(switches, [:search, :limit])
    {:ok, :passes, Beaver.Inspect.passes(opts)}
  end

  defp dispatch(["passes"], switches), do: dispatch(["pass"], switches)

  defp dispatch(["api"], switches) do
    opts = Keyword.take(switches, [:search, :limit, :include_capi])
    {:ok, :api, Beaver.Inspect.api(opts)}
  end

  defp dispatch(["api", module_name], switches) do
    opts = switches |> Keyword.take([:search, :limit, :include_capi]) |> Keyword.put(:module, module_name)
    {:ok, :api, Beaver.Inspect.api(opts)}
  end

  defp dispatch(["slang", module_name], switches) do
    opts = Keyword.take(switches, [:irdl])

    case Beaver.Inspect.slang(module_name, opts) do
      {:ok, info} -> {:ok, :slang, info}
      {:error, reason} -> {:error, reason}
    end
  end

  defp dispatch(_other, _switches) do
    {:error,
     "Usage: mix beaver.inspect <op <name> | ops | pass | api [Module] | slang <Module>> " <>
       "[--json] [--dialect D] [--search S] [--limit N]"}
  end

  defp format_output(_kind, payload, true), do: JSON.encode!(payload)
  defp format_output(:op, schema, false), do: format_op(schema)
  defp format_output(:ops, ops, false), do: format_ops(ops)
  defp format_output(:passes, passes, false), do: format_passes(passes)
  defp format_output(:api, modules, false), do: format_api(modules)
  defp format_output(:slang, info, false), do: format_slang(info)

  defp format_op(schema) do
    hint = Dump.format_hint(schema) || schema["name"]

    [
      "#{schema["name"]} — #{schema["summary"]}",
      hint,
      "Example:\n  #{schema["example"]}"
    ]
    |> Enum.join("\n")
  end

  defp format_ops([]), do: "No matching operations found."

  defp format_ops(ops) do
    Enum.map_join(ops, "\n", fn op ->
      "#{op["name"]} (#{op["elixir"]}) - #{op["summary"]}"
    end)
  end

  defp format_passes([]), do: "No matching passes found."

  defp format_passes(passes) do
    Enum.map_join(passes, "\n", fn p ->
      "#{p["argument"]} -> #{p["elixir_module"]}.#{p["elixir_function"]}/1 (#{p["pass_name"]})"
    end)
  end

  defp format_api([]), do: "No matching Beaver APIs found."

  defp format_api(modules) do
    Enum.map_join(modules, "\n\n", fn mod ->
      funs = Enum.map_join(mod["functions"], "\n", &"  #{&1["name"]}/#{&1["arity"]} - #{&1["doc"]}")
      "#{mod["module"]} — #{mod["summary"]}\n#{funs}"
    end)
  end

  defp format_slang(info) do
    ops =
      Enum.map_join(info["operations"], "\n", fn op ->
        "  #{op["name"]} (layer: #{op["layer"] || "none"}, canonicalize: #{op["canonicalize"]})"
      end)

    base =
      "#{info["module"]} (dialect: #{info["dialect"]}, digest: #{info["schema_digest"]})\n" <>
        "Operations:\n#{ops}"

    if info["irdl"], do: base <> "\n\nIRDL:\n" <> info["irdl"], else: base
  end
end
