defmodule Mix.Tasks.Beaver.Check do
  @shortdoc "Run Beaver formatting, static analysis, and scoped test checks"

  @moduledoc """
  Orchestrates repository health checks in a single command with optional JSON output.

  ## Usage

      mix beaver.check [--fast] [--format-only] [--no-zig] [--no-credo] [--no-test] [--only TAG] [--json]

  Flags:
  - `--fast` - runs `mix test --only smoke` instead of the full test suite.
  - `--format-only` - runs only Elixir and Zig formatting checks (no native compile or tests).
  - `--no-zig` - skips `zig fmt --check native build.zig`.
  - `--no-credo` - skips `mix credo`.
  - `--no-test` - skips `mix test`.
  - `--only TAG` - forwards `--only TAG` to `mix test`.
  - `--json` - prints a machine-readable JSON report.
  """

  use Mix.Task

  @switches [
    fast: :boolean,
    format_only: :boolean,
    no_zig: :boolean,
    no_credo: :boolean,
    no_test: :boolean,
    only: :string,
    json: :boolean
  ]

  @impl Mix.Task
  def run(args), do: execute(args, [])

  @doc false
  @spec execute([String.t()], keyword()) :: map()
  def execute(args, opts \\ []) when is_list(args) and is_list(opts) do
    {switches, positional} = OptionParser.parse!(args, strict: @switches)
    if positional != [], do: Mix.raise("unexpected positional arguments: #{inspect(positional)}")

    runner = Keyword.get(opts, :runner, &default_runner/3)
    zig_available? = Keyword.get_lazy(opts, :zig_available?, fn -> System.find_executable("zig") != nil end)
    steps = plan(switches, zig_available?: zig_available?)

    results = Enum.map(steps, &run_step(&1, runner))
    ok? = Enum.all?(results, &(&1["status"] == "ok"))
    report = %{"status" => if(ok?, do: "ok", else: "failed"), "steps" => results}

    if Keyword.get(switches, :json, false) do
      IO.puts(JSON.encode!(report))
    else
      IO.puts(format_report(report))
    end

    unless ok? do
      failed = results |> Enum.filter(&(&1["status"] != "ok")) |> Enum.map_join(", ", & &1["name"])
      Mix.raise("beaver.check failed: #{failed}")
    end

    report
  end

  @doc "Builds the ordered list of check steps from parsed CLI switches."
  @spec plan(keyword(), keyword()) :: [map()]
  def plan(switches, opts \\ []) when is_list(switches) and is_list(opts) do
    zig_available? = Keyword.get(opts, :zig_available?, true)
    format_only? = Keyword.get(switches, :format_only, false)

    steps = [
      step("mix_format", "mix", ["format", "--check-formatted"], [])
    ]

    steps =
      if not Keyword.get(switches, :no_zig, false) and zig_available? do
        steps ++ [step("zig_format", "zig", ["fmt", "--check", "native", "build.zig"], [])]
      else
        steps
      end

    if format_only? do
      steps
    else
      steps
      |> append_compile_step()
      |> maybe_append_credo(switches)
      |> maybe_append_test(switches)
    end
  end

  defp append_compile_step(steps) do
    steps ++ [step("compile", "mix", ["compile", "--warnings-as-errors"], [{"MIX_ENV", "test"}])]
  end

  defp maybe_append_credo(steps, switches) do
    if Keyword.get(switches, :no_credo, false) do
      steps
    else
      steps ++ [step("credo", "mix", ["credo"], [])]
    end
  end

  defp maybe_append_test(steps, switches) do
    if Keyword.get(switches, :no_test, false) do
      steps
    else
      test_args =
        cond do
          tag = switches[:only] -> ["test", "--only", tag]
          Keyword.get(switches, :fast, false) -> ["test", "--only", "smoke"]
          true -> ["test", "--exclude", "vulkan", "--exclude", "todo"]
        end

      steps ++ [step("test", "mix", test_args, [{"MIX_ENV", "test"}])]
    end
  end

  defp step(name, cmd, args, env), do: %{name: name, cmd: cmd, args: args, env: env}

  defp run_step(%{name: name, cmd: cmd, args: args, env: env}, runner) do
    start_ms = System.monotonic_time(:millisecond)
    {output, exit_code} = runner.(cmd, args, env)
    duration_ms = max(System.monotonic_time(:millisecond) - start_ms, 0)

    %{
      "name" => name,
      "command" => Enum.join([cmd | args], " "),
      "status" => if(exit_code == 0, do: "ok", else: "failed"),
      "exit_code" => exit_code,
      "duration_ms" => duration_ms,
      "output" => if(exit_code == 0, do: "", else: truncate_output(output, 40))
    }
  end

  defp default_runner(cmd, args, env) do
    System.cmd(cmd, args, env: env, stderr_to_stdout: true)
  end

  defp format_report(%{"status" => status, "steps" => steps}) do
    lines =
      Enum.map(steps, fn s ->
        mark = if s["status"] == "ok", do: "PASS", else: "FAIL"
        line = "[#{mark}] #{s["name"]} (#{s["duration_ms"]} ms): #{s["command"]}"
        if s["output"] != "", do: line <> "\n" <> s["output"], else: line
      end)

    Enum.join(["beaver.check: #{status}" | lines], "\n")
  end

  defp truncate_output(output, max_lines) do
    lines = String.split(output, "\n")

    if length(lines) > max_lines do
      lines |> Enum.take(-max_lines) |> Enum.join("\n")
    else
      String.trim(output)
    end
  end
end
