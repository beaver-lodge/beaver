defmodule BeaverCheckTaskTest do
  use ExUnit.Case, async: true
  import ExUnit.CaptureIO
  alias Mix.Tasks.Beaver.Check

  @moduletag :smoke

  test "plan/2 builds ordered step lists for default, --fast, and --format-only modes" do
    default_steps = Check.plan([], zig_available?: true)
    assert Enum.map(default_steps, & &1.name) == ["mix_format", "zig_format", "compile", "credo", "test"]

    fast_steps = Check.plan([fast: true, no_zig: true], zig_available?: true)
    assert Enum.map(fast_steps, & &1.name) == ["mix_format", "compile", "credo", "test"]
    assert List.last(fast_steps).args == ["test", "--only", "smoke"]

    format_only = Check.plan([format_only: true], zig_available?: false)
    assert Enum.map(format_only, & &1.name) == ["mix_format"]
  end

  test "execute/2 emits valid JSON report and raises on failing step" do
    ok_runner = fn _cmd, _args, _env -> {"ok", 0} end

    json_out =
      capture_io(fn ->
        report = Check.execute(["--fast", "--no-zig", "--json"], runner: ok_runner, zig_available?: false)
        assert report["status"] == "ok"
      end)

    decoded = JSON.decode!(json_out)
    assert decoded["status"] == "ok"
    assert length(decoded["steps"]) == 4

    failing_runner = fn
      "mix", ["credo"], _env -> {"credo issue found", 1}
      _cmd, _args, _env -> {"ok", 0}
    end

    assert_raise Mix.Error, ~r/beaver\.check failed: credo/, fn ->
      capture_io(fn ->
        Check.execute(["--fast", "--no-zig"], runner: failing_runner, zig_available?: false)
      end)
    end
  end
end
