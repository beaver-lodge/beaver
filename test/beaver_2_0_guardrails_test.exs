defmodule Beaver.ArchitectureGuardrailsTest do
  use ExUnit.Case, async: true

  use Beaver

  alias Beaver.Core.BVIR
  alias Beaver.Deprecation
  alias Beaver.Wasm.Binary

  @moduletag :smoke

  test "Beaver 2.0 default core has zero Kinda, elixir_make, callback_bridge, or native/CMake dependencies" do
    root = Path.expand("..", __DIR__)
    mix_source = File.read!(Path.join(root, "mix.exs"))
    lock_source = File.read!(Path.join(root, "mix.lock"))

    assert Beaver.version() == "2.0.0-dev"

    refute String.contains?(mix_source, ":kinda")
    refute String.contains?(mix_source, ":elixir_make")
    refute String.contains?(lock_source, "\"kinda\"")
    refute String.contains?(lock_source, "\"elixir_make\"")

    for removed <- Deprecation.phase_3b_removed_paths() do
      refute File.exists?(Path.join(root, removed)),
             "expected retired 0.4.x path #{removed} to be deleted in Phase 3b"
    end

    refute File.dir?(Path.join(root, "native"))
    refute File.dir?(Path.join(root, "lib/beaver/mlir"))

    for mod <- Deprecation.retired_modules() do
      refute Code.ensure_loaded?(mod), "expected retired legacy module #{inspect(mod)} to be removed"
      assert is_binary(Deprecation.notice(mod))
    end
  end

  test "Beaver 2.0 Elixir core stays under RFC 0001 < 5,000 LOC and <= 40 cross-boundary ABI ceiling" do
    root = Path.expand("..", __DIR__)
    plan = Deprecation.retirement_plan()
    assert plan.status == :retired_in_2_0
    assert plan.lts_branch == "release/0.4-lts"

    elixir_loc =
      root
      |> Path.join("lib/**/*.ex")
      |> Path.wildcard()
      |> Enum.reduce(0, fn path, acc ->
        lines = path |> File.read!() |> String.split("\n") |> length()
        acc + lines
      end)

    assert elixir_loc > 0

    assert elixir_loc < Deprecation.elixir_core_loc_ceiling(),
           "Elixir core LOC #{elixir_loc} exceeded RFC 0001 ceiling #{Deprecation.elixir_core_loc_ceiling()}"

    core_h = File.read!(Path.join(root, "core/include/beaver_core.h"))
    llvm_h = File.read!(Path.join(root, "backends/llvm-lite/include/beaver_llvm_lite.h"))
    core_ops = Regex.scan(~r/\bBVR_OP_[A-Z0-9_]+\s*=/, core_h) |> length()
    llvm_fns = Regex.scan(~r/\bbvl_[a-z0-9_]+\s*\(/, llvm_h) |> length()

    assert core_ops > 0
    assert llvm_fns > 0
    assert core_ops + llvm_fns <= Deprecation.core_2_0_boundary_ceiling()

    mlir_mix = File.read!(Path.join(root, "backends/mlir/mix.exs"))
    refute String.contains?(mlir_mix, ":kinda")
    refute String.contains?(mlir_mix, "callback_bridge")
    refute String.contains?(mlir_mix, "capi_manifest")
  end

  test "`use Beaver` imports zero-pointer DSL and roundtrips BVIR1 without NIFs or LLVM" do
    mod =
      bvir_module "smoke_2_0" do
        bvir_fn "double_i64", [x: :i64], :i64 do
          y = add(x, x) >>> :i64
          ret(y)
        end
      end

    bin = BVIR.encode(mod)
    assert {:ok, ^mod} = BVIR.decode(bin)
  end

  test "pure-Elixir Beaver.Wasm.Binary parses valid WASM headers/exports and rejects invalid magic" do
    # Minimal valid WASM binary exporting func 0 as "run"
    export_section = <<1, 3, "run", 0, 0>>
    wasm = <<0x00, 0x61, 0x73, 0x6D, 1::little-32, 7, byte_size(export_section), export_section::binary>>

    parsed = Binary.parse(wasm)
    assert parsed.imports == []
    assert parsed.exports == [%{name: "run", kind: :func, index: 0}]
    assert_raise ArgumentError, ~r/not a WebAssembly binary/, fn -> Binary.parse("not-wasm") end
  end
end
