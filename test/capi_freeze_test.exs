defmodule Beaver.CAPIFreezeTest do
  use ExUnit.Case, async: true

  alias Beaver.Deprecation
  alias Beaver.MLIR.CAPI
  alias Kinda.CodeGen.DeclarationManifest

  @moduletag :smoke

  test "generated CAPI nif_decls count does not exceed RFC 0001 Phase 1 freeze ceiling" do
    manifest = CAPI.CodeGen.declaration_manifest()
    decls = DeclarationManifest.nif_decls(manifest)
    ceiling = Deprecation.capi_freeze_ceiling()

    assert length(decls) <= ceiling,
           "CAPI surface grew past RFC 0001 freeze ceiling: #{length(decls)} > #{ceiling}"
  end

  test "callback_bridge manifest count does not exceed RFC 0001 Phase 1 freeze ceiling" do
    priv_dir = :beaver |> :code.priv_dir() |> List.to_string()
    callback_manifest = priv_dir |> Path.join("capi_callback_bridge.json") |> File.read!() |> JSON.decode!()
    entries = Map.fetch!(callback_manifest, "entries")
    ceiling = Deprecation.callback_bridge_freeze_ceiling()

    assert length(entries) <= ceiling,
           "callback_bridge grew past RFC 0001 freeze ceiling: #{length(entries)} > #{ceiling}"
  end

  test "every module registered in Beaver.Deprecation is loaded and carries a deprecation notice" do
    modules = Deprecation.frozen_modules()
    assert Beaver.MLIR.CAPI in modules
    assert Beaver.MLIR.CallbackServer in modules
    assert Beaver.MLIR.ExternalInterface in modules

    for mod <- modules do
      assert Code.ensure_loaded?(mod), "expected frozen module #{inspect(mod)} to be compiled"
      notice = Deprecation.notice(mod)
      assert is_binary(notice) and String.contains?(notice, "RFC 0001")
    end
  end

  test "Beaver 2.0 default core boundary stays within RFC 0001 <= 40 ceiling and retirement plan is complete" do
    plan = Deprecation.retirement_plan()
    assert plan.lts_branch == "release/0.4-lts"
    assert plan.core_boundary_ceiling == 40
    assert "lib/beaver/mlir/capi.ex" in plan.removable_paths
    assert "native/src/callback_bridge.zig" in plan.removable_paths
    assert map_size(plan.replacements) >= 6

    root = Path.expand("..", __DIR__)
    core_h = File.read!(Path.join(root, "core/include/beaver_core.h"))
    llvm_h = File.read!(Path.join(root, "backends/llvm-lite/include/beaver_llvm_lite.h"))

    core_ops = Regex.scan(~r/\bBVR_OP_[A-Z0-9_]+\s*=/, core_h) |> length()
    llvm_fns = Regex.scan(~r/\bbvl_[a-z0-9_]+\s*\(/, llvm_h) |> length()
    total_boundary = core_ops + llvm_fns

    assert core_ops > 0
    assert llvm_fns > 0
    assert total_boundary <= Deprecation.core_2_0_boundary_ceiling()

    mlir_mix = File.read!(Path.join(root, "backends/mlir/mix.exs"))
    refute String.contains?(mlir_mix, ":kinda")
    refute String.contains?(mlir_mix, "callback_bridge")
    refute String.contains?(mlir_mix, "capi_manifest")
  end
end
