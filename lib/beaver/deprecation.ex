defmodule Beaver.Deprecation do
  @moduledoc """
  RFC 0001 Phase 1 freeze and deprecation registry for legacy fine-grained C-API
  wrappers and C++->BEAM re-entrant callback surfaces.

  During Phase 1–2, legacy `0.4.x` APIs remain functional so existing downstream
  code and `--warnings-as-errors` builds stay green, while CI guardrails enforce
  that neither the fine-grained `capi*` surface nor `callback_bridge` grows.
  """

  @capi_freeze_ceiling 2_154
  @callback_bridge_freeze_ceiling 25
  @core_2_0_boundary_ceiling 40

  @frozen_modules [
    {Beaver.MLIR.CAPI, "Frozen in RFC 0001 Phase 1; use coarse-grained Binary IR / Beaver.LLVM.Lite instead."},
    {Beaver.MLIR.CAPI.Raw, "Frozen in RFC 0001 Phase 1; raw per-op MLIR NIFs will be retired in Beaver 2.0."},
    {Beaver.MLIR.CAPI.CodeGen, "Frozen in RFC 0001 Phase 1; Kinda full C-API reflection is scheduled for removal."},
    {Beaver.MLIR.CallbackServer,
     "Frozen in RFC 0001 Phase 1; C++->BEAM re-entrant callbacks will be replaced by declarative rules / WASM passes."},
    {Beaver.MLIR.ExternalInterface,
     "Frozen in RFC 0001 Phase 1; callback-backed MLIR interfaces will be retired in Beaver 2.0."},
    {Beaver.MLIR.ExternalPass,
     "Frozen in RFC 0001 Phase 1; callback-backed external C-API passes will be retired in Beaver 2.0."}
  ]

  @phase_3b_removable_paths [
    "lib/beaver/mlir/capi.ex",
    "lib/beaver/mlir/capi/",
    "lib/beaver/mlir/callback_server.ex",
    "lib/beaver/mlir/external_interface.ex",
    "lib/beaver/mlir/external_pass.ex",
    "native/tools/capi/",
    "native/src/callback_bridge.zig",
    "native/src/callback_bridge_runtime.zig",
    "native/src/ir_fast.zig",
    "native/CMakeLists.txt"
  ]

  @doc "Maximum permitted generated `nif_decls` count in `capi_manifest.json`."
  @spec capi_freeze_ceiling() :: pos_integer()
  def capi_freeze_ceiling, do: @capi_freeze_ceiling

  @doc "Maximum permitted entries in `capi_callback_bridge.json`."
  @spec callback_bridge_freeze_ceiling() :: pos_integer()
  def callback_bridge_freeze_ceiling, do: @callback_bridge_freeze_ceiling

  @doc "Maximum permitted cross-boundary ABI operations/symbols for Beaver 2.0 default core (RFC 0001)."
  @spec core_2_0_boundary_ceiling() :: pos_integer()
  def core_2_0_boundary_ceiling, do: @core_2_0_boundary_ceiling

  @doc "Modules frozen for new additions under RFC 0001 Phase 1."
  @spec frozen_modules() :: [module()]
  def frozen_modules, do: Enum.map(@frozen_modules, &elem(&1, 0))

  @doc "Returns the deprecation/freeze rationale for a frozen module, or `nil`."
  @spec notice(module()) :: String.t() | nil
  def notice(module) when is_atom(module) do
    case List.keyfind(@frozen_modules, module, 0) do
      {^module, message} -> message
      nil -> nil
    end
  end

  @doc "Legacy 0.4.x paths scheduled for deletion in Phase 3b once `release/0.4-lts` is branched."
  @spec phase_3b_removable_paths() :: [String.t()]
  def phase_3b_removable_paths, do: @phase_3b_removable_paths

  @doc """
  Structured RFC 0001 Phase 3 retirement plan mapping legacy 0.4.x components to their
  Beaver 2.0 replacements.
  """
  @spec retirement_plan() :: map()
  def retirement_plan do
    %{
      lts_branch: "release/0.4-lts",
      core_boundary_ceiling: @core_2_0_boundary_ceiling,
      removable_paths: @phase_3b_removable_paths,
      replacements: %{
        "Beaver.MLIR.CAPI*" => "Beaver.Core + Beaver.Core.DSL (MoonBit BVIR1)",
        "Beaver.MLIR.ExecutionEngine / Beaver.LLVM" => "Beaver.LLVM.Lite (headerless dlopen libLLVM 18..24)",
        "Beaver.Execution" => "Beaver.Build.Worker (supervised out-of-proc SIGKILL isolation)",
        "Beaver.MLIR.{Triton,CUDA,Transform}" => "optional :beaver_mlir package (backends/mlir/)",
        "Beaver.MLIR.CallbackServer / ExternalPass" => "declarative passes / pure BVIR transforms / WASM plugins",
        "Kinda + clang -ast-dump + CMake" => "MoonBit native core + thin Mix integration"
      }
    }
  end
end
