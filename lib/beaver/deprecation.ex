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

  @doc "Maximum permitted generated `nif_decls` count in `capi_manifest.json`."
  @spec capi_freeze_ceiling() :: pos_integer()
  def capi_freeze_ceiling, do: @capi_freeze_ceiling

  @doc "Maximum permitted entries in `capi_callback_bridge.json`."
  @spec callback_bridge_freeze_ceiling() :: pos_integer()
  def callback_bridge_freeze_ceiling, do: @callback_bridge_freeze_ceiling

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
end
