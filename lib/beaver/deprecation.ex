defmodule Beaver.Deprecation do
  @moduledoc """
  RFC 0001 Phase 3b retirement manifest and Beaver 2.0 architecture invariants.

  All legacy `0.4.x` fine-grained MLIR C-API NIF wrappers (`Beaver.MLIR.CAPI*`),
  C++->BEAM re-entrant callback surfaces (`callback_bridge`, `CallbackServer`,
  `ExternalInterface`, `ExternalPass`), `Kinda`, and the `native/` CMake/Zig build
  have been retired from the default Beaver 2.0 core. Existing `0.4.x` consumers
  should track the `release/0.4-lts` maintenance branch and follow
  `guides/beaver-2-0-migration.md`.
  """

  @core_2_0_boundary_ceiling 40
  @elixir_core_loc_ceiling 5_000

  @retired_modules [
    {Beaver.MLIR.CAPI, "Retired in Beaver 2.0; use Beaver.Core + Beaver.Core.DSL (MoonBit BVIR1)."},
    {Beaver.MLIR.CAPI.Raw, "Retired in Beaver 2.0; raw per-op MLIR NIFs removed."},
    {Beaver.MLIR.CAPI.CodeGen, "Retired in Beaver 2.0; Kinda C-API reflection removed."},
    {Beaver.MLIR.CallbackServer, "Retired in Beaver 2.0; C++->BEAM re-entrant callbacks removed."},
    {Beaver.MLIR.ExternalInterface, "Retired in Beaver 2.0; callback-backed MLIR interfaces removed."},
    {Beaver.MLIR.ExternalPass, "Retired in Beaver 2.0; callback-backed external passes removed."}
  ]

  @phase_3b_removed_paths [
    "lib/beaver/mlir/capi.ex",
    "lib/beaver/mlir/callback_server.ex",
    "lib/beaver/mlir/external_interface.ex",
    "lib/beaver/mlir/external_pass.ex",
    "native/tools/capi/",
    "native/src/callback_bridge.zig",
    "native/src/ir_fast.zig",
    "native/CMakeLists.txt",
    "build.zig",
    "Makefile"
  ]

  @doc "Maximum permitted cross-boundary C/wire ABI entries for Beaver 2.0 default core (RFC 0001)."
  @spec core_2_0_boundary_ceiling() :: pos_integer()
  def core_2_0_boundary_ceiling, do: @core_2_0_boundary_ceiling

  @doc "Maximum permitted Elixir core layer LOC in `lib/` (RFC 0001 Section 5)."
  @spec elixir_core_loc_ceiling() :: pos_integer()
  def elixir_core_loc_ceiling, do: @elixir_core_loc_ceiling

  @doc "Legacy 0.4.x modules retired in Beaver 2.0 Phase 3b."
  @spec retired_modules() :: [module()]
  def retired_modules, do: Enum.map(@retired_modules, &elem(&1, 0))

  @doc "Returns the retirement rationale and Beaver 2.0 replacement for a legacy module, or `nil`."
  @spec notice(module()) :: String.t() | nil
  def notice(module) when is_atom(module) do
    case List.keyfind(@retired_modules, module, 0) do
      {^module, message} -> message
      nil -> nil
    end
  end

  @doc "Legacy 0.4.x paths removed in Phase 3b."
  @spec phase_3b_removed_paths() :: [String.t()]
  def phase_3b_removed_paths, do: @phase_3b_removed_paths

  @doc "Structured RFC 0001 retirement record mapping retired 0.4.x surfaces to Beaver 2.0."
  @spec retirement_plan() :: map()
  def retirement_plan do
    %{
      status: :retired_in_2_0,
      lts_branch: "release/0.4-lts",
      core_boundary_ceiling: @core_2_0_boundary_ceiling,
      elixir_core_loc_ceiling: @elixir_core_loc_ceiling,
      removed_paths: @phase_3b_removed_paths,
      replacements: %{
        "Beaver.MLIR.CAPI*" => "Beaver.Core + Beaver.Core.DSL (MoonBit BVIR1 + MoonLLVM)",
        "Beaver.MLIR.ExecutionEngine / Beaver.LLVM" => "Beaver.LLVM.Lite (headerless dlopen libLLVM 18..24)",
        "Beaver.Execution" => "Beaver.Build.Worker (supervised out-of-proc SIGKILL isolation)",
        "Beaver.MLIR.{Triton,CUDA,Transform}" => "optional :beaver_mlir package (backends/mlir/)",
        "Beaver.MLIR.CallbackServer / ExternalPass" => "declarative passes / pure BVIR transforms / WASM plugins",
        "Kinda + clang -ast-dump + CMake" => "MoonBit native core + thin Mix integration"
      }
    }
  end
end
