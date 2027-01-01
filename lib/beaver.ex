defmodule Beaver do
  @moduledoc """
  Beaver 2.0 — Layered, zero-MLIR-by-default compiler toolkit for Elixir/OTP
  (RFC 0001).

  ## Architecture

  - **L1 (`Beaver.Core`, MoonBit `core/`)**: Zero-LLVM, zero-MLIR, zero-CMake Arena IR,
    verifier, CFG/Dominators/Liveness/Safepoints, FNV-1a ABI fingerprinting, `BVIR1`
    binary protocol, typed `MoonLLVM` `.ll` lowering, and browser `wasm-gc`/`js` targets.
  - **L2a (`Beaver.LLVM.Lite`, C11 `backends/llvm-lite/`)**: Zero-header `dlopen(libLLVM 18..24)`
    backend with LPT parallel PIC `.o` emission and `SIGKILL` process isolation.
  - **L2b (optional `:beaver_mlir`, `backends/mlir/`)**: Opt-in MLIR Transform / Triton / CUDA
    GPU schedule backend.
  - **L3 (`Beaver.Core.DSL`, `Beaver.Build.*`, `Beaver.Autotuner`, `Beaver.SSA.*`)**:
    Zero-pointer Elixir DSL, supervised workers, `ArtifactCache`, and OTP distributed autotuning.

  `use Beaver` imports `Beaver.Core.DSL` and aliases `Beaver.Core`, `Beaver.LLVM.Lite`,
  `Beaver.Autotuner`, and `Beaver.Build`.
  """

  defmacro __using__(_opts) do
    quote do
      import Beaver.Core.DSL
      alias Beaver.{Autotuner, Build, Core}
      alias Beaver.LLVM.Lite
    end
  end

  @doc "Returns the Beaver 2.0 architecture version string."
  @spec version() :: String.t()
  def version, do: "2.0.0-dev"
end
