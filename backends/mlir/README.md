# `beaver_mlir` (Beaver 2.0 L2b Optional Backend)

`beaver_mlir` is the optional MLIR / Triton / CUDA / Transform dialect backend split out of
the default Beaver 2.0 core per [RFC 0001](../../rfc/0001-beaver-2-0-layered-architecture-and-refactor.md).

## Architectural Contract

- **Opt-in dependency**: Core Beaver 2.0 (`beaver-core` MoonBit L1 + `beaver-llvm-lite` L2a)
  builds and tests with **zero MLIR, zero Triton, zero CUDA, zero CMake, and zero Kinda**.
  Users only depend on `:beaver_mlir` when lowering GPU kernels or executing MLIR Transform
  schedules.
- **Coarse-grained boundary (RFC 0001 Decision B, op #4)**:
  `BeaverMLIR.run_gpu_schedule/3` (`bvr_run_gpu_schedule(mlir_or_bvir, schedule_spec)`)
  accepts either a `BVIR1` binary payload or textual MLIR plus an immutable `%BeaverMLIR.Schedule{}`
  specification and returns `{:ok, %{artifact: binary(), profile: map(), digest: String.t()}}`
  or `{:error, diagnostic_map}`.
- **Zero raw pointers & zero C++->BEAM callbacks**:
  Native MLIR/Triton/CUDA execution runs inside an isolated out-of-process worker
  (`BeaverMLIR.Worker`) with real OS `SIGKILL` timeout cancellation and crash recovery.
- **Autotuner ready**:
  `BeaverMLIR.expand_grid/2` generates deterministic schedule grids with SHA-256 cache digests
  that plug directly into `Beaver.Autotuner`.

## Standalone Verification

```bash
cd backends/mlir
mix format --check-formatted
mix test --warnings-as-errors
```
