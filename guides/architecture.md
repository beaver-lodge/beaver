# Beaver 2.0 Architecture

Beaver 2.0 replaces the legacy `0.4.x` monolithic fine-grained MLIR C-API NIF wrapper
(`Kinda` + `callback_bridge` + CMake + Zig AST-dump) with a clean four-layer compiler
architecture defined in [RFC 0001](../rfc/0001-beaver-2-0-layered-architecture-and-refactor.md):

1. **L1 · `beaver-core` ([`core/`](../core/README.md), MoonBit)**:
   - Zero LLVM, zero MLIR, zero CMake, zero BEAM dependencies.
   - Arena-indexed SSA/Region IR, verifier, CFG/RPO, Cooper-Harvey-Kennedy dominators,
     backward liveness, constant folding + DCE, coroutine safepoint slot planning,
     64-bit FNV-1a single-source ABI codegen (LLVM, C11, Elixir, JS/WASM), compact `BVIR1`
     wire codec, typed LLVM IR lowering via [`moonbitlang/MoonLLVM`](https://github.com/moonbitlang/MoonLLVM),
     native `{:packet, 4}` worker, and browser `wasm-gc`/`js` IR Studio ([`core/web/`](../core/web/README.md)).
2. **L2a · `beaver-llvm-lite` ([`backends/llvm-lite/`](../backends/llvm-lite/README.md), C11)**:
   - Headerless dynamic `dlopen(libLLVM 18..24)` binding ~30 stable LLVM-C symbols.
   - Strict fail-fast on explicit `BEAVER_LLVM_LIB` / `LLVM_PREFIX` paths.
   - LPT-scheduled pthread parallel `.ll → .o` emission in an isolated `{:packet, 4}` worker.
3. **L2b · `:beaver_mlir` ([`backends/mlir/`](../backends/mlir/README.md), optional standalone Mix package)**:
   - Opt-in GPU / Triton / CUDA / MLIR Transform schedule backend (`BeaverMLIR.run_gpu_schedule/3`)
     using coarse-grained `BVIR1` / MLIR-text payloads and `SIGKILL`-isolated subprocess workers.
4. **L3 · Elixir / OTP Host & Orchestration (`lib/beaver/`)**:
   - Under `5,000` LOC with zero raw native pointers and zero C++→BEAM callbacks.
   - `Beaver.Core.DSL` (`>>>` syntax) & `Beaver.Core.BVIR`, `Beaver.Build.Worker` (`SIGKILL` isolation),
     `Beaver.Build.{ArtifactCache, Plan, Command, Image, Metrics}`, `Beaver.Parallel`,
     `Beaver.Autotuner` (OTP distributed `Task.Supervisor` pool + `ArtifactCache`),
     `Beaver.SSA.{Schema, Flow, Scalar, BlockSharing}`, and `Beaver.Wasm.Binary`.

See [Beaver 0.4.x → 2.0 Migration Guide](beaver-2-0-migration.md) for upgrading from `0.4.x` (`release/0.4-lts`).
