# `beaver-core` (Beaver 2.0 L1 — MoonBit)

Zero-LLVM, zero-MLIR, zero-CMake, zero-BEAM native compiler core written in **MoonBit** (RFC 0001).

## Packages

| Package | Targets | Responsibility |
| --- | --- | --- |
| `ir/` | `native`, `wasm-gc`, `wasm`, `js` | Arena-indexed SSA/Region IR (`FuncId`/`BlockId`/`OpId`/`ValId`), structural/SSA verifier, typed LLVM IR lowering via [`moonbitlang/MoonLLVM`](https://github.com/moonbitlang/MoonLLVM) (`Kaida-Amethyst/MoonLLVM/IR`) & MLIR text emitter |
| `abi/` | `native`, `wasm-gc`, `wasm`, `js` | `StructLayout`, `BitPackSpec`, `KernelAbiSpec`, deterministic 64-bit FNV-1a fingerprints, LLVM/C11/Elixir/JS-WASM codegen |
| `ssa/` | `native`, `wasm-gc`, `wasm`, `js` | Zero-MLIR CFG, Cooper-Harvey-Kennedy dominators, backward liveness, forward range/constant analysis, DCE, and coroutine safepoint slot planning |
| `bvir/` | `native`, `wasm-gc`, `wasm`, `js` | Compact `BVIR1` binary wire codec |
| `diagnostics/` | `native`, `wasm-gc`, `wasm`, `js` | Structured JSON diagnostics & analysis summaries |
| `wasm_api/` | `wasm-gc`, `wasm`, `js` | Browser IR Studio & sandbox Verifier export library |
| `cmd/beaver_core/` | `native` | Standalone CLI and `{:packet, 4}` out-of-proc resident worker |

## Build & Test (Zero LLVM / Zero CMake / Zero Kinda)

```bash
cd core
moon test --target native
moon test --target wasm-gc
moon test --target js
moon build --target native --release cmd/beaver_core
moon build --target wasm-gc --release wasm_api
```
