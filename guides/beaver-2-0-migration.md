# Beaver 0.4.x → 2.0 Migration & Retirement Guide

This guide documents how to migrate compilers, autotuners, and GPU schedule pipelines
from Beaver `0.4.x` (fine-grained MLIR C-API NIF wrappers + `Kinda` + `callback_bridge`)
to the **Beaver 2.0** layered architecture ([RFC 0001](../rfc/0001-beaver-2-0-layered-architecture-and-refactor.md)):

- **L1 (`core/`, MoonBit `beaver-core`)**: zero-LLVM, zero-MLIR, zero-CMake Arena IR, SSA/CFG/Dominators/Liveness/Safepoints, ABI FNV-1a fingerprinting, `BVIR1` binary codec, native worker, and browser `wasm-gc`/`js` targets.
- **L2a (`backends/llvm-lite/`, C11)**: zero-header `dlopen(libLLVM 18..24)` dynamic backend with LPT parallel PIC `.o` emission and process-isolated `{:packet, 4}` worker.
- **L2b (`backends/mlir/`, optional `:beaver_mlir` package)**: opt-in MLIR Transform / Triton / CUDA schedule backend running over the coarse-grained `bvr_run_gpu_schedule` contract.
- **L3 (`lib/beaver/core*`, `lib/beaver/llvm/lite.ex`, `lib/beaver/autotuner.ex`, `lib/beaver/build/worker.ex`)**: zero-pointer Elixir DSL, supervised workers, and OTP distributed autotuning.

---

## 1. Module-by-Module Migration Table

| Beaver `0.4.x` (Legacy / Frozen) | Beaver `2.0` Replacement | Notes |
| --- | --- | --- |
| `Beaver.MLIR.CAPI` / `CAPI.Raw` / `CAPI.CodeGen` | `Beaver.Core` + `Beaver.Core.DSL` + `Beaver.Core.BVIR` | Batch-submit immutable `BVIR1` instead of per-op NIF calls; zero raw `MlirContext` pointers. |
| `Beaver.LLVM` / MLIR `ExecutionEngine` for CPU `.o` | `Beaver.LLVM.Lite` (`backends/llvm-lite/`) | Dynamic `dlopen(libLLVM 18..24)` without LLVM headers or 300 MB prebuilt tarballs. |
| `Beaver.Execution` (`Task` over uncancellable NIF) | `Beaver.Build.Worker` | Supervised Erlang Port `{:packet, 4}` with real OS `SIGKILL` timeout cancellation and crash recovery. |
| `Beaver.MLIR.CallbackServer` / `ExternalInterface` / `ExternalPass` | Pure `BVIR1` transforms / declarative passes / WASM plugins | Eliminates C++ → BEAM re-entrant callback deadlocks and UAF risks. |
| `Beaver.MLIR.Triton` / `CUDA` / `Transform` | Optional `:beaver_mlir` (`backends/mlir/`) | Only installed when targeting GPU/Triton/MLIR Transform schedules; uses `BeaverMLIR.run_gpu_schedule/3`. |
| Custom ad-hoc tuning loops | `Beaver.Autotuner` (`tune/3`, `tune_llvm_lite/3`) | Bounded `Task.Supervisor` pool, distributed node dispatch, timeout circuit breaking, and `ArtifactCache`. |

---

## 2. Zero-MLIR Compilation Pipeline (Elixir DSL → MoonBit → `llvm-lite` → `.o`)

```elixir
import Beaver.Core.DSL

mod =
  bvir_module "my_kernel" do
    bvir_fn "affine", [x: :i64], :i64 do
      c10 = const_int(10) >>> :i64
      c20 = const_int(20) >>> :i64
      c30 = add(c10, c20) >>> :i64
      res = add(x, c30) >>> :i64
      ret(res)
    end
  end

{:ok, core} = Beaver.Core.start_link()
{:ok, llvm} = Beaver.LLVM.Lite.start_link()

{:ok, obj_bytes, metrics} = Beaver.Core.compile_to_object(core, llvm, mod, opt_level: 2)
IO.inspect({byte_size(obj_bytes), metrics.folded_ops, metrics.removed_dead_ops})

Beaver.LLVM.Lite.stop(llvm)
Beaver.Core.stop(core)
```

---

## 3. Single Source of Truth Multi-Target Kernel ABI

Define a struct layout once in `Beaver.Core.abi_struct/4` and receive identical offsets,
alignment, 64-bit FNV-1a fingerprint, C11 `_Static_assert` guards, LLVM struct types,
Elixir offset constants, and JS `DataView` layouts:

```elixir
{:ok, core} = Beaver.Core.start_link()

{:ok, abi} =
  Beaver.Core.abi_struct(core, "BeaverKernelArgs", [
    {:data_ptr, :ptr},
    {:len, :i64},
    {:flags, :i32},
    {:tag, :i8}
  ])

IO.puts(abi["fingerprint"])
IO.puts(abi["c11"])
IO.puts(abi["elixir"])
IO.puts(abi["llvm"])
```

---

## 4. OTP Distributed Autotuning (`Beaver.Autotuner`)

### Autotuning CPU LLVM Optimization Levels

```elixir
{:ok, report} =
  Beaver.Autotuner.tune_llvm_lite(
    mod,
    [%{opt_level: 0}, %{opt_level: 1}, %{opt_level: 2}, %{opt_level: 3}],
    score_by: :code_size,
    max_concurrency: 4,
    cache_dir: "_build/autotune_cache"
  )

IO.inspect(report.best)
File.write!("autotune_report.json", Beaver.Autotuner.format_report(report))
```

### Autotuning Optional `:beaver_mlir` GPU Schedules

```elixir
{:ok, grid} =
  BeaverMLIR.expand_grid(
    [name: "gemm", target: :triton, sm_arch: "sm_90"],
    tile_sizes: [[32, 32], [64, 32], [64, 64]],
    num_warps: [4, 8],
    num_stages: [2, 3]
  )

report =
  Beaver.Autotuner.tune(
    grid,
    fn schedule ->
      case BeaverMLIR.run_gpu_schedule(mlir_text, schedule, worker_executable: "beaver-mlir-worker") do
        {:ok, %{profile: %{"latency_us" => us}} = res} -> {:ok, us, res.profile}
        {:error, diag} -> {:error, diag}
      end
    end,
    max_concurrency: 4,
    timeout_ms: 15_000,
    nodes: [node() | Node.list()],
    cache_dir: "_build/gpu_autotune_cache",
    cache_key: "gemm_sm90_v1"
  )
```

---

## 5. Browser WASM/JS IR Studio

Inspect CFG, Dominators, Liveness, Safepoints, LLVM IR, MLIR text, and ABI layouts locally
in any browser with zero backend server or LLVM installation:

```bash
cd core
moon build --target js --release wasm_api
moon build --target wasm-gc --release wasm_api
python3 -m http.server 8080
# Open http://localhost:8080/web/
```

---

## 6. Phase 3b Legacy Retirement Checklist (Cutting `release/0.4-lts`)

Until maintainers tag `v0.4.x` and branch `release/0.4-lts`, legacy `0.4.x` modules stay
compiled and guarded by `test/capi_freeze_test.exs` so existing downstream users keep a
green CI path. To execute the final Phase 3b cut to `Beaver 2.0.0`:

1. Cut the maintenance branch: `git checkout -b release/0.4-lts && git push origin release/0.4-lts`.
2. Remove every path returned by `Beaver.Deprecation.phase_3b_removable_paths/0` (CAPI generators, `callback_bridge`, `ir_fast.zig`, `native/CMakeLists.txt`).
3. Remove `:kinda` and `:elixir_make` from root `mix.exs` default dependencies (keeping `core/` + `backends/llvm-lite/` as the default zero-MLIR build and publishing `backends/mlir/` as standalone Hex package `:beaver_mlir`).
4. Verify root Elixir LOC is `< 5,000` and total cross-boundary C/wire ABI entries remain `<= 40`.
