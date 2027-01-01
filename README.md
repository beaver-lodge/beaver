# Beaver 2.0

[![Elixir CI](https://github.com/beaver-lodge/beaver/actions/workflows/elixir.yml/badge.svg)](https://github.com/beaver-lodge/beaver/actions/workflows/elixir.yml)
[![Beaver 2.0 Core](https://github.com/beaver-lodge/beaver/actions/workflows/beaver-core.yml/badge.svg)](https://github.com/beaver-lodge/beaver/actions/workflows/beaver-core.yml)

**Beaver 2.0** is a layered, zero-MLIR-by-default compiler toolkit for Elixir/OTP ([RFC 0001](rfc/0001-beaver-2-0-layered-architecture-and-refactor.md)):

- **L1 (`core/`, MoonBit + [`MoonLLVM`](https://github.com/moonbitlang/MoonLLVM))**: Zero-LLVM, zero-MLIR, zero-CMake Arena IR, SSA/CFG/Dominators/Liveness/Safepoints, FNV-1a ABI codegen, `BVIR1` binary codec, typed `.ll` lowering, native worker, and Browser WASM/JS IR Studio (`core/web/`).
- **L2a (`backends/llvm-lite/`, C11)**: Zero-header `dlopen(libLLVM 18..24)` dynamic backend with LPT parallel PIC `.o` emission and `SIGKILL`-isolated worker.
- **L2b (`backends/mlir/`, optional `:beaver_mlir`)**: Opt-in MLIR Transform / Triton / CUDA GPU schedule package with zero `Kinda` / `callback_bridge` dependency.
- **L3 (`lib/beaver/`, Elixir/OTP)**: Zero-pointer DSL (`use Beaver`), supervised worker isolation (`Beaver.Build.Worker`), `ArtifactCache`, and distributed OTP autotuning (`Beaver.Autotuner`).

> Upgrading from `0.4.x`? Legacy fine-grained MLIR C-API wrappers remain on the `release/0.4-lts` maintenance branch. See [guides/beaver-2-0-migration.md](guides/beaver-2-0-migration.md).

## Quick Start

### 1. Zero-LLVM Elixir Core (`mix test`)

```bash
mix deps.get
mix test
```

### 2. Zero-LLVM MoonBit L1 Core & Browser IR Studio

```bash
cd core
moon update
moon test --target native -d
moon test --target wasm-gc -d
moon build --target native --release cmd/beaver_core
moon build --target js --release wasm_api
# Launch Browser Studio: python3 -m http.server 8080  (open http://localhost:8080/web/)
```

### 3. End-to-End CPU Compilation (Elixir DSL → MoonBit → `llvm-lite` → `.o`)

```elixir
use Beaver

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

{:ok, core} = Core.start_link()
{:ok, llvm} = Lite.start_link()
{:ok, obj_bytes, metrics} = Core.compile_to_object(core, llvm, mod, opt_level: 2)
```

### 4. Optional `:beaver_mlir` GPU/Transform Backend

```bash
cd backends/mlir
mix test --warnings-as-errors
```

## License

Apache-2.0 / MIT.
