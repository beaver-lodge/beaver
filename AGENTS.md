# Beaver Agent Guidelines

Rules, architecture map, and playbooks for AI agents working in this repository.

## Architecture & Single Sources of Truth

Beaver is organized in four layers. Edit the owning source of truth rather than generated artifacts:

| Layer | Owning files | Notes |
| --- | --- | --- |
| Public Elixir API, DSL & Builders | `lib/beaver.ex`, `lib/beaver/builder.ex`, `lib/beaver/mlir/*.ex`, `lib/beaver/slang/*.ex`, `lib/beaver/inspect.ex`, `lib/beaver/debug/bisect.ex` | Keep modules small, documented, and gradual-type clean (Elixir 1.18–1.20). |
| CAPI policy & manifest generation | `native/include/mlir-c/Beaver/CAPIPolicy.h`, `native/tools/capi/gen_manifest.exs`, `lib/beaver/mlir/capi_kinds.ex` | Controls diagnostics wrappers, dirty schedulers, callback runtimes, and exclusions. |
| Zig NIF bridge | `native/src/*.zig`, `build.zig` | Uses `addTranslateC` + `Kinda` comptime adapters; format with `zig fmt --check native build.zig`. |
| Supplemental C++ MLIR CAPI | `native/lib/CAPI/Beaver*.cpp`, `native/include/mlir-c/Beaver/*.h` | Only add C++ wrappers when upstream MLIR CAPI lacks the capability. |
| Toolchain pins & patches | `native-deps.json`, `upstream-pins.json`, `triton.json`, `scripts/install_llvm/` | Single source for prebuilt `llvm/eudsl` SHA-256 hashes and Triton LLVM patches. |

## High-Frequency Playbooks

### 1. Adding a new MLIR CAPI / Callback Runtime function
1. Declare policy marker in `native/include/mlir-c/Beaver/CAPIPolicy.h` (e.g. `BeaverCapiPolicyDiagnostics__*` or `BeaverCapiPolicyCallbackRuntime__*`).
2. Register runtime declaration / wrapper name in `native/tools/capi/gen_manifest.exs` (if callback-backed) and add any new resource kind to `native/src/mlir_capi.zig`, `lib/beaver/mlir/capi_kinds.ex`, `native/src/ir_fast.zig`, and `lib/beaver/mlir.ex` (`null?/1`).
3. Implement Zig adapter/dispatcher in `native/src/callback_bridge.zig` (or appropriate `native/src/*.zig`) using `Kinda.callback_adapter.AttachmentResource`.
4. Add Elixir wrapper module/function under `lib/beaver/mlir/` and update `test/capi_manifest_test.exs` plus focused `async: true` tests.

### 2. Upgrading `llvm/eudsl` and patching Triton
1. Update all four platform artifacts and `source_ref` / `build_run` in `native-deps.json`, `upstream-pins.json`, and `scripts/install_llvm/test/install_prebuilt_llvm_test.exs`.
2. Run `cd scripts/install_llvm && mix test`.
3. Adapt `native/tools/ods-extract/dump-ods.cpp` or `native/lib/CAPI/*.cpp` for LLVM API changes.
4. Keep `triton.json` pinned unless Triton upstream has updated; patch LLVM incompatibilities in `scripts/install_llvm/patches/triton-llvm-main.patch`.

### 3. Introspection & Verification Commands
- Inspect generated ops, passes, APIs, and Slang dialects without guessing:
  - `mix beaver.inspect op arith.cmpi --json`
  - `mix beaver.inspect pass --search canonicalize --json`
  - `mix beaver.inspect api Beaver.MLIR.RewriterBase --json`
  - `mix beaver.inspect slang MyDialect --irdl --json`
- Run layered local verification:
  - `mix beaver.check --format-only` (when native LLVM is not rebuilt locally)
  - `mix beaver.check --fast` (format + compile `--warnings-as-errors` + Credo + `:smoke` tests)
  - `mix beaver.check` (full suite)

## Elixir Tests

- All tests must support parallel execution (`use ExUnit.Case, async: true`).
- Avoid test designs that mutate process-global or VM-global state such as cwd
  or OS env; prefer explicit options, injected dependencies, and
  `@tag :tmp_dir`.
- Do not use the Elixir/Erlang process dictionary in repo code or tests.
- Use ExUnit's built-in `@tag :tmp_dir` and the test context
  `%{tmp_dir: tmp_dir}` instead of manual `System.tmp_dir!()` and cleanup.

## Elixir JSON

- Use Elixir's current built-in `JSON` module for JSON encoding and decoding.
- Do not add, reintroduce, or fallback to `Jason`; existing Jason call sites
  must be migrated to the built-in module.
- Beaver requires Elixir >= 1.18 (the first release with built-in JSON) and
  declares that floor in `mix.exs` (`elixir: "~> 1.18"`).
- Prefer direct calls such as `JSON.decode!/1` and `JSON.encode!/1` in repo
  code and tests.

## Command Orchestration

- Prefer structured Elixir Mix tasks to wrap command invocation instead of
  adding shell scripts.
- Shell scripts are acceptable only as thin compatibility wrappers or when the
  command boundary is inherently shell-native.

## Resource Isolation (`systemd` / cgroup v2)

All resource-intensive tasks — including CMake/Zig/LLVM NIF builds, parallel
MLIR/LLVM compilation tests, and LTO benchmarks — **MUST** run inside a bounded
`systemd` user cgroup v2 scope to avoid freezing the host:

```bash
systemd-run --user --scope \
  -p CPUQuota=400% \
  -p MemoryHigh=8G \
  -p MemoryMax=10G \
  -p MemorySwapMax=1G \
  -p TasksMax=256 \
  -- nice -n 10 <command>
```

Pair with `BEAVER_MAX_CONCURRENCY=2` (or `4` for light tests) and
`CMAKE_BUILD_PARALLEL_LEVEL=4`, and avoid running multiple heavy builds
concurrently.
