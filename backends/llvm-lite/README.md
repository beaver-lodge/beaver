# `beaver-llvm-lite` (Beaver 2.0 L2a Backend)

Headerless, zero-CMake, zero-BEAM C11 library and out-of-process worker that loads
system `libLLVM` (versions 18–24) at runtime via `dlopen` and compiles textual
LLVM IR (`.ll`) into PIC object files or assembly in parallel.

## Build & Test

```bash
make all
make test
```

## Library Resolution Order

1. Explicit `--lib PATH` / `bvl_session_open(lib_path, ...)` (fail-fast if invalid).
2. `BEAVER_LLVM_LIB` environment variable (fail-fast if invalid; never falls back).
3. `LLVM_PREFIX` environment variable (`$LLVM_PREFIX/lib/libLLVM.{so,dylib}`).
4. Standard system library search paths for LLVM 18–24.
