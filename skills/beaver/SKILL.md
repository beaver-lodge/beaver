---
name: beaver
description: Build, inspect, transform, verify, and debug MLIR compilers and Slang dialects with Beaver in Elixir without hallucinating op schemas or crashing BEAM.
---

# Beaver MLIR Toolkit Skill

Use this workflow whenever writing or debugging Elixir code that uses `Beaver`.

## 1. Never guess op names, pass names, or API signatures

Dialects (`Beaver.MLIR.Dialect.*`), built-in passes (`Beaver.MLIR.Transform`,
`Beaver.MLIR.Conversion`), and CAPI bindings are generated at compile time.
Query them directly before writing code:

```bash
mix beaver.inspect op arith.cmpi --json
mix beaver.inspect ops --dialect scf --search for --json
mix beaver.inspect pass --search canonicalize --json
mix beaver.inspect api Beaver.MLIR.RewriterBase --search replace --json
mix beaver.inspect slang MyDialect --irdl --json
```

## 2. Golden Path rules

- **Scoped lifecycles only**: use `Beaver.with_ir/2`, `MLIR.Context.with_context/1`,
  and `MLIR.Module.with_module/2`. Never destroy an `MLIR.Context` before its
  owned `MLIR.Module` or detached `MLIR.Operation`.
- **Null-safe parsing**: use `MLIR.Type.parse/2`, `MLIR.Attribute.parse/2`, or
  `MLIR.Module.create/2` for `{:ok, _} | {:error, diagnostics}`; bang variants
  raise `Beaver.MLIR.ParseError` / `ArgumentError` with captured MLIR diagnostics.
- **Explicit IR construction**: prefer `Beaver.Builder` (especially with
  `strict?: true`) when splitting IR generation across helper functions or
  constructing region-bearing ops programmatically; use `mlir ctx: ctx do ... end`
  for concise inline snippets.
- **Custom dialects**: define dynamic dialects with `Beaver.Slang` (`defop`/`defops`,
  `traits:`, `interfaces:`, `canonicalize:`), and load them with `Beaver.Slang.load/2`.

## 3. Debugging compiler & verification failures

1. **Summarize before printing**: call `Beaver.MLIR.Summary.summarize(mod, allowed_dialects: ...)`
   and `Beaver.MLIR.Summary.excerpt(mod, symbol: "@fn")` instead of dumping full IR.
2. **Inspect structured errors**: `MLIR.verify!/1` raises `Beaver.MLIR.VerificationError`
   with `diagnostics`, `operation`, `ods_hint`, and a bounded generic `ir` excerpt.
3. **Trace pass pipelines**: replace `Composer.run!/2` with
   `Composer.trace(composer, snapshot: :on_failure)` and inspect `Composer.Trace.to_map/1`.
4. **Bisect regressions**:
   - Use `Beaver.Debug.Bisect.bisect_pipeline/3` to find the first failing pass.
   - Use `Beaver.Debug.Bisect.bisect_actions/4` with `"pass-execution"` or `"apply-pattern"`
     to isolate the exact MLIR action index.
