# Working with AI agents and Beaver

Beaver compiles MLIR dialects, passes, and C API bindings dynamically at compile
time. To make automated coding agents and AI-driven compiler loops accurate and
token-efficient, Beaver ships a structured introspection, construction,
diagnostics, and bisection toolkit.

## 1. Query schemas instead of guessing

Use `Beaver.Inspect` (or `mix beaver.inspect --json`) to inspect ODS operation
definitions, built-in pass arguments, public Elixir APIs, and `Beaver.Slang`
dialects:

```bash
mix beaver.inspect op arith.cmpi --json
mix beaver.inspect ops --dialect scf --limit 20 --json
mix beaver.inspect pass --search gpu --json
mix beaver.inspect api Beaver.MLIR.RewriterBase --json
mix beaver.inspect slang MyDialect --irdl --json
```

## 2. Prefer scoped lifecycles and explicit builders

Always destroy owned MLIR modules before their context using
`MLIR.Context.with_context/1`, `MLIR.Module.with_module/2`, or `Beaver.with_ir/2`.

For programmatic or helper-split IR generation, prefer `Beaver.Builder` with
`strict?: true` to validate operand arity, named operands, region counts, and
`:infer` support against `Beaver.MLIR.ODS.Dump` before calling CAPI:

```elixir
Beaver.MLIR.Context.with_context(fn ctx ->
  Beaver.Builder.with_module(ctx, [strict?: true], fn b, mod ->
    c = Beaver.Builder.op(b, "arith.constant", attrs: [value: {:i32, 42}], results: [:i32])
    _sum = Beaver.Builder.op(b, "arith.addi", operands: [lhs: c, rhs: c], results: :infer)
    mod |> Beaver.MLIR.verify!() |> Beaver.MLIR.to_string()
  end)
end)
```

## 3. Keep IR inspection token-efficient

Instead of printing entire modules into prompts, summarize first and drill into
a single symbol or op:

```elixir
summary = Beaver.MLIR.Summary.summarize(mod, allowed_dialects: ["builtin", "func", "llvm"])
IO.puts(Beaver.MLIR.Summary.format(summary))
{:ok, excerpt} = Beaver.MLIR.Summary.excerpt(mod, symbol: "@kernel", max_lines: 60)
```

## 4. Capture structured pass traces and bisect regressions

Use `Beaver.Composer.trace/2` to collect per-stage fingerprints, timings,
structured `Beaver.MLIR.Diagnostic.Entry` errors, optional optimization remarks,
and bounded failure snapshots:

```elixir
trace =
  mod
  |> Beaver.Composer.append("canonicalize")
  |> Beaver.Composer.append("cse")
  |> Beaver.Composer.trace(snapshot: :on_failure)
```

When a multi-pass pipeline or rewrite regresses an invariant, isolate the exact
culprit pass or MLIR action in `O(log N)` probes with `Beaver.Debug.Bisect`:

- `Beaver.Debug.Bisect.bisect_pipeline/2,3` — isolates the failing pass prefix on cloned IR.
- `Beaver.Debug.Bisect.bisect_actions/4` — uses `Beaver.MLIR.ActionTracing` `:limit` counters
  to pinpoint the exact action index (e.g. `"pass-execution"`, `"apply-pattern"`).

## 5. Downstream agent skill

Beaver packages a ready-to-use skill file at `skills/beaver/SKILL.md` so
downstream projects can expose these workflows directly to their coding agents.
