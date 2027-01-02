# Beaver architecture

Beaver provides three layers of MLIR building blocks:

- **DSL & Builders:** `Beaver`, `Beaver.Env`, `Beaver.SSA` (macro DSL), and
  `Beaver.Builder` (explicit, macro-free builder with optional ODS validation).
- **Utilities & Diagnostics:** `Beaver.Inspect`, `Beaver.Walker`, `Beaver.Composer`
  (including `Composer.trace/2`), `Beaver.MLIR.Summary`, and `Beaver.Deferred`.
- **Bindings:** `Beaver.MLIR` exposes IR, dialects, passes, execution engines, and C APIs.

Applications own their pipeline, runtime, and artifact storage; see
[core API migration](core-api-migration.md).

## Golden path & decision matrix

| Task | Preferred API | Notes |
| --- | --- | --- |
| Scoped context + module lifecycle | `MLIR.Context.with_context/1`, `MLIR.Module.with_module/2`, or `Beaver.with_ir/2` | Always destroys owned modules before their context. |
| Concise inline IR construction | `mlir ctx: ctx do ... end` | Lexical `module`/`region`/`block` scopes via `>>>`. |
| Composable / helper-split / strict IR construction | `Beaver.Builder` (`strict?: true`) | Explicit `%Beaver.Builder{}` threading; no `Kernel.var!` macro scoping. |
| Discover op schemas, passes, or public APIs | `Beaver.Inspect` / `mix beaver.inspect --json` | Queries ODS dump, pass docs, Slang dialects, and public modules directly. |
| Token-efficient IR inspection | `Beaver.MLIR.Summary.summarize/2` & `excerpt/2` | Avoids dumping entire modules into logs or LLM context windows. |
| Run & debug pass pipelines | `Beaver.Composer.run!/2` & `Composer.trace/2` | `trace/2` captures per-stage fingerprints, timings, diagnostics, and failure snapshots. |
| Greedy pattern rewrites | `MLIR.apply!/3` or Slang `canonicalize:` | Use `MLIR.Conversion.Plan` when type legalization is needed. |
| Schedule-driven transformations | `MLIR.Transform.execute/3` | Native Transform dialect sequences with expensive checks enabled by default. |

## From Elixir syntax to MLIR

`Beaver.mlir/2` uses `Beaver.SSA.prewalk/2` to turn
`operation(arguments) >>> result_types` into a `%Beaver.SSA{}` carrying
arguments, result types, location, context, insertion point, and evaluator.
Dialect builders evaluate it through `Beaver.MLIR.Operation.eval_ssa/1`.

`Beaver.Builder` constructs the same `%Beaver.SSA{}` and `%MLIR.Operation{}`
values explicitly without macro rewriting, making it straightforward to split
builders across functions and enable ODS argument pre-validation (`strict?: true`).

`module`, `region`, and `block` establish lexical construction scopes;
region bodies become callbacks. These scopes do not waive MLIR's dominance
or ownership rules: verify finished IR with `Beaver.MLIR.verify!/1` (which
raises `Beaver.MLIR.VerificationError` with structured diagnostics, an ODS
schema hint, and a bounded generic IR excerpt).
See [blocks](blocks.md) and [passes and patterns](passes-and-patterns.md).
Use MLIR text or bytecode for interchange, not a presumed Elixir-source round trip.

## Native boundary

Zig's `addTranslateC` translates the aggregate C API header; comptime reflection
constructs the NIF registry. Elixir APIs are compiled from declaration and
callback-bridge manifests, without generating wrapper source. Higher-level
structs and `Beaver.Walker`'s enumerable collections retain MLIR ownership rules.

## Context ownership

Contextual builders accept `ctx:` for eager construction; otherwise they return
`%Beaver.Deferred{}`. `Beaver.Deferred.resolve/2` materializes these values and
checks context ownership. Deferred construction is distinct from callbacks;
there is no process-global context.

Prefer `MLIR.Context.with_context/1`, `MLIR.Module.with_module/2`, or
`Beaver.with_ir/2` so owned modules are always destroyed before their context
and handles are never reused after destruction. See `Beaver.Deferred` and
`Beaver.MLIR.Context` for the detailed APIs.
