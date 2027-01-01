// Headless smoke test verifying Browser IR Studio's BVIR1 encoder against MoonBit wasm_api.js.
import assert from "node:assert/strict";
import { encodeModule, PRESETS } from "./bvir.mjs";
import * as core from "../_build/js/release/build/wasm_api/wasm_api.js";

assert.match(core.version(), /beaver-core/);

for (const [name, preset] of Object.entries(PRESETS)) {
  const bytes = encodeModule(preset.module);
  assert.ok(bytes.length > 16, `${name}: expected non-empty BVIR1 payload`);

  const analysis = JSON.parse(core.verify_and_analyze_bvir(bytes, 31));
  assert.equal(analysis.ok, true, `${name}: analysis should succeed`);
  assert.equal(analysis.functions.length, 1);

  const emitted = JSON.parse(core.optimize_and_emit_llvm_from_bvir(bytes));
  assert.equal(emitted.ok, true, `${name}: optimize+emit should succeed`);
  assert.match(emitted.llvm_ir, /define i64 @/);
  assert.match(emitted.mlir_text, /func\.func @/);

  if (name === "const_fold_dce") {
    assert.ok(emitted.folded_ops >= 2, "expected constant folding on const_fold_dce");
    assert.ok(emitted.removed_dead_ops >= 1, "expected dead op elimination on const_fold_dce");
    assert.equal(analysis.functions[0].safepoints.sites.length, 1);
  }
}

const abi = JSON.parse(
  core.abi_struct_json("BeaverKernelArgs", "data_ptr:ptr, len:i64, flags:i32, tag:i8", false)
);
assert.equal(abi.ok, true);
assert.equal(abi.total_size, 24);
assert.equal(abi.align, 8);
assert.match(abi.fingerprint, /^0x[0-9a-f]{16}$/);
assert.match(abi.c11, /_Static_assert/);
assert.match(abi.elixir, /defmodule Beaver\.ABI\.BeaverKernelArgs/);
assert.match(abi.js_wasm, /BeaverKernelArgs_ABI/);

console.log(`Browser Studio smoke_test passed (${core.version()})`);
