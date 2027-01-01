///|
test "wasm_api verifies BVIR1, optimizes, emits LLVM IR + MLIR text, and produces ABI manifest" {
  assert_true(version().contains("beaver-core"))
  let m = @ir.Module::new("wasm_demo")
  let f = @ir.Function::new(@ir.FuncId(0), "inc", [@ir.Ty::I64], [@ir.Ty::I64])
  let bb0 = f.add_entry_block()
  let (_, c1) = f.push_op(bb0, @ir.OpKind::ConstInt(1L), [], [@ir.Ty::I64])
  let (_, sum) = f.push_op(bb0, @ir.OpKind::Add, [f.params[0].0, c1[0]], [@ir.Ty::I64])
  f.set_terminator(bb0, @ir.Terminator::Return([sum[0]]))
  m.functions.push(f)

  let raw = @bvir.encode_module(m)
  let analysis = verify_and_analyze_bvir(raw, 31)
  assert_true(analysis.contains("\"ok\":true"))
  assert_true(analysis.contains("\"inc\""))

  let emitted = optimize_and_emit_llvm_from_bvir(raw)
  assert_true(emitted.contains("\"ok\":true"))
  assert_true(emitted.contains("define i64 @inc"))

  let abi = demo_abi_manifest_json()
  assert_true(abi.contains("\"ok\":true"))
  assert_true(abi.contains("BeaverKernelArgs"))

  let custom_abi = abi_struct_json("GridDesc", "ptr:ptr, m:i32, n:i32, scale:f64", false)
  assert_true(custom_abi.contains("\"ok\":true"))
  assert_true(custom_abi.contains("GridDesc"))
  assert_true(custom_abi.contains("BEAVER_ABI_GridDesc_FINGERPRINT"))

  let bad_abi = abi_struct_json("Bad", "x:unknown_ty", false)
  assert_true(bad_abi.contains("\"ok\":false"))
}
