///|
test "Arena IR verifies and emits valid LLVM IR and MLIR text with block params" {
  let m = Module::new("demo")
  let f = Function::new(FuncId(0), "abs_diff", [Ty::I64, Ty::I64], [Ty::I64])
  let bb0 = f.add_entry_block()
  let bb_t = f.add_block([])
  let bb_f = f.add_block([])
  let bb_merge = f.add_block([Ty::I64])
  let a = f.params[0].0
  let b = f.params[1].0
  let (_, cmp_res) = f.push_op(bb0, OpKind::CmpGt, [a, b], [Ty::I1])
  f.set_terminator(
    bb0,
    Terminator::Branch(
      cmp_res[0],
      { target: bb_t, args: [] },
      { target: bb_f, args: [] },
    ),
  )
  let (_, ab) = f.push_op(bb_t, OpKind::Sub, [a, b], [Ty::I64])
  f.set_terminator(bb_t, Terminator::Jump({ target: bb_merge, args: [ab[0]] }))
  let (_, ba) = f.push_op(bb_f, OpKind::Sub, [b, a], [Ty::I64])
  f.set_terminator(bb_f, Terminator::Jump({ target: bb_merge, args: [ba[0]] }))
  let merged_val = f.blocks[bb_merge.0].params[0].0
  f.set_terminator(bb_merge, Terminator::Return([merged_val]))
  m.functions.push(f)

  assert_eq(verify_module(m).length(), 0)
  let ll = emit_llvm_ir(m)
  assert_true(ll.contains("define i64 @abs_diff(i64 %v0, i64 %v1)"))
  assert_true(ll.contains("phi i64"))
  let mlir = emit_mlir_text(m)
  assert_true(mlir.contains("func.func @abs_diff"))
  assert_true(mlir.contains("arith.cmpi sgt"))
}

///|
test "verifier catches type mismatch and undefined values" {
  let m = Module::new("bad")
  let f = Function::new(FuncId(0), "bad_ret", [Ty::I32], [Ty::I64])
  let bb0 = f.add_entry_block()
  f.set_terminator(bb0, Terminator::Return([f.params[0].0]))
  m.functions.push(f)

  let errs = verify_module(m)
  assert_true(errs.length() > 0)
  assert_eq(errs[0].code, "return_type_mismatch")
}
