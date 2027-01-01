///|
test "CFG, dominators, liveness, constant folding, DCE, and safepoint planning work with zero MLIR" {
  let m = @ir.Module::new("ssa_demo")
  let f = @ir.Function::new(
    @ir.FuncId(0),
    "coro_step",
    [@ir.Ty::I64, @ir.Ty::I64],
    [@ir.Ty::I64],
  )
  let bb0 = f.add_entry_block()
  let bb1 = f.add_block([])
  let a = f.params[0].0
  let b = f.params[1].0

  // Constant foldable sub-expression: 2 + 3 => 5
  let (_, c2) = f.push_op(bb0, @ir.OpKind::ConstInt(2L), [], [@ir.Ty::I64])
  let (_, c3) = f.push_op(bb0, @ir.OpKind::ConstInt(3L), [], [@ir.Ty::I64])
  let (_, c5) = f.push_op(bb0, @ir.OpKind::Add, [c2[0], c3[0]], [@ir.Ty::I64])
  // Dead op (unused pure multiply)
  let _ = f.push_op(bb0, @ir.OpKind::Mul, [a, b], [@ir.Ty::I64])
  // Safepoint poll across which `a`, `b`, and `c5` remain live
  let _ = f.push_op(bb0, @ir.OpKind::SafepointPoll(1), [], [])
  f.set_terminator(bb0, @ir.Terminator::Jump({ target: bb1, args: [] }))

  let (_, ab) = f.push_op(bb1, @ir.OpKind::Add, [a, b], [@ir.Ty::I64])
  let (_, res) = f.push_op(bb1, @ir.OpKind::Add, [ab[0], c5[0]], [@ir.Ty::I64])
  f.set_terminator(bb1, @ir.Terminator::Return([res[0]]))
  m.functions.push(f)

  let cfg = compute_cfg(f)
  assert_eq(cfg.rpo, [0, 1])
  let dom = compute_dominators(f, cfg)
  assert_true(dom.dominates(0, 1))
  assert_false(dom.dominates(1, 0))

  let facts = analyze_constants(f, cfg)
  assert_eq(facts[c5[0].0], ValueFact::IntRange(5L, 5L))

  let (m_opt, report) = optimize_module(m)
  assert_eq(report.folded_ops, 1)
  // Original c2, c3, and dead Mul become dead after folding c5 -> ConstInt(5)
  assert_eq(report.removed_dead_ops, 3)

  let sp = plan_safepoints(m_opt.functions[0])
  assert_eq(sp.sites.length(), 1)
  assert_eq(sp.sites[0].site_id, 1)
  // Values a (0), b (1), and folded c5 (4) must be saved across SafepointPoll(1)
  assert_eq(sp.sites[0].live_values, [0, 1, 4])
  assert_eq(sp.frame_size, 3)
}
