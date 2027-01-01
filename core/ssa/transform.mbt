// Pure zero-MLIR SSA transformations: Constant Folding + Dead Code Elimination
// preserving all side-effecting operations (`Call`, `Store`, `SafepointPoll`, `Custom`).

///|
#derive(Eq, Debug)
pub(all) struct TransformReport {
  folded_ops : Int
  removed_dead_ops : Int
}

///|
pub fn fold_constants_function(func : @ir.Function) -> (@ir.Function, Int) {
  let cfg = compute_cfg(func)
  let facts = analyze_constants(func, cfg)
  let new_ops : Array[@ir.Op] = []
  let mut folded = 0
  for op in func.ops {
    if op.results.length() == 1 && !op.kind.has_side_effect() {
      let r = op.results[0]
      let next_kind = match (op.kind, facts[r.0]) {
        (@ir.OpKind::ConstInt(_), _) | (@ir.OpKind::ConstBool(_), _) => None
        (_, ValueFact::IntRange(lo, hi)) =>
          if lo == hi {
            Some(@ir.OpKind::ConstInt(lo))
          } else {
            None
          }
        (_, ValueFact::BoolConst(b)) => Some(@ir.OpKind::ConstBool(b))
        _ => None
      }
      match next_kind {
        Some(k) => {
          folded = folded + 1
          new_ops.push({ ..op, kind: k, operands: [] })
        }
        None => new_ops.push(op)
      }
    } else {
      new_ops.push(op)
    }
  }
  ({ ..func, ops: new_ops }, folded)
}

///|
pub fn dce_function(func : @ir.Function) -> (@ir.Function, Int) {
  let nops = func.ops.length()
  let def_op : Array[Int] = Array::make(func.value_types.length(), -1)
  for oid, op in func.ops {
    for r in op.results {
      if r.0 >= 0 && r.0 < def_op.length() {
        def_op[r.0] = oid
      }
    }
  }

  let live_op : Array[Bool] = Array::make(nops, false)
  let worklist : Array[Int] = []

  // Seed with side-effecting ops and values used by terminators.
  for blk in func.blocks {
    for oid in blk.ops {
      if func.ops[oid.0].kind.has_side_effect() && !live_op[oid.0] {
        live_op[oid.0] = true
        worklist.push(oid.0)
      }
    }
    for u in blk.terminator.uses() {
      let d = if u.0 >= 0 && u.0 < def_op.length() { def_op[u.0] } else { -1 }
      if d != -1 && !live_op[d] {
        live_op[d] = true
        worklist.push(d)
      }
    }
  }

  while worklist.length() > 0 {
    let oid = worklist.pop().unwrap()
    for u in func.ops[oid].operands {
      let d = if u.0 >= 0 && u.0 < def_op.length() { def_op[u.0] } else { -1 }
      if d != -1 && !live_op[d] {
        live_op[d] = true
        worklist.push(d)
      }
    }
  }

  let mut removed = 0
  let new_blocks : Array[@ir.Block] = []
  for blk in func.blocks {
    let kept : Array[@ir.OpId] = []
    for oid in blk.ops {
      if live_op[oid.0] {
        kept.push(oid)
      } else {
        removed = removed + 1
      }
    }
    new_blocks.push({ ..blk, ops: kept })
  }
  ({ ..func, blocks: new_blocks }, removed)
}

///|
pub fn optimize_module(m : @ir.Module) -> (@ir.Module, TransformReport) {
  let funcs : Array[@ir.Function] = []
  let mut total_folded = 0
  let mut total_removed = 0
  for f in m.functions {
    let (f1, folded) = fold_constants_function(f)
    let (f2, removed) = dce_function(f1)
    total_folded = total_folded + folded
    total_removed = total_removed + removed
    funcs.push(f2)
  }
  (
    { ..m, functions: funcs },
    { folded_ops: total_folded, removed_dead_ops: total_removed },
  )
}
