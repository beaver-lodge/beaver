// Zero-MLIR CFG, Cooper-Harvey-Kennedy Dominator Tree, Backward Liveness,
// and Forward Constant/Range Abstract Interpretation (`beaver/core/ssa`).

///|
#derive(Eq, Debug)
pub(all) struct CfgInfo {
  preds : Array[Array[Int]]
  succs : Array[Array[Int]]
  rpo : Array[Int]
  reachable : Array[Bool]
}

///|
#derive(Eq, Debug)
pub(all) struct DomTree {
  idom : Array[Int]
  rpo_num : Array[Int]
}

///|
#derive(Eq, Debug)
pub(all) struct LivenessInfo {
  live_in : Array[Array[Int]]
  live_out : Array[Array[Int]]
}

///|
#derive(Eq, Debug)
pub(all) enum ValueFact {
  Unknown
  IntRange(Int64, Int64)
  BoolConst(Bool)
}

///|
fn dfs_postorder(
  bid : Int,
  succs : Array[Array[Int]],
  visited : Array[Bool],
  post : Array[Int],
) -> Unit {
  if visited[bid] {
    return
  }
  visited[bid] = true
  for s in succs[bid] {
    if s >= 0 && s < visited.length() {
      dfs_postorder(s, succs, visited, post)
    }
  }
  post.push(bid)
}

///|
pub fn compute_cfg(func : @ir.Function) -> CfgInfo {
  let n = func.blocks.length()
  let preds : Array[Array[Int]] = []
  let succs : Array[Array[Int]] = []
  for _ in 0..<n {
    preds.push([])
    succs.push([])
  }
  for bid, blk in func.blocks {
    for s in blk.terminator.successors() {
      if s.0 >= 0 && s.0 < n {
        succs[bid].push(s.0)
        preds[s.0].push(bid)
      }
    }
  }
  let visited : Array[Bool] = Array::make(n, false)
  let post : Array[Int] = []
  if n > 0 {
    dfs_postorder(0, succs, visited, post)
  }
  let rpo : Array[Int] = []
  for i in 0..<post.length() {
    rpo.push(post[post.length() - 1 - i])
  }
  { preds, succs, rpo, reachable: visited }
}

///|
fn intersect_dom(
  b1_in : Int,
  b2_in : Int,
  idom : Array[Int],
  rpo_num : Array[Int],
) -> Int {
  let mut f1 = b1_in
  let mut f2 = b2_in
  while f1 != f2 {
    while rpo_num[f1] > rpo_num[f2] {
      f1 = idom[f1]
    }
    while rpo_num[f2] > rpo_num[f1] {
      f2 = idom[f2]
    }
  }
  f1
}

///|
pub fn compute_dominators(func : @ir.Function, cfg : CfgInfo) -> DomTree {
  let n = func.blocks.length()
  let idom : Array[Int] = Array::make(n, -1)
  let rpo_num : Array[Int] = Array::make(n, n + 1)
  for pos, bid in cfg.rpo {
    rpo_num[bid] = pos
  }
  if n == 0 {
    return { idom, rpo_num }
  }
  idom[0] = 0
  let mut changed = true
  while changed {
    changed = false
    for bid in cfg.rpo {
      if bid == 0 {
        continue
      }
      let mut new_idom = -1
      for p in cfg.preds[bid] {
        if idom[p] != -1 {
          if new_idom == -1 {
            new_idom = p
          } else {
            new_idom = intersect_dom(p, new_idom, idom, rpo_num)
          }
        }
      }
      if new_idom != -1 && idom[bid] != new_idom {
        idom[bid] = new_idom
        changed = true
      }
    }
  }
  { idom, rpo_num }
}

///|
pub fn DomTree::dominates(self : DomTree, a : Int, b : Int) -> Bool {
  if a < 0 || b < 0 || a >= self.idom.length() || b >= self.idom.length() {
    return false
  }
  if self.idom[b] == -1 {
    return false
  }
  let mut cur = b
  while cur != a {
    if cur == 0 || self.idom[cur] == cur || self.idom[cur] == -1 {
      return false
    }
    cur = self.idom[cur]
  }
  true
}

///|
fn sort_unique_ints(xs : Array[Int]) -> Array[Int] {
  xs.sort()
  let out : Array[Int] = []
  for x in xs {
    if out.length() == 0 || out[out.length() - 1] != x {
      out.push(x)
    }
  }
  out
}

///|
fn set_add(set : Map[Int, Bool], v : Int) -> Bool {
  if set.contains(v) {
    false
  } else {
    set[v] = true
    true
  }
}

///|
pub fn compute_liveness(func : @ir.Function, cfg : CfgInfo) -> LivenessInfo {
  let n = func.blocks.length()
  let block_uses : Array[Map[Int, Bool]] = []
  let block_defs : Array[Map[Int, Bool]] = []
  let live_in_sets : Array[Map[Int, Bool]] = []
  let live_out_sets : Array[Map[Int, Bool]] = []

  for _ in 0..<n {
    block_uses.push(Map([]))
    block_defs.push(Map([]))
    live_in_sets.push(Map([]))
    live_out_sets.push(Map([]))
  }

  for bid, blk in func.blocks {
    let defs = block_defs[bid]
    let uses = block_uses[bid]
    for p in blk.params {
      defs[p.0.0] = true
    }
    for oid in blk.ops {
      let op = func.ops[oid.0]
      for u in op.operands {
        if !defs.contains(u.0) {
          uses[u.0] = true
        }
      }
      for r in op.results {
        defs[r.0] = true
      }
    }
    for u in blk.terminator.uses() {
      if !defs.contains(u.0) {
        uses[u.0] = true
      }
    }
  }

  let mut changed = true
  while changed {
    changed = false
    for idx in 0..<n {
      let bid = n - 1 - idx
      let out_set = live_out_sets[bid]
      for s in cfg.succs[bid] {
        for v, _ in live_in_sets[s] {
          if set_add(out_set, v) {
            changed = true
          }
        }
      }
      let in_set = live_in_sets[bid]
      for v, _ in block_uses[bid] {
        if set_add(in_set, v) {
          changed = true
        }
      }
      for v, _ in out_set {
        if !block_defs[bid].contains(v) {
          if set_add(in_set, v) {
            changed = true
          }
        }
      }
    }
  }

  let live_in : Array[Array[Int]] = []
  let live_out : Array[Array[Int]] = []
  for bid in 0..<n {
    let ins : Array[Int] = []
    for v, _ in live_in_sets[bid] {
      ins.push(v)
    }
    let outs : Array[Int] = []
    for v, _ in live_out_sets[bid] {
      outs.push(v)
    }
    live_in.push(sort_unique_ints(ins))
    live_out.push(sort_unique_ints(outs))
  }
  { live_in, live_out }
}

///|
fn infer_binary_int(kind : @ir.OpKind, lhs : ValueFact, rhs : ValueFact) -> ValueFact {
  match (lhs, rhs) {
    (IntRange(a_lo, a_hi), IntRange(b_lo, b_hi)) =>
      match kind {
        @ir.OpKind::Add => IntRange(a_lo + b_lo, a_hi + b_hi)
        @ir.OpKind::Sub => IntRange(a_lo - b_hi, a_hi - b_lo)
        @ir.OpKind::Mul => {
          let p1 = a_lo * b_lo
          let p2 = a_lo * b_hi
          let p3 = a_hi * b_lo
          let p4 = a_hi * b_hi
          let lo = @cmp.minimum(@cmp.minimum(p1, p2), @cmp.minimum(p3, p4))
          let hi = @cmp.maximum(@cmp.maximum(p1, p2), @cmp.maximum(p3, p4))
          IntRange(lo, hi)
        }
        @ir.OpKind::CmpEq =>
          if a_lo == a_hi && b_lo == b_hi {
            BoolConst(a_lo == b_lo)
          } else if a_hi < b_lo || b_hi < a_lo {
            BoolConst(false)
          } else {
            Unknown
          }
        @ir.OpKind::CmpLt =>
          if a_hi < b_lo {
            BoolConst(true)
          } else if a_lo >= b_hi {
            BoolConst(false)
          } else {
            Unknown
          }
        @ir.OpKind::CmpGt =>
          if a_lo > b_hi {
            BoolConst(true)
          } else if a_hi <= b_lo {
            BoolConst(false)
          } else {
            Unknown
          }
        _ => Unknown
      }
    _ => Unknown
  }
}

///|
pub fn analyze_constants(func : @ir.Function, cfg : CfgInfo) -> Array[ValueFact] {
  let facts : Array[ValueFact] = Array::make(func.value_types.length(), ValueFact::Unknown)
  for bid in cfg.rpo {
    for oid in func.blocks[bid].ops {
      let op = func.ops[oid.0]
      if op.results.length() == 0 {
        continue
      }
      let fact = match op.kind {
        @ir.OpKind::ConstInt(v) => ValueFact::IntRange(v, v)
        @ir.OpKind::ConstBool(b) => ValueFact::BoolConst(b)
        @ir.OpKind::Add
        | @ir.OpKind::Sub
        | @ir.OpKind::Mul
        | @ir.OpKind::CmpEq
        | @ir.OpKind::CmpLt
        | @ir.OpKind::CmpGt =>
          if op.operands.length() >= 2 {
            infer_binary_int(
              op.kind,
              facts[op.operands[0].0],
              facts[op.operands[1].0],
            )
          } else {
            ValueFact::Unknown
          }
        _ => ValueFact::Unknown
      }
      facts[op.results[0].0] = fact
    }
  }
  facts
}
