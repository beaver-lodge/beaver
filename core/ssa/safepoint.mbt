// Coroutine / Preemption Safepoint Planner & SSA Dominance Repair Analysis
// (`beaver/core/ssa/safepoint.mbt`).
// Computes exact live-across-safepoint values, deterministic frame slot layouts,
// and non-dominating cross-resume reload plans without any MlirContext.

///|
#derive(Eq, Debug)
pub(all) struct SafepointSite {
  site_id : Int
  block_id : Int
  op_id : Int
  live_values : Array[Int]
  frame_slots : Array[(Int, Int)]
}

///|
#derive(Eq, Debug)
pub(all) struct SafepointPlan {
  func_name : String
  sites : Array[SafepointSite]
  frame_size : Int
  value_slots : Array[(Int, Int)]
}

///|
pub fn plan_safepoints(func : @ir.Function) -> SafepointPlan {
  let cfg = compute_cfg(func)
  let liveness = compute_liveness(func, cfg)
  let sites : Array[SafepointSite] = []
  let slot_map : Map[Int, Int] = Map([])
  let mut next_slot = 0

  for bid, blk in func.blocks {
    // Walk backward through block ops starting from live_out[bid].
    let live : Map[Int, Bool] = Map([])
    for v in liveness.live_out[bid] {
      live[v] = true
    }
    for u in blk.terminator.uses() {
      live[u.0] = true
    }

    let blk_sites : Array[SafepointSite] = []
    let nops = blk.ops.length()
    for rev in 0..<nops {
      let oid = blk.ops[nops - 1 - rev]
      let op = func.ops[oid.0]
      for r in op.results {
        live.remove(r.0)
      }
      match op.kind {
        @ir.OpKind::SafepointPoll(site_id) => {
          let vals : Array[Int] = []
          for v, _ in live {
            vals.push(v)
          }
          let sorted = sort_unique_ints(vals)
          let frame_slots : Array[(Int, Int)] = []
          for v in sorted {
            let slot = match slot_map.get(v) {
              Some(s) => s
              None => {
                let s = next_slot
                next_slot = next_slot + 1
                slot_map[v] = s
                s
              }
            }
            frame_slots.push((v, slot))
          }
          blk_sites.push({
            site_id,
            block_id: bid,
            op_id: oid.0,
            live_values: sorted,
            frame_slots,
          })
        }
        _ => ()
      }
      for u in op.operands {
        live[u.0] = true
      }
    }

    // Restore forward op order within block.
    for rev in 0..<blk_sites.length() {
      sites.push(blk_sites[blk_sites.length() - 1 - rev])
    }
  }

  let value_slots : Array[(Int, Int)] = []
  let keys : Array[Int] = []
  for k, _ in slot_map {
    keys.push(k)
  }
  for k in sort_unique_ints(keys) {
    value_slots.push((k, slot_map[k]))
  }

  { func_name: func.name, sites, frame_size: next_slot, value_slots }
}
