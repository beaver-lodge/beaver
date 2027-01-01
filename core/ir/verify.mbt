// Structural and SSA verifier for Arena-Indexed IR (`beaver/core/ir`).

///|
#derive(Eq, Debug)
pub(all) struct VerifyError {
  func_name : String
  block_id : Int
  op_id : Int
  code : String
  message : String
}

///|
fn check_val_bounds(
  func : Function,
  bid : Int,
  oid : Int,
  v : ValId,
  errors : Array[VerifyError],
) -> Unit {
  if v.0 < 0 || v.0 >= func.value_types.length() {
    errors.push({
      func_name: func.name,
      block_id: bid,
      op_id: oid,
      code: "invalid_val_id",
      message: "value id v\{v.0} out of bounds (max \{func.value_types.length()})",
    })
  }
}

///|
fn check_edge(
  func : Function,
  bid : Int,
  edge : Edge,
  errors : Array[VerifyError],
) -> Unit {
  if edge.target.0 < 0 || edge.target.0 >= func.blocks.length() {
    errors.push({
      func_name: func.name,
      block_id: bid,
      op_id: -1,
      code: "invalid_block_target",
      message: "branch target b\{edge.target.0} out of bounds (blocks=\{func.blocks.length()})",
    })
    return
  }
  let target_block = func.blocks[edge.target.0]
  if edge.args.length() != target_block.params.length() {
    errors.push({
      func_name: func.name,
      block_id: bid,
      op_id: -1,
      code: "edge_arity_mismatch",
      message: "edge to b\{edge.target.0} supplies \{edge.args.length()} args, expected \{target_block.params.length()}",
    })
  }
  for idx, arg in edge.args {
    check_val_bounds(func, bid, -1, arg, errors)
    if arg.0 >= 0 &&
      arg.0 < func.value_types.length() &&
      idx < target_block.params.length() {
      let expected_ty = target_block.params[idx].1
      let actual_ty = func.value_types[arg.0]
      if actual_ty != expected_ty {
        errors.push({
          func_name: func.name,
          block_id: bid,
          op_id: -1,
          code: "edge_type_mismatch",
          message: "edge arg \{idx} to b\{edge.target.0} has type \{actual_ty.llvm_name()}, expected \{expected_ty.llvm_name()}",
        })
      }
    }
  }
}

///|
pub fn verify_function(func : Function) -> Array[VerifyError] {
  let errors : Array[VerifyError] = []
  if func.name.length() == 0 {
    errors.push({
      func_name: "",
      block_id: -1,
      op_id: -1,
      code: "empty_func_name",
      message: "function name must not be empty",
    })
  }
  if func.blocks.length() == 0 {
    errors.push({
      func_name: func.name,
      block_id: -1,
      op_id: -1,
      code: "empty_function",
      message: "function must contain at least an entry block",
    })
    return errors
  }

  // Track single-assignment definitions (`def_block[val]`).
  let nvals = func.value_types.length()
  let def_block : Array[Int] = Array::make(nvals, -1)
  for bid, blk in func.blocks {
    if blk.id.0 != bid {
      errors.push({
        func_name: func.name,
        block_id: bid,
        op_id: -1,
        code: "block_id_mismatch",
        message: "block at index \{bid} carries id b\{blk.id.0}",
      })
    }
    for p in blk.params {
      let v = p.0
      check_val_bounds(func, bid, -1, v, errors)
      if v.0 >= 0 && v.0 < nvals {
        if def_block[v.0] != -1 {
          errors.push({
            func_name: func.name,
            block_id: bid,
            op_id: -1,
            code: "ssa_redefinition",
            message: "value v\{v.0} defined multiple times",
          })
        } else {
          def_block[v.0] = bid
        }
      }
    }
    for oid in blk.ops {
      if oid.0 < 0 || oid.0 >= func.ops.length() {
        errors.push({
          func_name: func.name,
          block_id: bid,
          op_id: oid.0,
          code: "invalid_op_id",
          message: "op id \{oid.0} out of bounds",
        })
        continue
      }
      let op = func.ops[oid.0]
      for u in op.operands {
        check_val_bounds(func, bid, oid.0, u, errors)
      }
      if op.results.length() != op.result_types.length() {
        errors.push({
          func_name: func.name,
          block_id: bid,
          op_id: oid.0,
          code: "result_type_arity_mismatch",
          message: "op \{oid.0} result count does not match result_types count",
        })
      }
      for r in op.results {
        check_val_bounds(func, bid, oid.0, r, errors)
        if r.0 >= 0 && r.0 < nvals {
          if def_block[r.0] != -1 {
            errors.push({
              func_name: func.name,
              block_id: bid,
              op_id: oid.0,
              code: "ssa_redefinition",
              message: "value v\{r.0} defined multiple times",
            })
          } else {
            def_block[r.0] = bid
          }
        }
      }
    }
    match blk.terminator {
      Jump(e) => check_edge(func, bid, e, errors)
      Branch(cond, t, f) => {
        check_val_bounds(func, bid, -1, cond, errors)
        if cond.0 >= 0 && cond.0 < nvals && func.value_types[cond.0] != Ty::I1 {
          errors.push({
            func_name: func.name,
            block_id: bid,
            op_id: -1,
            code: "branch_cond_type",
            message: "branch condition v\{cond.0} must be I1, got \{func.value_types[cond.0].llvm_name()}",
          })
        }
        check_edge(func, bid, t, errors)
        check_edge(func, bid, f, errors)
      }
      Return(vals) => {
        if vals.length() != func.ret_types.length() {
          errors.push({
            func_name: func.name,
            block_id: bid,
            op_id: -1,
            code: "return_arity_mismatch",
            message: "return yields \{vals.length()} values, expected \{func.ret_types.length()}",
          })
        }
        for idx, v in vals {
          check_val_bounds(func, bid, -1, v, errors)
          if v.0 >= 0 && v.0 < nvals && idx < func.ret_types.length() {
            if func.value_types[v.0] != func.ret_types[idx] {
              errors.push({
                func_name: func.name,
                block_id: bid,
                op_id: -1,
                code: "return_type_mismatch",
                message: "return value \{idx} has type \{func.value_types[v.0].llvm_name()}, expected \{func.ret_types[idx].llvm_name()}",
              })
            }
          }
        }
      }
      Unreachable => ()
    }
  }

  // Verify every used value has a definition.
  for bid, blk in func.blocks {
    for oid in blk.ops {
      if oid.0 >= 0 && oid.0 < func.ops.length() {
        for u in func.ops[oid.0].operands {
          if u.0 >= 0 && u.0 < nvals && def_block[u.0] == -1 {
            errors.push({
              func_name: func.name,
              block_id: bid,
              op_id: oid.0,
              code: "undefined_value",
              message: "use of undefined value v\{u.0}",
            })
          }
        }
      }
    }
    for u in blk.terminator.uses() {
      if u.0 >= 0 && u.0 < nvals && def_block[u.0] == -1 {
        errors.push({
          func_name: func.name,
          block_id: bid,
          op_id: -1,
          code: "undefined_value",
          message: "terminator uses undefined value v\{u.0}",
        })
      }
    }
  }
  errors
}

///|
pub fn verify_module(m : Module) -> Array[VerifyError] {
  let errors : Array[VerifyError] = []
  let seen : Map[String, Bool] = Map([])
  for f in m.functions {
    if seen.contains(f.name) {
      errors.push({
        func_name: f.name,
        block_id: -1,
        op_id: -1,
        code: "duplicate_function",
        message: "duplicate function symbol '@\{f.name}'",
      })
    } else {
      seen[f.name] = true
    }
    for e in verify_function(f) {
      errors.push(e)
    }
  }
  errors
}
