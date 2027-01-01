// Typed LLVM IR lowering via `Kaida-Amethyst/MoonLLVM/IR` and textual MLIR emitter
// from Arena IR (`beaver/core/ir`).
//
// Builds a real type-checked MoonLLVM `@IR.Module` (with typed constants, PHINodes,
// auto-declared external callees, integer & IEEE-754 float ops, and memory ops)
// and serializes compliant `.ll` text that feeds directly into `backends/llvm-lite`
// (`dlopen(libLLVM 18..24)`) with zero compile-time LLVM or MLIR dependency.

///|
fn collect_incoming_edges(func : Function) -> Array[Array[(Int, Array[ValId])]] {
  let nblocks = func.blocks.length()
  let incoming : Array[Array[(Int, Array[ValId])]] = []
  for _ in 0..<nblocks {
    incoming.push([])
  }
  for bid, blk in func.blocks {
    match blk.terminator {
      Jump(e) =>
        if e.target.0 >= 0 && e.target.0 < nblocks {
          incoming[e.target.0].push((bid, e.args))
        }
      Branch(_, t, f) => {
        if t.target.0 >= 0 && t.target.0 < nblocks {
          incoming[t.target.0].push((bid, t.args))
        }
        if f.target.0 >= 0 && f.target.0 < nblocks {
          incoming[f.target.0].push((bid, f.args))
        }
      }
      Return(_) | Unreachable => ()
    }
  }
  incoming
}

///|
fn to_llvm_type(ctx : @IR.Context, ty : Ty) -> &@IR.Type raise Error {
  match ty {
    Void => (ctx.getVoidTy() : &@IR.Type)
    I1 => (ctx.getInt1Ty() : &@IR.Type)
    I8 => (ctx.getInt8Ty() : &@IR.Type)
    I16 => (ctx.getInt16Ty() : &@IR.Type)
    I32 => (ctx.getInt32Ty() : &@IR.Type)
    I64 => (ctx.getInt64Ty() : &@IR.Type)
    F32 => (ctx.getFloatTy() : &@IR.Type)
    F64 => (ctx.getDoubleTy() : &@IR.Type)
    Ptr => (ctx.getPtrTy() : &@IR.Type)
    Struct(name) =>
      match ctx.getStructTypeByName(name) {
        Some(st) => (st : &@IR.Type)
        None => (ctx.getStructType([], name~) : &@IR.Type)
      }
  }
}

///|
fn is_float_ty(ty : Ty) -> Bool {
  match ty {
    F32 | F64 => true
    _ => false
  }
}

///|
fn const_int_value(ctx : @IR.Context, ty : Ty, v : Int64) -> &@IR.Value {
  match ty {
    I1 => ctx.getConstBool(v != 0L)
    I8 => ctx.getConstInt8(v.to_int())
    I16 => ctx.getConstInt16(Int16::from_int(v.to_int()))
    I32 => ctx.getConstInt32(v.to_int())
    _ => ctx.getConstInt64(v)
  }
}

///|
fn zero_value_for(ctx : @IR.Context, ty : Ty) -> &@IR.Value raise Error {
  match ty {
    I1 => (ctx.getConstFalse() : &@IR.Value)
    I8 => (ctx.getConstInt8(0) : &@IR.Value)
    I16 => (ctx.getConstInt16(Int16::from_int(0)) : &@IR.Value)
    I32 => (ctx.getConstInt32(0) : &@IR.Value)
    I64 => (ctx.getConstInt64(0L) : &@IR.Value)
    F32 => (ctx.getConstZeroFloat() : &@IR.Value)
    F64 => (ctx.getConstZeroDouble() : &@IR.Value)
    Ptr => (ctx.getConstPointerNull(ctx.getPtrTy()) : &@IR.Value)
    Struct(name) => {
      let c = ctx.getConstZero(to_llvm_type(ctx, Struct(name)))
      match c.asConstantEnum() {
        ConstantInt(v) => (v : &@IR.Value)
        ConstantFP(v) => (v : &@IR.Value)
        ConstantPointerNull(v) => (v : &@IR.Value)
        ConstantArray(v) => (v : &@IR.Value)
        ConstantVector(v) => (v : &@IR.Value)
        ConstantStruct(v) => (v : &@IR.Value)
        ConstantString(v) => (v : &@IR.Value)
      }
    }
    Void => (ctx.getConstInt8(0) : &@IR.Value)
  }
}

///|
fn lookup_val(
  val_map : Map[Int, &@IR.Value],
  vid : ValId,
) -> &@IR.Value raise Error {
  match val_map.get(vid.0) {
    Some(v) => v
    None => fail("missing lowered LLVM value for v\{vid.0}")
  }
}

///|
fn resolve_or_declare_callee(
  ctx : @IR.Context,
  llvm_mod : @IR.Module,
  func : Function,
  op : Op,
  callee : String,
) -> @IR.Function raise Error {
  match llvm_mod.getFunction(callee) {
    Some(f) => f
    None => {
      let ret_ty = if op.result_types.length() > 0 {
        to_llvm_type(ctx, op.result_types[0])
      } else {
        ctx.getVoidTy()
      }
      let param_tys : Array[&@IR.Type] = []
      for arg_id in op.operands {
        param_tys.push(to_llvm_type(ctx, func.value_types[arg_id.0]))
      }
      let fty = ctx.getFunctionType(ret_ty, param_tys)
      llvm_mod.addFunction(fty, callee)
    }
  }
}

///|
fn lower_op_to_moonllvm(
  ctx : @IR.Context,
  llvm_mod : @IR.Module,
  builder : @IR.IRBuilder,
  func : Function,
  op : Op,
  val_map : Map[Int, &@IR.Value],
) -> Unit raise Error {
  let has_res = op.results.length() > 0
  let rname = if has_res { "v\{op.results[0].0}" } else { "" }
  let rty = if op.result_types.length() > 0 {
    op.result_types[0]
  } else {
    Ty::Void
  }
  match op.kind {
    ConstInt(v) =>
      if has_res {
        val_map[op.results[0].0] = const_int_value(ctx, rty, v)
      }
    ConstBool(b) =>
      if has_res {
        val_map[op.results[0].0] = ctx.getConstBool(b)
      }
    Add => {
      let lhs = lookup_val(val_map, op.operands[0])
      let rhs = lookup_val(val_map, op.operands[1])
      let res = if is_float_ty(rty) {
        builder.createFAdd(lhs, rhs, name=rname)
      } else {
        builder.createAdd(lhs, rhs, name=rname)
      }
      if has_res {
        val_map[op.results[0].0] = res
      }
    }
    Sub => {
      let lhs = lookup_val(val_map, op.operands[0])
      let rhs = lookup_val(val_map, op.operands[1])
      let res = if is_float_ty(rty) {
        builder.createFSub(lhs, rhs, name=rname)
      } else {
        builder.createSub(lhs, rhs, name=rname)
      }
      if has_res {
        val_map[op.results[0].0] = res
      }
    }
    Mul => {
      let lhs = lookup_val(val_map, op.operands[0])
      let rhs = lookup_val(val_map, op.operands[1])
      let res = if is_float_ty(rty) {
        builder.createFMul(lhs, rhs, name=rname)
      } else {
        builder.createMul(lhs, rhs, name=rname)
      }
      if has_res {
        val_map[op.results[0].0] = res
      }
    }
    SDiv => {
      let lhs = lookup_val(val_map, op.operands[0])
      let rhs = lookup_val(val_map, op.operands[1])
      let res = if is_float_ty(rty) {
        builder.createFDiv(lhs, rhs, name=rname)
      } else {
        builder.createSDiv(lhs, rhs, name=rname)
      }
      if has_res {
        val_map[op.results[0].0] = res
      }
    }
    SRem => {
      let lhs = lookup_val(val_map, op.operands[0])
      let rhs = lookup_val(val_map, op.operands[1])
      let res = if is_float_ty(rty) {
        builder.createFRem(lhs, rhs, name=rname)
      } else {
        builder.createSRem(lhs, rhs, name=rname)
      }
      if has_res {
        val_map[op.results[0].0] = res
      }
    }
    And => {
      let lhs = lookup_val(val_map, op.operands[0])
      let rhs = lookup_val(val_map, op.operands[1])
      let res = builder.createAnd(lhs, rhs, name=rname)
      if has_res {
        val_map[op.results[0].0] = res
      }
    }
    Or => {
      let lhs = lookup_val(val_map, op.operands[0])
      let rhs = lookup_val(val_map, op.operands[1])
      let res = builder.createOr(lhs, rhs, name=rname)
      if has_res {
        val_map[op.results[0].0] = res
      }
    }
    Xor => {
      let lhs = lookup_val(val_map, op.operands[0])
      let rhs = lookup_val(val_map, op.operands[1])
      let res = builder.createXor(lhs, rhs, name=rname)
      if has_res {
        val_map[op.results[0].0] = res
      }
    }
    CmpEq | CmpLt | CmpLe | CmpGt | CmpGe => {
      let lhs = lookup_val(val_map, op.operands[0])
      let rhs = lookup_val(val_map, op.operands[1])
      let oty = func.value_types[op.operands[0].0]
      let res = if is_float_ty(oty) {
        match op.kind {
          CmpEq => builder.createFCmpOEQ(lhs, rhs, name=rname)
          CmpLt => builder.createFCmpOLT(lhs, rhs, name=rname)
          CmpLe => builder.createFCmpOLE(lhs, rhs, name=rname)
          CmpGt => builder.createFCmpOGT(lhs, rhs, name=rname)
          _ => builder.createFCmpOGE(lhs, rhs, name=rname)
        }
      } else {
        match op.kind {
          CmpEq => builder.createICmpEQ(lhs, rhs, name=rname)
          CmpLt => builder.createICmpSLT(lhs, rhs, name=rname)
          CmpLe => builder.createICmpSLE(lhs, rhs, name=rname)
          CmpGt => builder.createICmpSGT(lhs, rhs, name=rname)
          _ => builder.createICmpSGE(lhs, rhs, name=rname)
        }
      }
      if has_res {
        val_map[op.results[0].0] = res
      }
    }
    Call(callee) => {
      let callee_fn = resolve_or_declare_callee(ctx, llvm_mod, func, op, callee)
      let args : Array[&@IR.Value] = []
      for arg_id in op.operands {
        args.push(lookup_val(val_map, arg_id))
      }
      if has_res && rty != Ty::Void {
        let call = builder.createCall(callee_fn, args, name=rname)
        val_map[op.results[0].0] = call
      } else {
        let _ = builder.createCall(callee_fn, args)
      }
    }
    Alloca(ty) => {
      let alloca = builder.createAlloca(to_llvm_type(ctx, ty), name=rname)
      if has_res {
        val_map[op.results[0].0] = alloca
      }
    }
    Load(ty) => {
      let ptr = lookup_val(val_map, op.operands[0])
      let loaded = builder.createLoad(to_llvm_type(ctx, ty), ptr, name=rname)
      if has_res {
        val_map[op.results[0].0] = loaded
      }
    }
    Store => {
      let v = lookup_val(val_map, op.operands[0])
      let ptr = lookup_val(val_map, op.operands[1])
      let _ = builder.createStore(v, ptr)
    }
    SafepointPoll(_) | Custom(_) => ()
  }
}

///|
fn lower_module_inner(m : Module) -> @IR.Module raise Error {
  let ctx = @IR.Context::new()
  let llvm_mod = ctx.addModule(m.name)
  let builder = ctx.createBuilder()

  // Pass 1: Pre-declare all functions so intra-module calls resolve cleanly.
  let llvm_funcs : Array[@IR.Function] = []
  for func in m.functions {
    let ret_ty : &@IR.Type = if func.ret_types.length() == 0 {
      (ctx.getVoidTy() : &@IR.Type)
    } else {
      to_llvm_type(ctx, func.ret_types[0])
    }
    let param_tys : Array[&@IR.Type] = []
    for p in func.params {
      param_tys.push(to_llvm_type(ctx, p.1))
    }
    let fty = ctx.getFunctionType(ret_ty, param_tys)
    let llvm_fn = llvm_mod.addFunction(fty, func.name)
    llvm_funcs.push(llvm_fn)
  }

  // Pass 2: Lower each function body (blocks -> PHIs -> ops/terminators -> PHI wiring).
  for fidx, func in m.functions {
    let llvm_fn = llvm_funcs[fidx]
    let val_map : Map[Int, &@IR.Value] = Map([])

    // Pass A: Bind named function arguments and allocate basic blocks.
    for pidx, param in func.params {
      match llvm_fn.getArg(pidx) {
        Some(arg) => {
          arg.setName("v\{param.0.0}")
          val_map[param.0.0] = arg
        }
        None => fail("missing argument #\{pidx} on function @\{func.name}")
      }
    }

    let llvm_bbs : Array[@IR.BasicBlock] = []
    for bid, _ in func.blocks {
      llvm_bbs.push(llvm_fn.addBasicBlock(name="bb\{bid}"))
    }

    // Pass B: Materialize PHINodes for non-entry block parameters before lowering ops.
    let pending_phis : Array[(Int, Int, @IR.PHINode)] = []
    for bid, blk in func.blocks {
      if bid > 0 && blk.params.length() > 0 {
        builder.setInsertPoint(llvm_bbs[bid])
        for pidx, param in blk.params {
          let pty = to_llvm_type(ctx, param.1)
          let phi = builder.createPHI(pty, name="v\{param.0.0}")
          val_map[param.0.0] = phi
          pending_phis.push((bid, pidx, phi))
        }
      }
    }

    // Pass C: Lower instructions and terminators in each block.
    for bid, blk in func.blocks {
      builder.setInsertPoint(llvm_bbs[bid])
      for oid in blk.ops {
        lower_op_to_moonllvm(ctx, llvm_mod, builder, func, func.ops[oid.0], val_map)
      }
      match blk.terminator {
        Jump(e) => {
          let _ = builder.createBr(llvm_bbs[e.target.0])
        }
        Branch(cond, t, f) => {
          let cval = lookup_val(val_map, cond)
          let _ = builder.createCondBr(
            cval,
            llvm_bbs[t.target.0],
            llvm_bbs[f.target.0],
          )
        }
        Return(vals) =>
          if vals.length() == 0 {
            let _ = builder.createRetVoid()
          } else {
            let rval = lookup_val(val_map, vals[0])
            let _ = builder.createRet(rval)
          }
        Unreachable =>
          if func.ret_types.length() == 0 {
            let _ = builder.createRetVoid()
          } else {
            let _ = builder.createRet(zero_value_for(ctx, func.ret_types[0]))
          }
      }
    }

    // Pass D: Wire incoming edges onto PHINodes now that all values (including backedges) exist.
    let incoming = collect_incoming_edges(func)
    for item in pending_phis {
      let (bid, pidx, phi) = item
      let preds = incoming[bid]
      for pred in preds {
        let (pred_bid, edge_args) = pred
        let incoming_val = lookup_val(val_map, edge_args[pidx])
        phi.addIncoming(incoming_val, llvm_bbs[pred_bid])
      }
    }
  }

  llvm_mod
}

///|
/// Lowers a Beaver Arena IR `Module` into a typed `Kaida-Amethyst/MoonLLVM/IR` `Module`.
pub fn lower_to_moonllvm(m : Module) -> Result[@IR.Module, String] {
  try {
    Ok(lower_module_inner(m))
  } catch {
    err => Err(err.to_string())
  }
}

///|
/// Lowers a Beaver Arena IR `Module` into a typed `Kaida-Amethyst/MoonLLVM/IR` `Module`
/// and returns compliant textual LLVM IR (`.ll`) or a structured lowering error.
pub fn emit_llvm_ir_checked(m : Module) -> Result[String, String] {
  match lower_to_moonllvm(m) {
    Ok(llvm_mod) => Ok(llvm_mod.to_string())
    Err(msg) => Err(msg)
  }
}

///|
/// Emits standard textual LLVM IR (`.ll`) built via `Kaida-Amethyst/MoonLLVM/IR`.
pub fn emit_llvm_ir(m : Module) -> String {
  match emit_llvm_ir_checked(m) {
    Ok(text) => text
    Err(msg) => "; MoonLLVM lowering error: \{msg}\n"
  }
}

///|
pub fn emit_mlir_text(m : Module) -> String {
  let buf = StringBuilder()
  buf.write_string("module @\{m.name} {\n")
  for func in m.functions {
    let params = func.params
      .map(p => "%v\{p.0.0}: \{p.1.mlir_name()}")
      .join(", ")
    let rets = if func.ret_types.length() == 0 {
      ""
    } else if func.ret_types.length() == 1 {
      " -> " + func.ret_types[0].mlir_name()
    } else {
      " -> (" + func.ret_types.map(t => t.mlir_name()).join(", ") + ")"
    }
    buf.write_string("  func.func @\{func.name}(\{params})\{rets} {\n")
    for bid, blk in func.blocks {
      if bid > 0 {
        let bparams = if blk.params.length() == 0 {
          ""
        } else {
          "(" + blk.params.map(p => "%v\{p.0.0}: \{p.1.mlir_name()}").join(", ") + ")"
        }
        buf.write_string("  ^bb\{bid}\{bparams}:\n")
      }
      for oid in blk.ops {
        let op = func.ops[oid.0]
        let lhs = if op.results.length() > 0 {
          "%v\{op.results[0].0} = "
        } else {
          ""
        }
        let rty = if op.result_types.length() > 0 {
          op.result_types[0].mlir_name()
        } else {
          "none"
        }
        match op.kind {
          ConstInt(v) =>
            buf.write_string("    \{lhs}arith.constant \{v} : \{rty}\n")
          ConstBool(b) =>
            buf.write_string("    \{lhs}arith.constant \{b} : i1\n")
          Add =>
            buf.write_string(
              "    \{lhs}arith.addi %v\{op.operands[0].0}, %v\{op.operands[1].0} : \{rty}\n",
            )
          Sub =>
            buf.write_string(
              "    \{lhs}arith.subi %v\{op.operands[0].0}, %v\{op.operands[1].0} : \{rty}\n",
            )
          Mul =>
            buf.write_string(
              "    \{lhs}arith.muli %v\{op.operands[0].0}, %v\{op.operands[1].0} : \{rty}\n",
            )
          SDiv =>
            buf.write_string(
              "    \{lhs}arith.divsi %v\{op.operands[0].0}, %v\{op.operands[1].0} : \{rty}\n",
            )
          SRem =>
            buf.write_string(
              "    \{lhs}arith.remsi %v\{op.operands[0].0}, %v\{op.operands[1].0} : \{rty}\n",
            )
          And =>
            buf.write_string(
              "    \{lhs}arith.andi %v\{op.operands[0].0}, %v\{op.operands[1].0} : \{rty}\n",
            )
          Or =>
            buf.write_string(
              "    \{lhs}arith.ori %v\{op.operands[0].0}, %v\{op.operands[1].0} : \{rty}\n",
            )
          Xor =>
            buf.write_string(
              "    \{lhs}arith.xori %v\{op.operands[0].0}, %v\{op.operands[1].0} : \{rty}\n",
            )
          CmpEq | CmpLt | CmpLe | CmpGt | CmpGe => {
            let pred = match op.kind {
              CmpEq => "eq"
              CmpLt => "slt"
              CmpLe => "sle"
              CmpGt => "sgt"
              _ => "sge"
            }
            let oty = func.value_types[op.operands[0].0].mlir_name()
            buf.write_string(
              "    \{lhs}arith.cmpi \{pred}, %v\{op.operands[0].0}, %v\{op.operands[1].0} : \{oty}\n",
            )
          }
          Call(callee) => {
            let args = op.operands.map(v => "%v\{v.0}").join(", ")
            let arg_tys = op.operands
              .map(v => func.value_types[v.0].mlir_name())
              .join(", ")
            buf.write_string(
              "    \{lhs}func.call @\{callee}(\{args}) : (\{arg_tys}) -> \{rty}\n",
            )
          }
          SafepointPoll(site) =>
            buf.write_string("    // beaver.safepoint_poll #\{site}\n")
          Alloca(ty) =>
            buf.write_string("    \{lhs}llvm.alloca : \{ty.mlir_name()}\n")
          Load(ty) =>
            buf.write_string("    \{lhs}llvm.load %v\{op.operands[0].0} : \{ty.mlir_name()}\n")
          Store =>
            buf.write_string("    llvm.store %v\{op.operands[0].0}, %v\{op.operands[1].0}\n")
          Custom(name) =>
            buf.write_string("    // custom op \{name}\n")
        }
      }
      match blk.terminator {
        Jump(e) => {
          let args = if e.args.length() == 0 {
            ""
          } else {
            "(" + e.args.map(v => "%v\{v.0} : \{func.value_types[v.0].mlir_name()}").join(", ") + ")"
          }
          buf.write_string("    cf.br ^bb\{e.target.0}\{args}\n")
        }
        Branch(c, t, f) =>
          buf.write_string(
            "    cf.cond_br %v\{c.0}, ^bb\{t.target.0}, ^bb\{f.target.0}\n",
          )
        Return(vals) =>
          if vals.length() == 0 {
            buf.write_string("    func.return\n")
          } else {
            let vs = vals.map(v => "%v\{v.0}").join(", ")
            let ts = vals.map(v => func.value_types[v.0].mlir_name()).join(", ")
            buf.write_string("    func.return \{vs} : \{ts}\n")
          }
        Unreachable => buf.write_string("    llvm.unreachable\n")
      }
    }
    buf.write_string("  }\n")
  }
  buf.write_string("}\n")
  buf.to_string()
}
