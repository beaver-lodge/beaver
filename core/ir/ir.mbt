// Beaver 2.0 L1 Arena-Indexed SSA/Region IR (`beaver/core/ir`).
// All entities are referenced by typed integer handles (`FuncId`, `BlockId`, `OpId`, `ValId`).
// Zero raw pointers, zero manual destruction ordering, zero LLVM/MLIR/BEAM dependencies.

///|
#derive(Eq, Debug, Hash, Compare)
pub(all) struct FuncId(Int)

///|
#derive(Eq, Debug, Hash, Compare)
pub(all) struct BlockId(Int)

///|
#derive(Eq, Debug, Hash, Compare)
pub(all) struct OpId(Int)

///|
#derive(Eq, Debug, Hash, Compare)
pub(all) struct ValId(Int)

///|
#derive(Eq, Debug)
pub(all) enum Ty {
  Void
  I1
  I8
  I16
  I32
  I64
  F32
  F64
  Ptr
  Struct(String)
}

///|
#derive(Eq, Debug)
pub(all) enum OpKind {
  ConstInt(Int64)
  ConstBool(Bool)
  Add
  Sub
  Mul
  SDiv
  SRem
  And
  Or
  Xor
  CmpEq
  CmpLt
  CmpLe
  CmpGt
  CmpGe
  Call(String)
  SafepointPoll(Int)
  Alloca(Ty)
  Load(Ty)
  Store
  Custom(String)
}

///|
#derive(Eq, Debug)
pub(all) struct Op {
  id : OpId
  kind : OpKind
  operands : Array[ValId]
  results : Array[ValId]
  result_types : Array[Ty]
}

///|
#derive(Eq, Debug)
pub(all) struct Edge {
  target : BlockId
  args : Array[ValId]
}

///|
#derive(Eq, Debug)
pub(all) enum Terminator {
  Jump(Edge)
  Branch(ValId, Edge, Edge)
  Return(Array[ValId])
  Unreachable
}

///|
#derive(Eq, Debug)
pub(all) struct Block {
  id : BlockId
  params : Array[(ValId, Ty)]
  ops : Array[OpId]
  terminator : Terminator
}

///|
#derive(Eq, Debug)
pub(all) struct Function {
  id : FuncId
  name : String
  params : Array[(ValId, Ty)]
  ret_types : Array[Ty]
  blocks : Array[Block]
  ops : Array[Op]
  value_types : Array[Ty]
}

///|
#derive(Eq, Debug)
pub(all) struct Module {
  name : String
  functions : Array[Function]
}

///|
pub fn Module::new(name : String) -> Module {
  { name, functions: [] }
}

///|
pub fn Function::new(
  id : FuncId,
  name : String,
  param_types : Array[Ty],
  ret_types : Array[Ty],
) -> Function {
  let params : Array[(ValId, Ty)] = []
  let value_types : Array[Ty] = []
  for ty in param_types {
    let vid = ValId(value_types.length())
    value_types.push(ty)
    params.push((vid, ty))
  }
  { id, name, params, ret_types, blocks: [], ops: [], value_types }
}

///|
pub fn Function::alloc_val(self : Function, ty : Ty) -> ValId {
  let vid = ValId(self.value_types.length())
  self.value_types.push(ty)
  vid
}

///|
pub fn Function::add_block(
  self : Function,
  param_types : Array[Ty],
) -> BlockId {
  let bid = BlockId(self.blocks.length())
  let params : Array[(ValId, Ty)] = []
  for ty in param_types {
    let vid = self.alloc_val(ty)
    params.push((vid, ty))
  }
  self.blocks.push({
    id: bid,
    params,
    ops: [],
    terminator: Terminator::Unreachable,
  })
  bid
}

///|
pub fn Function::add_entry_block(self : Function) -> BlockId {
  let bid = BlockId(self.blocks.length())
  let params : Array[(ValId, Ty)] = []
  for p in self.params {
    params.push(p)
  }
  self.blocks.push({
    id: bid,
    params,
    ops: [],
    terminator: Terminator::Unreachable,
  })
  bid
}

///|
pub fn Function::push_op(
  self : Function,
  block : BlockId,
  kind : OpKind,
  operands : Array[ValId],
  result_types : Array[Ty],
) -> (OpId, Array[ValId]) {
  let oid = OpId(self.ops.length())
  let results : Array[ValId] = []
  for ty in result_types {
    results.push(self.alloc_val(ty))
  }
  let op : Op = { id: oid, kind, operands, results, result_types }
  self.ops.push(op)
  self.blocks[block.0].ops.push(oid)
  (oid, results)
}

///|
pub fn Function::set_terminator(
  self : Function,
  block : BlockId,
  term : Terminator,
) -> Unit {
  let b = self.blocks[block.0]
  self.blocks[block.0] = { ..b, terminator: term }
}

///|
pub fn OpKind::has_side_effect(self : OpKind) -> Bool {
  match self {
    Call(_) | SafepointPoll(_) | Store | Custom(_) => true
    _ => false
  }
}

///|
pub fn Terminator::successors(self : Terminator) -> Array[BlockId] {
  match self {
    Jump(e) => [e.target]
    Branch(_, t, f) =>
      if t.target == f.target {
        [t.target]
      } else {
        [t.target, f.target]
      }
    Return(_) | Unreachable => []
  }
}

///|
pub fn Terminator::uses(self : Terminator) -> Array[ValId] {
  let out : Array[ValId] = []
  match self {
    Jump(e) =>
      for a in e.args {
        out.push(a)
      }
    Branch(cond, t, f) => {
      out.push(cond)
      for a in t.args {
        out.push(a)
      }
      for a in f.args {
        out.push(a)
      }
    }
    Return(vals) =>
      for v in vals {
        out.push(v)
      }
    Unreachable => ()
  }
  out
}

///|
pub fn Ty::llvm_name(self : Ty) -> String {
  match self {
    Void => "void"
    I1 => "i1"
    I8 => "i8"
    I16 => "i16"
    I32 => "i32"
    I64 => "i64"
    F32 => "float"
    F64 => "double"
    Ptr => "ptr"
    Struct(n) => "%struct." + n
  }
}

///|
pub fn Ty::mlir_name(self : Ty) -> String {
  match self {
    Void => "none"
    I1 => "i1"
    I8 => "i8"
    I16 => "i16"
    I32 => "i32"
    I64 => "i64"
    F32 => "f32"
    F64 => "f64"
    Ptr => "!llvm.ptr"
    Struct(n) => "!llvm.struct<\"" + n + "\">"
  }
}
