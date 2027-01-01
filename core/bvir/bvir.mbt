// Compact Binary IR v1 (`BVIR1`) encoder and decoder (`beaver/core/bvir`).
// Big-endian, self-delimited, bounds-checked wire representation shared between
// MoonBit L1 (`beaver-core`), Elixir L3 (`Beaver.Core.BVIR`), and WASM Studio.

///|
priv struct Writer {
  buf : Array[Byte]
}

///|
fn Writer::new() -> Writer {
  { buf: [] }
}

///|
fn Writer::push_u8(self : Writer, v : Int) -> Unit {
  self.buf.push((v & 0xff).to_byte())
}

///|
fn Writer::push_u16(self : Writer, v : Int) -> Unit {
  self.push_u8(v >> 8)
  self.push_u8(v)
}

///|
fn Writer::push_u32(self : Writer, v : Int) -> Unit {
  self.push_u8(v >> 24)
  self.push_u8(v >> 16)
  self.push_u8(v >> 8)
  self.push_u8(v)
}

///|
fn Writer::push_i64(self : Writer, v : Int64) -> Unit {
  let u = v.reinterpret_as_uint64()
  for i in 0..<8 {
    let shift = (7 - i) * 8
    self.buf.push(((u >> shift) & 0xffUL).to_int().to_byte())
  }
}

///|
fn Writer::push_str(self : Writer, s : String) -> Unit {
  let bytes = @utf8.encode(s)
  self.push_u32(bytes.length())
  for i in 0..<bytes.length() {
    self.buf.push(bytes[i])
  }
}

///|
fn Writer::to_bytes(self : Writer) -> Bytes {
  Bytes::from_array(self.buf)
}

///|
priv struct Reader {
  data : Bytes
  mut pos : Int
}

///|
fn Reader::new(data : Bytes) -> Reader {
  { data, pos: 0 }
}

///|
fn Reader::read_u8(self : Reader) -> Result[Int, String] {
  if self.pos + 1 > self.data.length() {
    return Err("unexpected EOF reading u8 at offset \{self.pos}")
  }
  let v = self.data[self.pos].to_int()
  self.pos = self.pos + 1
  Ok(v)
}

///|
fn Reader::read_u16(self : Reader) -> Result[Int, String] {
  if self.pos + 2 > self.data.length() {
    return Err("unexpected EOF reading u16 at offset \{self.pos}")
  }
  let v = (self.data[self.pos].to_int() << 8) | self.data[self.pos + 1].to_int()
  self.pos = self.pos + 2
  Ok(v)
}

///|
fn Reader::read_u32(self : Reader) -> Result[Int, String] {
  if self.pos + 4 > self.data.length() {
    return Err("unexpected EOF reading u32 at offset \{self.pos}")
  }
  let v = (self.data[self.pos].to_int() << 24) |
    (self.data[self.pos + 1].to_int() << 16) |
    (self.data[self.pos + 2].to_int() << 8) |
    self.data[self.pos + 3].to_int()
  self.pos = self.pos + 4
  Ok(v)
}

///|
fn Reader::read_i64(self : Reader) -> Result[Int64, String] {
  if self.pos + 8 > self.data.length() {
    return Err("unexpected EOF reading i64 at offset \{self.pos}")
  }
  let mut acc : UInt64 = 0UL
  for i in 0..<8 {
    acc = (acc << 8) | self.data[self.pos + i].to_uint64()
  }
  self.pos = self.pos + 8
  Ok(acc.reinterpret_as_int64())
}

///|
fn Reader::read_str(self : Reader) -> Result[String, String] {
  let len = match self.read_u32() {
    Ok(n) => n
    Err(e) => return Err(e)
  }
  if len < 0 || self.pos + len > self.data.length() {
    return Err("string length \{len} exceeds buffer at offset \{self.pos}")
  }
  let slice = self.data[self.pos:self.pos + len].to_owned()
  self.pos = self.pos + len
  Ok(@utf8.decode_lossy(slice))
}

///|
fn write_ty(w : Writer, ty : @ir.Ty) -> Unit {
  match ty {
    @ir.Ty::Void => w.push_u8(0)
    @ir.Ty::I1 => w.push_u8(1)
    @ir.Ty::I8 => w.push_u8(2)
    @ir.Ty::I16 => w.push_u8(3)
    @ir.Ty::I32 => w.push_u8(4)
    @ir.Ty::I64 => w.push_u8(5)
    @ir.Ty::F32 => w.push_u8(6)
    @ir.Ty::F64 => w.push_u8(7)
    @ir.Ty::Ptr => w.push_u8(8)
    @ir.Ty::Struct(n) => {
      w.push_u8(9)
      w.push_str(n)
    }
  }
}

///|
fn read_ty(r : Reader) -> Result[@ir.Ty, String] {
  let tag = match r.read_u8() {
    Ok(t) => t
    Err(e) => return Err(e)
  }
  match tag {
    0 => Ok(@ir.Ty::Void)
    1 => Ok(@ir.Ty::I1)
    2 => Ok(@ir.Ty::I8)
    3 => Ok(@ir.Ty::I16)
    4 => Ok(@ir.Ty::I32)
    5 => Ok(@ir.Ty::I64)
    6 => Ok(@ir.Ty::F32)
    7 => Ok(@ir.Ty::F64)
    8 => Ok(@ir.Ty::Ptr)
    9 =>
      match r.read_str() {
        Ok(n) => Ok(@ir.Ty::Struct(n))
        Err(e) => Err(e)
      }
    _ => Err("unknown BVIR1 type tag \{tag}")
  }
}

///|
fn write_op_kind(w : Writer, k : @ir.OpKind) -> Unit {
  match k {
    @ir.OpKind::ConstInt(v) => {
      w.push_u8(1)
      w.push_i64(v)
    }
    @ir.OpKind::ConstBool(b) => {
      w.push_u8(2)
      w.push_u8(if b { 1 } else { 0 })
    }
    @ir.OpKind::Add => w.push_u8(3)
    @ir.OpKind::Sub => w.push_u8(4)
    @ir.OpKind::Mul => w.push_u8(5)
    @ir.OpKind::SDiv => w.push_u8(6)
    @ir.OpKind::SRem => w.push_u8(7)
    @ir.OpKind::And => w.push_u8(8)
    @ir.OpKind::Or => w.push_u8(9)
    @ir.OpKind::Xor => w.push_u8(10)
    @ir.OpKind::CmpEq => w.push_u8(11)
    @ir.OpKind::CmpLt => w.push_u8(12)
    @ir.OpKind::CmpLe => w.push_u8(13)
    @ir.OpKind::CmpGt => w.push_u8(14)
    @ir.OpKind::CmpGe => w.push_u8(15)
    @ir.OpKind::Call(callee) => {
      w.push_u8(16)
      w.push_str(callee)
    }
    @ir.OpKind::SafepointPoll(site) => {
      w.push_u8(17)
      w.push_u32(site)
    }
    @ir.OpKind::Alloca(ty) => {
      w.push_u8(18)
      write_ty(w, ty)
    }
    @ir.OpKind::Load(ty) => {
      w.push_u8(19)
      write_ty(w, ty)
    }
    @ir.OpKind::Store => w.push_u8(20)
    @ir.OpKind::Custom(name) => {
      w.push_u8(21)
      w.push_str(name)
    }
  }
}

///|
fn read_op_kind(r : Reader) -> Result[@ir.OpKind, String] {
  let tag = match r.read_u8() {
    Ok(t) => t
    Err(e) => return Err(e)
  }
  match tag {
    1 =>
      match r.read_i64() {
        Ok(v) => Ok(@ir.OpKind::ConstInt(v))
        Err(e) => Err(e)
      }
    2 =>
      match r.read_u8() {
        Ok(b) => Ok(@ir.OpKind::ConstBool(b != 0))
        Err(e) => Err(e)
      }
    3 => Ok(@ir.OpKind::Add)
    4 => Ok(@ir.OpKind::Sub)
    5 => Ok(@ir.OpKind::Mul)
    6 => Ok(@ir.OpKind::SDiv)
    7 => Ok(@ir.OpKind::SRem)
    8 => Ok(@ir.OpKind::And)
    9 => Ok(@ir.OpKind::Or)
    10 => Ok(@ir.OpKind::Xor)
    11 => Ok(@ir.OpKind::CmpEq)
    12 => Ok(@ir.OpKind::CmpLt)
    13 => Ok(@ir.OpKind::CmpLe)
    14 => Ok(@ir.OpKind::CmpGt)
    15 => Ok(@ir.OpKind::CmpGe)
    16 =>
      match r.read_str() {
        Ok(c) => Ok(@ir.OpKind::Call(c))
        Err(e) => Err(e)
      }
    17 =>
      match r.read_u32() {
        Ok(s) => Ok(@ir.OpKind::SafepointPoll(s))
        Err(e) => Err(e)
      }
    18 =>
      match read_ty(r) {
        Ok(t) => Ok(@ir.OpKind::Alloca(t))
        Err(e) => Err(e)
      }
    19 =>
      match read_ty(r) {
        Ok(t) => Ok(@ir.OpKind::Load(t))
        Err(e) => Err(e)
      }
    20 => Ok(@ir.OpKind::Store)
    21 =>
      match r.read_str() {
        Ok(n) => Ok(@ir.OpKind::Custom(n))
        Err(e) => Err(e)
      }
    _ => Err("unknown BVIR1 op kind tag \{tag}")
  }
}

///|
fn write_edge(w : Writer, e : @ir.Edge) -> Unit {
  w.push_u32(e.target.0)
  w.push_u32(e.args.length())
  for a in e.args {
    w.push_u32(a.0)
  }
}

///|
fn read_edge(r : Reader) -> Result[@ir.Edge, String] {
  let tgt = match r.read_u32() {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let n = match r.read_u32() {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if n < 0 || n > 65536 {
    return Err("edge arg count out of bounds: \{n}")
  }
  let args : Array[@ir.ValId] = []
  for _ in 0..<n {
    match r.read_u32() {
      Ok(a) => args.push(@ir.ValId(a))
      Err(e) => return Err(e)
    }
  }
  Ok({ target: @ir.BlockId(tgt), args })
}

///|
pub fn encode_module(m : @ir.Module) -> Bytes {
  let w = Writer::new()
  // Magic "BVIR1"
  w.push_u8(0x42)
  w.push_u8(0x56)
  w.push_u8(0x49)
  w.push_u8(0x52)
  w.push_u8(0x31)
  // Version = 1, Flags = 0
  w.push_u16(1)
  w.push_u16(0)

  w.push_str(m.name)
  w.push_u32(m.functions.length())
  for f in m.functions {
    w.push_str(f.name)
    w.push_u32(f.params.length())
    for p in f.params {
      w.push_u32(p.0.0)
      write_ty(w, p.1)
    }
    w.push_u32(f.ret_types.length())
    for rt in f.ret_types {
      write_ty(w, rt)
    }
    w.push_u32(f.value_types.length())
    for vt in f.value_types {
      write_ty(w, vt)
    }
    w.push_u32(f.ops.length())
    for op in f.ops {
      w.push_u32(op.id.0)
      write_op_kind(w, op.kind)
      w.push_u32(op.operands.length())
      for u in op.operands {
        w.push_u32(u.0)
      }
      w.push_u32(op.results.length())
      for idx, res in op.results {
        w.push_u32(res.0)
        write_ty(w, op.result_types[idx])
      }
    }
    w.push_u32(f.blocks.length())
    for b in f.blocks {
      w.push_u32(b.id.0)
      w.push_u32(b.params.length())
      for bp in b.params {
        w.push_u32(bp.0.0)
        write_ty(w, bp.1)
      }
      w.push_u32(b.ops.length())
      for oid in b.ops {
        w.push_u32(oid.0)
      }
      match b.terminator {
        @ir.Terminator::Jump(e) => {
          w.push_u8(0)
          write_edge(w, e)
        }
        @ir.Terminator::Branch(c, t, f_edge) => {
          w.push_u8(1)
          w.push_u32(c.0)
          write_edge(w, t)
          write_edge(w, f_edge)
        }
        @ir.Terminator::Return(vals) => {
          w.push_u8(2)
          w.push_u32(vals.length())
          for v in vals {
            w.push_u32(v.0)
          }
        }
        @ir.Terminator::Unreachable => w.push_u8(3)
      }
    }
  }
  w.to_bytes()
}

///|
pub fn decode_module(data : Bytes) -> Result[@ir.Module, String] {
  if data.length() < 9 {
    return Err("BVIR1 frame too short (\{data.length()} bytes)")
  }
  if data[0] != b'B' ||
    data[1] != b'V' ||
    data[2] != b'I' ||
    data[3] != b'R' ||
    data[4] != b'1' {
    return Err("invalid BVIR1 magic header")
  }
  let r = Reader::new(data)
  r.pos = 5
  let version = match r.read_u16() {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if version != 1 {
    return Err("unsupported BVIR1 version \{version}")
  }
  let _flags = match r.read_u16() {
    Ok(f) => f
    Err(e) => return Err(e)
  }
  let mod_name = match r.read_str() {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let nfuncs = match r.read_u32() {
    Ok(n) => n
    Err(e) => return Err(e)
  }
  if nfuncs < 0 || nfuncs > 100000 {
    return Err("function count out of bounds: \{nfuncs}")
  }
  let functions : Array[@ir.Function] = []
  for fidx in 0..<nfuncs {
    let fname = match r.read_str() {
      Ok(s) => s
      Err(e) => return Err(e)
    }
    let nparams = match r.read_u32() {
      Ok(n) => n
      Err(e) => return Err(e)
    }
    let params : Array[(@ir.ValId, @ir.Ty)] = []
    for _ in 0..<nparams {
      let vid = match r.read_u32() {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let ty = match read_ty(r) {
        Ok(t) => t
        Err(e) => return Err(e)
      }
      params.push((@ir.ValId(vid), ty))
    }
    let nrets = match r.read_u32() {
      Ok(n) => n
      Err(e) => return Err(e)
    }
    let ret_types : Array[@ir.Ty] = []
    for _ in 0..<nrets {
      match read_ty(r) {
        Ok(t) => ret_types.push(t)
        Err(e) => return Err(e)
      }
    }
    let nvals = match r.read_u32() {
      Ok(n) => n
      Err(e) => return Err(e)
    }
    let value_types : Array[@ir.Ty] = []
    for _ in 0..<nvals {
      match read_ty(r) {
        Ok(t) => value_types.push(t)
        Err(e) => return Err(e)
      }
    }
    let nops = match r.read_u32() {
      Ok(n) => n
      Err(e) => return Err(e)
    }
    let ops : Array[@ir.Op] = []
    for _ in 0..<nops {
      let oid = match r.read_u32() {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let kind = match read_op_kind(r) {
        Ok(k) => k
        Err(e) => return Err(e)
      }
      let noperands = match r.read_u32() {
        Ok(n) => n
        Err(e) => return Err(e)
      }
      let operands : Array[@ir.ValId] = []
      for _ in 0..<noperands {
        match r.read_u32() {
          Ok(u) => operands.push(@ir.ValId(u))
          Err(e) => return Err(e)
        }
      }
      let nres = match r.read_u32() {
        Ok(n) => n
        Err(e) => return Err(e)
      }
      let results : Array[@ir.ValId] = []
      let result_types : Array[@ir.Ty] = []
      for _ in 0..<nres {
        match r.read_u32() {
          Ok(rv) => results.push(@ir.ValId(rv))
          Err(e) => return Err(e)
        }
        match read_ty(r) {
          Ok(rt) => result_types.push(rt)
          Err(e) => return Err(e)
        }
      }
      ops.push({ id: @ir.OpId(oid), kind, operands, results, result_types })
    }
    let nblocks = match r.read_u32() {
      Ok(n) => n
      Err(e) => return Err(e)
    }
    let blocks : Array[@ir.Block] = []
    for _ in 0..<nblocks {
      let bid = match r.read_u32() {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let nbparams = match r.read_u32() {
        Ok(n) => n
        Err(e) => return Err(e)
      }
      let bparams : Array[(@ir.ValId, @ir.Ty)] = []
      for _ in 0..<nbparams {
        let vid = match r.read_u32() {
          Ok(v) => v
          Err(e) => return Err(e)
        }
        let ty = match read_ty(r) {
          Ok(t) => t
          Err(e) => return Err(e)
        }
        bparams.push((@ir.ValId(vid), ty))
      }
      let nbops = match r.read_u32() {
        Ok(n) => n
        Err(e) => return Err(e)
      }
      let bops : Array[@ir.OpId] = []
      for _ in 0..<nbops {
        match r.read_u32() {
          Ok(o) => bops.push(@ir.OpId(o))
          Err(e) => return Err(e)
        }
      }
      let ttag = match r.read_u8() {
        Ok(t) => t
        Err(e) => return Err(e)
      }
      let terminator = match ttag {
        0 =>
          match read_edge(r) {
            Ok(e) => @ir.Terminator::Jump(e)
            Err(e) => return Err(e)
          }
        1 => {
          let cond = match r.read_u32() {
            Ok(c) => @ir.ValId(c)
            Err(e) => return Err(e)
          }
          let te = match read_edge(r) {
            Ok(e) => e
            Err(e) => return Err(e)
          }
          let fe = match read_edge(r) {
            Ok(e) => e
            Err(e) => return Err(e)
          }
          @ir.Terminator::Branch(cond, te, fe)
        }
        2 => {
          let nr = match r.read_u32() {
            Ok(n) => n
            Err(e) => return Err(e)
          }
          let rvals : Array[@ir.ValId] = []
          for _ in 0..<nr {
            match r.read_u32() {
              Ok(rv) => rvals.push(@ir.ValId(rv))
              Err(e) => return Err(e)
            }
          }
          @ir.Terminator::Return(rvals)
        }
        3 => @ir.Terminator::Unreachable
        _ => return Err("unknown BVIR1 terminator tag \{ttag}")
      }
      blocks.push({ id: @ir.BlockId(bid), params: bparams, ops: bops, terminator })
    }
    functions.push({
      id: @ir.FuncId(fidx),
      name: fname,
      params,
      ret_types,
      blocks,
      ops,
      value_types,
    })
  }
  if r.pos != data.length() {
    return Err("trailing bytes in BVIR1 payload: \{data.length() - r.pos}")
  }
  Ok({ name: mod_name, functions })
}
