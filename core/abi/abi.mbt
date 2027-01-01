// Beaver 2.0 L1 Single Source of Truth ABI / StructLayout / BitPack / KernelAbiSpec
// with deterministic 64-bit FNV-1a fingerprinting and multi-target codegen
// (LLVM IR, C11, Elixir, JS/WASM). Zero MLIR / LLVM / BEAM dependencies.

///|
#derive(Eq, Debug)
pub(all) struct StructField {
  name : String
  ty : @ir.Ty
}

///|
#derive(Eq, Debug)
pub(all) struct ResolvedField {
  name : String
  ty : @ir.Ty
  index : Int
  offset : Int
  size : Int
  align : Int
}

///|
#derive(Eq, Debug)
pub(all) struct StructLayout {
  name : String
  is_packed : Bool
  fields : Array[ResolvedField]
  total_size : Int
  align : Int
  fingerprint : UInt64
}

///|
#derive(Eq, Debug)
pub(all) struct BitField {
  name : String
  bit_offset : Int
  bit_width : Int
}

///|
#derive(Eq, Debug)
pub(all) struct BitPackSpec {
  name : String
  storage_bits : Int
  fields : Array[BitField]
  fingerprint : UInt64
}

///|
#derive(Eq, Debug)
pub(all) struct KernelAbiSpec {
  name : String
  params : Array[StructField]
  ret_ty : @ir.Ty
  fingerprint : UInt64
}

///|
pub fn fnv1a_64_bytes(bytes : Bytes) -> UInt64 {
  let mut hash : UInt64 = 0xcbf29ce484222325UL
  let prime : UInt64 = 0x00000100000001b3UL
  for i in 0..<bytes.length() {
    hash = hash ^ bytes[i].to_uint64()
    hash = hash * prime
  }
  hash
}

///|
pub fn fnv1a_64_str(s : String) -> UInt64 {
  let mut hash : UInt64 = 0xcbf29ce484222325UL
  let prime : UInt64 = 0x00000100000001b3UL
  for ch in s {
    let code = ch.to_int().to_uint64()
    hash = hash ^ (code & 0xffUL)
    hash = hash * prime
    if code > 0xffUL {
      hash = hash ^ ((code >> 8) & 0xffUL)
      hash = hash * prime
    }
  }
  hash
}

///|
pub fn hex_u64(v : UInt64) -> String {
  let digits = "0123456789abcdef"
  let buf = StringBuilder()
  for i in 0..<16 {
    let shift = (15 - i) * 4
    let nib = ((v >> shift) & 0xfUL).to_int()
    buf.write_char(digits[nib].to_int().unsafe_to_char())
  }
  buf.to_string()
}

///|
pub fn ty_size_align(ty : @ir.Ty) -> (Int, Int) {
  match ty {
    @ir.Ty::Void => (0, 1)
    @ir.Ty::I1 | @ir.Ty::I8 => (1, 1)
    @ir.Ty::I16 => (2, 2)
    @ir.Ty::I32 | @ir.Ty::F32 => (4, 4)
    @ir.Ty::I64 | @ir.Ty::F64 | @ir.Ty::Ptr => (8, 8)
    @ir.Ty::Struct(_) => (8, 8)
  }
}

///|
fn align_up(offset : Int, align : Int) -> Int {
  if align <= 1 {
    offset
  } else {
    let rem = offset % align
    if rem == 0 {
      offset
    } else {
      offset + (align - rem)
    }
  }
}

///|
pub fn resolve_struct_layout(
  name : String,
  fields : Array[StructField],
  is_packed : Bool,
) -> Result[StructLayout, String] {
  if fields.length() == 0 {
    return Err("StructLayout requires at least one field")
  }
  let seen : Map[String, Bool] = Map([])
  let resolved : Array[ResolvedField] = []
  let mut cursor = 0
  let mut max_align = 1
  let canonical = StringBuilder()
  canonical.write_string("struct:\{name}:packed=\{is_packed}:")

  for idx, f in fields {
    if seen.contains(f.name) {
      return Err("duplicate struct field '\{f.name}' in '\{name}'")
    }
    seen[f.name] = true
    let (sz, al) = ty_size_align(f.ty)
    let eff_align = if is_packed { 1 } else { al }
    if eff_align > max_align {
      max_align = eff_align
    }
    cursor = align_up(cursor, eff_align)
    resolved.push({
      name: f.name,
      ty: f.ty,
      index: idx,
      offset: cursor,
      size: sz,
      align: eff_align,
    })
    canonical.write_string("\{f.name}@\{cursor}:\{f.ty.llvm_name()};")
    cursor = cursor + sz
  }
  let total_size = if is_packed { cursor } else { align_up(cursor, max_align) }
  canonical.write_string("size=\{total_size}:align=\{max_align}")
  let fp = fnv1a_64_str(canonical.to_string())
  Ok({
    name,
    is_packed,
    fields: resolved,
    total_size,
    align: max_align,
    fingerprint: fp,
  })
}

///|
pub fn resolve_bitpack(
  name : String,
  storage_bits : Int,
  fields : Array[BitField],
) -> Result[BitPackSpec, String] {
  if storage_bits != 8 &&
    storage_bits != 16 &&
    storage_bits != 32 &&
    storage_bits != 64 {
    return Err("BitPack storage_bits must be 8, 16, 32, or 64")
  }
  let used : Array[Bool] = Array::make(storage_bits, false)
  let seen : Map[String, Bool] = Map([])
  let canonical = StringBuilder()
  canonical.write_string("bitpack:\{name}:u\{storage_bits}:")
  for f in fields {
    if seen.contains(f.name) {
      return Err("duplicate bitpack field '\{f.name}'")
    }
    seen[f.name] = true
    if f.bit_width <= 0 ||
      f.bit_offset < 0 ||
      f.bit_offset + f.bit_width > storage_bits {
      return Err(
        "bitpack field '\{f.name}' [\{f.bit_offset}..\{f.bit_offset + f.bit_width}) exceeds u\{storage_bits}",
      )
    }
    for b in f.bit_offset..<(f.bit_offset + f.bit_width) {
      if used[b] {
        return Err("bitpack field '\{f.name}' overlaps bit \{b}")
      }
      used[b] = true
    }
    canonical.write_string("\{f.name}@\{f.bit_offset}+\{f.bit_width};")
  }
  Ok({
    name,
    storage_bits,
    fields,
    fingerprint: fnv1a_64_str(canonical.to_string()),
  })
}

///|
pub fn resolve_kernel_abi(
  name : String,
  params : Array[StructField],
  ret_ty : @ir.Ty,
) -> KernelAbiSpec {
  let canonical = StringBuilder()
  canonical.write_string("kernel:\{name}(")
  for idx, p in params {
    if idx > 0 {
      canonical.write_string(",")
    }
    canonical.write_string("\{p.name}:\{p.ty.llvm_name()}")
  }
  canonical.write_string(")->\{ret_ty.llvm_name()}")
  { name, params, ret_ty, fingerprint: fnv1a_64_str(canonical.to_string()) }
}

///|
fn c_ty_name(ty : @ir.Ty) -> String {
  match ty {
    @ir.Ty::Void => "void"
    @ir.Ty::I1 => "uint8_t"
    @ir.Ty::I8 => "int8_t"
    @ir.Ty::I16 => "int16_t"
    @ir.Ty::I32 => "int32_t"
    @ir.Ty::I64 => "int64_t"
    @ir.Ty::F32 => "float"
    @ir.Ty::F64 => "double"
    @ir.Ty::Ptr => "void *"
    @ir.Ty::Struct(n) => "struct " + n + " *"
  }
}

///|
pub fn StructLayout::emit_llvm(self : StructLayout) -> String {
  let inner = self.fields.map(f => f.ty.llvm_name()).join(", ")
  let body = if self.is_packed { "<{ " + inner + " }>" } else { "{ " + inner + " }" }
  "; fingerprint: 0x\{hex_u64(self.fingerprint)} size=\{self.total_size} align=\{self.align}\n%struct.\{self.name} = type \{body}\n"
}

///|
pub fn StructLayout::emit_c11(self : StructLayout) -> String {
  let buf = StringBuilder()
  buf.write_string("/* beaver-core ABI fingerprint: 0x\{hex_u64(self.fingerprint)} */\n")
  buf.write_string("#define BEAVER_ABI_\{self.name}_FINGERPRINT 0x\{hex_u64(self.fingerprint)}ULL\n")
  let attr = if self.is_packed { " __attribute__((packed))" } else { "" }
  buf.write_string("typedef struct\{attr} {\n")
  for f in self.fields {
    buf.write_string("  \{c_ty_name(f.ty)} \{f.name}; /* offset=\{f.offset}, size=\{f.size} */\n")
  }
  buf.write_string("} \{self.name}_t;\n")
  buf.write_string(
    "_Static_assert(sizeof(\{self.name}_t) == \{self.total_size}, \"ABI size mismatch for \{self.name}_t\");\n",
  )
  buf.to_string()
}

///|
pub fn StructLayout::emit_elixir(self : StructLayout) -> String {
  let buf = StringBuilder()
  buf.write_string("defmodule Beaver.ABI.\{self.name} do\n")
  buf.write_string("  @fingerprint 0x\{hex_u64(self.fingerprint)}\n")
  buf.write_string("  def fingerprint, do: @fingerprint\n")
  buf.write_string("  def total_size, do: \{self.total_size}\n")
  buf.write_string("  def align, do: \{self.align}\n")
  buf.write_string("  def offsets do\n    %{\n")
  for idx, f in self.fields {
    let comma = if idx + 1 < self.fields.length() { "," } else { "" }
    buf.write_string("      \{f.name}: \{f.offset}\{comma}\n")
  }
  buf.write_string("    }\n  end\nend\n")
  buf.to_string()
}

///|
pub fn StructLayout::emit_js_wasm(self : StructLayout) -> String {
  let buf = StringBuilder()
  buf.write_string("export const \{self.name}_ABI = Object.freeze({\n")
  buf.write_string("  fingerprint: \"0x\{hex_u64(self.fingerprint)}\",\n")
  buf.write_string("  totalSize: \{self.total_size},\n")
  buf.write_string("  align: \{self.align},\n")
  buf.write_string("  fields: {\n")
  for f in self.fields {
    buf.write_string(
      "    \{f.name}: { index: \{f.index}, offset: \{f.offset}, size: \{f.size}, type: \"\{f.ty.llvm_name()}\" },\n",
    )
  }
  buf.write_string("  }\n});\n")
  buf.to_string()
}

///|
pub fn BitPackSpec::emit_c11(self : BitPackSpec) -> String {
  let cty = "uint\{self.storage_bits}_t"
  let buf = StringBuilder()
  buf.write_string("/* beaver-core BitPack fingerprint: 0x\{hex_u64(self.fingerprint)} */\n")
  buf.write_string("#define BEAVER_BITPACK_\{self.name}_FINGERPRINT 0x\{hex_u64(self.fingerprint)}ULL\n")
  for f in self.fields {
    let mask = if f.bit_width == 64 {
      "0xffffffffffffffffULL"
    } else {
      let m : UInt64 = (1UL << f.bit_width) - 1UL
      "0x\{hex_u64(m)}ULL"
    }
    buf.write_string(
      "static inline \{cty} \{self.name}_get_\{f.name}(\{cty} word) { return (\{cty})((word >> \{f.bit_offset}) & \{mask}); }\n",
    )
  }
  buf.to_string()
}
