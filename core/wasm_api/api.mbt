// Browser WASM / WASM-GC / JS API for Beaver 2.0 IR Studio & Sandbox Verifier.
// Zero LLVM, zero BEAM, zero filesystem dependencies.

///|
#export_name("version")
pub fn version() -> String {
  "beaver-core/0.2.0 (moonbit)"
}

///|
#export_name("verify_and_analyze_bvir")
pub fn verify_and_analyze_bvir(data : Bytes, mask : Int) -> String {
  match @bvir.decode_module(data) {
    Err(e) => @diagnostics.error_json("bvir_decode_failed", e)
    Ok(m) => @diagnostics.analyze_module_json(m, mask)
  }
}

///|
#export_name("optimize_and_emit_llvm_from_bvir")
pub fn optimize_and_emit_llvm_from_bvir(data : Bytes) -> String {
  match @bvir.decode_module(data) {
    Err(e) => @diagnostics.error_json("bvir_decode_failed", e)
    Ok(m) => {
      let errs = @ir.verify_module(m)
      if errs.length() > 0 {
        return "{\"ok\":false,\"code\":\"ir_verify_failed\",\"stage\":\"core\",\"diagnostics\":" +
          @diagnostics.verify_errors_json(errs) +
          "}"
      }
      let (opt_m, rep) = @ssa.optimize_module(m)
      let ll = match @ir.emit_llvm_ir_checked(opt_m) {
        Ok(text) => text
        Err(e) => return @diagnostics.error_json("moonllvm_lowering_failed", e)
      }
      let mlir = @ir.emit_mlir_text(opt_m)
      "{\"ok\":true,\"folded_ops\":\{rep.folded_ops},\"removed_dead_ops\":\{rep.removed_dead_ops},\"llvm_ir\":" +
      @diagnostics.json_escape(ll) +
      ",\"mlir_text\":" +
      @diagnostics.json_escape(mlir) +
      "}"
    }
  }
}

///|
fn parse_abi_ty(s : String) -> Result[@ir.Ty, String] {
  match s {
    "void" => Ok(@ir.Ty::Void)
    "i1" => Ok(@ir.Ty::I1)
    "i8" => Ok(@ir.Ty::I8)
    "i16" => Ok(@ir.Ty::I16)
    "i32" => Ok(@ir.Ty::I32)
    "i64" => Ok(@ir.Ty::I64)
    "f32" => Ok(@ir.Ty::F32)
    "f64" => Ok(@ir.Ty::F64)
    "ptr" => Ok(@ir.Ty::Ptr)
    _ => Err("unknown ABI type '\{s}'")
  }
}

///|
fn trim_ascii(s : String) -> String {
  let len = s.length()
  let mut start = 0
  while start < len &&
        (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n') {
    start = start + 1
  }
  let mut stop = len
  while stop > start &&
        (
          s[stop - 1] == ' ' ||
          s[stop - 1] == '\t' ||
          s[stop - 1] == '\r' ||
          s[stop - 1] == '\n'
        ) {
    stop = stop - 1
  }
  let buf = StringBuilder()
  for i in start..<stop {
    buf.write_char(s[i].to_int().unsafe_to_char())
  }
  buf.to_string()
}

///|
fn split_fields_spec(spec : String) -> Result[Array[@abi.StructField], String] {
  let fields : Array[@abi.StructField] = []
  let mut i = 0
  let len = spec.length()
  while i < len {
    let seg_buf = StringBuilder()
    while i < len && spec[i] != ',' && spec[i] != ';' && spec[i] != '\n' {
      seg_buf.write_char(spec[i].to_int().unsafe_to_char())
      i = i + 1
    }
    i = i + 1
    let seg = trim_ascii(seg_buf.to_string())
    if seg.length() == 0 {
      continue
    }
    let mut colon = -1
    for j in 0..<seg.length() {
      if seg[j] == ':' {
        colon = j
        break
      }
    }
    if colon <= 0 || colon + 1 >= seg.length() {
      return Err("invalid field spec '\{seg}'; expected 'name:type'")
    }
    let name_buf = StringBuilder()
    for j in 0..<colon {
      name_buf.write_char(seg[j].to_int().unsafe_to_char())
    }
    let ty_buf = StringBuilder()
    for j in (colon + 1)..<seg.length() {
      ty_buf.write_char(seg[j].to_int().unsafe_to_char())
    }
    let fname = trim_ascii(name_buf.to_string())
    let tname = trim_ascii(ty_buf.to_string())
    match parse_abi_ty(tname) {
      Ok(ty) => fields.push({ name: fname, ty })
      Err(e) => return Err(e)
    }
  }
  Ok(fields)
}

///|
#export_name("abi_struct_json")
pub fn abi_struct_json(
  name : String,
  fields_spec : String,
  is_packed : Bool,
) -> String {
  match split_fields_spec(fields_spec) {
    Err(e) => @diagnostics.error_json("abi_parse_error", e)
    Ok(fields) =>
      match @abi.resolve_struct_layout(name, fields, is_packed) {
        Ok(layout) => @diagnostics.abi_layout_json(layout)
        Err(e) => @diagnostics.error_json("abi_error", e)
      }
  }
}

///|
#export_name("demo_abi_manifest_json")
pub fn demo_abi_manifest_json() -> String {
  abi_struct_json("BeaverKernelArgs", "data_ptr:ptr,len:i64,flags:i32,tag:i8", false)
}
