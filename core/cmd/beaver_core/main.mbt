// Standalone CLI and `{:packet, 4}` Out-of-Proc Resident Worker for Beaver 2.0 L1 (`beaver-core`).
// Zero LLVM, zero MLIR, zero BEAM dependencies.

///|
extern "C" fn read_frame_ffi() -> Bytes = "bvr_stdio_read_frame"

///|
#borrow(data)
extern "C" fn write_frame_ffi(data : Bytes) -> Int = "bvr_stdio_write_frame"

///|
#borrow(data)
extern "C" fn write_raw_ffi(data : Bytes) -> Int = "bvr_stdio_write_raw"

///|
fn bytes_to_hex(data : Bytes) -> String {
  let digits = "0123456789abcdef"
  let buf = StringBuilder()
  for i in 0..<data.length() {
    let b = data[i].to_int()
    buf.write_char(digits[(b >> 4) & 0xf].to_int().unsafe_to_char())
    buf.write_char(digits[b & 0xf].to_int().unsafe_to_char())
  }
  buf.to_string()
}

///|
fn read_u32_be(data : Bytes, off : Int) -> Result[Int, String] {
  if off + 4 > data.length() {
    return Err("truncated u32 at offset \{off}")
  }
  let v = (data[off].to_int() << 24) |
    (data[off + 1].to_int() << 16) |
    (data[off + 2].to_int() << 8) |
    data[off + 3].to_int()
  Ok(v)
}

///|
fn decode_ty_tag(tag : Int) -> Result[@ir.Ty, String] {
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
    _ => Err("unknown ABI type tag \{tag}")
  }
}

///|
fn handle_abi_struct(frame : Bytes) -> String {
  if frame.length() < 6 {
    return @diagnostics.error_json("invalid_frame", "truncated abi_struct frame")
  }
  let is_packed = frame[1].to_int() != 0
  let name_len = match read_u32_be(frame, 2) {
    Ok(n) => n
    Err(e) => return @diagnostics.error_json("invalid_frame", e)
  }
  if name_len < 0 || 6 + name_len + 4 > frame.length() {
    return @diagnostics.error_json("invalid_frame", "struct name exceeds frame")
  }
  let name = @utf8.decode_lossy(frame[6:6 + name_len].to_owned())
  let mut pos = 6 + name_len
  let nfields = match read_u32_be(frame, pos) {
    Ok(n) => n
    Err(e) => return @diagnostics.error_json("invalid_frame", e)
  }
  pos = pos + 4
  let fields : Array[@abi.StructField] = []
  for _ in 0..<nfields {
    let flen = match read_u32_be(frame, pos) {
      Ok(n) => n
      Err(e) => return @diagnostics.error_json("invalid_frame", e)
    }
    pos = pos + 4
    if flen < 0 || pos + flen + 1 > frame.length() {
      return @diagnostics.error_json("invalid_frame", "field entry exceeds frame")
    }
    let fname = @utf8.decode_lossy(frame[pos:pos + flen].to_owned())
    pos = pos + flen
    let ty = match decode_ty_tag(frame[pos].to_int()) {
      Ok(t) => t
      Err(e) => return @diagnostics.error_json("invalid_arg", e)
    }
    pos = pos + 1
    fields.push({ name: fname, ty })
  }
  match @abi.resolve_struct_layout(name, fields, is_packed) {
    Ok(layout) => @diagnostics.abi_layout_json(layout)
    Err(e) => @diagnostics.error_json("invalid_arg", e)
  }
}

///|
fn handle_frame(frame : Bytes) -> String {
  if frame.length() == 0 {
    return @diagnostics.error_json("invalid_frame", "empty frame")
  }
  let op = frame[0].to_int()
  match op {
    1 =>
      "{\"ok\":true,\"pong\":true,\"version\":\"beaver-core/0.2.0 (moonbit)\"}"
    2 => {
      // op 2: bvr_verify_and_analyze(mask: u32, bvir_bytes)
      let mask = match read_u32_be(frame, 1) {
        Ok(m) => m
        Err(e) => return @diagnostics.error_json("invalid_frame", e)
      }
      let bvir = frame[5:frame.length()].to_owned()
      match @bvir.decode_module(bvir) {
        Err(e) => @diagnostics.error_json("bvir_decode_failed", e)
        Ok(m) => @diagnostics.analyze_module_json(m, mask)
      }
    }
    3 => {
      // op 3: bvr_transform(flags: u32, bvir_bytes)
      let _flags = match read_u32_be(frame, 1) {
        Ok(f) => f
        Err(e) => return @diagnostics.error_json("invalid_frame", e)
      }
      let bvir = frame[5:frame.length()].to_owned()
      match @bvir.decode_module(bvir) {
        Err(e) => @diagnostics.error_json("bvir_decode_failed", e)
        Ok(m) => {
          let errs = @ir.verify_module(m)
          if errs.length() > 0 {
            return "{\"ok\":false,\"code\":\"ir_verify_failed\",\"stage\":\"core\",\"message\":\"module verification failed\",\"diagnostics\":" +
              @diagnostics.verify_errors_json(errs) +
              "}"
          }
          let (opt_m, rep) = @ssa.optimize_module(m)
          let out_bvir = @bvir.encode_module(opt_m)
          "{\"ok\":true,\"folded_ops\":\{rep.folded_ops},\"removed_dead_ops\":\{rep.removed_dead_ops},\"bvir_hex\":" +
          @diagnostics.json_escape(bytes_to_hex(out_bvir)) +
          ",\"diagnostics\":[]}"
        }
      }
    }
    4 => {
      // op 4: bvr_emit_llvm_ir(optimize: u8, bvir_bytes)
      if frame.length() < 2 {
        return @diagnostics.error_json("invalid_frame", "truncated emit_llvm_ir frame")
      }
      let should_opt = frame[1].to_int() != 0
      let bvir = frame[2:frame.length()].to_owned()
      match @bvir.decode_module(bvir) {
        Err(e) => @diagnostics.error_json("bvir_decode_failed", e)
        Ok(m) => {
          let errs = @ir.verify_module(m)
          if errs.length() > 0 {
            return "{\"ok\":false,\"code\":\"ir_verify_failed\",\"stage\":\"core\",\"message\":\"module verification failed\",\"diagnostics\":" +
              @diagnostics.verify_errors_json(errs) +
              "}"
          }
          let (final_m, rep) = if should_opt {
            @ssa.optimize_module(m)
          } else {
            (m, { folded_ops: 0, removed_dead_ops: 0 })
          }
          let ll = match @ir.emit_llvm_ir_checked(final_m) {
            Ok(text) => text
            Err(e) => return @diagnostics.error_json("moonllvm_lowering_failed", e)
          }
          "{\"ok\":true,\"folded_ops\":\{rep.folded_ops},\"removed_dead_ops\":\{rep.removed_dead_ops},\"functions\":\{final_m.functions.length()},\"llvm_ir\":" +
          @diagnostics.json_escape(ll) +
          "}"
        }
      }
    }
    5 => {
      // op 5: bvr_emit_mlir_text(optimize: u8, bvir_bytes)
      if frame.length() < 2 {
        return @diagnostics.error_json("invalid_frame", "truncated emit_mlir_text frame")
      }
      let should_opt = frame[1].to_int() != 0
      let bvir = frame[2:frame.length()].to_owned()
      match @bvir.decode_module(bvir) {
        Err(e) => @diagnostics.error_json("bvir_decode_failed", e)
        Ok(m) => {
          let errs = @ir.verify_module(m)
          if errs.length() > 0 {
            return "{\"ok\":false,\"code\":\"ir_verify_failed\",\"stage\":\"core\",\"message\":\"module verification failed\",\"diagnostics\":" +
              @diagnostics.verify_errors_json(errs) +
              "}"
          }
          let (final_m, _) = if should_opt {
            @ssa.optimize_module(m)
          } else {
            (m, { folded_ops: 0, removed_dead_ops: 0 })
          }
          let mlir = @ir.emit_mlir_text(final_m)
          "{\"ok\":true,\"mlir_text\":" + @diagnostics.json_escape(mlir) + "}"
        }
      }
    }
    6 => handle_abi_struct(frame)
    _ => @diagnostics.error_json("invalid_op", "unknown beaver-core opcode \{op}")
  }
}

///|
fn run_worker() -> Unit {
  while true {
    let frame = read_frame_ffi()
    if frame.length() == 0 {
      break
    }
    let resp = handle_frame(frame)
    let encoded = @utf8.encode(resp)
    if write_frame_ffi(encoded) != 0 {
      break
    }
  }
}

///|
fn main {
  let args = @env.args()
  if args.length() >= 2 && args[1] == "--worker" {
    run_worker()
    return
  }
  if args.length() >= 2 && args[1] == "version" {
    let _ = write_raw_ffi(@utf8.encode("beaver-core 0.2.0 (moonbit)\n"))
    return
  }
  if args.length() >= 2 && args[1] == "abi-demo" {
    match
      @abi.resolve_struct_layout(
        "BeaverKernelArgs",
        [
          { name: "data_ptr", ty: @ir.Ty::Ptr },
          { name: "len", ty: @ir.Ty::I64 },
          { name: "flags", ty: @ir.Ty::I32 },
        ],
        false,
      ) {
      Ok(layout) => {
        let _ = write_raw_ffi(@utf8.encode(@diagnostics.abi_layout_json(layout) + "\n"))
      }
      Err(e) => {
        let _ = write_raw_ffi(@utf8.encode(@diagnostics.error_json("abi_error", e) + "\n"))
      }
    }
    return
  }
  let _ = write_raw_ffi(
    @utf8.encode("Usage: beaver_core [--worker | version | abi-demo]\n"),
  )
}
