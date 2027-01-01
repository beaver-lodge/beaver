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
      let ll = @ir.emit_llvm_ir(opt_m)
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
#export_name("demo_abi_manifest_json")
pub fn demo_abi_manifest_json() -> String {
  match
    @abi.resolve_struct_layout(
      "BeaverKernelArgs",
      [
        { name: "data_ptr", ty: @ir.Ty::Ptr },
        { name: "len", ty: @ir.Ty::I64 },
        { name: "flags", ty: @ir.Ty::I32 },
        { name: "tag", ty: @ir.Ty::I8 },
      ],
      false,
    ) {
    Ok(layout) => @diagnostics.abi_layout_json(layout)
    Err(e) => @diagnostics.error_json("abi_error", e)
  }
}
