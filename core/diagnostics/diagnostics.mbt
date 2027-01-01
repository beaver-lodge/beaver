// Structured JSON diagnostics & analysis summary serialization (`beaver/core/diagnostics`).

///|
pub fn json_escape(s : String) -> String {
  let buf = StringBuilder()
  buf.write_char('"')
  for ch in s {
    match ch {
      '"' => buf.write_string("\\\"")
      '\\' => buf.write_string("\\\\")
      '\n' => buf.write_string("\\n")
      '\r' => buf.write_string("\\r")
      '\t' => buf.write_string("\\t")
      _ => buf.write_char(ch)
    }
  }
  buf.write_char('"')
  buf.to_string()
}

///|
pub fn json_int_array(xs : Array[Int]) -> String {
  "[" + xs.map(x => "\{x}").join(",") + "]"
}

///|
pub fn error_json(code : String, message : String) -> String {
  "{\"ok\":false,\"code\":" +
  json_escape(code) +
  ",\"stage\":\"core\",\"message\":" +
  json_escape(message) +
  "}"
}

///|
pub fn verify_errors_json(errs : Array[@ir.VerifyError]) -> String {
  let items = errs.map(e => {
    "{\"func\":" +
    json_escape(e.func_name) +
    ",\"block\":\{e.block_id},\"op\":\{e.op_id},\"code\":" +
    json_escape(e.code) +
    ",\"message\":" +
    json_escape(e.message) +
    "}"
  })
  "[" + items.join(",") + "]"
}

///|
pub fn analyze_module_json(m : @ir.Module, mask : Int) -> String {
  let errs = @ir.verify_module(m)
  if errs.length() > 0 {
    return "{\"ok\":false,\"code\":\"ir_verify_failed\",\"stage\":\"core\",\"message\":\"module verification failed\",\"diagnostics\":" +
      verify_errors_json(errs) +
      "}"
  }
  let fn_summaries : Array[String] = []
  for f in m.functions {
    let cfg = @ssa.compute_cfg(f)
    let buf = StringBuilder()
    buf.write_string("{\"name\":")
    buf.write_string(json_escape(f.name))
    buf.write_string(",\"blocks\":\{f.blocks.length()},\"ops\":\{f.ops.length()},\"values\":\{f.value_types.length()}")
    if (mask & 1) != 0 {
      buf.write_string(",\"rpo\":")
      buf.write_string(json_int_array(cfg.rpo))
    }
    if (mask & 2) != 0 {
      let dom = @ssa.compute_dominators(f, cfg)
      buf.write_string(",\"idom\":")
      buf.write_string(json_int_array(dom.idom))
    }
    if (mask & 4) != 0 {
      let live = @ssa.compute_liveness(f, cfg)
      let ins = live.live_in.map(json_int_array).join(",")
      let outs = live.live_out.map(json_int_array).join(",")
      buf.write_string(",\"live_in\":[\{ins}],\"live_out\":[\{outs}]")
    }
    if (mask & 8) != 0 {
      let facts = @ssa.analyze_constants(f, cfg)
      let mut const_cnt = 0
      for fct in facts {
        match fct {
          @ssa.ValueFact::IntRange(lo, hi) =>
            if lo == hi {
              const_cnt = const_cnt + 1
            }
          @ssa.ValueFact::BoolConst(_) => const_cnt = const_cnt + 1
          _ => ()
        }
      }
      buf.write_string(",\"known_constants\":\{const_cnt}")
    }
    if (mask & 16) != 0 {
      let sp = @ssa.plan_safepoints(f)
      let sites = sp.sites
        .map(s => {
          "{\"site_id\":\{s.site_id},\"block\":\{s.block_id},\"live_values\":" +
          json_int_array(s.live_values) +
          "}"
        })
        .join(",")
      buf.write_string(
        ",\"safepoints\":{\"frame_size\":\{sp.frame_size},\"sites\":[\{sites}]}",
      )
    }
    buf.write_string("}")
    fn_summaries.push(buf.to_string())
  }
  "{\"ok\":true,\"module\":" +
  json_escape(m.name) +
  ",\"diagnostics\":[],\"functions\":[" +
  fn_summaries.join(",") +
  "]}"
}

///|
pub fn abi_layout_json(layout : @abi.StructLayout) -> String {
  let fields = layout.fields
    .map(f => {
      "{\"name\":" +
      json_escape(f.name) +
      ",\"index\":\{f.index},\"offset\":\{f.offset},\"size\":\{f.size},\"align\":\{f.align},\"llvm_type\":" +
      json_escape(f.ty.llvm_name()) +
      "}"
    })
    .join(",")
  "{\"ok\":true,\"name\":" +
  json_escape(layout.name) +
  ",\"packed\":" +
  (if layout.is_packed { "true" } else { "false" }) +
  ",\"total_size\":\{layout.total_size},\"align\":\{layout.align},\"fingerprint\":" +
  json_escape("0x" + @abi.hex_u64(layout.fingerprint)) +
  ",\"fields\":[\{fields}],\"llvm\":" +
  json_escape(layout.emit_llvm()) +
  ",\"c11\":" +
  json_escape(layout.emit_c11()) +
  ",\"elixir\":" +
  json_escape(layout.emit_elixir()) +
  ",\"js_wasm\":" +
  json_escape(layout.emit_js_wasm()) +
  "}"
}
