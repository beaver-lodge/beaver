///|
test "BVIR1 lossless roundtrip and corrupt frame rejection" {
  let m = @ir.Module::new("roundtrip_mod")
  let f = @ir.Function::new(
    @ir.FuncId(0),
    "add_poll",
    [@ir.Ty::I64, @ir.Ty::I64],
    [@ir.Ty::I64],
  )
  let bb0 = f.add_entry_block()
  let (_, c10) = f.push_op(bb0, @ir.OpKind::ConstInt(10L), [], [@ir.Ty::I64])
  let _ = f.push_op(bb0, @ir.OpKind::SafepointPoll(7), [], [])
  let (_, s1) = f.push_op(
    bb0,
    @ir.OpKind::Add,
    [f.params[0].0, f.params[1].0],
    [@ir.Ty::I64],
  )
  let (_, s2) = f.push_op(bb0, @ir.OpKind::Add, [s1[0], c10[0]], [@ir.Ty::I64])
  f.set_terminator(bb0, @ir.Terminator::Return([s2[0]]))
  m.functions.push(f)

  let encoded = encode_module(m)
  assert_true(encoded.length() > 20)
  match decode_module(encoded) {
    Err(e) => fail("unexpected decode failure: " + e)
    Ok(decoded) => assert_eq(decoded, m)
  }

  // Corrupt magic must be rejected cleanly
  let bad = Bytes::from_array([b'X', b'V', b'I', b'R', b'1', b'\x00', b'\x01', b'\x00', b'\x00'])
  match decode_module(bad) {
    Ok(_) => fail("expected bad magic failure")
    Err(msg) => assert_true(msg.contains("magic"))
  }

  // Truncated frame must be rejected cleanly
  let trunc = encoded[0:12].to_owned()
  match decode_module(trunc) {
    Ok(_) => fail("expected truncated frame failure")
    Err(_) => ()
  }
}
