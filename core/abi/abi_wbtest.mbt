///|
test "StructLayout computes alignment, padding, deterministic FNV-1a fingerprint, and multi-target codegen" {
  let res = resolve_struct_layout(
    "FrameHeader",
    [
      { name: "tag", ty: @ir.Ty::I8 },
      { name: "len", ty: @ir.Ty::I64 },
      { name: "flags", ty: @ir.Ty::I32 },
    ],
    false,
  )
  match res {
    Err(e) => fail(e)
    Ok(layout) => {
      assert_eq(layout.fields[0].offset, 0)
      assert_eq(layout.fields[1].offset, 8)
      assert_eq(layout.fields[2].offset, 16)
      assert_eq(layout.total_size, 24)
      assert_eq(layout.align, 8)
      // Deterministic fingerprint across repeated calls
      match
        resolve_struct_layout(
          "FrameHeader",
          [
            { name: "tag", ty: @ir.Ty::I8 },
            { name: "len", ty: @ir.Ty::I64 },
            { name: "flags", ty: @ir.Ty::I32 },
          ],
          false,
        ) {
        Ok(layout2) => assert_eq(layout.fingerprint, layout2.fingerprint)
        Err(e) => fail(e)
      }
      assert_true(layout.emit_llvm().contains("%struct.FrameHeader = type { i8, i64, i32 }"))
      assert_true(layout.emit_c11().contains("_Static_assert(sizeof(FrameHeader_t) == 24"))
      assert_true(layout.emit_elixir().contains("defmodule Beaver.ABI.FrameHeader"))
      assert_true(layout.emit_js_wasm().contains("export const FrameHeader_ABI"))
    }
  }
}

///|
test "BitPack rejects overlapping bits and emits C11 getters" {
  let bad = resolve_bitpack(
    "Bad",
    32,
    [
      { name: "a", bit_offset: 0, bit_width: 8 },
      { name: "b", bit_offset: 4, bit_width: 8 },
    ],
  )
  match bad {
    Ok(_) => fail("expected overlap error")
    Err(msg) => assert_true(msg.contains("overlaps"))
  }

  match
    resolve_bitpack(
      "TagWord",
      64,
      [
        { name: "kind", bit_offset: 0, bit_width: 4 },
        { name: "arity", bit_offset: 4, bit_width: 12 },
      ],
    ) {
    Err(e) => fail(e)
    Ok(spec) => {
      assert_true(spec.emit_c11().contains("TagWord_get_arity"))
      assert_true(spec.fingerprint != 0UL)
    }
  }
}
