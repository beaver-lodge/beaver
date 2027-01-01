// Zero-dependency ESM BVIR1 Binary IR encoder for Beaver 2.0 Browser IR Studio.
// Wire format matches `core/bvir/bvir.mbt` and `lib/beaver/core/bvir.ex`.

const MAGIC = new Uint8Array([0x42, 0x56, 0x49, 0x52, 0x31]); // "BVIR1"
const VERSION = 1;

export const TY = {
  void: 0,
  i1: 1,
  i8: 2,
  i16: 3,
  i32: 4,
  i64: 5,
  f32: 6,
  f64: 7,
  ptr: 8,
};

const SIMPLE_OP = {
  add: 3,
  sub: 4,
  mul: 5,
  sdiv: 6,
  srem: 7,
  band: 8,
  bor: 9,
  bxor: 10,
  cmp_eq: 11,
  cmp_lt: 12,
  cmp_le: 13,
  cmp_gt: 14,
  cmp_ge: 15,
  store: 20,
};

class Writer {
  constructor() {
    this.chunks = [];
    this.length = 0;
  }
  u8(v) {
    this.push(new Uint8Array([v & 0xff]));
  }
  u16(v) {
    this.push(new Uint8Array([(v >>> 8) & 0xff, v & 0xff]));
  }
  u32(v) {
    this.push(
      new Uint8Array([
        (v >>> 24) & 0xff,
        (v >>> 16) & 0xff,
        (v >>> 8) & 0xff,
        v & 0xff,
      ])
    );
  }
  i64(v) {
    const buf = new ArrayBuffer(8);
    new DataView(buf).setBigInt64(0, BigInt(v), false);
    this.push(new Uint8Array(buf));
  }
  str(s) {
    const bytes = new TextEncoder().encode(s);
    this.u32(bytes.length);
    this.push(bytes);
  }
  ty(t) {
    if (typeof t === "object" && t.struct) {
      this.u8(9);
      this.str(t.struct);
    } else {
      const tag = TY[t];
      if (tag === undefined) throw new Error(`Unknown BVIR1 type: ${t}`);
      this.u8(tag);
    }
  }
  push(bytes) {
    this.chunks.push(bytes);
    this.length += bytes.length;
  }
  finish() {
    const out = new Uint8Array(this.length);
    let off = 0;
    for (const c of this.chunks) {
      out.set(c, off);
      off += c.length;
    }
    return out;
  }
}

export function encodeModule(mod) {
  const w = new Writer();
  w.push(MAGIC);
  w.u16(VERSION);
  w.u16(0);
  w.str(mod.name);
  w.u32(mod.functions.length);

  for (const fn of mod.functions) {
    w.str(fn.name);
    w.u32(fn.params.length);
    for (const [vid, ty] of fn.params) {
      w.u32(vid);
      w.ty(ty);
    }
    w.u32(fn.ret_types.length);
    for (const ty of fn.ret_types) w.ty(ty);
    w.u32(fn.value_types.length);
    for (const ty of fn.value_types) w.ty(ty);

    w.u32(fn.ops.length);
    for (const op of fn.ops) {
      w.u32(op.id);
      encodeOpKind(w, op.kind);
      w.u32(op.operands.length);
      for (const id of op.operands) w.u32(id);
      w.u32(op.results.length);
      for (let i = 0; i < op.results.length; i++) {
        w.u32(op.results[i]);
        w.ty(op.result_types[i]);
      }
    }

    w.u32(fn.blocks.length);
    for (const blk of fn.blocks) {
      w.u32(blk.id);
      w.u32(blk.params.length);
      for (const [vid, ty] of blk.params) {
        w.u32(vid);
        w.ty(ty);
      }
      w.u32(blk.ops.length);
      for (const oid of blk.ops) w.u32(oid);
      encodeTerminator(w, blk.terminator);
    }
  }

  return w.finish();
}

function encodeOpKind(w, kind) {
  if (typeof kind === "string") {
    const tag = SIMPLE_OP[kind];
    if (tag === undefined) throw new Error(`Unknown BVIR1 op: ${kind}`);
    w.u8(tag);
    return;
  }
  switch (kind.op) {
    case "const_int":
      w.u8(1);
      w.i64(kind.value);
      return;
    case "const_bool":
      w.u8(2);
      w.u8(kind.value ? 1 : 0);
      return;
    case "call":
      w.u8(16);
      w.str(kind.callee);
      return;
    case "safepoint_poll":
      w.u8(17);
      w.u32(kind.site);
      return;
    case "alloca":
      w.u8(18);
      w.ty(kind.ty);
      return;
    case "load":
      w.u8(19);
      w.ty(kind.ty);
      return;
    case "custom":
      w.u8(21);
      w.str(kind.name);
      return;
    default:
      throw new Error(`Unknown structured op kind: ${JSON.stringify(kind)}`);
  }
}

function encodeTerminator(w, term) {
  switch (term.kind) {
    case "jump":
      w.u8(0);
      encodeEdge(w, term.target, term.args || []);
      return;
    case "branch":
      w.u8(1);
      w.u32(term.cond);
      encodeEdge(w, term.true_target, term.true_args || []);
      encodeEdge(w, term.false_target, term.false_args || []);
      return;
    case "return":
      w.u8(2);
      w.u32(term.values.length);
      for (const v of term.values) w.u32(v);
      return;
    case "unreachable":
      w.u8(3);
      return;
    default:
      throw new Error(`Unknown terminator: ${JSON.stringify(term)}`);
  }
}

function encodeEdge(w, target, args) {
  w.u32(target);
  w.u32(args.length);
  for (const a of args) w.u32(a);
}

export const PRESETS = {
  const_fold_dce: {
    label: "Constant Fold + DCE + Safepoints",
    description:
      "Computes (10 + 20) * 2 + x with a dead branch computation and a GC safepoint poll.",
    module: {
      name: "studio_const_fold",
      functions: [
        {
          name: "affine_add",
          params: [[0, "i64"]],
          ret_types: ["i64"],
          value_types: ["i64", "i64", "i64", "i64", "i64", "i64", "i64", "i64"],
          ops: [
            { id: 0, kind: { op: "const_int", value: 10 }, operands: [], results: [1], result_types: ["i64"] },
            { id: 1, kind: { op: "const_int", value: 20 }, operands: [], results: [2], result_types: ["i64"] },
            { id: 2, kind: "add", operands: [1, 2], results: [3], result_types: ["i64"] },
            { id: 3, kind: { op: "const_int", value: 2 }, operands: [], results: [4], result_types: ["i64"] },
            { id: 4, kind: "mul", operands: [3, 4], results: [5], result_types: ["i64"] },
            { id: 5, kind: "mul", operands: [0, 2], results: [6], result_types: ["i64"] }, // dead!
            { id: 6, kind: { op: "safepoint_poll", site: 0 }, operands: [0, 5], results: [], result_types: [] },
            { id: 7, kind: "add", operands: [0, 5], results: [7], result_types: ["i64"] },
          ],
          blocks: [
            {
              id: 0,
              params: [[0, "i64"]],
              ops: [0, 1, 2, 3, 4, 5, 6, 7],
              terminator: { kind: "return", values: [7] },
            },
          ],
        },
      ],
    },
  },
  diamond_cfg: {
    label: "Diamond CFG + Dominators + Liveness",
    description:
      "4-block diamond CFG comparing x < 100 and merging through a block parameter.",
    module: {
      name: "studio_diamond_cfg",
      functions: [
        {
          name: "clamp_step",
          params: [[0, "i64"]],
          ret_types: ["i64"],
          value_types: ["i64", "i64", "i1", "i64", "i64", "i64", "i64", "i64"],
          ops: [
            { id: 0, kind: { op: "const_int", value: 100 }, operands: [], results: [1], result_types: ["i64"] },
            { id: 1, kind: "cmp_lt", operands: [0, 1], results: [2], result_types: ["i1"] },
            { id: 2, kind: { op: "const_int", value: 1 }, operands: [], results: [3], result_types: ["i64"] },
            { id: 3, kind: "add", operands: [0, 3], results: [4], result_types: ["i64"] },
            { id: 4, kind: { op: "const_int", value: 2 }, operands: [], results: [5], result_types: ["i64"] },
            { id: 5, kind: "sub", operands: [0, 5], results: [6], result_types: ["i64"] },
          ],
          blocks: [
            {
              id: 0,
              params: [[0, "i64"]],
              ops: [0, 1],
              terminator: { kind: "branch", cond: 2, true_target: 1, true_args: [], false_target: 2, false_args: [] },
            },
            {
              id: 1,
              params: [],
              ops: [2, 3],
              terminator: { kind: "jump", target: 3, args: [4] },
            },
            {
              id: 2,
              params: [],
              ops: [4, 5],
              terminator: { kind: "jump", target: 3, args: [6] },
            },
            {
              id: 3,
              params: [[7, "i64"]],
              ops: [],
              terminator: { kind: "return", values: [7] },
            },
          ],
        },
      ],
    },
  },
};
