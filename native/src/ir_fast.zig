const std = @import("std");
const kinda = @import("kinda");
const beam = kinda.beam;
const e = kinda.erl_nif;
const prelude = @import("prelude.zig");
const c = prelude.c;
const m = @import("mlir_capi.zig");
const string_ref = @import("string_ref.zig");

// Pre-interned global Erlang atoms initialized once during nif_load so hot
// IR inspection calls perform zero atom table lookups.
var atom_struct: beam.term = 0;
var atom_ref: beam.term = 0;
var atom_nil: beam.term = 0;
var atom_true: beam.term = 0;
var atom_false: beam.term = 0;
var atom_unit: beam.term = 0;
var atom_ok: beam.term = 0;
var atom_all: beam.term = 0;
var atom_unsupported: beam.term = 0;

var atom_mod_op: beam.term = 0;
var atom_mod_blk: beam.term = 0;
var atom_mod_val: beam.term = 0;
var atom_mod_attr: beam.term = 0;
var atom_mod_type: beam.term = 0;
var atom_mod_reg: beam.term = 0;
var atom_mod_op_operand: beam.term = 0;

var atom_k_operation: beam.term = 0;
var atom_k_block: beam.term = 0;
var atom_k_value: beam.term = 0;
var atom_k_attribute: beam.term = 0;
var atom_k_type: beam.term = 0;
var atom_k_region: beam.term = 0;
var atom_k_module: beam.term = 0;
var atom_k_op_operand: beam.term = 0;
var atom_k_symbol_table: beam.term = 0;
var atom_k_location: beam.term = 0;
var atom_k_context: beam.term = 0;
var atom_k_dialect: beam.term = 0;
var atom_k_dialect_registry: beam.term = 0;
var atom_k_execution_engine: beam.term = 0;
var atom_k_dynamic_op_definition: beam.term = 0;
var atom_k_identifier: beam.term = 0;

pub fn init(env: beam.env) void {
    atom_struct = beam.make_atom(env, "__struct__");
    atom_ref = beam.make_atom(env, "ref");
    atom_nil = beam.make_atom(env, "nil");
    atom_true = beam.make_atom(env, "true");
    atom_false = beam.make_atom(env, "false");
    atom_unit = beam.make_atom(env, "unit");
    atom_ok = beam.make_atom(env, "ok");
    atom_all = beam.make_atom(env, "all");
    atom_unsupported = beam.make_atom(env, "__beaver_unsupported_attr__");

    atom_mod_op = beam.make_atom(env, "Elixir.Beaver.MLIR.Operation");
    atom_mod_blk = beam.make_atom(env, "Elixir.Beaver.MLIR.Block");
    atom_mod_val = beam.make_atom(env, "Elixir.Beaver.MLIR.Value");
    atom_mod_attr = beam.make_atom(env, "Elixir.Beaver.MLIR.Attribute");
    atom_mod_type = beam.make_atom(env, "Elixir.Beaver.MLIR.Type");
    atom_mod_reg = beam.make_atom(env, "Elixir.Beaver.MLIR.Region");
    atom_mod_op_operand = beam.make_atom(env, "Elixir.Beaver.MLIR.OpOperand");

    atom_k_operation = beam.make_atom(env, "operation");
    atom_k_block = beam.make_atom(env, "block");
    atom_k_value = beam.make_atom(env, "value");
    atom_k_attribute = beam.make_atom(env, "attribute");
    atom_k_type = beam.make_atom(env, "type");
    atom_k_region = beam.make_atom(env, "region");
    atom_k_module = beam.make_atom(env, "module");
    atom_k_op_operand = beam.make_atom(env, "op_operand");
    atom_k_symbol_table = beam.make_atom(env, "symbol_table");
    atom_k_location = beam.make_atom(env, "location");
    atom_k_context = beam.make_atom(env, "context");
    atom_k_dialect = beam.make_atom(env, "dialect");
    atom_k_dialect_registry = beam.make_atom(env, "dialect_registry");
    atom_k_execution_engine = beam.make_atom(env, "execution_engine");
    atom_k_dynamic_op_definition = beam.make_atom(env, "dynamic_op_definition");
    atom_k_identifier = beam.make_atom(env, "identifier");
}

inline fn makeBool(b: bool) beam.term {
    return if (b) atom_true else atom_false;
}

inline fn makeStruct(env: beam.env, mod_atom: beam.term, res_term: beam.term) !beam.term {
    var keys = [_]beam.term{ atom_struct, atom_ref };
    var vals = [_]beam.term{ mod_atom, res_term };
    var out: beam.term = undefined;
    if (0 == kinda.nifApi("enif_make_map_from_arrays")(env, &keys, &vals, 2, &out)) {
        return error.MakeStructFailed;
    }
    return out;
}

inline fn makeOp(env: beam.env, op: m.Operation.T) !beam.term {
    return makeStruct(env, atom_mod_op, try m.Operation.resource.make(env, op));
}

inline fn makeBlock(env: beam.env, blk: m.Block.T) !beam.term {
    return makeStruct(env, atom_mod_blk, try m.Block.resource.make(env, blk));
}

inline fn makeValue(env: beam.env, val: m.Value.T) !beam.term {
    return makeStruct(env, atom_mod_val, try m.Value.resource.make(env, val));
}

inline fn makeAttr(env: beam.env, attr: m.Attribute.T) !beam.term {
    return makeStruct(env, atom_mod_attr, try m.Attribute.resource.make(env, attr));
}

inline fn makeType(env: beam.env, ty: m.Type.T) !beam.term {
    return makeStruct(env, atom_mod_type, try m.Type.resource.make(env, ty));
}

inline fn makeOpOperand(env: beam.env, use: m.OpOperand.T) !beam.term {
    return makeStruct(env, atom_mod_op_operand, try m.OpOperand.resource.make(env, use));
}

inline fn strRefSlice(sr: m.StringRef.T) []const u8 {
    if (sr.length == 0 or sr.data == null) return &.{};
    return sr.data[0..@intCast(sr.length)];
}

pub fn value_identity(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const v = try m.Value.resource.fetch(env, args[0]);
    return beam.make_u64(env, @intFromPtr(v.ptr));
}

pub fn block_identity(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const b = try m.Block.resource.fetch(env, args[0]);
    return beam.make_u64(env, @intFromPtr(b.ptr));
}

pub fn op_identity(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    return beam.make_u64(env, @intFromPtr(op.ptr));
}

pub fn context_identity(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const ctx = try m.Context.resource.fetch(env, args[0]);
    return beam.make_u64(env, @intFromPtr(ctx.ptr));
}

pub fn op_name(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const sr = c.mlirIdentifierStr(c.mlirOperationGetName(op));
    return beam.make_slice(env, strRefSlice(sr));
}

pub fn value_is_result(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const v = try m.Value.resource.fetch(env, args[0]);
    return makeBool(c.mlirValueIsAOpResult(v));
}

pub fn value_is_argument(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const v = try m.Value.resource.fetch(env, args[0]);
    return makeBool(c.mlirValueIsABlockArgument(v));
}

pub fn value_owner(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const v = try m.Value.resource.fetch(env, args[0]);
    if (!c.mlirValueIsAOpResult(v)) return atom_nil;
    return makeOp(env, c.mlirOpResultGetOwner(v));
}

pub fn value_owner_block(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const v = try m.Value.resource.fetch(env, args[0]);
    if (!c.mlirValueIsABlockArgument(v)) return atom_nil;
    return makeBlock(env, c.mlirBlockArgumentGetOwner(v));
}

pub fn value_parent_block(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const v = try m.Value.resource.fetch(env, args[0]);
    if (c.mlirValueIsAOpResult(v)) {
        const blk = c.mlirOperationGetBlock(c.mlirOpResultGetOwner(v));
        if (blk.ptr == null) return atom_nil;
        return makeBlock(env, blk);
    }
    return makeBlock(env, c.mlirBlockArgumentGetOwner(v));
}

fn formatTypeFast(env: beam.env, ty: m.Type.T) !beam.term {
    if (c.mlirTypeIsAInteger(ty) and c.mlirIntegerTypeIsSignless(ty)) {
        const w = c.mlirIntegerTypeGetWidth(ty);
        switch (w) {
            1 => return beam.make_slice(env, "i1"),
            8 => return beam.make_slice(env, "i8"),
            16 => return beam.make_slice(env, "i16"),
            32 => return beam.make_slice(env, "i32"),
            64 => return beam.make_slice(env, "i64"),
            else => {},
        }
    }
    if (c.mlirTypeIsADynamicType(ty) and c.mlirDynamicTypeGetNumParams(ty) == 0) {
        const ns = strRefSlice(c.mlirDialectGetNamespace(c.mlirTypeGetDialect(ty)));
        const nm = strRefSlice(c.mlirDynamicTypeDefinitionGetName(c.mlirDynamicTypeGetTypeDef(ty)));
        if (ns.len + nm.len + 2 <= 128) {
            var stack_buf: [128]u8 = undefined;
            stack_buf[0] = '!';
            @memcpy(stack_buf[1 .. 1 + ns.len], ns);
            stack_buf[1 + ns.len] = '.';
            @memcpy(stack_buf[2 + ns.len .. 2 + ns.len + nm.len], nm);
            return beam.make_slice(env, stack_buf[0 .. 2 + ns.len + nm.len]);
        }
    }
    var buffer = string_ref.TextBuffer.init(beam.allocator);
    defer buffer.deinit();
    c.mlirTypePrint(ty, string_ref.collectStringRef, &buffer);
    return beam.make_slice(env, buffer.items);
}

pub fn value_type_string(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const v = try m.Value.resource.fetch(env, args[0]);
    return formatTypeFast(env, c.mlirValueGetType(v));
}

pub fn type_to_string_fast(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const ty = try m.Type.resource.fetch(env, args[0]);
    if (ty.ptr == null) return error.NullPointerFound;
    return formatTypeFast(env, ty);
}

pub fn type_is_dynamic_named(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const ty = try m.Type.resource.fetch(env, args[0]);
    if (!c.mlirTypeIsADynamicType(ty)) return atom_false;
    const expected_ns = try beam.get_binary(env, args[1]);
    const expected_name = try beam.get_binary(env, args[2]);
    const nm = strRefSlice(c.mlirDynamicTypeDefinitionGetName(c.mlirDynamicTypeGetTypeDef(ty)));
    if (!std.mem.eql(u8, nm, expected_name.data[0..expected_name.size])) return atom_false;
    const ns = strRefSlice(c.mlirDialectGetNamespace(c.mlirTypeGetDialect(ty)));
    return makeBool(std.mem.eql(u8, ns, expected_ns.data[0..expected_ns.size]));
}

pub fn type_parse(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const ctx = try m.Context.resource.fetch(env, args[0]);
    const sr = try string_ref.get_binary_as_string_ref(env, args[1]);
    const ty = c.mlirTypeParseGet(ctx, sr);
    if (ty.ptr == null) return atom_nil;
    return makeType(env, ty);
}

pub fn string_attr(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const ctx = try m.Context.resource.fetch(env, args[0]);
    const sr = try string_ref.get_binary_as_string_ref(env, args[1]);
    return makeAttr(env, c.mlirStringAttrGet(ctx, sr));
}

inline fn lookupOpAttr(op: m.Operation.T, sr: m.StringRef.T) m.Attribute.T {
    const inh = c.beaverOperationGetInherentAttributeByName(op, sr);
    if (inh.ptr != null) return inh;
    return c.mlirOperationGetDiscardableAttributeByName(op, sr);
}

fn decodeAttrValue(env: beam.env, attr: m.Attribute.T) !beam.term {
    if (c.mlirAttributeIsAType(attr)) {
        return makeType(env, c.mlirTypeAttrGetValue(attr));
    }
    if (c.mlirAttributeIsAString(attr)) {
        return beam.make_slice(env, strRefSlice(c.mlirStringAttrGetValue(attr)));
    }
    // Check bool BEFORE integer because MLIR BoolAttr is an i1 IntegerAttr.
    if (c.mlirAttributeIsABool(attr)) {
        return makeBool(c.mlirBoolAttrGetValue(attr));
    }
    if (c.mlirAttributeIsAInteger(attr)) {
        return kinda.nifApi("enif_make_int64")(env, c.mlirIntegerAttrGetValueInt(attr));
    }
    if (c.mlirAttributeIsAFloat(attr)) {
        return kinda.nifApi("enif_make_double")(env, c.mlirFloatAttrGetValueDouble(attr));
    }
    if (c.mlirAttributeIsAFlatSymbolRef(attr)) {
        return beam.make_slice(env, strRefSlice(c.mlirFlatSymbolRefAttrGetValue(attr)));
    }
    if (c.mlirAttributeIsAUnit(attr)) {
        return atom_unit;
    }
    return atom_unsupported;
}

pub fn op_get_attr(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const sr = try string_ref.get_binary_as_string_ref(env, args[1]);
    const attr = lookupOpAttr(op, sr);
    if (attr.ptr == null) return atom_nil;
    return makeAttr(env, attr);
}

pub fn op_has_attr(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const sr = try string_ref.get_binary_as_string_ref(env, args[1]);
    return makeBool(lookupOpAttr(op, sr).ptr != null);
}

pub fn op_get_attr_value(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const sr = try string_ref.get_binary_as_string_ref(env, args[1]);
    const attr = lookupOpAttr(op, sr);
    if (attr.ptr == null) return atom_nil;
    return decodeAttrValue(env, attr);
}

pub fn attr_value(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const attr = try m.Attribute.resource.fetch(env, args[0]);
    if (attr.ptr == null) return atom_unsupported;
    return decodeAttrValue(env, attr);
}

pub fn op_remove_attr(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const sr = try string_ref.get_binary_as_string_ref(env, args[1]);
    if (c.beaverOperationHasInherentAttributeByName(op, sr)) {
        c.mlirOperationSetInherentAttributeByName(op, sr, c.mlirAttributeGetNull());
        return atom_ok;
    }
    return makeBool(c.mlirOperationRemoveDiscardableAttributeByName(op, sr));
}

pub fn op_remove_discardable_attr(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const sr = try string_ref.get_binary_as_string_ref(env, args[1]);
    return makeBool(c.mlirOperationRemoveDiscardableAttributeByName(op, sr));
}

pub fn op_set_attr(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const sr = try string_ref.get_binary_as_string_ref(env, args[1]);
    const attr = try m.Attribute.resource.fetch(env, args[2]);
    if (c.beaverOperationHasInherentAttributeByName(op, sr)) {
        c.mlirOperationSetInherentAttributeByName(op, sr, attr);
    } else {
        c.mlirOperationSetDiscardableAttributeByName(op, sr, attr);
    }
    return atom_ok;
}

pub fn block_ops(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const blk = try m.Block.resource.fetch(env, args[0]);
    var list = std.array_list.Managed(beam.term).init(beam.allocator);
    defer list.deinit();
    var op = c.mlirBlockGetFirstOperation(blk);
    while (op.ptr != null) : (op = c.mlirOperationGetNextInBlock(op)) {
        try list.append(try makeOp(env, op));
    }
    return beam.make_term_list(env, list.items);
}

pub fn block_args(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const blk = try m.Block.resource.fetch(env, args[0]);
    const n: usize = @intCast(c.mlirBlockGetNumArguments(blk));
    if (n == 0) return beam.make_term_list(env, &.{});
    const terms = try beam.allocator.alloc(beam.term, n);
    defer beam.allocator.free(terms);
    for (0..n) |i| {
        terms[i] = try makeValue(env, c.mlirBlockGetArgument(blk, @intCast(i)));
    }
    return beam.make_term_list(env, terms);
}

pub fn block_first_op(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const blk = try m.Block.resource.fetch(env, args[0]);
    const op = c.mlirBlockGetFirstOperation(blk);
    if (op.ptr == null) return atom_nil;
    return makeOp(env, op);
}

pub fn block_terminator(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const blk = try m.Block.resource.fetch(env, args[0]);
    const op = c.mlirBlockGetTerminator(blk);
    if (op.ptr == null) return atom_nil;
    return makeOp(env, op);
}

pub fn op_blocks(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const region_idx = try beam.get(isize, env, args[1]);
    const reg = c.mlirOperationGetRegion(op, region_idx);
    var list = std.array_list.Managed(beam.term).init(beam.allocator);
    defer list.deinit();
    var blk = c.mlirRegionGetFirstBlock(reg);
    while (blk.ptr != null) : (blk = c.mlirBlockGetNextInRegion(blk)) {
        try list.append(try makeBlock(env, blk));
    }
    return beam.make_term_list(env, list.items);
}

pub fn op_operands(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const n: usize = @intCast(c.mlirOperationGetNumOperands(op));
    if (n == 0) return beam.make_term_list(env, &.{});
    const terms = try beam.allocator.alloc(beam.term, n);
    defer beam.allocator.free(terms);
    for (0..n) |i| {
        terms[i] = try makeValue(env, c.mlirOperationGetOperand(op, @intCast(i)));
    }
    return beam.make_term_list(env, terms);
}

pub fn op_results(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const n: usize = @intCast(c.mlirOperationGetNumResults(op));
    if (n == 0) return beam.make_term_list(env, &.{});
    const terms = try beam.allocator.alloc(beam.term, n);
    defer beam.allocator.free(terms);
    for (0..n) |i| {
        terms[i] = try makeValue(env, c.mlirOperationGetResult(op, @intCast(i)));
    }
    return beam.make_term_list(env, terms);
}

pub fn op_successors(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const n: usize = @intCast(c.mlirOperationGetNumSuccessors(op));
    if (n == 0) return beam.make_term_list(env, &.{});
    const terms = try beam.allocator.alloc(beam.term, n);
    defer beam.allocator.free(terms);
    for (0..n) |i| {
        terms[i] = try makeBlock(env, c.mlirOperationGetSuccessor(op, @intCast(i)));
    }
    return beam.make_term_list(env, terms);
}

pub fn op_block(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const blk = c.mlirOperationGetBlock(op);
    if (blk.ptr == null) return atom_nil;
    return makeBlock(env, blk);
}

pub fn op_next(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const next = c.mlirOperationGetNextInBlock(op);
    if (next.ptr == null) return atom_nil;
    return makeOp(env, next);
}

pub fn op_parent(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const op = try m.Operation.resource.fetch(env, args[0]);
    const parent = c.mlirOperationGetParentOperation(op);
    if (parent.ptr == null) return atom_nil;
    return makeOp(env, parent);
}

pub fn value_uses(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const v = try m.Value.resource.fetch(env, args[0]);
    var list = std.array_list.Managed(beam.term).init(beam.allocator);
    defer list.deinit();
    var use = c.mlirValueGetFirstUse(v);
    while (!c.mlirOpOperandIsNull(use)) : (use = c.mlirOpOperandGetNextUse(use)) {
        try list.append(try makeOpOperand(env, use));
    }
    return beam.make_term_list(env, list.items);
}

pub fn value_has_uses(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const v = try m.Value.resource.fetch(env, args[0]);
    const use = c.mlirValueGetFirstUse(v);
    return makeBool(!c.mlirOpOperandIsNull(use));
}

pub fn op_operand_owner(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const use = try m.OpOperand.resource.fetch(env, args[0]);
    return makeOp(env, c.mlirOpOperandGetOwner(use));
}

pub fn op_operand_number(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const use = try m.OpOperand.resource.fetch(env, args[0]);
    return beam.make_u64(env, @intCast(c.mlirOpOperandGetOperandNumber(use)));
}

pub fn attr_dense_i64_values(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const attr = try m.Attribute.resource.fetch(env, args[0]);
    const n: usize = @intCast(c.mlirElementsAttrGetNumElements(attr));
    if (n == 0) return beam.make_term_list(env, &.{});
    const terms = try beam.allocator.alloc(beam.term, n);
    defer beam.allocator.free(terms);
    for (0..n) |i| {
        terms[i] = kinda.nifApi("enif_make_int64")(env, c.mlirDenseElementsAttrGetInt64Value(attr, @intCast(i)));
    }
    return beam.make_term_list(env, terms);
}

fn opMatchesNames(op: m.Operation.T, match_all: bool, names: []const []const u8) bool {
    if (match_all) return true;
    const op_nm = strRefSlice(c.mlirIdentifierStr(c.mlirOperationGetName(op)));
    for (names) |cand| {
        if (std.mem.eql(u8, op_nm, cand)) return true;
    }
    return false;
}

fn collectRegionOps(
    env: beam.env,
    reg: m.Region.T,
    match_all: bool,
    names: []const []const u8,
    nested: bool,
    out: *std.array_list.Managed(beam.term),
) anyerror!void {
    var blk = c.mlirRegionGetFirstBlock(reg);
    while (blk.ptr != null) : (blk = c.mlirBlockGetNextInRegion(blk)) {
        try collectBlockOps(env, blk, match_all, names, nested, out);
    }
}

fn collectBlockOps(
    env: beam.env,
    blk: m.Block.T,
    match_all: bool,
    names: []const []const u8,
    nested: bool,
    out: *std.array_list.Managed(beam.term),
) anyerror!void {
    var op = c.mlirBlockGetFirstOperation(blk);
    while (op.ptr != null) : (op = c.mlirOperationGetNextInBlock(op)) {
        if (opMatchesNames(op, match_all, names)) {
            try out.append(try makeOp(env, op));
        }
        if (nested) {
            const n_reg: usize = @intCast(c.mlirOperationGetNumRegions(op));
            for (0..n_reg) |r_idx| {
                try collectRegionOps(env, c.mlirOperationGetRegion(op, @intCast(r_idx)), match_all, names, true, out);
            }
        }
    }
}

pub fn find_ops(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const kind = args[0];
    const root_ref = args[1];
    const names_term = args[2];
    const exclude_root = try beam.get_bool(env, args[3]);
    const nested = try beam.get_bool(env, args[4]);

    const match_all = e.enif_is_identical(names_term, atom_all) != 0;
    var name_slices = std.array_list.Managed([]const u8).init(beam.allocator);
    defer name_slices.deinit();

    if (!match_all) {
        const count = try beam.get_list_length(env, names_term);
        try name_slices.ensureTotalCapacity(count);
        var rest = names_term;
        for (0..count) |_| {
            const bin = try beam.get_binary(env, try beam.get_head_and_iter(env, &rest));
            name_slices.appendAssumeCapacity(bin.data[0..bin.size]);
        }
    }

    var out = std.array_list.Managed(beam.term).init(beam.allocator);
    defer out.deinit();

    if (e.enif_is_identical(kind, atom_k_operation) != 0) {
        const op = try m.Operation.resource.fetch(env, root_ref);
        if (!exclude_root and opMatchesNames(op, match_all, name_slices.items)) {
            try out.append(try makeOp(env, op));
        }
        const n_reg: usize = @intCast(c.mlirOperationGetNumRegions(op));
        for (0..n_reg) |r_idx| {
            try collectRegionOps(env, c.mlirOperationGetRegion(op, @intCast(r_idx)), match_all, name_slices.items, nested, &out);
        }
    } else if (e.enif_is_identical(kind, atom_k_region) != 0) {
        const reg = try m.Region.resource.fetch(env, root_ref);
        try collectRegionOps(env, reg, match_all, name_slices.items, nested, &out);
    } else if (e.enif_is_identical(kind, atom_k_block) != 0) {
        const blk = try m.Block.resource.fetch(env, root_ref);
        try collectBlockOps(env, blk, match_all, name_slices.items, nested, &out);
    } else {
        return error.InvalidFindOpsRoot;
    }

    return beam.make_term_list(env, out.items);
}

pub fn entity_is_null(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const kind = args[0];
    const ref = args[1];
    if (e.enif_is_identical(kind, atom_k_operation) != 0) return makeBool((try m.Operation.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_block) != 0) return makeBool((try m.Block.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_value) != 0) return makeBool((try m.Value.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_attribute) != 0) return makeBool((try m.Attribute.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_type) != 0) return makeBool((try m.Type.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_region) != 0) return makeBool((try m.Region.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_module) != 0) return makeBool((try m.Module.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_op_operand) != 0) return makeBool(c.mlirOpOperandIsNull(try m.OpOperand.resource.fetch(env, ref)));
    if (e.enif_is_identical(kind, atom_k_symbol_table) != 0) return makeBool((try m.SymbolTable.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_location) != 0) return makeBool((try m.Location.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_context) != 0) return makeBool((try m.Context.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_dialect) != 0) return makeBool((try m.Dialect.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_dialect_registry) != 0) return makeBool((try m.DialectRegistry.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_execution_engine) != 0) return makeBool((try m.ExecutionEngine.resource.fetch(env, ref)).ptr == null);
    if (e.enif_is_identical(kind, atom_k_dynamic_op_definition) != 0) return makeBool((try m.DynamicOpDefinition.resource.fetch(env, ref)).ptr == null);
    return atom_false;
}

pub fn entity_equal(env: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const kind = args[0];
    const a = args[1];
    const b = args[2];
    if (e.enif_is_identical(kind, atom_k_operation) != 0)
        return makeBool(c.mlirOperationEqual(try m.Operation.resource.fetch(env, a), try m.Operation.resource.fetch(env, b)));
    if (e.enif_is_identical(kind, atom_k_block) != 0)
        return makeBool(c.mlirBlockEqual(try m.Block.resource.fetch(env, a), try m.Block.resource.fetch(env, b)));
    if (e.enif_is_identical(kind, atom_k_value) != 0)
        return makeBool(c.mlirValueEqual(try m.Value.resource.fetch(env, a), try m.Value.resource.fetch(env, b)));
    if (e.enif_is_identical(kind, atom_k_attribute) != 0)
        return makeBool(c.mlirAttributeEqual(try m.Attribute.resource.fetch(env, a), try m.Attribute.resource.fetch(env, b)));
    if (e.enif_is_identical(kind, atom_k_type) != 0)
        return makeBool(c.mlirTypeEqual(try m.Type.resource.fetch(env, a), try m.Type.resource.fetch(env, b)));
    if (e.enif_is_identical(kind, atom_k_region) != 0)
        return makeBool(c.mlirRegionEqual(try m.Region.resource.fetch(env, a), try m.Region.resource.fetch(env, b)));
    if (e.enif_is_identical(kind, atom_k_context) != 0)
        return makeBool(c.mlirContextEqual(try m.Context.resource.fetch(env, a), try m.Context.resource.fetch(env, b)));
    if (e.enif_is_identical(kind, atom_k_location) != 0)
        return makeBool(c.mlirLocationEqual(try m.Location.resource.fetch(env, a), try m.Location.resource.fetch(env, b)));
    if (e.enif_is_identical(kind, atom_k_dialect) != 0)
        return makeBool(c.mlirDialectEqual(try m.Dialect.resource.fetch(env, a), try m.Dialect.resource.fetch(env, b)));
    if (e.enif_is_identical(kind, atom_k_identifier) != 0)
        return makeBool(c.mlirIdentifierEqual(try m.Identifier.resource.fetch(env, a), try m.Identifier.resource.fetch(env, b)));
    return error.UnsupportedEntityEqual;
}

pub const nifs = .{
    prelude.beaverRawNIF(@This(), "value_identity", 1),
    prelude.beaverRawNIF(@This(), "block_identity", 1),
    prelude.beaverRawNIF(@This(), "op_identity", 1),
    prelude.beaverRawNIF(@This(), "context_identity", 1),
    prelude.beaverRawNIF(@This(), "op_name", 1),
    prelude.beaverRawNIF(@This(), "value_is_result", 1),
    prelude.beaverRawNIF(@This(), "value_is_argument", 1),
    prelude.beaverRawNIF(@This(), "value_owner", 1),
    prelude.beaverRawNIF(@This(), "value_owner_block", 1),
    prelude.beaverRawNIF(@This(), "value_parent_block", 1),
    prelude.beaverRawNIF(@This(), "value_type_string", 1),
    prelude.beaverRawNIF(@This(), "type_to_string_fast", 1),
    prelude.beaverRawNIF(@This(), "type_is_dynamic_named", 3),
    prelude.beaverRawNIF(@This(), "type_parse", 2),
    prelude.beaverRawNIF(@This(), "string_attr", 2),
    prelude.beaverRawNIF(@This(), "op_get_attr", 2),
    prelude.beaverRawNIF(@This(), "op_has_attr", 2),
    prelude.beaverRawNIF(@This(), "op_get_attr_value", 2),
    prelude.beaverRawNIF(@This(), "attr_value", 1),
    prelude.beaverRawNIF(@This(), "op_remove_attr", 2),
    prelude.beaverRawNIF(@This(), "op_remove_discardable_attr", 2),
    prelude.beaverRawNIF(@This(), "op_set_attr", 3),
    prelude.beaverRawNIF(@This(), "block_ops", 1),
    prelude.beaverRawNIF(@This(), "block_args", 1),
    prelude.beaverRawNIF(@This(), "block_first_op", 1),
    prelude.beaverRawNIF(@This(), "block_terminator", 1),
    prelude.beaverRawNIF(@This(), "op_blocks", 2),
    prelude.beaverRawNIF(@This(), "op_operands", 1),
    prelude.beaverRawNIF(@This(), "op_results", 1),
    prelude.beaverRawNIF(@This(), "op_successors", 1),
    prelude.beaverRawNIF(@This(), "op_block", 1),
    prelude.beaverRawNIF(@This(), "op_next", 1),
    prelude.beaverRawNIF(@This(), "op_parent", 1),
    prelude.beaverRawNIF(@This(), "value_uses", 1),
    prelude.beaverRawNIF(@This(), "value_has_uses", 1),
    prelude.beaverRawNIF(@This(), "op_operand_owner", 1),
    prelude.beaverRawNIF(@This(), "op_operand_number", 1),
    prelude.beaverRawNIF(@This(), "attr_dense_i64_values", 1),
    prelude.beaverRawNIF(@This(), "find_ops", 5),
    prelude.beaverRawNIF(@This(), "entity_is_null", 2),
    prelude.beaverRawNIF(@This(), "entity_equal", 3),
};
