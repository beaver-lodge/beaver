const kinda = @import("kinda");
const e = kinda.erl_nif;
const beam = kinda.beam;
const mlir_capi = @import("mlir_capi.zig");
const builtin = @import("builtin");
const NifFunc = e.ErlNifFunc;

// NIF tables exported by the partitioned native libraries. Each partition is
// compiled as its own library so editing one domain does not force the
// comptime-heavy CAPI registry to be regenerated. The tables are concatenated
// at load time below because comptime values cannot cross artifact boundaries.
extern const core_nifs: [0]NifFunc;
extern const core_nifs_len: usize;
extern const callback_bridge_nifs: [0]NifFunc;
extern const callback_bridge_nifs_len: usize;
extern const cuda_runner_nifs: [0]NifFunc;
extern const cuda_runner_nifs_len: usize;

// Registration hooks exported by the partitioned native libraries.
extern fn core_register_all_passes() void;
extern fn core_open_all(env: beam.env) void;
extern fn callback_bridge_open(env: beam.env) void;
extern fn cuda_runner_open(env: beam.env) void;

const Assembler = kinda.partition.TableAssembler(4096);

fn assembleNifs() []NifFunc {
    const base = [_]Assembler.Slice{
        .{ .ptr = @ptrCast(&core_nifs), .len = core_nifs_len },
        .{ .ptr = @ptrCast(&callback_bridge_nifs), .len = callback_bridge_nifs_len },
    };
    if (builtin.os.tag == .linux) {
        return Assembler.assemble(&(base ++ [_]Assembler.Slice{
            .{ .ptr = @ptrCast(&cuda_runner_nifs), .len = cuda_runner_nifs_len },
        }));
    }
    return Assembler.assemble(&base);
}

export fn nif_load(env: beam.env, _: [*c]?*anyopaque, _: beam.term) c_int {
    core_register_all_passes();
    core_open_all(env);
    callback_bridge_open(env);
    if (builtin.os.tag == .linux) cuda_runner_open(env);
    return 0;
}

export fn nif_upgrade(env: beam.env, priv_data: [*c]?*anyopaque, _: [*c]?*anyopaque, load_info: beam.term) c_int {
    return nif_load(env, priv_data, load_info);
}

export fn nif_unload(_: beam.env, _: ?*anyopaque) void {}

const entry_exports = kinda.DynamicEntryExports(.{
    .name = mlir_capi.root_module,
    .nifs_provider = assembleNifs,
    .windows_callbacks_target = if (builtin.os.tag == .windows) &e.WinDynNifCallbacks else null,
    .load = nif_load,
    .upgrade = nif_upgrade,
    .unload = nif_unload,
    .min_erts = "erts-13.0",
});

comptime {
    _ = entry_exports;
}
