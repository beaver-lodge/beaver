const kinda = @import("kinda");
const e = kinda.erl_nif;
const beam = kinda.beam;
const callback_bridge = @import("callback_bridge.zig");
const mlir_capi = @import("mlir_capi.zig");

extern fn core_resource_type_by_name(name: [*:0]const u8) callconv(.c) ?*anyopaque;

pub const nifs = @import("analysis.zig").nifs ++
    @import("prepared_transform.zig").nifs ++
    callback_bridge.nifs ++
    @import("execution.zig").nifs ++
    @import("declarative_pattern.zig").nifs ++
    @import("conversion.zig").nifs;

export const callback_bridge_nifs: [nifs.len]e.ErlNifFunc = nifs;
export const callback_bridge_nifs_len: usize = nifs.len;

export fn callback_bridge_open(env: beam.env) void {
    kinda.callback_runtime.ReplyToken.open(env);
    mlir_capi.ResourceSlots.syncFrom(core_resource_type_by_name);
    callback_bridge.open(env);
    @import("analysis.zig").open(env);
    @import("prepared_transform.zig").open(env);
    @import("conversion.zig").open(env);
}
