const kinda = @import("kinda");
const beam = kinda.beam;
const e = kinda.erl_nif;

pub const Range = kinda.callback_adapter.Range;
pub const Optional = kinda.callback_adapter.Optional;
pub const HandleProjection = kinda.callback_adapter.HandleProjection;

pub fn fixedOptions(comptime Dispatcher: type, timeout_ms: ?u64) Dispatcher.Options {
    return .{ .timeout_ms = timeout_ms, .ownership = .fixed };
}

/// Encodes context-owned handles in a fresh message environment, then transfers
/// that environment to the dispatcher. Failed encodings release it here.
pub fn invoke(dispatcher: anytype, comptime name: []const u8, comptime Kinds: anytype, values: anytype) !kinda.callback_runtime.Response {
    const c = @import("prelude.zig").c;
    const scope = inline for (Kinds, values) |Kind, value| {
        if (Kind == @import("mlir_capi.zig").Operation) break c.beaverExecutionEnterOperation(value);
    } else null;
    defer c.beaverExecutionLeaveOperation(scope);
    const environment = e.enif_alloc_env() orelse return error.FailedToAllocateEnvironment;
    var terms: @Tuple(&([_]type{beam.term} ** Kinds.len)) = undefined;
    inline for (Kinds, values, 0..) |Kind, value, index| {
        const encoded = if (@hasDecl(Kind, "encode")) Kind.encode(environment, value) else kinda.callback_adapter.handle(Kind, environment, value);
        terms[index] = encoded catch |err| {
            e.enif_free_env(environment);
            return err;
        };
    }
    return invokeTerms(dispatcher, name, environment, terms);
}

pub fn invokeTerms(dispatcher: anytype, comptime name: []const u8, environment: beam.env, terms: anytype) !kinda.callback_runtime.Response {
    const c = @import("prelude.zig").c;
    const start = c.beaverExecutionCallbackBegin();
    defer c.beaverExecutionCallbackEnd(start);
    return dispatcher.invoke(name, environment, terms);
}

fn invokeLifecycle(dispatcher: anytype, comptime name: []const u8) !kinda.callback_runtime.Response {
    return invoke(dispatcher, name, .{}, .{});
}

/// Pass and pattern lifecycle hooks use the same fixed owner protocol.
pub fn Lifecycle(comptime State: type, comptime label: []const u8) type {
    return kinda.callback_adapter.Lifecycle(State, label, invokeLifecycle);
}
