const std = @import("std");
const kinda = @import("kinda");
const beam = kinda.beam;
const e = kinda.erl_nif;
const prelude = @import("prelude.zig");
const c = prelude.c;
const mlir_capi = @import("mlir_capi.zig");
const string_ref = @import("string_ref.zig");
const callback_args = @import("callback_args.zig");
const SpeculatabilityDispatcher = kinda.callback_runtime.Dispatcher(.{"get_speculatability"});
const MemoryEffectsDispatcher = kinda.callback_runtime.Dispatcher(.{"get_effects"});
const TransformDispatcher = kinda.callback_runtime.Dispatcher(.{ "apply", "allows_repeated_handle_operands" });
const PatternDescriptorDispatcher = kinda.callback_runtime.Dispatcher(.{ "populate_patterns", "populate_patterns_with_state" });
const DynamicTraitDispatcher = kinda.callback_runtime.Dispatcher(.{ "verify", "verify_regions" });
const CanonicalizationDispatcher = kinda.callback_runtime.Dispatcher(.{"get_canonicalization_patterns"});
fn Attachment(comptime State: type) type {
    return kinda.callback_adapter.AttachmentResource(State, "external_interface_released");
}
const SpeculatabilityState = struct {
    pub const resource_name = "Beaver.MLIR.ConditionallySpeculatable.FallbackState";
    dispatcher: *SpeculatabilityDispatcher,
    model_released: std.atomic.Value(bool) = .init(false),
    fn getSpeculatability(operation: mlir_capi.Operation.T, user_data: ?*anyopaque) callconv(.c) c.MlirSpeculatability {
        const failure = c.MlirSpeculatabilityNotSpeculatable;
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return failure));
        const response = callback_args.invoke(self.dispatcher, "get_speculatability", .{mlir_capi.Operation}, .{operation}) catch return failure;
        return kinda.callback_adapter.enumResult(c.MlirSpeculatability, response, failure);
    }
};
const MemoryEffectsState = struct {
    pub const resource_name = "Beaver.MLIR.MemoryEffects.FallbackState";
    dispatcher: *MemoryEffectsDispatcher,
    model_released: std.atomic.Value(bool) = .init(false),
    fn appendConservativeEffect(effects: mlir_capi.MemoryEffectInstancesList.T) void {
        const instance = c.mlirMemoryEffectInstanceCreate(
            c.mlirMemoryEffectsWriteGet(),
            c.mlirAttributeGetNull(),
            0,
            false,
            c.mlirSideEffectsDefaultResourceGet(),
        );
        defer c.mlirMemoryEffectInstanceDestroy(instance);
        c.beaverMemoryEffectInstancesListAppend(effects, instance);
    }
    fn getEffects(operation: mlir_capi.Operation.T, callback: c.MlirMemoryEffectInstancesCallback, callback_data: ?*anyopaque, user_data: ?*anyopaque) callconv(.c) void {
        var sink = c.MlirBeaverMemoryEffectSink{ .callback = callback, .userData = callback_data };
        const effects = mlir_capi.MemoryEffectInstancesList.T{ .ptr = &sink };
        const self: *@This() = @ptrCast(@alignCast(user_data orelse {
            appendConservativeEffect(effects);
            return;
        }));
        const response = callback_args.invoke(self.dispatcher, "get_effects", .{ mlir_capi.Operation, mlir_capi.MemoryEffectInstancesList }, .{ operation, effects }) catch {
            appendConservativeEffect(effects);
            return;
        };
        if (!response.success) appendConservativeEffect(effects);
    }
};
const TransformState = struct {
    pub const resource_name = "Beaver.MLIR.TransformOpInterface.FallbackState";
    dispatcher: *TransformDispatcher,
    model_released: std.atomic.Value(bool) = .init(false),
    fn apply(operation: mlir_capi.Operation.T, rewriter: mlir_capi.TransformRewriter.T, results: mlir_capi.TransformResults.T, state: mlir_capi.TransformState.T, user_data: ?*anyopaque) callconv(.c) c.MlirDiagnosedSilenceableFailure {
        const failure = c.MlirDiagnosedSilenceableFailureDefiniteFailure;
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return failure));
        const response = callback_args.invoke(self.dispatcher, "apply", .{ mlir_capi.Operation, mlir_capi.TransformRewriter, mlir_capi.TransformResults, mlir_capi.TransformState }, .{ operation, rewriter, results, state }) catch return failure;
        return kinda.callback_adapter.enumResult(c.MlirDiagnosedSilenceableFailure, response, failure);
    }
    fn allowsRepeatedHandleOperands(operation: mlir_capi.Operation.T, user_data: ?*anyopaque) callconv(.c) bool {
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return false));
        if (!self.dispatcher.hasCallback("allows_repeated_handle_operands")) return false;
        const response = callback_args.invoke(self.dispatcher, "allows_repeated_handle_operands", .{mlir_capi.Operation}, .{operation}) catch return false;
        return kinda.callback_adapter.scalarResult(u1, response, 0) != 0;
    }
};
const PatternDescriptorState = struct {
    pub const resource_name = "Beaver.MLIR.PatternDescriptorOpInterface.FallbackState";
    dispatcher: *PatternDescriptorDispatcher,
    model_released: std.atomic.Value(bool) = .init(false),
    fn populatePatterns(operation: mlir_capi.Operation.T, patterns: mlir_capi.RewritePatternSet.T, user_data: ?*anyopaque) callconv(.c) void {
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return));
        _ = callback_args.invoke(self.dispatcher, "populate_patterns", .{ mlir_capi.Operation, mlir_capi.RewritePatternSet }, .{ operation, patterns }) catch {};
    }
    fn populatePatternsWithState(operation: mlir_capi.Operation.T, patterns: mlir_capi.RewritePatternSet.T, state: mlir_capi.TransformState.T, user_data: ?*anyopaque) callconv(.c) void {
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return));
        _ = callback_args.invoke(self.dispatcher, "populate_patterns_with_state", .{ mlir_capi.Operation, mlir_capi.RewritePatternSet, mlir_capi.TransformState }, .{ operation, patterns, state }) catch {};
    }
};
const DynamicTraitState = struct {
    pub const resource_name = "Beaver.MLIR.Trait.DynamicState";
    dispatcher: *DynamicTraitDispatcher,
    model_released: std.atomic.Value(bool) = .init(false),
    fn invokeVerifier(self: *@This(), comptime callback: []const u8, operation: mlir_capi.Operation.T) mlir_capi.LogicalResult.T {
        if (!self.dispatcher.hasCallback(callback)) return c.beaverLogicalResultSuccess();
        const response = callback_args.invoke(self.dispatcher, callback, .{mlir_capi.Operation}, .{operation}) catch return callbackFailure(operation);
        if (response.status != .replied) return callbackFailure(operation);
        return if (response.success) c.beaverLogicalResultSuccess() else c.beaverLogicalResultFailure();
    }
    fn callbackFailure(operation: mlir_capi.Operation.T) mlir_capi.LogicalResult.T {
        c.mlirEmitError(
            c.mlirOperationGetLocation(operation),
            "dynamic trait callback timed out or its owner is unavailable",
        );
        return c.beaverLogicalResultFailure();
    }
    fn verify(operation: mlir_capi.Operation.T, user_data: ?*anyopaque) callconv(.c) mlir_capi.LogicalResult.T {
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return c.beaverLogicalResultFailure()));
        return self.invokeVerifier("verify", operation);
    }
    fn verifyRegions(operation: mlir_capi.Operation.T, user_data: ?*anyopaque) callconv(.c) mlir_capi.LogicalResult.T {
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return c.beaverLogicalResultFailure()));
        return self.invokeVerifier("verify_regions", operation);
    }
};
const CanonicalizationState = struct {
    pub const resource_name = "Beaver.MLIR.DynamicOp.CanonicalizationState";
    dispatcher: *CanonicalizationDispatcher,
    model_released: std.atomic.Value(bool) = .init(false),
    fn getCanonicalizationPatterns(
        patterns: mlir_capi.RewritePatternSet.T,
        context: mlir_capi.Context.T,
        user_data: ?*anyopaque,
    ) callconv(.c) void {
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return));
        const response = callback_args.invoke(
            self.dispatcher,
            "get_canonicalization_patterns",
            .{ mlir_capi.RewritePatternSet, mlir_capi.Context },
            .{ patterns, context },
        ) catch {
            callbackFailure(context);
            return;
        };
        if (response.status != .replied) callbackFailure(context);
    }
    fn callbackFailure(context: mlir_capi.Context.T) void {
        c.mlirEmitError(
            c.mlirLocationUnknownGet(context),
            "dynamic op canonicalization callback timed out or its owner is unavailable",
        );
    }
};
// Every fallback transfers the allocation reference to MLIR and returns a
// separate BEAM reference. Only the state-aware descriptor hook is nullable.
fn Fallback(comptime State: type, comptime callbacks: anytype, comptime Attach: anytype, comptime methods: anytype) type {
    return struct {
        fn attach(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
            const A = Attachment(State);
            const Dispatcher = @typeInfo(@FieldType(State, "dispatcher")).pointer.child;
            const context = try mlir_capi.Context.resource.fetch(environment, args[0]);
            const name = try string_ref.get_binary_as_string_ref(environment, args[1]);
            const state = A.allocate(callbacks, 1, environment, args[2 .. 2 + callbacks.len], callback_args.fixedOptions(Dispatcher, try beam.get_u64(environment, args[2 + callbacks.len]))) catch return error.FailedToAllocateExternalInterfaceState;
            var model: @typeInfo(@TypeOf(Attach)).@"fn".params[2].type.? = undefined;
            model.construct = A.construct;
            model.destruct = A.destruct;
            model.userData = state;
            inline for (std.meta.fields(@TypeOf(methods))) |field| @field(model, field.name) = @field(methods, field.name);
            if (State == PatternDescriptorState and !state.dispatcher.hasCallback("populate_patterns_with_state"))
                model.populatePatternsWithState = null;
            c.beaverExecutionMarkCallbacks(context);
            Attach(context, name, model);
            return A.makeTerm(environment, state);
        }
    };
}
fn attachDynamicTrait(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const A = Attachment(DynamicTraitState);
    const context = try mlir_capi.Context.resource.fetch(environment, args[0]);
    const operation_name = try string_ref.get_binary_as_string_ref(environment, args[1]);
    const op_def = c.mlirDynamicOpDefinitionLookup(operation_name, context);
    if (op_def.ptr == null) return error.DynamicOpNotFound;
    const type_id = try mlir_capi.TypeID.resource.fetch(environment, args[2]);
    const state = A.allocate(.{ "verify", "verify_regions" }, 0, environment, args[3..5], callback_args.fixedOptions(DynamicTraitDispatcher, try beam.get_u64(environment, args[5]))) catch return error.FailedToAllocateExternalInterfaceState;
    c.beaverExecutionMarkCallbacks(context);
    // Add the BEAM-term reference before handing the allocation reference to
    // MLIR. A failed insertion destroys the trait synchronously; the term then
    // keeps the state alive until this NIF returns and its environment clears.
    const result = A.makeTerm(environment, state);
    const trait = c.mlirDynamicOpTraitCreate(
        type_id,
        .{
            .construct = A.construct,
            .destruct = A.destruct,
            .verifyTrait = DynamicTraitState.verify,
            .verifyRegionTrait = DynamicTraitState.verifyRegions,
        },
        state,
    );
    if (!c.mlirDynamicOpDefinitionAddTrait(op_def, trait))
        return error.DynamicTraitAlreadyAttached;
    return result;
}
fn setDynamicOpCanonicalizationPatterns(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    const A = Attachment(CanonicalizationState);
    const context = try mlir_capi.Context.resource.fetch(environment, args[0]);
    const operation_name = try string_ref.get_binary_as_string_ref(environment, args[1]);
    const op_def = c.mlirDynamicOpDefinitionLookup(operation_name, context);
    if (op_def.ptr == null) return error.DynamicOpNotFound;
    if (beam.is_nil2(environment, args[2])) {
        c.mlirDynamicOpDefinitionSetGetCanonicalizationPatternsFn(op_def, null, null, null);
        return beam.make_ok(environment);
    }
    const state = A.allocate(
        .{"get_canonicalization_patterns"},
        1,
        environment,
        args[2..3],
        callback_args.fixedOptions(CanonicalizationDispatcher, try beam.get_u64(environment, args[3])),
    ) catch return error.FailedToAllocateExternalInterfaceState;
    c.beaverExecutionMarkCallbacks(context);
    const result = A.makeTerm(environment, state);
    c.mlirDynamicOpDefinitionSetGetCanonicalizationPatternsFn(
        op_def,
        CanonicalizationState.getCanonicalizationPatterns,
        A.destruct,
        state,
    );
    return result;
}
const States = .{ SpeculatabilityState, MemoryEffectsState, TransformState, PatternDescriptorState, DynamicTraitState, CanonicalizationState };
fn releaseExternalInterface(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    inline for (States) |State| {
        if (Attachment(State).tryReleaseTerm(environment, args[0])) return beam.make_ok(environment);
    }
    return error.InvalidExternalInterfaceState;
}
const EffectsCollector = struct {
    environment: beam.env,
    terms: std.array_list.Managed(beam.term),
    failed: bool = false,
    fn append(count: isize, instances: [*c]c.MlirMemoryEffectInstance, user_data: ?*anyopaque) callconv(.c) void {
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return));
        if (count < 0) {
            self.failed = true;
            return;
        }
        for (0..@intCast(count)) |index| self.instance(instances[index]) catch {
            self.failed = true;
            return;
        };
    }
    fn instance(self: *@This(), effect: c.MlirMemoryEffectInstance) !void {
        var target_kind = beam.make_atom(self.environment, "none");
        var target = beam.make_nil(self.environment);
        inline for (.{
            .{ "operand", mlir_capi.OpOperand, c.beaverMemoryEffectInstanceGetOpOperand(effect) },
            .{ "value", mlir_capi.Value, c.mlirMemoryEffectInstanceGetValue(effect) },
            .{ "symbol", mlir_capi.Attribute, c.mlirMemoryEffectInstanceGetSymbolRef(effect) },
        }) |entry| {
            if (entry[2].ptr != null) {
                target_kind = beam.make_atom(self.environment, entry[0]);
                target = try kinda.callback_adapter.handle(entry[1], self.environment, entry[2]);
                break;
            }
        }
        var fields = [_]beam.term{
            beam.make_c_int(self.environment, @intCast(c.beaverMemoryEffectInstanceGetKind(effect))),
            target_kind,
            target,
            try kinda.callback_adapter.handle(mlir_capi.Attribute, self.environment, c.mlirMemoryEffectInstanceGetParameters(effect)),
            beam.make_c_int(self.environment, c.mlirMemoryEffectInstanceGetStage(effect)),
            beam.make_bool(self.environment, c.mlirMemoryEffectInstanceGetEffectOnFullRegion(effect)),
            try kinda.callback_adapter.handle(mlir_capi.SideEffectResource, self.environment, c.mlirMemoryEffectInstanceGetResource(effect)),
        };
        try self.terms.append(beam.make_tuple(self.environment, &fields));
    }
};
pub fn memoryEffects(environment: beam.env, operation: mlir_capi.Operation.T) !beam.term {
    var collector = EffectsCollector{ .environment = environment, .terms = .init(std.heap.smp_allocator) };
    defer collector.terms.deinit();
    if (!c.mlirOperationImplementsInterface(operation, c.mlirMemoryEffectsOpInterfaceTypeID())) return beam.make_atom(environment, "error");
    c.mlirMemoryEffectsOpInterfaceGetEffects(operation, EffectsCollector.append, &collector);
    return if (!collector.failed) beam.make_term_list(environment, collector.terms.items) else beam.make_atom(environment, "error");
}
fn collectTransformState(
    comptime Kind: type,
    comptime Iterator: anytype,
    environment: beam.env,
    args: [*c]const beam.term,
) !beam.term {
    const state = try mlir_capi.TransformState.resource.fetch(environment, args[0]);
    const value = try mlir_capi.Value.resource.fetch(environment, args[1]);
    var values = std.array_list.Managed(Kind.T).init(std.heap.smp_allocator);
    defer values.deinit();
    const Collector = struct {
        fn append(item: Kind.T, user_data: ?*anyopaque) callconv(.c) void {
            const list: *std.array_list.Managed(Kind.T) = @ptrCast(@alignCast(user_data orelse return));
            list.append(item) catch @panic("failed to collect transform state mapping");
        }
    };
    Iterator(state, value, Collector.append, &values);
    return kinda.callback_adapter.handleRange(Kind, environment, values.items);
}
fn transformStatePayloadOps(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    return collectTransformState(mlir_capi.Operation, c.mlirTransformStateForEachPayloadOp, environment, args);
}
fn transformStatePayloadValues(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    return collectTransformState(mlir_capi.Value, c.mlirTransformStateForEachPayloadValue, environment, args);
}
fn transformStateParams(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
    return collectTransformState(mlir_capi.Attribute, c.mlirTransformStateForEachParam, environment, args);
}
pub fn open(environment: beam.env) void {
    inline for (States) |State| Attachment(State).open(environment);
}
pub const nifs = .{
    prelude.beaverRawNIF(@This(), "conditionally_speculatable_attach_fallback_model", 4),
    prelude.beaverRawNIF(@This(), "memory_effects_attach_fallback_model", 4),
    prelude.beaverRawNIF(@This(), "transform_op_interface_attach_fallback_model", 5),
    prelude.beaverRawNIF(@This(), "pattern_descriptor_op_interface_attach_fallback_model", 5),
    prelude.beaverRawNIF(@This(), "dynamic_trait_attach", 6),
    prelude.beaverRawNIF(@This(), "dynamic_op_set_canonicalization_patterns", 4),
    prelude.beaverRawNIF(@This(), "transform_state_payload_ops", 2),
    prelude.beaverRawNIF(@This(), "transform_state_payload_values", 2),
    prelude.beaverRawNIF(@This(), "transform_state_params", 2),
    prelude.beaverRawNIF(@This(), "external_interface_release", 1),
    kinda.callback_runtime.ReplyToken.codeNif("beaver_raw_callback_reply_code"),
};
pub const conditionally_speculatable_attach_fallback_model = Fallback(
    SpeculatabilityState,
    .{"get_speculatability"},
    c.mlirConditionallySpeculatableOpInterfaceAttachFallbackModel,
    .{ .getSpeculatability = SpeculatabilityState.getSpeculatability },
).attach;
pub const memory_effects_attach_fallback_model = Fallback(
    MemoryEffectsState,
    .{"get_effects"},
    c.mlirMemoryEffectsOpInterfaceAttachFallbackModel,
    .{ .getEffects = MemoryEffectsState.getEffects },
).attach;
pub const transform_op_interface_attach_fallback_model = Fallback(TransformState, .{ "apply", "allows_repeated_handle_operands" }, c.mlirTransformOpInterfaceAttachFallbackModel, .{
    .apply = TransformState.apply,
    .allowsRepeatedHandleOperands = TransformState.allowsRepeatedHandleOperands,
}).attach;
pub const pattern_descriptor_op_interface_attach_fallback_model = Fallback(PatternDescriptorState, .{ "populate_patterns", "populate_patterns_with_state" }, c.mlirPatternDescriptorOpInterfaceAttachFallbackModel, .{
    .populatePatterns = PatternDescriptorState.populatePatterns,
    .populatePatternsWithState = PatternDescriptorState.populatePatternsWithState,
}).attach;
pub const dynamic_trait_attach = attachDynamicTrait;
pub const dynamic_op_set_canonicalization_patterns = setDynamicOpCanonicalizationPatterns;
pub const transform_state_payload_ops = transformStatePayloadOps;
pub const transform_state_payload_values = transformStatePayloadValues;
pub const transform_state_params = transformStateParams;
pub const external_interface_release = releaseExternalInterface;
