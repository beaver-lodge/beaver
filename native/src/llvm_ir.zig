const std = @import("std");
const kinda = @import("kinda");
const beam = kinda.beam;
const mlir_capi = @import("mlir_capi.zig");
const diagnostic = @import("diagnostic.zig");
const prelude = @import("prelude.zig");
const c = prelude.c;
const string_ref = @import("string_ref.zig");
const Buffer = string_ref.TextBuffer;
const Translation = struct {
    fn translateWithoutDiagnostics(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
        const operation = try mlir_capi.Operation.resource.fetch(environment, args[0]);
        var buffer = Buffer.init(beam.allocator);
        defer buffer.deinit();
        const status = c.beaverTranslateModuleToLLVMIRText(operation, string_ref.collectStringRef, &buffer);
        if (c.beaverLogicalResultIsFailure(status))
            return beam.make_atom(environment, "error");
        return beam.make_slice(environment, buffer.items);
    }
    pub fn translate_module_to_llvm_ir(environment: beam.env, argc: c_int, args: [*c]const beam.term) !beam.term {
        const operation = try mlir_capi.Operation.resource.fetch(environment, args[0]);
        const context = c.mlirOperationGetContext(operation);
        return diagnostic.call_with_diagnostics(
            environment,
            context,
            translateWithoutDiagnostics,
            .{ environment, argc, args },
        );
    }
};
const Compilation = struct {
    output: Buffer,
    error_message: Buffer,
    fn appendOutput(value: mlir_capi.StringRef.T, user_data: ?*anyopaque) callconv(.c) void {
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return));
        string_ref.collectStringRef(value, &self.output);
    }
    fn appendError(value: mlir_capi.StringRef.T, user_data: ?*anyopaque) callconv(.c) void {
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return));
        string_ref.collectStringRef(value, &self.error_message);
    }
    fn init() @This() {
        return .{ .output = Buffer.init(beam.allocator), .error_message = Buffer.init(beam.allocator) };
    }
    fn deinit(self: *@This()) void {
        self.output.deinit();
        self.error_message.deinit();
    }
    fn failure(self: *@This(), env: beam.env) beam.term {
        const message = if (self.error_message.items.len == 0) "LLVM target compilation failed" else self.error_message.items;
        return beam.make_error_binary(env, message);
    }
    pub fn compile_llvm_ir_to_ptx(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
        const llvm_ir = try string_ref.get_binary_as_string_ref(environment, args[0]);
        const cpu = try string_ref.get_binary_as_string_ref(environment, args[1]);
        const features = try string_ref.get_binary_as_string_ref(environment, args[2]);
        var self = Compilation.init();
        defer self.deinit();
        const status = c.beaverCompileLLVMIRToPTX(
            llvm_ir,
            cpu,
            features,
            appendOutput,
            appendError,
            &self,
        );
        if (c.beaverLogicalResultIsFailure(status)) return self.failure(environment);
        return beam.make_ok_binary(environment, self.output.items);
    }
};
const HostTarget = struct {
    env: beam.env,
    parts: [3]beam.term = undefined,
    index: usize = 0,
    fn collect(value: mlir_capi.StringRef.T, user_data: ?*anyopaque) callconv(.c) void {
        const self: *@This() = @ptrCast(@alignCast(user_data orelse return));
        if (self.index >= 3) return;
        const slice = if (value.data != null and value.length > 0) value.data[0..value.length] else "";
        self.parts[self.index] = beam.make_slice(self.env, slice);
        self.index += 1;
    }
    pub fn llvm_host_target(environment: beam.env, _: c_int, _: [*c]const beam.term) !beam.term {
        var state = @This(){ .env = environment };
        c.beaverLLVMGetHostTarget(collect, &state);
        while (state.index < 3) : (state.index += 1) {
            state.parts[state.index] = beam.make_slice(environment, "");
        }
        return beam.make_tuple(environment, &state.parts);
    }
};
const ObjectCompilation = struct {
    pub fn compile_to_object(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
        const module_op = if (beam.is_nil2(environment, args[0]))
            mlir_capi.Operation.T{ .ptr = null }
        else
            try mlir_capi.Operation.resource.fetch(environment, args[0]);
        const llvm_ir = if (beam.is_nil2(environment, args[1]))
            mlir_capi.StringRef.T{ .data = null, .length = 0 }
        else
            try string_ref.get_binary_as_string_ref(environment, args[1]);
        const triple = try string_ref.get_binary_as_string_ref(environment, args[2]);
        const cpu = try string_ref.get_binary_as_string_ref(environment, args[3]);
        const features = try string_ref.get_binary_as_string_ref(environment, args[4]);
        const ir_level = try beam.get(c_uint, environment, args[5]);
        const cg_level = try beam.get(c_uint, environment, args[6]);
        const pass_pipeline = try string_ref.get_binary_as_string_ref(environment, args[7]);
        const inliner_threshold = try beam.get(c_int, environment, args[8]);
        const flags = try beam.get(c_uint, environment, args[9]);
        var self = Compilation.init();
        defer self.deinit();
        var timings = [_]u64{ 0, 0, 0 };
        const status = c.beaverCompileToObject(
            module_op,
            llvm_ir,
            triple,
            cpu,
            features,
            ir_level,
            cg_level,
            pass_pipeline,
            inliner_threshold,
            flags,
            &timings,
            Compilation.appendOutput,
            Compilation.appendError,
            &self,
        );
        if (c.beaverLogicalResultIsFailure(status)) return self.failure(environment);
        var timing_terms = [_]beam.term{
            beam.make_u64(environment, timings[0]),
            beam.make_u64(environment, timings[1]),
            beam.make_u64(environment, timings[2]),
        };
        var ok_terms = [_]beam.term{
            beam.make_atom(environment, "ok"),
            beam.make_slice(environment, self.output.items),
            beam.make_tuple(environment, &timing_terms),
        };
        return beam.make_tuple(environment, &ok_terms);
    }
    fn collectStringList(environment: beam.env, list_term: beam.term, out: *std.array_list.Managed(mlir_capi.StringRef.T)) !void {
        const count = try beam.get_list_length(environment, list_term);
        var rest = list_term;
        for (0..count) |_| {
            const head = try beam.get_head_and_iter(environment, &rest);
            const sr = try string_ref.get_binary_as_string_ref(environment, head);
            try out.append(sr);
        }
    }
    pub fn link_to_object(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
        var modules = std.array_list.Managed(mlir_capi.StringRef.T).init(beam.allocator);
        defer modules.deinit();
        try collectStringList(environment, args[0], &modules);
        var exports = std.array_list.Managed(mlir_capi.StringRef.T).init(beam.allocator);
        defer exports.deinit();
        try collectStringList(environment, args[1], &exports);
        const triple = try string_ref.get_binary_as_string_ref(environment, args[2]);
        const cpu = try string_ref.get_binary_as_string_ref(environment, args[3]);
        const features = try string_ref.get_binary_as_string_ref(environment, args[4]);
        const ir_level = try beam.get(c_uint, environment, args[5]);
        const cg_level = try beam.get(c_uint, environment, args[6]);
        const pass_pipeline = try string_ref.get_binary_as_string_ref(environment, args[7]);
        const inliner_threshold = try beam.get(c_int, environment, args[8]);
        const flags = try beam.get(c_uint, environment, args[9]);
        var self = Compilation.init();
        defer self.deinit();
        var timings = [_]u64{ 0, 0, 0 };
        const status = c.beaverLinkToObject(
            if (modules.items.len > 0) modules.items.ptr else null,
            modules.items.len,
            if (exports.items.len > 0) exports.items.ptr else null,
            exports.items.len,
            triple,
            cpu,
            features,
            ir_level,
            cg_level,
            pass_pipeline,
            inliner_threshold,
            flags,
            &timings,
            Compilation.appendOutput,
            Compilation.appendError,
            &self,
        );
        if (c.beaverLogicalResultIsFailure(status)) return self.failure(environment);
        var timing_terms = [_]beam.term{
            beam.make_u64(environment, timings[0]),
            beam.make_u64(environment, timings[1]),
            beam.make_u64(environment, timings[2]),
        };
        var ok_terms = [_]beam.term{
            beam.make_atom(environment, "ok"),
            beam.make_slice(environment, self.output.items),
            beam.make_tuple(environment, &timing_terms),
        };
        return beam.make_tuple(environment, &ok_terms);
    }
    pub fn extract_function_module(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
        const module_op = try mlir_capi.Operation.resource.fetch(environment, args[0]);
        const func_name = try string_ref.get_binary_as_string_ref(environment, args[1]);
        const keep_globals = try beam.get_bool(environment, args[2]);
        const extracted = c.beaverExtractFunctionModule(module_op, func_name, keep_globals);
        if (extracted.ptr == null) return beam.make_nil(environment);
        return mlir_capi.Module.resource.make_kind(environment, extracted);
    }

    const MultiObjectCompilation = struct {
        objects: std.array_list.Managed(Buffer),
        error_message: Buffer,
        oom: bool = false,

        fn init() @This() {
            return .{
                .objects = std.array_list.Managed(Buffer).init(beam.allocator),
                .error_message = Buffer.init(beam.allocator),
            };
        }
        fn deinit(self: *@This()) void {
            for (self.objects.items) |*b| b.deinit();
            self.objects.deinit();
            self.error_message.deinit();
        }
        fn appendObject(_: usize, value: mlir_capi.StringRef.T, user_data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(user_data orelse return));
            var buf = Buffer.init(beam.allocator);
            if (value.data != null and value.length > 0) {
                buf.appendSlice(value.data[0..value.length]) catch {
                    buf.deinit();
                    self.oom = true;
                    return;
                };
            }
            self.objects.append(buf) catch {
                buf.deinit();
                self.oom = true;
            };
        }
        fn appendError(value: mlir_capi.StringRef.T, user_data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(user_data orelse return));
            string_ref.collectStringRef(value, &self.error_message);
        }
        fn failure(self: *@This(), env: beam.env) beam.term {
            const message = if (self.oom)
                "out of memory collecting parallel object outputs"
            else if (self.error_message.items.len == 0)
                "parallel LLVM target compilation failed"
            else
                self.error_message.items;
            return beam.make_error_binary(env, message);
        }
        fn finishOk(self: *@This(), env: beam.env, timings: [4]u64) !beam.term {
            var terms = try std.array_list.Managed(beam.term).initCapacity(beam.allocator, self.objects.items.len);
            defer terms.deinit();
            for (self.objects.items) |b| {
                terms.appendAssumeCapacity(beam.make_slice(env, b.items));
            }
            const list_term = beam.make_term_list(env, terms.items);
            var timing_terms = [_]beam.term{
                beam.make_u64(env, timings[0]),
                beam.make_u64(env, timings[1]),
                beam.make_u64(env, timings[2]),
                beam.make_u64(env, timings[3]),
            };
            var ok_terms = [_]beam.term{
                beam.make_atom(env, "ok"),
                list_term,
                beam.make_tuple(env, &timing_terms),
            };
            return beam.make_tuple(env, &ok_terms);
        }
    };

    pub fn compile_to_objects(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
        const module_op = if (beam.is_nil2(environment, args[0]))
            mlir_capi.Operation.T{ .ptr = null }
        else
            try mlir_capi.Operation.resource.fetch(environment, args[0]);
        const llvm_ir = if (beam.is_nil2(environment, args[1]))
            mlir_capi.StringRef.T{ .data = null, .length = 0 }
        else
            try string_ref.get_binary_as_string_ref(environment, args[1]);
        const triple = try string_ref.get_binary_as_string_ref(environment, args[2]);
        const cpu = try string_ref.get_binary_as_string_ref(environment, args[3]);
        const features = try string_ref.get_binary_as_string_ref(environment, args[4]);
        const ir_level = try beam.get(c_uint, environment, args[5]);
        const cg_level = try beam.get(c_uint, environment, args[6]);
        const pass_pipeline = try string_ref.get_binary_as_string_ref(environment, args[7]);
        const inliner_threshold = try beam.get(c_int, environment, args[8]);
        const flags = try beam.get(c_uint, environment, args[9]);
        const num_partitions = try beam.get(c_uint, environment, args[10]);
        const max_threads = try beam.get(c_uint, environment, args[11]);
        var self = MultiObjectCompilation.init();
        defer self.deinit();
        var timings = [_]u64{ 0, 0, 0, 0 };
        const status = c.beaverCompileToObjects(
            module_op,
            llvm_ir,
            triple,
            cpu,
            features,
            ir_level,
            cg_level,
            pass_pipeline,
            inliner_threshold,
            flags,
            num_partitions,
            max_threads,
            &timings,
            MultiObjectCompilation.appendObject,
            MultiObjectCompilation.appendError,
            &self,
        );
        if (c.beaverLogicalResultIsFailure(status) or self.oom) return self.failure(environment);
        return try self.finishOk(environment, timings);
    }

    pub fn link_to_objects(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
        var modules = std.array_list.Managed(mlir_capi.StringRef.T).init(beam.allocator);
        defer modules.deinit();
        try collectStringList(environment, args[0], &modules);
        var exports = std.array_list.Managed(mlir_capi.StringRef.T).init(beam.allocator);
        defer exports.deinit();
        try collectStringList(environment, args[1], &exports);
        const triple = try string_ref.get_binary_as_string_ref(environment, args[2]);
        const cpu = try string_ref.get_binary_as_string_ref(environment, args[3]);
        const features = try string_ref.get_binary_as_string_ref(environment, args[4]);
        const ir_level = try beam.get(c_uint, environment, args[5]);
        const cg_level = try beam.get(c_uint, environment, args[6]);
        const pass_pipeline = try string_ref.get_binary_as_string_ref(environment, args[7]);
        const inliner_threshold = try beam.get(c_int, environment, args[8]);
        const flags = try beam.get(c_uint, environment, args[9]);
        const num_partitions = try beam.get(c_uint, environment, args[10]);
        const max_threads = try beam.get(c_uint, environment, args[11]);
        var self = MultiObjectCompilation.init();
        defer self.deinit();
        var timings = [_]u64{ 0, 0, 0, 0 };
        const status = c.beaverLinkToObjects(
            if (modules.items.len > 0) modules.items.ptr else null,
            modules.items.len,
            if (exports.items.len > 0) exports.items.ptr else null,
            exports.items.len,
            triple,
            cpu,
            features,
            ir_level,
            cg_level,
            pass_pipeline,
            inliner_threshold,
            flags,
            num_partitions,
            max_threads,
            &timings,
            MultiObjectCompilation.appendObject,
            MultiObjectCompilation.appendError,
            &self,
        );
        if (c.beaverLogicalResultIsFailure(status) or self.oom) return self.failure(environment);
        return try self.finishOk(environment, timings);
    }

    pub fn split_mlir_module(environment: beam.env, _: c_int, args: [*c]const beam.term) !beam.term {
        const module_op = try mlir_capi.Operation.resource.fetch(environment, args[0]);
        const num_partitions = try beam.get(c_uint, environment, args[1]);
        const unique_suffix = try string_ref.get_binary_as_string_ref(environment, args[2]);
        if (num_partitions == 0) return beam.make_term_list(environment, &.{});
        const out_mods = try beam.allocator.alloc(mlir_capi.Module.T, num_partitions);
        defer beam.allocator.free(out_mods);
        const count = c.beaverSplitMLIRModule(module_op, num_partitions, unique_suffix, out_mods.ptr);
        var terms = try std.array_list.Managed(beam.term).initCapacity(beam.allocator, count);
        defer terms.deinit();
        for (out_mods[0..count]) |mod| {
            terms.appendAssumeCapacity(try mlir_capi.Module.resource.make_kind(environment, mod));
        }
        return beam.make_term_list(environment, terms.items);
    }
};
pub const nifs = .{
    prelude.beaverRawNIFDirtyCPU(Translation, "translate_module_to_llvm_ir", 1),
    prelude.beaverRawNIFDirtyCPU(Compilation, "compile_llvm_ir_to_ptx", 3),
    prelude.beaverRawNIF(HostTarget, "llvm_host_target", 0),
    prelude.beaverRawNIFDirtyCPU(ObjectCompilation, "compile_to_object", 10),
    prelude.beaverRawNIFDirtyCPU(ObjectCompilation, "link_to_object", 10),
    prelude.beaverRawNIFDirtyCPU(ObjectCompilation, "compile_to_objects", 12),
    prelude.beaverRawNIFDirtyCPU(ObjectCompilation, "link_to_objects", 12),
    prelude.beaverRawNIFDirtyCPU(ObjectCompilation, "extract_function_module", 3),
    prelude.beaverRawNIFDirtyCPU(ObjectCompilation, "split_mlir_module", 3),
};
