const std = @import("std");
pub const c = @import("prelude.zig").c;
const kinda = @import("kinda");
const e = kinda.erl_nif;
const beam = kinda.beam;
const string_ref = @import("string_ref.zig");
pub const root_module = "Elixir.Beaver.MLIR.CAPI.Raw";
fn NativeKind(comptime t: type, comptime n: []const u8) type {
    const nativeModPrefix = "Elixir.Beaver.Native.";
    return kinda.ResourceKind(t, nativeModPrefix ++ n);
}
pub const ElixirNameSpacePrefix = "Elixir.Beaver.MLIR.";
fn MLIRKind(comptime n: []const u8) type {
    return kinda.ResourceKind(@field(c, "Mlir" ++ n), ElixirNameSpacePrefix ++ n);
}
fn MLIRKind2(comptime s: []const u8, comptime n: []const u8) type {
    return kinda.ResourceKind(@field(c, s), ElixirNameSpacePrefix ++ n);
}
pub const Type = MLIRKind("Type");
pub const Pass = MLIRKind("Pass");
pub const LogicalResult = MLIRKind("LogicalResult");
const StringRefBase = MLIRKind("StringRef");
pub const StringRef = struct {
    pub const module_name = StringRefBase.module_name;
    pub const T = StringRefBase.T;
    pub const Ptr = StringRefBase.Ptr;
    pub const Array = StringRefBase.Array;
    pub const nifs = StringRefBase.nifs;
    pub const slots = StringRefBase.slots;
    pub const open = StringRefBase.open;
    pub const open_ptr = StringRefBase.open_ptr;
    pub const open_array = StringRefBase.open_array;
    pub const open_all = StringRefBase.open_all;
    pub const resource = struct {
        pub const name = StringRefBase.resource.name;
        pub fn typeHandle() beam.resource_type {
            return StringRefBase.resource.t;
        }
        pub fn make(env: beam.env, value: T) !beam.term {
            return StringRefBase.resource.make(env, value);
        }
        pub fn make_kind(env: beam.env, value: T) !beam.term {
            return StringRefBase.resource.make_kind(env, value);
        }
        pub fn fetch(env: beam.env, arg: beam.term) !T {
            var bin: beam.binary = undefined;
            if (e.enif_inspect_binary(env, arg, &bin) != 0) {
                return c.mlirStringRefCreate(@ptrCast(bin.data), bin.size);
            }
            return StringRefBase.resource.fetch(env, arg);
        }
        pub fn fetch_ptr(env: beam.env, arg: beam.term) !Ptr.T {
            return StringRefBase.resource.fetch_ptr(env, arg);
        }
    };
};
pub const Context = MLIRKind("Context");
pub const Location = MLIRKind("Location");
pub const Attribute = MLIRKind("Attribute");
pub const Operation = MLIRKind("Operation");
pub const AffineMap = MLIRKind("AffineMap");
pub const DiagnosticHandlerDeleteUserData = MLIRKind("DiagnosticHandlerDeleteUserData");
pub const NamedAttribute = MLIRKind("NamedAttribute");
pub const Region = MLIRKind("Region");
pub const Module = MLIRKind("Module");
pub const GenericCallback = MLIRKind("GenericCallback");
pub const ExternalPassConstruct = MLIRKind("ExternalPassConstruct");
pub const ExternalPassRun = MLIRKind("ExternalPassRun");
pub const Identifier = MLIRKind("Identifier");
pub const Value = MLIRKind("Value");
pub const Block = MLIRKind("Block");
pub const Dialect = MLIRKind("Dialect");
pub const SymbolTableWalkSymbolTablesCallback = MLIRKind("SymbolTableWalkSymbolTablesCallback");
pub const OpOperand = MLIRKind("OpOperand");
pub const AffineMapCompressUnusedSymbolsPopulateResult = MLIRKind("AffineMapCompressUnusedSymbolsPopulateResult");
pub const UnmanagedDenseResourceElementsAttrGetDeleteCallback = MLIRKind("UnmanagedDenseResourceElementsAttrGetDeleteCallback");
pub const SparseTensorLevelType = MLIRKind("SparseTensorLevelType");
pub const ShapedTypeComponentsCallback = MLIRKind("ShapedTypeComponentsCallback");
pub const TypeID = MLIRKind("TypeID");
pub const TypesCallback = MLIRKind("TypesCallback");
pub const IntegerSet = MLIRKind("IntegerSet");
pub const AffineExpr = MLIRKind("AffineExpr");
pub const StringCallback = MLIRKind("StringCallback");
pub const DialectHandle = MLIRKind("DialectHandle");
pub const DialectRegistry = MLIRKind("DialectRegistry");
pub const DiagnosticHandlerID = MLIRKind("DiagnosticHandlerID");
pub const DiagnosticHandler = MLIRKind("DiagnosticHandler");
pub const Diagnostic = MLIRKind("Diagnostic");
pub const DiagnosticSeverity = MLIRKind("DiagnosticSeverity");
pub const PassManager = MLIRKind("PassManager");
pub const RewritePattern = MLIRKind("RewritePattern");
pub const RewritePatternSet = MLIRKind("RewritePatternSet");
pub const RewritePatternCallbacks = MLIRKind("RewritePatternCallbacks");
pub const ConversionTarget = MLIRKind("ConversionTarget");
pub const ConversionPattern = MLIRKind("ConversionPattern");
pub const ConversionPatternRewriter = MLIRKind("ConversionPatternRewriter");
pub const TypeConverter = MLIRKind("TypeConverter");
pub const ConversionConfig = MLIRKind("ConversionConfig");
pub const ExecutionEngine = MLIRKind("ExecutionEngine");
pub const SymbolTable = MLIRKind("SymbolTable");
pub const RewriterBase = MLIRKind("RewriterBase");
pub const FrozenRewritePatternSet = MLIRKind("FrozenRewritePatternSet");
pub const PDLPatternModule = MLIRKind("PDLPatternModule");
pub const GreedyRewriteDriverConfig = MLIRKind("GreedyRewriteDriverConfig");
pub const LinalgContractionDimensions = MLIRKind("LinalgContractionDimensions");
pub const LinalgConvolutionDimensions = MLIRKind("LinalgConvolutionDimensions");
pub const PDLValue = MLIRKind("PDLValue");
pub const PDLResultList = MLIRKind("PDLResultList");
pub const PDLRewriteFunction = MLIRKind("PDLRewriteFunction");
pub const PatternRewriter = MLIRKind("PatternRewriter");
pub const ConditionallySpeculatableOpInterfaceCallbacks = MLIRKind("ConditionallySpeculatableOpInterfaceCallbacks");
pub const DominanceInfo = MLIRKind("DominanceInfo");
pub const IRMapping = MLIRKind("IRMapping");
pub const MemoryEffect = MLIRKind("MemoryEffect");
pub const MemoryEffectInstance = MLIRKind("MemoryEffectInstance");
pub const OpOperandReplaceFilterCallback = MLIRKind("OpOperandReplaceFilterCallback");
pub const PostDominanceInfo = MLIRKind("PostDominanceInfo");
pub const RewriterBaseInsertPoint = MLIRKind("RewriterBaseInsertPoint");
pub const SideEffectResource = MLIRKind("SideEffectResource");
pub const TypeConverter1ToNTargetMaterializationCallback = MLIRKind("TypeConverter1ToNTargetMaterializationCallback");
pub const TypeConverter1ToNConversionCallback = MLIRKind("TypeConverter1ToNConversionCallback");
pub const TypeConverterConversionResults = MLIRKind("TypeConverterConversionResults");
pub const TypeConverterSourceMaterializationCallback = MLIRKind("TypeConverterSourceMaterializationCallback");
pub const TypeConverterTargetMaterializationCallback = MLIRKind("TypeConverterTargetMaterializationCallback");
pub const ExternalPass = MLIRKind("ExternalPass");
pub const ExternalPassCallbacks = MLIRKind("ExternalPassCallbacks");
pub const OpPassManager = MLIRKind("OpPassManager");
pub const AsmState = MLIRKind("AsmState");
pub const OperationWalkCallback = MLIRKind("OperationWalkCallback");
pub const WalkOrder = MLIRKind("WalkOrder");
pub const BytecodeWriterConfig = MLIRKind("BytecodeWriterConfig");
pub const OpPrintingFlags = MLIRKind("OpPrintingFlags");
pub const LLVMRawFdOStream = MLIRKind2("MlirLlvmRawFdOStream", "LLVMRawFdOStream");
pub const TypeIDAllocator = MLIRKind("TypeIDAllocator");
pub const DynamicOpTrait = MLIRKind("DynamicOpTrait");
pub const DynamicOpTraitCallbacks = MLIRKind("DynamicOpTraitCallbacks");
pub const DynamicTypeDefinition = MLIRKind("DynamicTypeDefinition");
pub const DynamicAttrDefinition = MLIRKind("DynamicAttrDefinition");
pub const DynamicOpDefinition = MLIRKind("DynamicOpDefinition");
pub const MemoryEffectInstancesList = MLIRKind2("MlirBeaverMemoryEffectInstancesList", "MemoryEffectInstancesList");
pub const TransformResults = MLIRKind("TransformResults");
pub const TransformRewriter = MLIRKind("TransformRewriter");
pub const TransformState = MLIRKind("TransformState");
pub const TransformOpInterfaceCallbacks = MLIRKind("TransformOpInterfaceCallbacks");
pub const PatternDescriptorOpInterfaceCallbacks = MLIRKind("PatternDescriptorOpInterfaceCallbacks");
pub const TransformOptions = MLIRKind("TransformOptions");
pub const LLVMThreadPool = MLIRKind2("MlirLlvmThreadPool", "LLVMThreadPool");
pub const OperationState = MLIRKind2("MlirOperationState", "Operation.State");
pub const ISize = NativeKind(isize, "ISize");
pub const OpaquePtr = NativeKind(?*anyopaque, "OpaquePtr");
pub const Bool = NativeKind(bool, "Bool");
pub const CInt = NativeKind(c_int, "CInt");
pub const F64 = NativeKind(f64, "F64");
pub const I32 = NativeKind(i32, "I32");
pub const I64 = NativeKind(i64, "I64");
pub const CUInt = NativeKind(c_uint, "CUInt");
pub const F32 = NativeKind(f32, "F32");
pub const U64 = NativeKind(u64, "U64");
pub const U32 = NativeKind(u32, "U32");
pub const U16 = NativeKind(u16, "U16");
pub const I16 = NativeKind(i16, "I16");
pub const U8 = NativeKind(u8, "U8");
pub const I8 = NativeKind(i8, "I8");
pub const USize = NativeKind(usize, "USize");
pub const OpaqueArray = NativeKind(?*const anyopaque, "OpaqueArray");
pub const StringArray = NativeKind([*c][*c]const u8, "StringArray");
pub const Printer = string_ref.Printer.ResourceKind;

fn collectAllKinds() []const type {
    @setEvalBranchQuota(20000);
    const skipped = [_][]const u8{ "c", "root_module", "ElixirNameSpacePrefix", "allKinds", "ResourceSlots", "EntriesOfKinds", "open_all" };
    var kinds: []const type = &.{};
    outer: for (@typeInfo(@This()).@"struct".decls) |decl| {
        for (skipped) |entry| if (std.mem.eql(u8, decl.name, entry)) continue :outer;
        const val = @field(@This(), decl.name);
        if (@TypeOf(val) == type and @typeInfo(val) == .@"struct" and @hasDecl(val, "slots") and @hasDecl(val, "nifs")) {
            kinds = kinds ++ &[_]type{val};
        }
    }
    return kinds;
}

pub const allKinds = collectAllKinds()[0..collectAllKinds().len].*;

/// Kinds that share ERTS resource types with another kind. The alias target
/// opens the slot; the alias kind only copies the handle so terms made through
/// either name fetch the same native data.
const kindAliases = .{
    .{ OpaquePtr, kinda.Internal.OpaquePtr },
    .{ OpaqueArray, kinda.Internal.OpaqueArray },
    .{ USize, kinda.Internal.USize },
    .{ DiagnosticHandlerID, U64 },
    .{ SparseTensorLevelType, U64 },
};

const internalKinds = [_]type{
    kinda.Internal.OpaquePtr,
    kinda.Internal.OpaqueArray,
    kinda.Internal.USize,
    kinda.Internal.OpaqueStruct,
};

pub const ResourceSlots = kinda.partition.ResourceSlots(
    allKinds ++ internalKinds,
    .{
        kinda.ResourceSlot{
            .name = kinda.callback_runtime.ReplyToken.resource_name,
            .t = &kinda.callback_runtime.ReplyToken.resource.resource_type,
            .dtor = null,
        },
    },
);

pub const EntriesOfKinds = kinda.partition.KindEntries(allKinds).nifs;

pub fn open_all(env: beam.env) void {
    kinda.partition.openKinds(env, allKinds, kindAliases);
}
