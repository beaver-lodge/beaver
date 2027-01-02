defmodule Beaver.MLIR.CAPI.Kinds do
  @moduledoc false
  alias Kinda.CodeGen.KindDecl

  # Generated thin resource-kind struct modules without dedicated `.ex` files.
  @generated_mlir_kinds ~w(
    ShapedTypeComponentsCallback TypeID TypesCallback IntegerSet AffineExpr StringCallback DialectHandle
    SparseTensorLevelType DialectRegistry DiagnosticHandlerID DiagnosticHandler DiagnosticSeverity
    ExternalPassCallbacks OpPassManager AsmState OperationWalkCallback WalkOrder BytecodeWriterConfig OpPrintingFlags
    LLVMRawFdOStream LLVMThreadPool TypeIDAllocator DynamicOpTrait DynamicOpTraitCallbacks DynamicTypeDefinition
    DynamicAttrDefinition DynamicOpDefinition MemoryEffectInstancesList TransformResults TransformRewriter TransformState
    TransformOpInterfaceCallbacks PatternDescriptorOpInterfaceCallbacks TransformOptions
    ConditionallySpeculatableOpInterfaceCallbacks MemoryEffect MemoryEffectInstance OpOperandReplaceFilterCallback
    RewriterBaseInsertPoint SideEffectResource TypeConverter1ToNConversionCallback
    TypeConverter1ToNTargetMaterializationCallback TypeConverterConversionResults
    TypeConverterSourceMaterializationCallback TypeConverterTargetMaterializationCallback
  )

  # MLIR resource-kind struct modules with dedicated hand-authored `.ex` files.
  @custom_mlir_kinds ~w(
    Type Pass LogicalResult StringRef Context Location Attribute Operation AffineMap
    NamedAttribute Region Module Identifier Value Block Dialect OpOperand
    Diagnostic PassManager RewritePattern RewritePatternSet ConversionTarget
    ConversionPattern ConversionPatternRewriter TypeConverter ConversionConfig ExecutionEngine Operation.State
    SymbolTable ExternalPass RewriterBase FrozenRewritePatternSet PatternRewriter
    DominanceInfo IRMapping PostDominanceInfo UnrankedMemRefDescriptor
  )

  # MLIR resource kinds kept as bare ERTS refs (no Elixir struct wrapper).
  @opaque_mlir_kinds ~w(
    DiagnosticHandlerDeleteUserData GenericCallback ExternalPassConstruct ExternalPassRun
    SymbolTableWalkSymbolTablesCallback AffineMapCompressUnusedSymbolsPopulateResult
    UnmanagedDenseResourceElementsAttrGetDeleteCallback RewritePatternCallbacks
    PDLPatternModule GreedyRewriteDriverConfig LinalgContractionDimensions
    LinalgConvolutionDimensions PDLValue PDLResultList PDLRewriteFunction
  )

  @native_struct_kinds ~w(
    ISize OpaquePtr Bool CInt F64 I32 I64 CUInt F32 U64 U32 U16 I8 I16 U8 USize OpaqueArray
  )

  @opaque_native_kinds ~w(StringArray)

  def generated_mlir_kinds, do: @generated_mlir_kinds
  def mlir_kinds, do: @custom_mlir_kinds ++ @generated_mlir_kinds ++ @opaque_mlir_kinds
  def native_kinds, do: @native_struct_kinds ++ @opaque_native_kinds

  def struct_kind_modules do
    Enum.map(@custom_mlir_kinds ++ @generated_mlir_kinds, &Module.concat(Beaver.MLIR, &1)) ++
      Enum.map(@native_struct_kinds, &Module.concat(Beaver.Native, &1)) ++
      [Beaver.Printer]
  end

  def kinds do
    Enum.map(mlir_kinds(), &%KindDecl{module_name: Module.concat(Beaver.MLIR, &1)}) ++
      Enum.map(native_kinds(), &%KindDecl{module_name: Module.concat(Beaver.Native, &1)}) ++
      [%KindDecl{module_name: Beaver.Printer, kind_functions: [make: 0]}]
  end
end

for m <- Beaver.MLIR.CAPI.Kinds.generated_mlir_kinds() do
  m = Module.concat(Beaver.MLIR, m)

  defmodule m do
    use Kinda.ResourceKind, raw_module: Beaver.MLIR.CAPI.Raw, codec: Beaver.Native
  end
end
