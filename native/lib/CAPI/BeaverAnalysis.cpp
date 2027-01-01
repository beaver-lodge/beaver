#include "mlir-c/Beaver/Analysis.h"
#include "mlir-c/Beaver/Pass.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Pass.h"
#include "mlir/CAPI/Rewrite.h"
#include "mlir/CAPI/Support.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Analysis/CFGLoopInfo.h"
#include "mlir/Analysis/DataLayoutAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/AnalysisManager.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/JSON.h"
using namespace mlir;
namespace {
struct CFGLoopInvariantCodeMotion : PassWrapper<CFGLoopInvariantCodeMotion, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CFGLoopInvariantCodeMotion)
  StringRef getArgument() const override { return "beaver-cfg-licm"; }
  void getDependentDialects(DialectRegistry &registry) const override { registry.insert<cf::ControlFlowDialect>(); }
  void runOnOperation() override {
    auto func = getOperation();
    if (func.isExternal() || func.getBody().hasOneBlock()) return;
    DominanceInfo dominance(func);
    CFGLoopInfo loops(dominance.getDomTree(&func.getBody()));
    auto order = loops.getLoopsInPreorder();
    for (CFGLoop *loop : llvm::reverse(order)) {
      Block *header = loop->getHeader(), *preheader = loop->getLoopPreheader();
      if (!preheader) {
        if (header->isEntryBlock()) {
          preheader = new Block();
          for (BlockArgument arg : header->getArguments()) preheader->addArgument(arg.getType(), arg.getLoc());
          func.getBody().getBlocks().push_front(preheader);
        } else {
          preheader = new Block();
          for (BlockArgument arg : header->getArguments()) preheader->addArgument(arg.getType(), arg.getLoc());
          func.getBody().getBlocks().insert(header->getIterator(), preheader);
          for (BlockOperand &use : llvm::make_early_inc_range(header->getUses()))
            if (!loop->contains(use.getOwner()->getBlock())) use.set(preheader);
        }
        OpBuilder builder(preheader, preheader->end());
        cf::BranchOp::create(builder, func.getLoc(), header, preheader->getArguments());
        if (CFGLoop *parent = loop->getParentLoop()) parent->addBasicBlockToLoop(preheader, loops);
        dominance.invalidate();
      }
      SmallVector<Block *, 4> latches;
      for (Block *pred : header->getPredecessors())
        if (loop->contains(pred)) latches.push_back(pred);
      if (latches.empty()) continue;

      auto guaranteedToExecute = [&](Block *block) {
        if (block == header) return true;
        if (loop->getBlocks().size() > 128) return false;
        return llvm::all_of(latches, [&](Block *latch) { return dominance.dominates(block, latch); });
      };

      SmallVector<Operation *, 32> queue;
      DenseSet<Operation *> queued;
      for (Block *block : loop->getBlocks()) {
        if (!guaranteedToExecute(block)) continue;
        for (Operation &op : *block)
          if (queued.insert(&op).second) queue.push_back(&op);
      }
      for (size_t idx = 0; idx < queue.size(); ++idx) {
        Operation *op = queue[idx];
        queued.erase(op);
        if (isa<arith::ConstantOp, LLVM::ConstantOp, LLVM::ZeroOp, LLVM::UndefOp, LLVM::PoisonOp,
                LLVM::AddressOfOp, LLVM::PtrToIntOp>(op))
          continue;
        if (auto gep = dyn_cast<LLVM::GEPOp>(op)) {
          if (gep.getDynamicIndices().empty()) continue;
        }
        bool hoistable = isPure(op);
        if (!hoistable) {
          if (auto loadOp = dyn_cast<LLVM::LoadOp>(op)) hoistable = loadOp.getInvariant();
        }
        if (!loop->contains(op->getBlock()) || op->getNumRegions() || op->hasTrait<OpTrait::IsTerminator>() || !hoistable)
          continue;
        if (!llvm::all_of(op->getOperands(), [&](Value v) {
              return !loop->contains(v.getParentBlock()) && dominance.dominates(v, preheader->getTerminator());
            })) continue;
        op->moveBefore(preheader->getTerminator());
        for (Operation *user : op->getUsers())
          if (loop->contains(user->getBlock()) && guaranteedToExecute(user->getBlock()) && queued.insert(user).second)
            queue.push_back(user);
      }
    }
  }
};
struct Session {
  Operation *root;
  ModuleAnalysisManager analyses;
  uint64_t generation = 0;
  Session(Operation *root) : root(root), analyses(root, nullptr) {}
  bool contains(Operation *op) { return op && root->isAncestor(op); }
};
bool hasLayout(Type type, DenseSet<Type> &visiting) {
  if (!visiting.insert(type).second) return false;
  auto leave = llvm::scope_exit([&] { visiting.erase(type); });
  if (auto vector = dyn_cast<VectorType>(type))
    return vector.getRank() != 0 && hasLayout(vector.getElementType(), visiting);
  if (auto complex = dyn_cast<ComplexType>(type)) return hasLayout(complex.getElementType(), visiting);
  if (auto array = dyn_cast<LLVM::LLVMArrayType>(type)) return hasLayout(array.getElementType(), visiting);
  if (auto structure = dyn_cast<LLVM::LLVMStructType>(type))
    return !structure.isOpaque() && structure.isInitialized() &&
        llvm::all_of(structure.getBody(), [&](Type element) { return hasLayout(element, visiting); });
  return type.isIntOrIndexOrFloat() || isa<DataLayoutTypeInterface>(type);
}
}
MlirPass beaverCreateCFGLoopInvariantCodeMotionPass() { return wrap(new CFGLoopInvariantCodeMotion()); }
void *beaverAnalysisCreate(MlirOperation root) { return new Session(unwrap(root)); }
void beaverAnalysisDestroy(void *session) { delete static_cast<Session *>(session); }
void beaverAnalysisInvalidate(void *session, unsigned preserved) {
  auto &s = *static_cast<Session *>(session);
  AnalysisManager::PreservedAnalyses pa;
  if (preserved & 1) pa.preserve<DominanceInfo>();
  if (preserved & 2) pa.preserve<PostDominanceInfo>();
  if (preserved & 4) pa.preserve<Liveness>();
  if (preserved & 8) pa.preserve<DataLayoutAnalysis>();
  AnalysisManager(s.analyses).invalidate(pa);
  ++s.generation;
}
uint64_t beaverAnalysisGeneration(void *session) { return static_cast<Session *>(session)->generation; }
unsigned beaverAnalysisCached(void *session) {
  auto &s = *static_cast<Session *>(session);
  AnalysisManager am(s.analyses);
  return unsigned(bool(am.getCachedAnalysis<DominanceInfo>())) |
      unsigned(bool(am.getCachedAnalysis<PostDominanceInfo>())) << 1 |
      unsigned(bool(am.getCachedAnalysis<Liveness>())) << 2 |
      unsigned(bool(am.getCachedAnalysis<DataLayoutAnalysis>())) << 3;
}
int beaverAnalysisQuery(void *session, unsigned kind, MlirOperation lhs, MlirOperation rhs, MlirValue value) {
  auto &s = *static_cast<Session *>(session);
  auto *a = unwrap(lhs);
  auto *b = unwrap(rhs);
  if (!s.contains(a)) return -1;
  AnalysisManager am(s.analyses);
  if (kind < 2) {
    if (!s.contains(b)) return -1;
    return kind == 0 ? am.getAnalysis<DominanceInfo>().dominates(a, b)
                     : am.getAnalysis<PostDominanceInfo>().postDominates(a, b);
  }
  if (kind != 2 || !value.ptr) return -1;
  auto v = unwrap(value);
  auto *owner = v.getDefiningOp();
  if (!owner) owner = cast<BlockArgument>(v).getOwner()->getParentOp();
  if (!s.contains(owner)) return -1;
  return am.getAnalysis<Liveness>().isDeadAfter(v, a);
}
bool beaverAnalysisLayout(void *session, MlirOperation scope, MlirType type, uint64_t *out) {
  auto &s = *static_cast<Session *>(session);
  auto *op = unwrap(scope);
  auto t = unwrap(type);
  if (!t || !s.contains(op) || t.getContext() != s.root->getContext()) return false;
  // Reject unsupported types before upstream's fatal missing-layout diagnostic.
  DenseSet<Type> visiting;
  if (!hasLayout(t, visiting)) return false;
  const auto &layout = AnalysisManager(s.analyses).getAnalysis<DataLayoutAnalysis>().getAtOrAbove(op);
  auto size = layout.getTypeSize(t), bits = layout.getTypeSizeInBits(t), alloc = layout.getTypeAllocSize(t);
  out[0] = size.getKnownMinValue(); out[1] = size.isScalable();
  out[2] = bits.getKnownMinValue(); out[3] = bits.isScalable();
  out[4] = alloc.getKnownMinValue(); out[5] = alloc.isScalable();
  out[6] = layout.getTypeABIAlignment(t); out[7] = layout.getTypePreferredAlignment(t);
  out[8] = layout.getTypeIndexBitwidth(t).value_or(0);
  return true;
}
namespace {
template <bool Shaped, typename Callback>
MlirLogicalResult infer(MlirStringRef name, MlirContext context, MlirLocation location,
    intptr_t nOperands, MlirValue *operands, MlirAttribute attributes,
    MlirAttribute properties, intptr_t nRegions, MlirRegion *regions, Callback callback, void *data) {
  auto *ctx = unwrap(context);
  auto loc = unwrap(location);
  auto info = RegisteredOperationName::lookup(unwrap(name), ctx);
  using Interface = std::conditional_t<Shaped, InferShapedTypeOpInterface, InferTypeOpInterface>;
  if (!info || !info->hasInterface<Interface>() || loc.getContext() != ctx) return wrap(failure());
  auto attrs = dyn_cast_or_null<DictionaryAttr>(unwrap(attributes));
  if (!attrs || attrs.getContext() != ctx) return wrap(failure());
  SmallVector<Value> values;
  for (intptr_t i = 0; i < nOperands; ++i) {
    if (!operands[i].ptr || unwrap(operands[i]).getContext() != ctx) return wrap(failure());
    values.push_back(unwrap(operands[i]));
  }
  SmallVector<Region *> borrowed;
  for (intptr_t i = 0; i < nRegions; ++i) {
    if (!regions[i].ptr) return wrap(failure());
    auto *region = unwrap(regions[i]);
    bool valid = true;
    region->walk([&](Operation *op) { valid &= op->getContext() == ctx; });
    for (Block &block : *region)
      for (BlockArgument arg : block.getArguments()) valid &= arg.getContext() == ctx;
    if (!valid) return wrap(failure());
    borrowed.push_back(region);
  }
  PropertyRef props;
  std::unique_ptr<char[]> storage;
  auto cleanup = llvm::scope_exit([&] { if (props) info->destroyOpProperties(props); });
  if (properties.ptr) {
    auto attr = unwrap(properties);
    if (attr.getContext() != ctx || !info->getOpPropertyByteSize()) return wrap(failure());
    if (auto dict = dyn_cast<DictionaryAttr>(attr)) {
      NamedAttrList inherent(dict);
      if (failed(info->verifyInherentAttrs(inherent, [&] { return emitError(loc); }))) return wrap(failure());
    }
    storage = std::make_unique<char[]>(info->getOpPropertyByteSize());
    props = PropertyRef(info->getOpPropertiesTypeID(), storage.get());
    info->initOpProperties(props, {});
    info->populateDefaultProperties(props);
    if (failed(info->setOpPropertiesFromAttribute(*info, props, attr, [&] { return emitError(loc); })))
      return wrap(failure());
  }
  if constexpr (Shaped) {
    SmallVector<ShapedTypeComponents> result;
    if (failed(info->getInterface<Interface>()->inferReturnTypeComponents(ctx, loc, ValueRange(values), attrs, props, borrowed, result)))
      return wrap(failure());
    for (const auto &part : result)
      callback(part.hasRank(), part.hasRank() ? part.getDims().size() : 0,
          part.hasRank() ? part.getDims().data() : nullptr, wrap(part.getElementType()), wrap(part.getAttribute()), data);
  } else {
    SmallVector<Type> result;
    if (failed(info->getInterface<Interface>()->inferReturnTypes(ctx, loc, values, attrs, props, borrowed, result)))
      return wrap(failure());
    SmallVector<MlirType> wrapped;
    for (Type type : result) wrapped.push_back(wrap(type));
    callback(wrapped.size(), wrapped.data(), data);
  }
  return wrap(success());
}
}
#define INFER_ARGS MlirStringRef name, MlirContext ctx, MlirLocation loc, intptr_t nv, MlirValue *vs, MlirAttribute attrs, MlirAttribute props, intptr_t nr, MlirRegion *rs
MlirLogicalResult beaverInferReturnTypes(INFER_ARGS, MlirTypesCallback cb, void *data) {
  return infer<false>(name, ctx, loc, nv, vs, attrs, props, nr, rs, cb, data);
}
MlirLogicalResult beaverInferReturnComponents(INFER_ARGS, MlirShapedTypeComponentsCallback cb, void *data) {
  return infer<true>(name, ctx, loc, nv, vs, attrs, props, nr, rs, cb, data);
}
#undef INFER_ARGS
MlirLogicalResult beaverConversionRun(unsigned mode, MlirOperation root,
    MlirConversionTarget target, MlirFrozenRewritePatternSet patterns,
    MlirConversionConfig config, MlirStringCallback report, void *data) {
  struct Changes : RewriterBase::Listener {
    bool changed = false;
    void notifyOperationInserted(Operation *, OpBuilder::InsertPoint) override { changed = true; }
    void notifyOperationModified(Operation *) override { changed = true; }
    void notifyOperationErased(Operation *) override { changed = true; }
    void notifyBlockInserted(Block *, Region *, Region::iterator) override { changed = true; }
    void notifyBlockErased(Block *) override { changed = true; }
  } changes;
  // Snapshot identities before conversion. Reports never expose handles that a successful rewrite may have erased, or
  // dereference rolled-back new ops.
  struct Identity { Operation *op; std::string name, location; };
  SmallVector<Identity> original;
  if (report) unwrap(root)->walk<WalkOrder::PreOrder>([&](Operation *op) {
    std::string location;
    llvm::raw_string_ostream(location) << op->getLoc();
    original.push_back({op, op->getName().getStringRef().str(), std::move(location)});
  });
  DenseSet<Operation *> legalizable, unlegalized;
  ConversionConfig options = *unwrap(config);
  options.allowPatternRollback = true;
  options.listener = &changes;
  if (mode == 1) options.unlegalizedOps = &unlegalized;
  if (mode == 2) options.legalizableOps = &legalizable;
  LogicalResult result = failure();
  if (mode == 0) result = applyFullConversion(unwrap(root), *unwrap(target), *unwrap(patterns), options);
  if (mode == 1) result = applyPartialConversion(unwrap(root), *unwrap(target), *unwrap(patterns), options);
  if (mode == 2) result = applyAnalysisConversion(unwrap(root), *unwrap(target), *unwrap(patterns), options);
  if (report) {
    auto snapshots = [&](const DenseSet<Operation *> &selected) {
      llvm::json::Array out;
      for (auto [index, entry] : llvm::enumerate(original))
        if (selected.contains(entry.op))
          out.push_back(llvm::json::Object{{"index", int64_t(index)}, {"name", entry.name}, {"location", entry.location}});
      return out;
    };
    llvm::json::Object object{{"success", succeeded(result)}, {"changed", mode != 2 && succeeded(result) && changes.changed},
      {"rolled_back", mode == 2 || failed(result)}, {"legalizable", snapshots(legalizable)},
      {"unlegalized", snapshots(unlegalized)}, {"unlegalized_complete", mode == 1 && succeeded(result)}};
    std::string json;
    llvm::raw_string_ostream(json) << llvm::json::Value(std::move(object));
    report(wrap(StringRef(json)), data);
  }
  return wrap(result);
}
extern "C" MLIR_CAPI_EXPORTED MlirType beaverConvertCompositeType(
    MlirType type, const MlirType *sources, size_t numSources, MlirType target) {
  if (!type.ptr || !target.ptr || numSources == 0) return type;
  AttrTypeReplacer replacer;
  Type targetType = unwrap(target);
  replacer.addReplacement([sources, numSources, targetType](Type t) -> std::optional<Type> {
    for (size_t i = 0; i < numSources; ++i) { if (t == unwrap(sources[i])) return targetType; }
    return std::nullopt;
  });
  return wrap(replacer.replace(unwrap(type)));
}
namespace {
struct SwitchTypeConversion : public OpConversionPattern<cf::SwitchOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(cf::SwitchOp op, OneToNOpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getFlag().size() != 1) return failure();
    auto flatten = [](auto ranges) {
      SmallVector<Value> values;
      for (ValueRange range : ranges) llvm::append_range(values, range);
      return values;
    };
    auto convertDest = [&](Block *block, ValueRange expected) -> FailureOr<Block *> {
      if (block->isEntryBlock() || block->getArgumentTypes() == expected.getTypes()) return block;
      auto conv = getTypeConverter()->convertBlockSignature(block);
      if (!conv || expected.getTypes() != conv->getConvertedTypes()) return failure();
      return rewriter.applySignatureConversion(block, *conv, getTypeConverter());
    };
    auto defaults = flatten(adaptor.getDefaultOperands());
    auto defaultDest = convertDest(op.getDefaultDestination(), defaults);
    if (failed(defaultDest)) return failure();
    SmallVector<SmallVector<Value>> cases;
    SmallVector<Block *> caseDests;
    for (auto [dest, ranges] : llvm::zip(op.getCaseDestinations(), adaptor.getCaseOperands())) {
      cases.push_back(flatten(ranges));
      auto converted = convertDest(dest, cases.back());
      if (failed(converted)) return failure();
      caseDests.push_back(*converted);
    }
    SmallVector<ValueRange> operands;
    for (auto &values : cases) operands.push_back(values);
    rewriter.replaceOpWithNewOp<cf::SwitchOp>(op, adaptor.getFlag().front(), *defaultDest,
                                            defaults, op.getCaseValuesAttr(), caseDests, operands);
    return success();
  }
};
struct FuncRegionSignatureConversion : public OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(func::FuncOp op, OpAdaptor, ConversionPatternRewriter &rewriter) const override {
    FunctionType type = op.getFunctionType();
    TypeConverter::SignatureConversion result(type.getNumInputs());
    if (failed(getTypeConverter()->convertSignatureArgs(type.getInputs(), result)))
      return failure();
    SmallVector<Type, 1> newResults;
    if (failed(getTypeConverter()->convertTypes(type.getResults(), newResults)))
      return failure();
    if (!op.getBody().empty()) {
      if (failed(rewriter.convertRegionTypes(&op.getBody(), *getTypeConverter(), &result)))
        return failure();
    }
    rewriter.modifyOpInPlace(op, [&] {
      op.setType(FunctionType::get(op.getContext(), result.getConvertedTypes(), newResults));
    });
    return success();
  }
};
} // namespace
extern "C" MLIR_CAPI_EXPORTED void beaverPopulateStructuralTypeConversions(
    MlirConversionTarget target, MlirRewritePatternSet patterns, MlirTypeConverter typeConverter, unsigned domainMask) {
  ConversionTarget &convTarget = *unwrap(target);
  RewritePatternSet &patternSet = *unwrap(patterns);
  TypeConverter *tcPtr = unwrap(typeConverter);
  TypeConverter &tc = *tcPtr;
  if (domainMask & 1) {
    patternSet.add<FuncRegionSignatureConversion>(tc, patternSet.getContext(), 2);
    populateAnyFunctionOpInterfaceTypeConversionPattern(patternSet, tc);
    populateCallOpTypeConversionPattern(patternSet, tc);
    populateReturnOpTypeConversionPattern(patternSet, tc);
    convTarget.addDynamicallyLegalOp<func::FuncOp>([tcPtr](func::FuncOp op) {
      return tcPtr->isSignatureLegal(op.getFunctionType()) && tcPtr->isLegal(&op.getBody());
    });
    convTarget.addDynamicallyLegalOp<LLVM::LLVMFuncOp>([tcPtr](LLVM::LLVMFuncOp op) {
      return tcPtr->isLegal(op.getFunctionType()) && tcPtr->isLegal(&op.getBody());
    });
    convTarget.addDynamicallyLegalOp<func::CallOp>([tcPtr](func::CallOp op) { return tcPtr->isLegal(op); });
    convTarget.addDynamicallyLegalOp<func::ReturnOp>([tcPtr](func::ReturnOp op) { return tcPtr->isLegal(op); });
    convTarget.addDynamicallyLegalOp<LLVM::ReturnOp>([tcPtr](LLVM::ReturnOp op) { return tcPtr->isLegal(op); });
  }
  if (domainMask & 2) {
    patternSet.add<SwitchTypeConversion>(tc, patternSet.getContext(), 2);
    populateBranchOpInterfaceTypeConversionPattern(patternSet, tc);
    cf::populateCFStructuralTypeConversionsAndLegality(tc, patternSet, convTarget);
  }
  if (domainMask & 4) { scf::populateSCFStructuralTypeConversionsAndLegality(tc, patternSet, convTarget); }
}
extern "C" MLIR_CAPI_EXPORTED bool beaverFindNonDominatingUses(
    MlirOperation funcOp, BeaverNonDomUseCallback callback, void *data) {
  Operation *func = unwrap(funcOp);
  if (!func || !callback || func->getNumRegions() == 0 || func->getRegion(0).empty()) return false;
  DominanceInfo dom(func);
  Region &region = func->getRegion(0);
  SmallVector<Block *, 32> stack{&region.front()};
  DenseSet<Block *> seen;
  SmallVector<Block *, 32> order;
  while (!stack.empty()) {
    Block *b = stack.pop_back_val();
    if (!seen.insert(b).second) continue;
    order.push_back(b);
    if (Operation *term = b->getTerminator()) {
      auto succs = term->getSuccessors();
      for (unsigned i = succs.size(); i > 0; --i) stack.push_back(succs[i - 1]);
    }
  }
  for (Block *b : order) {
    for (Operation &op : *b) {
      for (OpOperand &operand : op.getOpOperands()) {
        Value v = operand.get();
        if (!dom.dominates(v, &op)) {
          callback(wrap(v), wrap(&op), static_cast<uint64_t>(operand.getOperandNumber()), data);
        }
      }
    }
  }
  return true;
}
extern "C" MLIR_CAPI_EXPORTED bool beaverBatchLiveOut(
    MlirOperation funcOp, const MlirBlock *blocks, size_t numBlocks,
    const MlirValue *values, size_t numValues, BeaverLiveOutCallback callback, void *data) {
  Operation *func = unwrap(funcOp);
  if (!func || !callback) return false;
  if (numBlocks == 0 || numValues == 0) return true;
  Liveness liveness(func);
  DenseMap<Value, uint64_t> valueIdx;
  valueIdx.reserve(numValues * 2);
  for (size_t i = 0; i < numValues; ++i) {
    if (values[i].ptr) valueIdx.try_emplace(unwrap(values[i]), static_cast<uint64_t>(i));
  }
  for (size_t bi = 0; bi < numBlocks; ++bi) {
    if (!blocks[bi].ptr) continue;
    const LivenessBlockInfo *info = liveness.getLiveness(unwrap(blocks[bi]));
    if (!info) continue;
    for (Value v : info->out()) {
      auto it = valueIdx.find(v);
      if (it != valueIdx.end()) callback(static_cast<uint64_t>(bi), it->second, data);
    }
  }
  return true;
}
