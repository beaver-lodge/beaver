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
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/AnalysisManager.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SetVector.h"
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
namespace {
struct SafepointColoring {
  SmallVector<Type> slotTypes;
  SmallVector<Value> coloredValues;
  SmallVector<size_t> coloredValueSlots;
  SmallVector<SmallVector<Value>> liveAt;
  SmallVector<SmallVector<size_t>> slotsAt;
};
bool computeSafepointColoring(Operation *func, ArrayRef<Operation *> safepoints,
                              DominanceInfo &domInfo, Liveness &liveness,
                              bool excludeEntryArgs, SafepointColoring &out) {
  if (!func || func->getNumRegions() == 0 || func->getRegion(0).empty()) return false;
  Block *entryBlock = &func->getRegion(0).front();
  for (Operation *sp : safepoints) { if (!sp || !func->isProperAncestor(sp)) return false; }
  SmallVector<Value> candidates;
  func->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op == func) {
      for (Region &region : op->getRegions()) {
        for (Block &block : region) {
          if (excludeEntryArgs && &block == entryBlock) continue;
          for (BlockArgument arg : block.getArguments()) candidates.push_back(arg);
        }
      }
      return;
    }
    for (Value res : op->getResults()) candidates.push_back(res);
    for (Region &region : op->getRegions()) {
      for (Block &block : region) { for (BlockArgument arg : block.getArguments()) candidates.push_back(arg); }
    }
  });
  size_t numSp = safepoints.size();
  out.liveAt.resize(numSp);
  out.slotsAt.resize(numSp);
  SmallVector<llvm::SmallBitVector> slotBusy;
  for (Value v : candidates) {
    llvm::SmallBitVector liveMask(numSp, false);
    for (size_t i = 0; i < numSp; ++i) {
      Operation *sp = safepoints[i];
      bool dominates = false;
      if (Operation *defOp = v.getDefiningOp()) { dominates = (defOp != sp) && domInfo.properlyDominates(defOp, sp); } else {
        Block *defBlock = cast<BlockArgument>(v).getOwner();
        dominates = domInfo.dominates(defBlock, sp->getBlock());
      }
      if (dominates && !liveness.isDeadAfter(v, sp)) { liveMask.set(i); }
    }
    if (!liveMask.any()) continue;
    size_t assignedSlot = SIZE_MAX;
    for (size_t s = 0; s < out.slotTypes.size(); ++s) {
      if (out.slotTypes[s] == v.getType() && !slotBusy[s].anyCommon(liveMask)) {
        assignedSlot = s;
        slotBusy[s] |= liveMask;
        break;
      }
    }
    if (assignedSlot == SIZE_MAX) {
      assignedSlot = out.slotTypes.size();
      out.slotTypes.push_back(v.getType());
      slotBusy.push_back(liveMask);
    }
    out.coloredValues.push_back(v);
    out.coloredValueSlots.push_back(assignedSlot);
    for (size_t i = 0; i < numSp; ++i) {
      if (liveMask.test(i)) {
        out.liveAt[i].push_back(v);
        out.slotsAt[i].push_back(assignedSlot);
      }
    }
  }
  return true;
}
struct RestorePathView {
  Block *block;
  ArrayRef<Value> hot;
  ArrayRef<Value> cold;
};
bool repairSSADominanceCore(Operation *func, ArrayRef<RestorePathView> restores,
                            size_t promoteThreshold, StringRef slotAttr,
                            size_t *outRepairedCount, std::string &errOut) {
  if (outRepairedCount) *outRepairedCount = 0;
  if (!func || func->getNumRegions() == 0 || func->getRegion(0).empty()) {
    errOut = "target operation has no body blocks";
    return false;
  }
  Region &region = func->getRegion(0);
  Block *entryBlock = &region.front();
  DominanceInfo dom(func);
  SmallVector<Block *, 32> stack{entryBlock};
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
  struct NonDomUse {
    Value value;
    Operation *op;
    unsigned operandIdx;
  };
  SmallVector<NonDomUse> uses;
  llvm::SetVector<Value> values;
  for (Block *b : order) {
    for (Operation &topOp : *b) {
      topOp.walk([&](Operation *op) {
        for (OpOperand &operand : op->getOpOperands()) {
          Value v = operand.get();
          if (!dom.dominates(v, op)) {
            uses.push_back({v, op, operand.getOperandNumber()});
            values.insert(v);
          }
        }
      });
    }
  }
  if (uses.empty()) return true;

  MLIRContext *ctx = func->getContext();
  if (!ctx->getOrLoadDialect<LLVM::LLVMDialect>()) {
    errOut = "LLVM dialect is not registered in context";
    return false;
  }
  bool isLLVMFunc = isa<LLVM::LLVMFuncOp>(func);
  if (!isLLVMFunc && !ctx->getOrLoadDialect<arith::ArithDialect>()) {
    errOut = "arith dialect is not registered in context";
    return false;
  }
  Type ptrType = LLVM::LLVMPointerType::get(ctx);
  Type i64Type = IntegerType::get(ctx, 64);

  // Snapshot cold live-outs in one Liveness pass before mutating the IR.
  Liveness liveness(func);
  DenseMap<Value, size_t> valueIdx;
  valueIdx.reserve(values.size() * 2);
  for (size_t i = 0; i < values.size(); ++i) valueIdx.try_emplace(values[i], i);

  SmallVector<SmallVector<size_t>> liveAtRestore(restores.size());
  for (size_t ri = 0; ri < restores.size(); ++ri) {
    if (restores[ri].hot.size() != restores[ri].cold.size()) {
      errOut = "restore path hot/cold value counts differ";
      return false;
    }
    Block *rBlock = restores[ri].block;
    if (!rBlock) continue;
    const LivenessBlockInfo *info = liveness.getLiveness(rBlock);
    if (!info) continue;
    for (Value v : info->out()) {
      auto it = valueIdx.find(v);
      if (it != valueIdx.end()) liveAtRestore[ri].push_back(it->second);
    }
    llvm::sort(liveAtRestore[ri]);
    if (!liveAtRestore[ri].empty() && !rBlock->getTerminator()) {
      errOut = "restore block has no terminator";
      return false;
    }
  }

  for (Value v : values) {
    Type storageType = v.getType().isIndex() ? i64Type : v.getType();
    if (!LLVM::isCompatibleType(storageType)) {
      std::string tyStr;
      llvm::raw_string_ostream(tyStr) << v.getType();
      errOut = "unsupported non-LLVM value type in dominance repair: " + tyStr;
      return false;
    }
    if (Operation *defOp = v.getDefiningOp()) {
      if (defOp->hasTrait<OpTrait::IsTerminator>()) {
        errOut = "cannot repair non-dominating use of terminator result";
        return false;
      }
    }
  }

  Location funcLoc = func->getLoc();
  bool tagAllocas = promoteThreshold > 0 && values.size() <= promoteThreshold && !slotAttr.empty();
  OpBuilder entryBuilder = OpBuilder::atBlockBegin(entryBlock);
  Value one = isLLVMFunc
      ? Value(LLVM::ConstantOp::create(entryBuilder, funcLoc, i64Type, entryBuilder.getI64IntegerAttr(1)))
      : Value(arith::ConstantOp::create(entryBuilder, funcLoc, i64Type, entryBuilder.getI64IntegerAttr(1)));
  SmallVector<Value> slots;
  slots.reserve(values.size());
  for (Value v : values) {
    Type storageType = v.getType().isIndex() ? i64Type : v.getType();
    auto allocaOp = LLVM::AllocaOp::create(entryBuilder, funcLoc, ptrType, storageType, one);
    if (tagAllocas) allocaOp->setAttr(slotAttr, entryBuilder.getUnitAttr());
    Value slot = allocaOp.getRes();
    slots.push_back(slot);

    OpBuilder storeBuilder(ctx);
    if (Operation *defOp = v.getDefiningOp()) {
      storeBuilder.setInsertionPointAfter(defOp);
    } else {
      storeBuilder.setInsertionPointToStart(cast<BlockArgument>(v).getOwner());
    }
    Value toStore = v.getType().isIndex()
        ? Value(arith::IndexCastOp::create(storeBuilder, v.getLoc(), i64Type, v))
        : v;
    LLVM::StoreOp::create(storeBuilder, v.getLoc(), toStore, slot);
  }

  auto isReusable = [&](Value v) -> bool {
    if (v.getParentBlock() == entryBlock) return true;
    Operation *defOp = v.getDefiningOp();
    if (!defOp || defOp->getNumOperands() != 0) return false;
    StringRef name = defOp->getName().getStringRef();
    return name == "arith.constant" || name == "llvm.mlir.constant" ||
           name == "llvm.mlir.undef" || name == "llvm.mlir.zero";
  };
  auto isAllocaBacked = [&](Value ptr) -> bool {
    DenseSet<Value> visited;
    while (ptr && visited.insert(ptr).second) {
      Operation *defOp = ptr.getDefiningOp();
      if (!defOp) return false;
      if (isa<LLVM::AllocaOp>(defOp)) return true;
      if (isa<LLVM::GEPOp>(defOp) && defOp->getNumOperands() > 0) {
        ptr = defOp->getOperand(0);
        continue;
      }
      return false;
    }
    return false;
  };

  struct ColdResolver {
    Block *entryBlock;
    Block *rBlock;
    OpBuilder &rb;
    IRMapping &mapping;
    DenseSet<Operation *> visiting;
    std::string &errOut;
    llvm::function_ref<bool(Value)> isAllocaBacked;

    LogicalResult checkLegalOp(Operation *opToCheck) {
      StringRef name = opToCheck->getName().getStringRef();
      bool illegalLoad = (name == "llvm.load" && opToCheck->getNumOperands() > 0 &&
                          isAllocaBacked(opToCheck->getOperand(0)));
      if (name == "llvm.call" || name == "func.call" || illegalLoad) {
        std::string s;
        llvm::raw_string_ostream(s) << *opToCheck;
        errOut = "illegal side-effecting op in cold recovery restore: " + s;
        return failure();
      }
      return success();
    }

    FailureOr<Value> resolve(Value v) {
      if (v.getParentBlock() == entryBlock || v.getParentBlock() == rBlock) return v;
      if (Value mapped = mapping.lookupOrNull(v)) return mapped;
      Operation *defOp = v.getDefiningOp();
      if (!defOp) {
        std::string s;
        llvm::raw_string_ostream(s) << v;
        errOut = "unrestorable block argument: " + s;
        return failure();
      }
      if (failed(checkLegalOp(defOp))) return failure();
      if (!visiting.insert(defOp).second) {
        errOut = "cycle while rematerializing value in cold recovery restore";
        return failure();
      }
      auto leave = llvm::scope_exit([&] { visiting.erase(defOp); });
      if (defOp->getNumRegions() == 0) {
        for (Value operand : defOp->getOperands()) {
          if (failed(resolve(operand))) return failure();
        }
      } else {
        bool ok = true;
        defOp->walk([&](Operation *nested) {
          if (!ok) return;
          if (nested != defOp && failed(checkLegalOp(nested))) {
            ok = false;
            return;
          }
          for (Value operand : nested->getOperands()) {
            Block *pb = operand.getParentBlock();
            if (!pb || !defOp->isAncestor(pb->getParentOp())) {
              if (failed(resolve(operand))) {
                ok = false;
                return;
              }
            }
          }
        });
        if (!ok) return failure();
      }
      rb.clone(*defOp, mapping);
      Value cloned = mapping.lookupOrNull(v);
      if (!cloned) {
        errOut = "failed to clone op during cold recovery restore";
        return failure();
      }
      return cloned;
    }
  };

  for (size_t ri = 0; ri < restores.size(); ++ri) {
    if (liveAtRestore[ri].empty()) continue;
    Block *rBlock = restores[ri].block;
    Operation *term = rBlock->getTerminator();
    OpBuilder rb(term);
    Location rLoc = term->getLoc();
    IRMapping mapping;

    SmallVector<Value> structParentOrder;
    DenseMap<Value, SmallVector<Value>> structFields;

    auto tryInvertBoolExt = [&](Value hotVal, Value coldVal) {
      Value inner;
      if (auto ext = hotVal.getDefiningOp<arith::ExtUIOp>()) {
        inner = ext.getIn();
      } else if (auto zext = hotVal.getDefiningOp<LLVM::ZExtOp>()) {
        inner = zext.getArg();
      }
      if (!inner || !inner.getType().isInteger(1)) return;
      if (isReusable(inner) || mapping.contains(inner)) return;
      auto intTy = dyn_cast<IntegerType>(coldVal.getType());
      if (!intTy) return;
      Value zero = isLLVMFunc
          ? Value(LLVM::ConstantOp::create(rb, rLoc, intTy, rb.getIntegerAttr(intTy, 0)))
          : Value(arith::ConstantOp::create(rb, rLoc, intTy, rb.getIntegerAttr(intTy, 0)));
      Value cmp = isLLVMFunc
          ? Value(LLVM::ICmpOp::create(rb, rLoc, LLVM::ICmpPredicate::ne, coldVal, zero))
          : Value(arith::CmpIOp::create(rb, rLoc, arith::CmpIPredicate::ne, coldVal, zero));
      mapping.map(inner, cmp);
    };

    const auto &path = restores[ri];
    for (size_t k = 0; k < path.hot.size(); ++k) {
      Value hotVal = path.hot[k];
      Value coldVal = path.cold[k];
      if (!hotVal || !coldVal) continue;
      if (!isReusable(hotVal) && !mapping.contains(hotVal)) {
        mapping.map(hotVal, coldVal);
      }
      tryInvertBoolExt(hotVal, coldVal);
      if (auto extract = hotVal.getDefiningOp<LLVM::ExtractValueOp>()) {
        ArrayRef<int64_t> pos = extract.getPosition();
        if (pos.size() == 1) {
          Value parent = extract.getContainer();
          if (auto structTy = dyn_cast<LLVM::LLVMStructType>(parent.getType())) {
            size_t numFields = structTy.getBody().size();
            int64_t idx = pos[0];
            if (numFields > 0 && idx >= 0 && static_cast<size_t>(idx) < numFields &&
                coldVal.getType() == structTy.getBody()[idx] &&
                !isReusable(parent) && !mapping.contains(parent)) {
              auto [it, inserted] = structFields.try_emplace(parent, numFields, Value());
              if (inserted) structParentOrder.push_back(parent);
              if (!it->second[idx]) it->second[idx] = coldVal;
            }
          }
        }
      }
    }
    for (Value parent : structParentOrder) {
      if (mapping.contains(parent)) continue;
      auto &fields = structFields[parent];
      if (llvm::all_of(fields, [](Value f) { return static_cast<bool>(f); })) {
        Value agg = LLVM::UndefOp::create(rb, rLoc, parent.getType());
        for (size_t f = 0; f < fields.size(); ++f) {
          agg = LLVM::InsertValueOp::create(rb, rLoc, agg, fields[f], ArrayRef<int64_t>{static_cast<int64_t>(f)});
        }
        mapping.map(parent, agg);
      }
    }

    ColdResolver resolver{entryBlock, rBlock, rb, mapping, {}, errOut, isAllocaBacked};
    for (size_t vi : liveAtRestore[ri]) {
      Value v = values[vi];
      if (v.getParentBlock() == rBlock) continue;
      auto resolved = resolver.resolve(v);
      if (failed(resolved)) return false;
      Value coldVal = *resolved;
      Value toStore = v.getType().isIndex()
          ? Value(arith::IndexCastOp::create(rb, rLoc, i64Type, coldVal))
          : coldVal;
      LLVM::StoreOp::create(rb, rLoc, toStore, slots[vi]);
    }
  }

  DenseMap<std::pair<Block *, Value>, Value> loadedCache;
  for (const NonDomUse &u : uses) {
    size_t vi = valueIdx[u.value];
    Value slot = slots[vi];
    Type origType = u.value.getType();
    Type storageType = origType.isIndex() ? i64Type : origType;
    Block *useBlock = u.op->getBlock();
    Value loadedVal;
    if (useBlock == entryBlock) {
      OpBuilder loadBuilder(u.op);
      loadedVal = LLVM::LoadOp::create(loadBuilder, u.op->getLoc(), storageType, slot).getRes();
      if (origType.isIndex()) {
        loadedVal = arith::IndexCastOp::create(loadBuilder, u.op->getLoc(), origType, loadedVal);
      }
    } else {
      auto key = std::make_pair(useBlock, u.value);
      auto it = loadedCache.find(key);
      if (it != loadedCache.end()) {
        loadedVal = it->second;
      } else {
        OpBuilder loadBuilder = OpBuilder::atBlockBegin(useBlock);
        loadedVal = LLVM::LoadOp::create(loadBuilder, u.op->getLoc(), storageType, slot).getRes();
        if (origType.isIndex()) {
          loadedVal = arith::IndexCastOp::create(loadBuilder, u.op->getLoc(), origType, loadedVal);
        }
        loadedCache.try_emplace(key, loadedVal);
      }
    }
    u.op->setOperand(u.operandIdx, loadedVal);
  }
  if (outRepairedCount) *outRepairedCount = values.size();
  return true;
}
} // namespace
extern "C" MLIR_CAPI_EXPORTED bool beaverAnalyzeSafepoints(
    void *session, MlirOperation funcOp, const MlirOperation *safepointOps,
    size_t numSafepoints, bool excludeEntryArgs, BeaverSafepointCallback callback, void *userData) {
  Operation *func = unwrap(funcOp);
  if (!func || !callback) return false;
  SmallVector<Operation *> sps;
  for (size_t i = 0; i < numSafepoints; ++i) sps.push_back(unwrap(safepointOps[i]));
  SafepointColoring coloring;
  if (session) {
    auto &s = *static_cast<Session *>(session);
    if (!s.contains(func)) return false;
    AnalysisManager am(s.analyses);
    auto &dom = am.getAnalysis<DominanceInfo>();
    auto &live = am.getAnalysis<Liveness>();
    if (!computeSafepointColoring(func, sps, dom, live, excludeEntryArgs, coloring)) return false;
  } else {
    DominanceInfo dom(func);
    Liveness live(func);
    if (!computeSafepointColoring(func, sps, dom, live, excludeEntryArgs, coloring)) return false;
  }
  SmallVector<MlirType> wrappedSlotTypes;
  for (Type t : coloring.slotTypes) wrappedSlotTypes.push_back(wrap(t));
  SmallVector<MlirValue> wrappedColoredValues;
  for (Value v : coloring.coloredValues) wrappedColoredValues.push_back(wrap(v));
  if (numSafepoints == 0) {
    callback(0, nullptr, 0, nullptr, nullptr, SIZE_MAX, {nullptr}, 0, nullptr, nullptr, userData);
    return true;
  }
  for (size_t i = 0; i < numSafepoints; ++i) {
    SmallVector<MlirValue> wrappedLive;
    for (Value v : coloring.liveAt[i]) wrappedLive.push_back(wrap(v));
    callback(wrappedSlotTypes.size(), wrappedSlotTypes.data(), wrappedColoredValues.size(), wrappedColoredValues.data(),
             coloring.coloredValueSlots.data(), i, safepointOps[i],
             wrappedLive.size(), wrappedLive.data(), coloring.slotsAt[i].data(), userData);
  }
  return true;
}
extern "C" MLIR_CAPI_EXPORTED bool beaverLowerResumableCFG(
    MlirOperation funcOp, const MlirOperation *safepointOps, size_t numSafepoints,
    MlirStringRef saveOpName, MlirStringRef loadOpName, intptr_t stateArgIndex,
    intptr_t frameArgIndex, intptr_t slotStrideBytes, uint64_t *outFrameBytes) {
  if (outFrameBytes) *outFrameBytes = 0;
  Operation *func = unwrap(funcOp);
  if (!func || func->getNumRegions() == 0 || func->getRegion(0).empty()) return false;
  if (slotStrideBytes < 0) return false;
  if (numSafepoints == 0) return true;
  SmallVector<Operation *> sps;
  for (size_t i = 0; i < numSafepoints; ++i) {
    Operation *sp = unwrap(safepointOps[i]);
    if (!sp || !func->isProperAncestor(sp)) return false;
    sps.push_back(sp);
  }
  DominanceInfo initialDom(func);
  Liveness initialLiveness(func);
  SafepointColoring coloring;
  if (!computeSafepointColoring(func, sps, initialDom, initialLiveness, true, coloring))
    return false;
  Location funcLoc = func->getLoc();
  Region &body = func->getRegion(0);
  Block *initialEntry = &body.front();
  bool useFramePtr = frameArgIndex >= 0;
  Value framePtr;
  SmallVector<uint64_t> slotByteOffsets(coloring.slotTypes.size(), 0);
  if (useFramePtr) {
    if (static_cast<size_t>(frameArgIndex) >= initialEntry->getNumArguments()) return false;
    framePtr = initialEntry->getArgument(frameArgIndex);
    if (!isa<LLVM::LLVMPointerType>(framePtr.getType())) return false;
    DataLayout dl = DataLayout::closest(func);
    uint64_t runningOffset = 0;
    for (size_t s = 0; s < coloring.slotTypes.size(); ++s) {
      Type st = coloring.slotTypes[s];
      Type storageType = st.isIndex() ? IntegerType::get(func->getContext(), 64) : st;
      if (!LLVM::isCompatibleType(storageType)) return false;
      llvm::TypeSize typeSize = dl.getTypeSize(storageType);
      if (typeSize.isScalable()) return false;
      uint64_t byteSize = typeSize.getFixedValue();
      if (slotStrideBytes > 0) {
        if (byteSize > static_cast<uint64_t>(slotStrideBytes)) return false;
        slotByteOffsets[s] = s * static_cast<uint64_t>(slotStrideBytes);
        runningOffset = (s + 1) * static_cast<uint64_t>(slotStrideBytes);
      } else {
        uint64_t align = std::max<uint64_t>(1, dl.getTypeABIAlignment(storageType));
        uint64_t aligned = llvm::alignTo(runningOffset, align);
        slotByteOffsets[s] = aligned;
        runningOffset = aligned + byteSize;
      }
    }
    if (outFrameBytes) *outFrameBytes = runningOffset;
  }
  auto buildSlotPtr = [&](OpBuilder &builder, Location loc, size_t slotIdx) -> Value {
    uint64_t offset = slotByteOffsets[slotIdx];
    if (offset == 0) return framePtr;
    Type ptrType = LLVM::LLVMPointerType::get(func->getContext());
    Type i8Type = builder.getI8Type();
    if (offset <= static_cast<uint64_t>(INT32_MAX)) {
      return LLVM::GEPOp::create(builder, loc, ptrType, i8Type, framePtr,
                                 ArrayRef<LLVM::GEPArg>{static_cast<int32_t>(offset)})
          .getRes();
    }
    Value dynIdx = LLVM::ConstantOp::create(builder, loc, builder.getI64Type(), builder.getI64IntegerAttr(offset))
                       .getRes();
    return LLVM::GEPOp::create(builder, loc, ptrType, i8Type, framePtr, ArrayRef<LLVM::GEPArg>{dynIdx})
        .getRes();
  };
  // Split with temporary branches so dominance still describes linear execution.
  // Each live value uses the same slot and storage type for save and reload.
  SmallVector<Block *> resumeBlocks;
  SmallVector<SmallVector<Value>> reloadedAt(numSafepoints);
  for (auto [i, sp] : llvm::enumerate(sps)) {
    Location loc = sp->getLoc();
    Block *preBlock = sp->getBlock();
    Block *resume = preBlock->splitBlock(std::next(Block::iterator(sp)));
    resumeBlocks.push_back(resume);
    OpBuilder save(sp), load = OpBuilder::atBlockBegin(resume);
    for (auto [value, slot] : llvm::zip(coloring.liveAt[i], coloring.slotsAt[i])) {
      Type type = value.getType();
      Value loaded;
      if (useFramePtr) {
        Type storage = type.isIndex() ? save.getI64Type() : type;
        Value stored = type.isIndex() ? arith::IndexCastOp::create(save, loc, storage, value) : value;
        LLVM::StoreOp::create(save, loc, stored, buildSlotPtr(save, loc, slot));
        loaded = LLVM::LoadOp::create(load, loc, storage, buildSlotPtr(load, loc, slot));
        if (type.isIndex()) loaded = arith::IndexCastOp::create(load, loc, type, loaded);
      } else {
        OperationState storeState(loc, unwrap(saveOpName)), loadState(loc, unwrap(loadOpName));
        for (auto *state : {&storeState, &loadState}) {
          state->addAttribute("slot", save.getI64IntegerAttr(slot));
          state->addAttribute("safepoint", save.getI64IntegerAttr(i + 1));
        }
        storeState.addOperands(value);
        save.create(storeState);
        loadState.addTypes(type);
        loaded = load.create(loadState)->getResult(0);
      }
      reloadedAt[i].push_back(loaded);
    }
    save.setInsertionPointToEnd(preBlock);
    cf::BranchOp::create(save, loc, resume);
  }
  DominanceInfo splitDom(func);
  SmallVector<SmallVector<Value>> hotAt = coloring.liveAt;
  for (size_t rev = numSafepoints; rev > 0; --rev) {
    size_t i = rev - 1;
    Block *resumeBlock = resumeBlocks[i];
    for (size_t k = 0; k < coloring.liveAt[i].size(); ++k) {
      Value origVal = coloring.liveAt[i][k];
      Value reloaded = reloadedAt[i][k];
      origVal.replaceUsesWithIf(reloaded, [&](OpOperand &use) {
        Operation *user = use.getOwner();
        if (user == reloaded.getDefiningOp()) return false;
        return splitDom.dominates(resumeBlock, user->getBlock());
      });
      for (size_t j = 0; j < numSafepoints; ++j) {
        if (j == i || !splitDom.dominates(resumeBlock, sps[j]->getBlock())) continue;
        for (Value &hotVal : hotAt[j]) {
          if (hotVal == origVal) hotVal = reloaded;
        }
      }
    }
  }
  // Replace each temporary branch and safepoint with a suspend return.
  bool isLLVMFunc = isa<LLVM::LLVMFuncOp>(func);
  SmallVector<Type> funcResTypes;
  if (auto fnOp = dyn_cast<FunctionOpInterface>(func)) { llvm::append_range(funcResTypes, fnOp.getResultTypes()); }
  for (size_t i = 0; i < numSafepoints; ++i) {
    Operation *sp = sps[i];
    Location loc = sp->getLoc();
    Operation *tempBr = sp->getBlock()->getTerminator();
    OpBuilder builder(tempBr);
    auto constant = [&](OpBuilder &b, Type type, int64_t value) -> Value {
      auto attr = b.getIntegerAttr(type, value);
      return isLLVMFunc ? Value(LLVM::ConstantOp::create(b, loc, type, attr))
                        : Value(arith::ConstantOp::create(b, loc, type, attr));
    };
    SmallVector<Value> results;
    if (funcResTypes.size() == 1 && isa<IntegerType, IndexType>(funcResTypes[0]))
      results.push_back(constant(builder, funcResTypes[0], i + 1));
    else if (!funcResTypes.empty() &&
             !(funcResTypes.size() == 1 && isa<LLVM::LLVMVoidType>(funcResTypes[0]))) return false;
    if (isLLVMFunc) LLVM::ReturnOp::create(builder, loc, results);
    else func::ReturnOp::create(builder, loc, results);
    tempBr->erase();
    if (!sp->use_empty() && sp->getNumResults() == 1 && isa<IntegerType>(sp->getResult(0).getType())) {
      OpBuilder resumeBuilder = OpBuilder::atBlockBegin(resumeBlocks[i]);
      sp->getResult(0).replaceAllUsesWith(constant(resumeBuilder, sp->getResult(0).getType(), 0));
    }
    if (sp->use_empty()) sp->erase();
  }
  // Dispatch entry to the original body or a resume block.
  Block *originalEntry = &body.front();
  Block *dispatchBlock = new Block();
  body.getBlocks().insert(body.begin(), dispatchBlock);
  for (BlockArgument arg : originalEntry->getArguments()) {
    BlockArgument newArg = dispatchBlock->addArgument(arg.getType(), arg.getLoc());
    arg.replaceAllUsesWith(newArg);
  }
  while (originalEntry->getNumArguments() > 0) { originalEntry->eraseArgument(0); }
  OpBuilder entryBuilder = OpBuilder::atBlockBegin(dispatchBlock);
  Value stateValue;
  if (stateArgIndex >= 0 && static_cast<size_t>(stateArgIndex) < dispatchBlock->getNumArguments()) {
    stateValue = dispatchBlock->getArgument(stateArgIndex);
    if (stateValue.getType().isIndex()) {
      stateValue = arith::IndexCastOp::create(entryBuilder, funcLoc, entryBuilder.getI32Type(), stateValue);
    }
  } else {
    OperationState stateOp(funcLoc, "coro.state");
    stateOp.addTypes(entryBuilder.getI32Type());
    stateValue = entryBuilder.create(stateOp)->getResult(0);
  }
  IntegerType switchIntType = dyn_cast<IntegerType>(stateValue.getType());
  if (!switchIntType) return false;
  SmallVector<APInt> caseValues;
  SmallVector<ValueRange> caseOperands;
  for (size_t i = 0; i < numSafepoints; ++i) {
    caseValues.push_back(APInt(switchIntType.getWidth(), i + 1));
    caseOperands.push_back(ValueRange{});
  }
  cf::SwitchOp::create(entryBuilder, funcLoc, stateValue, originalEntry, ValueRange{},
                       caseValues, resumeBlocks, caseOperands);
  // Repair any non-dominating SSA uses across diamond/loop CFGs via the shared dominance repair engine.
  SmallVector<SmallVector<Value>> restoreHot(numSafepoints);
  SmallVector<SmallVector<Value>> restoreCold(numSafepoints);
  SmallVector<RestorePathView> restorePaths;
  restorePaths.reserve(numSafepoints);
  for (size_t i = 0; i < numSafepoints; ++i) {
    for (size_t k = 0; k < coloring.liveAt[i].size(); ++k) {
      Value reloaded = reloadedAt[i][k];
      restoreHot[i].push_back(hotAt[i][k]);
      restoreCold[i].push_back(reloaded);
      if (hotAt[i][k] != coloring.liveAt[i][k]) {
        restoreHot[i].push_back(coloring.liveAt[i][k]);
        restoreCold[i].push_back(reloaded);
      }
    }
    restorePaths.push_back({resumeBlocks[i], restoreHot[i], restoreCold[i]});
  }
  size_t repairedCount = 0;
  std::string repairErr;
  if (!repairSSADominanceCore(func, restorePaths, 64, "beaver.recovery_slot", &repairedCount, repairErr)) {
    return false;
  }
  return true;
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
extern "C" MLIR_CAPI_EXPORTED bool beaverRepairSSADominance(
    MlirOperation funcOp, const BeaverRestorePath *restores, size_t numRestores,
    size_t promoteThreshold, MlirStringRef slotAttr, size_t *outRepairedCount,
    MlirStringCallback errCallback, void *errData) {
  Operation *func = unwrap(funcOp);
  SmallVector<SmallVector<Value>> hotStorage(numRestores);
  SmallVector<SmallVector<Value>> coldStorage(numRestores);
  SmallVector<RestorePathView> views;
  views.reserve(numRestores);
  for (size_t i = 0; i < numRestores; ++i) {
    const BeaverRestorePath &p = restores[i];
    if (p.count > 0 && (!p.hot || !p.cold)) {
      if (errCallback) errCallback(wrap(StringRef("null hot/cold value buffer in restore path")), errData);
      return false;
    }
    hotStorage[i].reserve(p.count);
    coldStorage[i].reserve(p.count);
    for (size_t k = 0; k < p.count; ++k) {
      hotStorage[i].push_back(p.hot[k].ptr ? unwrap(p.hot[k]) : Value());
      coldStorage[i].push_back(p.cold[k].ptr ? unwrap(p.cold[k]) : Value());
    }
    views.push_back({p.block.ptr ? unwrap(p.block) : nullptr, hotStorage[i], coldStorage[i]});
  }
  std::string errMsg;
  bool ok = repairSSADominanceCore(func, views, promoteThreshold, unwrap(slotAttr), outRepairedCount, errMsg);
  if (!ok && errCallback && !errMsg.empty()) {
    errCallback(wrap(StringRef(errMsg)), errData);
  }
  return ok;
}
