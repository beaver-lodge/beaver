#include "mlir/CAPI/Beaver.h"
#include "mlir/CAPI/Execution.h"
#include "mlir/CAPI/IRMapping.h"
#include "mlir/CAPI/Rewrite.h"
#include "mlir-c/BuiltinAttributes.h"
#include "mlir/CAPI/Pass.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/ExtensibleDialect.h"
#include "mlir/Transforms/CompositePass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/VCSRevision.h"
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace mlir;
MLIR_CAPI_EXPORTED uint64_t beaverValueIdentity(MlirValue value) { return reinterpret_cast<uintptr_t>(value.ptr); }
MLIR_CAPI_EXPORTED uint64_t beaverBlockIdentity(MlirBlock block) { return reinterpret_cast<uintptr_t>(block.ptr); }
MLIR_CAPI_EXPORTED uint64_t beaverOperationIdentity(MlirOperation op) { return reinterpret_cast<uintptr_t>(op.ptr); }
MLIR_CAPI_EXPORTED void beaverRegionEraseUnreachableBlocks(MlirRegion region) {
  IRRewriter rewriter(unwrap(region)->getContext());
  (void)eraseUnreachableBlocks(rewriter, *unwrap(region));
}
MLIR_CAPI_EXPORTED bool beaverContextIsMultithreadingEnabled(MlirContext context) {
  return unwrap(context)->isMultithreadingEnabled();
}
MLIR_CAPI_EXPORTED bool beaverContextEnableThreadSafeLocking(MlirContext context) {
  unwrap(context)->enableThreadSafeLocking();
  return true;
}
MLIR_CAPI_EXPORTED bool beaverContextIsThreadSafeLockingEnabled(MlirContext context) {
  return unwrap(context)->isThreadSafeLockingEnabled();
}
MLIR_CAPI_EXPORTED MlirAttribute beaverOperationGetProperties(MlirOperation operation) {
  return wrap(unwrap(operation)->getPropertiesAsAttribute());
}
MLIR_CAPI_EXPORTED MlirLogicalResult beaverOperationSetProperties(MlirOperation operation, MlirAttribute properties) {
  Operation *op = unwrap(operation);
  if (!properties.ptr || unwrap(properties).getContext() != op->getContext()) return wrap(failure());
  // Conversion may partially write properties before failing. Commit only a successful conversion, leaving both
  // properties and discardable attrs intact.
  Operation *copy = op->clone();
  LogicalResult result = copy->setPropertiesFromAttribute(unwrap(properties), [&] { return op->emitError(); });
  if (succeeded(result)) op->copyProperties(copy->getPropertiesStorage());
  copy->destroy();
  return wrap(result);
}
MLIR_CAPI_EXPORTED void beaverOperationDestroyIterative(MlirOperation operation) {
  Operation *root = unwrap(operation);
  if (!root) return;
  llvm::SmallVector<Operation *> operations;
  llvm::SmallVector<Block *> blocks;
  llvm::SmallVector<Operation *> pending{root};
  while (!pending.empty()) {
    Operation *current = pending.pop_back_val();
    operations.push_back(current);
    for (Region &region : current->getRegions()) {
      for (Block &block : region) {
        blocks.push_back(&block);
        for (Operation &nested : block) pending.push_back(&nested);
      }
    }
  }
  // Break SSA and block-argument use lists before unlinking any operation. Operation::dropAllReferences() cannot be
  // used here because it recursively visits nested regions, which is precisely the failure mode this API avoids.
  for (Operation *current : operations) current->dropAllUses();
  for (Block *block : blocks)
    for (BlockArgument argument : block->getArguments()) argument.dropAllUses();
  // Pre-order collection guarantees that reverse order destroys every nested operation before its parent. Each native
  // destructor therefore sees only empty nested blocks and has bounded recursion depth.
  for (auto iterator = operations.rbegin(); iterator != operations.rend(); ++iterator) {
    Operation *current = *iterator;
    if (current->getBlock()) current->remove();
    current->destroy();
  }
}
namespace {
using MemoryEffectList = llvm::SmallVectorImpl<MemoryEffects::EffectInstance>;
template <typename Fill>
void emitEffects(MlirBeaverMemoryEffectInstancesList sink, Fill fill) {
  llvm::SmallVector<MemoryEffects::EffectInstance> effects;
  fill(effects);
  for (auto &effect : effects) beaverMemoryEffectInstancesListAppend(sink, wrap(&effect));
}
static llvm::SmallVector<NamedAttribute> collectInherentAttributes(Operation *operation) {
  llvm::SmallVector<NamedAttribute> attributes;
  operation->getName().walkInherentAttrs(operation, [&](llvm::StringRef name, Attribute &attribute) {
    if (attribute) attributes.emplace_back(StringAttr::get(operation->getContext(), name), attribute);
  });
  return attributes;
}
static std::mutex transientScopeMutex;
static std::unordered_set<MLIRContext *> transientScopeContexts;
/// A reusable pool with a nominal MLIR parallelism limit and elastic workers. MLIR uses `getMaxConcurrency()` to bound
/// ordinary parallel algorithms. The pool itself may grow past that number when active work synchronously waits for
/// BEAM callbacks which start nested MLIR work on the same shared pool.
class BeaverElasticThreadPool final : public llvm::ThreadPoolInterface {
public:
  explicit BeaverElasticThreadPool(unsigned maxConcurrency) : maxConcurrency(std::max(1u, maxConcurrency)) {}
  ~BeaverElasticThreadPool() override {
    {
      std::unique_lock<std::mutex> lock(mutex);
      completion.wait(lock, [this]() { return outstanding == 0; });
      shuttingDown = true;
    }
    available.notify_all();
    for (std::thread &thread : threads) thread.join();
  }
  void wait() override {
    std::unique_lock<std::mutex> lock(mutex);
    completion.wait(lock, [this]() { return outstanding == 0; });
  }
  void wait(llvm::ThreadPoolTaskGroup &group) override {
    std::unique_lock<std::mutex> lock(mutex);
    completion.wait(lock, [this, &group]() {
      auto it = groupOutstanding.find(&group);
      return it == groupOutstanding.end() || it->second == 0;
    });
  }
  unsigned getMaxConcurrency() const override { return maxConcurrency; }
private:
  void asyncEnqueue(llvm::unique_function<void()> task, llvm::ThreadPoolTaskGroup *group) override {
    std::lock_guard<std::mutex> lock(mutex);
    assert(!shuttingDown && "queueing work during pool destruction");
    tasks.emplace_back([execution = beaver::currentExecution(), task = std::move(task)]() mutable {
      beaver::ExecutionScope scope(execution);
      task();
    }, group);
    ++outstanding;
    if (group) ++groupOutstanding[group];
    const size_t inactiveWorkers = threads.size() - activeWorkers;
    if (tasks.size() > inactiveWorkers)
      threads.emplace_back([this]() { workerLoop(); });
    else
      available.notify_one();
  }
  void workerLoop() {
    while (true) {
      llvm::unique_function<void()> task;
      llvm::ThreadPoolTaskGroup *group = nullptr;
      {
        std::unique_lock<std::mutex> lock(mutex);
        available.wait(lock, [this]() { return shuttingDown || !tasks.empty(); });
        if (shuttingDown && tasks.empty()) return;
        task = std::move(tasks.front().first);
        group = tasks.front().second;
        tasks.pop_front();
        ++activeWorkers;
      }
      task();
      {
        std::lock_guard<std::mutex> lock(mutex);
        --activeWorkers;
        --outstanding;
        if (group) {
          auto it = groupOutstanding.find(group);
          if (--it->second == 0) groupOutstanding.erase(it);
        }
      }
      completion.notify_all();
    }
  }
  const unsigned maxConcurrency;
  std::mutex mutex;
  std::condition_variable available;
  std::condition_variable completion;
  std::deque<std::pair<llvm::unique_function<void()>, llvm::ThreadPoolTaskGroup *>> tasks;
  std::vector<std::thread> threads;
  std::unordered_map<llvm::ThreadPoolTaskGroup *, size_t> groupOutstanding;
  size_t activeWorkers = 0;
  size_t outstanding = 0;
  bool shuttingDown = false;
};
} // namespace
MLIR_CAPI_EXPORTED MlirStringRef beaverSymbolTableGetDefaultVisibilityAttributeName(void) {
  return wrap(SymbolOpInterface::getDefaultVisibilityAttrName());
}
static_assert(int(SymbolTable::Visibility::Public) == MlirBeaverSymbolVisibilityPublic);
static_assert(int(SymbolTable::Visibility::Private) == MlirBeaverSymbolVisibilityPrivate);
static_assert(int(SymbolTable::Visibility::Nested) == MlirBeaverSymbolVisibilityNested);
MLIR_CAPI_EXPORTED MlirBeaverSymbolVisibility beaverSymbolTableGetSymbolVisibility(MlirOperation symbol) {
  return static_cast<MlirBeaverSymbolVisibility>(SymbolTable::getSymbolVisibility(unwrap(symbol)));
}
MLIR_CAPI_EXPORTED void beaverSymbolTableSetSymbolVisibility(MlirOperation symbol,
                                                             MlirBeaverSymbolVisibility visibility) {
  if (visibility < MlirBeaverSymbolVisibilityPublic || visibility > MlirBeaverSymbolVisibilityNested)
    llvm_unreachable("unknown Beaver symbol visibility");
  SymbolTable::setSymbolVisibility(unwrap(symbol), static_cast<SymbolTable::Visibility>(visibility));
}
static void collectAttrSymbols(Attribute attr, llvm::SetVector<llvm::StringRef> &seen) {
  if (!attr)
    return;
  attr.walk([&](Attribute nested) {
    if (auto symRef = llvm::dyn_cast<SymbolRefAttr>(nested))
      seen.insert(symRef.getRootReference().getValue());
  });
}
MLIR_CAPI_EXPORTED void beaverSymbolTableWalkReferencedSymbols(MlirOperation root, MlirStringCallback callback,
                                                               void *userData) {
  Operation *op = unwrap(root);
  if (!op)
    return;
  llvm::SetVector<llvm::StringRef> seen;
  bool usedFastPath = op->getNumRegions() > 0;
  if (usedFastPath) {
    for (Region &region : op->getRegions()) {
      if (auto uses = SymbolTable::getSymbolUses(&region)) {
        for (const SymbolTable::SymbolUse &use : *uses)
          seen.insert(use.getSymbolRef().getRootReference().getValue());
      } else {
        usedFastPath = false;
        break;
      }
    }
  }
  if (!usedFastPath) {
    seen.clear();
    op->walk([&](Operation *child) {
      if (child == op && op->getNumRegions() > 0)
        return;
      for (NamedAttribute na : collectInherentAttributes(child))
        collectAttrSymbols(na.getValue(), seen);
      for (NamedAttribute na : child->getDiscardableAttrDictionary())
        collectAttrSymbols(na.getValue(), seen);
    });
  }
  for (llvm::StringRef sym : seen)
    callback(wrap(sym), userData);
}
MLIR_CAPI_EXPORTED bool beaverOperationHasInherentAttributeByName(MlirOperation operation, MlirStringRef name) {
  Operation *op = unwrap(operation);
  if (op->getName().getOpPropertyByteSize() == 0) return false;
  return op->getInherentAttr(unwrap(name)).has_value();
}
MLIR_CAPI_EXPORTED MlirAttribute beaverOperationGetInherentAttributeByName(MlirOperation operation,
                                                                           MlirStringRef name) {
  Operation *op = unwrap(operation);
  if (op->getName().getOpPropertyByteSize() == 0) return {};
  std::optional<Attribute> attribute = op->getInherentAttr(unwrap(name));
  return attribute ? wrap(*attribute) : MlirAttribute{};
}
MLIR_CAPI_EXPORTED intptr_t beaverOperationGetNumInherentAttributes(MlirOperation operation) {
  return static_cast<intptr_t>(collectInherentAttributes(unwrap(operation)).size());
}
MLIR_CAPI_EXPORTED MlirNamedAttribute beaverOperationGetInherentAttribute(MlirOperation operation, intptr_t position) {
  llvm::SmallVector<NamedAttribute> attributes = collectInherentAttributes(unwrap(operation));
  assert(position >= 0 && static_cast<size_t>(position) < attributes.size() &&
         "inherent attribute position out of bounds");
  NamedAttribute attribute = attributes[position];
  return MlirNamedAttribute{wrap(attribute.getName()), wrap(attribute.getValue())};
}
MLIR_CAPI_EXPORTED void beaverMemoryEffectInstancesListAppend(MlirBeaverMemoryEffectInstancesList effects,
                                                              MlirMemoryEffectInstance instance) {
  auto *sink = static_cast<MlirBeaverMemoryEffectSink *>(effects.ptr);
  sink->callback(1, &instance, sink->userData);
}
MLIR_CAPI_EXPORTED MlirBeaverMemoryEffectKind beaverMemoryEffectInstanceGetKind(MlirMemoryEffectInstance instance) {
  MemoryEffects::Effect *effect = unwrap(instance)->getEffect();
  if (effect == MemoryEffects::Allocate::get()) return MlirBeaverMemoryEffectAllocate;
  if (effect == MemoryEffects::Free::get()) return MlirBeaverMemoryEffectFree;
  if (effect == MemoryEffects::Read::get()) return MlirBeaverMemoryEffectRead;
  if (effect == MemoryEffects::Write::get()) return MlirBeaverMemoryEffectWrite;
  return MlirBeaverMemoryEffectUnknown;
}
MLIR_CAPI_EXPORTED MlirOpOperand beaverMemoryEffectInstanceGetOpOperand(MlirMemoryEffectInstance instance) {
  return wrap(unwrap(instance)->getEffectValue<OpOperand *>());
}
MLIR_CAPI_EXPORTED void beaverTransformOnlyReadsHandle(MlirOpOperand *operands, intptr_t numOperands,
                                                       MlirBeaverMemoryEffectInstancesList effects) {
  MutableArrayRef<OpOperand> unwrapped;
  if (numOperands != 0) unwrapped = MutableArrayRef<OpOperand>(unwrap(*operands), numOperands);
  emitEffects(effects, [&](MemoryEffectList &out) { transform::onlyReadsHandle(unwrapped, out); });
}
MLIR_CAPI_EXPORTED void beaverTransformConsumesHandle(MlirOpOperand *operands, intptr_t numOperands,
                                                      MlirBeaverMemoryEffectInstancesList effects) {
  MutableArrayRef<OpOperand> unwrapped;
  if (numOperands != 0) unwrapped = MutableArrayRef<OpOperand>(unwrap(*operands), numOperands);
  emitEffects(effects, [&](MemoryEffectList &out) { transform::consumesHandle(unwrapped, out); });
}
MLIR_CAPI_EXPORTED void beaverTransformProducesHandle(MlirValue *results, intptr_t numResults,
                                                      MlirBeaverMemoryEffectInstancesList effects) {
  emitEffects(effects, [&](MemoryEffectList &out) {
    for (intptr_t index = 0; index < numResults; ++index)
      transform::producesHandle(ResultRange(cast<OpResult>(unwrap(results[index]))), out);
  });
}
MLIR_CAPI_EXPORTED void beaverTransformModifiesPayload(MlirBeaverMemoryEffectInstancesList effects) {
  emitEffects(effects, [&](MemoryEffectList &out) { transform::modifiesPayload(out); });
}
MLIR_CAPI_EXPORTED void beaverTransformOnlyReadsPayload(MlirBeaverMemoryEffectInstancesList effects) {
  emitEffects(effects, [&](MemoryEffectList &out) { transform::onlyReadsPayload(out); });
}
MLIR_CAPI_EXPORTED MlirLlvmThreadPool beaverLlvmThreadPoolCreateElastic(unsigned maxConcurrency) {
  return wrap(static_cast<llvm::ThreadPoolInterface *>(new BeaverElasticThreadPool(maxConcurrency)));
}
MLIR_CAPI_EXPORTED MlirStringRef beaverGetLLVMVersion() {
  static const std::string versionAndRevision = std::string(LLVM_VERSION_STRING) + "@" + LLVM_REVISION;
  return wrap(llvm::StringRef(versionAndRevision));
}
MLIR_CAPI_EXPORTED MlirStringRef beaverPassGetArgument(MlirPass pass) {
  auto argument = unwrap(pass)->getArgument();
  return wrap(argument);
}
MLIR_CAPI_EXPORTED MlirOpPassManager beaverOpPassManagerCreate(void) { return wrap(new OpPassManager()); }
MLIR_CAPI_EXPORTED void beaverOpPassManagerDestroy(MlirOpPassManager passManager) { delete unwrap(passManager); }
MLIR_CAPI_EXPORTED MlirPass beaverCreateCompositeFixedPointPass(MlirStringRef name, MlirOpPassManager innerPipeline,
                                                                intptr_t maxIterations,
                                                                MlirBeaverConvergenceFailureAction action) {
  OpPassManager *source = unwrap(innerPipeline);
  auto populate = [source](OpPassManager &target) { target = std::move(*source); };
  static_assert(int(ConvergenceFailureAction::Warn) == MlirBeaverConvergenceFailureWarn);
  static_assert(int(ConvergenceFailureAction::Error) == MlirBeaverConvergenceFailureError);
  static_assert(int(ConvergenceFailureAction::Silent) == MlirBeaverConvergenceFailureSilent);
  if (action < MlirBeaverConvergenceFailureWarn || action > MlirBeaverConvergenceFailureSilent)
    llvm_unreachable("unknown convergence failure action");
  return wrap(createCompositeFixedPointPass(unwrap(name).str(), populate, maxIterations,
                                           static_cast<ConvergenceFailureAction>(action)).release());
}
MLIR_CAPI_EXPORTED MlirStringRef beaverPassGetName(MlirPass pass) {
  auto argument = unwrap(pass)->getName();
  return wrap(argument);
}
MLIR_CAPI_EXPORTED MlirStringRef beaverPassGetDescription(MlirPass pass) {
  return wrap(unwrap(pass)->getDescription());
}
MLIR_CAPI_EXPORTED MlirContext beaverPassManagerGetContext(MlirPassManager passManager) {
  return wrap(unwrap(passManager)->getContext());
}
MLIR_CAPI_EXPORTED void beaverContextGetOps(MlirContext context, MlirStringCallback insert, void *container) {
  for (const RegisteredOperationName &op : unwrap(context)->getRegisteredOperations()) {
    insert(wrap(op.getStringRef()), container);
  }
}
MLIR_CAPI_EXPORTED void beaverContextGetDialects(MlirContext context, MlirStringCallback insert, void *container) {
  for (auto dialect : unwrap(context)->getAvailableDialects()) { insert(wrap(dialect), container); }
}
MLIR_CAPI_EXPORTED const char *beaverStringRefGetData(MlirStringRef string_ref) { return string_ref.data; }
MLIR_CAPI_EXPORTED size_t beaverStringRefGetLength(MlirStringRef string_ref) { return string_ref.length; }
MLIR_CAPI_EXPORTED uint64_t beaverOperationStructuralHashValue(MlirOperation op, uint32_t flags) {
  return static_cast<uint64_t>(mlirOperationStructuralHashValue(op, flags));
}
MLIR_CAPI_EXPORTED uint64_t beaverOperationDeepFingerprint(MlirOperation op, MlirStringRef ignoredRootAttr) {
  Operation *root = unwrap(op);
  if (!root) return 0;
  StringRef ignored = ignoredRootAttr.length > 0 ? unwrap(ignoredRootAttr) : StringRef();
  uint64_t h = 0xcbf29ce484222325ULL;
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 0x100000001b3ULL;
  };
  auto mixStr = [&](StringRef s) {
    mix(s.size());
    for (unsigned char ch : s) mix(ch);
  };
  llvm::DenseMap<Value, uint64_t> valIds;
  llvm::DenseMap<Block *, uint64_t> blkIds;
  uint64_t nextVal = 1, nextBlk = 1;
  std::function<void(Operation *, bool)> hashOp = [&](Operation *cur, bool isRoot) {
    mixStr(cur->getName().getStringRef());
    mix(cur->getNumOperands());
    for (Value v : cur->getOperands()) {
      auto it = valIds.find(v);
      mix(it != valIds.end() ? it->second : 0xdeadbeefULL);
    }
    mix(cur->getNumResults());
    for (Value r : cur->getResults()) {
      valIds[r] = nextVal++;
      mix(static_cast<uint64_t>(mlir::hash_value(r.getType())));
    }
    mix(cur->getNumSuccessors());
    for (Block *succ : cur->getSuccessors()) {
      auto [it, ins] = blkIds.try_emplace(succ, nextBlk);
      if (ins) ++nextBlk;
      mix(it->second);
    }
    // Hash inherent properties (if any) and discardable attributes in sorted order.
    if (Attribute props = cur->getPropertiesAsAttribute()) {
      mix(0x50524f50ULL);
      mix(static_cast<uint64_t>(mlir::hash_value(props)));
    }
    SmallVector<NamedAttribute, 8> attrs(cur->getDiscardableAttrs().begin(), cur->getDiscardableAttrs().end());
    llvm::sort(attrs, [](const NamedAttribute &a, const NamedAttribute &b) {
      return a.getName().getValue() < b.getName().getValue();
    });
    for (const NamedAttribute &na : attrs) {
      StringRef key = na.getName().getValue();
      if (isRoot && !ignored.empty() && key == ignored) continue;
      mixStr(key);
      mix(static_cast<uint64_t>(mlir::hash_value(na.getValue())));
    }
    mix(cur->getNumRegions());
    for (Region &reg : cur->getRegions()) {
      mix(reg.getBlocks().size());
      for (Block &blk : reg) {
        auto [it, ins] = blkIds.try_emplace(&blk, nextBlk);
        if (ins) ++nextBlk;
        mix(it->second);
        mix(blk.getNumArguments());
        for (BlockArgument arg : blk.getArguments()) {
          valIds[arg] = nextVal++;
          mix(static_cast<uint64_t>(mlir::hash_value(arg.getType())));
        }
        for (Operation &child : blk) hashOp(&child, false);
      }
    }
  };
  hashOp(root, true);
  return h;
}
MLIR_CAPI_EXPORTED void beaverIRMappingClear(MlirIRMapping mapping) {
  // Upstream clear() resets only values; replace the whole map to clear all kinds.
  *unwrap(mapping) = IRMapping{};
}
MLIR_CAPI_EXPORTED bool beaverIsNullContext(MlirContext w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullDialect(MlirDialect w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullDialectRegistry(MlirDialectRegistry w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullLocation(MlirLocation w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullModule(MlirModule w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullOperation(MlirOperation w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullRegion(MlirRegion w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullBlock(MlirBlock w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullValue(MlirValue w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullType(MlirType w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullAttribute(MlirAttribute w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullSymbolTable(MlirSymbolTable w) { return !w.ptr; }
MLIR_CAPI_EXPORTED bool beaverIsNullExecutionEngine(MlirExecutionEngine w) { return !w.ptr; }
MLIR_CAPI_EXPORTED MlirLocation beaverOperationStateGetLocation(MlirOperationState state) { return state.location; }
MLIR_CAPI_EXPORTED intptr_t beaverOperationStateGetNumResults(MlirOperationState state) { return state.nResults; }
MLIR_CAPI_EXPORTED intptr_t beaverOperationStateGetNumOperands(MlirOperationState state) { return state.nOperands; }
MLIR_CAPI_EXPORTED intptr_t beaverOperationStateGetNumRegions(MlirOperationState state) { return state.nRegions; }
MLIR_CAPI_EXPORTED intptr_t beaverOperationStateGetNumAttributes(MlirOperationState state) { return state.nAttributes; }
MLIR_CAPI_EXPORTED MlirStringRef beaverOperationStateGetName(MlirOperationState state) { return state.name; }
MLIR_CAPI_EXPORTED MlirOperation beaverOperationCreate(MlirOperationState state) { return mlirOperationCreate(&state); }
MLIR_CAPI_EXPORTED MlirContext beaverOperationStateGetContext(MlirOperationState state) {
  return mlirLocationGetContext(state.location);
}
MLIR_CAPI_EXPORTED MlirLogicalResult beaverLogicalResultSuccess() { return mlirLogicalResultSuccess(); }
MLIR_CAPI_EXPORTED MlirLogicalResult beaverLogicalResultFailure() { return mlirLogicalResultFailure(); }
MLIR_CAPI_EXPORTED bool beaverLogicalResultIsSuccess(MlirLogicalResult res) { return mlirLogicalResultIsSuccess(res); }
MLIR_CAPI_EXPORTED bool beaverLogicalResultIsFailure(MlirLogicalResult res) { return mlirLogicalResultIsFailure(res); }
MLIR_CAPI_EXPORTED
MlirIdentifier beaverNamedAttributeGetName(MlirNamedAttribute na) { return na.name; }
MLIR_CAPI_EXPORTED
MlirAttribute beaverNamedAttributeGetAttribute(MlirNamedAttribute na) { return na.attribute; }
MLIR_CAPI_EXPORTED MlirPass beaverPassCreate(void (*construct)(void *userData), void (*destruct)(void *userData),
                                             MlirLogicalResult (*initialize)(MlirContext ctx, void *userData),
                                             void *(*clone)(void *userData),
                                             void (*run)(MlirOperation op, MlirExternalPass pass, void *userData),
                                             MlirTypeID passID, MlirStringRef name, MlirStringRef argument,
                                             MlirStringRef description, MlirStringRef opName,
                                             intptr_t nDependentDialects, MlirDialectHandle *dependentDialects,
                                             void *userData) {
  return mlirCreateExternalPass(passID, name, argument, description, opName, nDependentDialects, dependentDialects,
                                MlirExternalPassCallbacks{construct, destruct, initialize, clone, run}, userData);
}
MLIR_CAPI_EXPORTED void beaverLocationPrint(MlirLocation location, MlirStringCallback callback, void *userData) {
  if (auto loc = mlir::dyn_cast<FileLineColLoc>(unwrap(location))) {
    std::string s =
        loc.getFilename().str() + ":" + std::to_string(loc.getLine()) + ":" + std::to_string(loc.getColumn());
    callback(wrap(s), userData);
  } else { mlirLocationPrint(location, callback, userData); }
}
MLIR_CAPI_EXPORTED MlirLocation beaverLocationFusedGetLocationAt(MlirLocation location, intptr_t position) {
  FusedLoc fused = llvm::cast<FusedLoc>(unwrap(location));
  ArrayRef<Location> locations = fused.getLocations();
  assert(position >= 0 && static_cast<size_t>(position) < locations.size() && "fused location index out of bounds");
  return wrap(locations[position]);
}
MLIR_CAPI_EXPORTED void mlirIdentifierPrint(MlirIdentifier identifier, MlirStringCallback callback, void *userData) {
  callback(mlirIdentifierStr(identifier), userData);
}
MLIR_CAPI_EXPORTED void beaverOperationPrintSpecializedFrom(MlirOperation op, MlirStringCallback callback,
                                                            void *userData) {
  mlirOperationPrintWithFlags(op, wrap(&OpPrintingFlags().useLocalScope().printGenericOpForm(false)), callback,
                              userData);
}
MLIR_CAPI_EXPORTED void beaverOperationPrintGenericOpForm(MlirOperation op, MlirStringCallback callback,
                                                          void *userData) {
  mlirOperationPrintWithFlags(op, wrap(&OpPrintingFlags().useLocalScope().printGenericOpForm(true)), callback,
                              userData);
}
MLIR_CAPI_EXPORTED void beaverOperationDumpGeneric(MlirOperation op) {
  unwrap(op)->print(llvm::errs(), OpPrintingFlags().useLocalScope().printGenericOpForm());
  llvm::errs() << "\n";
}
MLIR_CAPI_EXPORTED MlirGreedyRewriteDriverConfig beaverGreedyRewriteDriverConfigGet() {
  return mlirGreedyRewriteDriverConfigCreate();
}
MLIR_CAPI_EXPORTED bool beaverContextBeginTransientScope(MlirContext context) {
  MLIRContext *unwrapped = unwrap(context);
  std::lock_guard<std::mutex> lock(transientScopeMutex);
  if (!transientScopeContexts.insert(unwrapped).second) return false;
  unwrapped->beginTransientScope();
  return true;
}
MLIR_CAPI_EXPORTED bool beaverContextEndTransientScope(MlirContext context) {
  MLIRContext *unwrapped = unwrap(context);
  std::lock_guard<std::mutex> lock(transientScopeMutex);
  auto active = transientScopeContexts.find(unwrapped);
  if (active == transientScopeContexts.end()) return false;
  unwrapped->endTransientScope();
  transientScopeContexts.erase(active);
  return true;
}
MLIR_CAPI_EXPORTED bool beaverContextHasActiveTransientScope(MlirContext context) {
  std::lock_guard<std::mutex> lock(transientScopeMutex);
  return transientScopeContexts.find(unwrap(context)) != transientScopeContexts.end();
}
MLIR_CAPI_EXPORTED MlirType beaverDenseElementsAttrGetType(MlirAttribute attr) {
  return wrap(llvm::cast<DenseElementsAttr>(unwrap(attr)).getType());
}
MLIR_CAPI_EXPORTED intptr_t beaverShapedTypeGetNumElements(MlirType type) {
  return llvm::cast<ShapedType>(unwrap(type)).getNumElements();
}
MLIR_CAPI_EXPORTED void beaverRewriterBaseInlineRegionBlocks(MlirRewriterBase rewriter, MlirRegion source,
                                                             MlirRegion destination) {
  Region *src = unwrap(source);
  Region *dst = unwrap(destination);
  if (!src || !dst || src == dst) return;
  unwrap(rewriter)->inlineRegionBefore(*src, *dst, dst->end());
}
MLIR_CAPI_EXPORTED void *beaverDynamicLibrarySearchForAddressOfSymbol(MlirStringRef libraryPath,
                                                                      MlirStringRef symbolName) {
  std::string sym = unwrap(symbolName).str();
  if (sym.empty()) return nullptr;
  if (libraryPath.length > 0) {
    std::string path = unwrap(libraryPath).str();
    std::string errMsg;
    auto lib = llvm::sys::DynamicLibrary::getPermanentLibrary(path.c_str(), &errMsg);
    if (!lib.isValid()) return nullptr;
    return lib.getAddressOfSymbol(sym.c_str());
  }
  return llvm::sys::DynamicLibrary::SearchForAddressOfSymbol(sym);
}
