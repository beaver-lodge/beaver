#include "mlir-c/Beaver/LLVMIR.h"
#include "llvm-c/BitReader.h"
#include "llvm-c/BitWriter.h"
#include "llvm-c/Core.h"
#include "llvm-c/Error.h"
#include "llvm-c/IRReader.h"
#include "llvm-c/Linker.h"
#include "llvm-c/Target.h"
#include "llvm-c/TargetMachine.h"
#include "llvm-c/Transforms/PassBuilder.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/Utils/SplitModule.h"
#include "mlir-c/Target/LLVMIR.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Support.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif
namespace {
uint64_t nowNs() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
void initializeTargets() {
  static std::once_flag once;
  std::call_once(once, [] {
    LLVMInitializeNativeTarget();
    LLVMInitializeNativeAsmPrinter();
    LLVMInitializeNativeAsmParser();
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTarget();
    LLVMInitializeNVPTXTargetMC();
    LLVMInitializeNVPTXAsmPrinter();
  });
}
void emitString(MlirStringCallback callback, void *data, const char *message) {
  if (callback && message) callback(mlirStringRefCreate(message, std::strlen(message)), data);
}
std::array<std::string, 3> hostTarget() {
  initializeTargets();
  std::array<std::string, 3> result;
  for (auto [index, value] : llvm::enumerate(
           std::array{LLVMGetDefaultTargetTriple(), LLVMGetHostCPUName(), LLVMGetHostCPUFeatures()})) {
    result[index] = value ? value : "";
    LLVMDisposeMessage(value);
  }
  return result;
}
// Both translation and target emission own the same LLVM lifetime. Destruction
// order keeps the context alive through every success and diagnostic path.
struct Compilation {
  LLVMContextRef context = LLVMContextCreate();
  LLVMModuleRef module = nullptr;
  LLVMTargetMachineRef machine = nullptr;
  ~Compilation() {
    if (machine) LLVMDisposeTargetMachine(machine);
    if (module) LLVMDisposeModule(module);
    LLVMContextDispose(context);
  }
};
struct CompileFlags {
  static constexpr unsigned PIC = 1u << 0;
  static constexpr unsigned Assembly = 1u << 1;
  static constexpr unsigned EmitLLVMIR = 1u << 2;
  static constexpr unsigned MergeFunctions = 1u << 3;
  static constexpr unsigned CallGraphProfile = 1u << 4;
  static constexpr unsigned EmitBitcode = 1u << 5;
  static constexpr unsigned DisableSLPVectorization = 1u << 6;
  static constexpr unsigned DisableLoopVectorization = 1u << 7;
};
bool isBitcode(const char *data, size_t len) {
  if (!data || len < 4) return false;
  const auto *u = reinterpret_cast<const unsigned char *>(data);
  return (u[0] == 'B' && u[1] == 'C' && u[2] == 0xc0 && u[3] == 0xde) ||
         (u[0] == 0xde && u[1] == 0xc0 && u[2] == 0x17 && u[3] == 0x0b);
}
bool parseLLVMModule(LLVMContextRef context, MlirStringRef ir, LLVMModuleRef *out, std::string &err) {
  auto input = LLVMCreateMemoryBufferWithMemoryRangeCopy(ir.data, ir.length, "beaver.mod");
  auto cleanupInput = llvm::scope_exit([&] { LLVMDisposeMemoryBuffer(input); });
  if (isBitcode(ir.data, ir.length)) {
    if (LLVMParseBitcodeInContext2(context, input, out)) {
      err = "failed to parse LLVM bitcode module";
      return false;
    }
    return true;
  }
  char *message = nullptr;
  if (LLVMParseIRInContext2(context, input, out, &message)) {
    err = message ? message : "failed to parse LLVM IR module";
    if (message) LLVMDisposeMessage(message);
    return false;
  }
  return true;
}
template <typename Fn>
MlirLogicalResult runWithLargeStack(Fn &&fn) {
#if defined(__unix__) || defined(__APPLE__)
  // Erlang dirty CPU scheduler threads on macOS have a small (~512 KB) stack,
  // which recursive LLVM analyses (e.g. BasicAA::aliasPHI) and ISel can overflow on large modules.
  struct Task {
    Fn *fn;
    MlirLogicalResult result = mlirLogicalResultFailure();
  } task{&fn};
  pthread_attr_t attr;
  if (pthread_attr_init(&attr) == 0) {
    pthread_attr_setstacksize(&attr, 16 * 1024 * 1024);
    pthread_t tid;
    auto entry = [](void *arg) -> void * {
      auto *t = static_cast<Task *>(arg);
      t->result = (*t->fn)();
      return nullptr;
    };
    if (pthread_create(&tid, &attr, entry, &task) == 0) {
      pthread_join(tid, nullptr);
      pthread_attr_destroy(&attr);
      return task.result;
    }
    pthread_attr_destroy(&attr);
  }
#endif
  return fn();
}

std::string computeSplitSuffix(llvm::Module &mod, const MlirStringRef *exports, size_t numExports) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](llvm::StringRef s) {
    for (unsigned char c : s) {
      h ^= c;
      h *= 1099511628211ULL;
    }
    h ^= 0xff;
    h *= 1099511628211ULL;
  };
  if (exports && numExports > 0) {
    for (size_t i = 0; i < numExports; ++i) {
      if (exports[i].data && exports[i].length > 0)
        mix(llvm::StringRef(exports[i].data, exports[i].length));
    }
  } else {
    for (const llvm::Function &fn : mod) {
      if (!fn.isDeclaration() && !fn.hasLocalLinkage()) mix(fn.getName());
    }
  }
  uint64_t fnCount = mod.size();
  mix(llvm::StringRef(reinterpret_cast<const char *>(&fnCount), sizeof(fnCount)));
  char buf[32];
  std::snprintf(buf, sizeof(buf), ".__bs_%016llx", static_cast<unsigned long long>(h));
  return std::string(buf);
}

void uniquifyLocalsForSplit(llvm::Module &mod, const std::string &suffix) {
  for (llvm::Function &fn : mod) {
    if (fn.isDeclaration() || fn.isIntrinsic() || !fn.hasLocalLinkage()) continue;
    if (fn.getName().starts_with("llvm.")) continue;
    fn.setName(fn.getName().str() + suffix);
  }
  for (llvm::GlobalVariable &gv : mod.globals()) {
    if (gv.isDeclaration() || !gv.hasLocalLinkage()) continue;
    if (gv.getName().starts_with("llvm.")) continue;
    gv.setName(gv.getName().str() + suffix);
  }
  for (llvm::GlobalAlias &ga : mod.aliases()) {
    if (!ga.hasLocalLinkage()) continue;
    if (ga.getName().starts_with("llvm.")) continue;
    ga.setName(ga.getName().str() + suffix);
  }
}

MlirLogicalResult runOptimizationPipeline(Compilation &c, const std::array<std::string, 3> &targetSpec,
    unsigned optLevel, LLVMCodeGenOptLevel cgOpt, MlirStringRef passPipeline, int inlinerThreshold,
    unsigned flags, uint64_t *optNsOut, MlirStringCallback error, void *data) {
  char *message = nullptr;
  auto cleanupMessage = llvm::scope_exit([&] { LLVMDisposeMessage(message); });
  auto fail = [&](const char *reason) {
    emitString(error, data, reason);
    return mlirLogicalResultFailure();
  };
  const auto &[triple, cpu, features] = targetSpec;
  LLVMTargetRef target = nullptr;
  if (LLVMGetTargetFromTriple(triple.c_str(), &target, &message)) return fail(message);
  bool pic = (flags & CompileFlags::PIC) != 0;
  c.machine = LLVMCreateTargetMachine(target, triple.c_str(), cpu.c_str(), features.c_str(), cgOpt,
                                     pic ? LLVMRelocPIC : LLVMRelocDefault, LLVMCodeModelDefault);
  if (!c.machine) return fail("failed to create LLVM target machine");
  LLVMSetTarget(c.module, triple.c_str());
  auto layout = LLVMCreateTargetDataLayout(c.machine);
  LLVMSetModuleDataLayout(c.module, layout);
  LLVMDisposeTargetData(layout);
  auto start = nowNs();
  if ((passPipeline.length > 0 && passPipeline.data) || optLevel > 0) {
    llvm::Module *mod = llvm::unwrap(c.module);
    auto *tm = reinterpret_cast<llvm::TargetMachine *>(c.machine);
    llvm::PipelineTuningOptions pto;
    pto.LoopVectorization = (optLevel >= 2) && !(flags & CompileFlags::DisableLoopVectorization);
    pto.SLPVectorization = (optLevel >= 2) && !(flags & CompileFlags::DisableSLPVectorization);
    pto.LoopUnrolling = optLevel >= 2;
    pto.LoopInterleaving = (optLevel >= 2) && !(flags & CompileFlags::DisableLoopVectorization);
    if (flags & CompileFlags::MergeFunctions) pto.MergeFunctions = true;
    if (flags & CompileFlags::CallGraphProfile) pto.CallGraphProfile = true;
    if (inlinerThreshold >= 0) pto.InlinerThreshold = inlinerThreshold;

    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    llvm::PassBuilder pb(mod->getContext(), tm, pto);
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);

    llvm::ModulePassManager mpm;
    if (passPipeline.length > 0 && passPipeline.data) {
      llvm::StringRef custom(passPipeline.data, passPipeline.length);
      if (auto err = pb.parsePassPipeline(mpm, custom)) {
        std::string msg = llvm::toString(std::move(err));
        return fail(msg.c_str());
      }
    } else {
      auto level = optLevel == 1 ? llvm::OptimizationLevel::O1
                 : optLevel == 2 ? llvm::OptimizationLevel::O2
                                 : llvm::OptimizationLevel::O3;
      mpm = pb.buildPerModuleDefaultPipeline(level);
    }
    mpm.run(*mod, mam);
  }
  if (optNsOut) *optNsOut = nowNs() - start;
  return mlirLogicalResultSuccess();
}

MlirLogicalResult emitSingleOutput(Compilation &c, unsigned flags, uint64_t *codegenNsOut,
    MlirStringCallback output, MlirStringCallback error, void *data) {
  char *message = nullptr;
  auto cleanupMessage = llvm::scope_exit([&] { LLVMDisposeMessage(message); });
  auto fail = [&](const char *reason) {
    emitString(error, data, reason);
    return mlirLogicalResultFailure();
  };
  auto codegenStart = nowNs();
  if (flags & CompileFlags::EmitBitcode) {
    LLVMMemoryBufferRef bc = LLVMWriteBitcodeToMemoryBuffer(c.module);
    if (!bc) return fail("failed to emit LLVM bitcode");
    auto cleanupBc = llvm::scope_exit([&] { LLVMDisposeMemoryBuffer(bc); });
    if (codegenNsOut) *codegenNsOut = nowNs() - codegenStart;
    output(mlirStringRefCreate(LLVMGetBufferStart(bc), LLVMGetBufferSize(bc)), data);
    return mlirLogicalResultSuccess();
  }
  if (flags & CompileFlags::EmitLLVMIR) {
    char *printed = LLVMPrintModuleToString(c.module);
    if (!printed) return fail("failed to print optimized LLVM IR");
    if (codegenNsOut) *codegenNsOut = nowNs() - codegenStart;
    emitString(output, data, printed);
    LLVMDisposeMessage(printed);
    return mlirLogicalResultSuccess();
  }
  LLVMMemoryBufferRef buffer = nullptr;
  auto cleanupBuffer = llvm::scope_exit([&] { if (buffer) LLVMDisposeMemoryBuffer(buffer); });
  bool assembly = (flags & CompileFlags::Assembly) != 0;
  if (LLVMTargetMachineEmitToMemoryBuffer(c.machine, c.module, assembly ? LLVMAssemblyFile : LLVMObjectFile,
                                         &message, &buffer)) return fail(message);
  if (codegenNsOut) *codegenNsOut = nowNs() - codegenStart;
  output(mlirStringRefCreate(LLVMGetBufferStart(buffer), LLVMGetBufferSize(buffer)), data);
  return mlirLogicalResultSuccess();
}

MlirLogicalResult optimizeAndEmit(Compilation &c, const std::array<std::string, 3> &targetSpec,
    unsigned optLevel, LLVMCodeGenOptLevel cgOpt, MlirStringRef passPipeline, int inlinerThreshold,
    unsigned flags, uint64_t *timings, MlirStringCallback output, MlirStringCallback error, void *data) {
  return runWithLargeStack([&] {
    uint64_t optNs = 0, cgNs = 0;
    if (mlirLogicalResultIsFailure(runOptimizationPipeline(c, targetSpec, optLevel, cgOpt, passPipeline,
            inlinerThreshold, flags, &optNs, error, data))) {
      return mlirLogicalResultFailure();
    }
    if (timings) timings[1] = optNs;
    auto res = emitSingleOutput(c, flags, &cgNs, output, error, data);
    if (timings) timings[2] = cgNs;
    return res;
  });
}

// Parallel split-module object codegen (Mojo-inspired LPT scheduling + per-worker LLVMContext/TargetMachine).
// Timings array has 4 entries: [translate/link, opt, split, parallel_codegen].
MlirLogicalResult optimizeAndEmitObjects(Compilation &c, const std::array<std::string, 3> &targetSpec,
    const MlirStringRef *exports, size_t numExports,
    unsigned optLevel, LLVMCodeGenOptLevel cgOpt, MlirStringRef passPipeline, int inlinerThreshold,
    unsigned flags, unsigned numPartitions, unsigned maxThreads,
    uint64_t *timings, BeaverObjectCallback output, MlirStringCallback error, void *data) {
  return runWithLargeStack([&]() -> MlirLogicalResult {
    auto fail = [&](const char *reason) {
      emitString(error, data, reason);
      return mlirLogicalResultFailure();
    };
    uint64_t optNs = 0;
    if (mlirLogicalResultIsFailure(runOptimizationPipeline(c, targetSpec, optLevel, cgOpt, passPipeline,
            inlinerThreshold, flags, &optNs, error, data))) {
      return mlirLogicalResultFailure();
    }
    if (timings) timings[1] = optNs;

    bool objectOnly = (flags & (CompileFlags::EmitBitcode | CompileFlags::EmitLLVMIR | CompileFlags::Assembly)) == 0;
    llvm::Module *mod = llvm::unwrap(c.module);
    unsigned definedFns = 0;
    for (const llvm::Function &fn : *mod) {
      if (!fn.isDeclaration() && !fn.isIntrinsic()) ++definedFns;
    }
    unsigned effectiveParts = objectOnly ? std::min<unsigned>(numPartitions, std::max<unsigned>(1u, definedFns)) : 1u;

    if (effectiveParts <= 1) {
      struct SingleBridge {
        BeaverObjectCallback cb;
        MlirStringCallback err;
        void *data;
      } bridge{output, error, data};
      auto outAdapter = [](MlirStringRef bytes, void *ud) {
        auto *b = static_cast<SingleBridge *>(ud);
        b->cb(0, bytes, b->data);
      };
      auto errAdapter = [](MlirStringRef msg, void *ud) {
        auto *b = static_cast<SingleBridge *>(ud);
        if (b->err) b->err(msg, b->data);
      };
      uint64_t cgNs = 0;
      auto res = emitSingleOutput(c, flags, &cgNs, outAdapter, errAdapter, &bridge);
      if (timings) {
        timings[2] = 0;
        timings[3] = cgNs;
      }
      return res;
    }

    auto splitStart = nowNs();
    std::string suffix = computeSplitSuffix(*mod, exports, numExports);
    uniquifyLocalsForSplit(*mod, suffix);

    std::vector<llvm::SmallVector<char, 0>> partBitcodes;
    partBitcodes.reserve(effectiveParts);
    llvm::SplitModule(*mod, effectiveParts, [&](std::unique_ptr<llvm::Module> part) {
      bool nonEmpty = false;
      for (const llvm::Function &fn : *part) {
        if (!fn.isDeclaration()) { nonEmpty = true; break; }
      }
      if (!nonEmpty) {
        for (const llvm::GlobalVariable &gv : part->globals()) {
          if (!gv.isDeclaration()) { nonEmpty = true; break; }
        }
      }
      if (!nonEmpty) return;
      llvm::SmallVector<char, 0> buf;
      llvm::raw_svector_ostream os(buf);
      llvm::WriteBitcodeToFile(*part, os);
      partBitcodes.push_back(std::move(buf));
    }, /*PreserveLocals=*/false, /*RoundRobin=*/true);

    // Release the large linked module early to cut peak memory before parallel codegen.
    if (c.machine) { LLVMDisposeTargetMachine(c.machine); c.machine = nullptr; }
    if (c.module) { LLVMDisposeModule(c.module); c.module = nullptr; }

    auto cgStart = nowNs();
    if (timings) timings[2] = cgStart - splitStart;

    if (partBitcodes.empty()) return fail("split produced no non-empty partitions");

    // Mojo-style LPT (Longest Processing Time first) ordering by bitcode size descending.
    size_t nParts = partBitcodes.size();
    std::vector<size_t> order(nParts);
    for (size_t i = 0; i < nParts; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return partBitcodes[a].size() > partBitcodes[b].size();
    });

    unsigned numWorkers = std::min<unsigned>(std::max<unsigned>(1u, maxThreads), static_cast<unsigned>(nParts));
    std::vector<std::string> outputs(nParts);
    std::atomic<size_t> nextOrder{0};
    std::atomic<bool> failed{false};
    std::mutex errMu;
    std::string errMsg;
    bool pic = (flags & CompileFlags::PIC) != 0;
    const std::string &triple = targetSpec[0];
    const std::string &cpu = targetSpec[1];
    const std::string &features = targetSpec[2];

    auto workerLoop = [&]() {
      char *msg = nullptr;
      LLVMTargetRef target = nullptr;
      if (LLVMGetTargetFromTriple(triple.c_str(), &target, &msg)) {
        std::lock_guard<std::mutex> lock(errMu);
        if (errMsg.empty()) errMsg = msg ? msg : "failed to resolve LLVM target";
        if (msg) LLVMDisposeMessage(msg);
        failed.store(true, std::memory_order_relaxed);
        return;
      }
      while (!failed.load(std::memory_order_relaxed)) {
        size_t ord = nextOrder.fetch_add(1, std::memory_order_relaxed);
        if (ord >= nParts) break;
        size_t idx = order[ord];
        Compilation wc;
        std::string parseErr;
        MlirStringRef bcRef = mlirStringRefCreate(partBitcodes[idx].data(), partBitcodes[idx].size());
        if (!parseLLVMModule(wc.context, bcRef, &wc.module, parseErr)) {
          std::lock_guard<std::mutex> lock(errMu);
          if (errMsg.empty()) errMsg = parseErr;
          failed.store(true, std::memory_order_relaxed);
          return;
        }
        // Free partition bitcode as soon as parsed to reduce peak RSS.
        llvm::SmallVector<char, 0>().swap(partBitcodes[idx]);
        wc.machine = LLVMCreateTargetMachine(target, triple.c_str(), cpu.c_str(), features.c_str(), cgOpt,
                                             pic ? LLVMRelocPIC : LLVMRelocDefault, LLVMCodeModelDefault);
        if (!wc.machine) {
          std::lock_guard<std::mutex> lock(errMu);
          if (errMsg.empty()) errMsg = "failed to create worker LLVM target machine";
          failed.store(true, std::memory_order_relaxed);
          return;
        }
        LLVMMemoryBufferRef objBuf = nullptr;
        char *emitErr = nullptr;
        if (LLVMTargetMachineEmitToMemoryBuffer(wc.machine, wc.module, LLVMObjectFile, &emitErr, &objBuf)) {
          std::lock_guard<std::mutex> lock(errMu);
          if (errMsg.empty()) errMsg = emitErr ? emitErr : "worker LLVM object emission failed";
          if (emitErr) LLVMDisposeMessage(emitErr);
          failed.store(true, std::memory_order_relaxed);
          return;
        }
        outputs[idx].assign(LLVMGetBufferStart(objBuf), LLVMGetBufferSize(objBuf));
        LLVMDisposeMemoryBuffer(objBuf);
      }
    };

    if (numWorkers == 1) {
      workerLoop();
    } else {
#if defined(__unix__) || defined(__APPLE__)
      std::vector<pthread_t> tids;
      tids.reserve(numWorkers);
      pthread_attr_t attr;
      bool haveAttr = (pthread_attr_init(&attr) == 0);
      if (haveAttr) pthread_attr_setstacksize(&attr, 16 * 1024 * 1024);
      auto trampoline = [](void *arg) -> void * {
        (*static_cast<decltype(workerLoop) *>(arg))();
        return nullptr;
      };
      for (unsigned w = 0; w < numWorkers; ++w) {
        pthread_t tid;
        if (pthread_create(&tid, haveAttr ? &attr : nullptr, trampoline, &workerLoop) == 0) {
          tids.push_back(tid);
        }
      }
      if (haveAttr) pthread_attr_destroy(&attr);
      if (tids.empty()) {
        workerLoop();
      } else {
        for (pthread_t tid : tids) pthread_join(tid, nullptr);
      }
#else
      std::vector<std::thread> workers;
      workers.reserve(numWorkers);
      for (unsigned w = 0; w < numWorkers; ++w) workers.emplace_back(workerLoop);
      for (auto &t : workers) t.join();
#endif
    }

    if (failed.load(std::memory_order_relaxed)) {
      return fail(errMsg.empty() ? "parallel LLVM codegen failed" : errMsg.c_str());
    }
    if (timings) timings[3] = nowNs() - cgStart;
    for (size_t i = 0; i < nParts; ++i) {
      output(i, mlirStringRefCreate(outputs[i].data(), outputs[i].size()), data);
    }
    return mlirLogicalResultSuccess();
  });
}

MlirLogicalResult linkAndInternalize(Compilation &c, const MlirStringRef *modules, size_t numModules,
    const MlirStringRef *exports, size_t numExports, uint64_t *linkNsOut, MlirStringCallback error, void *data) {
  auto fail = [&](const char *reason) {
    emitString(error, data, reason);
    return mlirLogicalResultFailure();
  };
  auto start = nowNs();
  std::string err;
  if (!parseLLVMModule(c.context, modules[0], &c.module, err)) return fail(err.c_str());
  for (size_t i = 1; i < numModules; ++i) {
    LLVMModuleRef src = nullptr;
    if (!parseLLVMModule(c.context, modules[i], &src, err)) return fail(err.c_str());
    if (LLVMLinkModules2(c.module, src)) return fail("failed to link LLVM modules");
  }
  if (numExports > 0 && exports) {
    std::unordered_set<std::string> keep;
    keep.reserve(numExports * 2);
    for (size_t i = 0; i < numExports; ++i) {
      if (exports[i].data && exports[i].length > 0) keep.emplace(exports[i].data, exports[i].length);
    }
    for (LLVMValueRef fn = LLVMGetFirstFunction(c.module); fn; fn = LLVMGetNextFunction(fn)) {
      if (LLVMIsDeclaration(fn)) continue;
      size_t nameLen = 0;
      const char *name = LLVMGetValueName2(fn, &nameLen);
      if (keep.count(std::string(name ? name : "", nameLen))) continue;
      LLVMLinkage link = LLVMGetLinkage(fn);
      if (link != LLVMInternalLinkage && link != LLVMPrivateLinkage && link != LLVMAppendingLinkage) {
        LLVMSetLinkage(fn, LLVMInternalLinkage);
        LLVMSetVisibility(fn, LLVMDefaultVisibility);
      }
    }
    for (LLVMValueRef gv = LLVMGetFirstGlobal(c.module); gv; gv = LLVMGetNextGlobal(gv)) {
      if (LLVMIsDeclaration(gv)) continue;
      size_t nameLen = 0;
      const char *name = LLVMGetValueName2(gv, &nameLen);
      if (keep.count(std::string(name ? name : "", nameLen))) continue;
      LLVMLinkage link = LLVMGetLinkage(gv);
      if (link != LLVMInternalLinkage && link != LLVMPrivateLinkage && link != LLVMAppendingLinkage) {
        LLVMSetLinkage(gv, LLVMInternalLinkage);
        LLVMSetVisibility(gv, LLVMDefaultVisibility);
      }
    }
  }
  if (linkNsOut) *linkNsOut = nowNs() - start;
  return mlirLogicalResultSuccess();
}
MlirLogicalResult compile(MlirOperation moduleOp, MlirStringRef ir,
    const std::array<std::string, 3> &targetSpec, unsigned optLevel, LLVMCodeGenOptLevel cgOpt,
    MlirStringRef passPipeline, int inlinerThreshold, unsigned flags,
    uint64_t *timings, MlirStringCallback output, MlirStringCallback error, void *data) {
  if (!output) return mlirLogicalResultFailure();
  if (timings) std::fill_n(timings, 3, 0);
  Compilation c;
  auto fail = [&](const char *reason) {
    emitString(error, data, reason);
    return mlirLogicalResultFailure();
  };
  auto start = nowNs();
  if (moduleOp.ptr) {
    c.module = mlirTranslateModuleToLLVMIR(moduleOp, c.context);
    if (!c.module) return fail("failed to translate MLIR module to LLVM IR");
  } else if (ir.data) {
    std::string err;
    if (!parseLLVMModule(c.context, ir, &c.module, err)) return fail(err.c_str());
  } else {
    return fail("neither MLIR module nor LLVM IR string provided");
  }
  if (timings) timings[0] = nowNs() - start;
  return optimizeAndEmit(c, targetSpec, optLevel, cgOpt, passPipeline, inlinerThreshold, flags, timings, output, error, data);
}
std::array<std::string, 3> resolveTarget(MlirStringRef triple, MlirStringRef cpu, MlirStringRef features) {
  auto target = hostTarget();
  if (triple.length && unwrap(triple) != target[0]) target = {unwrap(triple).str(), "", ""};
  if (cpu.length) target[1] = unwrap(cpu).str();
  if (features.length) target[2] = unwrap(features).str();
  return target;
}
} // namespace
MlirLogicalResult beaverTranslateModuleToLLVMIRText(MlirOperation module, MlirStringCallback callback, void *data) {
  if (!module.ptr || !callback) return mlirLogicalResultFailure();
  Compilation c;
  c.module = mlirTranslateModuleToLLVMIR(module, c.context);
  if (!c.module) return mlirLogicalResultFailure();
  char *message = LLVMPrintModuleToString(c.module);
  if (!message) return mlirLogicalResultFailure();
  emitString(callback, data, message);
  LLVMDisposeMessage(message);
  return mlirLogicalResultSuccess();
}
MlirLogicalResult beaverCompileLLVMIRToPTX(MlirStringRef ir, MlirStringRef cpu, MlirStringRef features,
    MlirStringCallback output, MlirStringCallback error, void *data) {
  if (!ir.data) return mlirLogicalResultFailure();
  initializeTargets();
  return compile({nullptr}, ir, {"nvptx64-nvidia-cuda", unwrap(cpu).str(), unwrap(features).str()},
                 0, LLVMCodeGenLevelDefault, {nullptr, 0}, -1, CompileFlags::Assembly, nullptr, output, error, data);
}
extern "C" MLIR_CAPI_EXPORTED void beaverLLVMGetHostTarget(MlirStringCallback callback, void *data) {
  if (callback) for (const auto &value : hostTarget()) emitString(callback, data, value.c_str());
}
extern "C" MLIR_CAPI_EXPORTED MlirLogicalResult beaverCompileToObject(
    MlirOperation module, MlirStringRef ir, MlirStringRef triple, MlirStringRef cpu, MlirStringRef features,
    unsigned irLevel, unsigned cgLevel, MlirStringRef passPipeline, int inlinerThreshold, unsigned flags,
    uint64_t *timings, MlirStringCallback output, MlirStringCallback error, void *data) {
  auto target = resolveTarget(triple, cpu, features);
  auto cgOpt = static_cast<LLVMCodeGenOptLevel>(std::min(cgLevel, 3u));
  return compile(module, ir, target, irLevel, cgOpt, passPipeline, inlinerThreshold, flags, timings, output, error, data);
}
extern "C" MLIR_CAPI_EXPORTED MlirLogicalResult beaverLinkToObject(
    const MlirStringRef *modules, size_t numModules, const MlirStringRef *exports, size_t numExports,
    MlirStringRef triple, MlirStringRef cpu, MlirStringRef features, unsigned irLevel, unsigned cgLevel,
    MlirStringRef passPipeline, int inlinerThreshold, unsigned flags,
    uint64_t *timings, MlirStringCallback output, MlirStringCallback error, void *data) {
  if (!output || !modules || numModules == 0) {
    emitString(error, data, "link_to_object requires at least one LLVM module");
    return mlirLogicalResultFailure();
  }
  if (timings) std::fill_n(timings, 3, 0);
  Compilation c;
  uint64_t linkNs = 0;
  if (mlirLogicalResultIsFailure(linkAndInternalize(c, modules, numModules, exports, numExports, &linkNs, error, data)))
    return mlirLogicalResultFailure();
  if (timings) timings[0] = linkNs;
  auto target = resolveTarget(triple, cpu, features);
  auto cgOpt = static_cast<LLVMCodeGenOptLevel>(std::min(cgLevel, 3u));
  return optimizeAndEmit(c, target, irLevel, cgOpt, passPipeline, inlinerThreshold, flags, timings, output, error, data);
}
extern "C" MLIR_CAPI_EXPORTED MlirLogicalResult beaverCompileToObjects(
    MlirOperation moduleOp, MlirStringRef ir, MlirStringRef triple, MlirStringRef cpu, MlirStringRef features,
    unsigned irLevel, unsigned cgLevel, MlirStringRef passPipeline, int inlinerThreshold, unsigned flags,
    unsigned numPartitions, unsigned maxThreads,
    uint64_t *timings, BeaverObjectCallback output, MlirStringCallback error, void *data) {
  if (!output) return mlirLogicalResultFailure();
  if (timings) std::fill_n(timings, 4, 0);
  Compilation c;
  auto fail = [&](const char *reason) {
    emitString(error, data, reason);
    return mlirLogicalResultFailure();
  };
  auto start = nowNs();
  if (moduleOp.ptr) {
    c.module = mlirTranslateModuleToLLVMIR(moduleOp, c.context);
    if (!c.module) return fail("failed to translate MLIR module to LLVM IR");
  } else if (ir.data) {
    std::string err;
    if (!parseLLVMModule(c.context, ir, &c.module, err)) return fail(err.c_str());
  } else {
    return fail("neither MLIR module nor LLVM IR string provided");
  }
  if (timings) timings[0] = nowNs() - start;
  auto target = resolveTarget(triple, cpu, features);
  auto cgOpt = static_cast<LLVMCodeGenOptLevel>(std::min(cgLevel, 3u));
  return optimizeAndEmitObjects(c, target, nullptr, 0, irLevel, cgOpt, passPipeline, inlinerThreshold,
                                flags, numPartitions, maxThreads, timings, output, error, data);
}
extern "C" MLIR_CAPI_EXPORTED MlirLogicalResult beaverLinkToObjects(
    const MlirStringRef *modules, size_t numModules, const MlirStringRef *exports, size_t numExports,
    MlirStringRef triple, MlirStringRef cpu, MlirStringRef features, unsigned irLevel, unsigned cgLevel,
    MlirStringRef passPipeline, int inlinerThreshold, unsigned flags,
    unsigned numPartitions, unsigned maxThreads,
    uint64_t *timings, BeaverObjectCallback output, MlirStringCallback error, void *data) {
  if (!output || !modules || numModules == 0) {
    emitString(error, data, "link_to_objects requires at least one LLVM module");
    return mlirLogicalResultFailure();
  }
  if (timings) std::fill_n(timings, 4, 0);
  Compilation c;
  uint64_t linkNs = 0;
  if (mlirLogicalResultIsFailure(linkAndInternalize(c, modules, numModules, exports, numExports, &linkNs, error, data)))
    return mlirLogicalResultFailure();
  if (timings) timings[0] = linkNs;
  auto target = resolveTarget(triple, cpu, features);
  auto cgOpt = static_cast<LLVMCodeGenOptLevel>(std::min(cgLevel, 3u));
  return optimizeAndEmitObjects(c, target, exports, numExports, irLevel, cgOpt, passPipeline, inlinerThreshold,
                                flags, numPartitions, maxThreads, timings, output, error, data);
}
extern "C" MLIR_CAPI_EXPORTED MlirModule beaverExtractFunctionModule(
    MlirOperation moduleOp, MlirStringRef funcNameRef, bool keepGlobals) {
  if (!moduleOp.ptr) return {nullptr};
  auto mod = llvm::dyn_cast<mlir::ModuleOp>(unwrap(moduleOp));
  if (!mod) return {nullptr};
  llvm::StringRef targetName = unwrap(funcNameRef);
  mlir::ModuleOp cloned = llvm::cast<mlir::ModuleOp>(mod.getOperation()->clone());
  bool found = false;
  for (mlir::Operation &op : llvm::make_early_inc_range(cloned.getBody()->getOperations())) {
    if (auto fnOp = llvm::dyn_cast<mlir::FunctionOpInterface>(&op)) {
      if (fnOp.isExternal()) continue;
      bool selected = fnOp.getName() == targetName;
      found |= selected;
      if (!selected) {
        fnOp.getFunctionBody().dropAllReferences();
        fnOp.getFunctionBody().getBlocks().clear();
      }
      if (auto llvmFunc = llvm::dyn_cast<mlir::LLVM::LLVMFuncOp>(&op)) {
        if (!selected || llvmFunc.getLinkage() == mlir::LLVM::Linkage::Internal ||
                         llvmFunc.getLinkage() == mlir::LLVM::Linkage::Private)
          llvmFunc.setLinkage(mlir::LLVM::Linkage::External);
      } else if (!selected) {
        mlir::SymbolTable::setSymbolVisibility(&op, mlir::SymbolTable::Visibility::Private);
      }
    } else if (!keepGlobals) {
      if (auto globalOp = llvm::dyn_cast<mlir::LLVM::GlobalOp>(&op)) {
        if (globalOp.getLinkage() == mlir::LLVM::Linkage::Internal ||
            globalOp.getLinkage() == mlir::LLVM::Linkage::Private) { continue; }
        globalOp.removeValueAttr();
        globalOp.getInitializerRegion().dropAllReferences();
        globalOp.getInitializerRegion().getBlocks().clear();
        globalOp.setLinkage(mlir::LLVM::Linkage::External);
      }
    }
  }
  if (!found) {
    cloned.erase();
    return {nullptr};
  }
  return {cloned.getOperation()};
}
// Mojo-inspired MLIR LLVM/func dialect module splitter with deterministic LPT makespan balancing.
extern "C" MLIR_CAPI_EXPORTED size_t beaverSplitMLIRModule(
    MlirOperation moduleOp, unsigned numPartitions, MlirStringRef uniqueSuffix, MlirModule *outModules) {
  if (!moduleOp.ptr || !outModules || numPartitions == 0) return 0;
  auto mod = llvm::dyn_cast<mlir::ModuleOp>(unwrap(moduleOp));
  if (!mod) return 0;

  struct FnInfo {
    std::string name;
    size_t weight;
  };
  std::vector<FnInfo> defined;
  for (mlir::Operation &op : mod.getBody()->getOperations()) {
    if (auto fnOp = llvm::dyn_cast<mlir::FunctionOpInterface>(&op)) {
      if (fnOp.isExternal()) continue;
      size_t w = 0;
      op.walk([&](mlir::Operation *) { ++w; });
      defined.push_back({fnOp.getName().str(), w});
    }
  }
  if (defined.empty()) {
    outModules[0] = {mod.getOperation()->clone()};
    return 1;
  }

  unsigned effectiveParts = std::min<unsigned>(numPartitions, static_cast<unsigned>(defined.size()));
  if (effectiveParts <= 1) {
    outModules[0] = {mod.getOperation()->clone()};
    return 1;
  }

  // Deterministic LPT (Longest Processing Time first) greedy bin assignment.
  std::stable_sort(defined.begin(), defined.end(), [](const FnInfo &a, const FnInfo &b) {
    if (a.weight != b.weight) return a.weight > b.weight;
    return a.name < b.name;
  });
  std::vector<size_t> bucketWeight(effectiveParts, 0);
  std::unordered_map<std::string, unsigned> assignment;
  assignment.reserve(defined.size() * 2);
  for (const auto &info : defined) {
    unsigned best = 0;
    for (unsigned b = 1; b < effectiveParts; ++b) {
      if (bucketWeight[b] < bucketWeight[best]) best = b;
    }
    assignment[info.name] = best;
    bucketWeight[best] += info.weight;
  }

  llvm::StringRef suffix = (uniqueSuffix.data && uniqueSuffix.length > 0)
                               ? llvm::StringRef(uniqueSuffix.data, uniqueSuffix.length)
                               : llvm::StringRef();

  for (unsigned b = 0; b < effectiveParts; ++b) {
    mlir::ModuleOp slice = llvm::cast<mlir::ModuleOp>(mod.getOperation()->clone());
    // If a unique suffix was requested, rename internal/private defined LLVM functions first so
    // externalizing them across partitions cannot collide with other modules during linking.
    if (!suffix.empty()) {
      std::vector<std::pair<mlir::Operation *, std::string>> toRename;
      for (mlir::Operation &op : slice.getBody()->getOperations()) {
        if (auto lfn = llvm::dyn_cast<mlir::LLVM::LLVMFuncOp>(&op)) {
          if (lfn.isExternal()) continue;
          auto link = lfn.getLinkage();
          if (link == mlir::LLVM::Linkage::Internal || link == mlir::LLVM::Linkage::Private) {
            toRename.emplace_back(&op, (lfn.getName() + suffix).str());
          }
        }
      }
      for (auto &[op, newName] : toRename) {
        auto newAttr = mlir::StringAttr::get(slice.getContext(), newName);
        if (mlir::succeeded(mlir::SymbolTable::replaceAllSymbolUses(op, newAttr, slice))) {
          mlir::SymbolTable::setSymbolName(op, newAttr);
        }
      }
    }

    for (mlir::Operation &op : llvm::make_early_inc_range(slice.getBody()->getOperations())) {
      if (auto fnOp = llvm::dyn_cast<mlir::FunctionOpInterface>(&op)) {
        if (fnOp.isExternal()) continue;
        std::string origName = fnOp.getName().str();
        if (!suffix.empty() && origName.size() > suffix.size() &&
            origName.compare(origName.size() - suffix.size(), suffix.size(), suffix.data(), suffix.size()) == 0) {
          origName.resize(origName.size() - suffix.size());
        }
        auto it = assignment.find(origName);
        bool mine = (it != assignment.end() && it->second == b);
        if (!mine) {
          fnOp.getFunctionBody().dropAllReferences();
          fnOp.getFunctionBody().getBlocks().clear();
          // Strip FusedLoc (which may carry DISubprogram) on declarations so LLVM IR translation succeeds.
          if (llvm::isa<mlir::FusedLoc>(op.getLoc())) {
            op.setLoc(mlir::UnknownLoc::get(slice.getContext()));
          }
        }
        if (auto lfn = llvm::dyn_cast<mlir::LLVM::LLVMFuncOp>(&op)) {
          auto link = lfn.getLinkage();
          if (link == mlir::LLVM::Linkage::Internal || link == mlir::LLVM::Linkage::Private) {
            lfn.setLinkage(mlir::LLVM::Linkage::External);
            lfn.setVisibility_(mlir::LLVM::Visibility::Hidden);
          } else if (!mine) {
            lfn.setLinkage(mlir::LLVM::Linkage::External);
          }
        } else if (!mine) {
          mlir::SymbolTable::setSymbolVisibility(&op, mlir::SymbolTable::Visibility::Private);
        }
      } else if (b > 0) {
        if (auto globalOp = llvm::dyn_cast<mlir::LLVM::GlobalOp>(&op)) {
          if (globalOp.getLinkage() == mlir::LLVM::Linkage::Internal ||
              globalOp.getLinkage() == mlir::LLVM::Linkage::Private) {
            continue;
          }
          globalOp.removeValueAttr();
          globalOp.getInitializerRegion().dropAllReferences();
          globalOp.getInitializerRegion().getBlocks().clear();
          globalOp.setLinkage(mlir::LLVM::Linkage::External);
        }
      }
    }
    outModules[b] = {slice.getOperation()};
  }
  return effectiveParts;
}
