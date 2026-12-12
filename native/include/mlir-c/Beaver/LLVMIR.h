#ifndef MLIR_C_BEAVER_LLVM_IR_H
#define MLIR_C_BEAVER_LLVM_IR_H
#include "mlir-c/IR.h"
#include "mlir-c/Support.h"
#ifdef __cplusplus
extern "C" {
#endif
/// Translates an MLIR module to LLVM IR and streams its textual form to the callback. All LLVM objects and the printed
/// message are owned and released by this call. Failure is reported without invoking the callback.
MLIR_CAPI_EXPORTED MlirLogicalResult beaverTranslateModuleToLLVMIRText(MlirOperation module,
                                                                       MlirStringCallback callback, void *userData);
/// Compiles textual LLVM IR to NVPTX assembly and streams the result to outputCallback. Diagnostics are streamed to
/// errorCallback. All temporary LLVM objects and buffers are owned and released by this call.
MLIR_CAPI_EXPORTED MlirLogicalResult beaverCompileLLVMIRToPTX(MlirStringRef llvmIR, MlirStringRef cpu,
                                                              MlirStringRef features, MlirStringCallback outputCallback,
                                                              MlirStringCallback errorCallback, void *userData);
/// Internal object compilation adapters shared by the C++ implementation and Zig bindings.
MLIR_CAPI_EXPORTED void beaverLLVMGetHostTarget(MlirStringCallback callback, void *data);
MLIR_CAPI_EXPORTED MlirLogicalResult beaverCompileToObject(MlirOperation module, MlirStringRef ir,
    MlirStringRef triple, MlirStringRef cpu, MlirStringRef features, unsigned irLevel, unsigned cgLevel,
    MlirStringRef passPipeline, int inlinerThreshold, unsigned flags,
    uint64_t *timings, MlirStringCallback output, MlirStringCallback error, void *data);
MLIR_CAPI_EXPORTED MlirLogicalResult beaverLinkToObject(const MlirStringRef *modules, size_t numModules,
    const MlirStringRef *exports, size_t numExports,
    MlirStringRef triple, MlirStringRef cpu, MlirStringRef features, unsigned irLevel, unsigned cgLevel,
    MlirStringRef passPipeline, int inlinerThreshold, unsigned flags,
    uint64_t *timings, MlirStringCallback output, MlirStringCallback error, void *data);
typedef void (*BeaverObjectCallback)(size_t index, MlirStringRef bytes, void *data);
MLIR_CAPI_EXPORTED MlirLogicalResult beaverCompileToObjects(MlirOperation module, MlirStringRef ir,
    MlirStringRef triple, MlirStringRef cpu, MlirStringRef features, unsigned irLevel, unsigned cgLevel,
    MlirStringRef passPipeline, int inlinerThreshold, unsigned flags, unsigned numPartitions, unsigned maxThreads,
    uint64_t *timings, BeaverObjectCallback output, MlirStringCallback error, void *data);
MLIR_CAPI_EXPORTED MlirLogicalResult beaverLinkToObjects(const MlirStringRef *modules, size_t numModules,
    const MlirStringRef *exports, size_t numExports,
    MlirStringRef triple, MlirStringRef cpu, MlirStringRef features, unsigned irLevel, unsigned cgLevel,
    MlirStringRef passPipeline, int inlinerThreshold, unsigned flags, unsigned numPartitions, unsigned maxThreads,
    uint64_t *timings, BeaverObjectCallback output, MlirStringCallback error, void *data);
MLIR_CAPI_EXPORTED MlirModule beaverExtractFunctionModule(MlirOperation module, MlirStringRef name, bool globals);
MLIR_CAPI_EXPORTED size_t beaverSplitMLIRModule(MlirOperation module, unsigned numPartitions,
    MlirStringRef uniqueSuffix, MlirModule *outModules);
#ifdef __cplusplus
}
#endif
#endif // MLIR_C_BEAVER_LLVM_IR_H
