#ifndef MLIR_C_BEAVER_ANALYSIS_H
#define MLIR_C_BEAVER_ANALYSIS_H
#include "mlir-c/Interfaces.h"
#include "mlir-c/Rewrite.h"
#ifdef __cplusplus
extern "C" {
#endif
// Internal adapters. The BEAM resource owns the session; no analysis handles or operation-specific property pointers
// escape to Elixir.
MLIR_CAPI_EXPORTED void *beaverAnalysisCreate(MlirOperation root);
MLIR_CAPI_EXPORTED void beaverAnalysisDestroy(void *session);
MLIR_CAPI_EXPORTED void beaverAnalysisInvalidate(void *session, unsigned preserved);
MLIR_CAPI_EXPORTED uint64_t beaverAnalysisGeneration(void *session);
MLIR_CAPI_EXPORTED unsigned beaverAnalysisCached(void *session);
MLIR_CAPI_EXPORTED int beaverAnalysisQuery(void *session, unsigned kind, MlirOperation lhs, MlirOperation rhs, MlirValue value);
MLIR_CAPI_EXPORTED bool beaverAnalysisLayout(void *session, MlirOperation scope, MlirType type, uint64_t *result);
typedef void (*BeaverSafepointCallback)(size_t, const MlirType *, size_t, const MlirValue *, const size_t *,
                                        size_t, MlirOperation, size_t, const MlirValue *, const size_t *, void *);
MLIR_CAPI_EXPORTED bool beaverAnalyzeSafepoints(void *session, MlirOperation func, const MlirOperation *points,
    size_t count, bool excludeEntryArgs, BeaverSafepointCallback callback, void *data);
MLIR_CAPI_EXPORTED bool beaverLowerResumableCFG(MlirOperation func, const MlirOperation *points, size_t count,
    MlirStringRef saveOp, MlirStringRef loadOp, intptr_t stateArg, intptr_t frameArg, intptr_t stride, uint64_t *frameBytes);
MLIR_CAPI_EXPORTED MlirLogicalResult beaverInferReturnTypes(
    MlirStringRef name, MlirContext context, MlirLocation location,
    intptr_t nOperands, MlirValue *operands, MlirAttribute attributes,
    MlirAttribute properties, intptr_t nRegions, MlirRegion *regions, MlirTypesCallback callback, void *data);
MLIR_CAPI_EXPORTED MlirLogicalResult beaverInferReturnComponents(
    MlirStringRef name, MlirContext context, MlirLocation location,
    intptr_t nOperands, MlirValue *operands, MlirAttribute attributes,
    MlirAttribute properties, intptr_t nRegions, MlirRegion *regions,
    MlirShapedTypeComponentsCallback callback, void *data);
typedef void (*BeaverNonDomUseCallback)(MlirValue, MlirOperation, uint64_t, void *);
MLIR_CAPI_EXPORTED bool beaverFindNonDominatingUses(MlirOperation func, BeaverNonDomUseCallback callback, void *data);
typedef void (*BeaverLiveOutCallback)(uint64_t, uint64_t, void *);
MLIR_CAPI_EXPORTED bool beaverBatchLiveOut(MlirOperation func, const MlirBlock *blocks, size_t numBlocks,
    const MlirValue *values, size_t numValues, BeaverLiveOutCallback callback, void *data);
typedef struct {
  MlirBlock block;
  const MlirValue *hot;
  const MlirValue *cold;
  size_t count;
} BeaverRestorePath;
MLIR_CAPI_EXPORTED bool beaverRepairSSADominance(
    MlirOperation func, const BeaverRestorePath *restores, size_t numRestores,
    size_t promoteThreshold, MlirStringRef slotAttr, size_t *outRepairedCount,
    MlirStringCallback errCallback, void *errData);
MLIR_CAPI_EXPORTED MlirLogicalResult beaverConversionRun(
    unsigned mode, MlirOperation root, MlirConversionTarget target,
    MlirFrozenRewritePatternSet patterns, MlirConversionConfig config, MlirStringCallback report, void *data);
#ifdef __cplusplus
}
#endif
#endif
