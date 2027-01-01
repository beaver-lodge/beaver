#ifndef BEAVER_CORE_H
#define BEAVER_CORE_H

#include <stddef.h>
#include <stdint.h>

/*
 * Beaver 2.0 L1 (`beaver-core`) coarse-grained wire/C-ABI contract (RFC 0001).
 *
 * Replaces 2,154 fine-grained MLIR C-API wrappers and C++->BEAM re-entrant
 * callbacks with 6 coarse-grained operations over compact Binary IR (`BVIR1`)
 * and structured JSON diagnostics.
 *
 * Wire framing: 4-byte big-endian length prefix (`{:packet, 4}`), followed by:
 *   byte 0: opcode (bvr_opcode_t)
 *   bytes 1..N: opcode-specific payload
 */

typedef enum {
  BVR_OP_PING = 1,
  BVR_OP_VERIFY_AND_ANALYZE = 2,
  BVR_OP_TRANSFORM = 3,
  BVR_OP_EMIT_LLVM_IR = 4,
  BVR_OP_EMIT_MLIR_TEXT = 5,
  BVR_OP_ABI_CODEGEN = 6
} bvr_opcode_t;

typedef enum {
  BVR_ANALYSIS_CFG = 1 << 0,
  BVR_ANALYSIS_DOMINATORS = 1 << 1,
  BVR_ANALYSIS_LIVENESS = 1 << 2,
  BVR_ANALYSIS_CONSTANTS = 1 << 3,
  BVR_ANALYSIS_SAFEPOINTS = 1 << 4
} bvr_analysis_mask_t;

#define BVR_BVIR_MAGIC "BVIR1"
#define BVR_BVIR_VERSION 1

#endif /* BEAVER_CORE_H */
