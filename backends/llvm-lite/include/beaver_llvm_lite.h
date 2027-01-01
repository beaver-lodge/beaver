#ifndef BEAVER_LLVM_LITE_H
#define BEAVER_LLVM_LITE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  BVL_OK = 0,
  BVL_ERR_INVALID_ARG = 1,
  BVL_ERR_LIB_LOAD = 2,
  BVL_ERR_MISSING_SYMBOL = 3,
  BVL_ERR_UNSUPPORTED_VERSION = 4,
  BVL_ERR_PARSE = 5,
  BVL_ERR_VERIFY = 6,
  BVL_ERR_TARGET = 7,
  BVL_ERR_PASSES = 8,
  BVL_ERR_EMIT = 9,
  BVL_ERR_IO = 10,
  BVL_ERR_OOM = 11
} bvl_status_t;

typedef enum {
  BVL_FORMAT_OBJECT = 0,
  BVL_FORMAT_ASSEMBLY = 1
} bvl_output_format_t;

typedef struct bvl_session bvl_session_t;

typedef struct {
  char *triple;
  char *cpu;
  char *features;
  char *lib_path;
  unsigned int llvm_major;
  unsigned int llvm_minor;
  unsigned int llvm_patch;
} bvl_target_info_t;

typedef struct {
  const char *ll_data;
  size_t ll_len;
  const char *out_path;
  const char *triple;        /* optional; NULL or "" uses host default */
  const char *cpu;           /* optional; NULL or "" uses host cpu */
  const char *features;      /* optional; NULL or "" uses host features */
  const char *pass_pipeline; /* optional; NULL or "" selects default<O1/O2/O3> */
  int opt_level;             /* 0..3 */
  int pic;                   /* 1 = PIC (default), 0 = static */
  bvl_output_format_t format;
} bvl_compile_request_t;

typedef struct {
  uint64_t parse_ns;
  uint64_t opt_ns;
  uint64_t codegen_ns;
} bvl_compile_stats_t;

typedef struct {
  bvl_status_t status;
  bvl_compile_stats_t stats;
  char *error_message;
} bvl_compile_result_t;

/*
 * Opens a dynamic libLLVM (18..24) session via dlopen.
 *
 * Resolution order:
 *   1. Explicit `lib_path` if non-NULL and non-empty (fail-fast if invalid).
 *   2. `BEAVER_LLVM_LIB` env var if non-empty (fail-fast if invalid; never falls back).
 *   3. `LLVM_PREFIX` env var (`$LLVM_PREFIX/lib/libLLVM.{so,dylib}`, fail-fast if invalid).
 *   4. Standard system library search paths for LLVM 18..24.
 */
bvl_status_t bvl_session_open(const char *lib_path, bvl_session_t **out_session, char **err_out);

void bvl_session_close(bvl_session_t *session);

bvl_status_t bvl_host_target(bvl_session_t *session, bvl_target_info_t *out_info, char **err_out);

void bvl_target_info_dispose(bvl_target_info_t *info);

bvl_status_t bvl_verify_ll(bvl_session_t *session, const char *ll_data, size_t ll_len, char **err_out);

bvl_status_t bvl_compile_ll_to_file(
    bvl_session_t *session,
    const bvl_compile_request_t *req,
    bvl_compile_stats_t *stats_out,
    char **err_out);

bvl_status_t bvl_compile_batch_parallel(
    bvl_session_t *session,
    const bvl_compile_request_t *reqs,
    size_t count,
    int max_threads,
    bvl_compile_result_t *results_out);

void bvl_compile_result_dispose(bvl_compile_result_t *res);

const char *bvl_status_code_str(bvl_status_t status);

void bvl_free_string(char *s);

#ifdef __cplusplus
}
#endif

#endif /* BEAVER_LLVM_LITE_H */
