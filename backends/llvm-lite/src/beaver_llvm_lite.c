#define _POSIX_C_SOURCE 200809L

#include "beaver_llvm_lite.h"

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/*
 * Minimal headerless LLVM-C ABI definitions loaded dynamically via dlopen.
 * Supports system libLLVM 18..24 with zero compile-time LLVM headers or rpath coupling.
 */

typedef int LLVMBool;
typedef void *LLVMContextRef;
typedef void *LLVMModuleRef;
typedef void *LLVMMemoryBufferRef;
typedef void *LLVMTargetRef;
typedef void *LLVMTargetMachineRef;
typedef void *LLVMTargetDataRef;
typedef void *LLVMPassBuilderOptionsRef;
typedef void *LLVMErrorRef;

enum {
  LLVMReturnStatusAction = 2,
  LLVMCodeGenLevelNone = 0,
  LLVMCodeGenLevelLess = 1,
  LLVMCodeGenLevelDefault = 2,
  LLVMCodeGenLevelAggressive = 3,
  LLVMRelocStatic = 1,
  LLVMRelocPIC = 2,
  LLVMCodeModelDefault = 0,
  LLVMAssemblyFile = 0,
  LLVMObjectFile = 1
};

struct bvl_session {
  void *handle;
  char *lib_path;
  char *default_triple;
  char *host_cpu;
  char *host_features;
  unsigned int llvm_major;
  unsigned int llvm_minor;
  unsigned int llvm_patch;

  void (*GetVersion)(unsigned int *, unsigned int *, unsigned int *);
  char *(*GetDefaultTargetTriple)(void);
  char *(*GetHostCPUName)(void);
  char *(*GetHostCPUFeatures)(void);
  LLVMContextRef (*ContextCreate)(void);
  void (*ContextDispose)(LLVMContextRef);
  LLVMMemoryBufferRef (*CreateMemoryBufferWithMemoryRange)(
      const char *, size_t, const char *, LLVMBool);
  void (*DisposeMemoryBuffer)(LLVMMemoryBufferRef);
  LLVMBool (*ParseIRInContext2)(
      LLVMContextRef, LLVMMemoryBufferRef, LLVMModuleRef *, char **);
  LLVMBool (*ParseIRInContext)(
      LLVMContextRef, LLVMMemoryBufferRef, LLVMModuleRef *, char **);
  LLVMBool (*VerifyModule)(LLVMModuleRef, int, char **);
  void (*DisposeModule)(LLVMModuleRef);
  void (*DisposeMessage)(char *);
  LLVMBool (*GetTargetFromTriple)(const char *, LLVMTargetRef *, char **);
  LLVMTargetMachineRef (*CreateTargetMachine)(
      LLVMTargetRef, const char *, const char *, const char *, int, int, int);
  void (*DisposeTargetMachine)(LLVMTargetMachineRef);
  LLVMTargetDataRef (*CreateTargetDataLayout)(LLVMTargetMachineRef);
  void (*SetTarget)(LLVMModuleRef, const char *);
  void (*SetModuleDataLayout)(LLVMModuleRef, LLVMTargetDataRef);
  void (*DisposeTargetData)(LLVMTargetDataRef);
  LLVMPassBuilderOptionsRef (*CreatePassBuilderOptions)(void);
  void (*PassBuilderOptionsSetLoopVectorization)(LLVMPassBuilderOptionsRef, LLVMBool);
  void (*PassBuilderOptionsSetSLPVectorization)(LLVMPassBuilderOptionsRef, LLVMBool);
  LLVMErrorRef (*RunPasses)(
      LLVMModuleRef, const char *, LLVMTargetMachineRef, LLVMPassBuilderOptionsRef);
  void (*DisposePassBuilderOptions)(LLVMPassBuilderOptionsRef);
  char *(*GetErrorMessage)(LLVMErrorRef);
  void (*DisposeErrorMessage)(char *);
  LLVMBool (*TargetMachineEmitToFile)(
      LLVMTargetMachineRef, LLVMModuleRef, const char *, int, char **);
};

static uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static char *bvl_strdup(const char *s) {
  if (!s) return NULL;
  size_t len = strlen(s);
  char *copy = (char *)malloc(len + 1);
  if (!copy) return NULL;
  memcpy(copy, s, len + 1);
  return copy;
}

static void set_errf(char **err_out, const char *fmt, ...) {
  if (!err_out) return;
  va_list ap;
  va_start(ap, fmt);
  va_list ap2;
  va_copy(ap2, ap);
  int needed = vsnprintf(NULL, 0, fmt, ap);
  va_end(ap);
  if (needed < 0) {
    va_end(ap2);
    *err_out = bvl_strdup("formatting error");
    return;
  }
  char *buf = (char *)malloc((size_t)needed + 1);
  if (!buf) {
    va_end(ap2);
    *err_out = NULL;
    return;
  }
  vsnprintf(buf, (size_t)needed + 1, fmt, ap2);
  va_end(ap2);
  *err_out = buf;
}

static void call_void_sym(void *h, const char *name) {
  void *sym = dlsym(h, name);
  if (sym) {
    void (*fn)(void);
    memcpy(&fn, &sym, sizeof(fn));
    fn();
  }
}

static void *try_dlopen_path(const char *path, char **dlerr_out) {
  dlerror();
  void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
  if (!h && dlerr_out) {
    const char *e = dlerror();
    *dlerr_out = bvl_strdup(e ? e : "dlopen returned NULL");
  }
  return h;
}

static int mkdir_p(const char *path) {
  if (!path || !*path) return 0;
  char *tmp = bvl_strdup(path);
  if (!tmp) return -1;
  size_t len = strlen(tmp);
  if (len > 1 && tmp[len - 1] == '/') tmp[len - 1] = '\0';
  for (char *p = tmp + 1; *p; p++) {
    if (*p == '/') {
      *p = '\0';
      if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        free(tmp);
        return -1;
      }
      *p = '/';
    }
  }
  int rc = (mkdir(tmp, 0755) != 0 && errno != EEXIST) ? -1 : 0;
  free(tmp);
  return rc;
}

static int ensure_parent_dir(const char *filepath) {
  const char *slash = strrchr(filepath, '/');
  if (!slash || slash == filepath) return 0;
  size_t dlen = (size_t)(slash - filepath);
  char *dir = (char *)malloc(dlen + 1);
  if (!dir) return -1;
  memcpy(dir, filepath, dlen);
  dir[dlen] = '\0';
  int rc = mkdir_p(dir);
  free(dir);
  return rc;
}

static void *resolve_and_open_libllvm(
    const char *explicit_path,
    char **resolved_path_out,
    char **err_out) {
  char *dlerr = NULL;

  /* 1. Explicit path argument: strict fail-fast, never fall back. */
  if (explicit_path && *explicit_path) {
    void *h = try_dlopen_path(explicit_path, &dlerr);
    if (!h) {
      set_errf(err_out, "failed to dlopen explicit libLLVM '%s': %s", explicit_path,
               dlerr ? dlerr : "unknown error");
      free(dlerr);
      return NULL;
    }
    *resolved_path_out = bvl_strdup(explicit_path);
    return h;
  }

  /* 2. BEAVER_LLVM_LIB env var: strict fail-fast, never silently fall back. */
  const char *env_lib = getenv("BEAVER_LLVM_LIB");
  if (env_lib && *env_lib) {
    void *h = try_dlopen_path(env_lib, &dlerr);
    if (!h) {
      set_errf(err_out, "BEAVER_LLVM_LIB='%s' could not be loaded: %s", env_lib,
               dlerr ? dlerr : "unknown error");
      free(dlerr);
      return NULL;
    }
    *resolved_path_out = bvl_strdup(env_lib);
    return h;
  }

  /* 3. LLVM_PREFIX env var: strict fail-fast if explicitly set. */
  const char *env_prefix = getenv("LLVM_PREFIX");
  if (env_prefix && *env_prefix) {
    char path[1024];
#ifdef __APPLE__
    snprintf(path, sizeof(path), "%s/lib/libLLVM.dylib", env_prefix);
#else
    snprintf(path, sizeof(path), "%s/lib/libLLVM.so", env_prefix);
#endif
    void *h = try_dlopen_path(path, &dlerr);
    if (!h) {
      set_errf(err_out, "LLVM_PREFIX='%s' libLLVM '%s' could not be loaded: %s",
               env_prefix, path, dlerr ? dlerr : "unknown error");
      free(dlerr);
      return NULL;
    }
    *resolved_path_out = bvl_strdup(path);
    return h;
  }

  /* 4. Standard system locations covering LLVM 18..24. */
  static const char *const candidates[] = {
#ifdef __APPLE__
    "/opt/homebrew/opt/llvm/lib/libLLVM.dylib",
    "/opt/homebrew/opt/llvm@21/lib/libLLVM.dylib",
    "/opt/homebrew/opt/llvm@20/lib/libLLVM.dylib",
    "/opt/homebrew/opt/llvm@19/lib/libLLVM.dylib",
    "/opt/homebrew/opt/llvm@18/lib/libLLVM.dylib",
    "/usr/local/opt/llvm/lib/libLLVM.dylib",
    "libLLVM.dylib",
#else
    "libLLVM-24.so",
    "libLLVM-23.so",
    "libLLVM-22.so",
    "libLLVM-21.so",
    "libLLVM-20.so",
    "libLLVM-19.so",
    "libLLVM-18.so",
    "/usr/lib/x86_64-linux-gnu/libLLVM-24.so",
    "/usr/lib/x86_64-linux-gnu/libLLVM-21.so",
    "/usr/lib/x86_64-linux-gnu/libLLVM-20.so",
    "/usr/lib/x86_64-linux-gnu/libLLVM-19.so",
    "/usr/lib/x86_64-linux-gnu/libLLVM-18.so",
    "/usr/lib/aarch64-linux-gnu/libLLVM-24.so",
    "/usr/lib/aarch64-linux-gnu/libLLVM-21.so",
    "/usr/lib/aarch64-linux-gnu/libLLVM-20.so",
    "/usr/lib/aarch64-linux-gnu/libLLVM-19.so",
    "/usr/lib/aarch64-linux-gnu/libLLVM-18.so",
    "/usr/lib/llvm-24/lib/libLLVM.so",
    "/usr/lib/llvm-21/lib/libLLVM.so",
    "/usr/lib/llvm-20/lib/libLLVM.so",
    "/usr/lib/llvm-19/lib/libLLVM.so",
    "/usr/lib/llvm-18/lib/libLLVM.so",
    "libLLVM.so",
#endif
    NULL
  };

  for (int i = 0; candidates[i]; i++) {
    void *h = try_dlopen_path(candidates[i], NULL);
    if (h) {
      *resolved_path_out = bvl_strdup(candidates[i]);
      return h;
    }
  }

  /* 5. Optional fallback auto-discovery (LLVM_SYSPATH, BEAVER_LLVM_FALLBACK_LIB, sibling checkout). */
  const char *syspath = getenv("LLVM_SYSPATH");
  if (syspath && *syspath) {
    char path[1024];
#ifdef __APPLE__
    snprintf(path, sizeof(path), "%s/lib/libLLVM.dylib", syspath);
#else
    snprintf(path, sizeof(path), "%s/lib/libLLVM.so", syspath);
#endif
    void *h = try_dlopen_path(path, NULL);
    if (h) {
      *resolved_path_out = bvl_strdup(path);
      return h;
    }
  }

  const char *fallback_lib = getenv("BEAVER_LLVM_FALLBACK_LIB");
  if (fallback_lib && *fallback_lib) {
    void *h = try_dlopen_path(fallback_lib, NULL);
    if (h) {
      *resolved_path_out = bvl_strdup(fallback_lib);
      return h;
    }
  }

  const char *home = getenv("HOME");
  if (home && *home) {
    char path[1024];
#ifdef __APPLE__
    snprintf(path, sizeof(path), "%s/garage/llvm-prebuilt/lib/libLLVM.dylib", home);
#else
    snprintf(path, sizeof(path), "%s/garage/llvm-prebuilt/lib/libLLVM.so", home);
#endif
    void *h = try_dlopen_path(path, NULL);
    if (h) {
      *resolved_path_out = bvl_strdup(path);
      return h;
    }
  }

  set_errf(err_out,
           "could not locate system libLLVM (18..24); set BEAVER_LLVM_LIB or LLVM_PREFIX");
  return NULL;
}

#define LOAD_SYM_OR_FAIL(s, h, field, name)                                     \
  do {                                                                          \
    void *_sym = dlsym((h), (name));                                            \
    if (!_sym) {                                                                \
      set_errf(err_out, "libLLVM '%s' is missing required symbol '%s'",         \
               (s)->lib_path ? (s)->lib_path : "<unknown>", (name));            \
      bvl_session_close((s));                                                   \
      return BVL_ERR_MISSING_SYMBOL;                                            \
    }                                                                           \
    memcpy(&(s)->field, &_sym, sizeof((s)->field));                             \
  } while (0)

bvl_status_t bvl_session_open(const char *lib_path, bvl_session_t **out_session, char **err_out) {
  if (!out_session) {
    set_errf(err_out, "out_session must not be NULL");
    return BVL_ERR_INVALID_ARG;
  }
  *out_session = NULL;

  bvl_session_t *s = (bvl_session_t *)calloc(1, sizeof(bvl_session_t));
  if (!s) {
    set_errf(err_out, "out of memory allocating bvl_session");
    return BVL_ERR_OOM;
  }

  void *h = resolve_and_open_libllvm(lib_path, &s->lib_path, err_out);
  if (!h) {
    free(s);
    return BVL_ERR_LIB_LOAD;
  }
  s->handle = h;

  /* Optional version check: enforce 18..24 when LLVMGetVersion is available. */
  void *ver_sym = dlsym(h, "LLVMGetVersion");
  if (ver_sym) {
    memcpy(&s->GetVersion, &ver_sym, sizeof(s->GetVersion));
    s->GetVersion(&s->llvm_major, &s->llvm_minor, &s->llvm_patch);
    if (s->llvm_major < 18 || s->llvm_major > 24) {
      set_errf(err_out,
               "unsupported libLLVM version %u.%u.%u from '%s' (supported range: 18..24)",
               s->llvm_major, s->llvm_minor, s->llvm_patch,
               s->lib_path ? s->lib_path : "<unknown>");
      bvl_session_close(s);
      return BVL_ERR_UNSUPPORTED_VERSION;
    }
  }

  /* Initialize host native target only (no mandatory NVPTX target link). */
#if defined(__x86_64__) || defined(_M_X64)
  call_void_sym(h, "LLVMInitializeX86TargetInfo");
  call_void_sym(h, "LLVMInitializeX86Target");
  call_void_sym(h, "LLVMInitializeX86TargetMC");
  call_void_sym(h, "LLVMInitializeX86AsmPrinter");
  call_void_sym(h, "LLVMInitializeX86AsmParser");
#elif defined(__aarch64__) || defined(_M_ARM64)
  call_void_sym(h, "LLVMInitializeAArch64TargetInfo");
  call_void_sym(h, "LLVMInitializeAArch64Target");
  call_void_sym(h, "LLVMInitializeAArch64TargetMC");
  call_void_sym(h, "LLVMInitializeAArch64AsmPrinter");
  call_void_sym(h, "LLVMInitializeAArch64AsmParser");
#endif

  LOAD_SYM_OR_FAIL(s, h, GetDefaultTargetTriple, "LLVMGetDefaultTargetTriple");
  LOAD_SYM_OR_FAIL(s, h, GetHostCPUName, "LLVMGetHostCPUName");
  LOAD_SYM_OR_FAIL(s, h, GetHostCPUFeatures, "LLVMGetHostCPUFeatures");
  LOAD_SYM_OR_FAIL(s, h, ContextCreate, "LLVMContextCreate");
  LOAD_SYM_OR_FAIL(s, h, ContextDispose, "LLVMContextDispose");
  LOAD_SYM_OR_FAIL(s, h, CreateMemoryBufferWithMemoryRange, "LLVMCreateMemoryBufferWithMemoryRange");
  LOAD_SYM_OR_FAIL(s, h, DisposeMemoryBuffer, "LLVMDisposeMemoryBuffer");

  void *p2 = dlsym(h, "LLVMParseIRInContext2");
  void *p1 = dlsym(h, "LLVMParseIRInContext");
  if (!p2 && !p1) {
    set_errf(err_out, "libLLVM '%s' is missing LLVMParseIRInContext2/LLVMParseIRInContext",
             s->lib_path ? s->lib_path : "<unknown>");
    bvl_session_close(s);
    return BVL_ERR_MISSING_SYMBOL;
  }
  if (p2) memcpy(&s->ParseIRInContext2, &p2, sizeof(s->ParseIRInContext2));
  if (p1) memcpy(&s->ParseIRInContext, &p1, sizeof(s->ParseIRInContext));

  LOAD_SYM_OR_FAIL(s, h, VerifyModule, "LLVMVerifyModule");
  LOAD_SYM_OR_FAIL(s, h, DisposeModule, "LLVMDisposeModule");
  LOAD_SYM_OR_FAIL(s, h, DisposeMessage, "LLVMDisposeMessage");
  LOAD_SYM_OR_FAIL(s, h, GetTargetFromTriple, "LLVMGetTargetFromTriple");
  LOAD_SYM_OR_FAIL(s, h, CreateTargetMachine, "LLVMCreateTargetMachine");
  LOAD_SYM_OR_FAIL(s, h, DisposeTargetMachine, "LLVMDisposeTargetMachine");
  LOAD_SYM_OR_FAIL(s, h, CreateTargetDataLayout, "LLVMCreateTargetDataLayout");
  LOAD_SYM_OR_FAIL(s, h, SetTarget, "LLVMSetTarget");
  LOAD_SYM_OR_FAIL(s, h, SetModuleDataLayout, "LLVMSetModuleDataLayout");
  LOAD_SYM_OR_FAIL(s, h, DisposeTargetData, "LLVMDisposeTargetData");
  LOAD_SYM_OR_FAIL(s, h, CreatePassBuilderOptions, "LLVMCreatePassBuilderOptions");
  LOAD_SYM_OR_FAIL(s, h, PassBuilderOptionsSetLoopVectorization,
                   "LLVMPassBuilderOptionsSetLoopVectorization");
  LOAD_SYM_OR_FAIL(s, h, PassBuilderOptionsSetSLPVectorization,
                   "LLVMPassBuilderOptionsSetSLPVectorization");
  LOAD_SYM_OR_FAIL(s, h, RunPasses, "LLVMRunPasses");
  LOAD_SYM_OR_FAIL(s, h, DisposePassBuilderOptions, "LLVMDisposePassBuilderOptions");
  LOAD_SYM_OR_FAIL(s, h, GetErrorMessage, "LLVMGetErrorMessage");
  LOAD_SYM_OR_FAIL(s, h, DisposeErrorMessage, "LLVMDisposeErrorMessage");
  LOAD_SYM_OR_FAIL(s, h, TargetMachineEmitToFile, "LLVMTargetMachineEmitToFile");

  char *raw_triple = s->GetDefaultTargetTriple();
  char *raw_cpu = s->GetHostCPUName();
  char *raw_features = s->GetHostCPUFeatures();
  s->default_triple = bvl_strdup(raw_triple ? raw_triple : "unknown");
  s->host_cpu = bvl_strdup(raw_cpu ? raw_cpu : "generic");
  s->host_features = bvl_strdup(raw_features ? raw_features : "");
  if (raw_triple) s->DisposeMessage(raw_triple);
  if (raw_cpu) s->DisposeMessage(raw_cpu);
  if (raw_features) s->DisposeMessage(raw_features);

  *out_session = s;
  return BVL_OK;
}

void bvl_session_close(bvl_session_t *session) {
  if (!session) return;
  free(session->lib_path);
  free(session->default_triple);
  free(session->host_cpu);
  free(session->host_features);
  /*
   * Intentionally keep libLLVM loaded until process exit rather than dlclose(),
   * because LLVM global ManagedStatic destructors are not safe across repeated
   * dlopen/dlclose cycles in the same process.
   */
  free(session);
}

bvl_status_t bvl_host_target(bvl_session_t *session, bvl_target_info_t *out_info, char **err_out) {
  if (!session || !out_info) {
    set_errf(err_out, "session and out_info must not be NULL");
    return BVL_ERR_INVALID_ARG;
  }
  memset(out_info, 0, sizeof(*out_info));
  out_info->triple = bvl_strdup(session->default_triple ? session->default_triple : "unknown");
  out_info->cpu = bvl_strdup(session->host_cpu ? session->host_cpu : "generic");
  out_info->features = bvl_strdup(session->host_features ? session->host_features : "");
  out_info->lib_path = bvl_strdup(session->lib_path ? session->lib_path : "");
  out_info->llvm_major = session->llvm_major;
  out_info->llvm_minor = session->llvm_minor;
  out_info->llvm_patch = session->llvm_patch;
  return BVL_OK;
}

void bvl_target_info_dispose(bvl_target_info_t *info) {
  if (!info) return;
  free(info->triple);
  free(info->cpu);
  free(info->features);
  free(info->lib_path);
  memset(info, 0, sizeof(*info));
}

typedef struct {
  LLVMTargetRef target;
  LLVMTargetMachineRef tm[4];
  LLVMTargetDataRef dl[4];
} worker_tm_cache_t;

static void worker_cache_dispose(bvl_session_t *s, worker_tm_cache_t *c) {
  for (int i = 0; i < 4; i++) {
    if (c->dl[i]) {
      s->DisposeTargetData(c->dl[i]);
      c->dl[i] = NULL;
    }
    if (c->tm[i]) {
      s->DisposeTargetMachine(c->tm[i]);
      c->tm[i] = NULL;
    }
  }
  c->target = NULL;
}

static int parse_ir_module(
    bvl_session_t *s,
    LLVMContextRef ctx,
    const char *ll_data,
    size_t ll_len,
    LLVMModuleRef *mod_out,
    char **err_out) {
  /*
   * LLVM's LLexer requires a NUL terminator at `InputData[InputDataLength]`.
   * Always copy into a private NUL-terminated buffer so arbitrary binary slices
   * (such as packed batch frames) never read past `ll_len`.
   */
  char *nul_copy = (char *)malloc(ll_len + 1);
  if (!nul_copy) {
    set_errf(err_out, "out of memory copying LLVM IR buffer");
    return -1;
  }
  if (ll_len > 0) memcpy(nul_copy, ll_data, ll_len);
  nul_copy[ll_len] = '\0';

  LLVMMemoryBufferRef buf =
      s->CreateMemoryBufferWithMemoryRange(nul_copy, ll_len, "beaver_unit.ll", 1);
  if (!buf) {
    free(nul_copy);
    set_errf(err_out, "LLVMCreateMemoryBufferWithMemoryRange failed");
    return -1;
  }
  char *parse_err = NULL;
  int rc;
  if (s->ParseIRInContext2) {
    rc = s->ParseIRInContext2(ctx, buf, mod_out, &parse_err);
    s->DisposeMemoryBuffer(buf);
  } else {
    rc = s->ParseIRInContext(ctx, buf, mod_out, &parse_err);
  }
  free(nul_copy);
  if (rc != 0) {
    set_errf(err_out, "%s", parse_err ? parse_err : "LLVMParseIRInContext failed");
    if (parse_err) s->DisposeMessage(parse_err);
    return -1;
  }
  if (parse_err) s->DisposeMessage(parse_err);
  return 0;
}

bvl_status_t bvl_verify_ll(bvl_session_t *session, const char *ll_data, size_t ll_len, char **err_out) {
  if (!session || !ll_data) {
    set_errf(err_out, "session and ll_data must not be NULL");
    return BVL_ERR_INVALID_ARG;
  }
  LLVMContextRef ctx = session->ContextCreate();
  if (!ctx) {
    set_errf(err_out, "LLVMContextCreate failed");
    return BVL_ERR_OOM;
  }
  LLVMModuleRef mod = NULL;
  if (parse_ir_module(session, ctx, ll_data, ll_len, &mod, err_out) != 0) {
    session->ContextDispose(ctx);
    return BVL_ERR_PARSE;
  }
  char *ver_err = NULL;
  int vrc = session->VerifyModule(mod, LLVMReturnStatusAction, &ver_err);
  session->DisposeModule(mod);
  session->ContextDispose(ctx);
  if (vrc != 0) {
    set_errf(err_out, "%s", ver_err ? ver_err : "LLVMVerifyModule failed");
    if (ver_err) session->DisposeMessage(ver_err);
    return BVL_ERR_VERIFY;
  }
  if (ver_err) session->DisposeMessage(ver_err);
  return BVL_OK;
}

static bvl_status_t compile_ll_impl(
    bvl_session_t *s,
    worker_tm_cache_t *cache,
    const bvl_compile_request_t *req,
    bvl_compile_stats_t *stats_out,
    char **err_out) {
  if (!s || !req || !req->ll_data || !req->out_path || !*req->out_path) {
    set_errf(err_out, "invalid compile request (missing ll_data or out_path)");
    return BVL_ERR_INVALID_ARG;
  }

  bvl_compile_stats_t stats = {0, 0, 0};
  uint64_t t0 = now_ns();

  LLVMContextRef ctx = s->ContextCreate();
  if (!ctx) {
    set_errf(err_out, "LLVMContextCreate failed");
    return BVL_ERR_OOM;
  }

  LLVMModuleRef mod = NULL;
  if (parse_ir_module(s, ctx, req->ll_data, req->ll_len, &mod, err_out) != 0) {
    s->ContextDispose(ctx);
    return BVL_ERR_PARSE;
  }

  char *ver_err = NULL;
  if (s->VerifyModule(mod, LLVMReturnStatusAction, &ver_err) != 0) {
    set_errf(err_out, "%s", ver_err ? ver_err : "LLVMVerifyModule failed");
    if (ver_err) s->DisposeMessage(ver_err);
    s->DisposeModule(mod);
    s->ContextDispose(ctx);
    return BVL_ERR_VERIFY;
  }
  if (ver_err) s->DisposeMessage(ver_err);
  uint64_t t1 = now_ns();
  stats.parse_ns = t1 - t0;

  int lvl = req->opt_level;
  if (lvl < 0) lvl = 0;
  if (lvl > 3) lvl = 3;

  const char *triple = (req->triple && *req->triple) ? req->triple : s->default_triple;
  const char *cpu = (req->cpu && *req->cpu) ? req->cpu : s->host_cpu;
  const char *features = (req->features && *req->features) ? req->features : s->host_features;
  int reloc = req->pic ? LLVMRelocPIC : LLVMRelocStatic;
  int use_cache = (cache != NULL) &&
                  (!req->triple || !*req->triple) &&
                  (!req->cpu || !*req->cpu) &&
                  (!req->features || !*req->features) &&
                  (req->pic != 0);

  LLVMTargetMachineRef tm = NULL;
  LLVMTargetDataRef dl = NULL;
  int owns_tm = 0;

  if (use_cache && cache->tm[lvl]) {
    tm = cache->tm[lvl];
    dl = cache->dl[lvl];
  } else {
    LLVMTargetRef target = use_cache ? cache->target : NULL;
    if (!target) {
      char *tgt_err = NULL;
      if (s->GetTargetFromTriple(triple, &target, &tgt_err) != 0) {
        set_errf(err_out, "%s", tgt_err ? tgt_err : "LLVMGetTargetFromTriple failed");
        if (tgt_err) s->DisposeMessage(tgt_err);
        s->DisposeModule(mod);
        s->ContextDispose(ctx);
        return BVL_ERR_TARGET;
      }
      if (tgt_err) s->DisposeMessage(tgt_err);
      if (use_cache) cache->target = target;
    }

    int cg_opt = LLVMCodeGenLevelNone;
    if (lvl == 1) cg_opt = LLVMCodeGenLevelLess;
    else if (lvl == 2) cg_opt = LLVMCodeGenLevelDefault;
    else if (lvl >= 3) cg_opt = LLVMCodeGenLevelAggressive;

    tm = s->CreateTargetMachine(
        target, triple, cpu ? cpu : "generic", features ? features : "",
        cg_opt, reloc, LLVMCodeModelDefault);
    if (!tm) {
      set_errf(err_out, "LLVMCreateTargetMachine failed for triple '%s'", triple);
      s->DisposeModule(mod);
      s->ContextDispose(ctx);
      return BVL_ERR_TARGET;
    }
    dl = s->CreateTargetDataLayout(tm);
    if (use_cache) {
      cache->tm[lvl] = tm;
      cache->dl[lvl] = dl;
    } else {
      owns_tm = 1;
    }
  }

  s->SetTarget(mod, triple);
  s->SetModuleDataLayout(mod, dl);
  if (owns_tm && dl) {
    s->DisposeTargetData(dl);
    dl = NULL;
  }

  const char *pipeline = NULL;
  if (req->pass_pipeline && *req->pass_pipeline) {
    pipeline = req->pass_pipeline;
  } else if (lvl == 1) {
    pipeline = "default<O1>";
  } else if (lvl == 2) {
    pipeline = "default<O2>";
  } else if (lvl >= 3) {
    pipeline = "default<O3>";
  }

  uint64_t t_opt0 = now_ns();
  if (pipeline) {
    LLVMPassBuilderOptionsRef pbo = s->CreatePassBuilderOptions();
    s->PassBuilderOptionsSetLoopVectorization(pbo, lvl >= 2 ? 1 : 0);
    s->PassBuilderOptionsSetSLPVectorization(pbo, lvl >= 2 ? 1 : 0);
    LLVMErrorRef perr = s->RunPasses(mod, pipeline, tm, pbo);
    s->DisposePassBuilderOptions(pbo);
    if (perr) {
      char *emsg = s->GetErrorMessage(perr);
      set_errf(err_out, "%s", emsg ? emsg : "LLVMRunPasses failed");
      if (emsg) s->DisposeErrorMessage(emsg);
      if (owns_tm) s->DisposeTargetMachine(tm);
      s->DisposeModule(mod);
      s->ContextDispose(ctx);
      return BVL_ERR_PASSES;
    }
  }
  uint64_t t_opt1 = now_ns();
  stats.opt_ns = t_opt1 - t_opt0;

  if (ensure_parent_dir(req->out_path) != 0) {
    set_errf(err_out, "failed to create parent directory for '%s': %s",
             req->out_path, strerror(errno));
    if (owns_tm) s->DisposeTargetMachine(tm);
    s->DisposeModule(mod);
    s->ContextDispose(ctx);
    return BVL_ERR_IO;
  }

  size_t plen = strlen(req->out_path);
  char *tmp_path = (char *)malloc(plen + 64);
  if (!tmp_path) {
    set_errf(err_out, "out of memory allocating temporary output path");
    if (owns_tm) s->DisposeTargetMachine(tm);
    s->DisposeModule(mod);
    s->ContextDispose(ctx);
    return BVL_ERR_OOM;
  }
  snprintf(tmp_path, plen + 64, "%s.tmp.%d.%lu",
           req->out_path, (int)getpid(), (unsigned long)pthread_self());

  int filetype = (req->format == BVL_FORMAT_ASSEMBLY) ? LLVMAssemblyFile : LLVMObjectFile;
  char *emit_err = NULL;
  uint64_t t_cg0 = now_ns();
  int emit_rc = s->TargetMachineEmitToFile(tm, mod, tmp_path, filetype, &emit_err);
  uint64_t t_cg1 = now_ns();
  stats.codegen_ns = t_cg1 - t_cg0;

  if (owns_tm) s->DisposeTargetMachine(tm);
  s->DisposeModule(mod);
  s->ContextDispose(ctx);

  if (emit_rc != 0) {
    unlink(tmp_path);
    free(tmp_path);
    set_errf(err_out, "%s", emit_err ? emit_err : "LLVMTargetMachineEmitToFile failed");
    if (emit_err) s->DisposeMessage(emit_err);
    return BVL_ERR_EMIT;
  }
  if (emit_err) s->DisposeMessage(emit_err);

  if (rename(tmp_path, req->out_path) != 0) {
    int saved = errno;
    set_errf(err_out, "failed to rename '%s' to '%s': %s", tmp_path, req->out_path, strerror(saved));
    unlink(tmp_path);
    free(tmp_path);
    return BVL_ERR_IO;
  }
  free(tmp_path);

  if (stats_out) *stats_out = stats;
  return BVL_OK;
}

bvl_status_t bvl_compile_ll_to_file(
    bvl_session_t *session,
    const bvl_compile_request_t *req,
    bvl_compile_stats_t *stats_out,
    char **err_out) {
  return compile_ll_impl(session, NULL, req, stats_out, err_out);
}

typedef struct {
  bvl_session_t *session;
  const bvl_compile_request_t *reqs;
  size_t *order;
  size_t count;
  bvl_compile_result_t *results;
  atomic_size_t next_idx;
} batch_ctx_t;

typedef struct {
  size_t idx;
  size_t weight;
} lpt_item_t;

static int cmp_lpt_desc(const void *a, const void *b) {
  const lpt_item_t *ia = (const lpt_item_t *)a;
  const lpt_item_t *ib = (const lpt_item_t *)b;
  if (ib->weight > ia->weight) return 1;
  if (ib->weight < ia->weight) return -1;
  return (ia->idx > ib->idx) ? 1 : ((ia->idx < ib->idx) ? -1 : 0);
}

static void *batch_worker_fn(void *arg) {
  batch_ctx_t *bctx = (batch_ctx_t *)arg;
  worker_tm_cache_t cache;
  memset(&cache, 0, sizeof(cache));

  for (;;) {
    size_t pos = atomic_fetch_add(&bctx->next_idx, 1);
    if (pos >= bctx->count) break;
    size_t job_idx = bctx->order[pos];
    char *err = NULL;
    bvl_compile_stats_t stats = {0, 0, 0};
    bvl_status_t st = compile_ll_impl(
        bctx->session, &cache, &bctx->reqs[job_idx], &stats, &err);
    bctx->results[job_idx].status = st;
    bctx->results[job_idx].stats = stats;
    bctx->results[job_idx].error_message = err;
  }

  worker_cache_dispose(bctx->session, &cache);
  return NULL;
}

bvl_status_t bvl_compile_batch_parallel(
    bvl_session_t *session,
    const bvl_compile_request_t *reqs,
    size_t count,
    int max_threads,
    bvl_compile_result_t *results_out) {
  if (!session || (!reqs && count > 0) || (!results_out && count > 0)) {
    return BVL_ERR_INVALID_ARG;
  }
  if (count == 0) return BVL_OK;

  for (size_t i = 0; i < count; i++) {
    memset(&results_out[i], 0, sizeof(results_out[i]));
  }

  /* LPT ordering: longest IR units scheduled first to minimize tail latency. */
  lpt_item_t *items = (lpt_item_t *)malloc(count * sizeof(lpt_item_t));
  size_t *order = (size_t *)malloc(count * sizeof(size_t));
  if (!items || !order) {
    free(items);
    free(order);
    return BVL_ERR_OOM;
  }
  for (size_t i = 0; i < count; i++) {
    items[i].idx = i;
    items[i].weight = reqs[i].ll_len;
  }
  qsort(items, count, sizeof(lpt_item_t), cmp_lpt_desc);
  for (size_t i = 0; i < count; i++) {
    order[i] = items[i].idx;
  }
  free(items);

  int nthreads = max_threads;
  if (nthreads <= 0) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    nthreads = (ncpu > 0) ? (int)ncpu : 2;
  }
  if ((size_t)nthreads > count) nthreads = (int)count;
  if (nthreads > 32) nthreads = 32;

  batch_ctx_t bctx;
  bctx.session = session;
  bctx.reqs = reqs;
  bctx.order = order;
  bctx.count = count;
  bctx.results = results_out;
  atomic_init(&bctx.next_idx, 0);

  if (nthreads == 1) {
    batch_worker_fn(&bctx);
  } else {
    pthread_t threads[32];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    /* Give each LLVM codegen worker a generous 8 MiB stack. */
    pthread_attr_setstacksize(&attr, 8 * 1024 * 1024);

    int spawned = 0;
    for (int t = 0; t < nthreads; t++) {
      if (pthread_create(&threads[t], &attr, batch_worker_fn, &bctx) == 0) {
        spawned++;
      } else {
        break;
      }
    }
    pthread_attr_destroy(&attr);

    if (spawned == 0) {
      batch_worker_fn(&bctx);
    } else {
      for (int t = 0; t < spawned; t++) {
        pthread_join(threads[t], NULL);
      }
    }
  }

  free(order);

  bvl_status_t first_err = BVL_OK;
  for (size_t i = 0; i < count; i++) {
    if (results_out[i].status != BVL_OK) {
      first_err = results_out[i].status;
      break;
    }
  }
  return first_err;
}

void bvl_compile_result_dispose(bvl_compile_result_t *res) {
  if (!res) return;
  free(res->error_message);
  res->error_message = NULL;
}

const char *bvl_status_code_str(bvl_status_t status) {
  switch (status) {
    case BVL_OK: return "ok";
    case BVL_ERR_INVALID_ARG: return "invalid_arg";
    case BVL_ERR_LIB_LOAD: return "lib_load_failed";
    case BVL_ERR_MISSING_SYMBOL: return "missing_symbol";
    case BVL_ERR_UNSUPPORTED_VERSION: return "unsupported_version";
    case BVL_ERR_PARSE: return "ir_parse_failed";
    case BVL_ERR_VERIFY: return "ir_verify_failed";
    case BVL_ERR_TARGET: return "target_error";
    case BVL_ERR_PASSES: return "passes_failed";
    case BVL_ERR_EMIT: return "emit_failed";
    case BVL_ERR_IO: return "io_error";
    case BVL_ERR_OOM: return "oom";
    default: return "unknown_error";
  }
}

void bvl_free_string(char *s) {
  free(s);
}
