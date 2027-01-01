#define _POSIX_C_SOURCE 200809L

#include "beaver_llvm_lite.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static const char *kSampleLL =
    "define i64 @beaver_lite_add(i64 %a, i64 %b) {\n"
    "entry:\n"
    "  %sum = add i64 %a, %b\n"
    "  ret i64 %sum\n"
    "}\n";

static const char *kBrokenLL =
    "define i64 @broken(i64 %a) {\n"
    "entry:\n"
    "  ret i32 %a\n"
    "}\n";

int main(void) {
  /* 1. Fail-fast negative test: nonexistent explicit lib path must fail cleanly. */
  {
    bvl_session_t *bad = NULL;
    char *err = NULL;
    bvl_status_t st = bvl_session_open("/nonexistent/beaver/libLLVM.so", &bad, &err);
    assert(st == BVL_ERR_LIB_LOAD);
    assert(bad == NULL);
    assert(err != NULL && strstr(err, "nonexistent") != NULL);
    bvl_free_string(err);
  }

  /* 2. Fail-fast negative test: corrupt BEAVER_LLVM_LIB must never silently fall back. */
  {
    char tmpl[] = "/tmp/beaver_corrupt_llvm_XXXXXX";
    int fd = mkstemp(tmpl);
    assert(fd >= 0);
    const char *junk = "not an ELF shared library\n";
    ssize_t w = write(fd, junk, strlen(junk));
    assert(w > 0);
    close(fd);

    setenv("BEAVER_LLVM_LIB", tmpl, 1);
    bvl_session_t *bad = NULL;
    char *err = NULL;
    bvl_status_t st = bvl_session_open(NULL, &bad, &err);
    unsetenv("BEAVER_LLVM_LIB");
    unlink(tmpl);

    assert(st == BVL_ERR_LIB_LOAD);
    assert(bad == NULL);
    assert(err != NULL && strstr(err, "BEAVER_LLVM_LIB") != NULL);
    bvl_free_string(err);
  }

  /* 3. Open default system libLLVM (18..24) and verify target info. */
  bvl_session_t *sess = NULL;
  char *err = NULL;
  bvl_status_t st = bvl_session_open(NULL, &sess, &err);
  if (st != BVL_OK) {
    fprintf(stderr, "Failed to open system libLLVM: %s (%s)\n",
            bvl_status_code_str(st), err ? err : "");
    bvl_free_string(err);
    return 1;
  }

  bvl_target_info_t info;
  st = bvl_host_target(sess, &info, &err);
  assert(st == BVL_OK);
  assert(info.triple && strlen(info.triple) > 0);
  printf("Opened libLLVM %u.%u.%u (%s) target=%s cpu=%s\n",
         info.llvm_major, info.llvm_minor, info.llvm_patch,
         info.lib_path, info.triple, info.cpu);
  bvl_target_info_dispose(&info);

  /* 4. Verify valid and invalid LLVM IR. */
  st = bvl_verify_ll(sess, kSampleLL, strlen(kSampleLL), &err);
  assert(st == BVL_OK);

  st = bvl_verify_ll(sess, kBrokenLL, strlen(kBrokenLL), &err);
  assert(st == BVL_ERR_PARSE || st == BVL_ERR_VERIFY);
  assert(err != NULL);
  bvl_free_string(err);

  /* 5. Compile single object and parallel batch of 8 units. */
  char dir_tmpl[] = "/tmp/beaver_llvm_lite_test_XXXXXX";
  char *dir = mkdtemp(dir_tmpl);
  assert(dir != NULL);

  bvl_compile_request_t batch[8];
  bvl_compile_result_t results[8];
  char paths[8][256];
  char sources[8][256];
  for (int i = 0; i < 8; i++) {
    snprintf(paths[i], sizeof(paths[i]), "%s/unit_%d.o", dir, i);
    snprintf(sources[i], sizeof(sources[i]),
             "define i64 @beaver_unit_%d(i64 %%x) {\n"
             "  %%r = add i64 %%x, %d\n"
             "  ret i64 %%r\n"
             "}\n",
             i, i + 1);
    memset(&batch[i], 0, sizeof(batch[i]));
    batch[i].ll_data = sources[i];
    batch[i].ll_len = strlen(sources[i]);
    batch[i].out_path = paths[i];
    batch[i].opt_level = 2;
    batch[i].pic = 1;
    batch[i].format = BVL_FORMAT_OBJECT;
  }

  st = bvl_compile_batch_parallel(sess, batch, 8, 4, results);
  assert(st == BVL_OK);
  for (int i = 0; i < 8; i++) {
    assert(results[i].status == BVL_OK);
    struct stat sb;
    assert(stat(paths[i], &sb) == 0 && sb.st_size > 64);
    bvl_compile_result_dispose(&results[i]);
    unlink(paths[i]);
  }
  rmdir(dir);

  bvl_session_close(sess);
  printf("beaver-llvm-lite C unit tests PASSED.\n");
  return 0;
}
