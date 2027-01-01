#define _POSIX_C_SOURCE 200809L

#include "beaver_llvm_lite.h"

#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/*
 * Standalone CLI and Out-of-Proc Resident Worker (`beaver-llvm-lite`).
 *
 * Worker mode (`--worker`) speaks 4-byte big-endian length-prefixed frames
 * matching Erlang Port `{:packet, 4}`:
 *   Request frame:  compact tab-free command envelope (key=value lines or JSON)
 *   Response frame: compact JSON object
 *
 * Using a clean self-contained frame codec avoids external JSON parser dependencies
 * while keeping responses 100% standard JSON for Elixir, MoonBit, and CLI callers.
 */

typedef struct {
  char *data;
  size_t len;
  size_t cap;
} strbuf_t;

static void sb_init(strbuf_t *sb) {
  sb->cap = 256;
  sb->len = 0;
  sb->data = (char *)malloc(sb->cap);
  if (sb->data) sb->data[0] = '\0';
}

static void sb_free(strbuf_t *sb) {
  free(sb->data);
  sb->data = NULL;
  sb->len = 0;
  sb->cap = 0;
}

static int sb_reserve(strbuf_t *sb, size_t extra) {
  if (sb->len + extra + 1 <= sb->cap) return 0;
  size_t ncap = sb->cap ? sb->cap * 2 : 256;
  while (ncap < sb->len + extra + 1) ncap *= 2;
  char *nd = (char *)realloc(sb->data, ncap);
  if (!nd) return -1;
  sb->data = nd;
  sb->cap = ncap;
  return 0;
}

static void sb_append_n(strbuf_t *sb, const char *s, size_t n) {
  if (sb_reserve(sb, n) != 0) return;
  memcpy(sb->data + sb->len, s, n);
  sb->len += n;
  sb->data[sb->len] = '\0';
}

static void sb_append(strbuf_t *sb, const char *s) {
  if (s) sb_append_n(sb, s, strlen(s));
}

static void sb_append_u64(strbuf_t *sb, uint64_t v) {
  char tmp[32];
  int n = snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)v);
  if (n > 0) sb_append_n(sb, tmp, (size_t)n);
}

static void sb_append_json_str(strbuf_t *sb, const char *s) {
  sb_append_n(sb, "\"", 1);
  if (s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
      unsigned char c = *p;
      if (c == '"') sb_append_n(sb, "\\\"", 2);
      else if (c == '\\') sb_append_n(sb, "\\\\", 2);
      else if (c == '\n') sb_append_n(sb, "\\n", 2);
      else if (c == '\r') sb_append_n(sb, "\\r", 2);
      else if (c == '\t') sb_append_n(sb, "\\t", 2);
      else if (c < 0x20) {
        char esc[8];
        int n = snprintf(esc, sizeof(esc), "\\u%04x", (unsigned int)c);
        sb_append_n(sb, esc, (size_t)n);
      } else {
        sb_append_n(sb, (const char *)p, 1);
      }
    }
  }
  sb_append_n(sb, "\"", 1);
}

static char *read_entire_file(const char *path, size_t *len_out, char **err_out) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    if (err_out) {
      size_t n = strlen(path) + 128;
      *err_out = (char *)malloc(n);
      if (*err_out) snprintf(*err_out, n, "cannot open '%s': %s", path, strerror(errno));
    }
    return NULL;
  }
  if (fseek(f, 0, SEEK_END) != 0) {
    fclose(f);
    return NULL;
  }
  long sz = ftell(f);
  if (sz < 0) {
    fclose(f);
    return NULL;
  }
  rewind(f);
  char *buf = (char *)malloc((size_t)sz + 1);
  if (!buf) {
    fclose(f);
    return NULL;
  }
  size_t got = (sz > 0) ? fread(buf, 1, (size_t)sz, f) : 0;
  fclose(f);
  buf[got] = '\0';
  if (len_out) *len_out = got;
  return buf;
}

static int read_exact(int fd, void *buf, size_t n) {
  unsigned char *p = (unsigned char *)buf;
  size_t left = n;
  while (left > 0) {
    ssize_t r = read(fd, p, left);
    if (r == 0) return 0; /* clean EOF */
    if (r < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    p += (size_t)r;
    left -= (size_t)r;
  }
  return 1;
}

static int write_exact(int fd, const void *buf, size_t n) {
  const unsigned char *p = (const unsigned char *)buf;
  size_t left = n;
  while (left > 0) {
    ssize_t w = write(fd, p, left);
    if (w < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    p += (size_t)w;
    left -= (size_t)w;
  }
  return 0;
}

static int write_frame(int fd, const char *data, size_t len) {
  uint8_t hdr[4];
  hdr[0] = (uint8_t)((len >> 24) & 0xff);
  hdr[1] = (uint8_t)((len >> 16) & 0xff);
  hdr[2] = (uint8_t)((len >> 8) & 0xff);
  hdr[3] = (uint8_t)(len & 0xff);
  if (write_exact(fd, hdr, 4) != 0) return -1;
  if (len > 0 && write_exact(fd, data, len) != 0) return -1;
  return 0;
}

/*
 * Binary worker protocol (v1):
 * Every length-prefixed request frame consists of:
 *   - uint8  op_code:
 *       1 = ping
 *       2 = info
 *       3 = verify    (payload: u32 ll_len, ll_bytes)
 *       4 = compile   (payload: u8 opt_level, u8 pic, u8 format,
 *                      str out_path, str triple, str cpu, str features, str pass_pipeline,
 *                      u32 ll_len, ll_bytes)
 *       5 = compile_batch (payload: u16 max_threads, u32 job_count, repeated compile payload)
 *       9 = _fault    (only when BEAVER_WORKER_ALLOW_FAULT_INJECTION=1; payload: u8 mode: 1=abort, 2=hang)
 *   - string fields are u32 len + bytes (NOT NUL-terminated on wire)
 * Response frame is always UTF-8 JSON object:
 *   {"ok":true, ...} or {"ok":false,"code":"...","stage":"llvm_lite","message":"..."}
 */

typedef struct {
  const uint8_t *buf;
  size_t len;
  size_t pos;
} reader_t;

static int rd_u8(reader_t *r, uint8_t *out) {
  if (r->pos + 1 > r->len) return -1;
  *out = r->buf[r->pos++];
  return 0;
}

static int rd_u16(reader_t *r, uint16_t *out) {
  if (r->pos + 2 > r->len) return -1;
  *out = (uint16_t)(((uint16_t)r->buf[r->pos] << 8) | (uint16_t)r->buf[r->pos + 1]);
  r->pos += 2;
  return 0;
}

static int rd_u32(reader_t *r, uint32_t *out) {
  if (r->pos + 4 > r->len) return -1;
  *out = ((uint32_t)r->buf[r->pos] << 24) |
         ((uint32_t)r->buf[r->pos + 1] << 16) |
         ((uint32_t)r->buf[r->pos + 2] << 8) |
         (uint32_t)r->buf[r->pos + 3];
  r->pos += 4;
  return 0;
}

static int rd_cstr(reader_t *r, char **out, size_t *len_out) {
  uint32_t n = 0;
  if (rd_u32(r, &n) != 0) return -1;
  if (r->pos + (size_t)n > r->len) return -1;
  char *s = (char *)malloc((size_t)n + 1);
  if (!s) return -1;
  if (n > 0) memcpy(s, r->buf + r->pos, (size_t)n);
  s[n] = '\0';
  r->pos += (size_t)n;
  *out = s;
  if (len_out) *len_out = (size_t)n;
  return 0;
}

static int rd_bytes_view(reader_t *r, const char **ptr_out, size_t *len_out) {
  uint32_t n = 0;
  if (rd_u32(r, &n) != 0) return -1;
  if (r->pos + (size_t)n > r->len) return -1;
  *ptr_out = (const char *)(r->buf + r->pos);
  *len_out = (size_t)n;
  r->pos += (size_t)n;
  return 0;
}

static void json_error(strbuf_t *out, const char *code, const char *msg) {
  sb_append(out, "{\"ok\":false,\"code\":");
  sb_append_json_str(out, code ? code : "unknown_error");
  sb_append(out, ",\"stage\":\"llvm_lite\",\"message\":");
  sb_append_json_str(out, msg ? msg : "unknown error");
  sb_append(out, "}");
}

static void json_target_info(strbuf_t *out, const bvl_target_info_t *info) {
  sb_append(out, "{\"ok\":true,\"triple\":");
  sb_append_json_str(out, info->triple);
  sb_append(out, ",\"cpu\":");
  sb_append_json_str(out, info->cpu);
  sb_append(out, ",\"features\":");
  sb_append_json_str(out, info->features);
  sb_append(out, ",\"lib_path\":");
  sb_append_json_str(out, info->lib_path);
  sb_append(out, ",\"llvm_major\":");
  sb_append_u64(out, info->llvm_major);
  sb_append(out, ",\"llvm_minor\":");
  sb_append_u64(out, info->llvm_minor);
  sb_append(out, ",\"llvm_patch\":");
  sb_append_u64(out, info->llvm_patch);
  sb_append(out, "}");
}

static int ensure_worker_session(
    bvl_session_t **sess,
    const char *lib_path,
    bvl_status_t *init_status,
    char **init_err) {
  if (*sess) return 0;
  if (*init_status != BVL_OK) return -1;
  *init_status = bvl_session_open(lib_path, sess, init_err);
  return (*init_status == BVL_OK) ? 0 : -1;
}

typedef struct {
  char *out_path;
  char *triple;
  char *cpu;
  char *features;
  char *pass_pipeline;
  bvl_compile_request_t req;
} owned_compile_req_t;

static void free_owned_req(owned_compile_req_t *o) {
  free(o->out_path);
  free(o->triple);
  free(o->cpu);
  free(o->features);
  free(o->pass_pipeline);
  memset(o, 0, sizeof(*o));
}

static int decode_compile_req(reader_t *r, owned_compile_req_t *o) {
  memset(o, 0, sizeof(*o));
  uint8_t opt_level = 0, pic = 1, fmt = 0;
  if (rd_u8(r, &opt_level) != 0 || rd_u8(r, &pic) != 0 || rd_u8(r, &fmt) != 0) return -1;
  if (rd_cstr(r, &o->out_path, NULL) != 0) goto fail;
  if (rd_cstr(r, &o->triple, NULL) != 0) goto fail;
  if (rd_cstr(r, &o->cpu, NULL) != 0) goto fail;
  if (rd_cstr(r, &o->features, NULL) != 0) goto fail;
  if (rd_cstr(r, &o->pass_pipeline, NULL) != 0) goto fail;
  if (rd_bytes_view(r, &o->req.ll_data, &o->req.ll_len) != 0) goto fail;
  o->req.out_path = o->out_path;
  o->req.triple = o->triple;
  o->req.cpu = o->cpu;
  o->req.features = o->features;
  o->req.pass_pipeline = o->pass_pipeline;
  o->req.opt_level = (int)opt_level;
  o->req.pic = (int)pic;
  o->req.format = (fmt == 1) ? BVL_FORMAT_ASSEMBLY : BVL_FORMAT_OBJECT;
  return 0;
fail:
  free_owned_req(o);
  return -1;
}

static int run_worker(const char *lib_path) {
  bvl_session_t *sess = NULL;
  bvl_status_t init_status = BVL_OK;
  char *init_err = NULL;

  for (;;) {
    uint8_t hdr[4];
    int got = read_exact(STDIN_FILENO, hdr, 4);
    if (got == 0) break; /* clean EOF */
    if (got < 0) {
      bvl_session_close(sess);
      free(init_err);
      return 1;
    }
    uint32_t flen = ((uint32_t)hdr[0] << 24) |
                    ((uint32_t)hdr[1] << 16) |
                    ((uint32_t)hdr[2] << 8) |
                    (uint32_t)hdr[3];
    if (flen == 0 || flen > 256U * 1024U * 1024U) {
      strbuf_t errbuf;
      sb_init(&errbuf);
      json_error(&errbuf, "invalid_frame", "frame length out of bounds");
      write_frame(STDOUT_FILENO, errbuf.data, errbuf.len);
      sb_free(&errbuf);
      break;
    }

    uint8_t *frame = (uint8_t *)malloc(flen);
    if (!frame) return 2;
    if (read_exact(STDIN_FILENO, frame, flen) <= 0) {
      free(frame);
      break;
    }

    reader_t rd = {frame, flen, 0};
    strbuf_t resp;
    sb_init(&resp);

    uint8_t op = 0;
    if (rd_u8(&rd, &op) != 0) {
      json_error(&resp, "invalid_frame", "missing opcode");
    } else if (op == 1) {
      sb_append(&resp, "{\"ok\":true,\"pong\":true}");
    } else if (op == 9) {
      const char *allow = getenv("BEAVER_WORKER_ALLOW_FAULT_INJECTION");
      uint8_t mode = 0;
      if (!allow || strcmp(allow, "1") != 0) {
        json_error(&resp, "forbidden", "fault injection is disabled");
      } else if (rd_u8(&rd, &mode) != 0) {
        json_error(&resp, "invalid_frame", "missing fault mode");
      } else if (mode == 1) {
        free(frame);
        sb_free(&resp);
        abort();
      } else if (mode == 2) {
        for (;;) {
          sleep(60);
        }
      } else {
        json_error(&resp, "invalid_arg", "unknown fault mode");
      }
    } else if (ensure_worker_session(&sess, lib_path, &init_status, &init_err) != 0) {
      json_error(&resp, bvl_status_code_str(init_status),
                 init_err ? init_err : "failed to initialize libLLVM");
    } else if (op == 2) {
      bvl_target_info_t info;
      char *err = NULL;
      bvl_status_t st = bvl_host_target(sess, &info, &err);
      if (st == BVL_OK) {
        json_target_info(&resp, &info);
        bvl_target_info_dispose(&info);
      } else {
        json_error(&resp, bvl_status_code_str(st), err);
        bvl_free_string(err);
      }
    } else if (op == 3) {
      const char *ll_data = NULL;
      size_t ll_len = 0;
      if (rd_bytes_view(&rd, &ll_data, &ll_len) != 0) {
        json_error(&resp, "invalid_frame", "malformed verify payload");
      } else {
        char *err = NULL;
        bvl_status_t st = bvl_verify_ll(sess, ll_data, ll_len, &err);
        if (st == BVL_OK) {
          sb_append(&resp, "{\"ok\":true}");
        } else {
          json_error(&resp, bvl_status_code_str(st), err);
          bvl_free_string(err);
        }
      }
    } else if (op == 4) {
      owned_compile_req_t oreq;
      if (decode_compile_req(&rd, &oreq) != 0) {
        json_error(&resp, "invalid_frame", "malformed compile payload");
      } else {
        bvl_compile_stats_t stats = {0, 0, 0};
        char *err = NULL;
        bvl_status_t st = bvl_compile_ll_to_file(sess, &oreq.req, &stats, &err);
        if (st == BVL_OK) {
          sb_append(&resp, "{\"ok\":true,\"out_path\":");
          sb_append_json_str(&resp, oreq.out_path);
          sb_append(&resp, ",\"parse_ns\":");
          sb_append_u64(&resp, stats.parse_ns);
          sb_append(&resp, ",\"opt_ns\":");
          sb_append_u64(&resp, stats.opt_ns);
          sb_append(&resp, ",\"codegen_ns\":");
          sb_append_u64(&resp, stats.codegen_ns);
          sb_append(&resp, "}");
        } else {
          json_error(&resp, bvl_status_code_str(st), err);
          bvl_free_string(err);
        }
        free_owned_req(&oreq);
      }
    } else if (op == 5) {
      uint16_t max_threads = 0;
      uint32_t count = 0;
      if (rd_u16(&rd, &max_threads) != 0 || rd_u32(&rd, &count) != 0) {
        json_error(&resp, "invalid_frame", "malformed compile_batch header");
      } else {
        owned_compile_req_t *owned =
            (owned_compile_req_t *)calloc(count ? count : 1, sizeof(owned_compile_req_t));
        bvl_compile_request_t *reqs =
            (bvl_compile_request_t *)calloc(count ? count : 1, sizeof(bvl_compile_request_t));
        bvl_compile_result_t *results =
            (bvl_compile_result_t *)calloc(count ? count : 1, sizeof(bvl_compile_result_t));
        int ok_decode = (owned && reqs && results);
        size_t decoded = 0;
        for (uint32_t i = 0; ok_decode && i < count; i++) {
          if (decode_compile_req(&rd, &owned[i]) != 0) {
            ok_decode = 0;
            break;
          }
          reqs[i] = owned[i].req;
          decoded++;
        }
        if (!ok_decode) {
          json_error(&resp, "invalid_frame", "malformed compile_batch item");
        } else {
          bvl_status_t batch_st =
              bvl_compile_batch_parallel(sess, reqs, count, (int)max_threads, results);
          if (batch_st == BVL_OK) {
            sb_append(&resp, "{\"ok\":true,\"results\":[");
            for (uint32_t i = 0; i < count; i++) {
              if (i > 0) sb_append(&resp, ",");
              sb_append(&resp, "{\"out_path\":");
              sb_append_json_str(&resp, owned[i].out_path);
              sb_append(&resp, ",\"parse_ns\":");
              sb_append_u64(&resp, results[i].stats.parse_ns);
              sb_append(&resp, ",\"opt_ns\":");
              sb_append_u64(&resp, results[i].stats.opt_ns);
              sb_append(&resp, ",\"codegen_ns\":");
              sb_append_u64(&resp, results[i].stats.codegen_ns);
              sb_append(&resp, "}");
            }
            sb_append(&resp, "]}");
          } else {
            const char *msg = "batch compile failed";
            for (uint32_t i = 0; i < count; i++) {
              if (results[i].status != BVL_OK && results[i].error_message) {
                msg = results[i].error_message;
                break;
              }
            }
            json_error(&resp, bvl_status_code_str(batch_st), msg);
          }
        }
        for (size_t i = 0; i < decoded; i++) free_owned_req(&owned[i]);
        for (uint32_t i = 0; results && i < count; i++) bvl_compile_result_dispose(&results[i]);
        free(owned);
        free(reqs);
        free(results);
      }
    } else {
      json_error(&resp, "invalid_op", "unknown worker opcode");
    }

    int wrc = write_frame(STDOUT_FILENO, resp.data, resp.len);
    sb_free(&resp);
    free(frame);
    if (wrc != 0) break;
  }

  bvl_session_close(sess);
  free(init_err);
  return 0;
}

static void print_usage(void) {
  fprintf(stderr,
          "Usage:\n"
          "  beaver-llvm-lite --worker [--lib PATH]\n"
          "  beaver-llvm-lite info [--lib PATH]\n"
          "  beaver-llvm-lite verify [--lib PATH] <input.ll>\n"
          "  beaver-llvm-lite compile [--lib PATH] [-O0|-O1|-O2|-O3] [--format object|assembly] <input.ll> <output>\n");
}

int main(int argc, char **argv) {
  if (argc < 2) {
    print_usage();
    return 2;
  }

  const char *lib_path = NULL;
  if (strcmp(argv[1], "--worker") == 0) {
    for (int i = 2; i < argc; i++) {
      if (strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
        lib_path = argv[++i];
      }
    }
    return run_worker(lib_path);
  }

  const char *cmd = argv[1];
  int opt_level = 2;
  bvl_output_format_t format = BVL_FORMAT_OBJECT;
  const char *pos[4] = {0};
  int npos = 0;

  for (int i = 2; i < argc; i++) {
    if (strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
      lib_path = argv[++i];
    } else if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
      const char *f = argv[++i];
      format = (strcmp(f, "assembly") == 0) ? BVL_FORMAT_ASSEMBLY : BVL_FORMAT_OBJECT;
    } else if (argv[i][0] == '-' && argv[i][1] == 'O' && isdigit((unsigned char)argv[i][2])) {
      opt_level = argv[i][2] - '0';
    } else if (npos < 4) {
      pos[npos++] = argv[i];
    }
  }

  bvl_session_t *sess = NULL;
  char *err = NULL;
  bvl_status_t st = bvl_session_open(lib_path, &sess, &err);
  if (st != BVL_OK) {
    strbuf_t out;
    sb_init(&out);
    json_error(&out, bvl_status_code_str(st), err);
    fprintf(stdout, "%s\n", out.data);
    sb_free(&out);
    bvl_free_string(err);
    return 1;
  }

  if (strcmp(cmd, "info") == 0) {
    bvl_target_info_t info;
    st = bvl_host_target(sess, &info, &err);
    strbuf_t out;
    sb_init(&out);
    if (st == BVL_OK) {
      json_target_info(&out, &info);
      bvl_target_info_dispose(&info);
    } else {
      json_error(&out, bvl_status_code_str(st), err);
      bvl_free_string(err);
    }
    fprintf(stdout, "%s\n", out.data);
    sb_free(&out);
    bvl_session_close(sess);
    return (st == BVL_OK) ? 0 : 1;
  }

  if (strcmp(cmd, "verify") == 0 && npos >= 1) {
    size_t len = 0;
    char *ll = read_entire_file(pos[0], &len, &err);
    strbuf_t out;
    sb_init(&out);
    if (!ll) {
      json_error(&out, "io_error", err);
      bvl_free_string(err);
      fprintf(stdout, "%s\n", out.data);
      sb_free(&out);
      bvl_session_close(sess);
      return 1;
    }
    st = bvl_verify_ll(sess, ll, len, &err);
    free(ll);
    if (st == BVL_OK) {
      sb_append(&out, "{\"ok\":true}");
    } else {
      json_error(&out, bvl_status_code_str(st), err);
      bvl_free_string(err);
    }
    fprintf(stdout, "%s\n", out.data);
    sb_free(&out);
    bvl_session_close(sess);
    return (st == BVL_OK) ? 0 : 1;
  }

  if (strcmp(cmd, "compile") == 0 && npos >= 2) {
    size_t len = 0;
    char *ll = read_entire_file(pos[0], &len, &err);
    strbuf_t out;
    sb_init(&out);
    if (!ll) {
      json_error(&out, "io_error", err);
      bvl_free_string(err);
      fprintf(stdout, "%s\n", out.data);
      sb_free(&out);
      bvl_session_close(sess);
      return 1;
    }
    bvl_compile_request_t req;
    memset(&req, 0, sizeof(req));
    req.ll_data = ll;
    req.ll_len = len;
    req.out_path = pos[1];
    req.opt_level = opt_level;
    req.pic = 1;
    req.format = format;

    bvl_compile_stats_t stats = {0, 0, 0};
    st = bvl_compile_ll_to_file(sess, &req, &stats, &err);
    free(ll);
    if (st == BVL_OK) {
      sb_append(&out, "{\"ok\":true,\"out_path\":");
      sb_append_json_str(&out, pos[1]);
      sb_append(&out, ",\"parse_ns\":");
      sb_append_u64(&out, stats.parse_ns);
      sb_append(&out, ",\"opt_ns\":");
      sb_append_u64(&out, stats.opt_ns);
      sb_append(&out, ",\"codegen_ns\":");
      sb_append_u64(&out, stats.codegen_ns);
      sb_append(&out, "}");
    } else {
      json_error(&out, bvl_status_code_str(st), err);
      bvl_free_string(err);
    }
    fprintf(stdout, "%s\n", out.data);
    sb_free(&out);
    bvl_session_close(sess);
    return (st == BVL_OK) ? 0 : 1;
  }

  print_usage();
  bvl_session_close(sess);
  return 2;
}
