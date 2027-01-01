#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "moonbit.h"

static int read_exact(int fd, uint8_t *buf, size_t n) {
  size_t left = n;
  while (left > 0) {
    ssize_t r = read(fd, buf, left);
    if (r == 0) return 0;
    if (r < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    buf += (size_t)r;
    left -= (size_t)r;
  }
  return 1;
}

static int write_exact(int fd, const uint8_t *buf, size_t n) {
  size_t left = n;
  while (left > 0) {
    ssize_t w = write(fd, buf, left);
    if (w < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    buf += (size_t)w;
    left -= (size_t)w;
  }
  return 0;
}

MOONBIT_FFI_EXPORT moonbit_bytes_t bvr_stdio_read_frame(void) {
  uint8_t hdr[4];
  int rc = read_exact(STDIN_FILENO, hdr, 4);
  if (rc <= 0) {
    return moonbit_make_bytes(0, 0);
  }
  uint32_t len = ((uint32_t)hdr[0] << 24) |
                 ((uint32_t)hdr[1] << 16) |
                 ((uint32_t)hdr[2] << 8) |
                 (uint32_t)hdr[3];
  if (len == 0 || len > 128U * 1024U * 1024U) {
    return moonbit_make_bytes(0, 0);
  }
  moonbit_bytes_t out = moonbit_make_bytes((int32_t)len, 0);
  if (read_exact(STDIN_FILENO, out, (size_t)len) <= 0) {
    return moonbit_make_bytes(0, 0);
  }
  return out;
}

MOONBIT_FFI_EXPORT int32_t bvr_stdio_write_frame(moonbit_bytes_t data) {
  int32_t len = Moonbit_array_length(data);
  uint8_t hdr[4];
  hdr[0] = (uint8_t)((len >> 24) & 0xff);
  hdr[1] = (uint8_t)((len >> 16) & 0xff);
  hdr[2] = (uint8_t)((len >> 8) & 0xff);
  hdr[3] = (uint8_t)(len & 0xff);
  if (write_exact(STDOUT_FILENO, hdr, 4) != 0) return -1;
  if (len > 0 && write_exact(STDOUT_FILENO, data, (size_t)len) != 0) return -1;
  return 0;
}

MOONBIT_FFI_EXPORT int32_t bvr_stdio_write_raw(moonbit_bytes_t data) {
  int32_t len = Moonbit_array_length(data);
  if (len > 0 && write_exact(STDOUT_FILENO, data, (size_t)len) != 0) return -1;
  return 0;
}
