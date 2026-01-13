/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <stddef.h>
#include <stdint.h>
#include <unistd.h>

#include "config.h"

extern "C" {
int _write(int fd, const void *buf, size_t count);
}

int _write(int fd, const void *buf, size_t count) {

  if (!(fd == STDOUT_FILENO || fd == STDERR_FILENO)) {
    return -1;
  }

  // if constexpr (CONFIG_PLATFORM_FPGA != 0) {
#if CONFIG_PLATFORM_FPGA
  static auto *TUBE =
      static_cast<unsigned char *>((void *)CONFIG_PRINT_ADDRESS);

  const auto *b8 = static_cast<const uint8_t *>(buf);
  for (auto i = 0U; i < count; ++i) {
    *TUBE++ = *b8++;
  }
#else
#error "Not implemented yet!"
#endif

  return 0;
}
