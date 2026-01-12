/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <stddef.h>
#include <stdint.h>

extern "C" {
int _write(int fd, const void *buf, size_t count) {
  (void)fd;
  (void)buf;
  (void)count;

#if 0
  auto *TUBE = static_cast<unsigned char *>((void *)(0x1000)/*TUBE_ADDRESS*/);
  const auto *b8 = static_cast<const uint8_t *>(buf);
  for (auto i = 0UL; i < count; ++i) {
    *TUBE = b8[i];
  }
#endif

  return 0;
}
}
