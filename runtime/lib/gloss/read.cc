/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <stddef.h>
#include <unistd.h>

extern "C" {
int _read(int fd, void *ptr, size_t count) {
  (void)fd;
  (void)ptr;
  (void)count;
  return 0;
}
}
