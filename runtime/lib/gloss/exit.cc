/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include "config.h"

extern "C" {
void _exit(int status);
}

void _exit(int status) {
  (void)status;
#if CONFIG_PLATFORM_FPGA
  PRINT_RING->done = 1;
  __asm__ volatile("fence rw, rw" ::: "memory");
#endif
  while (1)
    __asm__ volatile("wfi");
}
