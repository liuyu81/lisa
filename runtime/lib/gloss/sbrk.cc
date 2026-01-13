/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <unistd.h>

extern "C" {
int _brk(void *addr) {
  (void)addr;
  return 0;
}

char *_sbrk(intptr_t incr) {
  (void)incr;
  return NULL;
}
}
