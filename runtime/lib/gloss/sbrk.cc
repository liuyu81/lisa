/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <errno.h>
#include <unistd.h>

extern "C" {

extern const char __heap_start[];
extern const char __heap_end[];

int _brk(void *addr);
void *_sbrk(intptr_t incr);
}

// Add 4 to prevent address 0 form being recognized as NULL.
static char *__brk_addr = (char *)(__heap_start + 4);

int _brk(void *addr) {
  const char *const bptr = static_cast<const char *>(addr);
  if (bptr > __heap_end || bptr < __heap_start) {
    errno = ENOMEM;
    return -1;
  }

  __brk_addr = static_cast<char *>(addr);
  return 0;
}

void *_sbrk(intptr_t incr) {
  char *const old_brk = __brk_addr;
  char *const new_brk = __brk_addr + incr;
  if (new_brk > __heap_end || new_brk < __heap_start) {
    errno = ENOMEM;
    return (void *)-1;
  }

  __brk_addr = new_brk;
  return old_brk;
}
