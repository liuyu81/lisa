/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <unistd.h>

extern "C" {
int _isatty(int fd) {
  return (fd == STDOUT_FILENO || fd == STDERR_FILENO) ? 1 : 0;
}
}
