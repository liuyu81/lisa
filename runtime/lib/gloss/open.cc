/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

extern "C" {
int _open(const char *pathname, int flags, ...) {
  (void)pathname;
  (void)flags;

  return -1;
}
}
