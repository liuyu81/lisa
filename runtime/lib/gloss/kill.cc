/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <sys/types.h>
// #include <signal.h>

extern "C" {
int _kill(pid_t pid, int sig) {
  (void)pid;
  (void)sig;

  return 0;
}
}
