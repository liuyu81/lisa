/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <sys/stat.h>

extern "C" {
int _fstat(int /*fd*/, struct stat * /*st*/) { return 0; }
}
