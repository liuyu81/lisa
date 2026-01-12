/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <unistd.h>

extern "C" {
off_t _lseek(int /*fd*/, off_t /*ptr*/, int /* dir */) { return 0; }
}
