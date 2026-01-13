/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#ifndef LISA_RUNTIME__CONFIG__H
#define LISA_RUNTIME__CONFIG__H

#include "codegen/build_options.h"

#if CONFIG_PLATFORM_FPGA
#define CONFIG_PRINT_ADDRESS (0x30000000UL)
#endif

#endif
