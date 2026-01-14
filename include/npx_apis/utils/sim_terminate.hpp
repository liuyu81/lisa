#pragma once
/*************************************************************************/
/**                                                                     **/
/** Copyright (C) 2021-2022 Synopsys, Inc.                              **/
/** All Rights Reserved.                                                **/
/**                                                                     **/
/** This Synopsys software and all associated documentation are         **/
/** proprietary to Synopsys, Inc. and may only be used pursuant to the  **/
/** terms and conditions of a written license agreement with Synopsys,  **/
/** Inc. All other use, reproduction, modification, or distribution of  **/
/** this Synopsys software or the associated documentation is strictly  **/
/** prohibited.                                                         **/
/**                                                                     **/
/*************************************************************************/
#ifndef SIM_TERMINATE
#define SIM_TERMINATE
#include <cstdint>

//set flags for TB to finish simulation
static void set_sim_finish_flag(int err, int core_id=-1) {
  volatile uint32_t * term_addr=(uint32_t*)0x3fff0000;
  *term_addr=err>0?6:7;
  if(err == 0) {
    printf("************ PASSED ************\n");
  } else {
    printf("************ FAILED ************\n");
  }
  fflush(stdout);
  asm("fence");
}

#endif
