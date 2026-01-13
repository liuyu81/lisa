#ifndef SIMPLE_EXEC_H
#define SIMPLE_EXEC_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "host_utils.h"
#include "npu_config.hpp"

#define MAX_LINE_LENGTH 256


int simple_exec() {

  //=====================================
  //	 Boot NPX start here
  //=====================================

  int err_cnt = 0;

  set_intvect(0 /*cluster_id*/);
  arcsync_core_rst_dessert_all(0 /*cluster id*/);
  core_run(0 /*cluster_id*/, 1);
  

  // do something and update err_cnt

  // host exit the simulator
  host_exit(err_cnt);

  // host_terminate_sim();

  return err_cnt;
}

#endif
