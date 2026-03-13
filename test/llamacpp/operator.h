#ifndef _OPERATOR_H
#define _OPERATOR_H

#include "serialize.h"

void npu_add_f32(NpuRpcData* rpc_request);
void npu_glu_swiglu_f32(NpuRpcData* rpc_request);

#define VM_MAX_LEN 0x80000
#endif