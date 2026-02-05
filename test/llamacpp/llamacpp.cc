/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <stdio.h>
#include "serialize.h"

#define CONFIG_LLAMA_RX_ADDRESS (0x10000000UL)
#define CONFIG_LLAMA_TX_ADDRESS (0x10080000UL)

using NpuFunc = void (*)(NpuRpcData *);

struct NpuFuncEntry {
    char func_name[MAX_FUNC_NAME_LEN];
    NpuFunc     func_ptr;
};

void rpc_tx_complete(void) {
  //printf("rpc tx data sent completely\n");
}

void rpc_data_send(float* data, char* func, uint32_t n) {
  NpuRpcData send_msg;
  memset(&send_msg, 0, sizeof(send_msg));
  strncpy(send_msg.func_name, func, MAX_FUNC_NAME_LEN); 
  send_msg.arr_count = 1;

  send_msg.arr_lens = (uint32_t *)malloc(send_msg.arr_count * sizeof(uint32_t));
  send_msg.data_arrays = (float **)malloc(send_msg.arr_count * sizeof(float *));
  if (send_msg.arr_lens == NULL || send_msg.data_arrays == NULL) {
      printf("%s: Malloc failed for send message\n", __func__);
      free(data);
      return;
  }

  send_msg.arr_lens[0] = n;
  send_msg.data_arrays[0] = (float *)malloc(n * sizeof(float));
  memcpy(send_msg.data_arrays[0], data, n * sizeof(float));

  uint8_t *send_buf = NULL;
  int send_len = serialize(&send_msg, &send_buf);
  if (send_len < 0) {
      printf("%s: Serialization failed\n", __func__);
      free_float_array_msg(&send_msg);
      free(data);
      return;
  }

  //printf("%s: Serialization len: %d\n", __func__, send_len);
  memcpy((void *)CONFIG_LLAMA_TX_ADDRESS, &send_len, sizeof(int));
  memcpy((void *)(CONFIG_LLAMA_TX_ADDRESS + sizeof(int)), (void *)send_buf, send_len);
  
  free(send_buf);
  free_float_array_msg(&send_msg);
  free(data);
  rpc_tx_complete();
}

void npu_add_f32(NpuRpcData* rpc_request) {
  //printf("%s\n", __func__);
    
  if(rpc_request->arr_count != 2) {
    printf("%s: parameter count invalid\n", __func__);
    return;
  }

  uint32_t n = rpc_request->arr_lens[0];
  if(n != rpc_request->arr_lens[1]) {
    printf("%s: float array size not same\n", __func__);
    return;
  }

  float* out = (float *)malloc(n * sizeof(float));
  if(NULL == out) {
    printf("%s: float array malloc fail\n", __func__);
    return;
  }

  for(uint32_t i = 0; i < n; i++){
    float a = rpc_request->data_arrays[0][i];
    float b = rpc_request->data_arrays[1][i];
    out[i] = a + b;
    //printf("%s: out:%f, a:%f, b:%f\n", __func__, out[i], a, b);
  }

  rpc_data_send(out, rpc_request->func_name, n);
}

struct NpuFuncEntry npu_entry[] = {
  {"npu_add_f32", npu_add_f32},
};

void rpc_data_load(void) {
  //printf("llama CPP rpc data load\n");
  NpuRpcData recv_msg;

  if (deserialize((uint8_t *)CONFIG_LLAMA_RX_ADDRESS, &recv_msg) != 0) {
      printf("Deserialization failed for client\n");
      return;
  }

  //printf("Deserialization success\n");

  for(unsigned int i = 0; i < sizeof(npu_entry)/sizeof(npu_entry[0]); i++) {
    if(strcmp(npu_entry[i].func_name, recv_msg.func_name) == 0) {
      npu_entry[i].func_ptr(&recv_msg);
    }
  }

  free_float_array_msg(&recv_msg);
}

int main() {

  printf("llama CPP npu backend start\n");

  memset((void *)CONFIG_LLAMA_RX_ADDRESS, 0x0, BUF_SIZE);

  while (true)
  {
    rpc_data_load();
    memset((void *)CONFIG_LLAMA_RX_ADDRESS, 0x0, BUF_SIZE);
  }
  
  return 0;
}
