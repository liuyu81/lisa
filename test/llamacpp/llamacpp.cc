/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <stdio.h>
#include "json.hpp"

using json = nlohmann::json;
#define BUFFER_SIZE 1024

using NpuFunc = void (*)(const json&);

struct NpuFuncEntry {
    std::string func_name;
    NpuFunc     func_ptr;
};

char rpc_rx_data[BUFFER_SIZE];
char rpc_tx_data[BUFFER_SIZE];

void rpc_tx_complete(void) {
  printf("rpc tx data sent completely\n");
}

void rpc_data_send(const json& payload) {
  json response;
  response["type"] = "data";
  response["payload"] = payload;

  std::string json_str = response.dump();
  if (json_str.length() >= BUFFER_SIZE) {
    printf("rpc tx data overflow\n");
    return;
  }

  memset(rpc_tx_data, 0, BUFFER_SIZE);
  json_str.copy(rpc_tx_data, json_str.length(), 0);
  rpc_tx_data[json_str.length()] = '\0';
  rpc_tx_complete();
}

void rpc_err_send(const std::string& cause) {
  json response;
  response["type"] = "error";
  response["payload"] = cause;

  std::string json_str = response.dump();
  if (json_str.length() >= BUFFER_SIZE) {
    printf("rpc tx data overflow\n");
    return;
  }

  memset(rpc_tx_data, 0, BUFFER_SIZE);
  json_str.copy(rpc_tx_data, json_str.length(), 0);
  rpc_tx_data[json_str.length()] = '\0';
  rpc_tx_complete();
}

void npu_add_f32(const json& rpc_request) {
  unsigned int n = rpc_request["args_n"];
  json args_a_json = rpc_request["args_a"];
  json args_b_json = rpc_request["args_b"];

  std::vector<float> a_array = args_a_json.get<std::vector<float>>();
  std::vector<float> b_array = args_b_json.get<std::vector<float>>();
  json out_array;

  if (a_array.size() != n || b_array.size() != n) {
    rpc_err_send("size mismatch");
    return;
  }

  for (unsigned int i = 0; i < n; ++i) {
      out_array.push_back(a_array[i] + b_array[i]);
  }

  rpc_data_send(out_array);
}

std::map<std::string, NpuFunc> init_npu_func_map() {
    NpuFuncEntry func_list[] = {
        {"npu_add_f32", npu_add_f32},
    };

    std::map<std::string, NpuFunc> func_map;
    int list_size = sizeof(func_list) / sizeof(func_list[0]);
    for (int i = 0; i < list_size; ++i) {
        func_map[func_list[i].func_name] = func_list[i].func_ptr;
    }

    return func_map;
}

const std::map<std::string, NpuFunc> npu_func_map = init_npu_func_map();

void rpc_data_load(void) {
  printf("llama CPP rpc data load\n");

  if(rpc_rx_data[0] == '\0') {
    printf("llama CPP rpc data empty\n");
    return;
  }

  json rpc_request = json::parse(rpc_rx_data);
  std::string func_name = rpc_request["func"];

  auto it = npu_func_map.find(func_name);
  if (it != npu_func_map.end()) {
    it->second(rpc_request);
  } else {
    rpc_err_send("func not support");
  }
}

int main() {

  printf("llama CPP npu backend start\n");

  memset((void *)rpc_rx_data, 0x0, BUFFER_SIZE);

  while (true)
  {
    rpc_data_load();
    memset((void *)rpc_rx_data, 0x0, BUFFER_SIZE);
  }
  
  return 0;
}
