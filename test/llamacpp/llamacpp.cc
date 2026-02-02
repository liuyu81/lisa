/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include <stdio.h>
#include "json.hpp"

#define CONFIG_LLAMA_RX_ADDRESS (0x10000000UL)
#define CONFIG_LLAMA_TX_ADDRESS (0x10020000UL)

using json = nlohmann::json;
#define BUFFER_SIZE 1024

using NpuFunc = void (*)(const json&);

struct NpuFuncEntry {
    std::string func_name;
    NpuFunc     func_ptr;
};

std::string float_to_hex_str(float f) {
    uint8_t* bytes = reinterpret_cast<uint8_t*>(&f);
    std::stringstream ss;
    for (int i = 0; i < 4; ++i) {
        ss << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(bytes[i]);
    }
    return ss.str();
}

float hex_str_to_float(const std::string& hex_str) {
    assert(hex_str.length() == 8 && "Invalid hex string length for float!");

    uint8_t bytes[4] = {0};
    for (int i = 0; i < 4; ++i) {
        std::string byte_str = hex_str.substr(i * 2, 2);
        bytes[i] = static_cast<uint8_t>(std::stoul(byte_str, nullptr, 16));
    }
    
    return *reinterpret_cast<float*>(bytes);
}

void rpc_tx_complete(void) {
  printf("rpc tx data sent completely\n");
}

void rpc_data_send(const json& data) {
  std::string json_str = data.dump();
  if (json_str.length() >= BUFFER_SIZE) {
    printf("rpc tx data overflow\n");
    return;
  }

  memset((void *)CONFIG_LLAMA_TX_ADDRESS, 0, BUFFER_SIZE);
  char* target_mem = reinterpret_cast<char*>(CONFIG_LLAMA_TX_ADDRESS);
  json_str.copy(target_mem, json_str.length(), 0);
  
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

  /* memset(rpc_tx_data, 0, BUFFER_SIZE);
  json_str.copy(rpc_tx_data, json_str.length(), 0);
  rpc_tx_data[json_str.length()] = '\0'; */
  rpc_tx_complete();
}

void npu_add_f32(const json& rpc_request) {
  printf("npu_add_f32\n");
  unsigned int n = rpc_request["args_n"];
  const json& a_hex_array = rpc_request["args_a"];
  const json& b_hex_array = rpc_request["args_b"];

  json out_array;

  if (a_hex_array.size() != n || b_hex_array.size() != n) {
    printf("npu_add_f32 size mismatch\n");
    //rpc_err_send("size mismatch");
    return;
  }

  for (unsigned int i = 0; i < n; ++i) {
    std::string a_hex_str = a_hex_array[i].get<std::string>();
    std::string b_hex_str = b_hex_array[i].get<std::string>();
    float a = hex_str_to_float(a_hex_str);
    float b = hex_str_to_float(b_hex_str);
    printf("npu_add_f32, a: %f, b:%f\n", a, b);
    out_array.push_back(float_to_hex_str(a + b));
  }

  rpc_data_send(out_array);
}

struct NpuFuncEntry npu_entry[] = {
  {"npu_add_f32", npu_add_f32},
};

void rpc_data_load(void) {
  printf("llama CPP rpc data load\n");

  auto *rpc_rx_data =
      static_cast<unsigned char *>((void *)CONFIG_LLAMA_RX_ADDRESS);

  if(rpc_rx_data[0] == '\0') {
    printf("llama CPP rpc data empty\n");
    return;
  }

  json rpc_request = json::parse(rpc_rx_data);

  printf("rpc data: %s\n", rpc_request.dump().c_str());
  
  std::string func_name = rpc_request["func"];

  printf("func_name: %s\n", func_name.c_str());

  for(unsigned int i = 0; i < sizeof(npu_entry)/sizeof(npu_entry[0]); i++) {
    if(npu_entry[i].func_name == func_name) {
      npu_entry[i].func_ptr(rpc_request);
    }
  }
}

int main() {

  printf("llama CPP npu backend start\n");

  memset((void *)CONFIG_LLAMA_RX_ADDRESS, 0x0, BUFFER_SIZE);

  while (true)
  {
    rpc_data_load();
    memset((void *)CONFIG_LLAMA_RX_ADDRESS, 0x0, BUFFER_SIZE);
  }
  
  return 0;
}
