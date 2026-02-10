#ifndef _LLAMACPP_H
#define _LLAMACPP_H

#define CONFIG_LLAMA_RX_ADDRESS (0x10000000UL)
#define CONFIG_LLAMA_TX_ADDRESS (0x10080000UL)

using NpuFunc = void (*)(NpuRpcData *);

struct NpuFuncEntry {
    char func_name[MAX_FUNC_NAME_LEN];
    NpuFunc     func_ptr;
};

void rpc_tx_complete(void);
void rpc_data_send(uint16_t* data, char* func, uint32_t n);
#endif