#include "lisa.h"
#include "npx_apis/utils/npu_mem_map_define.hpp"
#include "npx_apis/utils/npu_mem_utils.hpp"

static int8_t matmul_1_inputs[] = {
    #include "ref/viImg.mhex"
};

int8_t matmul_1_weights[] = {
    #include "rtl/vCBA.mhex"
};

int32_t matmul_1_acc_ok[] = { 
    #include "ref/cAcc.ok"
};


int main() {
    printf("enable PLIC\n");
    enable_plic();
    vm_am_mem_init((uint32_t *)L1_PERI_SFTY_MMIO_BASE);

    uint64_t left_mat_vm_addr = vm_base;
    uint64_t right_mat_vm_addr = vm_base + 0x4000;
    uint64_t pad_vm_addr = vm_base + 0x8000;
    uint64_t output_am_addr = am_base;
    aoffset_t M = 1, K = 32, N = 64;
    matmul(M, K, N, left_mat_vm_addr, right_mat_vm_addr, pad_vm_addr, output_am_addr);

    return 0;
}