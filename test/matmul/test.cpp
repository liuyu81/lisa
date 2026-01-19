#include "lisa.h"
// #include "npx_apis/utils/npu_mem_map_define.hpp"
// #include "npx_apis/utils/npu_mem_utils.hpp"

// static int8_t matmul_1_inputs[] = {
//     #include "ref/viImg.mhex"
// };

// int8_t matmul_1_weights[] = {
//     #include "rtl/vCBA.mhex"
// };

// int32_t matmul_1_acc_ok[] = { 
//     #include "ref/cAcc.ok"
// };


int main() {
    printf("enable PLIC\n");
    enable_plic();
    // vm_am_mem_init((uint32_t *)L1_PERI_SFTY_MMIO_BASE);

    uint64_t left_mat_vm_addr = vm_base;
    uint64_t right_mat_vm_addr = vm_base + 0x20;
    uint64_t pad_vm_addr = vm_base + 0x8000;
    uint64_t output_am_addr = am_base;
    aoffset_t M = 1, K = 32, N = 64;

    // // check left mat on vm
    // for(int i = 0; i < 32; i++){
    //     printf("%d ", *((int8_t*)(left_mat_vm_addr + i)));
    // }
    // printf("\n");

    // // check weights on vm
    // for(int i = 0; i < 0x800; i++){
    //     printf("%d ", *((int8_t*)(right_mat_vm_addr + i)));
    // }
    // printf("\n");

    // // encode weights
    // uint64_t right_mat_xm_addr = xm_base;
    // shape<3> oshp = {1, 1, 1};
    // shape<3> fshp = {1, 1, 1};
    // shape<3> sshp = {1, 1, 1};
    // shape<3> dshp = {1, 1, 1};
    // shape<3> plim = {0, 0, 0};
    // mem_alloc_t *xmalloc  = new mem_alloc_t(xm_base + 0x400, xm_size - 0x400);
    // encode_weights((coef_t *)right_mat_xm_addr, (coef_t *)right_mat_vm_addr, xmalloc, 32, 64, oshp, fshp, sshp, dshp, plim);
    matmul(M, K, N, left_mat_vm_addr, right_mat_vm_addr, pad_vm_addr, output_am_addr);

    return 0;
}