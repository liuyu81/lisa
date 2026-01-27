#include "lisa.h"
// #include "npx_apis/utils/hlapi_dumper.hpp"


int main() {
    printf("enable PLIC\n");
    enable_plic();
    // vm_am_mem_init((uint32_t *)L1_PERI_SFTY_MMIO_BASE);

    uint64_t left_mat_vm_addr = vm_base;
    uint64_t left_mat_size = 0x20;
    uint64_t right_mat_vm_addr = vm_base + 0x20;
    uint64_t right_mat_size = 0x800;
    uint64_t pad_vm_addr = vm_base + 0x8000;
    uint64_t output_am_addr = am_base;
    uint64_t output_size = 0x1000;
    aoffset_t M = 1, K = 32, N = 64;
    
    // left mat
    buffer_t<ixpix_t> left_buffer((ixpix_t *)left_mat_vm_addr, left_mat_size);
    tensor_t<ixpix_t, 5, buffer_t> left(left_buffer, {2, 1, 1, 1, 1}); // [ci][grp][W][H][D]

    // right mat
    buffer_t<coef_t > right_buffer((coef_t *)right_mat_vm_addr, right_mat_size);

    // output mat
    buffer_t<ixacc_t> output_buffer((ixacc_t *)output_am_addr, output_size / sizeof(ixacc_t));
    tensor_t<ixacc_t, 6, buffer_t> output(output_buffer, {VSIZE, 1, 1, 1, 1, 4}); // [VSIZE][onn/msb/lsb][H][W/VSIZE][D][co]
    
    gemm(left, right_buffer, output);

    void *output_xm_addr = (void *)(xm_base);
    serialize_gemm_output_tensor_to_memory(output, output_xm_addr);

    return 0;
}