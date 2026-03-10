#include "lisa.h"

using namespace tensor::v200;

static void volatile_write(void* dst, const void* src, size_t n) {
    volatile char* d = (volatile char*)dst;
    const char* s = (const char*)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    asm volatile("fence rw, rw" ::: "memory");
}

int main() {
    enable_plic();
    // NOTE:
    // Inputs are preloaded into VM by cfg.yaml before main() runs.
    // Do NOT call vm_am_mem_init() here, otherwise preloaded left/right
    // matrices will be cleared and matmul output becomes all zeros.

    // Must match data_gen.py mode 0 and cfg.yaml
    constexpr aoffset_t M = 48;
    constexpr aoffset_t K = 32;
    constexpr aoffset_t N = 64;

    // Input binaries are preloaded by test framework:
    // - left_mat.bin  at vm_base + 0x000, shape [M, K]
    // - right_mat.bin at vm_base + 0x600, shape [K, N]
    pix_t* vm_input = (pix_t*)vm_base;
    coef_t* vm_weight = (coef_t*)(vm_base + M * K);

    buffer_t<pix_t> in_buf(vm_input, M * K);
    tensor_t<pix_t, 2, buffer_t> t_in(in_buf, {M, K});

    buffer_t<coef_t> w_buf(vm_weight, K * N);
    tensor_t<coef_t, 2, buffer_t> t_w(w_buf, {K, N});

    printf("[debug] vm_input head[0..31]:");
    for (int i = 0; i < 32; i++) printf(" %d", (int)vm_input[i]);
    printf("\n");

    printf("[debug] vm_weight head[0..31]:");
    for (int i = 0; i < 32; i++) printf(" %d", (int)vm_weight[i]);
    printf("\n");

    // Output goes to XM to avoid aliasing with matmul internal AM workspace.
    // Then force a volatile copy to a second XM region for deterministic dump.
    acc_t* out_ptr = (acc_t*)(xm_base + 0x100000);
    buffer_t<acc_t> out_buf(out_ptr, M * N);
    tensor_t<acc_t, 2, buffer_t> t_out(out_buf, {M, N});

    matmul(t_in, t_w, t_out);

    // acc_t* dump_ptr = (acc_t*)(xm_base + 0x110000);
    // volatile_write(dump_ptr, out_ptr, M * N * sizeof(acc_t));

    return 0;
}
