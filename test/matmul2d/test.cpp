#include "lisa.h"

using namespace tensor::v200;

// ===========================================================================
// [M, K] x [K, N] -> [M, N]
//
// Inputs are preloaded into VM by cfg.yaml before main() runs:
//   left_mat.bin  at vm_base + 0x000  (M x K, int8, row-major)
//   right_mat.bin at vm_base + 0x600  (K x N, int8, row-major)
//
// Output is written to VM; cfg.yaml dumps it to output_vm.bin.
// Verification is done externally by:  data_gen.py 1
//
// NOTE: Do NOT call vm_am_mem_init() here — it clears the preloaded data.
// ===========================================================================
int main() {
    enable_plic();

    constexpr aoffset_t M = 48;
    constexpr aoffset_t K = 32;
    constexpr aoffset_t N = 64;

    pix_t*  vm_input  = (pix_t*)(vm_base);
    coef_t* vm_weight = (coef_t*)(vm_base + 0x600);

    buffer_t<pix_t>  in_buf(vm_input,  M * K);
    buffer_t<coef_t> w_buf(vm_weight,  K * N);
    tensor_t<pix_t,  2, buffer_t> t_in(in_buf,  {M, K});
    tensor_t<coef_t, 2, buffer_t> t_w(w_buf,    {K, N});

    // Output to VM; cfg.yaml will dump this region to output_vm.bin
    // inputs occupy vm_base+0x000..0xDFF, so 0x1000 is safely non-overlapping
    acc_t* out_ptr = (acc_t*)(vm_base + 0x1000);
    buffer_t<acc_t> out_buf(out_ptr, M * N);
    tensor_t<acc_t, 2, buffer_t> t_out(out_buf, {M, N});

    matmul(t_in, t_w, t_out);

    return 0;
}
