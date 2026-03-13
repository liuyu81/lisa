#include "lisa.h"

using namespace tensor::v200;

// ===========================================================================
// [M, K] x [K] -> [M]  (matrix-vector multiply)
//
// To maximize reuse/stability, we map it to the existing 1D matmul flow:
//   A[M, K] * x[K]  ==  x[K] * A^T[K, M]
// and run:
//   [K] x [K, M] -> [M]
//
// Inputs are preloaded into VM by cfg.yaml before main() runs:
//   vec.bin       at vm_base + 0x000  ([K],    int8, row-major)
//   right_mat.bin at vm_base + 0x020  ([K, M], int8, row-major), where
//                                      right_mat = left_mat^T
//
// Output is written to VM; cfg.yaml dumps it to output_vm.bin.
// Verification is done externally by:  data_gen.py 1
//
// NOTE: Do NOT call vm_am_mem_init() here — it clears the preloaded data.
// ===========================================================================
int main() {
    enable_plic();

    constexpr aoffset_t M = 64;
    constexpr aoffset_t K = 32;

    pix_t*  vm_input  = (pix_t*)(vm_base);
    coef_t* vm_weight = (coef_t*)(vm_base + 0x020);

    buffer_t<pix_t>  in_buf(vm_input, K);
    buffer_t<coef_t> w_buf(vm_weight, K * M);
    tensor_t<pix_t,  1, buffer_t> t_in(in_buf, {K});
    tensor_t<coef_t, 2, buffer_t> t_w(w_buf,   {K, M});

    // Output to VM; cfg.yaml will dump this region to output_vm.bin.
    // 0x1000 is safely past enc_dest (vm_base + 0x820).
    acc_t* out_ptr = (acc_t*)(vm_base + 0x1000);
    buffer_t<acc_t> out_buf(out_ptr, M);
    tensor_t<acc_t, 1, buffer_t> t_out(out_buf, {M});

    matmul(t_in, t_w, t_out);

    return 0;
}
