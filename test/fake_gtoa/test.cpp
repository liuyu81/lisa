#include "lisa.h"

using namespace tensor::v200;

int main() {
    enable_plic();

    constexpr aoffset_t M = 48;
    constexpr aoffset_t K = 32;
    constexpr aoffset_t N = 64;
    constexpr float SCALE = 32.0f;

    // Inputs are preloaded by cfg.yaml
    pix_t*  vm_input  = (pix_t*)(vm_base + 0x000);
    coef_t* vm_weight = (coef_t*)(vm_base + 0x600);

    buffer_t<pix_t>  in_buf(vm_input, M * K);
    buffer_t<coef_t> w_buf(vm_weight, K * N);
    tensor_t<pix_t, 2, buffer_t>  t_in(in_buf, {M, K});
    tensor_t<coef_t, 2, buffer_t> t_w(w_buf, {K, N});

    // Matmul output in AM (int32)
    acc_t* am_out_ptr = (acc_t*)(am_base);
    buffer_t<acc_t> am_out_buf(am_out_ptr, M * N);
    tensor_t<acc_t, 2, buffer_t> t_am_out(am_out_buf, {M, N});

    // fake_gtoa output in VM (int8)
    pix_t* vm_q_out_ptr = (pix_t*)(vm_base + 0x1000);
    buffer_t<pix_t> vm_q_out_buf(vm_q_out_ptr, M * N);
    tensor_t<pix_t, 2, buffer_t> t_vm_q_out(vm_q_out_buf, {M, N});

    matmul(t_in, t_w, t_am_out);
    fake_gtoa(t_am_out, t_vm_q_out, SCALE);

    return 0;
}
