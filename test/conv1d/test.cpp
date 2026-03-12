#include "lisa.h"

using namespace tensor::v200;

// ===========================================================================
// conv1d: [CI, L] x [CO, CI, K] -> [CO, L_out]
//
//   CI=16, L=32, CO=16, K=3, pad=1, stride=1, L_out=32
//
// Inputs are preloaded into VM by cfg.yaml before main() runs:
//   input.bin   at vm_base + 0x000  ([CI, L],    int8, C-order)
//   weights.bin at vm_base + 0x200  ([CO, CI, K], int8, C-order)
//
// Output is written to vm_base + 0x1000; cfg.yaml dumps it to output_vm.bin.
// Verification is done externally by:  data_gen.py 1
//
// NOTE: Do NOT call vm_am_mem_init() here — it clears the preloaded data.
// ===========================================================================
int main() {
    enable_plic();

    constexpr aoffset_t CI    = 16;
    constexpr aoffset_t L     = 32;
    constexpr aoffset_t CO    = 16;
    constexpr aoffset_t K     = 3;
    constexpr int       PAD   = 1;
    constexpr int       STR   = 1;
    constexpr aoffset_t L_OUT = (L + 2 * PAD - K) / STR + 1;  // = 32

    pix_t*  vm_input  = (pix_t*) (vm_base);
    coef_t* vm_weight = (coef_t*)(vm_base + 0x200);

    buffer_t<pix_t>  in_buf(vm_input,  CI * L);
    buffer_t<coef_t> w_buf(vm_weight,  CO * CI * K);
    tensor_t<pix_t,  2, buffer_t> t_in(in_buf,  {CI,       L});
    tensor_t<coef_t, 3, buffer_t> t_w(w_buf,    {CO, CI,   K});

    // Output to VM; cfg.yaml will dump this region to output_vm.bin.
    // 0x1000 is safely past enc_dest (vm_base + 0x500).
    acc_t* out_ptr = (acc_t*)(vm_base + 0x1000);
    buffer_t<acc_t> out_buf(out_ptr, CO * L_OUT);
    tensor_t<acc_t, 2, buffer_t> t_out(out_buf, {CO, L_OUT});

    conv1d(t_in, t_w, t_out, PAD, STR);

    return 0;
}
