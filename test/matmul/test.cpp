#include "lisa.h"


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

    // load and execute a test program
    MatMul matmul_1(32, 64, {1, 1});

    uint64_t l1buf_addr = vm_base;  // input vm addr
    uint64_t impl_cf_addr = vm_base + 0x4000; // weights vm addr
    uint64_t impl_pad_addr = vm_base + 0x8000; // padding vm addr
    uint64_t output_am_addr = am_base; // output am addr

    conv_rt cv = matmul_1.gen_hlapi(l1buf_addr, impl_cf_addr, impl_pad_addr, output_am_addr);
    load_input(l1buf_addr, matmul_1.shps.ishape, matmul_1_inputs, matmul_1.NI_RAW);
    load_weights(impl_cf_addr, matmul_1.shps, matmul_1_weights);
    runtime(&cv);
    int result = verify(matmul_1_acc_ok, output_am_addr, matmul_1.shps.oshape, matmul_1.oshp);
    // stop the simulator
    set_sim_finish_flag(result);
    return 0;
}