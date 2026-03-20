#include "lisa.h"

using namespace tensor::v200;

// ===========================================================================
// Volatile write helper
// ===========================================================================
static void volatile_write(void* dst, const void* src, size_t n) {
    volatile char* d = (volatile char*)dst;
    const char* s = (const char*)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    asm volatile("fence rw, rw" ::: "memory");
}

// ===========================================================================
// Verify output against expected. Returns number of mismatches.
// ===========================================================================
static int verify(const char* label, const pix_t* actual, const pix_t* expected, int count) {
    int errors = 0;
    for (int i = 0; i < count; i++) {
        if ((int8_t)actual[i] != (int8_t)expected[i]) {
            if (errors < 5)
                printf("  %s MISMATCH[%d]: exp=%d got=%d\n",
                       label, i, (int)(int8_t)expected[i], (int)(int8_t)actual[i]);
            errors++;
        }
    }
    if (errors == 0)
        printf("  %s PASS\n", label);
    else
        printf("  %s FAIL: %d mismatches\n", label, errors);
    return errors;
}

// ===========================================================================
// Test: [M=2, K=16, N=16] with identity weights
//
//   posscale = 1.0,  negscale = -0.25
//   row0 (positive input):  out = accum * 1.0
//   row1 (negative input):  out = accum * (-0.25)
// ===========================================================================
static int test_fused_2d() {
    printf("--- test_fused_2d ---\n");

    constexpr aoffset_t M = 2, K = 32, N = 32;

    // Input: row0 = {1,2,...,32} (positive), row1 = {-1,-2,...,-32} (negative)
    // Weights: identity 32x32
    // Accum = input (pass-through)
    pix_t input_data[M * K];
    for (int i = 0; i < K; i++)
        input_data[i] = (pix_t)(i + 1);
    for (int i = 0; i < K; i++)
        input_data[K + i] = (pix_t)(-(i + 1));

    // Weights: identity 32x32
    coef_t weight_data[K * N] = {};
    for (int i = 0; i < K; i++) weight_data[i * N + i] = 1;

    // PReLU params: posscale=1.0, negscale=-0.25
    // scl_fix2flt(fract, shamt) = fract * 2^(shamt - 47)
    int32_t bias_data[N]     = {};
    int16_t posscl_data[N], negscl_data[N];
    uint8_t possh_data[N],  negsh_data[N];
    int8_t  asymm_data[N]   = {};
    for (int i = 0; i < N; i++) {
        posscl_data[i] = 1;    possh_data[i] = 47;  // scl_fix2flt(1, 47) = 1.0
        negscl_data[i] = -1;   negsh_data[i] = 45;  // scl_fix2flt(-1, 45) = -0.25
    }
    prelu_quant_params prelu = {
        bias_data, posscl_data, negscl_data, possh_data, negsh_data, asymm_data
    };

    // Write to VM
    pix_t*  vm_input   = (pix_t*)(vm_base);
    coef_t* vm_weights = (coef_t*)(vm_base + 0x1000);
    pix_t*  vm_output  = (pix_t*)(vm_base + 0x4000);
    volatile_write(vm_input,   input_data,  sizeof(input_data));
    volatile_write(vm_weights, weight_data, sizeof(weight_data));

    // Build tensors
    buffer_t<pix_t> in_buf(vm_input, M * K);
    tensor_t<pix_t, 2, buffer_t> t_in(in_buf, {M, K});

    buffer_t<coef_t> w_buf(vm_weights, K * N);
    tensor_t<coef_t, 2, buffer_t> t_w(w_buf, {K, N});

    buffer_t<pix_t> out_buf(vm_output, M * N);
    tensor_t<pix_t, 2, buffer_t> t_out(out_buf, {M, N});

    // Run fused operator
    fused_matmul_prelu(t_in, t_w, t_out, prelu);

    // Expected output
    // posscale=1.0, negscale=-0.25
    // row0 (positive): accum={1,...,32}, out = accum * 1.0 = {1,...,32}
    // row1 (negative): accum={-1,...,-32}, out = accum * (-0.25)
    //   = round(|v|*0.25) = {0,1,1,1,1,2,2,2,2,3,...,8}
    pix_t expected[M * N];
    for (int i = 0; i < N; i++)
        expected[i] = (pix_t)(i + 1);              // row0: {1,...,32}
    for (int i = 0; i < N; i++) {
        int accum = -(i + 1);
        expected[N + i] = (pix_t)(int)rintf(-accum * 0.25f);  // row1: banker's round
    }

    return verify("fused_2d", (const pix_t*)vm_output, expected, M * N);
}

// ===========================================================================
// Main
// ===========================================================================
int main() {
    printf("=== fused_matmul_prelu test ===\n");
    enable_plic();

    uint32_t sfty = LOCAL_PERI_BASE + L1_SFTY_MMIO_OFFSET;
    vm_am_mem_init((uint32_t *)sfty);

    int total_errors = 0;
    total_errors += test_fused_2d();

    printf("=== fused_matmul_prelu summary: %s (%d errors) ===\n",
           total_errors == 0 ? "ALL PASS" : "FAIL", total_errors);

    return total_errors;
}
