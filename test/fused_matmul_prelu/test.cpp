#include "lisa.h"
#include <cmath>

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
// Reference float matmul + activation + quantize
// ===========================================================================
static void ref_matmul_act(
    const pix_t* input, const coef_t* weights,
    pix_t* output, int M, int K, int N,
    const matmul_quant_params& p)
{
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            // Dequant matmul
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                float x = ((int8_t)input[m * K + k] - p.input_zero_point) * p.input_scale;
                float w = (int8_t)weights[k * N + n] * p.weight_scale[n];
                acc += x * w;
            }
            // Activation
            if (p.activation == ACT_RELU && acc < 0.0f)
                acc = 0.0f;
            else if (p.activation == ACT_PRELU && acc < 0.0f)
                acc *= p.prelu_alpha[n];
            // Requant
            float y = rintf(acc / p.output_scale) + p.output_zero_point;
            if (y < -128.0f) y = -128.0f;
            if (y > 127.0f) y = 127.0f;
            output[m * N + n] = (pix_t)(int8_t)(int)y;
        }
    }
}

// ===========================================================================
// Test: PReLU with M=2, K=32, N=32
// ===========================================================================
static int test_prelu() {
    printf("--- test_prelu ---\n");

    constexpr aoffset_t M = 2, K = 32, N = 32;

    // Input: row0 = {1,...,32}, row1 = {-1,...,-32}
    pix_t input_data[M * K];
    for (int i = 0; i < K; i++) input_data[i] = (pix_t)(i + 1);
    for (int i = 0; i < K; i++) input_data[K + i] = (pix_t)(-(i + 1));

    // Weights: identity
    coef_t weight_data[K * N] = {};
    for (int i = 0; i < K; i++) weight_data[i * N + i] = 1;

    // Quantization: x_scale=1.0, x_zp=0, w_scale=1.0, y_scale=1.0, y_zp=0
    // PReLU alpha=0.25 for all channels
    float w_scale[N], alpha[N];
    for (int i = 0; i < N; i++) { w_scale[i] = 1.0f; alpha[i] = 0.25f; }

    matmul_quant_params qp = {
        .input_scale = 1.0f,
        .input_zero_point = 0,
        .weight_scale = w_scale,
        .output_scale = 1.0f,
        .output_zero_point = 0,
        .activation = ACT_PRELU,
        .prelu_alpha = alpha,
    };

    // Write to VM
    pix_t*  vm_in  = (pix_t*)(vm_base);
    coef_t* vm_w   = (coef_t*)(vm_base + 0x1000);
    pix_t*  vm_out = (pix_t*)(vm_base + 0x4000);
    volatile_write(vm_in, input_data,  sizeof(input_data));
    volatile_write(vm_w,  weight_data, sizeof(weight_data));

    buffer_t<pix_t>  in_buf(vm_in, M * K);
    buffer_t<coef_t> w_buf(vm_w, K * N);
    buffer_t<pix_t>  out_buf(vm_out, M * N);
    tensor_t<pix_t, 2, buffer_t>  t_in(in_buf, {M, K});
    tensor_t<coef_t, 2, buffer_t> t_w(w_buf, {K, N});
    tensor_t<pix_t, 2, buffer_t>  t_out(out_buf, {M, N});

    fused_matmul_prelu(t_in, t_w, t_out, qp);

    // Reference
    pix_t expected[M * N];
    ref_matmul_act(input_data, weight_data, expected, M, K, N, qp);

    return verify("prelu", (const pix_t*)vm_out, expected, M * N);
}

// ===========================================================================
// Test: ReLU with M=2, K=32, N=32
// ===========================================================================
static int test_relu() {
    printf("--- test_relu ---\n");

    constexpr aoffset_t M = 2, K = 32, N = 32;

    pix_t input_data[M * K];
    for (int i = 0; i < K; i++) input_data[i] = (pix_t)(i + 1);
    for (int i = 0; i < K; i++) input_data[K + i] = (pix_t)(-(i + 1));

    coef_t weight_data[K * N] = {};
    for (int i = 0; i < K; i++) weight_data[i * N + i] = 1;

    float w_scale[N];
    for (int i = 0; i < N; i++) w_scale[i] = 1.0f;

    matmul_quant_params qp = {
        .input_scale = 1.0f,
        .input_zero_point = 0,
        .weight_scale = w_scale,
        .output_scale = 1.0f,
        .output_zero_point = 0,
        .activation = ACT_RELU,
        .prelu_alpha = nullptr,
    };

    pix_t*  vm_in  = (pix_t*)(vm_base);
    coef_t* vm_w   = (coef_t*)(vm_base + 0x1000);
    pix_t*  vm_out = (pix_t*)(vm_base + 0x4000);
    volatile_write(vm_in, input_data,  sizeof(input_data));
    volatile_write(vm_w,  weight_data, sizeof(weight_data));

    buffer_t<pix_t>  in_buf(vm_in, M * K);
    buffer_t<coef_t> w_buf(vm_w, K * N);
    buffer_t<pix_t>  out_buf(vm_out, M * N);
    tensor_t<pix_t, 2, buffer_t>  t_in(in_buf, {M, K});
    tensor_t<coef_t, 2, buffer_t> t_w(w_buf, {K, N});
    tensor_t<pix_t, 2, buffer_t>  t_out(out_buf, {M, N});

    fused_matmul_prelu(t_in, t_w, t_out, qp);

    pix_t expected[M * N];
    ref_matmul_act(input_data, weight_data, expected, M, K, N, qp);

    return verify("relu", (const pix_t*)vm_out, expected, M * N);
}

// ===========================================================================
// Test: No activation (linear) with M=2, K=32, N=32
// ===========================================================================
static int test_linear() {
    printf("--- test_linear ---\n");

    constexpr aoffset_t M = 2, K = 32, N = 32;

    pix_t input_data[M * K];
    for (int i = 0; i < K; i++) input_data[i] = (pix_t)(i + 1);
    for (int i = 0; i < K; i++) input_data[K + i] = (pix_t)(-(i + 1));

    coef_t weight_data[K * N] = {};
    for (int i = 0; i < K; i++) weight_data[i * N + i] = 1;

    float w_scale[N];
    for (int i = 0; i < N; i++) w_scale[i] = 1.0f;

    matmul_quant_params qp = {
        .input_scale = 1.0f,
        .input_zero_point = 0,
        .weight_scale = w_scale,
        .output_scale = 1.0f,
        .output_zero_point = 0,
        .activation = ACT_NONE,
        .prelu_alpha = nullptr,
    };

    pix_t*  vm_in  = (pix_t*)(vm_base);
    coef_t* vm_w   = (coef_t*)(vm_base + 0x1000);
    pix_t*  vm_out = (pix_t*)(vm_base + 0x4000);
    volatile_write(vm_in, input_data,  sizeof(input_data));
    volatile_write(vm_w,  weight_data, sizeof(weight_data));

    buffer_t<pix_t>  in_buf(vm_in, M * K);
    buffer_t<coef_t> w_buf(vm_w, K * N);
    buffer_t<pix_t>  out_buf(vm_out, M * N);
    tensor_t<pix_t, 2, buffer_t>  t_in(in_buf, {M, K});
    tensor_t<coef_t, 2, buffer_t> t_w(w_buf, {K, N});
    tensor_t<pix_t, 2, buffer_t>  t_out(out_buf, {M, N});

    fused_matmul_prelu(t_in, t_w, t_out, qp);

    pix_t expected[M * N];
    ref_matmul_act(input_data, weight_data, expected, M, K, N, qp);

    return verify("linear", (const pix_t*)vm_out, expected, M * N);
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
    total_errors += test_prelu();
    total_errors += test_relu();
    total_errors += test_linear();

    printf("=== fused_matmul_prelu summary: %s (%d errors) ===\n",
           total_errors == 0 ? "ALL PASS" : "FAIL", total_errors);

    return total_errors;
}
