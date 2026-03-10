#include "lisa.h"

using namespace tensor::v200;

// ===========================================================================
// Volatile write helper: pushes CPU data through to VM SRAM so the conv
// hardware can see it (CPU cache is not coherent with VM).
// ===========================================================================
static void volatile_write(void* dst, const void* src, size_t n) {
    volatile char* d = (volatile char*)dst;
    const char* s = (const char*)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    asm volatile("fence rw, rw" ::: "memory");
}

// ===========================================================================
// Test helpers
// ===========================================================================

// Generate identity matrix in row-major layout: w[i][j] = (i == j) ? 1 : 0
static void gen_identity(coef_t* buf, int K, int N) {
    for (int i = 0; i < K; i++)
        for (int j = 0; j < N; j++)
            buf[i * N + j] = (coef_t)((i == j) ? 1 : 0);
}

// Verify output against expected values. Returns number of mismatches.
static int verify(const char* label, acc_t* actual, int32_t* expected, int count) {
    int errors = 0;
    for (int i = 0; i < count; i++) {
        if ((int32_t)actual[i] != expected[i]) {
            if (errors < 5)
                printf("  %s MISMATCH[%d]: exp=%d got=%d\n",
                       label, i, expected[i], (int32_t)actual[i]);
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
// Test 2D matmul: [M, K] x [K, N] -> [M, N]
//
//   M = 2, K = 32, N = 32 (shape unchanged)
//   Moderately complex debug pattern:
//   - mixed-sign input values
//   - sparse/banded signed weights
//   - expected computed by CPU reference GEMM
// ===========================================================================
static int test_matmul_2d() {
    printf("--- test_matmul_2d ---\n");

    constexpr aoffset_t M = 2, K = 32, N = 32;

    // Input pattern:
    // row0:  1..32
    // row1:  alternating sign with growing magnitude: -1, 2, -3, 4, ...
    pix_t input_data[M * K];
    for (aoffset_t c = 0; c < K; c++) {
        input_data[c] = (pix_t)(c + 1);
        input_data[K + c] = (pix_t)(((c & 1) ? 1 : -1) * (c + 1));
    }

    // Weights pattern (still easy to reason about):
    //   w[k][k]   =  1
    //   w[k][k+1] =  1  (for k < N-1)
    //   w[k][k+2] = -1  (for k < N-2)
    // This creates local mixing of neighboring channels.
    coef_t weight_data[K * N];
    for (aoffset_t i = 0; i < K * N; i++)
        weight_data[i] = 0;
    for (aoffset_t k = 0; k < K; k++) {
        weight_data[k * N + k] = 1;
        if (k + 1 < N) weight_data[k * N + (k + 1)] = 1;
        if (k + 2 < N) weight_data[k * N + (k + 2)] = -1;
    }

    // Write input and weights to VM with volatile writes
    pix_t*  vm_input   = (pix_t*)(vm_base);
    coef_t* vm_weights = (coef_t*)(vm_base + 0x1000);
    volatile_write(vm_input,   input_data,  M * K * sizeof(pix_t));
    volatile_write(vm_weights, weight_data, K * N * sizeof(coef_t));

    // Build tensors
    buffer_t<pix_t> in_buf(vm_input, M * K);
    tensor_t<pix_t, 2, buffer_t> t_in(in_buf, {M, K});

    buffer_t<coef_t> w_buf(vm_weights, K * N);
    tensor_t<coef_t, 2, buffer_t> t_w(w_buf, {K, N});

    acc_t* out_ptr = (acc_t*)(xm_base + 0x100000);
    buffer_t<acc_t> out_buf(out_ptr, M * N);
    tensor_t<acc_t, 2, buffer_t> t_out(out_buf, {M, N});

    // Run
    matmul(t_in, t_w, t_out);

    // Debug: print raw outputs
    printf("  row0[0..15]:");
    for (int i = 0; i < 16; i++) printf(" %d", (int32_t)out_ptr[i]);
    printf("\n  row0[16..31]:");
    for (int i = 16; i < 32; i++) printf(" %d", (int32_t)out_ptr[i]);
    printf("\n  row1[0..15]:");
    for (int i = 32; i < 48; i++) printf(" %d", (int32_t)out_ptr[i]);
    printf("\n  row1[16..31]:");
    for (int i = 48; i < 64; i++) printf(" %d", (int32_t)out_ptr[i]);
    printf("\n");

    // Verify by CPU reference GEMM on the same generated data
    int32_t expected[M * N];
    for (aoffset_t m = 0; m < M; m++) {
        for (aoffset_t n = 0; n < N; n++) {
            int32_t sum = 0;
            for (aoffset_t k = 0; k < K; k++) {
                sum += (int32_t)input_data[m * K + k] * (int32_t)weight_data[k * N + n];
            }
            expected[m * N + n] = sum;
        }
    }

    return verify("matmul_2d", out_ptr, expected, M * N);
}

// ===========================================================================
// Test 1D matmul (vector-matrix): [K] x [K, N] -> [N]
//
//   K = 32, N = 32
//   input  : all 1s
//   weights: all 1s
//   expected: all 32 (each output = sum of 32 ones)
// ===========================================================================
static int test_matmul_1d() {
    printf("--- test_matmul_1d ---\n");

    constexpr aoffset_t K = 16, N = 16;

    // Input: {1, 2, 3, ..., 16} - unique values to detect stride issues
    pix_t input_data[K];
    for (aoffset_t i = 0; i < K; i++)
        input_data[i] = (pix_t)(i + 1);

    // Weights: identity matrix -> output = input
    coef_t weight_data[K * N];
    gen_identity(weight_data, K, N);

    pix_t*  vm_input   = (pix_t*)(vm_base);
    coef_t* vm_weights = (coef_t*)(vm_base + 0x1000);
    volatile_write(vm_input,   input_data,  K * sizeof(pix_t));
    volatile_write(vm_weights, weight_data, K * N * sizeof(coef_t));

    buffer_t<pix_t> in_buf(vm_input, K);
    tensor_t<pix_t, 1, buffer_t> t_in(in_buf, {K});

    buffer_t<coef_t> w_buf(vm_weights, K * N);
    tensor_t<coef_t, 2, buffer_t> t_w(w_buf, {K, N});

    acc_t* out_ptr = (acc_t*)(xm_base + 0x100000);
    buffer_t<acc_t> out_buf(out_ptr, N);
    tensor_t<acc_t, 1, buffer_t> t_out(out_buf, {N});

    matmul(t_in, t_w, t_out);

    // Print raw output
    printf("  1d[0..15]:");
    for (int i = 0; i < N; i++) printf(" %d", (int32_t)out_ptr[i]);
    printf("\n");

    // Expected: identity * {1,...,N} = {1,...,N}
    int32_t expected[N];
    for (aoffset_t j = 0; j < N; j++)
        expected[j] = j + 1;

    return verify("matmul_1d", out_ptr, expected, N);
}

// ===========================================================================
// Test 3D batched matmul: [B, M, K] x [B, K, N] -> [B, M, N]
//
//   B = 2, M = 1, K = 32, N = 32
//   Batch 0 input: all 1s, weights all 1s -> output = 32
//   Batch 1 input: all 2s, weights all 1s -> output = 64
// ===========================================================================
static int test_matmul_3d() {
    printf("--- test_matmul_3d ---\n");

    constexpr aoffset_t B = 2, M = 1, K = 32, N = 32;

    // Input: batch 0 all 1s, batch 1 all 2s
    static pix_t input_data[B * M * K];
    for (aoffset_t i = 0; i < M * K; i++) input_data[i] = 1;
    for (aoffset_t i = 0; i < M * K; i++) input_data[M * K + i] = 2;

    // Weights: all 1s for all batches
    static coef_t weight_data[B * K * N];
    for (aoffset_t i = 0; i < B * K * N; i++)
        weight_data[i] = (coef_t)1;

    pix_t*  vm_input   = (pix_t*)(vm_base);
    coef_t* vm_weights = (coef_t*)(vm_base + 0x1000);
    volatile_write(vm_input,   input_data,  B * M * K * sizeof(pix_t));
    volatile_write(vm_weights, weight_data, B * K * N * sizeof(coef_t));

    buffer_t<pix_t> in_buf(vm_input, B * M * K);
    tensor_t<pix_t, 3, buffer_t> t_in(in_buf, {B, M, K});

    buffer_t<coef_t> w_buf(vm_weights, B * K * N);
    tensor_t<coef_t, 3, buffer_t> t_w(w_buf, {B, K, N});

    acc_t* out_ptr = (acc_t*)(xm_base + 0x100000);
    buffer_t<acc_t> out_buf(out_ptr, B * M * N);
    tensor_t<acc_t, 3, buffer_t> t_out(out_buf, {B, M, N});

    matmul(t_in, t_w, t_out);

    static int32_t expected[B * M * N];
    for (aoffset_t j = 0; j < M * N; j++) expected[j] = 32;  // 1*32
    for (aoffset_t j = 0; j < M * N; j++) expected[M * N + j] = 64;  // 2*32

    return verify("matmul_3d", out_ptr, expected, B * M * N);
}

// ===========================================================================
// Test 4D batched matmul: [B1, B2, M, K] x [B1, B2, K, N] -> [B1, B2, M, N]
//
//   B1 = 2, B2 = 1, M = 1, K = 32, N = 32
//   Batch (0,0) input: all 3s, weights all 1s -> output = 96
//   Batch (1,0) input: all 4s, weights all 1s -> output = 128
// ===========================================================================
static int test_matmul_4d() {
    printf("--- test_matmul_4d ---\n");

    constexpr aoffset_t B1 = 2, B2 = 1, M = 1, K = 32, N = 32;
    constexpr aoffset_t total_batch = B1 * B2;

    static pix_t input_data[total_batch * M * K];
    for (aoffset_t i = 0; i < M * K; i++) input_data[i] = 3;
    for (aoffset_t i = 0; i < M * K; i++) input_data[M * K + i] = 4;

    // Weights: all 1s for all batches
    static coef_t weight_data[total_batch * K * N];
    for (aoffset_t i = 0; i < total_batch * K * N; i++)
        weight_data[i] = (coef_t)1;

    pix_t*  vm_input   = (pix_t*)(vm_base);
    coef_t* vm_weights = (coef_t*)(vm_base + 0x1000);
    volatile_write(vm_input,   input_data,  total_batch * M * K * sizeof(pix_t));
    volatile_write(vm_weights, weight_data, total_batch * K * N * sizeof(coef_t));

    buffer_t<pix_t> in_buf(vm_input, total_batch * M * K);
    tensor_t<pix_t, 4, buffer_t> t_in(in_buf, {B1, B2, M, K});

    buffer_t<coef_t> w_buf(vm_weights, total_batch * K * N);
    tensor_t<coef_t, 4, buffer_t> t_w(w_buf, {B1, B2, K, N});

    acc_t* out_ptr = (acc_t*)(xm_base + 0x100000);
    buffer_t<acc_t> out_buf(out_ptr, total_batch * M * N);
    tensor_t<acc_t, 4, buffer_t> t_out(out_buf, {B1, B2, M, N});

    matmul(t_in, t_w, t_out);

    static int32_t expected[total_batch * M * N];
    for (aoffset_t j = 0; j < M * N; j++) expected[j] = 96;   // 3*32
    for (aoffset_t j = 0; j < M * N; j++) expected[M * N + j] = 128;  // 4*32

    return verify("matmul_4d", out_ptr, expected, total_batch * M * N);
}

// ===========================================================================
// Main: run 2D matmul test
// ===========================================================================
int main() {
    enable_plic();

    uint32_t sfty_erp_ctrl_addr;
    sfty_erp_ctrl_addr = LOCAL_PERI_BASE + L1_SFTY_MMIO_OFFSET + 0x00000;
    vm_am_mem_init((uint32_t *)sfty_erp_ctrl_addr);  

    int total_errors = 0;

    // total_errors += test_matmul_1d();
    total_errors += test_matmul_2d();
    // total_errors += test_matmul_3d();
    // total_errors += test_matmul_4d();

    printf("\n=== matmul summary: %s (%d errors) ===\n",
           total_errors == 0 ? "ALL PASS" : "FAIL", total_errors);

    return total_errors;
}
