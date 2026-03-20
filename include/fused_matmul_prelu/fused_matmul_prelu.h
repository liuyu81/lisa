#pragma once

#include <cmath>

using namespace tensor::v200;
using namespace npu;

// ===========================================================================
// Fused matmul + activation operator:
//   int8 input → CONV (1x1 matmul) → GTOA (dequant + activation + quant) → int8 output
//
//   Input type  : pix_t  (int8)   in VM
//   Weight type : coef_t (int8)   in VM
//   Output type : pix_t  (int8)   in VM
//
//   Constraints:
//     - K, N must be multiples of ISIZE (16)
//     - Caller must leave K*N bytes of free VM space after raw weights
//
// Quantization scheme:
//   - Weights:  symmetric per-channel  → w_float = w_int8 * w_scale[n]
//   - Features: asymmetric per-tensor  → x_float = (x_int8 - x_zp) * x_scale
//   - Output:   asymmetric per-tensor  → y_int8  = clamp(round(y_float / y_scale) + y_zp)
// ===========================================================================

enum activation_type {
    ACT_NONE,    // linear pass-through
    ACT_RELU,    // max(0, x)
    ACT_PRELU    // x >= 0 ? x : alpha * x
};

struct matmul_quant_params {
    // Input feature map quantization (asymmetric per-tensor)
    float    input_scale;
    int8_t   input_zero_point;

    // Per-channel weight scale (symmetric, no zero point)
    float*   weight_scale;   // [N]

    // Output feature map quantization (asymmetric per-tensor)
    float    output_scale;
    int8_t   output_zero_point;

    // Activation
    activation_type activation;
    float*   prelu_alpha;    // [N], only used when activation == ACT_PRELU
};

// ---------------------------------------------------------------------------
// Convert float scale to hardware fixed-point: fract * 2^(shift - 47)
// Maximizes precision by normalizing |fract| to [2^14, 2^15).
// ---------------------------------------------------------------------------
static inline void float_to_hw_scale(float scale, int16_t& fract, uint8_t& shift) {
    if (scale == 0.0f) { fract = 0; shift = 0; return; }
    int exp;
    float mant = frexpf(fabsf(scale), &exp);
    // mant in [0.5, 1.0), scale = mant * 2^exp
    // fract = round(mant * 2^15), shift = exp + 32
    // verify: fract * 2^(shift-47) = mant*2^15 * 2^(exp+32-47) = mant*2^exp = |scale|
    int s = exp + 32;
    if (s < 0) s = 0;
    if (s > 255) s = 255;
    shift = (uint8_t)s;
    int f = (int)(mant * 32768.0f + 0.5f);
    if (f > 32767) f = 32767;
    fract = (scale < 0.0f) ? (int16_t)(-f) : (int16_t)f;
}

// ---------------------------------------------------------------------------
// Internal hardware params (per-channel, length N)
// ---------------------------------------------------------------------------
struct prelu_quant_params {
    int32_t* bias;
    int16_t* posscale;
    int16_t* negscale;
    uint8_t* posshift;
    uint8_t* negshift;
    int8_t*  asymm;
};

// ---------------------------------------------------------------------------
// Convert user quantization params to hardware params.
// weights_ptr: raw int8 weight data [K][N] in row-major order.
// ---------------------------------------------------------------------------
static inline void compute_hw_params(
    const matmul_quant_params& user,
    const int8_t* weights_ptr, int K, int N,
    prelu_quant_params& hw)
{
    for (int n = 0; n < N; n++) {
        // Combined dequant+requant scale: x_scale * w_scale[n] / y_scale
        float total_scale = user.input_scale * user.weight_scale[n] / user.output_scale;

        // Positive path scale
        float_to_hw_scale(total_scale, hw.posscale[n], hw.posshift[n]);

        // Negative path scale depends on activation
        switch (user.activation) {
        case ACT_NONE:
            hw.negscale[n] = hw.posscale[n];
            hw.negshift[n] = hw.posshift[n];
            break;
        case ACT_RELU:
            hw.negscale[n] = 0;
            hw.negshift[n] = 0;
            break;
        case ACT_PRELU: {
            float neg_scale = total_scale * user.prelu_alpha[n];
            float_to_hw_scale(neg_scale, hw.negscale[n], hw.negshift[n]);
            break;
        }
        }

        // Bias correction for asymmetric input: -x_zp * sum_k(w[k][n])
        int32_t wsum = 0;
        for (int k = 0; k < K; k++)
            wsum += (int32_t)weights_ptr[k * N + n];
        hw.bias[n] = -(int32_t)user.input_zero_point * wsum;

        // Output zero point
        hw.asymm[n] = user.output_zero_point;
    }
}

// 2D fused matmul+activation: [M, K] x [K, N] -> activation -> [M, N]
template<template<typename> class B>
void fused_matmul_prelu(const tensor_t<pix_t, 2, B>& input,
                       const tensor_t<coef_t, 2, B>& weights,
                       tensor_t<pix_t, 2, B>& output,
                       const matmul_quant_params& params);

// Template implementation
#include "fused_matmul_prelu/fused_matmul_prelu_impl.h"
