#pragma once

using namespace tensor::v200;
using namespace npu;

// ===========================================================================
// Fused matmul + PReLU operator:
//   int8 input → CONV (1x1 matmul) → GTOA (dequant + PReLU + quant) → int8 output
//
//   Input type  : pix_t  (int8)   in VM
//   Weight type : coef_t (int8)   in VM
//   Output type : pix_t  (int8)   in VM
//
//   Constraints:
//     - K, N must be multiples of ISIZE (16)
//     - Caller must leave K*N bytes of free VM space after raw weights
//
//   PReLU quantization params (per-channel, length N):
//     scl_fix2flt(fract, shamt) = fract * 2^(shamt - 47)
//     bias:     int32 per-channel bias (added to accumulator)
//     posscale: int16 positive scale fract
//     negscale: int16 negative scale fract
//     posshift: uint8 positive scale shift
//     negshift: uint8 negative scale shift
//     asymm:    int8  output quantization offset
// ===========================================================================

struct prelu_quant_params {
    int32_t* bias;
    int16_t* posscale;
    int16_t* negscale;
    uint8_t* posshift;
    uint8_t* negshift;
    int8_t*  asymm;
};

// 2D fused matmul+PReLU: [M, K] x [K, N] -> PReLU -> [M, N]
template<template<typename> class B>
void fused_matmul_prelu(const tensor_t<pix_t, 2, B>& input,
                       const tensor_t<coef_t, 2, B>& weights,
                       tensor_t<pix_t, 2, B>& output,
                       const prelu_quant_params& params);

// Template implementation
#include "fused_matmul_prelu/fused_matmul_prelu_impl.h"
