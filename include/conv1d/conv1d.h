#pragma once

using namespace tensor::v200;
using namespace npu;

// ===========================================================================
// conv1d operator: 1D convolution accelerated by the conv engine.
//
//   Input  : tensor<pix_t,  2>  dims = {CI, L}        (int8,  in VM)
//   Weights: tensor<coef_t, 3>  dims = {CO, CI, K}    (int8,  in VM)
//   Output : tensor<acc_t,  2>  dims = {CO, L_out}    (int32, in VM)
//
//   Constraints:
//     CI and CO must be multiples of ISIZE (16).
//     Padding is zero-padding; L_out = (L + 2*pad - K) / stride + 1.
//
//   The caller must leave K*CI*CO bytes of free space after raw weights in VM
//   for the encoded-weight scratch area.
// ===========================================================================

// conv1d: [CI, L] x [CO, CI, K] -> [CO, L_out]
template<template<typename> class B>
void conv1d(const tensor_t<pix_t,  2, B>& input,
            const tensor_t<coef_t, 3, B>& weights,
            tensor_t<acc_t, 2, B>&        output,
            int pad,
            int stride);

// Template implementation (must be visible at point of instantiation)
#include "conv1d/conv1d_impl.h"
