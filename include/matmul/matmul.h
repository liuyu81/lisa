#pragma once

using namespace tensor::v200;
using namespace npu;

// ===========================================================================
// matmul operator: matrix multiplication accelerated by the conv engine.
//
//   Input type  : pix_t  (int8)
//   Weight type : coef_t (int8)
//   Output type : acc_t  (int32)
//
//   Constraints : innermost K and N dimensions must be multiples of ISIZE (16).
//   The caller must leave K*N bytes of free space after raw weights in VM
//   for the encoded-weight scratch area.
// ===========================================================================

// 1D matmul (vector-matrix multiply): [K] x [K, N] -> [N]
template<template<typename> class B>
void matmul(const tensor_t<pix_t, 1, B>& input,
            const tensor_t<coef_t, 2, B>& weights,
            tensor_t<acc_t, 1, B>& output);

// 2D matmul: [M, K] x [K, N] -> [M, N]
template<template<typename> class B>
void matmul(const tensor_t<pix_t, 2, B>& input,
            const tensor_t<coef_t, 2, B>& weights,
            tensor_t<acc_t, 2, B>& output);

// 3D batched matmul: [B, M, K] x [B, K, N] -> [B, M, N]
template<template<typename> class B>
void matmul(const tensor_t<pix_t, 3, B>& input,
            const tensor_t<coef_t, 3, B>& weights,
            tensor_t<acc_t, 3, B>& output);

// 4D batched matmul: [B1, B2, M, K] x [B1, B2, K, N] -> [B1, B2, M, N]
template<template<typename> class B>
void matmul(const tensor_t<pix_t, 4, B>& input,
            const tensor_t<coef_t, 4, B>& weights,
            tensor_t<acc_t, 4, B>& output);

// Template implementation (must be visible at point of instantiation)
#include "matmul/matmul_impl.h"
