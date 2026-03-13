#pragma once

using namespace tensor::v200;

// ===========================================================================
// fake_gtoa operator (CPU fallback)
//
// Function:
//   1) Quantize 32-bit accumulator tensor to int8 using per-tensor scale.
//   2) Copy quantized data to destination tensor (typically VM memory).
//
// Quantization:
//   q = clamp(round(x / scale), -128, 127)
//   zero_point is fixed to 0.
// ===========================================================================
template<unsigned int NDIM, template<typename> class BIn, template<typename> class BOut>
void fake_gtoa(const tensor_t<acc_t, NDIM, BIn>& input,
               tensor_t<pix_t, NDIM, BOut>& output,
               float scale);

#include "fake_gtoa/fake_gtoa_impl.h"
