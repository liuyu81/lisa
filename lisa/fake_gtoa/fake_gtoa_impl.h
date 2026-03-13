#pragma once

#include <cassert>
#include <cmath>
#include <cstdint>

using namespace tensor::v200;

template<unsigned int NDIM, template<typename> class BIn, template<typename> class BOut>
void fake_gtoa(const tensor_t<acc_t, NDIM, BIn>& input,
               tensor_t<pix_t, NDIM, BOut>& output,
               float scale)
{
    assert(scale > 0.0f && "fake_gtoa scale must be > 0");

    aoffset_t elem_count = 1;
    for (int i = 0; i < NDIM; ++i) {
        assert(input.dims[i] == output.dims[i]);
        elem_count *= input.dims[i];
    }

    acc_t* src = (acc_t*)input.ptr;
    pix_t* dst = (pix_t*)output.ptr;

    for (aoffset_t i = 0; i < elem_count; ++i) {
        float scaled = (float)src[i] / scale;
        int32_t q = (int32_t)lroundf(scaled);
        if (q > 127) {
            q = 127;
        } else if (q < -128) {
            q = -128;
        }
        dst[i] = (pix_t)q;
    }

    asm volatile("fence rw, rw" ::: "memory");
}
