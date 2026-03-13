#pragma once
#include <cstdlib>
#include <cassert>
#include <cstdint>
#include "matmul/gemm.h"
#include "npx_apis/utils/align_malloc.hpp"

using namespace tensor::v200;
using namespace npu;

// ---------------------------------------------------------------------------
// Core 2D matmul implementation.
//
//   input  : tensor<pix_t,  2>  dims = {M, K}   (int8,  in VM)
//   weights: tensor<coef_t, 2>  dims = {K, N}   (int8,  in VM)
//   output : tensor<acc_t,  2>  dims = {M, N}   (int32, destination)
//   enc_dest: VM address for encoded weights (must have >= K*N bytes space)
//
//   K, N must be multiples of ISIZE (16).
//
//   Maps the matmul to a 1x1 convolution:
//     feature-map [ci][grp=1][W=1][H=M][D=1],  kernel 1x1,
//     NI = K, NO = N.
// ---------------------------------------------------------------------------
template<template<typename> class B>
static void matmul_core(const tensor_t<pix_t, 2, B>& input,
                        const tensor_t<coef_t, 2, B>& weights,
                        tensor_t<acc_t, 2, B>& output,
                        coef_t* enc_dest)
{
    // Extract dimensions
    aoffset_t M = input.dims[0];
    aoffset_t K = input.dims[1];
    aoffset_t N = weights.dims[1];
    printf("[matmul_core] enter M=%d K=%d N=%d\n", (int)M, (int)K, (int)N);

    assert(weights.dims[0] == K);
    assert(output.dims[0] == M);
    assert(output.dims[1] == N);
    assert(K % ISIZE == 0 && "K must be a multiple of ISIZE");
    assert(N % ISIZE == 0 && "N must be a multiple of ISIZE");

    aoffset_t ci = K / ISIZE;   // input channel groups  (ixpix_t units)
    aoffset_t co = N / ISIZE;   // output channel groups (ixpix_t units)

    // Conv parameters: NI = K, NO = N, output spatial = {W=1, H=M, D=1}
    aoffset_t NI = K;
    aoffset_t NO = N;
    shape<3> oshp = {1, M, 1};
    shape<3> fshp = {1, 1, 1};
    shape<3> sshp = {1, 1, 1};
    shape<3> dshp = {1, 1, 1};
    shape<3> plim = {0, (aoffset_t)(M - 1), 0};

    // ---- 1. Construct conv parameters ----
    conv_params<xbuffer_t> pars(
        1 /*GRP*/, NI, NO, oshp, fshp, sshp, dshp, plim,
        false /*UA*/, true /*KA*/,
        false /*FMDBL*/, false /*CFDBL*/, false /*CFZP*/);
    conv_params_impl_spec spc;
    pars.get_impl_params(spc);
    spc.inn = 1;
    spc.onn = 1;
    pars.set_impl_params(spc);

    conv_params_impl_shapes shps;
    pars.get_shapes(shps);

    printf("[matmul_core] conv_mode=%d\n", (int)spc.conv_mode);
    printf("[matmul_core] ishp: %d,%d,%d,%d,%d\n",
           (int)shps.ishape[0], (int)shps.ishape[1],
           (int)shps.ishape[2], (int)shps.ishape[3], (int)shps.ishape[4]);
    printf("[matmul_core] oshp: %d,%d,%d,%d,%d\n",
           (int)shps.oshape[0], (int)shps.oshape[1],
           (int)shps.oshape[2], (int)shps.oshape[3], (int)shps.oshape[4]);

    // ---- 2. Encode weights using npx_apis coef_enc ----
    // Create 7D coefficient tensor in xbuffer (CPU heap memory).
    // Layout: {Coef_h_l, Cin/Grp, Fw, Fh, Fd, Cout/Grp, Grp}
    // For matmul 1x1: {1, K, 1, 1, 1, N, 1}
    size_t raw_coef_elems = (size_t)K * (size_t)N;
    coef_t* raw_cf_ptr;
    align_malloc(raw_cf_ptr, raw_coef_elems * sizeof(coef_t));
    xbuffer_t<coef_t> cibuf(raw_cf_ptr, raw_coef_elems);
    tensor_t<coef_t, 7, xbuffer_t> citns(cibuf, {1, K, 1, 1, 1, N, 1});

    // Fill 7D tensor from raw weights.
    // citns uses Fortran-order (Cin varies fastest), so element at logical
    // (Cin=k, Cout=n) lives at flat index k + n*K. The caller provides weights
    // in C-order row-major [K][N]: weight[k][n] at flat index k*N + n.
    // We must transpose while copying so that citns(Cin=k, Cout=n) = W[k][n].
    {
        volatile int8_t* wsrc = (volatile int8_t*)weights.ptr;
        for (aoffset_t k = 0; k < K; k++) {
            for (aoffset_t n = 0; n < N; n++) {
                raw_cf_ptr[k + (aoffset_t)n * K] = (coef_t)(int8_t)wsrc[k * N + n];
            }
        }
        asm volatile("fence r, r" ::: "memory");
    }
    printf("[matmul_core] weight copy done (with transpose)\n");

    // Allocate temporary buffer for coef_enc
    coef_t* tbuf_ptr;
    size_t tbuf_elems = 512 * 1024;
    align_malloc(tbuf_ptr, tbuf_elems * sizeof(coef_t));
    xbuffer_t<coef_t> tbuf(tbuf_ptr, tbuf_elems);

    // Double cshape (required by the conv API - original cshape may not be enough)
    shps.cshape = shps.cshape * 2;

    // Allocate xbuffer for encoded coefficients output
    ixpix_t* enc_xb_ptr;
    align_malloc(enc_xb_ptr, shps.cshape * sizeof(ixpix_t));
    conv_params_impl_coef<xbuffer_t> impl_cf_xb;
    impl_cf_xb.cbuf = xbuffer_t<ixpix_t>(enc_xb_ptr, shps.cshape);

    // Encode coefficients
    printf("[matmul_core] encoding coefficients...\n");
    pars.coef_enc(citns, impl_cf_xb, tbuf);
    printf("[matmul_core] coefficients encoded\n");

    // Create buffer_t coef in VM at enc_dest and copy encoded data
    buffer_t<ixpix_t> vm_enc_buf((ixpix_t*)enc_dest, shps.cshape);
    conv_params_impl_coef<buffer_t> impl_cf;
    impl_cf.cbuf = vm_enc_buf;
    deep_copy(impl_cf, impl_cf_xb);
    printf("[matmul_core] weights copied to VM\n");

    // Free temporary xbuffer allocations
    align_free(raw_cf_ptr);
    align_free(tbuf_ptr);
    align_free(enc_xb_ptr);

    // ---- 3. Build 5D input tensor for conv: [ci][grp=1][W=1][H=M][D=1] ----
    buffer_t<ixpix_t> in_buf((ixpix_t*)input.ptr, ci * M);
    tensor_t<ixpix_t, 5, buffer_t> left(in_buf, {ci, 1, 1, M, 1});

    // ---- 4. Build 6D output tensor in AM: [VSIZE][onn=1][H=M][W/V=1][D=1][co] ----
    buffer_t<ixacc_t> am_buf((ixacc_t*)am_base,
                              VSIZE * 1 * M * 1 * 1 * co);
    tensor_t<ixacc_t, 6, buffer_t> out_6d(am_buf,
                                           {VSIZE, 1, M, 1, 1, co});

    // ---- 5. Set up conv runtime (following gemm.h pattern) ----
    ixpix_t *tmp;
    align_malloc(tmp);
    impl_spec_container_t<xbuffer_t> l1buf_xb(tmp, shps.ishape);
    pars.init_l1(l1buf_xb);
    impl_spec_container_t<buffer_t> l1buf(left);
    acc_buf_impl_t<buffer_t> ab(out_6d);

    conv_params_impl_coef<buffer_t> *cf_csm;
    impl_spec_container_t<buffer_t> *l1_csm;
    acc_buf_impl_t<buffer_t>        *ab_csm;
    align_malloc(cf_csm);
    align_malloc(l1_csm);
    align_malloc(ab_csm);
    mem_write(cf_csm, impl_cf);
    mem_write(l1_csm, l1buf);
    mem_write(ab_csm, ab);

    shape<3> padpos = {0, 0, 0};
    shape<3> *pp_csm;
    align_malloc(pp_csm);
    mem_write(pp_csm, padpos);

    conv_params_impl_main rtpars;
    pars.get_rt_params(rtpars);

    npu::ctrl_dma_regs<npu_conv::conv_hlapi_t> &rgs(
        *reinterpret_cast<npu::ctrl_dma_regs<npu_conv::conv_hlapi_t>*>(
            get_mmio_base_conv()));
    conv_rt_impl_spec *rtp;
    align_malloc(rtp);
    mem_write(&rtp->mmio, &rgs);
    mem_write(&rtp->ctrl, (uint32_t)(1 | (1 << 16)));
    mem_write(&rtp->id, (int32_t)0);

    conv_rt cv(rtpars);
    cv.set_impl_params(*rtp);
    cv.init_tile_params(*pp_csm, *cf_csm);
    cv.set_input(*l1_csm);
    cv.set_output(*ab_csm);

    align_free(tmp);
    align_free(cf_csm);
    align_free(l1_csm);
    align_free(ab_csm);
    align_free(pp_csm);
    align_free(rtp);

    // ---- 6. Run convolution ----
    printf("[matmul_core] running conv...\n");
    run_conv_hlapi(cv);
    printf("[matmul_core] conv done\n");

    // ---- 7. Serialize result from AM to output tensor ----
    auto out_transposed = out_6d.transpose({0, 1, 5, 3, 4, 2});
    tensor::v200::serialize_tensor_to_memory(
        out_transposed.slice({0, 0, 0, 0, 0, 0}, {1, 1, co, 1, 1, M}),
        (void*)output.ptr);
    printf("[matmul_core] done\n");
}


// ===========================================================================
// Public matmul overloads
// ===========================================================================

// ---------------------------------------------------------------------------
// 2D matmul: [M, K] x [K, N] -> [M, N]
//
// Encoded weights are placed at (weights.ptr + K*N) in VM.
// The caller must ensure enough free VM space after the raw weights
// for the conv-encoded data (typically > K*N bytes).
// ---------------------------------------------------------------------------
template<template<typename> class B>
void matmul(const tensor_t<pix_t, 2, B>& input,
            const tensor_t<coef_t, 2, B>& weights,
            tensor_t<acc_t, 2, B>& output)
{
    aoffset_t K = input.dims[1];
    aoffset_t N = weights.dims[1];
    coef_t* enc_dest = (coef_t*)((uintptr_t)weights.ptr + K * N);
    matmul_core(input, weights, output, enc_dest);
}


// ---------------------------------------------------------------------------
// 1D matmul (vector-matrix multiply): [K] x [K, N] -> [N]
//
// Internally reshaped to 2D: [1, K] x [K, N] -> [1, N].
// Encoded weights are placed at (weights.ptr + K*N) in VM.
// ---------------------------------------------------------------------------
template<template<typename> class B>
void matmul(const tensor_t<pix_t, 1, B>& input,
            const tensor_t<coef_t, 2, B>& weights,
            tensor_t<acc_t, 1, B>& output)
{
    aoffset_t K = input.dims[0];
    aoffset_t N = weights.dims[1];
    assert(weights.dims[0] == K);
    assert(output.dims[0] == N);

    // Reshape input [K] -> [1, K]
    buffer_t<pix_t>  in_buf((pix_t*)input.ptr, K);
    tensor_t<pix_t, 2, buffer_t> in_2d(in_buf, {1, K});

    // Weights unchanged [K, N]
    buffer_t<coef_t> w_buf((coef_t*)weights.ptr, K * N);
    tensor_t<coef_t, 2, buffer_t> w_2d(w_buf, {K, N});

    // Reshape output [N] -> [1, N]
    buffer_t<acc_t>  out_buf((acc_t*)output.ptr, N);
    tensor_t<acc_t, 2, buffer_t> out_2d(out_buf, {1, N});

    coef_t* enc_dest = (coef_t*)((uintptr_t)weights.ptr + K * N);
    matmul_core(in_2d, w_2d, out_2d, enc_dest);
}


// ---------------------------------------------------------------------------
// 3D batched matmul: [B, M, K] x [B, K, N] -> [B, M, N]
//
// Iterates over the batch dimension and calls matmul_core for each batch.
// Encoded weights scratch area is placed at (weights.ptr + B*K*N).
// ---------------------------------------------------------------------------
template<template<typename> class B>
void matmul(const tensor_t<pix_t, 3, B>& input,
            const tensor_t<coef_t, 3, B>& weights,
            tensor_t<acc_t, 3, B>& output)
{
    aoffset_t batch = input.dims[0];
    aoffset_t M     = input.dims[1];
    aoffset_t K     = input.dims[2];
    aoffset_t N     = weights.dims[2];

    assert(weights.dims[0] == batch);
    assert(weights.dims[1] == K);
    assert(output.dims[0] == batch);
    assert(output.dims[1] == M);
    assert(output.dims[2] == N);

    // Scratch for encoded weights: reused across batches (conv is synchronous)
    coef_t* enc_scratch = (coef_t*)((uintptr_t)weights.ptr + batch * K * N);

    for (aoffset_t b = 0; b < batch; b++) {
        pix_t*  in_ptr  = (pix_t*)input.ptr   + b * M * K;
        coef_t* w_ptr   = (coef_t*)weights.ptr + b * K * N;
        acc_t*  out_ptr = (acc_t*)output.ptr    + b * M * N;

        buffer_t<pix_t>  in_buf(in_ptr, M * K);
        tensor_t<pix_t, 2, buffer_t> in_2d(in_buf, {M, K});

        buffer_t<coef_t> w_buf(w_ptr, K * N);
        tensor_t<coef_t, 2, buffer_t> w_2d(w_buf, {K, N});

        buffer_t<acc_t>  out_buf(out_ptr, M * N);
        tensor_t<acc_t, 2, buffer_t> out_2d(out_buf, {M, N});

        matmul_core(in_2d, w_2d, out_2d, enc_scratch);
    }
}


// ---------------------------------------------------------------------------
// 4D batched matmul: [B1, B2, M, K] x [B1, B2, K, N] -> [B1, B2, M, N]
//
// Iterates over both batch dimensions and calls matmul_core for each.
// Encoded weights scratch area is placed at (weights.ptr + B1*B2*K*N).
// ---------------------------------------------------------------------------
template<template<typename> class B>
void matmul(const tensor_t<pix_t, 4, B>& input,
            const tensor_t<coef_t, 4, B>& weights,
            tensor_t<acc_t, 4, B>& output)
{
    aoffset_t B1 = input.dims[0];
    aoffset_t B2 = input.dims[1];
    aoffset_t M  = input.dims[2];
    aoffset_t K  = input.dims[3];
    aoffset_t N  = weights.dims[3];

    assert(weights.dims[0] == B1);
    assert(weights.dims[1] == B2);
    assert(weights.dims[2] == K);
    assert(output.dims[0] == B1);
    assert(output.dims[1] == B2);
    assert(output.dims[2] == M);
    assert(output.dims[3] == N);

    coef_t* enc_scratch = (coef_t*)((uintptr_t)weights.ptr + B1 * B2 * K * N);

    for (aoffset_t b1 = 0; b1 < B1; b1++) {
        for (aoffset_t b2 = 0; b2 < B2; b2++) {
            aoffset_t idx = b1 * B2 + b2;

            pix_t*  in_ptr  = (pix_t*)input.ptr   + idx * M * K;
            coef_t* w_ptr   = (coef_t*)weights.ptr + idx * K * N;
            acc_t*  out_ptr = (acc_t*)output.ptr    + idx * M * N;

            buffer_t<pix_t>  in_buf(in_ptr, M * K);
            tensor_t<pix_t, 2, buffer_t> in_2d(in_buf, {M, K});

            buffer_t<coef_t> w_buf(w_ptr, K * N);
            tensor_t<coef_t, 2, buffer_t> w_2d(w_buf, {K, N});

            buffer_t<acc_t>  out_buf(out_ptr, M * N);
            tensor_t<acc_t, 2, buffer_t> out_2d(out_buf, {M, N});

            matmul_core(in_2d, w_2d, out_2d, enc_scratch);
        }
    }
}
