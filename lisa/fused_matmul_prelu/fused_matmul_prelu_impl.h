#pragma once
#include <cstdlib>
#include <cassert>
#include <cstdint>
#include "npx_apis/tensor_api/tensor_conv.hpp"
#include "npx_apis/npu_conv/common/npu_conv_hlapi.hpp"
#include "npx_apis/npu_act/common/npu_act_lib.hpp"
#include "npx_apis/tensor_api/tensor_gtoa.cpp"
#include "npx_apis/tensor_api/tensor_gtoa_prelu.hpp"
#include "npx_apis/utils/align_malloc.hpp"
#include "npx_apis/utils/plic_utils.hpp"
#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"

using namespace tensor::v200;
using namespace npu;

// ---------------------------------------------------------------------------
// fused_matmul_prelu: [M, K] x [K, N] -> PReLU -> [M, N]
//
//   Maps matmul to 1x1 convolution (CONV, KA=true),
//   then applies PReLU via GTOA (AM→VM, dequant + scale select + quant).
//   Input and output are int8 in VM.
// ---------------------------------------------------------------------------
template<template<typename> class B>
void fused_matmul_prelu(const tensor_t<pix_t, 2, B>& input,
                       const tensor_t<coef_t, 2, B>& weights,
                       tensor_t<pix_t, 2, B>& output,
                       const matmul_quant_params& user_params)
{
    aoffset_t M = input.dims[0];
    aoffset_t K = input.dims[1];
    aoffset_t N = weights.dims[1];

    assert(weights.dims[0] == K);
    assert(output.dims[0] == M);
    assert(output.dims[1] == N);
    assert(K % ISIZE == 0 && "K must be a multiple of ISIZE");
    assert(N % ISIZE == 0 && "N must be a multiple of ISIZE");

    aoffset_t ci = K / ISIZE;
    aoffset_t co = N / ISIZE;

    // -- Allocators --
    // Start vmalloc after all user tensors (input, weights, output) to avoid overlap
    uintptr_t vm_end = (uintptr_t)vm_base;
    auto vm_update = [&](const void* p, size_t sz) {
        uintptr_t e = (uintptr_t)p + sz;
        if (e > vm_end) vm_end = e;
    };
    vm_update(input.ptr,   M * K * sizeof(pix_t));
    vm_update(weights.ptr, K * N * sizeof(coef_t) + K * N);  // extra space for encoded weights
    vm_update(output.ptr,  M * N * sizeof(pix_t));
    vm_end = (vm_end + 15) & ~(uintptr_t)15;  // align to 16
    mem_alloc_t vmalloc(vm_end, (uint64_t)vm_base + 0x80000 - vm_end);
    mem_alloc_t dmalloc((uint64_t)dm_base, 0x80000);
    size_t nm_sz = 512 * 1024;
    uint8_t* pnm = (uint8_t*)malloc(nm_sz);
    assert(pnm && "malloc failed for pnmalloc");
    mem_alloc_t pnmalloc(reinterpret_cast<uint64_t>(pnm), nm_sz);

    // ====================================================================
    // 1. CONV params (1x1 matmul, KA=true)
    // ====================================================================
    conv_params<xbuffer_t> cpars(
        1, K, N,
        {1, M, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1},
        {0, (aoffset_t)(M - 1), 0},
        false, true,        // UA=false, KA=true
        false, false, false);

    conv_params_impl_spec spc;
    cpars.get_impl_params(spc);
    spc.inn = 1;
    spc.onn = 1;
    cpars.set_impl_params(spc);

    conv_params_impl_shapes cshps;
    cpars.get_shapes(cshps);

    // -- Encode weights --
    size_t raw_coef_elems = (size_t)K * N;
    coef_t* raw_cf_ptr;
    align_malloc(raw_cf_ptr, raw_coef_elems);
    xbuffer_t<coef_t> cibuf(raw_cf_ptr, raw_coef_elems);
    tensor_t<coef_t, 7, xbuffer_t> citns(cibuf, {1, K, 1, 1, 1, N, 1});

    // Transpose from row-major [K][N] to Fortran-order [Cin][Cout]
    {
        volatile int8_t* wsrc = (volatile int8_t*)weights.ptr;
        for (aoffset_t k = 0; k < K; k++)
            for (aoffset_t n = 0; n < N; n++)
                raw_cf_ptr[k + n * K] = (coef_t)(int8_t)wsrc[k * N + n];
        asm volatile("fence r, r" ::: "memory");
    }

    coef_t* tbuf_ptr;
    align_malloc(tbuf_ptr, 512 * 1024);
    xbuffer_t<coef_t> tbuf(tbuf_ptr, 512 * 1024);
    cshps.cshape = cshps.cshape * 2;

    conv_params_impl_coef<xbuffer_t> impl_cf_xb(pnmalloc, cshps);
    cpars.coef_enc(citns, impl_cf_xb, tbuf);
    align_free(raw_cf_ptr);
    align_free(tbuf_ptr);

    // -- Init input --
    impl_spec_container_t<xbuffer_t> l1buf_xb(pnmalloc, cshps.ishape);
    cpars.init_l1(l1buf_xb);
    // ishp=[ci, Grp, W, H, D]. Fill input from row-major [M][K] layout.
    // Iterator traverses Fortran-order: ci varies fastest, then H.
    {
        tensor_iterator_t<ixpix_t, 5, xbuffer_t> iti(l1buf_xb.data);
        volatile int8_t* isrc = (volatile int8_t*)input.ptr;
        aoffset_t ci_idx = 0, h_idx = 0;
        do {
            ixpix_t val;
            for (int x = 0; x < ISIZE; x++)
                val[x] = (h_idx < M) ? isrc[h_idx * K + ci_idx * ISIZE + x] : 0;
            iti.write(val);
            ci_idx++;
            if (ci_idx >= ci) { ci_idx = 0; h_idx++; }
        } while (iti.next());
    }

    // -- AM output (null-based so localptr_t gives offset 0) --
    buffer_t<ixacc_t> am_buf((ixacc_t*)0, VSIZE * 1 * M * 1 * 1 * co);
    tensor_t<ixacc_t, 6, buffer_t> out_6d(am_buf, {VSIZE, 1, M, 1, 1, co});
    acc_buf_impl_t<buffer_t> ab(out_6d);

    conv_params_impl_main crtpars;
    cpars.get_rt_params(crtpars);

    // ====================================================================
    // 2. GTOA PReLU params (AM32→FM8)
    // ====================================================================
    gtoa_prelu_params<xbuffer_t> apars(N, {1, M, 1}, {1, 1, 1},
                                        false, false);
    gtoa_act_params_impl_spec spa;
    spa.onn = 1;
    apars.set_impl_params(spa);

    gtoa_act_params_impl_shapes ashps;
    apars.get_shapes(ashps);

    impl_spec_container_t<xbuffer_t> l1buf_i_xb(pnmalloc, ashps.oshape);
    apars.init_l1(l1buf_i_xb);

    // -- Compute hardware params from user quantization params --
    int32_t hw_bias[N];
    int16_t hw_posscale[N], hw_negscale[N];
    uint8_t hw_posshift[N], hw_negshift[N];
    int8_t  hw_asymm[N];
    prelu_quant_params hw = {
        hw_bias, hw_posscale, hw_negscale, hw_posshift, hw_negshift, hw_asymm
    };
    compute_hw_params(user_params, (const int8_t*)weights.ptr, K, N, hw);

    // -- Encode PReLU per-channel params --
    xbuffer_t<int32_t> bbuf;   pnmalloc.alloc(bbuf, N);
    xbuffer_t<int16_t> psbuf;  pnmalloc.alloc(psbuf, N);
    xbuffer_t<int16_t> nsbuf;  pnmalloc.alloc(nsbuf, N);
    xbuffer_t<uint8_t> phbuf;  pnmalloc.alloc(phbuf, N);
    xbuffer_t<uint8_t> nhbuf;  pnmalloc.alloc(nhbuf, N);
    xbuffer_t<int8_t>  asbuf;  pnmalloc.alloc(asbuf, N);

    tensor_t<int32_t,1,xbuffer_t> bias(bbuf, {N});
    tensor_t<int16_t,1,xbuffer_t> posscale(psbuf, {N});
    tensor_t<int16_t,1,xbuffer_t> negscale(nsbuf, {N});
    tensor_t<uint8_t,1,xbuffer_t> posshift(phbuf, {N});
    tensor_t<uint8_t,1,xbuffer_t> negshift(nhbuf, {N});
    tensor_t<int8_t, 1,xbuffer_t> asymm(asbuf, {N});

    for (aoffset_t i = 0; i < N; i++) {
        bias.write({i},     hw.bias[i]);
        posscale.write({i}, hw.posscale[i]);
        negscale.write({i}, hw.negscale[i]);
        posshift.write({i}, hw.posshift[i]);
        negshift.write({i}, hw.negshift[i]);
        asymm.write({i},    hw.asymm[i]);
    }

    gtoa_params_impl_pchan<xbuffer_t> pchan_xb(pnmalloc, ashps);
    apars.param_enc(bias, posscale, negscale, posshift, negshift, asymm, pchan_xb);

    gtoa_params_impl_main artpars;
    apars.get_rt_params(artpars);

    // ====================================================================
    // 3. Copy to VM
    // ====================================================================
    impl_spec_container_t<buffer_t> l1buf(vmalloc, cshps.ishape);
    conv_params_impl_coef<buffer_t> impl_cf(vmalloc, impl_cf_xb.get_size());
    impl_spec_container_t<buffer_t> l1buf_i(vmalloc, ashps.oshape);
    gtoa_params_impl_pchan<buffer_t> pchan(vmalloc, ashps);

    deep_copy(l1buf, l1buf_xb);
    deep_copy(impl_cf, impl_cf_xb);
    deep_copy(l1buf_i, l1buf_i_xb);
    deep_copy(pchan, pchan_xb);

    // CSM structures
    conv_params_impl_coef<buffer_t>*  impl_cf_csm;
    impl_spec_container_t<buffer_t>*  l1buf_csm;
    acc_buf_impl_t<buffer_t>*         ab_csm;
    gtoa_params_impl_pchan<buffer_t>* pchan_csm;
    impl_spec_container_t<buffer_t>*  l1buf_i_csm;

    align_malloc(impl_cf_csm);
    align_malloc(l1buf_csm);
    align_malloc(ab_csm);
    align_malloc(pchan_csm);
    align_malloc(l1buf_i_csm);

    mem_write(impl_cf_csm, impl_cf);
    mem_write(l1buf_csm, l1buf);
    mem_write(ab_csm, ab);
    mem_write(pchan_csm, pchan);
    mem_write(l1buf_i_csm, l1buf_i);

    // ====================================================================
    // 4. Runtime setup & execution
    // ====================================================================
    npu::ctrl_dma_regs<npu_conv::conv_hlapi_t>& crgs(
        *reinterpret_cast<npu::ctrl_dma_regs<npu_conv::conv_hlapi_t>*>(get_mmio_base_conv()));
    ctrl_dma_regs<npu_dma::act_hlapi_t>& args(
        *reinterpret_cast<ctrl_dma_regs<npu_dma::act_hlapi_t>*>(get_mmio_base_act()));

    // CONV runtime
    conv_rt& cv(*create(dmalloc, crtpars));
    conv_rt_impl_spec* crt;
    align_malloc(crt);
    mem_write(&crt->mmio, &crgs);
    mem_write(&crt->ctrl, (uint32_t)(1 | (1 << 16)));
    mem_write(&crt->id, (int32_t)0);
    cv.set_impl_params(*crt);

    shape<3> padpos = {0, 0, 0};
    shape<3>* padpos_csm;
    align_malloc(padpos_csm);
    mem_write(padpos_csm, padpos);
    cv.init_tile_params(*padpos_csm, *impl_cf_csm);
    cv.set_input(*l1buf_csm);
    cv.set_output(*ab_csm);
    mmio_write(&crgs.int_enable, (uint32_t)0xffffffff);
    cv.prepare();

    // GTOA runtime
    gtoa_rt& act_rt(*create(dmalloc, artpars));
    gtoa_rt_impl_spec* artp;
    align_malloc(artp);
    mem_write(&artp->mmio, &args);
    mem_write(&artp->ctrl, (uint32_t)(1 | (1 << 16)));
    mem_write(&artp->id, (int32_t)0);
    act_rt.set_impl_params(*artp);
    act_rt.init_tile_params(*pchan_csm);
    act_rt.set_acc_input0(*ab_csm);
    act_rt.set_output(*l1buf_i_csm);
    mmio_write(&args.int_enable, (uint32_t)0xffffffff);
    act_rt.prepare();

    // Execute: AM-gated (CONV first, wait, then GTOA)
    cv.execute();
    run_cycles(10);
    wait_for(InterruptIDs::CONV);
    mmio_write(&crgs.int_clear, (uint32_t)0xffffffffU);
    plic_clear(InterruptIDs::CONV);

    act_rt.execute();
    run_cycles(10);
    wait_for(InterruptIDs::GTOA);
    mmio_write(&args.int_clear, (uint32_t)0xffffffffU);
    plic_clear(InterruptIDs::GTOA);

    // ====================================================================
    // 5. Copy result to output tensor
    // ====================================================================
    // GTOA output is 5D ixpix_t: oshp=[C, Grp, W, H, D]
    // H=M is our spatial (row) dimension. Data is at W=0.
    // Transpose to [H, C, Grp, W, D], read W=0 for each (H, C).
    {
        auto transposed = l1buf_i.data.transpose({3, 0, 1, 2, 4});
        // transposed shape: [H=M, C=co, Grp=1, W=d2, D=1]
        volatile int8_t* dst = (volatile int8_t*)output.ptr;

        for (aoffset_t h = 0; h < M; h++) {
            for (aoffset_t c = 0; c < co; c++) {
                ixpix_t val = transposed.read({h, c, 0, 0, 0});
                for (aoffset_t x = 0; x < ISIZE && c * ISIZE + x < N; x++)
                    dst[h * N + c * ISIZE + x] = (int8_t)val[x];
            }
        }
        asm volatile("fence rw, rw" ::: "memory");
    }

    // Cleanup
    align_free(impl_cf_csm);
    align_free(l1buf_csm);
    align_free(ab_csm);
    align_free(pchan_csm);
    align_free(l1buf_i_csm);
    align_free(crt);
    align_free(padpos_csm);
    align_free(artp);
    free(pnm);
}
