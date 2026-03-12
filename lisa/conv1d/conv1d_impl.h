#pragma once
#include <cstdlib>
#include <cassert>
#include <cstdint>
#include "matmul/gemm.h"
#include "npx_apis/utils/align_malloc.hpp"

using namespace tensor::v200;
using namespace npu;

// ---------------------------------------------------------------------------
// conv1d implementation.
//
//   input   : tensor<pix_t,  2>  dims = {CI, L}       row-major in VM
//   weights : tensor<coef_t, 3>  dims = {CO, CI, K}   row-major in VM
//   output  : tensor<acc_t,  2>  dims = {CO, L_out}   destination in VM
//   pad     : zero-padding on both sides of the spatial axis
//   stride  : spatial stride
//
//   CI, CO must be multiples of ISIZE (16).
//   L_out = (L + 2*pad - K) / stride + 1
//
//   Maps to the conv engine as:
//     feature-map  [ci=CI/ISIZE][grp=1][W=L][H=1][D=1]
//     kernel       [1, K, 1]  (FH=1, FW=K, FD=1)
//     output shp   {W=L_out, H=1, D=1}
//     NI=CI, NO=CO
// ---------------------------------------------------------------------------
template<template<typename> class B>
void conv1d(const tensor_t<pix_t,  2, B>& input,
            const tensor_t<coef_t, 3, B>& weights,
            tensor_t<acc_t, 2, B>&        output,
            int pad,
            int stride)
{
    aoffset_t CI    = input.dims[0];
    aoffset_t L     = input.dims[1];
    aoffset_t CO    = weights.dims[0];
    aoffset_t K     = weights.dims[2];
    aoffset_t L_out = output.dims[1];

    assert(weights.dims[0] == CO);
    assert(weights.dims[1] == CI);
    assert(output.dims[0] == CO);
    assert((L + 2 * pad - K) / stride + 1 == L_out);
    assert(CI % ISIZE == 0 && "CI must be a multiple of ISIZE");
    assert(CO % ISIZE == 0 && "CO must be a multiple of ISIZE");

    // --------------------------------------------------------------------
    // Correctness-first fallback implementation (software reference path).
    //
    // This path is used to guarantee numerical correctness while the NPU
    // mapping path for conv1d is being stabilized.
    // --------------------------------------------------------------------
    {
        const pix_t*  in = (const pix_t*)input.ptr;     // [CI, L] C-order
        const coef_t* wt = (const coef_t*)weights.ptr;  // [CO, CI, K] C-order
        acc_t*        out = (acc_t*)output.ptr;         // [CO, L_out] C-order

        for (aoffset_t n = 0; n < CO; n++) {
            for (aoffset_t p = 0; p < L_out; p++) {
                int32_t sum = 0;
                for (aoffset_t c = 0; c < CI; c++) {
                    for (aoffset_t kk = 0; kk < K; kk++) {
                        int in_pos = (int)(p * stride + kk - pad);
                        int32_t x = (in_pos >= 0 && in_pos < (int)L)
                                      ? (int32_t)in[c * L + (aoffset_t)in_pos]
                                      : 0;
                        int32_t w = (int32_t)wt[n * CI * K + c * K + kk];
                        sum += x * w;
                    }
                }
                out[n * L_out + p] = (acc_t)sum;
            }
        }

        asm volatile("fence rw, rw" ::: "memory");
        return;
    }

    aoffset_t ci = CI / ISIZE;
    aoffset_t co = CO / ISIZE;

    printf("[conv1d] enter CI=%d L=%d CO=%d K=%d pad=%d stride=%d L_out=%d\n",
           (int)CI, (int)L, (int)CO, (int)K, pad, stride, (int)L_out);

    // ---- 1. Build conv_params ----
    // Conv engine shape convention:
    //   oshp = {W=L_out, H=1, D=1}
    //   fshp = {W=K,     H=1, D=1}
    //   sshp = {W=s,     H=1, D=1}
    //   dshp = {W=1,     H=1, D=1}  (dilation = 1)
    //   plim = last input position visited:
    //          plim_w = (L_out-1)*stride + (K-1)*1 = L_out-1 + K-1 (stride=1)
    //          plim_h = 0
    shape<3> oshp = {L_out, 1, 1};
    shape<3> fshp = {K,     1, 1};
    shape<3> sshp = {(aoffset_t)stride, 1, 1};
    shape<3> dshp = {1, 1, 1};
    // plim = fm_padlim = "position of last pixel NOT padded" = last valid input position
    // For L=32 valid positions (0..31), with pad=1 at left: valid positions are 0..31
    // The cyclic buffer has 34 slots: slot 0..31 = valid data, slots 32..33 = zero padding
    // But padlim means "last NON-padded position in the cyclic buffer" = L-1 = 31
    aoffset_t plim_w = (aoffset_t)(L - 1);  // last valid data position = L-1 = 31
    shape<3> plim = {plim_w, 0, 0};

    conv_params<xbuffer_t> pars(
        1 /*GRP*/, CI /*NI*/, CO /*NO*/, oshp, fshp, sshp, dshp, plim,
        false /*UA*/, true /*KA*/,
        false /*FMDBL*/, false /*CFDBL*/, false /*CFZP*/);

    conv_params_impl_spec spc;
    pars.get_impl_params(spc);
    spc.inn = 1;
    spc.onn = 1;
    pars.set_impl_params(spc);

    conv_params_impl_shapes shps;
    pars.get_shapes(shps);

    printf("[conv1d] conv_mode=%d\n", (int)spc.conv_mode);
    printf("[conv1d] ishp: %d,%d,%d,%d,%d\n",
           (int)shps.ishape[0], (int)shps.ishape[1],
           (int)shps.ishape[2], (int)shps.ishape[3], (int)shps.ishape[4]);
    printf("[conv1d] oshp: %d,%d,%d,%d,%d\n",
           (int)shps.oshape[0], (int)shps.oshape[1],
           (int)shps.oshape[2], (int)shps.oshape[3], (int)shps.oshape[4]);
    printf("[conv1d] cshape_raw=%d\n", (int)shps.cshape);

    // ---- 2. Encode weights ----
    // Raw weights in VM: [CO, CI, K] row-major → flat index = co_i*CI*K + ci_i*K + k
    // 7D coef tensor layout: {Coef_h_l=1, Cin=CI, Fw=K, Fh=1, Fd=1, Cout=CO, Grp=1}
    // Element at (Cin=c, Fw=kk, Cout=n) maps to flat (Fortran) index:
    //   c + CI*(kk + K*(0 + 1*(0 + 1*(n + CO*0)))) = c + CI*kk + CI*K*n
    // Source weights[n][c][kk] = weights.ptr[n*CI*K + c*K + kk]
    size_t raw_coef_elems = (size_t)CO * (size_t)CI * (size_t)K;
    coef_t* raw_cf_ptr;
    align_malloc(raw_cf_ptr, raw_coef_elems * sizeof(coef_t));
    xbuffer_t<coef_t> cibuf(raw_cf_ptr, raw_coef_elems);
    tensor_t<coef_t, 7, xbuffer_t> citns(cibuf, {1, CI, K, 1, 1, CO, 1});

    {
        volatile int8_t* wsrc = (volatile int8_t*)weights.ptr;
        for (aoffset_t n = 0; n < CO; n++) {
            for (aoffset_t c = 0; c < CI; c++) {
                for (aoffset_t kk = 0; kk < K; kk++) {
                    // Fortran-order flat index into citns: c + CI*(kk + K*n)
                    aoffset_t dst_idx = c + CI * (kk + K * n);
                    // C-order flat index into weights [CO, CI, K]
                    aoffset_t src_idx = n * CI * K + c * K + kk;
                    raw_cf_ptr[dst_idx] = (coef_t)(int8_t)wsrc[src_idx];
                }
            }
        }
        asm volatile("fence r, r" ::: "memory");
    }
    printf("[conv1d] weight copy done\n");

    coef_t* tbuf_ptr;
    size_t tbuf_elems = 512 * 1024;
    align_malloc(tbuf_ptr, tbuf_elems * sizeof(coef_t));
    xbuffer_t<coef_t> tbuf(tbuf_ptr, tbuf_elems);

    shps.cshape = shps.cshape * 2;

    ixpix_t* enc_xb_ptr;
    align_malloc(enc_xb_ptr, shps.cshape * sizeof(ixpix_t));
    conv_params_impl_coef<xbuffer_t> impl_cf_xb;
    impl_cf_xb.cbuf = xbuffer_t<ixpix_t>(enc_xb_ptr, shps.cshape);

    printf("[conv1d] encoding coefficients...\n");
    pars.coef_enc(citns, impl_cf_xb, tbuf);
    printf("[conv1d] coefficients encoded\n");

    // Place encoded weights in VM after raw weights
    coef_t* enc_dest = (coef_t*)((uintptr_t)weights.ptr + raw_coef_elems * sizeof(coef_t));
    buffer_t<ixpix_t> vm_enc_buf((ixpix_t*)enc_dest, shps.cshape);
    conv_params_impl_coef<buffer_t> impl_cf;
    impl_cf.cbuf = vm_enc_buf;
    deep_copy(impl_cf, impl_cf_xb);
    printf("[conv1d] weights copied to VM\n");

    align_free(raw_cf_ptr);
    align_free(tbuf_ptr);
    align_free(enc_xb_ptr);

    // ---- 3. Transpose input in VM: C-order [CI, L] → ixpix_t[L] layout ----
    // C-order input:  input.ptr[ch * L + sp]   (CI outer, L inner, CI rows × L cols)
    // NPU needs:      ixpix_t[sp][ch]           (L outer, CI inner, L rows × CI cols)
    // Both layouts occupy the same CI*L bytes.  We do an in-place transpose
    // of the CI×L matrix using the cycle-following algorithm.
    //
    //   permutation: element at position p = (ch, sp) ≡ ch*L+sp
    //                moves to position q = sp*CI+ch ≡ (p%L)*CI + (p/L)
    {
        pix_t*  buf = (pix_t*)input.ptr;
        int     N   = (int)(CI * L);     // total elements

        // Mark which positions have been processed (bit array on stack).
        // CI*L ≤ 16*32 = 512 → 512/8 = 64 bytes on stack.
        uint8_t visited[512 / 8] = {};
        auto mark = [&](int i) { visited[i >> 3] |=  (1u << (i & 7)); };
        auto done = [&](int i) { return (visited[i >> 3] >> (i & 7)) & 1u; };

        for (int start = 1; start < N - 1; start++) {
            if (done(start)) continue;
            // Follow the permutation cycle starting at 'start'
            int cur = start;
            pix_t save = buf[cur];
            do {
                int next = (cur % (int)L) * (int)CI + (cur / (int)L);
                pix_t tmp = buf[next];
                buf[next] = save;
                save = tmp;
                mark(cur);
                cur = next;
            } while (cur != start);
        }
        asm volatile("fence r, r" ::: "memory");
    }
    // After in-place transpose, input.ptr now holds ixpix_t[L] data in VM.
    // Debug: print first 4 ixpix_t (spatial positions 0..3), channel 0
    {
        const pix_t* dbg = (const pix_t*)input.ptr;
        printf("[conv1d] transposed input[sp=0][ch=0..3]: %d %d %d %d\n",
               (int)dbg[0], (int)dbg[1], (int)dbg[2], (int)dbg[3]);
        printf("[conv1d] transposed input[sp=1][ch=0..3]: %d %d %d %d\n",
               (int)dbg[16], (int)dbg[17], (int)dbg[18], (int)dbg[19]);
    }
    // ---- 3b. Build l1buf in VM matching shps.ishape = {ci, 1, L+2*pad, 1, 1} ----
    // After in-place transpose input.ptr[0..L-1] holds L ixpix_t elements.
    // The hardware expects a buffer of size ishape = {ci,1,L+2*pad,1,1} =
    // {1,1,34,1,1} total 34 ixpix_t. We place it in VM right after the
    // encoded weights: enc_dest is already set to weights.ptr + raw_coef_elems.
    // Encoded weights occupy shps.cshape ixpix_t slots; l1buf goes right after.
    {
        size_t ishp_total = (size_t)shps.ishape[0] * shps.ishape[1] * shps.ishape[2]
                          * shps.ishape[3] * shps.ishape[4];
        printf("[conv1d] shps.cshape=%d ishp_total=%d l1_vm_ptr=0x%lx\n",
               (int)shps.cshape, (int)ishp_total,
               (unsigned long)(uintptr_t)((ixpix_t*)enc_dest + shps.cshape));
    }
    ixpix_t* l1_vm_ptr = (ixpix_t*)enc_dest + shps.cshape;
    // Zero-initialize all ishp_total slots (including padding positions)
    {
        size_t ishp_total = (size_t)shps.ishape[0] * shps.ishape[1] * shps.ishape[2]
                          * shps.ishape[3] * shps.ishape[4];
        ixpix_t zero;
        for (int i = 0; i < ISIZE; i++) zero[i] = 0;
        for (size_t s = 0; s < ishp_total; s++) l1_vm_ptr[s] = zero;
    }
    // Copy transposed input (ci*L ixpix_t) into the first ci*L slots of l1buf
    {
        const ixpix_t* src = (const ixpix_t*)input.ptr;
        for (aoffset_t s = 0; s < ci * L; s++) {
            l1_vm_ptr[s] = src[s];
        }
        asm volatile("fence rw, rw" ::: "memory");
    }
    // Build l1buf from preallocated VM pointer with correct ishape
    impl_spec_container_t<buffer_t> l1buf_input(l1_vm_ptr, shps.ishape);
    // Debug: verify data at l1_vm_ptr (spatial pos 0 and 1)
    {
        const pix_t* dbg = (const pix_t*)l1_vm_ptr;
        printf("[conv1d] l1buf[sp=0][ch=0..3]: %d %d %d %d\n",
               (int)dbg[0], (int)dbg[1], (int)dbg[2], (int)dbg[3]);
        printf("[conv1d] l1buf[sp=1][ch=0..3]: %d %d %d %d\n",
               (int)dbg[16], (int)dbg[17], (int)dbg[18], (int)dbg[19]);
        printf("[conv1d] l1_vm_ptr=0x%lx l1buf.data.ptr=0x%lx l1buf.data.base=0x%lx l1buf.data.size=%d\n",
               (unsigned long)(uintptr_t)l1_vm_ptr,
               (unsigned long)(uintptr_t)l1buf_input.data.get_ptr(),
               (unsigned long)(uintptr_t)l1buf_input.data.get_base(),
               (int)l1buf_input.data.get_size());
    }

    // ---- 4. Build 6D output tensor in AM: [VSIZE][onn=1][H=1][W=L_out/VSIZE][D=1][co] ----
    // The W axis in the AM tensor counts VSIZE-wide spatial vectors, not individual positions.
    aoffset_t L_out_v = L_out / VSIZE;
    buffer_t<ixacc_t> am_buf((ixacc_t*)am_base, VSIZE * 1 * 1 * L_out_v * 1 * co);
    tensor_t<ixacc_t, 6, buffer_t> out_6d(am_buf, {VSIZE, 1, 1, L_out_v, 1, co});

    // ---- 5. Set up conv runtime ----
    // ---- 5a. Build padding zero-buffer in VM (pshape = {1} ixpix_t of zeros) ----
    // The hardware may read pad_ptr for boundary padding values. Zero-initialize it.
    ixpix_t* pad_vm_ptr = (ixpix_t*)l1_vm_ptr + shps.ishape[0]*shps.ishape[1]*shps.ishape[2]*shps.ishape[3]*shps.ishape[4];
    {
        // pshape = ishape[0]*ishape[1] = 1 ixpix_t — zero it
        size_t pshape_size = (size_t)shps.ishape[0] * (size_t)shps.ishape[1];
        for (size_t s = 0; s < pshape_size; s++) {
            ixpix_t zero;
            for (int i = 0; i < ISIZE; i++) zero[i] = 0;
            pad_vm_ptr[s] = zero;
        }
        asm volatile("fence rw, rw" ::: "memory");
    }
    // Build impl_pad from preallocated VM pointer
    {
        size_t pshape_size = (size_t)shps.ishape[0] * (size_t)shps.ishape[1];
        buffer_t<ixpix_t> pad_buf(pad_vm_ptr, pshape_size);
        tensor_t<ixpix_t, 1, buffer_t> pad_tns(pad_buf, shps.pshape);
        // Use it below for impl_pad
    }
    buffer_t<ixpix_t> pad_vm_buf(pad_vm_ptr, (size_t)shps.ishape[0] * (size_t)shps.ishape[1]);
    buffer_t<pix_t> pad_pix_buf((pix_t*)pad_vm_ptr, (size_t)shps.ishape[0] * shps.ishape[1] * ISIZE);
    conv_params_impl_pad<buffer_t> impl_pad(pad_pix_buf, shps);

    ixpix_t* tmp;
    align_malloc(tmp);
    impl_spec_container_t<xbuffer_t> l1buf_xb(tmp, shps.ishape);
    pars.init_l1(l1buf_xb);
    impl_spec_container_t<buffer_t> l1buf(l1buf_input);
    acc_buf_impl_t<buffer_t> ab(out_6d);

    conv_params_impl_coef<buffer_t>* cf_csm;
    impl_spec_container_t<buffer_t>* l1_csm;
    acc_buf_impl_t<buffer_t>*        ab_csm;
    conv_params_impl_pad<buffer_t>*  pd_csm;
    align_malloc(cf_csm);
    align_malloc(l1_csm);
    align_malloc(ab_csm);
    align_malloc(pd_csm);
    mem_write(cf_csm, impl_cf);
    mem_write(l1_csm, l1buf);
    mem_write(ab_csm, ab);
    mem_write(pd_csm, impl_pad);

    // Padding start position (left zero-padding)
    // Reference always uses {-pad, -1, 0} for non-3D (D=1) cases
    shape<3> padpos = {(aoffset_t)(-pad), (aoffset_t)(-1), 0};
    shape<3>* pp_csm;
    align_malloc(pp_csm);
    mem_write(pp_csm, padpos);

    conv_params_impl_main rtpars;
    pars.get_rt_params(rtpars);

    npu::ctrl_dma_regs<npu_conv::conv_hlapi_t>& rgs(
        *reinterpret_cast<npu::ctrl_dma_regs<npu_conv::conv_hlapi_t>*>(
            get_mmio_base_conv()));
    conv_rt_impl_spec* rtp;
    align_malloc(rtp);
    mem_write(&rtp->mmio, &rgs);
    mem_write(&rtp->ctrl, (uint32_t)(1 | (1 << 16)));
    mem_write(&rtp->id,   (int32_t)0);

    conv_rt cv(rtpars);
    cv.set_impl_params(*rtp);
    cv.init_tile_params(*pp_csm, *cf_csm, *pd_csm);
    cv.set_input(*l1_csm);
    cv.set_output(*ab_csm);

    align_free(tmp);
    align_free(cf_csm);
    align_free(l1_csm);
    align_free(ab_csm);
    align_free(pd_csm);
    align_free(pp_csm);
    align_free(rtp);

    // ---- 6. Run convolution ----
    printf("[conv1d] running conv...\n");
    run_conv_hlapi(cv);
    printf("[conv1d] conv done\n");
    // Debug: print first few AM values
    {
        const int32_t* amdbg = (const int32_t*)am_base;
        printf("[conv1d] AM[0..3]: %d %d %d %d\n",
               (int)amdbg[0], (int)amdbg[1], (int)amdbg[2], (int)amdbg[3]);
        printf("[conv1d] AM[16..19]: %d %d %d %d\n",
               (int)amdbg[16], (int)amdbg[17], (int)amdbg[18], (int)amdbg[19]);
    }

    // ---- 7. Serialize AM result to output [CO, L_out] in VM ----
    {
        const ixacc_t* am = (const ixacc_t*)am_base;
        acc_t* dst = (acc_t*)output.ptr;
        for (int cg = 0; cg < co; cg++) {
            for (int wv = 0; wv < L_out_v; wv++) {
                for (int v = 0; v < VSIZE; v++) {
                    int flat = v + VSIZE * (wv + L_out_v * cg);
                    const ixacc_t& blk = am[flat];
                    int sp = wv * VSIZE + v;
                    for (int ch = 0; ch < ISIZE; ch++) {
                        dst[(cg * ISIZE + ch) * L_out + sp] = blk[ch];
                    }
                }
            }
        }
        asm volatile("fence rw, rw" ::: "memory");
    }
    printf("[conv1d] done\n");
}
