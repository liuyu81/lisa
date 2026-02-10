#pragma once
#include <atomic>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <cstdio>
#include <string.h>
#include "npx_apis/npu_idma/tensor_utils.hpp"
#include "npx_apis/shared/common/tensor_api_impl/tensor_inline.hpp"
#include "npx_apis/utils/plic_utils.hpp"
#include "npx_apis/npu_conv/common/npu_conv_hlapi.hpp"
#include "npx_apis/tensor_api/tensor.hpp"
#include "npx_apis/tensor_api/tensor_conv.hpp"
#include "npx_apis/utils/cln_map.hpp"
#include "npx_apis/utils/npu_mem_map_define.hpp"
#include "npx_apis/utils/mem_bases.hpp"
#include "npx_apis/utils/run_hlapi.hpp"
#include "npx_apis/utils/align_malloc.hpp"


using namespace tensor::v200;
using namespace npu;


class Gemm {

public:
    Gemm(tensor_t<ixpix_t, 5, buffer_t> left, buffer_t<coef_t> right, tensor_t<ixacc_t, 6, buffer_t> output):
        left(left), right(right), output(output)
    {
        // [ci][grp][W][H][D]
        aoffset_t in_depth = left.dims[4], in_height = left.dims[3], in_width = left.dims[2], in_grp = left.dims[1], in_channel = left.dims[0];
        // [VSIZE][onn/msb/lsb][H][W/VSIZE][D][co]
        aoffset_t out_channel = output.dims[5] * ISIZE, out_depth = output.dims[4], out_w_div_vsize = output.dims[3], out_height = output.dims[2];
        assert(output.dims[1] == 1); // onn = 1
        assert(output.dims[0] == 8); // VSIZE = 8

        // 设置卷积参数
        NI = in_channel * ISIZE;
        NO = out_channel;
        aoffset_t wo = (aoffset_t)(out_w_div_vsize * VSIZE);
        oshp = {wo, out_height, out_depth};
        fshp = {1, 1, 1}; // 默认使用1x1x1的卷积
        sshp = {1, 1, 1}; // 默认步长都是1
        dshp = {1, 1, 1}; // 默认没有扩张
        ppos = {0, 0, 0};
        aoffset_t plim_w = (oshp[SPATIAL_W] - 1) * sshp[SPATIAL_W] + (fshp[SPATIAL_W] - 1) * dshp[SPATIAL_W];
        aoffset_t plim_h = (oshp[SPATIAL_H] - 1) * sshp[SPATIAL_H] + (fshp[SPATIAL_H] - 1) * dshp[SPATIAL_H];
        plim = {plim_w, plim_h, 0};
    }

    conv_rt gen_hlapi(){
        // 创建pars
        conv_params<xbuffer_t> pars(
            1 /*GRP*/, NI /*NI*/, NO /*NO*/, oshp /*OSHP*/, fshp /*FSHP*/,
            sshp /*SSHP*/, dshp /*DSHP*/, plim /*PLIM*/, false /*UA*/, true /*KA*/,
            false /*FMDBL*/, false /*CFDBL*/, false /*CFZP*/);
        conv_params_impl_spec spc;
        pars.get_impl_params(spc);
        spc.inn = 1;
        spc.onn = 1;
        pars.set_impl_params(spc);
        pars.get_shapes(shps);

        // print conv meta information
        printf("conv mode: %d\n", (int)spc.conv_mode);
        printf("ishp: %d,%d,%d,%d,%d\n", (int)shps.ishape[0], (int)shps.ishape[1],
                (int)shps.ishape[2], (int)shps.ishape[3], (int)shps.ishape[4]);
        printf("oshp: %d,%d,%d,%d,%d\n", (int)shps.oshape[0], (int)shps.oshape[1],
                (int)shps.oshape[2], (int)shps.oshape[3], (int)shps.oshape[4]);
        printf("NI = %d NO = %d\n", NI, NO);
        printf("oshp: %d,%d,%d\n", oshp[0], oshp[1], oshp[2]);
        printf("fshp: %d,%d,%d\n", fshp[0], fshp[1], fshp[2]);
        printf("dshp: %d,%d,%d\n", dshp[0], dshp[1], dshp[2]);
        printf("sshp: %d,%d,%d\n", sshp[0], sshp[1], sshp[2]);
        printf("plim: %d,%d,%d\n", plim[0], plim[1], plim[2]);
        printf("ppos: %d,%d,%d\n", ppos[0], ppos[1], ppos[2]);
        
        // 初始化pars的l1
        ixpix_t *temp;
        align_malloc(temp);
        l1buf_xb = impl_spec_container_t<xbuffer_t>(temp, shps.ishape);
        pars.init_l1(l1buf_xb);  
        impl_spec_container_t<buffer_t> l1buf = impl_spec_container_t<buffer_t>(left);
        // 初始化coef
        shps.cshape = shps.cshape * 2; // TODO original cshape is not enough
        impl_cf = conv_params_impl_coef<buffer_t>(right, shps);

        // 初始化am
        ab = acc_buf_impl_t<buffer_t>(output);

        // 复制到csm
        align_malloc(impl_cf_csm);
        align_malloc(l1buf_csm);
        align_malloc(ab_csm);
        mem_write(impl_cf_csm, impl_cf);
        mem_write(l1buf_csm, l1buf);
        mem_write(ab_csm, ab);
        
        shape<3> padpos = {0, 0, 0};  // no padding for mamtul
        shape<3> *padpos_csm;
        align_malloc(padpos_csm);
        mem_write(padpos_csm, padpos);
        pars.get_rt_params(rtpars);

        // 创建 conv_rt
        npu::ctrl_dma_regs<npu_conv::conv_hlapi_t> &rgs(*reinterpret_cast<npu::ctrl_dma_regs<npu_conv::conv_hlapi_t> *>(get_mmio_base_conv()));
        conv_rt_impl_spec *rt;
        align_malloc(rt);
        mem_write(&rt->mmio, &rgs);        // MMIO base address
        mem_write(&rt->ctrl, (uint32_t)(1|(1<<16)));  // raise event and interrupt at completion
        mem_write(&rt->id, (int32_t)0);
        conv_rt cv(rtpars);
        cv.set_impl_params(*rt);
        
        // 初始化tile和IO参数
        cv.init_tile_params(*padpos_csm, *impl_cf_csm);
        cv.set_input(*l1buf_csm);
        cv.set_output(*ab_csm);
        
        // 释放指针
        align_free(temp);
        align_free(impl_cf_csm);
        align_free(l1buf_csm);
        align_free(ab_csm);
        align_free(padpos_csm);
        align_free(rt);

        return cv;
    }
private:
    // 使用者的输入参数
    tensor_t<ixpix_t, 5, buffer_t> left;
    buffer_t<coef_t> right;
    tensor_t<ixacc_t,6,buffer_t> output;
    
    // 内部变量
    aoffset_t NI;
    aoffset_t NO;
    shape<3> oshp;
    shape<3> fshp;
    shape<3> dshp;
    shape<3> sshp;
    shape<3> ppos;
    shape<3> plim;

    // 生成hlapi用的参数
    conv_params_impl_shapes shps; // buffer shapes
    conv_params_impl_main rtpars; // main parameters

    conv_params_impl_coef<xbuffer_t> impl_cf_xb;
    conv_params_impl_pad<xbuffer_t> impl_pad_xb;
    impl_spec_container_t<xbuffer_t> l1buf_xb;
    acc_buf_impl_t<xbuffer_t> ab_xb;
    conv_params_impl_coef<buffer_t> impl_cf; // encoded coefficients
    conv_params_impl_pad<buffer_t> impl_pad; // encoded padding
    impl_spec_container_t<buffer_t> l1buf;   // input feature-map in VM
    acc_buf_impl_t<buffer_t> ab;             // output accumulator in AM

    conv_params_impl_coef<buffer_t> *impl_cf_csm; // encoded coefficients
    impl_spec_container_t<buffer_t> *l1buf_csm;   // input feature-map in VM
    acc_buf_impl_t<buffer_t> *ab_csm;             // output accumulator
};


static inline conv_rt gemm(tensor_t<ixpix_t, 5, buffer_t> left, buffer_t<coef_t> right, tensor_t<ixacc_t, 6, buffer_t> output){
    Gemm gemm = Gemm(left, right, output);
    conv_rt hlapi = gemm.gen_hlapi();
    // hlapi_dumper dumper;
    // dumper.dump_conv_hlapi(hlapi.hlapi.i);
    // run_conv_hlapi(hlapi);
    return hlapi;
}

static inline size_t serialize_gemm_output_tensor_to_memory(tensor_t<ixacc_t, 6, buffer_t> output, void * dest){
    size_t real_output_size = tensor::v200::serialize_tensor_to_memory(output.slice({0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 4}), dest);
    return real_output_size;
}