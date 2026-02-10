#pragma once

#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"
#include "npx_apis/tensor_api/tensor_gtoa.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_binary_mm.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_prelu.hpp"
#include "npx_apis/utils/plic_utils.hpp"
#include "npx_apis/utils/align_malloc.hpp"

namespace tensor::v200 {

class GtoaReorder {
public:
    GtoaReorder(act_dtype_t outtp, tensor_t<ixpix_t, 5, buffer_t> out) {
        shape<5> shp_out = out.get_shape();
        shape<3> output_stride = shape<3>({1, 1, 1});
        shape<3> output_shape = shape<3>({shp_out[2], shp_out[3], shp_out[4]});
        NO = shp_out[0] * ISIZE;
        bool streaming = true;
        
        // 1. 初始化
        gtoa_pars = new gtoa_prelu_params<buffer_t>(NO, output_shape, output_stride, dtype_int32, dtype_int8, streaming);
        gtoa_act_params_impl_spec igtoa_pars;
        igtoa_pars.onn = 1;
        gtoa_pars->set_impl_params(igtoa_pars);
        gtoa_pars->get_shapes(shps);

        printf("shps.ishape: [%d, %d, %d, %d, %d]\n", shps.ishape[0], shps.ishape[1], shps.ishape[2], shps.ishape[3], shps.ishape[4]);
        printf("shps.oshape: [%d, %d, %d, %d, %d]\n", shps.oshape[0], shps.oshape[1], shps.oshape[2], shps.oshape[3], shps.oshape[4]);

        // 2. 分配参数 Buffer
        align_malloc(bbuf, NO * sizeof(int32_t));
        align_malloc(psbuf, NO * sizeof(int16_t));
        align_malloc(nsbuf, NO * sizeof(int16_t));
        align_malloc(phbuf, NO * sizeof(uint8_t));
        align_malloc(nhbuf, NO * sizeof(uint8_t));
        align_malloc(asbuf, NO * sizeof(int8_t));

        tensor_t<int32_t, 1, xbuffer_t> bias(bbuf, {NO});
        tensor_t<int16_t, 1, xbuffer_t> posscale(psbuf, {NO});
        tensor_t<int16_t, 1, xbuffer_t> negscale(nsbuf, {NO});
        tensor_t<uint8_t, 1, xbuffer_t> posshift(phbuf, {NO});
        tensor_t<uint8_t, 1, xbuffer_t> negshift(nhbuf, {NO});

        // 3. 填充默认值
        tensor_iterator_t<int32_t, 1, xbuffer_t> biti(bias);
        do { biti.write(0); } while (biti.next());
        
        tensor_iterator_t<int16_t, 1, xbuffer_t> psiti(posscale);
        do { psiti.write(1); } while (psiti.next());
        
        tensor_iterator_t<int16_t, 1, xbuffer_t> nsiti(negscale);
        do { nsiti.write(1); } while (nsiti.next());
        
        tensor_iterator_t<uint8_t, 1, xbuffer_t> phiti(posshift);
        do { phiti.write(0); } while (phiti.next());
        
        tensor_iterator_t<uint8_t, 1, xbuffer_t> nhiti(negshift);
        do { nhiti.write(0); } while (nhiti.next());

        // 4. 准备参数内存 (Xbuffer)
        align_malloc(pchan_data_buf, shps.pshape[0] * sizeof(ixpix_t));
        tensor_t<ixpix_t, 1, xbuffer_t> tns_xb(pchan_data_buf, {shps.pshape[0]});
        pchan_xb.tns = tns_xb;

        // 5. 编码 (Output -> pchan_xb)
        gtoa_pars->param_enc(bias, posscale, negscale, posshift, negshift, pchan_xb);

        // =====================================================================
        // [核心修改] 构造 buffer_t 类型的 pchan_final
        // 既然 pchan_data_buf 已经在内存里了，我们直接用 buffer_t 包装同一个地址
        // =====================================================================
        
        // 1. 获取裸指针 (强转，因为 buffer_t 构造函数需要)
        ixpix_t* raw_ptr = (ixpix_t*)(pchan_data_buf.get_base()); 
        
        // 2. 构造 buffer_t 视图 (不分配新内存，直接指向 pchan_data_buf)
        buffer_t<ixpix_t> buf_vm(raw_ptr, shps.pshape[0] * sizeof(ixpix_t));
        
        // 3. 构造 tensor 视图
        tensor_t<ixpix_t, 1, buffer_t> tns_vm(buf_vm, {shps.pshape[0]});
        
        // 4. 赋值给 pchan_final (这是 buffer_t 类型的对象)
        pchan_final.tns = tns_vm;

        // =====================================================================

        outbuf = impl_spec_container_t<buffer_t>(out);
        gtoa_pars->init_l1(outbuf);
        gtoa_pars->get_rt_params(rtpars);
    }

    act_hlapi_t get_hlapi() { return rtpars; }

    // [修改] 返回 buffer_t 类型的对象引用
    gtoa_params_impl_pchan<buffer_t>& get_pchan() {
        return pchan_final;
    }

    impl_spec_container_t<buffer_t>& get_outbuf() { return outbuf; }

    ~GtoaReorder() {
        if (gtoa_pars) delete gtoa_pars;
        // align_free logic here if needed
    }

private:
    gtoa_prelu_params<buffer_t>* gtoa_pars;
    gtoa_act_params_impl_shapes shps;
    gtoa_params_impl_main rtpars;
    aoffset_t NO;

    xbuffer_t<int32_t> bbuf;
    xbuffer_t<int16_t> psbuf;
    xbuffer_t<int16_t> nsbuf;
    xbuffer_t<uint8_t> phbuf;
    xbuffer_t<uint8_t> nhbuf;
    xbuffer_t<int8_t>  asbuf;

    xbuffer_t<ixpix_t> pchan_data_buf;
    
    // 我们保留两个不同类型的 pchan 对象：
    // pchan_xb 用于 param_enc (输入需要 xbuffer_t)
    // pchan_final 用于 init_tile_params (输入需要 buffer_t)
    gtoa_params_impl_pchan<xbuffer_t> pchan_xb; 
    gtoa_params_impl_pchan<buffer_t>  pchan_final; // <--- 新增这个

    impl_spec_container_t<buffer_t> outbuf;
};

void run_hlapi_conv_gtoa(conv_rt conv_hlapi, GtoaReorder& gtoa_obj, tensor_t<ixpix_t, 5, buffer_t> out){
    npu::ctrl_dma_regs<npu_conv::conv_hlapi_t> &rgs(*reinterpret_cast<npu::ctrl_dma_regs<npu_conv::conv_hlapi_t> *>(get_mmio_base_conv()));
    
    memcpy((void *)dm_base, &conv_hlapi, sizeof(conv_rt));
    conv_rt * cv_dm = reinterpret_cast<conv_rt*>(dm_base);
    mmio_write(&rgs.int_enable, (uint32_t)0xffffffffU);
    cv_dm->prepare();

    mem_alloc_t *dmalloc = new mem_alloc_t((uint64_t)(dm_base + sizeof(conv_rt)), 0x10000);
    gtoa_rt *dm_rt;
    dmalloc->alloc(dm_rt);

    mem_write(&dm_rt->hlapi, gtoa_obj.get_hlapi());
    
    gtoa_rt_impl_spec brt;
    trace_id_t id = 0;
    uint32_t ctrl = 1 << 16;
    npu::ctrl_dma_regs<npu_act::act_hlapi_t> &args(*reinterpret_cast<npu::ctrl_dma_regs<npu_act::act_hlapi_t> *>(get_mmio_base_act()));
    mem_write(&brt.id, id);
    mem_write(&brt.ctrl, ctrl);
    mem_write(&brt.mmio, &args);
    dm_rt->set_impl_params(brt);

    // 这里现在传入的是 buffer_t 类型的引用，编译应该可以通过了
    dm_rt->init_tile_params(gtoa_obj.get_pchan());

    dm_rt->set_output(gtoa_obj.get_outbuf());
    
    mmio_write(&dm_rt->mmio->int_enable, (uint32_t)0xffffffff);
    dm_rt->prepare();

    cv_dm->execute();
    dm_rt->execute();
    
    wait_for(InterruptIDs::CONV);
    wait_for(InterruptIDs::GTOA);
    mmio_write(&rgs.int_clear, (uint32_t)0xffffffffU);
    plic_clear(InterruptIDs::CONV);
    plic_clear(InterruptIDs::GTOA);
}

} // namespace tensor::v200