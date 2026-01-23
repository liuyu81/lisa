#pragma once
#include "npx_apis/tensor_api/tensor_conv.hpp"
#include "npx_apis/utils/mem_bases.hpp"

#include <string.h>

static inline void run_dma_hlapi(dma_rt* rt, void* mmio_base) {
    dma_rt_impl_spec* rtp = reinterpret_cast<dma_rt_impl_spec*>(0x200000);

    ctrl_dma_regs<dma_hlapi_t>& regs(*reinterpret_cast<npu::ctrl_dma_regs<npu_dma::dma_hlapi_t>*>(mmio_base));

    mem_write(&rtp->mmio.d, &regs);        // MMIO base address
    mem_write(&rtp->ctrl, (uint32_t)(1|(1<<16)));  // raise event and interrupt at completion
    mem_write(&rtp->id, (int32_t)0);
    rt->set_impl_params(*rtp);
    

    mmio_write(&regs.int_enable, (uint32_t)0xffffffff);
    run_cycles(1);

    rt->execute();
}


static inline void run_conv_hlapi(conv_rt cv){
    npu::ctrl_dma_regs<npu_conv::conv_hlapi_t> &rgs(
      *reinterpret_cast<npu::ctrl_dma_regs<npu_conv::conv_hlapi_t> *>(get_mmio_base_conv()));
    // copy hlapi to dccm
    memcpy((void *)dm_base, &cv, sizeof(conv_rt));
    // use rt in dccm to trigger
    conv_rt * cv_dm = reinterpret_cast<conv_rt*>(dm_base);
    mmio_write(&rgs.int_enable, (uint32_t)0xffffffffU);
    cv_dm->prepare();
    cv_dm->execute();
    run_cycles(10);

    wait_for(InterruptIDs::CONV);
    mmio_write(&rgs.int_clear, (uint32_t)0xffffffffU);
    plic_clear(InterruptIDs::CONV);
}
