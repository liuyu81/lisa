void run_hlapi(dma_rt* rt, void* mmio_base) {
    printf("run_hlapi: start\n"); fflush(stdout);
    dma_rt_impl_spec* rtp = reinterpret_cast<dma_rt_impl_spec*>(0x200000);

    ctrl_dma_regs<dma_hlapi_t>& regs(*reinterpret_cast<npu::ctrl_dma_regs<npu_dma::dma_hlapi_t>*>(mmio_base));
    
    printf("run_hlapi: setting params\n"); fflush(stdout);

    mem_write(&rtp->mmio.d, &regs);        // MMIO base address
    mem_write(&rtp->ctrl, (uint32_t)(1|(1<<16)));  // raise event and interrupt at completion
    mem_write(&rtp->id, (int32_t)0);
    rt->set_impl_params(*rtp);
    

    mmio_write(&regs.int_enable, (uint32_t)0xffffffff);
    run_cycles(1);

    printf("run_hlapi: executing\n"); fflush(stdout);
    rt->execute();
    printf("run_hlapi: executed\n"); fflush(stdout);
}