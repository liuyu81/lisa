#include "lisa.h"


static pix_t xmImg[] = {
    #include "xmImg.mhex"
};

static pix_t vmImg[] = {
    #include "vmImg.mhex"
};

void runtime(void * hlapi, pix_t *input_data, uint64_t src_mem_addr, uint32_t length){
    // The idma engine doesnot read ddr from dcache, so has to make the memcpy dst
    // address uncached
    volatile int8_t *d = reinterpret_cast< volatile int8_t *>(src_mem_addr);
    int8_t *s = reinterpret_cast<int8_t *>(input_data);

    for (int i = 0; i < length; i++) {
      *d++ = *s++;
    }

    // run hlapi
    printf("runtime: creating alloc\n"); fflush(stdout);
    mem_alloc_t* dmalloc = new mem_alloc_t((uint64_t)get_fast_dccm_base(), 0x10000);
    printf("dmalloc ptr: %p\n", dmalloc); fflush(stdout);

    dma_params_impl_main* params = reinterpret_cast<dma_params_impl_main*>(hlapi);
    
    printf("runtime: creating rt\n"); fflush(stdout);
    dma_rt& rt(*create(*dmalloc, *params));
    
    printf("runtime: running hlapi\n"); fflush(stdout);
    run_hlapi(&rt, get_mmio_base_idma());
    printf("HLAPI executed\n");
    ctrl_dma_regs<dma_hlapi_t>& regs(*reinterpret_cast<npu::ctrl_dma_regs<npu_dma::dma_hlapi_t>*>(get_mmio_base_idma()));
    wait_for(InterruptIDs::IDMA);
    mmio_write(&regs.int_clear, (uint32_t)0xffffffffU);
    plic_clear(InterruptIDs::IDMA);
}

int main() 
{
    printf("enable PLIC\n");
    enable_plic();
    // define idma parameters {Channel, Column, Row, Depth}
    shape<4> xm_fshp{32, 8, 4, 4}; 
    shape<4> xm_cshp{32, 4, 1, 1}; 
    shape<4> xm_pos{0, 0, 0, 0}; 

    shape<4> vm_fshp{32, 8, 4, 4}; 
    shape<4> vm_cshp{32, 4, 1, 1}; 
    shape<4> vm_pos{0, 0, 0, 0}; 
    uint64_t src_addr = xm_base;
    uint64_t vm_base = (uint64_t)get_slice_vm_base(); // Defined locally
    uint64_t dst_addr = vm_base;
    uint32_t src_size = get_shape_size(xm_fshp);

    // create idma object
    IDMA* idma_inst = new IDMA(xm_fshp, xm_cshp, xm_pos, src_addr,
                               vm_fshp, vm_cshp, vm_pos, dst_addr);
    printf("idma object created\n");
    fflush(stdout);

    // generate hlapi
    dma_params_impl_main dma_hlapi = idma_inst->gen_hlapi();
    printf("HLAPI generated\n");
    fflush(stdout);

    // runtime
    runtime(&dma_hlapi, xmImg, src_addr, src_size);

    // verify output
    printf("Verifying Data...\n");
    // tensor_t<pix_t,4,buffer_t> dtns = idma_inst->get_dst_tensor();
    // tensor_iterator_t<pix_t,4> it(dtns);
    pix_t *dst_ptr = (pix_t *)dst_addr;
    int i = 0;
    bool mismatch = false;
    uint32_t total_elements = get_shape_size(vm_cshp);
    
    for (i = 0; i < total_elements; i++) {
        pix_t act = dst_ptr[i];
        pix_t ref = vmImg[i]; 
        
        if (i < 16) { 
            printf("Index %d: VM=%d, XM=%d\n", i, (int)act, (int)ref);
            fflush(stdout);
        }
        
        if (act != ref) {
            mismatch = true;
            printf("Mismatch at %d: exp %d got %d\n", i, (int)ref, (int)act);
            fflush(stdout);
        }
    }

    if (!mismatch) {
        printf("Verification PASSED: VM data matches XM data.\n");
        fflush(stdout);
    } else {
        printf("Verification FAILED.\n");
        fflush(stdout);
    }

    // exit
    set_sim_finish_flag(0);
}