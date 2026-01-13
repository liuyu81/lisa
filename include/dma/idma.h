#include <iostream>
#include <string.h>
#include "npx_apis/tensor_api/tensor_dma.hpp"
#include "npx_apis/npu_idma/tensor_utils.hpp"
#include "npx_apis/utils/plic_utils.hpp"
#include "npx_apis/utils/run_hlapi.hpp"
using namespace npu;
using namespace tensor::v200;
using namespace npu_dma;
#include "npx_apis/utils/cln_map.hpp"
#include "npx_apis/utils/npu_mem_utils.hpp"
#include "npx_apis/utils/npu_mem_map_define.hpp"
#include "npx_apis/utils/mem_bases.hpp"



class IDMA {
public:
    shape<4> src_shape;
    shape<4> src_sub_shape;
    shape<4> src_pos;
    uint64_t src_addr;

    shape<4> dst_shape;
    shape<4> dst_sub_shape;
    shape<4> dst_pos;
    uint64_t dst_addr;

    buffer_t<pix_t> src_buf_host;
    buffer_t<pix_t> dst_buf_host;

    // Persistent tensor pointers to ensure lifetime covers HLAPI usage
    tensor_t<pix_t,4,buffer_t> p_xmftns;
    tensor_t<pix_t,4,buffer_t> p_xmtns;
    tensor_t<pix_t,4> p_vmftns;
    tensor_t<pix_t,4> p_vmtns;

    IDMA(shape<4> xm_fshp, shape<4> xm_cshp, shape<4> xm_pos, uint64_t src_addr,
         shape<4> vm_fshp, shape<4> vm_cshp, shape<4> vm_pos, uint64_t dst_addr)
        : src_shape(xm_fshp), src_sub_shape(xm_cshp), src_pos(xm_pos), src_addr(src_addr),
          dst_shape(vm_fshp), dst_sub_shape(vm_cshp), dst_pos(vm_pos), dst_addr(dst_addr) {

            src_buf_host.set_base((pix_t*)src_addr);
            src_buf_host.set_size(get_shape_size(xm_fshp));
            dst_buf_host.set_base(reinterpret_cast<pix_t*>(dst_addr));
            dst_buf_host.set_size(get_shape_size(vm_fshp));
        }

    dma_params_impl_main gen_hlapi() {
        dma_params_impl_main pr;

        // Create persistent tensors on heap
        p_xmftns = tensor_t<pix_t,4,buffer_t>(src_buf_host, src_shape);
        p_xmtns = tensor_t<pix_t,4,buffer_t>(p_xmftns.slice(src_pos, src_sub_shape));

        p_vmftns = tensor_t<pix_t,4>(dst_buf_host, dst_shape);
        p_vmtns = tensor_t<pix_t,4>(p_vmftns.slice(dst_pos, dst_sub_shape));

        dma_params<buffer_t> pars;
        dma_params_impl_spec ipars = dma_impl_idma;
        pars.set_impl_params(ipars);

        pars.set_src(p_xmtns);
        pars.set_dst(p_vmtns);

        pars.get_rt_params(pr);
        return pr;
    }
};

void test(int a, int b, int c, int d, int e, int f)
{
    
}

void tensor_copy(shape<4> xm_fshp, shape<4> xm_cshp, shape<4> xm_pos, uint64_t src_addr, shape<4> vm_fshp, int a)
{

}

void tensor_copy(shape<4> xm_fshp, shape<4> xm_cshp, shape<4> xm_pos, uint64_t src_addr,
    shape<4> vm_fshp, shape<4> vm_cshp, shape<4> vm_pos, uint64_t dst_addr) {
    
    // create idma object
    // IDMA idma_inst = IDMA(xm_fshp, xm_cshp, xm_pos, src_addr,
    //                            vm_fshp, vm_cshp, vm_pos, dst_addr);
    // printf("idma object created\n");

    // generate hlapi
    // dma_params_impl_main dma_hlapi = idma_inst.gen_hlapi();
    // printf("HLAPI generated\n");

    // // run hlapi
    // printf("runtime: creating alloc\n");
    // mem_alloc_t* dmalloc = new mem_alloc_t((uint64_t)get_fast_dccm_base(), 0x10000);
    // printf("dmalloc ptr: %p\n", dmalloc);
    
    // printf("runtime: creating rt\n");
    // dma_rt& rt(*create(*dmalloc, dma_hlapi));
    
    // printf("runtime: running hlapi\n");
    // run_dma_hlapi(&rt, get_mmio_base_idma());
    // printf("HLAPI executed\n");
    // ctrl_dma_regs<dma_hlapi_t>& regs(*reinterpret_cast<npu::ctrl_dma_regs<npu_dma::dma_hlapi_t>*>(get_mmio_base_idma()));
    // wait_for(InterruptIDs::IDMA);
    // mmio_write(&regs.int_clear, (uint32_t)0xffffffffU);
    // plic_clear(InterruptIDs::IDMA);

    // clean
    // delete idma_inst;
}