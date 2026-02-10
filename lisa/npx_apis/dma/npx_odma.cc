/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include "dma/dma.h"

#include "npx_apis/tensor_api/tensor_dma.hpp"
#include "npx_apis/npu_idma/tensor_utils.hpp"
#include "npx_apis/utils/plic_utils.hpp"
#include "npx_apis/utils/run_hlapi.hpp"
#include "npx_apis/utils/cln_map.hpp"
#include "npx_apis/utils/npu_mem_utils.hpp"
#include "npx_apis/utils/npu_mem_map_define.hpp"
#include "npx_apis/utils/mem_bases.hpp"

using namespace npu;
using namespace tensor::v200;
using namespace npu_dma;

namespace {
class ODMA {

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
  tensor_t<pix_t, 4, buffer_t> *p_vmftns = nullptr;
  tensor_t<pix_t, 4, buffer_t> *p_vmtns = nullptr;
  tensor_t<pix_t, 4, buffer_t> *p_xmftns = nullptr;
  tensor_t<pix_t, 4, buffer_t> *p_xmtns = nullptr;

  ODMA(shape<4> src_fshp, shape<4> src_cshp, shape<4> src_pos, uint64_t src_addr,
       shape<4> xm_fshp, shape<4> xm_cshp, shape<4> xm_pos, uint64_t dst_addr)
      : src_shape(src_fshp), src_sub_shape(src_cshp), src_pos(src_pos),
        src_addr(src_addr), dst_shape(xm_fshp), dst_sub_shape(xm_cshp),
        dst_pos(xm_pos), dst_addr(dst_addr) {

    // Source: on-chip memory (VM or AM)
    src_buf_host.set_base(reinterpret_cast<pix_t *>(src_addr));
    src_buf_host.set_size(get_shape_size(src_fshp));

    // Destination: external memory (XM)
    dst_buf_host.set_base(reinterpret_cast<pix_t *>(dst_addr));
    dst_buf_host.set_size(get_shape_size(xm_fshp));
  }

  dma_params_impl_main gen_hlapi() {
    dma_params_impl_main pr;

    // Source tensor in on-chip memory (VM/AM)
    p_vmftns = new tensor_t<pix_t, 4, buffer_t>(src_buf_host, src_shape);
    p_vmtns = new tensor_t<pix_t, 4, buffer_t>(
        p_vmftns->slice(src_pos, src_sub_shape));

    // Destination tensor in XM
    p_xmftns = new tensor_t<pix_t, 4, buffer_t>(dst_buf_host, dst_shape);
    p_xmtns = new tensor_t<pix_t, 4, buffer_t>(
        p_xmftns->slice(dst_pos, dst_sub_shape));

    dma_params<buffer_t> pars;
    dma_params_impl_spec ipars = dma_impl_odma;
    pars.set_impl_params(ipars);

    // oDMA: source is on-chip (VM/AM), destination is XM
    pars.set_src(*p_vmtns);
    pars.set_dst(*p_xmtns);

    pars.get_rt_params(pr);
    return pr;
  }
};
} // namespace

namespace lisa {

void tensor_store(shape<4> src_fshp, shape<4> src_cshp, shape<4> src_pos,
                  uint64_t src_addr, shape<4> xm_fshp, shape<4> xm_cshp,
                  shape<4> xm_pos, uint64_t dst_addr) {

  // create odma object
  ODMA *odma_inst = new ODMA(src_fshp, src_cshp, src_pos, src_addr,
                             xm_fshp, xm_cshp, xm_pos, dst_addr);

  // generate hlapi
  dma_params_impl_main dma_hlapi = odma_inst->gen_hlapi();

  // run hlapi
  mem_alloc_t *dmalloc =
      new mem_alloc_t((uint64_t)get_fast_dccm_base(), 0x10000);
  dma_rt &rt(*create(*dmalloc, dma_hlapi));
  run_dma_hlapi(&rt, get_mmio_base_odma());
  ctrl_dma_regs<dma_hlapi_t> &regs(
      *reinterpret_cast<npu::ctrl_dma_regs<npu_dma::dma_hlapi_t> *>(
          get_mmio_base_odma()));
  wait_for(InterruptIDs::ODMA);
  mmio_write(&regs.int_clear, (uint32_t)0xffffffffU);
  plic_clear(InterruptIDs::ODMA);
}

} // namespace lisa
