/*
 * gtoa_binary_op.hpp
 *
 * File defining gtoa binary operations
 *
 */
#ifndef _GTOA_BINARY_OP_HPP_
#define _GTOA_BINARY_OP_HPP_
#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"
#include "npx_apis/tensor_api/tensor_gtoa.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_binary_mm.hpp"
#include "npx_apis/utils/plic_utils.hpp"

namespace tensor::v200 {
gtoa_rt gtoa_binary_op(shape<4> ishape, act_dtype_t in0tp, act_dtype_t in1tp,
                       act_dtype_t outtp, act_bin_op_t opi, bool sati,
                       uint32_t in0_ptr, uint32_t in1_ptr, uint32_t out_ptr,
                       int32_t id, uint32_t ctrl) {
  // parameters to run-time
  gtoa_act_params_impl_shapes shps; // buffer shapes
  gtoa_params_impl_main rtpars;     // main parameters

  impl_spec_container_t<xbuffer_t> i0buf_xb;
  impl_spec_container_t<buffer_t> i0buf;
  impl_spec_container_t<xbuffer_t> i1buf_xb;
  impl_spec_container_t<buffer_t> i1buf;
  impl_spec_container_t<xbuffer_t> outbuf_xb;
  impl_spec_container_t<buffer_t> outbuf;
  impl_spec_container_t<buffer_t> *i0buf_csm;
  impl_spec_container_t<buffer_t> *i1buf_csm;
  impl_spec_container_t<buffer_t> *outbuf_csm;

  mem_alloc_t *xmalloc;
  mem_alloc_t *in0_vmalloc;
  mem_alloc_t *in1_vmalloc;
  mem_alloc_t *out_vmalloc;

#ifdef RTL_ARC
  uint64_t vm_base = (uint64_t)get_slice_vm_base();
  uint64_t xm_base = (uint64_t)0x1000000;
#else
  uint64_t vm_base = reinterpret_cast<uint64_t>(aligned_alloc(ONEMB, ONEMB));
  uint64_t xm_base = reinterpret_cast<uint64_t>(aligned_alloc(ONEMB, ONEMB));
#endif

  xmalloc = new mem_alloc_t(xm_base, 0x1000000);
  in0_vmalloc = new mem_alloc_t(vm_base + in0_ptr, 0x100000);
  in1_vmalloc = new mem_alloc_t(vm_base + in1_ptr, 0x100000);
  out_vmalloc = new mem_alloc_t(vm_base + out_ptr, 0x100000);

  gtoa_binary_mm_params<xbuffer_t> bin_pars(
      ishape[1], {ishape[3], ishape[2], 1}, in0tp, in1tp, outtp, opi, sati);

  bin_pars.set_binary_params();
  bin_pars.get_shapes(shps);

  i0buf_xb = impl_spec_container_t<xbuffer_t>(*xmalloc, shps.ishape);
  i0buf = impl_spec_container_t<buffer_t>(*in0_vmalloc, shps.ishape);
  i1buf_xb = impl_spec_container_t<xbuffer_t>(*xmalloc, shps.i1shape);
  i1buf = impl_spec_container_t<buffer_t>(*in1_vmalloc, shps.i1shape);
  outbuf_xb = impl_spec_container_t<xbuffer_t>(*xmalloc, shps.oshape);
  outbuf = impl_spec_container_t<buffer_t>(*out_vmalloc, shps.oshape);

  printf("shps.ishape: [%d, %d, %d, %d, %d]\n", shps.ishape[0], shps.ishape[1],
         shps.ishape[2], shps.ishape[3], shps.ishape[4]);
  printf("shps.oshape: [%d, %d, %d, %d, %d]\n", shps.oshape[0], shps.oshape[1],
         shps.oshape[2], shps.oshape[3], shps.oshape[4]);

  bin_pars.init_l1_input0(i0buf_xb);
  bin_pars.init_l1_input1(i1buf_xb);
  bin_pars.init_l1_output(outbuf_xb);
  copy(i0buf, i0buf_xb);
  copy(i1buf, i1buf_xb);
  copy(outbuf, outbuf_xb);
  bin_pars.get_rt_params(rtpars);

  xmalloc->alloc(i0buf_csm);
  xmalloc->alloc(i1buf_csm);
  xmalloc->alloc(outbuf_csm);

  mem_write(i0buf_csm, i0buf);
  mem_write(i1buf_csm, i1buf);
  mem_write(outbuf_csm, outbuf);

  gtoa_rt bin_rt(rtpars);
  gtoa_rt_impl_spec *brt;
  xmalloc->alloc(brt);

  npu::ctrl_dma_regs<npu_act::act_hlapi_t> &args(
      *reinterpret_cast<npu::ctrl_dma_regs<npu_act::act_hlapi_t> *>(
          get_mmio_base_act()));

  mem_write(&brt->id, trace_id_t(id));
  mem_write(&brt->ctrl, ctrl);
  mem_write(&brt->mmio, &args);

  bin_rt.set_impl_params(*brt);
  bin_rt.set_input0(*i0buf_csm);
  bin_rt.set_input1(*i1buf_csm);
  bin_rt.set_output(*outbuf_csm);

  return bin_rt;
}

// TODO move to common hlapi runner file
int run_hlapi(const gtoa_rt &rt, uint32_t expected_cycles = 0) {
  mem_alloc_t *dmalloc =
      new mem_alloc_t((uint64_t)get_fast_dccm_base(), 0x10000);

  // copy to dm
  gtoa_rt *dm_rt;
  dmalloc->alloc(dm_rt);
  mem_write(dm_rt, rt);

  // enable interrupts
  mmio_write(&dm_rt->mmio->int_enable, (uint32_t)0xffffffff);

  // prefetch and execute
  dm_rt->prepare();
  dm_rt->execute();

  // wait for completion
  int ret = wait_for(InterruptIDs::GTOA);

  if (ret == 0) {
    // clear interrupts
    mmio_write(&dm_rt->mmio->int_clear, (uint32_t)0xffffffff);
    plic_clear(InterruptIDs::GTOA);

    // read used cycles
    uint32_t count = mmio_read(&dm_rt->hlapi.io.count);
    uint32_t used_cycles = count >> 16;
    if (expected_cycles != 0 && (used_cycles - expected_cycles) > 36) {
      printf("Used cycles is not exptected: %lu > %ld\n", used_cycles,
             expected_cycles);
      ret = -3;
    }
  } else {
    printf("Waiting for the interrupt timed out\n");
  }
  return ret;
}

template <typename T>
int tensor_binary_op(tensor_t<T, 4, xbuffer_t> tens_in1,
                     tensor_t<T, 4, xbuffer_t> tens_in2,
                     tensor_t<T, 4, xbuffer_t> tens_out) {
#ifdef RTL_ARC
  uint64_t vm_base = (uint64_t)get_slice_vm_base();
#else
  uint64_t vm_base = reinterpret_cast<uint64_t>(aligned_alloc(ONEMB, ONEMB));
#endif

  mem_alloc_t *vm = new mem_alloc_t(vm_base, 0x1000000);

  auto shp_in = tens_in1.get_shape();
  auto shp_out = tens_out.get_shape();

  const uint32_t in1_ptr = 0;
  const uint32_t in2_ptr = get_shape_size(shp_in) * sizeof(T);
  const uint32_t out_ptr = get_shape_size(shp_in) * sizeof(T) * 2;

  buffer_t<T> buf_dev_in1;
  buffer_t<T> buf_dev_in2;
  vm->alloc(buf_dev_in1, in1_ptr, get_shape_size(shp_in) * sizeof(T));
  vm->alloc(buf_dev_in2, in2_ptr, get_shape_size(shp_in) * sizeof(T));

  buffer_t<T> buf_dev_out;
  vm->alloc(buf_dev_out, out_ptr, get_shape_size(shp_out) * sizeof(T));

  // copy to device
  tens_in1.get_buffer().deep_copy(buf_dev_in1);
  tens_in2.get_buffer().deep_copy(buf_dev_in2);

  // run tensor add
  // TODO make gtoa_binary_op support template type
  auto rt = gtoa_binary_op(shp_in, dtype_fp16, dtype_fp16, dtype_fp16, op_fadd,
                           true, in1_ptr, in2_ptr, out_ptr, 0, 1 << 16);
  int ret = run_hlapi(rt, 0);

  // copy to host
  auto buf_out = tens_out.get_buffer();
  buf_dev_out.deep_copy(buf_out);
  return ret;
}

} // namespace tensor::v200

namespace lisa {
using namespace tensor::v200;
typename tensor::v200::fp_e5m10_t fp16_t;

template <typename T> int add(T *in1, T *in2, T *out, size_t N) {
  const int batch = 1;
  const int channel = N / 8;
  const int height = 1;
  const int width = 8;

  // BCHW input shape
  const shape<4> shp_in{batch, channel, height, width};
  const shape<4> shp_out{batch, channel, height, width};

  xbuffer_t<T> buf_in1(in1, get_shape_size(shp_in) * sizeof(T));
  xbuffer_t<T> buf_in2(in2, get_shape_size(shp_in) * sizeof(T));

  tensor_t<T, 4, xbuffer_t> tens_in1(buf_in1, shp_in);
  tensor_t<T, 4, xbuffer_t> tens_in2(buf_in2, shp_in);
  xbuffer_t<T> buf_out(out, get_shape_size(shp_out) * sizeof(T));
  tensor_t<T, 4, xbuffer_t> tens_out(buf_out, shp_out);

  int ret = tensor_binary_op(tens_in1, tens_in2, tens_out);
  return ret;
}
} // namespace lisa
#endif
