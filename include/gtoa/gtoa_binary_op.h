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
#include "npx_apis/utils/npu_mem_utils.hpp"

namespace tensor::v200 {
// input and output tensor shape from high to low [dep][h][w][grp][chn]
typedef tensor_t<ixpix_t, 5, buffer_t> tensor_gtoa_t;

act_hlapi_t gtoa_binary_op_base(act_dtype_t in0tp, act_dtype_t in1tp,
                                act_dtype_t outtp, tensor_gtoa_t in0,
                                tensor_gtoa_t in1, tensor_gtoa_t out,
                                act_bin_op_t opi, bool sati) {
  // parameters to run-time
  gtoa_act_params_impl_shapes shps; // buffer shapes
  gtoa_params_impl_main rtpars;     // main parameters

  impl_spec_container_t<buffer_t> i0buf;
  impl_spec_container_t<buffer_t> i1buf;
  impl_spec_container_t<buffer_t> outbuf;

  shape<5> shp_in = in0.get_shape();
  bool i0dbl =
      (in0tp == dtype_int16) || (in0tp == dtype_fp16) || (in0tp == dtype_bf16);
  int chn = shp_in[0] * 16 / (i0dbl ? 2 : 1);

  gtoa_binary_mm_params<buffer_t> bin_pars(
      chn, {shp_in[2], shp_in[3], shp_in[4]}, in0tp, in1tp, outtp, opi, sati);

  bin_pars.set_binary_params();
  bin_pars.get_shapes(shps);

  assert(shps.ishape == in0.get_shape());
  assert(shps.i1shape == in1.get_shape());
  assert(shps.oshape == out.get_shape());

  i0buf = impl_spec_container_t<buffer_t>(in0);
  i1buf = impl_spec_container_t<buffer_t>(in1);
  outbuf = impl_spec_container_t<buffer_t>(out);

#if 0
  printf("shps.ishape: [%d, %d, %d, %d, %d]\n", shps.ishape[0], shps.ishape[1],
         shps.ishape[2], shps.ishape[3], shps.ishape[4]);
  printf("shps.oshape: [%d, %d, %d, %d, %d]\n", shps.oshape[0], shps.oshape[1],
         shps.oshape[2], shps.oshape[3], shps.oshape[4]);
#endif

  bin_pars.init_l1_input0(i0buf);
  bin_pars.init_l1_input1(i1buf);
  bin_pars.init_l1_output(outbuf);
  bin_pars.get_rt_params(rtpars);
  return rtpars;
}

// TODO move to common hlapi runner file
int run_hlapi(const act_hlapi_t &hlapi, int32_t id, uint32_t ctrl,
              uint32_t expected_cycles = 0) {
  mem_alloc_t *dmalloc =
      new mem_alloc_t((uint64_t)get_fast_dccm_base(), 0x10000);

  // copy to dm
  gtoa_rt *dm_rt;
  dmalloc->alloc(dm_rt);
  mem_write(&dm_rt->hlapi, hlapi);

  gtoa_rt_impl_spec brt;

  npu::ctrl_dma_regs<npu_act::act_hlapi_t> &args(
      *reinterpret_cast<npu::ctrl_dma_regs<npu_act::act_hlapi_t> *>(
          get_mmio_base_act()));

  mem_write(&brt.id, trace_id_t(id));
  mem_write(&brt.ctrl, ctrl);
  mem_write(&brt.mmio, &args);
  dm_rt->set_impl_params(brt);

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
act_hlapi_t gtoa_binary_op(tensor_gtoa_t in0, tensor_gtoa_t in1,
                           tensor_gtoa_t out, act_bin_op_t opi,
                           bool sati); // undefined

template <>
act_hlapi_t gtoa_binary_op<fp_e5m10_t>(tensor_gtoa_t in0, tensor_gtoa_t in1,
                                       tensor_gtoa_t out, act_bin_op_t opi,
                                       bool sati) {
  return gtoa_binary_op_base(dtype_fp16, dtype_fp16, dtype_fp16, in0, in1, out,
                             opi, sati);
}
template <>
act_hlapi_t gtoa_binary_op<int8_t>(tensor_gtoa_t in0, tensor_gtoa_t in1,
                                   tensor_gtoa_t out, act_bin_op_t opi,
                                   bool sati) {
  return gtoa_binary_op_base(dtype_int8, dtype_int8, dtype_int8, in0, in1, out,
                             opi, sati);
}

template <typename T>
int tensor_binary_op(tensor_t<ixpix_t, 5, buffer_t> tens_in1,
                     tensor_t<ixpix_t, 5, buffer_t> tens_in2,
                     tensor_t<ixpix_t, 5, buffer_t> tens_out, act_bin_op_t opi,
                     bool sati, int32_t id, uint32_t ctrl) {
  auto rt = gtoa_binary_op<T>(tens_in1, tens_in2, tens_out, opi, sati);
  int ret = run_hlapi(rt, id, ctrl, 0);
  return ret;
}

} // namespace tensor::v200

namespace lisa {
using namespace tensor::v200;
template <typename T>
int add(tensor_t<ixpix_t, 5, buffer_t> tens_in1,
        tensor_t<ixpix_t, 5, buffer_t> tens_in2,
        tensor_t<ixpix_t, 5, buffer_t> tens_out) {
  int ret = tensor_binary_op<T>(tens_in1, tens_in2, tens_out, op_fadd, true, 0,
                                1 << 16);
  return ret;
}

template <typename T>
int mul(tensor_t<ixpix_t, 5, buffer_t> tens_in1,
        tensor_t<ixpix_t, 5, buffer_t> tens_in2,
        tensor_t<ixpix_t, 5, buffer_t> tens_out) {
  int ret = tensor_binary_op<T>(tens_in1, tens_in2, tens_out, op_mpy, true, 0,
                                1 << 16);
  return ret;
}
} // namespace lisa
#endif
