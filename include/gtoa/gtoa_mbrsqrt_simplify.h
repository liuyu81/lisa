/*
 * gtoa_binary_op.hpp
 *
 * File defining gtoa binary operations
 *
 */
#ifndef _GTOA_MBRSQRT_SIMPLIFY_HPP_
#define _GTOA_MBRSQRT_SIMPLIFY_HPP_
#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"
#include "npx_apis/tensor_api/tensor_gtoa.hpp"
#include "npx_apis/tensor_api/mli/tensor_gtoa_mbrsqrt_simplify.hpp"
#include "npx_apis/utils/plic_utils.hpp"

namespace tensor::v200 {
// input and output tensor shape from high to low [dep][h][w][grp][chn]
typedef tensor_t<ixpix_t, 5, buffer_t> tensor_gtoa_t;
typedef tensor_t<ixpix_t, 1, buffer_t> tensor_param_t;
void dump_act_hlapi(const act_hlapi_t& h)
{
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&h);
    size_t sz = sizeof(act_hlapi_t);

    for (size_t i = 0; i < sz; ++i) {
        if (i % 16 == 0) {
            printf("\n%04zx: ", i);
        }
        printf("%02x ", p[i]);
    }
    printf("\n");
}

act_hlapi_t gtoa_mbrsqrt_simplify_base(act_dtype_t in0tp, act_dtype_t in1tp,
                                       act_dtype_t outtp, tensor_gtoa_t in0,
                                       tensor_gtoa_t in1, tensor_param_t scale,
                                       tensor_gtoa_t out, float epsilon, bool sati) {
  // parameters to run-time
  gtoa_act_params_impl_shapes shps; // buffer shapes
  gtoa_params_impl_main rtpars;     // main parameters

  impl_spec_container_t<buffer_t> in0buf;
  impl_spec_container_t<buffer_t> in1buf;
  impl_spec_container_t<buffer_t> outbuf;
  gtoa_params_impl_pchan<buffer_t> pchanbuf;

  shape<5> shp_in = in0.get_shape();
  bool i0dbl =
      (in0tp == dtype_int16) || (in0tp == dtype_fp16) || (in0tp == dtype_bf16);
  int chn = shp_in[0] * 16 / (i0dbl ? 2 : 1);

  gtoa_mbrsqrt_simplify_params<buffer_t> bin_pars(
      chn, {shp_in[2], shp_in[3], shp_in[4]}, epsilon, in0tp, in1tp, outtp ,sati);

  bin_pars.set_mbrsqrt_params();
  bin_pars.get_shapes(shps);

//   assert(shps.ishape == in.get_shape());
//   assert(shps.oshape == out.get_shape());

  in0buf = impl_spec_container_t<buffer_t>(in0);
  in1buf = impl_spec_container_t<buffer_t>(in1);
  outbuf = impl_spec_container_t<buffer_t>(out);
  pchanbuf = gtoa_params_impl_pchan<buffer_t>(scale);

  printf("shps.ishape: [%d, %d, %d, %d, %d]\n", shps.ishape[0], shps.ishape[1],
         shps.ishape[2], shps.ishape[3], shps.ishape[4]);
  printf("shps.i1shape: [%d, %d, %d, %d, %d]\n", shps.i1shape[0], shps.i1shape[1],
         shps.i1shape[2], shps.i1shape[3], shps.i1shape[4]);
  printf("shps.oshape: [%d, %d, %d, %d, %d]\n", shps.oshape[0], shps.oshape[1],
         shps.oshape[2], shps.oshape[3], shps.oshape[4]);
  printf("shps.pshape: [%d]\n", shps.pshape[0]);

  bin_pars.init_l1_input0(in0buf);
  bin_pars.init_l1_input1(in1buf);
  bin_pars.init_l1_output(outbuf);
  bin_pars.init_params(pchanbuf); 
  bin_pars.get_rt_params(rtpars);
  printf("bnum=%d", rtpars.i.u.op.bnum);
  printf("bptr=%d", rtpars.i.u.op.bptr);
//dump_act_hlapi(rtpars);
  return rtpars;
}

template <typename T>
act_hlapi_t gtoa_mbrsqrt_simplify(tensor_gtoa_t in0, tensor_gtoa_t in1,
                                  tensor_param_t scale, tensor_gtoa_t out,
                                  bool sati, float epsilon);

template <>
act_hlapi_t
gtoa_mbrsqrt_simplify<fp_e5m10_t>(tensor_gtoa_t in0, tensor_gtoa_t in1,
                                  tensor_param_t scale, tensor_gtoa_t out,
                                  bool sati, float epsilon) {
  return gtoa_mbrsqrt_simplify_base(dtype_fp16, dtype_fp16, dtype_fp16, in0,
                                    in1, scale, out, epsilon, sati);
}

template <>
act_hlapi_t gtoa_mbrsqrt_simplify<int8_t>(tensor_gtoa_t in0, tensor_gtoa_t in1,
                                          tensor_param_t scale,
                                          tensor_gtoa_t out, bool sati,
                                          float epsilon) {
  return gtoa_mbrsqrt_simplify_base(dtype_int8, dtype_int8, dtype_int8, in0,
                                    in1, scale, out, epsilon, sati);
}

template <typename T>
int tensor_mbrsqrt(tensor_t<ixpix_t, 5, buffer_t> tens_in0,
                   tensor_t<ixpix_t, 5, buffer_t> tens_in1,
                   tensor_t<ixpix_t, 1, buffer_t> scale,
                   tensor_t<ixpix_t, 5, buffer_t> tens_out, bool sati,
                   float epsilon, int32_t id, uint32_t ctrl) {
  auto rt = gtoa_mbrsqrt_simplify<T>(tens_in0, tens_in1, scale, tens_out,
                                     sati, epsilon);
  int ret = run_hlapi(rt, id, ctrl, 0);
  return ret;
}

} // namespace tensor::v200

namespace lisa {
using namespace tensor::v200;
template <typename T>
int mbrsqrt(tensor_t<ixpix_t, 5, buffer_t> tens_in0,
            tensor_t<ixpix_t, 5, buffer_t> tens_in1,
            tensor_t<ixpix_t, 1, buffer_t> scale,
            tensor_t<ixpix_t, 5, buffer_t> tens_out) {
  int ret = tensor_mbrsqrt<T>(tens_in0, tens_in1, scale, tens_out, true, 0.00001,
                              0, 1 << 16);
  return ret;
}
} // namespace lisa
#endif
