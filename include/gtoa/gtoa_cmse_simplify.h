/*
 * gtoa_binary_op.hpp
 *
 * File defining gtoa binary operations
 *
 */
#ifndef _GTOA_CMSE_SIMPLIFY_HPP_
#define _GTOA_CMSE_SIMPLIFY_HPP_
#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"
#include "npx_apis/tensor_api/tensor_gtoa.hpp"
#include "npx_apis/tensor_api/mli/tensor_gtoa_cmse_simplify.hpp"
#include "npx_apis/utils/plic_utils.hpp"

namespace tensor::v200 {
// input and output tensor shape from high to low [dep][h][w][grp][chn]
typedef tensor_t<ixpix_t, 5, buffer_t> tensor_gtoa_t;

act_hlapi_t gtoa_cmse_simplify_base(act_dtype_t intp, act_dtype_t outtp,
                                    tensor_gtoa_t in, tensor_gtoa_t out ) {
  // parameters to run-time
  gtoa_act_params_impl_shapes shps; // buffer shapes
  gtoa_params_impl_main rtpars;     // main parameters

  impl_spec_container_t<buffer_t> inbuf;
  impl_spec_container_t<buffer_t> outbuf;

  shape<5> shp_in = in.get_shape();
  bool i0dbl =
      (intp == dtype_int16) || (intp == dtype_fp16) || (intp == dtype_bf16);
  int chn = shp_in[0] * 16 / (i0dbl ? 2 : 1);

  gtoa_cmse_simplify_params<buffer_t> bin_pars(
      chn, {shp_in[2], shp_in[3], shp_in[4]}, chn*8, intp, outtp);

  bin_pars.get_shapes(shps);
//   assert(shps.ishape == in.get_shape());
//   assert(shps.oshape == out.get_shape());

  inbuf = impl_spec_container_t<buffer_t>(in);
  outbuf = impl_spec_container_t<buffer_t>(out);

  printf("shps.ishape: [%d, %d, %d, %d, %d]\n", shps.ishape[0], shps.ishape[1],
         shps.ishape[2], shps.ishape[3], shps.ishape[4]);
  printf("shps.oshape: [%d, %d, %d, %d, %d]\n", shps.oshape[0], shps.oshape[1],
         shps.oshape[2], shps.oshape[3], shps.oshape[4]);
  printf("in: [%d, %d, %d, %d, %d]\n", in.get_shape()[0], in.get_shape()[1],
         in.get_shape()[2], in.get_shape()[3], in.get_shape()[4]);
  printf("out: [%d, %d, %d, %d, %d]\n", out.get_shape()[0], out.get_shape()[1],
         out.get_shape()[2], out.get_shape()[3], out.get_shape()[4]);

  bin_pars.init_l1_input(inbuf);
  bin_pars.init_l1_output(outbuf);
  bin_pars.get_rt_params(rtpars);
  return rtpars;
}

template <typename T>
act_hlapi_t gtoa_cmse_simplify(tensor_gtoa_t in0,
                               tensor_gtoa_t out); // undefined

template <>
act_hlapi_t gtoa_cmse_simplify<fp_e5m10_t>(tensor_gtoa_t in0,
                                           tensor_gtoa_t out) {
  return gtoa_cmse_simplify_base(dtype_fp16, dtype_fp16, in0, out);
}

template <>
act_hlapi_t gtoa_cmse_simplify<int8_t>(tensor_gtoa_t in0,
                                       tensor_gtoa_t out) {
  return gtoa_cmse_simplify_base(dtype_int8, dtype_int8, in0, out);
}

template <typename T>
int tensor_cmse(tensor_t<ixpix_t, 5, buffer_t> tens_in,
                tensor_t<ixpix_t, 5, buffer_t> tens_out, int32_t id,
                uint32_t ctrl) {
  auto rt = gtoa_cmse_simplify<T>(tens_in, tens_out);
  int ret = run_hlapi(rt, id, ctrl, 0);
  return ret;
}

} // namespace tensor::v200

namespace lisa {
using namespace tensor::v200;
template <typename T>
int cmse(tensor_t<ixpix_t, 5, buffer_t> tens_in,
        tensor_t<ixpix_t, 5, buffer_t> tens_out) {
  int ret = tensor_cmse<T>(tens_in, tens_out, 0, 1 << 16);
  return ret;
}
} // namespace lisa
#endif
