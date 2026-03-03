/*
 * gtoa_binary_op.hpp
 *
 * File defining gtoa binary operations
 *
 */
#ifndef _GTOA_LOOK_TABLE_HPP_
#define _GTOA_LOOK_TABLE_HPP_
#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"
#include "npx_apis/tensor_api/tensor_gtoa.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_look_table.hpp"
#include "npx_apis/utils/plic_utils.hpp"

namespace tensor::v200 {
// input and output tensor shape from high to low [dep][h][w][grp][chn]
typedef tensor_t<ixpix_t, 5, buffer_t> tensor_gtoa_t;

act_hlapi_t gtoa_look_table_base(act_dtype_t in0tp,act_dtype_t outtp, tensor_gtoa_t in0,tensor_gtoa_t out,bool inastri) {
  // parameters to run-time
  gtoa_act_params_impl_shapes shps; // buffer shapes
  gtoa_params_impl_main rtpars;     // main parameters

  impl_spec_container_t<buffer_t> i0buf;
  impl_spec_container_t<buffer_t> outbuf;

  shape<5> shp_in = in0.get_shape();
  bool i0dbl =
      (in0tp == dtype_int16) || (in0tp == dtype_fp16) || (in0tp == dtype_bf16);
  int chn = shp_in[0] * 16 / (i0dbl ? 2 : 1);

  gtoa_look_table_params<buffer_t> bin_pars(chn, {shp_in[2], shp_in[3], shp_in[4]}, {1,1,1},in0tp, outtp, inastri);

  gtoa_act_params_impl_spec p;
  bin_pars.get_impl_params(p);
  bin_pars.set_impl_params(p);

  bin_pars.get_shapes(shps);

  assert(shps.ishape == in0.get_shape());
  
  assert(shps.oshape == out.get_shape());

  i0buf = impl_spec_container_t<buffer_t>(in0);
 
  outbuf = impl_spec_container_t<buffer_t>(out);

  printf("shps.ishape: [%d, %d, %d, %d, %d]\n", shps.ishape[0], shps.ishape[1],
         shps.ishape[2], shps.ishape[3], shps.ishape[4]);
  printf("shps.oshape: [%d, %d, %d, %d, %d]\n", shps.oshape[0], shps.oshape[1],
         shps.oshape[2], shps.oshape[3], shps.oshape[4]);

  bin_pars.init_l1_input(i0buf);
  bin_pars.init_l1(outbuf);
  bin_pars.get_rt_params(rtpars);
  return rtpars;
}



template <typename T>
act_hlapi_t gtoa_look_table(tensor_gtoa_t in0, tensor_gtoa_t out,bool inastri); // undefined

template <>
act_hlapi_t gtoa_look_table<fp_e5m10_t>(tensor_gtoa_t in0, tensor_gtoa_t out,bool inastri) {
  return gtoa_look_table_base(dtype_fp16, dtype_fp16, in0, out,inastri);
}
template <>
act_hlapi_t gtoa_look_table<int8_t>(tensor_gtoa_t in0, tensor_gtoa_t out,bool inastri){
  return gtoa_look_table_base(dtype_fp16, dtype_fp16, in0, out,inastri);
}

template <typename T>
int tensor_gtoa_look_table(tensor_t<ixpix_t, 5, buffer_t> tens_in0,
                     tensor_t<ixpix_t, 5, buffer_t> tens_out,
                     bool inastri, int32_t id, uint32_t ctrl) {
  auto rt = gtoa_look_table<T>(tens_in0, tens_out,inastri);
  int ret = run_hlapi(rt, id, ctrl, 0);
  return ret;
}

} // namespace tensor::v200

namespace lisa {
template <typename T>
int look_table(tensor_t<ixpix_t, 5, buffer_t> tens_in0,
        tensor_t<ixpix_t, 5, buffer_t> tens_out) {
  int ret = tensor::v200::tensor_gtoa_look_table<T>(tens_in0, tens_out, false, 0,
                                1 << 16);
  return ret;
}
} // namespace lisa
#endif
