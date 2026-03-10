/*
 * gtoa_maxpool_1d.h
 *
 * File defining gtoa 1D max pooling operation
 *
 */
#ifndef _GTOA_MAXPOOL_1D_HPP_
#define _GTOA_MAXPOOL_1D_HPP_
#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"
#include "npx_apis/tensor_api/tensor_gtoa.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_pool.hpp"
#include "npx_apis/utils/plic_utils.hpp"

namespace tensor::v200 {
// input and output tensor shape from high to low [dep][h][w][grp][chn]
typedef tensor_t<ixpix_t, 5, buffer_t> tensor_gtoa_t;

act_hlapi_t gtoa_maxpool_1d_base(act_dtype_t in0tp, act_dtype_t outtp,
                                  tensor_gtoa_t in0, tensor_gtoa_t out,
                                  shape<2> kshp, shape<2> kstr) {
  // parameters to run-time
  gtoa_act_params_impl_shapes shps; // buffer shapes
  gtoa_params_impl_main rtpars;     // main parameters

  shape<5> shp_in  = in0.get_shape();
  shape<5> shp_out = out.get_shape();

  bool i0dbl =
      (in0tp == dtype_int16) || (in0tp == dtype_fp16) || (in0tp == dtype_bf16);
  aoffset_t chn = shp_in[0] * 16 / (i0dbl ? 2 : 1);

  // output spatial shape {W, H} from tensor shape {chn, grp, W, H, dep}
  shape<2> oshp = {shp_out[2], shp_out[3]};

  // hardware padlim = valid input region size {input_W, input_H}
  // user padlim = explicit padding amount (currently 0, no explicit padding support)
  shape<2> hw_padlim = {
      (short)(kshp[SPATIAL_W] + kstr[SPATIAL_W] * (oshp[SPATIAL_W] - 1)),
      (short)(kshp[SPATIAL_H] + kstr[SPATIAL_H] * (oshp[SPATIAL_H] - 1))
  };
  gtoa_maxpool_params<buffer_t> bin_pars(chn, oshp, kshp, kstr, hw_padlim, in0tp, outtp);

  bin_pars.get_shapes(shps);
  bin_pars.set_pack_mode(pack_mode_i16_e);

  // Build containers from hardware-required shapes using W-innermost layout
  impl_spec_container_t<buffer_t> i0buf(in0.get_ptr(), shps.ishape);
  impl_spec_container_t<buffer_t> outbuf(out.get_ptr(), shps.oshape);

  bin_pars.init_l1_input(i0buf);
  bin_pars.init_l1_output(outbuf);
  bin_pars.get_rt_params(rtpars);
  return rtpars;
}

template <typename T>
act_hlapi_t gtoa_maxpool_1d(tensor_gtoa_t in0, tensor_gtoa_t out,
                             shape<2> kshp, shape<2> kstr); // undefined

template <>
act_hlapi_t gtoa_maxpool_1d<fp_e5m10_t>(tensor_gtoa_t in0, tensor_gtoa_t out,
                                          shape<2> kshp, shape<2> kstr) {
  return gtoa_maxpool_1d_base(dtype_fp16, dtype_fp16, in0, out, kshp, kstr);
}

template <>
act_hlapi_t gtoa_maxpool_1d<int8_t>(tensor_gtoa_t in0, tensor_gtoa_t out,
                                     shape<2> kshp, shape<2> kstr) {
  return gtoa_maxpool_1d_base(dtype_int8, dtype_int8, in0, out, kshp, kstr);
}

template <typename T>
int tensor_gtoa_maxpool_1d(tensor_t<ixpix_t, 5, buffer_t> tens_in,
                            tensor_t<ixpix_t, 5, buffer_t> tens_out,
                            shape<2> kshp, shape<2> kstr,
                            int32_t id, uint32_t ctrl) {
  auto rt = gtoa_maxpool_1d<T>(tens_in, tens_out, kshp, kstr);
  int ret = run_hlapi(rt, id, ctrl, 0);
  return ret;
}

} // namespace tensor::v200

namespace lisa {
template <typename T>
int max_pool_1d(tensor_t<ixpix_t, 5, buffer_t> tens_in,
                tensor_t<ixpix_t, 5, buffer_t> tens_out,
                shape<2> kshp, shape<2> kstr) {
  return tensor::v200::tensor_gtoa_maxpool_1d<T>(tens_in, tens_out, kshp, kstr,0, 1 << 16);
}
} // namespace lisa
#endif
