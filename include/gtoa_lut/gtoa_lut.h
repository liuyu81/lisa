
#include <iostream>
#include <string.h>
#ifndef _GTOA_LUT_HPP_
#define _GTOA_LUT_HPP_
#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"
#include "npx_apis/tensor_api/tensor_gtoa.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_lutini.hpp"
#include "npx_apis/utils/plic_utils.hpp"

namespace tensor::v200
{
    // input and output tensor shape from high to low [dep][h][w][grp][chn]

    act_hlapi_t gtoa_lut(gtoa_lut_type_t lut_type)
    {

        gtoa_params_impl_main rtpars;
        gtoa_lutini_params<xbuffer_t> pars(lut_type);

        pars.get_rt_params(rtpars);

        return rtpars;
    }

    int init_gtoa_lut(gtoa_lut_type_t lut_type, int32_t id, uint32_t ctrl)
    {
        auto rt = gtoa_lut(lut_type);
        int ret = run_hlapi(rt, id, ctrl, 0);
        return ret;
    }
} // namespace tensor::v200
namespace lisa
{
    using namespace tensor::v200;
    int init_for_lut(gtoa_lut_type_t lut_type)
    {
        int ret = init_gtoa_lut(lut_type, 0, 1 << 16);
        return ret;
    }
} // namespace lisa

#endif