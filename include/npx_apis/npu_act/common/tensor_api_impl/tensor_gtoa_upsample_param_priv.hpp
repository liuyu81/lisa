#pragma once
/*************************************************************************/
/**                                                                     **/
/** Copyright (C) 2021-2023 Synopsys, Inc.                              **/
/** All Rights Reserved.                                                **/
/**                                                                     **/
/** This Synopsys software and all associated documentation are         **/
/** proprietary to Synopsys, Inc. and may only be used pursuant to the  **/
/** terms and conditions of a written license agreement with Synopsys,  **/
/** Inc. All other use, reproduction, modification, or distribution of  **/
/** this Synopsys software or the associated documentation is strictly  **/
/** prohibited.                                                         **/
/**                                                                     **/
/*************************************************************************/

#ifndef NPU_ACT_COMMON_TENSOR_API_IMPL_TENSOR_GTOA_UPSAMPLE_PARAM_PRIV_HPP_
#define NPU_ACT_COMMON_TENSOR_API_IMPL_TENSOR_GTOA_UPSAMPLE_PARAM_PRIV_HPP_

gtoa_act_params_impl_shapes shapes;  // buffer shapes
aoffset_t                   no;      // channels
bool                        fmdbl;   // 8b/16 fm
bool                        mode;    // true: float, int ratio
shape<3>                    ishp;    // input shape
shape<3>                    oshp;    // output shape
void set_upsample_params();

#endif  // NPU_ACT_COMMON_TENSOR_API_IMPL_TENSOR_GTOA_UPSAMPLE_PARAM_PRIV_HPP_
