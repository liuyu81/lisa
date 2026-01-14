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

#ifndef NPU_ACT_COMMON_TENSOR_API_IMPL_TENSOR_GTOA_MEAN_PARAM_PRIV_HPP_
#define NPU_ACT_COMMON_TENSOR_API_IMPL_TENSOR_GTOA_MEAN_PARAM_PRIV_HPP_
aoffset_t cmax;                         // number of channels
int       ch_pad;                       // number of channels padding
bool      bfp32scl;                     // use fp32 as prescale
void set_mean_params();
#endif  // NPU_ACT_COMMON_TENSOR_API_IMPL_TENSOR_GTOA_MEAN_PARAM_PRIV_HPP_
