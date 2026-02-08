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

/*
 * tensor_gtoa_binary_movf_mm.hpp
 *
 * File defining a tensor level binary API base on the generic tensor operation API
 *
 */


///////////////////////////////////////////////////////////////////////////////////////////////
//
// Using the tensor operation API
//
// Steps:
// -1-  The AOT/JIT compiler will create a object with a base class gtoa_params
// -2-  Optionally the compiler may pass implementation specific parameters through the
//      set_impl_params method
//      Alternatively the compiler may rely on the default parameters, which can be queried
//      through get_impl_params method
// -3-  The compiler can query the expected buffer/tensor sizes through the get_shapes method
// -4-  The compiler will allocate buffers in L1 memory and pass the information through the
//      init_l1 method
// -5-  The compiler will call the ctrl_enc method to fill the control strucutre allocated by
//      the compiler
// -6-  The compiler will encode function specific parameters through the param_enc method into
//      a data-strucutre allocated by the compiler
// -7-  The AOT compiler will dump the conv_param object into a binary stream
// -8-  The AOT run-time will restore the conv_param object from a binary stream
// -9-  The run-time will create one or multiple gtoa_rt objects from the parameter object,
//      one for each tile
// -10- The run-time will assign run-time specific parameters through the set_impl_params
//      method of the gtoa_rt object.
// -11- The run-time will assign tile specific parameters through the init_tile_params method
// -12- The run-time needs to assure accumulators, control information,
//      and activtion parameters have been loading into the L1 memory
// -13- The run-time may prepare for execution using the prepare method which may implement
//      prefetching
// -14- The run-time uses the execute method to start actual execution of the activation function
// -15- In case of asynchronous execution, run-time needs to use an implementation dependent
//      method to wait for completion (see step 10)
//
///////////////////////////////////////////////////////////////////////////////////////////////

#ifndef TENSOR_API_TENSOR_GTOA_BINARY_MOVF_MM_HPP_
#define TENSOR_API_TENSOR_GTOA_BINARY_MOVF_MM_HPP_


// include interface datatypes
#include "./tensor_gtoa_binary.hpp"
#include "npx_apis/npu_act/common/npu_act_lib.hpp"


//
// All identifiers related to the tensor API go into namespace tensor::v200
//
namespace tensor::v200 {

///////////////////////////////////////////////////////////////////////////////////////////////
//
// Activation parameter base class
//
// This class is used by the AOT/JIT compiler to define the implementation
// specific parameters for an
// activation function. The parameter class is used in the construction of
// the accompanying run-time object.
//
// The parameter object can be reused across multiple tiles of the same layer.
// Tile specific parameters like coefficients and padding positions are
// not encoded in the paramter object
///////////////////////////////////////////////////////////////////////////////////////////////
template<template<typename> class B = buffer_t>
class gtoa_binary_movf_mm_params : public gtoa_binary_params<B> {
 public:
  //
  // Constructor
  //
  // AM(32b) + AM(32b)/B/SR -> VM(8b/16b)
  gtoa_binary_movf_mm_params(
            aoffset_t                  noi,           // number output channels (not vectors)
            const shape<3>&            oshpi,         // output shape, indexed by spatial_axis_t
            bool                       fmodbli,       // 16b output feature-map
            act_bin_op_t               opi,           // binary operation to perform
            bool                       sati);         // do saturation
  // AM(32b) + VM(8b/16b) -> VM(8b/16b)
  // VM(8b/16b) + B/SR -> VM(8b/16b)
  gtoa_binary_movf_mm_params(
            aoffset_t                  noi,           // number output channels (not vectors)
            const shape<3>&            oshpi,         // output shape, indexed by spatial_axis_t
            bool                       fmidbli,       // 16b input feature-map
            bool                       fmodbli,       // 16b output feature-map
            act_bin_op_t               opi,           // binary operation to perform
            bool                       sati);         // do saturation
  // VM(8b/16b) + VM(8b/16b) -> VM(8b/16b)
  gtoa_binary_movf_mm_params(
            aoffset_t                  noi,           // number output channels (not vectors)
            const shape<3>&            oshpi,         // output shape, indexed by spatial_axis_t
            bool                       fmi0dbli,      // 16b input feature-map 0
            bool                       fmi1dbli,      // 16b input feature-map 1
            bool                       fmodbli,       // 16b output feature-map
            act_bin_op_t               opi,           // binary operation to perform
            bool                       sati);         // do saturation
  // AM(32b) + AM(32b)/B/SR -> AM(32b)
  gtoa_binary_movf_mm_params(
            aoffset_t                  noi,           // number output channels (not vectors)
            const shape<3>&            oshpi,         // output shape, indexed by spatial_axis_t
            act_bin_op_t               opi);          // binary operation to perform
  // AM(32b) + VM(8b/16b) -> AM(32b)
  // VM(8b/16b) + B/SR -> AM(32b)
  gtoa_binary_movf_mm_params(
            aoffset_t                  noi,           // number output channels (not vectors)
            const shape<3>&            oshpi,         // output shape, indexed by spatial_axis_t
            bool                       fmidbli,       // 16b input feature-map
            act_bin_op_t               opi);          // binary operation to perform
  // VM(8b/16b) + VM(8b/16b) -> AM(32b)
  gtoa_binary_movf_mm_params(
            aoffset_t                  noi,           // number output channels (not vectors)
            const shape<3>&            oshpi,         // output shape, indexed by spatial_axis_t
            bool                       fmi0dbli,      // 16b input feature-map 0
            bool                       fmi1dbli,      // 16b input feature-map 1
            act_bin_op_t               opi);          // binary operation to perform
  inline gtoa_binary_movf_mm_params() = default;
  inline gtoa_binary_movf_mm_params(const gtoa_binary_movf_mm_params&)  = default;

// include implementation specific private members
#include "./tensor_gtoa_binary_movf_mm_param_priv.hpp"
};

// include implementation specific inline functionsinclude "tensor_gtoa_binary_inline.hpp"
#include "./tensor_gtoa_binary_movf_mm_inline.hpp"
}  // namespace tensor::v200

#endif  // TENSOR_API_TENSOR_GTOA_BINARY_MOVF_MM_HPP_
