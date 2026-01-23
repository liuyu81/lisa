add_library(lisa STATIC)

target_include_directories(lisa PUBLIC ${LISA_ROOT_DIR}/include)
target_include_directories(lisa PUBLIC ${LISA_ROOT_DIR}/include/npx_apis/npu_act/common/tensor_api_impl)
target_include_directories(lisa PUBLIC ${LISA_ROOT_DIR}/include/npx_apis/npu_act/common)
target_include_directories(lisa PUBLIC ${LISA_ROOT_DIR}/include/npx_apis/shared/common)
target_include_directories(lisa PUBLIC ${LISA_ROOT_DIR}/include/npx_apis/tensor_api)
set_target_properties(
  lisa PROPERTIES
  INTERFACE_LINK_OPTIONS "-T${CMAKE_CURRENT_SOURCE_DIR}/lds/lisa_kernel.ld"
)

set(LISA_SOURCES
    ${CMAKE_SOURCE_DIR}/include/npx_apis/npu_act/common/npu_act_lib.cpp
    ${CMAKE_SOURCE_DIR}/include/npx_apis/tensor_api/tensor_hw_config.cpp
    ${CMAKE_SOURCE_DIR}/include/npx_apis/npu_act/common/npu_act_lut_coefs.cpp
    
    dummy.cc
)

target_sources(lisa PRIVATE ${LISA_SOURCES})
