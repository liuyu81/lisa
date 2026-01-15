add_library(lisa STATIC)

target_include_directories(lisa PUBLIC ${LISA_ROOT_DIR}/include)
target_include_directories(lisa PUBLIC ${LISA_ROOT_DIR}/include/npx_apis/npu_act/common/tensor_api_impl)
target_include_directories(lisa PUBLIC ${LISA_ROOT_DIR}/include/npx_apis/npu_act/common)
target_include_directories(lisa PUBLIC ${LISA_ROOT_DIR}/include/npx_apis/shared/common)
set_target_properties(
  lisa PROPERTIES
  INTERFACE_LINK_OPTIONS "-T${CMAKE_CURRENT_SOURCE_DIR}/lds/lisa_kernel.ld"
)

target_sources(lisa PRIVATE dummy.cc)
