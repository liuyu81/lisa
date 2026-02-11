add_library(lisa STATIC)

target_include_directories(lisa PUBLIC ${LISA_ROOT_DIR}/include ${LISA_ROOT_DIR}/lisa)

set_target_properties(
  lisa PROPERTIES
  INTERFACE_LINK_OPTIONS "-T${CMAKE_CURRENT_SOURCE_DIR}/lds/lisa_kernel.ld"
)

add_subdirectory(npx_apis)
