add_library(lisa STATIC)

target_include_directories(lisa PUBLIC ${LISA_ROOT_DIR}/include)
set_target_properties(
  lisa PROPERTIES
  INTERFACE_LINK_OPTIONS "-T${CMAKE_CURRENT_SOURCE_DIR}/lds/lisa_kernel.ld"
)

target_sources(lisa PRIVATE dummy.cc)
