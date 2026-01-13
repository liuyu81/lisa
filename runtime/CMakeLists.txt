add_library(lisa_runtime STATIC)

target_include_directories(
  lisa_runtime PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${BUILD_DIR}
)

add_subdirectory(arch/riscv)
add_subdirectory(plat)
add_subdirectory(lib)
