macro(lisa_executable _target)
  add_executable(${_target} ${ARGN})

  target_link_libraries(
    ${_target} PRIVATE
    -Wl,--whole-archive lisa_runtime lisa -lc -lm -Wl,--no-whole-archive
  )

  target_link_options(
    ${_target} PRIVATE
    -Wl,-gc-sections
    -nostartfiles
    -specs=nosys.specs
  )
endmacro()

add_subdirectory(hello_world)
add_subdirectory(idma)
add_subdirectory(gemm)
add_subdirectory(add)
add_subdirectory(lut)
add_subdirectory(gelu)
add_subdirectory(sigmoid)
add_subdirectory(conv_gtoa)
add_subdirectory(look_table)
add_subdirectory(tanh)
add_subdirectory(max_pool_1d)
add_subdirectory(npu_bin_op)
add_subdirectory(npu_unary_op)
add_subdirectory(odma)
add_subdirectory(matmul)
add_subdirectory(matmul1d)
add_subdirectory(matmul1dx)
add_subdirectory(matmul2d)
add_subdirectory(conv1d)
add_subdirectory(hadamard_product)
add_subdirectory(fake_gtoa)
add_subdirectory(fused_matmul_prelu)
#add_subdirectory(lstm)

