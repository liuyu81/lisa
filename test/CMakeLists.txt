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

enable_testing()

add_subdirectory(hello_world)
add_subdirectory(idma)
add_subdirectory(gemm)
add_subdirectory(weights_encoder)
add_subdirectory(add)
add_subdirectory(lut)
add_subdirectory(gelu)
add_subdirectory(sigmoid)
add_subdirectory(cmse)
add_subdirectory(ereduce)
add_subdirectory(mbrsqrt)
add_subdirectory(rmsnorm)

