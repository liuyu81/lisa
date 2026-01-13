macro(lisa_test_executable _target)
  add_executable(${_target} ${ARGN})

  target_link_libraries(
    ${_target} PRIVATE
    -Wl,--whole-archive lisa -lc -lm -Wl,--no-whole-archive
  )

  target_link_options(
    ${_target} PRIVATE
    -Wl,-gc-sections
    -nostartfiles
    -specs=nosys.specs
    # -lc -lm -lstdc++

    -T ${CONFIG_LDSCRIPT}
  )
endmacro()

enable_testing()

add_subdirectory(hello_world)
add_subdirectory(idma)