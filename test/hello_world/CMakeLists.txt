lisa_executable(
  hello_world hello_world.cc
)

lisa_test_dut_fpga(
  NAME hello_world
  EXECUTABLE_FILE $<TARGET_FILE:hello_world>
)

set_tests_properties(
  hello_world PROPERTIES
  PASS_REGULAR_EXPRESSION "hello world"
)
