lisa_executable(
  matmul test.cpp
)

lisa_test_dut_fpga(
  NAME matmul

  EXECUTABLE_FILE $<TARGET_FILE:matmul>

)
