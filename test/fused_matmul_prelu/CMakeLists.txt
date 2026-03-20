lisa_executable(
  fused_matmul_prelu test.cpp
)

lisa_test_dut_fpga(
  NAME fused_matmul_prelu

  EXECUTABLE_FILE $<TARGET_FILE:fused_matmul_prelu>

)
