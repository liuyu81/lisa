lisa_executable(
  matmul2d test.cpp
)

lisa_test_dut_fpga(
  NAME matmul2d

  EXECUTABLE_FILE $<TARGET_FILE:matmul2d>

  PRE_COMMAND  ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 0
  
  POST_COMMAND bash -c "hexdump -C golden.bin > golden.bin.hex.txt && hexdump -C output_am.bin > output_am.bin.hex.txt"

  GDB_CONFIG_YAML cfg.yaml
)
