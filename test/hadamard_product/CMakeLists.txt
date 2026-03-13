lisa_executable(
  hadamard_product test.cpp
)

lisa_test_dut_fpga(
  NAME hadamard_product

  EXECUTABLE_FILE $<TARGET_FILE:hadamard_product>

  PRE_COMMAND  ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 0
  POST_COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 1

  GDB_CONFIG_YAML cfg.yaml
)