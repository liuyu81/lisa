lisa_executable(
  matmul1dx test.cpp
)

lisa_test_dut_fpga(
  NAME matmul1dx

  EXECUTABLE_FILE $<TARGET_FILE:matmul1dx>

  PRE_COMMAND  ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 0

  POST_COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 1

  GDB_CONFIG_YAML cfg.yaml
)

set_tests_properties(matmul1dx PROPERTIES TIMEOUT 30)
