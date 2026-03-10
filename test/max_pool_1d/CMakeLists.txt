lisa_executable(
  max_pool_1d test.cpp
)

lisa_test_dut_fpga(
  NAME max_pool_1d

  EXECUTABLE_FILE $<TARGET_FILE:max_pool_1d>

  PRE_COMMAND  ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 0
  POST_COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 1

  GDB_CONFIG_YAML cfg.yaml
)
