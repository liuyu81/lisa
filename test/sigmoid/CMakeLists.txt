lisa_executable(
  sigmoid test.cpp
)
lisa_test_dut_fpga(
  NAME sigmoid

  EXECUTABLE_FILE $<TARGET_FILE:sigmoid>

  PRE_COMMAND  ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 0
  POST_COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 1


  GDB_CONFIG_YAML cfg.yaml
)