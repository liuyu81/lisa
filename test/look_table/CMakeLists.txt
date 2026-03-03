lisa_executable(
  look_table test.cpp
)

lisa_test_dut_fpga(
  NAME look_table

  EXECUTABLE_FILE $<TARGET_FILE:look_table>

  PRE_COMMAND  ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 0
  POST_COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 1


  GDB_CONFIG_YAML cfg.yaml
)