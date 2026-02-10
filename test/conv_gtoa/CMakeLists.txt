lisa_executable(
  conv_gtoa test.cpp
)

lisa_test_dut_fpga(
  NAME conv_gtoa

  EXECUTABLE_FILE $<TARGET_FILE:conv_gtoa>

  PRE_COMMAND bash -c "cp -r ${CMAKE_CURRENT_SOURCE_DIR}/rtl ./ && cp -r ${CMAKE_CURRENT_SOURCE_DIR}/ref ./ && ${Python_EXECUTABLE} ${LISA_SCRIPT_DIR}/mhex2bin.py rtl/ && ${Python_EXECUTABLE} ${LISA_SCRIPT_DIR}/mhex2bin.py ref/ && ${Python_EXECUTABLE} ${LISA_SCRIPT_DIR}/mhex2bin.py ref/bpar"

  GDB_CONFIG_YAML cfg.yaml
)
