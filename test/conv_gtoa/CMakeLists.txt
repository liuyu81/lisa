lisa_executable(
  conv_gtoa test.cpp
)

lisa_test_dut_fpga(
  NAME conv_gtoa

  EXECUTABLE_FILE $<TARGET_FILE:conv_gtoa>

  # PRE_COMMAND  ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 0
  PRE_COMMAND bash -c "${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/mhex2bin.py  &&cp -r ${CMAKE_CURRENT_SOURCE_DIR}/rtl ./ && cp -r ${CMAKE_CURRENT_SOURCE_DIR}/ref ./"
  # PRE_COMMAND 
  
  # POST_COMMAND bash -c "hexdump -C golden.bin > golden.bin.hex.txt && hexdump -C output_am.bin > output_am.bin.hex.txt && hexdump -C output_vm.bin > output_vm.bin.hex.txt"

  GDB_CONFIG_YAML cfg.yaml
)
