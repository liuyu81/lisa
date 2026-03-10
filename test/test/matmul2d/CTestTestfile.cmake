# CMake generated Testfile for 
# Source directory: /home/xupr/lisa/test/matmul2d
# Build directory: /home/xupr/lisa/test/test/matmul2d
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(matmul2d-prepare "/usr/bin/python3" "/home/xupr/lisa/test/matmul2d/data_gen.py" "0")
set_tests_properties(matmul2d-prepare PROPERTIES  FIXTURES_SETUP "matmul2d__group" WORKING_DIRECTORY "/home/xupr/lisa/test/work/matmul2d" _BACKTRACE_TRIPLES "/home/xupr/lisa/cmake/test_extension.cmake;35;add_test;/home/xupr/lisa/test/matmul2d/CMakeLists.txt;5;lisa_test_dut_fpga;/home/xupr/lisa/test/matmul2d/CMakeLists.txt;0;")
add_test(matmul2d "/opt/riscv/bin/riscv64-huimt-elf-gdb" "-batch" "-x" "/home/xupr/lisa/scripts/run.py" "/home/xupr/lisa/test/bin/matmul2d.elf")
set_tests_properties(matmul2d PROPERTIES  ENVIRONMENT "GDB_CONFIG_YAML=/home/xupr/lisa/test/matmul2d/cfg.yaml" FAIL_REGULAR_EXPRESSION "GDB Runtime Error" FIXTURES_REQUIRED "matmul2d__group" WORKING_DIRECTORY "/home/xupr/lisa/test/work/matmul2d" _BACKTRACE_TRIPLES "/home/xupr/lisa/cmake/test_extension.cmake;39;add_test;/home/xupr/lisa/test/matmul2d/CMakeLists.txt;5;lisa_test_dut_fpga;/home/xupr/lisa/test/matmul2d/CMakeLists.txt;0;")
add_test(matmul2d-post "bash" "-c" "hexdump -C golden.bin > golden.bin.hex.txt && hexdump -C output_xm.bin > output_xm.bin.hex.txt && /usr/bin/python3 /home/xupr/lisa/test/matmul2d/data_gen.py 1")
set_tests_properties(matmul2d-post PROPERTIES  FIXTURES_CLEANUP "matmul2d__group" WORKING_DIRECTORY "/home/xupr/lisa/test/work/matmul2d" _BACKTRACE_TRIPLES "/home/xupr/lisa/cmake/test_extension.cmake;51;add_test;/home/xupr/lisa/test/matmul2d/CMakeLists.txt;5;lisa_test_dut_fpga;/home/xupr/lisa/test/matmul2d/CMakeLists.txt;0;")
