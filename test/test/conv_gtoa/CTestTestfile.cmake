# CMake generated Testfile for 
# Source directory: /home/xupr/lisa/test/conv_gtoa
# Build directory: /home/xupr/lisa/test/test/conv_gtoa
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(conv_gtoa-prepare "bash" "-c" "/usr/bin/python3 /home/xupr/lisa/test/conv_gtoa/mhex2bin.py  &&cp -r /home/xupr/lisa/test/conv_gtoa/rtl ./ && cp -r /home/xupr/lisa/test/conv_gtoa/ref ./")
set_tests_properties(conv_gtoa-prepare PROPERTIES  FIXTURES_SETUP "conv_gtoa__group" WORKING_DIRECTORY "/home/xupr/lisa/test/work/conv_gtoa" _BACKTRACE_TRIPLES "/home/xupr/lisa/cmake/test_extension.cmake;35;add_test;/home/xupr/lisa/test/conv_gtoa/CMakeLists.txt;5;lisa_test_dut_fpga;/home/xupr/lisa/test/conv_gtoa/CMakeLists.txt;0;")
add_test(conv_gtoa "/opt/riscv/bin/riscv64-huimt-elf-gdb" "-batch" "-x" "/home/xupr/lisa/scripts/run.py" "/home/xupr/lisa/test/bin/conv_gtoa.elf")
set_tests_properties(conv_gtoa PROPERTIES  ENVIRONMENT "GDB_CONFIG_YAML=/home/xupr/lisa/test/conv_gtoa/cfg.yaml" FAIL_REGULAR_EXPRESSION "GDB Runtime Error" FIXTURES_REQUIRED "conv_gtoa__group" WORKING_DIRECTORY "/home/xupr/lisa/test/work/conv_gtoa" _BACKTRACE_TRIPLES "/home/xupr/lisa/cmake/test_extension.cmake;39;add_test;/home/xupr/lisa/test/conv_gtoa/CMakeLists.txt;5;lisa_test_dut_fpga;/home/xupr/lisa/test/conv_gtoa/CMakeLists.txt;0;")
