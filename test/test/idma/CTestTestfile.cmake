# CMake generated Testfile for 
# Source directory: /home/xupr/lisa/test/idma
# Build directory: /home/xupr/lisa/test/test/idma
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(idma-prepare "/usr/bin/python3" "/home/xupr/lisa/test/idma/data_gen.py" "0")
set_tests_properties(idma-prepare PROPERTIES  FIXTURES_SETUP "idma__group" WORKING_DIRECTORY "/home/xupr/lisa/test/work/idma" _BACKTRACE_TRIPLES "/home/xupr/lisa/cmake/test_extension.cmake;35;add_test;/home/xupr/lisa/test/idma/CMakeLists.txt;5;lisa_test_dut_fpga;/home/xupr/lisa/test/idma/CMakeLists.txt;0;")
add_test(idma "/opt/riscv/bin/riscv64-huimt-elf-gdb" "-batch" "-x" "/home/xupr/lisa/scripts/run.py" "/home/xupr/lisa/test/bin/idma.elf")
set_tests_properties(idma PROPERTIES  ENVIRONMENT "GDB_CONFIG_YAML=/home/xupr/lisa/test/idma/cfg.yaml" FAIL_REGULAR_EXPRESSION "GDB Runtime Error" FIXTURES_REQUIRED "idma__group" WORKING_DIRECTORY "/home/xupr/lisa/test/work/idma" _BACKTRACE_TRIPLES "/home/xupr/lisa/cmake/test_extension.cmake;39;add_test;/home/xupr/lisa/test/idma/CMakeLists.txt;5;lisa_test_dut_fpga;/home/xupr/lisa/test/idma/CMakeLists.txt;0;")
add_test(idma-post "/usr/bin/python3" "/home/xupr/lisa/test/idma/data_gen.py" "1")
set_tests_properties(idma-post PROPERTIES  FIXTURES_CLEANUP "idma__group" WORKING_DIRECTORY "/home/xupr/lisa/test/work/idma" _BACKTRACE_TRIPLES "/home/xupr/lisa/cmake/test_extension.cmake;51;add_test;/home/xupr/lisa/test/idma/CMakeLists.txt;5;lisa_test_dut_fpga;/home/xupr/lisa/test/idma/CMakeLists.txt;0;")
