# CMake generated Testfile for 
# Source directory: /home/xupr/lisa/test/hello_world
# Build directory: /home/xupr/lisa/test/test/hello_world
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(hello_world "/opt/riscv/bin/riscv64-huimt-elf-gdb" "-batch" "-x" "/home/xupr/lisa/scripts/run.py" "/home/xupr/lisa/test/bin/hello_world.elf")
set_tests_properties(hello_world PROPERTIES  FAIL_REGULAR_EXPRESSION "GDB Runtime Error" FIXTURES_REQUIRED "hello_world__group" PASS_REGULAR_EXPRESSION "hello world" WORKING_DIRECTORY "/home/xupr/lisa/test/work/hello_world" _BACKTRACE_TRIPLES "/home/xupr/lisa/cmake/test_extension.cmake;39;add_test;/home/xupr/lisa/test/hello_world/CMakeLists.txt;5;lisa_test_dut_fpga;/home/xupr/lisa/test/hello_world/CMakeLists.txt;0;")
