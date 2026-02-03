# lisa

Lihu Intrinsic System Architecture

## Build and Run

### Build case

```bash
mkdir -p build && cd build
cmake ..
make <casename> (or make for all cases)

# or use ninja
cd build
cmake .. -GNina
ninja <casename>
```

### Run test case

```bash
# change to build directory
cd build
# run all cases
ctest

# run specific case
ctest -R <casename>

# run case with stdout/stderr
ctest -VV
ctest -VV -R <casename>
```

### Add a test case.

```cmake
# testcase_dir/CMakeLists.txt

lisa_test_dut_fpga(
    NAME casename
    EXECUTABLE_FILE $<TARGET_FILE:case_elf>
)

# for example
lisa_test_dut_fpga(
  NAME hello_world
  EXECUTABLE_FILE $<TARGET_FILE:hello_world>
)

# If the test case has setup and teardown operations, reference to:
lisa_test_dut_fpga(
  NAME idma

  EXECUTABLE_FILE $<TARGET_FILE:idma>

  PRE_COMMAND  ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 0
  POST_COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data_gen.py 1

  GDB_CONFIG_YAML cfg.yaml
)
```

The `lisa_test_dut_fpga` is a ctest `add_test` wrapper, you may use the ctest
syntax to modify and configure it.
