include_guard(GLOBAL)

set(TEST_WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/work)
file(MAKE_DIRECTORY ${TEST_WORKING_DIRECTORY})

macro(lisa_test_dut_fpga)
  cmake_parse_arguments(
    _ARG

    ""

    "NAME;EXECUTABLE_FILE;GDB_CONFIG_YAML;WORKING_DIRECTORY"

    "PRE_COMMAND;POST_COMMAND"

    ${ARGN}
  )

  if(NOT _ARG_NAME)
    message(FATAL_ERROR "No test name")
  endif()

  if(NOT _ARG_EXECUTABLE_FILE)
    message(FATAL_ERROR "No executable file.")
  endif()

  set(_name ${_ARG_NAME})
  set(_work_dir ${TEST_WORKING_DIRECTORY}/${_name})
  if(_ARG_WORKING_DIRECTORY)
    set(_work_dir ${_ARG_WORKING_DIRECTORY})
  endif()
  file(MAKE_DIRECTORY ${_work_dir})

  if(_ARG_PRE_COMMAND)
    add_test(NAME ${_name}-prepare COMMAND ${_ARG_PRE_COMMAND} WORKING_DIRECTORY ${_work_dir})
    set_tests_properties(${_name}-prepare PROPERTIES FIXTURES_SETUP ${_name}__group)
  endif()

  add_test(
    NAME ${_name}
    COMMAND ${CMAKE_GDB} -batch -x ${LISA_ROOT_DIR}/scripts/run.py ${_ARG_EXECUTABLE_FILE}
    WORKING_DIRECTORY ${_work_dir}
  )

  if(_ARG_GDB_CONFIG_YAML)
    get_filename_component(gdb_cfg_yaml_abs ${_ARG_GDB_CONFIG_YAML} ABSOLUTE)
    set_tests_properties(${_name} PROPERTIES ENVIRONMENT "GDB_CONFIG_YAML=${gdb_cfg_yaml_abs}")
  endif()

  if(_ARG_POST_COMMAND)
    add_test(NAME ${_name}-post COMMAND ${_ARG_POST_COMMAND} WORKING_DIRECTORY ${_work_dir})
    set_tests_properties(${_name}-post PROPERTIES FIXTURES_CLEANUP ${_name}__group)
  endif()

  set_tests_properties(${_name} PROPERTIES FIXTURES_REQUIRED ${_name}__group)
  set_tests_properties(${_name} PROPERTIES FAIL_REGULAR_EXPRESSION "GDB Runtime Error")
endmacro()