cmake_minimum_required(VERSION 3.16.3)

set(LISA_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(LISA_SCRIPT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/scripts)
set(LISA_SRC_DIR ${LISA_ROOT_DIR}/src)
set(CMAKE_EXT_DIR ${LISA_ROOT_DIR}/cmake)

set(BUILD_DIR ${CMAKE_BINARY_DIR})
set(CODEGEN_DIR ${BUILD_DIR}/codegen)

file(MAKE_DIRECTORY ${CODEGEN_DIR})

if(IS_DIRECTORY "/opt/riscv")
  set(CONFIG_TOOLCHAIN_PATH "/opt/riscv")
endif()

set(
  CONFIG_CROSS_COMPILE "riscv64-huimt-elf-"
  CACHE STRING "Cross Compile Prefix"
)

set(
  CMAKE_TOOLCHAIN_FILE ${CMAKE_EXT_DIR}/cross-toolchain-gcc.cmake
  CACHE FILEPATH "Cross compile toolchain file path." FORCE
)

set(
  AUTO_GENERATION_NOTICE "Auto generated. Don't edit it manually!"
  CACHE STRING "Auto generated notice."
)

set(
  CONFIG_PLATFORM "FPGA"
  CACHE STRING "Specify the target platform (e.g. FPGA, ASIC, SIM)"
)

include(${CMAKE_EXT_DIR}/extension.cmake)

project(lisa CXX ASM C)
add_compile_definitions(RTL_ARC)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${BUILD_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${BUILD_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${BUILD_DIR}/bin)

string(TOUPPER ${CONFIG_PLATFORM} CONFIG_PLATFORM_UPPER)
set(CONFIG_PLATFORM_${CONFIG_PLATROM_UPPER} ON)
configure_file(${CMAKE_EXT_DIR}/build_options.h.in ${CODEGEN_DIR}/build_options.h @ONLY)

set(
  common_flags

  -mcmodel=medany
  -march=rv32imc_zicsr_zifencei_zba_zbb_zbc_zbs
  -mabi=ilp32
)

add_compile_options(
  ${common_flags}

  # C
  $<$<COMPILE_LANGUAGE:C>:-std=c17>

  # C++
  $<$<COMPILE_LANGUAGE:CXX>:-std=c++20>
  $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>
  $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>

  $<$<CONFIG:Debug>:-g>
  $<$<CONFIG:Debug>:-O0>

  $<$<CONFIG:Release>:-O2>

  # +
  -fno-common
  -Wall
  -Wextra

  # -
  # Remove those flags after fix all warning.
  -fpermissive
  -Wno-unused-parameter

  -ffunction-sections
  -fdata-sections
)

add_link_options(${common_flags})

set(CONFIG_LDSCRIPT ${LISA_ROOT_DIR}/src/arch/riscv/lds/lisa_kernel.ld)

add_subdirectory(runtime)
add_subdirectory(lisa)

enable_testing()
include(${CMAKE_EXT_DIR}/test_extension.cmake)
add_subdirectory(test)
