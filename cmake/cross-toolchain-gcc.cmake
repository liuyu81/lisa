include_guard(GLOBAL)

set(_prefix- ${CONFIG_CROSS_COMPILE})
set(_toolchain_found FALSE)

if(CONFIG_TOOLCHAIN_PATH)
  find_program(CMAKE_C_COMPILER ${_prefix-}gcc HINTS ${CONFIG_TOOLCHAIN_PATH}/bin)
  if(CMAKE_C_COMPILER)
    set(CMAKE_FIND_ROOT_PATH ${CONFIG_TOOLCHAIN_PATH})
    set(_toolchain_found TRUE)
  endif()
endif()

if(NOT _toolchain_found)
  find_program(CMAKE_C_COMPILER ${_prefix-}gcc)
  if(CMAKE_C_COMPILER)
    set(_toolchain_found TRUE)
  endif()
endif()

if(NOT _toolchain_found)
  message(FATAL_ERROR "compiler: ${_prefix-}gcc not found!")
endif()

find_program(CMAKE_C_COMPILER ${_prefix-}gcc)
find_program(CMAKE_ASM_COMPILER ${_prefix-}gcc)
find_program(CMAKE_CXX_COMPILER ${_prefix-}g++)
find_program(CMAKE_READELF ${_prefix-}readelf)
find_program(CMAKE_STRIP ${_prefix-}strip)
find_program(CMAKE_OBJCOPY ${_prefix-}objcopy)
find_program(CMAKE_OBJDUMP ${_prefix-}objdump)
find_program(CMAKE_NM ${_prefix-}nm)
find_program(CMAKE_LD ${_prefix-}ld)
find_program(CMAKE_AR ${_prefix-}ar)
find_program(CMAKE_GDB ${_prefix-}gdb)


set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)

set(CMAKE_EXECUTABLE_SUFFIX_ASM ".elf")
set(CMAKE_EXECUTABLE_SUFFIX_C   ".elf")
set(CMAKE_EXECUTABLE_SUFFIX_CXX ".elf")
set(CMAKE_TRY_COMPILE_TARGET_TYPE "STATIC_LIBRARY")

execute_process(
  COMMAND ${CMAKE_C_COMPILER} --print-sysroot
  OUTPUT_VARIABLE CMAKE_SYSROOT
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

execute_process(
  COMMAND ${CMAKE_C_COMPILER} -dumpversion
  OUTPUT_VARIABLE gcc_version
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

message(STATUS "Cross toolchain gcc version: ${gcc_version}")

unset(_prefix-)
unset(_toolchain_found)
