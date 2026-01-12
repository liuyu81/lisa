target_include_directories(lisa PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

add_subdirectory(arch/riscv)
add_subdirectory(plat)
add_subdirectory(lib)
