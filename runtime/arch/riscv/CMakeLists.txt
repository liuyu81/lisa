target_include_directories(
  lisa_runtime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_sources(
  lisa_runtime PRIVATE
  boot/start.S
)
