target_include_directories(
  lisa PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_sources(
  lisa PRIVATE
  boot/start.S
)
