# Pure C++20 real-time Web UI & telemetry server for tu95-dgx-ds4.1.
# Zero CUDA dependency: links into dsgb10_rank (rank 0) AND builds standalone dsgb10_webui + dswebui_test.
cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(dswebui_standalone LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

find_package(Threads REQUIRED)

add_library(dswebui STATIC
  telemetry_hub.cpp
  webui_server.cpp
)
target_include_directories(dswebui PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(dswebui PUBLIC Threads::Threads)
target_compile_options(dswebui PRIVATE -Wall -Wextra)

add_executable(dsgb10_webui standalone_main.cpp)
target_link_libraries(dsgb10_webui PRIVATE dswebui)
target_compile_options(dsgb10_webui PRIVATE -Wall -Wextra)

add_executable(dswebui_test test_webui.cpp)
target_link_libraries(dswebui_test PRIVATE dswebui)
target_compile_options(dswebui_test PRIVATE -Wall -Wextra)
