cmake_minimum_required(VERSION 3.16)
# This standalone payload is built by the wheel staging step, outside the OPP.
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  return()
endif()
find_package(ASC REQUIRED)
project(vdn_forward LANGUAGES ASC CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(kernel_source op_kernel/vdn_forward.cpp)
set_source_files_properties("${kernel_source}" PROPERTIES LANGUAGE ASC)
add_library(vdn_dynamic_device SHARED "${kernel_source}")
target_compile_options(vdn_dynamic_device PRIVATE --npu-arch=dav-2201 -std=c++17 -O2)
target_compile_definitions(vdn_dynamic_device PRIVATE CATLASS_ARCH=2201)
target_include_directories(vdn_dynamic_device PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../third_party/catlass/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../torch_custom/fla_npu/csrc/include")
target_link_libraries(vdn_dynamic_device PRIVATE ascendcl)
