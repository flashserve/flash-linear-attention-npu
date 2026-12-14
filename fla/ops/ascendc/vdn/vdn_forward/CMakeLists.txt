cmake_minimum_required(VERSION 3.16)
# This standalone payload is built by the wheel staging step, outside the OPP.
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  return()
endif()
find_package(ASC REQUIRED)
project(vdn_forward LANGUAGES ASC CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
# The A2 vector routines are compiled into the same mixed kernel as the Cube code.
find_program(LLVM_LINK llvm-link REQUIRED)
set(VDN_VECTOR_LIBRARY "$ENV{VDN_VECTOR_LIBRARY}" CACHE FILEPATH
    "Optional override for the Atlas A2 vector bitcode")
if(NOT VDN_VECTOR_LIBRARY)
  set(VDN_VECTOR_LIBRARY "$ENV{ASCEND_HOME_PATH}/tools/bishengir/lib/meta_op.aiv.c220.O0.bc")
  if(NOT EXISTS "${VDN_VECTOR_LIBRARY}")
    # Some toolkits embed the same library in hivmc instead of installing it separately.
    find_program(VDN_HIVMC hivmc HINTS "$ENV{ASCEND_HOME_PATH}/tools/bishengir/bin" REQUIRED)
    set(VDN_VECTOR_LIBRARY "${CMAKE_CURRENT_BINARY_DIR}/atlas_a2_vector.bc")
    add_custom_command(OUTPUT "${VDN_VECTOR_LIBRARY}"
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/extract_device_library.py"
              "${VDN_HIVMC}" "${VDN_VECTOR_LIBRARY}"
      DEPENDS "${VDN_HIVMC}" extract_device_library.py VERBATIM)
  endif()
elseif(NOT EXISTS "${VDN_VECTOR_LIBRARY}")
  message(FATAL_ERROR "Missing Atlas A2 vector library ${VDN_VECTOR_LIBRARY}")
endif()

set(vector_ir "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/vdn_forward_vector.ll")
set(vector_bc "${CMAKE_CURRENT_BINARY_DIR}/vdn_forward_vector.bc")
add_custom_command(OUTPUT "${vector_bc}"
  COMMAND "${LLVM_LINK}" "${vector_ir}" --only-needed "${VDN_VECTOR_LIBRARY}" -o "${vector_bc}"
  DEPENDS "${vector_ir}" "${VDN_VECTOR_LIBRARY}" VERBATIM)
add_custom_target(vdn_vector DEPENDS "${vector_bc}")

find_program(VDN_OPC opc REQUIRED)
set(frontend_header "${CMAKE_CURRENT_BINARY_DIR}/prelude_native.hpp")
add_custom_command(OUTPUT "${frontend_header}"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/frontend_codegen.py"
          "${CMAKE_CURRENT_BINARY_DIR}/frontend_codegen" "${frontend_header}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/frontend_codegen.py" VERBATIM)
add_custom_target(vdn_frontend DEPENDS "${frontend_header}")

set(kernel_source op_kernel/vdn_forward.cpp)
set_source_files_properties("${kernel_source}" PROPERTIES LANGUAGE ASC OBJECT_DEPENDS "${vector_bc}")
add_library(vdn_dynamic_device SHARED "${kernel_source}")
add_dependencies(vdn_dynamic_device vdn_vector vdn_frontend)
target_compile_options(vdn_dynamic_device PRIVATE --npu-arch=dav-2201 -std=c++17 -O2
                       -cce-link-aicore-ll-module "${vector_bc}")
target_compile_definitions(vdn_dynamic_device PRIVATE CATLASS_ARCH=2201)
target_include_directories(vdn_dynamic_device PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../third_party/catlass/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../torch_custom/fla_npu/csrc/include")
target_link_libraries(vdn_dynamic_device PRIVATE ascendcl)
target_include_directories(vdn_dynamic_device PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
