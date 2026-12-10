cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(vdn_forward_manual LANGUAGES ASC CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(TRITON_METAOP_LIBRARY "$ENV{TRITON_METAOP_LIBRARY}" CACHE FILEPATH
    "Optional standalone Atlas A2 vector bitcode library")
if(NOT TRITON_METAOP_LIBRARY)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "from importlib.util import find_spec; from pathlib import Path; s=find_spec('triton'); print(Path(s.origin).parent/'backends/ascend/bishengir/lib/meta_op.aiv.c220.O0.bc' if s and s.origin else '')"
    OUTPUT_VARIABLE triton_library OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(EXISTS "${triton_library}")
    set(TRITON_METAOP_LIBRARY "${triton_library}")
  else()
    find_program(VDN_HIVMC hivmc HINTS "$ENV{ASCEND_HOME_PATH}/tools/bishengir/bin" REQUIRED)
    set(TRITON_METAOP_LIBRARY "${CMAKE_CURRENT_BINARY_DIR}/atlas_a2_vector.bc")
    add_custom_command(OUTPUT "${TRITON_METAOP_LIBRARY}"
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/extract_device_library.py"
              "${VDN_HIVMC}" "${TRITON_METAOP_LIBRARY}"
      DEPENDS "${VDN_HIVMC}" "${CMAKE_CURRENT_SOURCE_DIR}/extract_device_library.py" VERBATIM)
  endif()
elseif(NOT EXISTS "${TRITON_METAOP_LIBRARY}")
  message(FATAL_ERROR "Missing TRITON_METAOP_LIBRARY: ${TRITON_METAOP_LIBRARY}")
endif()
find_program(LLVM_LINK llvm-link REQUIRED)
set(features JyInit JyKey JyKV JyQuery JyValue)
foreach(name IN LISTS features)
  list(APPEND feature_sources "${CMAKE_CURRENT_SOURCE_DIR}/device_ir/${name}.ll")
endforeach()
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/features.bc"
  COMMAND "${LLVM_LINK}" ${feature_sources} -o "${CMAKE_CURRENT_BINARY_DIR}/entries.bc"
  COMMAND "${LLVM_LINK}" "${CMAKE_CURRENT_BINARY_DIR}/entries.bc" --only-needed "${TRITON_METAOP_LIBRARY}" -o "${CMAKE_CURRENT_BINARY_DIR}/features.bc"
  DEPENDS ${feature_sources} "${TRITON_METAOP_LIBRARY}" VERBATIM)
add_custom_target(vdn_features DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/features.bc")
add_library(vdn_pipeline_device SHARED manual.asc)
add_dependencies(vdn_pipeline_device vdn_features)
target_compile_options(vdn_pipeline_device PRIVATE --npu-arch=dav-2201 -std=c++17 -O2 -cce-link-aicore-ll-module "${CMAKE_CURRENT_BINARY_DIR}/features.bc")
target_compile_definitions(vdn_pipeline_device PRIVATE CATLASS_ARCH=2201)
target_include_directories(vdn_pipeline_device PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../third_party/catlass/include")
target_link_libraries(vdn_pipeline_device PRIVATE ascendcl)

target_include_directories(vdn_pipeline_device PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../torch_custom/fla_npu/csrc/include")

find_program(VDN_OPC opc)
if(VDN_OPC AND EXISTS "$ENV{ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/mat_mul.py")
  set(frontend_header "${CMAKE_CURRENT_BINARY_DIR}/prelude_native.hpp")
  add_custom_command(OUTPUT "${frontend_header}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/frontend_codegen.py"
            "${CMAKE_CURRENT_BINARY_DIR}/frontend_codegen" "${frontend_header}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/frontend_codegen.py" VERBATIM)
  add_custom_target(vdn_frontend DEPENDS "${frontend_header}")
  add_dependencies(vdn_pipeline_device vdn_frontend)
  target_include_directories(vdn_pipeline_device PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_definitions(vdn_pipeline_device PRIVATE VDN_FRONTEND=1)
endif()

# Isolate runtime geometry so compiling it cannot change the established 405-token kernels.
set(dynamic_ir "${CMAKE_CURRENT_BINARY_DIR}/JyInitDynamic.ll")
set(dynamic_bc "${CMAKE_CURRENT_BINARY_DIR}/dynamic_features.bc")
add_custom_command(OUTPUT "${dynamic_bc}"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/dynamic_init.py"
          "${CMAKE_CURRENT_SOURCE_DIR}/device_ir/JyInit.ll" "${dynamic_ir}"
  COMMAND "${LLVM_LINK}" "${CMAKE_CURRENT_BINARY_DIR}/features.bc" "${dynamic_ir}" -o "${dynamic_bc}"
  DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/features.bc" device_ir/JyInit.ll dynamic_init.py VERBATIM)
add_custom_target(vdn_dynamic_features DEPENDS "${dynamic_bc}")
add_dependencies(vdn_dynamic_features vdn_features)
add_library(vdn_dynamic_device SHARED dynamic.asc)
add_dependencies(vdn_dynamic_device vdn_dynamic_features)
target_compile_options(vdn_dynamic_device PRIVATE --npu-arch=dav-2201 -std=c++17 -O2
                       -cce-link-aicore-ll-module "${dynamic_bc}")
target_compile_definitions(vdn_dynamic_device PRIVATE CATLASS_ARCH=2201)
target_include_directories(vdn_dynamic_device PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../third_party/catlass/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../torch_custom/fla_npu/csrc/include")
target_link_libraries(vdn_dynamic_device PRIVATE ascendcl)
if(TARGET vdn_frontend)
  add_dependencies(vdn_dynamic_device vdn_frontend)
  target_include_directories(vdn_dynamic_device PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_definitions(vdn_dynamic_device PRIVATE VDN_FRONTEND=1)
endif()
