# Copyright (c) 2026 Tianjin University, Ltd.

# The direct GDN forward wrapper has two compilation domains:
# the included Ascend C kernels and the host-side <<<>>> scheduler.
set(OP_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

set(DEVICE_SOURCE ${CMAKE_CURRENT_LIST_DIR}/chunk_gated_delta_rule_fwd.cpp)
add_library(chunk_gated_delta_rule_fwd_obj OBJECT ${DEVICE_SOURCE})
set_source_files_properties(${DEVICE_SOURCE} PROPERTIES
    COMPILE_FLAGS "--npu-arch=dav-2201 -xasc --cce-auto-sync=off -fno-strict-aliasing")
target_compile_options(chunk_gated_delta_rule_fwd_obj PRIVATE ${COMPILE_OPTIONS})
target_include_directories(chunk_gated_delta_rule_fwd_obj BEFORE PRIVATE
    ${ASCEND_DIR}/${SYSTEM_PREFIX}/tikcpp/tikcfw)
target_include_directories(chunk_gated_delta_rule_fwd_obj PRIVATE
    ${OP_ROOT} ${INCLUDE_DIRECTORIES})

add_library(chunk_gated_delta_rule_fwd_host_obj OBJECT ${OP_ROOT}/chunk_gated_delta_rule_fwd.cpp)
target_compile_options(chunk_gated_delta_rule_fwd_host_obj PRIVATE
    ${COMPILE_OPTIONS} -UTORCH_MODE -Wno-c++11-narrowing
    -U_GLIBCXX_USE_CXX11_ABI -D_GLIBCXX_USE_CXX11_ABI=0)
target_include_directories(chunk_gated_delta_rule_fwd_host_obj BEFORE PRIVATE
    ${ASCEND_DIR}/${SYSTEM_PREFIX}/tikcpp/tikcfw
    ${ASCEND_DIR}/${SYSTEM_PREFIX}/pkg_inc/op_common
    ${ASCEND_DIR}/pkg_inc/op_common)
target_include_directories(chunk_gated_delta_rule_fwd_host_obj PRIVATE
    ${OP_ROOT} ${INCLUDE_DIRECTORIES})

set(REGISTRATION_SOURCE ${OP_ROOT}/chunk_gated_delta_rule_fwd_registration.cpp)
add_library(chunk_gated_delta_rule_fwd_registration_obj OBJECT ${REGISTRATION_SOURCE})
target_compile_options(chunk_gated_delta_rule_fwd_registration_obj PRIVATE ${COMPILE_OPTIONS})
target_include_directories(chunk_gated_delta_rule_fwd_registration_obj PRIVATE
    ${OP_ROOT} ${INCLUDE_DIRECTORIES})

set(FP32_PREPARE_SOURCE ${OP_ROOT}/chunk_gated_delta_rule_fwd_prepare_fp32.cpp)
add_library(chunk_gated_delta_rule_fwd_prepare_fp32_obj OBJECT ${FP32_PREPARE_SOURCE})
set_source_files_properties(${FP32_PREPARE_SOURCE} PROPERTIES
    COMPILE_FLAGS "--npu-arch=dav-2201 -xasc --cce-auto-sync=off -fno-strict-aliasing")
target_compile_options(chunk_gated_delta_rule_fwd_prepare_fp32_obj PRIVATE ${COMPILE_OPTIONS})
target_include_directories(chunk_gated_delta_rule_fwd_prepare_fp32_obj PRIVATE
    ${OP_ROOT} ${INCLUDE_DIRECTORIES})

set(OBJECTS_LIST ${OBJECTS_LIST}
    $<TARGET_OBJECTS:chunk_gated_delta_rule_fwd_obj>
    $<TARGET_OBJECTS:chunk_gated_delta_rule_fwd_prepare_fp32_obj>
    $<TARGET_OBJECTS:chunk_gated_delta_rule_fwd_host_obj>
    $<TARGET_OBJECTS:chunk_gated_delta_rule_fwd_registration_obj>
    CACHE INTERNAL "List of objects" FORCE)
