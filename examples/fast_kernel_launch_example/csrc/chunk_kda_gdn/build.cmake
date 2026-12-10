set(DIRECT_ROOT ${CMAKE_CURRENT_LIST_DIR})
set(REPO_ROOT ${DIRECT_ROOT}/../../../..)
file(GLOB DIRECT_NATIVE_SOURCES ${DIRECT_ROOT}/Launch*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/Launch*.cpp)
add_library(chunk_kda_gdn_obj OBJECT ${DIRECT_NATIVE_SOURCES})
set_source_files_properties(${DIRECT_NATIVE_SOURCES} PROPERTIES
    COMPILE_FLAGS "${DIRECT_ARCH} -xasc --cce-auto-sync=off -fno-strict-aliasing")
if(NPU_ARCH STREQUAL "ascend950")
    # Match the production operators' per-architecture compilation settings.
    set_property(SOURCE ${DIRECT_ROOT}/LaunchDhu.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/LaunchGdnFinalize.cpp
        APPEND_STRING PROPERTY COMPILE_FLAGS " -mllvm -cce-aicore-dcci-before-kernel-end=false")
    file(GLOB DIRECT_KDA_FINALIZE ${CMAKE_CURRENT_SOURCE_DIR}/LaunchKdaBwdFinalize*.cpp)
    set_property(SOURCE ${DIRECT_KDA_FINALIZE}
        APPEND_STRING PROPERTY COMPILE_FLAGS " -mllvm -cce-aicore-dcci-before-kernel-end=false")
    set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/LaunchKdaFwdBf16.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/LaunchKdaFwdFp32.cpp ${DIRECT_ROOT}/LaunchKdaFwdFinalize.cpp
        APPEND_STRING PROPERTY COMPILE_FLAGS " -DENABLE_CV_COMM_VIA_SSBUF=true")
endif()
target_compile_options(chunk_kda_gdn_obj PRIVATE ${COMPILE_OPTIONS})
target_include_directories(chunk_kda_gdn_obj PRIVATE ${DIRECT_ROOT} ${INCLUDE_DIRECTORIES}
    ${REPO_ROOT}/fla/ops/ascendc/gdn/chunk_gdn_fwd/solve_tri/op_kernel)
target_include_directories(chunk_kda_gdn_obj BEFORE PRIVATE
    ${ASCEND_DIR}/${SYSTEM_PREFIX}/tikcpp/tikcfw)
add_library(chunk_kda_gdn_binding_obj OBJECT ${DIRECT_ROOT}/binding.cpp)
target_compile_options(chunk_kda_gdn_binding_obj PRIVATE ${COMPILE_OPTIONS})
target_include_directories(chunk_kda_gdn_binding_obj PRIVATE ${DIRECT_ROOT} ${INCLUDE_DIRECTORIES})
add_library(chunk_kda_gdn_tiling_obj OBJECT ${DIRECT_ROOT}/tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gdn_bwd_intra/op_host/op_tiling/chunk_gdn_bwd_intra_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_host/op_tiling/chunk_gated_delta_rule_bwd_dhu_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/op_host/chunk_fwd_o_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/kda/chunk_kda_fwd/op_host/chunk_kda_fwd_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_host/chunk_kda_fwd_finalize_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/kda/chunk_kda_bwd_prepare/op_host/op_tiling/chunk_kda_bwd_prepare_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/kda/chunk_kda_bwd_finalize/op_host/op_tiling/chunk_kda_bwd_finalize_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_host/chunk_gated_delta_rule_fwd_prepare_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_host/op_tiling/chunk_gated_delta_rule_bwd_finalize_tiling.cpp
 )
target_compile_options(chunk_kda_gdn_tiling_obj PRIVATE ${COMPILE_OPTIONS}
    -UTORCH_MODE -Wno-c++11-narrowing
    -U_GLIBCXX_USE_CXX11_ABI -D_GLIBCXX_USE_CXX11_ABI=0)
target_include_directories(chunk_kda_gdn_tiling_obj PRIVATE ${DIRECT_ROOT} ${INCLUDE_DIRECTORIES})
set(OBJECTS_LIST ${OBJECTS_LIST} $<TARGET_OBJECTS:chunk_kda_gdn_obj>
    $<TARGET_OBJECTS:chunk_kda_gdn_binding_obj>
    $<TARGET_OBJECTS:chunk_kda_gdn_tiling_obj> CACHE INTERNAL "List of objects" FORCE)
