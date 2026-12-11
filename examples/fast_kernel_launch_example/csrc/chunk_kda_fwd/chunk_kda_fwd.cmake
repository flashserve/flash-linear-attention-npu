# Copyright (c) 2026 Tianjin University, Ltd.
set(KDA_CSRC_DIR ${CMAKE_CURRENT_LIST_DIR}/..)
set(KDA_FWD_DIR ${CMAKE_CURRENT_LIST_DIR})
set(REPO_ROOT ${KDA_CSRC_DIR}/../../..)

# SDK ContextBuilder and the original tilers require ABI 0; Torch uses ABI 1.
# Compile the SDK branch of the same KDA source with its required ABI.
add_library(chunk_kda_fwd_tiling_obj OBJECT ${KDA_FWD_DIR}/chunk_kda_fwd_direct.cpp
    ${REPO_ROOT}/fla/ops/ascendc/kda/chunk_kda_fwd/op_host/chunk_kda_fwd_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_host/chunk_kda_fwd_finalize_tiling.cpp
    ${REPO_ROOT}/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling.cpp)
target_compile_options(chunk_kda_fwd_tiling_obj PRIVATE ${COMPILE_OPTIONS}
    -UTORCH_MODE -Wno-c++11-narrowing -U_GLIBCXX_USE_CXX11_ABI -D_GLIBCXX_USE_CXX11_ABI=0)
target_compile_definitions(chunk_kda_fwd_tiling_obj PRIVATE DIRECT_HOST_TILING)
target_include_directories(chunk_kda_fwd_tiling_obj PRIVATE ${KDA_FWD_DIR} ${INCLUDE_DIRECTORIES})
set(KDA_OBJECTS $<TARGET_OBJECTS:chunk_kda_fwd_tiling_obj>)

function(add_kda_launch_target target stage)
    if(stage STREQUAL "chunk_kda_fwd")
        set(source ${KDA_FWD_DIR}/chunk_kda_fwd_direct.cpp)
    else()
        set(source ${KDA_CSRC_DIR}/${stage}/${stage}.cpp)
    endif()
    add_library(${target} OBJECT ${source})
    if(stage STREQUAL "chunk_kda_fwd" AND ARGC EQUAL 2)
        target_compile_definitions(${target} PRIVATE DIRECT_TORCH_BINDING)
    endif()
    target_compile_options(${target} PRIVATE ${COMPILE_OPTIONS})
    target_include_directories(${target} PRIVATE ${KDA_FWD_DIR} ${INCLUDE_DIRECTORIES})
    if(ARGC GREATER 2)
        if(stage STREQUAL "chunk_fwd_h" OR stage STREQUAL "chunk_kda_fwd_finalize")
            target_compile_definitions(${target} PRIVATE DIRECT_KERNEL_ENTRY)
        endif()
        target_compile_options(${target} PRIVATE ${KDA_COMPILE_ARCH} -xasc --cce-auto-sync=off)
        target_include_directories(${target} BEFORE PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/tikcpp/tikcfw)
        if(NPU_ARCH STREQUAL "ascend950")
            if(stage STREQUAL "chunk_kda_fwd" OR stage STREQUAL "chunk_kda_fwd_finalize")
                target_compile_definitions(${target} PRIVATE ENABLE_CV_COMM_VIA_SSBUF=true)
            endif()
        endif()
    endif()
    set(KDA_OBJECTS ${KDA_OBJECTS} $<TARGET_OBJECTS:${target}> PARENT_SCOPE)
endfunction()

foreach(stage chunk_kda_fwd chunk_kda_fwd_prepare)
    add_kda_launch_target(${stage}_obj ${stage})
    # Recompile the same source for the production DTYPE_* macros. These
    # instances are private; registration and dtype dispatch occur only once.
    foreach(gate 10 30)
        if(stage STREQUAL "chunk_kda_fwd")
            set(beta_types ${gate})
        else()
            set(beta_types 10 30)
        endif()
        foreach(beta ${beta_types})
            if(gate EQUAL 10)
                set(gate_type bfloat16_t)
            else()
                set(gate_type float)
            endif()
            if(beta EQUAL 10)
                set(beta_type bfloat16_t)
            else()
                set(beta_type float)
            endif()
            set(target ${stage}_instance_g${gate}_b${beta})
            add_kda_launch_target(${target} ${stage} DEVICE)
            target_compile_options(${target} PRIVATE -fno-strict-aliasing)
            if(NPU_ARCH STREQUAL "ascend910b" AND stage STREQUAL "chunk_kda_fwd_prepare")
                target_compile_definitions(${target} PRIVATE CHUNK_KDA_PREPARE_RUNTIME_KEYS)
            endif()
            target_compile_definitions(${target} PRIVATE DIRECT_KERNEL_INSTANCE
                DIRECT_GATE_CODE=${gate} DIRECT_BETA_CODE=${beta}
                DIRECT_GATE_TYPE=${gate_type} DIRECT_BETA_TYPE=${beta_type}
                DIRECT_KERNEL_NAME=${stage}_kernel_g${gate}_b${beta})
        endforeach()
    endforeach()
endforeach()
foreach(stage chunk_fwd_h chunk_kda_fwd_finalize)
    add_kda_launch_target(${stage}_obj ${stage} DEVICE)
endforeach()
set(OBJECTS_LIST ${OBJECTS_LIST} ${KDA_OBJECTS} CACHE INTERNAL "List of objects" FORCE)
