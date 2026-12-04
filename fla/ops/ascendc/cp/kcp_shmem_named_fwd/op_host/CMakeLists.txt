# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
set(_shmem "$ENV{SHMEM_ROOT}")
file(STRINGS "${_shmem}/VERSION" _shmem_version LIMIT_COUNT 1)
if(NOT _shmem_version STREQUAL "1.7.0")
    message(FATAL_ERROR "KCP SHMEM forward requires SHMEM v1.7.0")
endif()

add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE kcp_shmem_named_fwd_def.cpp)
endif()
add_modules_sources(OPTYPE kcp_shmem_named_fwd ACLNNTYPE aclnn)
set(_kcp_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(_kcp_stage_options)
if("$ENV{FLA_KCP_PROFILE_STAGE}" STREQUAL "1")
    list(APPEND _kcp_stage_options -DASCENDC_TIME_STAMP_ON -DKCP_SHMEM_SCAN_TIMESTAMPS)
endif()
if("$ENV{FLA_KCP_SCAN_PREPARE_RECEIVER}" STREQUAL "1")
    list(APPEND _kcp_stage_options -DKCP_SHMEM_SCAN_PREPARE_RECEIVER)
    if("$ENV{FLA_KCP_SCAN_PREPARE_MTE_CONTROL}" STREQUAL "1")
        list(APPEND _kcp_stage_options -DKCP_SHMEM_SCAN_PREPARE_MTE_CONTROL)
    endif()
endif()
if("$ENV{FLA_KCP_SCAN_REUSE_TAIL}" STREQUAL "1")
    list(APPEND _kcp_stage_options -DKCP_SHMEM_SCAN_REUSE_TAIL)
endif()
# Use the L1 summary by default. An explicit 0 selects the GM baseline.
if("$ENV{FLA_KCP_SCAN_L1_SUMMARY}" STREQUAL "" OR "$ENV{FLA_KCP_SCAN_L1_SUMMARY}" STREQUAL "1")
    list(APPEND _kcp_stage_options -DKCP_SHMEM_SCAN_L1_SUMMARY)
    if("$ENV{FLA_KCP_SCAN_SCORE_OVERLAP}" STREQUAL "1")
        list(APPEND _kcp_stage_options -DKCP_SHMEM_SCAN_SCORE_OVERLAP)
        if("$ENV{FLA_KCP_SCAN_RELEASE_DELTA}" STREQUAL "1")
            list(APPEND _kcp_stage_options -DKCP_SHMEM_SCAN_RELEASE_DELTA)
        endif()
    endif()
    if(("$ENV{FLA_KCP_SCAN_SCORE_OVERLAP}" STREQUAL "" OR "$ENV{FLA_KCP_SCAN_SCORE_OVERLAP}" STREQUAL "1") AND
       "$ENV{FLA_KCP_SCAN_EARLY_WU}" STREQUAL "1")
        list(APPEND _kcp_stage_options -DKCP_SHMEM_SCAN_EARLY_WU)
    endif()
endif()
add_ops_compile_options(OP_NAME KcpShmemNamedFwd OPTIONS
    "-I${_shmem}/include" "-I${_shmem}/src" "-I${_shmem}/src/device"
    "-I${_kcp_root}/chunk_kda_cp_fwd/shmem"
    "-I${_kcp_root}/../kda/chunk_kda_fwd_fused/op_kernel/arch35/chunk_kda_fwd_fused"
    ${_kcp_stage_options}
    --cce-auto-sync=off -Wno-deprecated-declarations)
include("${_kcp_root}/chunk_kda_cp_fwd/shmem/rdma_build.cmake")
kcp_add_shmem_rdma_option(KcpShmemNamedFwd "${_shmem}")
