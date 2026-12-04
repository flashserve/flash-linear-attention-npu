# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
set(_shmem "$ENV{SHMEM_ROOT}")
file(STRINGS "${_shmem}/VERSION" _shmem_version LIMIT_COUNT 1)
if(NOT _shmem_version STREQUAL "1.7.0")
    message(FATAL_ERROR "KCP SHMEM reverse state requires SHMEM v1.7.0")
endif()

add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE kcp_shmem_reverse_state_def.cpp)
endif()
add_modules_sources(OPTYPE kcp_shmem_reverse_state ACLNNTYPE aclnn)
set(kcp_shmem_reverse_state_kernel_depends "fla/ops/ascendc/cp/chunk_kda_cp_fwd"
    CACHE STRING "Kernel source dependencies for KCP SHMEM reverse state" FORCE)
set(_cp_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
add_ops_compile_options(OP_NAME KcpShmemReverseState OPTIONS
    "-I${_shmem}/include" "-I${_shmem}/src" "-I${_shmem}/src/device"
    "-I${_cp_root}/chunk_kda_cp_fwd/shmem"
    "-I${_cp_root}/chunk_kda_cp_fwd/op_kernel/device"
    "-I${_cp_root}/../kda/chunk_kda_fwd_fused/op_kernel/arch35/chunk_kda_fwd_fused"
    -DACLSHMEM_SOC_950 --cce-auto-sync=off -Wno-deprecated-declarations)
include("${_cp_root}/chunk_kda_cp_fwd/shmem/rdma_build.cmake")
kcp_add_shmem_rdma_option(KcpShmemReverseState "${_shmem}")
