# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.

function(kcp_add_shmem_rdma_option op_name shmem_root)
    if(NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
        return()
    endif()

    string(TOUPPER "$ENV{FLA_KCP_A5_RDMA_BACKEND}" requested)
    # Match the Host companion's library search order. A symlink to a source
    # build lets us read the cache of the library that will actually be linked.
    foreach(lib_dir lib kcp-build/lib)
        if(EXISTS "${shmem_root}/${lib_dir}/libshmem.so")
            get_filename_component(library "${shmem_root}/${lib_dir}/libshmem.so" REALPATH)
            get_filename_component(real_lib_dir "${library}" DIRECTORY)
            get_filename_component(build_dir "${real_lib_dir}" DIRECTORY)
            if(EXISTS "${build_dir}/CMakeCache.txt")
                load_cache("${build_dir}" READ_WITH_PREFIX linked_
                    ACLSHMEM_RDMA_SUPPORT ACLSHMEM_RDMA_BACKEND)
            endif()
            break()
        endif()
    endforeach()

    string(TOUPPER "${linked_ACLSHMEM_RDMA_BACKEND}" backend)
    if(requested)
        if(DEFINED linked_ACLSHMEM_RDMA_SUPPORT AND NOT linked_ACLSHMEM_RDMA_SUPPORT)
            message(FATAL_ERROR "The selected SHMEM library was built without RDMA")
        endif()
        if(backend AND NOT "${requested}" STREQUAL "${backend}")
            message(FATAL_ERROR "FLA_KCP_A5_RDMA_BACKEND=${requested} conflicts with SHMEM's ${backend}")
        endif()
        set(backend "${requested}")
    endif()
    if(backend)
        if(NOT backend MATCHES "^(XSCALE|HNS_1825)$")
            message(FATAL_ERROR "KCP Ascend950 SHMEM RDMA backend must be XSCALE or HNS_1825")
        endif()
        add_ops_compile_options(OP_NAME ${op_name} COMPUTE_UNIT Ascend950PR_9599
            OPTIONS "-DACLSHMEMI_RDMA_K_BACKEND_${backend}=1")
    endif()
endfunction()
