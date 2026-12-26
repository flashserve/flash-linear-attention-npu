add_op_to_compiled_list()

set(kda_bwd_scan_depends
    "fla/ops/ascendc/kda/chunk_kda_bwd"
    CACHE STRING "Kernel source dependencies for kda_bwd_scan" FORCE)

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        kda_bwd_scan_def.cpp
    )
endif()

add_modules_sources(
    OPTYPE kda_bwd_scan
    ACLNNTYPE aclnn_exclude
)

add_ops_compile_options(
    OP_NAME KdaBwdScan
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)
