add_op_to_compiled_list()
set(kda_state_scan_depends "fla/ops/ascendc/kda/chunk_kda_fwd"
    CACHE STRING "Kernel source dependencies for kda_state_scan" FORCE)
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE kda_state_scan_def.cpp)
endif()
add_modules_sources(OPTYPE kda_state_scan ACLNNTYPE aclnn_exclude)
add_ops_compile_options(OP_NAME KdaStateScan OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations)
