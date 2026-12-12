if(NOT "ascend910b" IN_LIST ASCEND_COMPUTE_UNIT AND NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT
   AND NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE kda_recoverssm_commit_compact_fused_def.cpp)
endif()
add_modules_sources(OPTYPE kda_recoverssm_commit_compact_fused ACLNNTYPE aclnn_exclude)
add_ops_compile_options(OP_NAME KdaRecoverssmCommitCompactFused OPTIONS --cce-auto-sync=off)

# The A2/A3 runtime supplies the uncached GM address offset to Ascend C.
foreach(RECOVERSSM_L2_HINT_SOC ascend910b3 ascend910_9391)
    add_ops_compile_options(
        OP_NAME KdaRecoverssmCommitCompactFused
        COMPUTE_UNIT ${RECOVERSSM_L2_HINT_SOC}
        OPTIONS -DL2_CACHE_HINT
    )
endforeach()
