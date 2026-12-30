# 为支持的 SoC 注册算子，并按架构配置 kernel 编译选项。

if(NOT "ascend910b" IN_LIST ASCEND_COMPUTE_UNIT AND NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT
   AND NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT AND NOT "ascend960dt" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE kda_recoverssm_commit_compact_fused_def.cpp)
endif()
add_modules_sources(OPTYPE kda_recoverssm_commit_compact_fused ACLNNTYPE aclnn)
add_ops_compile_options(OP_NAME KdaRecoverssmCommitCompactFused OPTIONS --cce-auto-sync=off)

# A2/A3 运行时向 Ascend C 提供绕过缓存的 GM 地址偏移。
foreach(RECOVERSSM_L2_HINT_SOC ascend910b3 ascend910_9391)
    add_ops_compile_options(
        OP_NAME KdaRecoverssmCommitCompactFused
        COMPUTE_UNIT ${RECOVERSSM_L2_HINT_SOC}
        OPTIONS -DL2_CACHE_HINT
    )
endforeach()
