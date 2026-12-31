add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        chunk_kda_bwd_fused_def.cpp
    )
endif()

add_modules_sources(OPTYPE chunk_kda_bwd_fused ACLNNTYPE aclnn_exclude)
add_ops_compile_options(
    OP_NAME ChunkKdaBwdFused
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)
