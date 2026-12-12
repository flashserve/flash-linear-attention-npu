add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE chunk_gdn2_bwd_def.cpp)
endif()
add_modules_sources(OPTYPE chunk_gdn2_bwd ACLNNTYPE aclnn_exclude)
add_ops_compile_options(OP_NAME ChunkGdn2Bwd OPTIONS
    --cce-auto-sync=off -DCATLASS_ARCH=2201 -Wno-deprecated-declarations)
