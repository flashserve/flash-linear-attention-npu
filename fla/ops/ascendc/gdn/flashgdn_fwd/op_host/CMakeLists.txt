add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE flashgdn_fwd_def.cpp)
endif()

add_modules_sources(OPTYPE flashgdn_fwd ACLNNTYPE aclnn_exclude)
add_ops_compile_options(
    OP_NAME FlashGdnFwd
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)
