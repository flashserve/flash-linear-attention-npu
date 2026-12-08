add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE flash_gdn_fwd_def.cpp)
endif()

# FlashGdnFwd 的框架生成名为 flash_gdn_fwd；目录及 --ops 仍用 flashgdn_fwd。
add_modules_sources(OPTYPE flash_gdn_fwd ACLNNTYPE aclnn_exclude)
add_ops_compile_options(
    OP_NAME FlashGdnFwd
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)
