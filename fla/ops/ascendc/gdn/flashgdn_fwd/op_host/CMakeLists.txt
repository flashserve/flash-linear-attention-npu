add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE flash_gdn_fwd_def.cpp)
endif()

# FlashGdnFwd 的框架生成名为 flash_gdn_fwd；目录及 --ops 仍用 flashgdn_fwd。
add_modules_sources(OPTYPE flash_gdn_fwd ACLNNTYPE aclnn_exclude)

# ACLNN Mix context 缺失核数时，tiling 查询当前设备的有效资源。
if (TARGET cust_opmaster)
    target_link_libraries(cust_opmaster PRIVATE nnopbase)
endif()

add_ops_compile_options(
    OP_NAME FlashGdnFwd
    OPTIONS --cce-auto-sync=off
            -DReadGmBypassDCache=ReadGmByPassDCache
            -DWriteGmBypassDCache=WriteGmByPassDCache
            -Wno-deprecated-declarations
)
