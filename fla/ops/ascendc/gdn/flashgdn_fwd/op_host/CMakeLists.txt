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

# 单 op 包不编译旧入口；只生成同版本 Prepare/H/O 的头文件依赖。
# binary/src 中 op_kernel 保留一层，安装时框架将其展开，因此依赖放在
# 新入口内部，避免包离开源码树后仍引用 ../../chunk_gdn_fwd。
set(_flashgdn_dependencies "${CMAKE_CURRENT_BINARY_DIR}/kernel_dependencies")
foreach(_flashgdn_dependency chunk_gated_delta_rule_fwd_prepare chunk_fwd_h chunk_fwd_o)
    set(_flashgdn_dependency_source
        "${CMAKE_CURRENT_SOURCE_DIR}/../../chunk_gdn_fwd/${_flashgdn_dependency}/op_kernel")
    file(GLOB_RECURSE _flashgdn_dependency_headers CONFIGURE_DEPENDS
        "${_flashgdn_dependency_source}/*.h" "${_flashgdn_dependency_source}/*.hpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_flashgdn_dependency_headers})
    file(COPY "${_flashgdn_dependency_source}/"
        DESTINATION "${_flashgdn_dependencies}/internal/operators/${_flashgdn_dependency}/op_kernel"
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp")
endforeach()
foreach(_flashgdn_soc ${ASCEND_COMPUTE_UNIT})
    file(COPY "${_flashgdn_dependencies}/internal"
        DESTINATION "${ASCEND_BINARY_OUT_DIR}/${_flashgdn_soc}/src/flashgdn_fwd/op_kernel")
endforeach()
install(DIRECTORY "${_flashgdn_dependencies}/internal"
    DESTINATION "${IMPL_INSTALL_DIR}/ascendc/flashgdn_fwd")

add_ops_compile_options(
    OP_NAME FlashGdnFwd
    OPTIONS --cce-auto-sync=off
            -DReadGmBypassDCache=ReadGmByPassDCache
            -DWriteGmBypassDCache=WriteGmByPassDCache
            -Wno-deprecated-declarations
)
