add_op_to_compiled_list()

set(kda_param_grad_depends
    "fla/ops/ascendc/kda/chunk_kda_bwd"
    CACHE STRING "Kernel source dependencies for kda_param_grad" FORCE)

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        kda_param_grad_def.cpp
    )
endif()

add_modules_sources(
    OPTYPE kda_param_grad
    ACLNNTYPE aclnn_exclude
)

add_ops_compile_options(
    OP_NAME KdaParamGrad
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)
