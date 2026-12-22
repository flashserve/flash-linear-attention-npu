# Copyright (c) 2026 Tianjin University, Ltd.
add_sources("--npu-arch=dav-2201 --cce-auto-sync=off")

# Composite build also owns the five stage objects.
if(FAST_KERNEL_OP_NAME STREQUAL "chunk_kda_bwd")
    foreach(stage IN ITEMS chunk_kda_bwd_recompute chunk_fwd_h chunk_kda_bwd_prepare
                           chunk_gated_delta_rule_bwd_dhu chunk_kda_bwd_finalize)
        add_subdirectory(../../${stage}/${NPU_ARCH} ${stage})
    endforeach()
endif()
