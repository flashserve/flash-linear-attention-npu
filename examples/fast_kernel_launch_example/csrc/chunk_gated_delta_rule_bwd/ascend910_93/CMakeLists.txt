# Copyright (c) 2026 Tianjin University, Ltd.
add_sources("--npu-arch=dav-2201 --cce-auto-sync=off")

# Composite build also owns the four stage objects.
if(FAST_KERNEL_OP_NAME STREQUAL "chunk_gated_delta_rule_bwd")
    add_subdirectory(../../chunk_gdn_bwd_intra/ascend910_93)
    add_subdirectory(../../chunk_fwd_h/ascend910_93)
    add_subdirectory(../../chunk_gated_delta_rule_bwd_dhu/ascend910_93)
    add_subdirectory(../../chunk_gated_delta_rule_bwd_finalize/ascend910_93)
endif()
