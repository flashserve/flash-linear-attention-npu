# Copyright (c) 2026 Tianjin University, Ltd.
add_sources("--npu-arch=dav-3510 --cce-auto-sync=off")

# Composite build also owns the four stage objects.
if(FAST_KERNEL_OP_NAME STREQUAL "chunk_gated_delta_rule_bwd")
    add_subdirectory(../../chunk_gdn_bwd_intra/ascend950)
    add_subdirectory(../../chunk_fwd_h/ascend950)
    add_subdirectory(../../chunk_gated_delta_rule_bwd_dhu/ascend950)
    add_subdirectory(../../chunk_gated_delta_rule_bwd_finalize/ascend950)
endif()
