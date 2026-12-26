# Copyright (c) 2026 Tianjin University, Ltd.
add_sources("--npu-arch=dav-2201 --cce-auto-sync=off")

if(FAST_KERNEL_OP_NAME STREQUAL "chunk_kda_fwd")
    add_subdirectory(../../chunk_fwd_h/${NPU_ARCH} chunk_fwd_h)
endif()
