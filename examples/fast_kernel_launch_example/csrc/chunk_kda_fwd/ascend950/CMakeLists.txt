# Copyright (c) 2026 Tianjin University, Ltd.

add_sources("--npu-arch=dav-3510 --cce-auto-sync=off -DENABLE_CV_COMM_VIA_SSBUF=true")
target_include_directories(chunk_kda_fwd_obj BEFORE PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/tikcpp/tikcfw)
