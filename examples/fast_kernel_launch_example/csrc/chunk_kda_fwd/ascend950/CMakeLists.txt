# Copyright (c) 2026 Tianjin University, Ltd.

option(KDA_FWD_USE_HOST_TILING "Build KDA forward with the production Host tilers" OFF)
if(KDA_FWD_USE_HOST_TILING)
    set(KDA_COMPILE_ARCH --npu-arch=dav-3510)
    include(${CMAKE_CURRENT_LIST_DIR}/../chunk_kda_fwd.cmake)
else()
    add_sources("--npu-arch=dav-3510 --cce-auto-sync=off")
endif()
