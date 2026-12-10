# Copyright (c) 2026 Tianjin University, Ltd.

option(KDA_FWD_USE_HOST_TILING "Build KDA forward with the production Host tilers" OFF)
if(KDA_FWD_USE_HOST_TILING)
    set(NATIVE_ARCH --npu-arch=dav-3510)
    include(${CMAKE_CURRENT_LIST_DIR}/../native_launch.cmake)
else()
    add_sources("--npu-arch=dav-3510 --cce-auto-sync=off")
endif()
