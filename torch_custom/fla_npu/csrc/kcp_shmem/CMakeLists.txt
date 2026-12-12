# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
cmake_minimum_required(VERSION 3.20)
project(kcp_shmem_forward_host LANGUAGES CXX)

file(STRINGS "${SHMEM_ROOT}/VERSION" KCP_SHMEM_VERSION LIMIT_COUNT 1)
if(NOT KCP_SHMEM_VERSION STREQUAL "1.7.0")
    message(FATAL_ERROR "KCP SHMEM requires the v1.7.0 source tree and its matching libshmem.so")
endif()

find_library(SHMEM_LIBRARY NAMES shmem
    PATHS "${SHMEM_ROOT}/lib" "${SHMEM_ROOT}/kcp-build/lib" NO_DEFAULT_PATH REQUIRED)
add_library(kcp_shmem_forward_host SHARED forward_host.cpp session_api.cpp shmem_session_common.cpp)
find_package(Threads REQUIRED)
target_compile_features(kcp_shmem_forward_host PRIVATE cxx_std_17)
target_include_directories(kcp_shmem_forward_host PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../fla/ops/ascendc/common" "${SHMEM_ROOT}/include" "$ENV{ASCEND_HOME_PATH}/include")
target_link_directories(kcp_shmem_forward_host PRIVATE "$ENV{ASCEND_HOME_PATH}/lib64")
target_link_libraries(kcp_shmem_forward_host PRIVATE "${SHMEM_LIBRARY}" ascendcl nnopbase Threads::Threads)
set_target_properties(kcp_shmem_forward_host PROPERTIES BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH "$ORIGIN")
