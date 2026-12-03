// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include <cstddef>
#include <cstdint>

namespace KcpShmem {

// Each host library owns its SHMEM runtime initialization. Keep this helper
// local to the library even when both libraries are installed.
__attribute__((visibility("hidden"))) int InitializeShmem(
    const uint8_t* bytes, size_t capacity, uint32_t pe, uint32_t world, uint32_t mode, uint64_t heapBytes);

} // namespace KcpShmem
