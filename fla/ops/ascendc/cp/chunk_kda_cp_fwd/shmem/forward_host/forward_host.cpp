// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <algorithm>
#include <vector>

#include "acl/acl_rt.h"
#include "shmem.h"
#include "forward_window.h"
#include "shmem_session_common.h"

using namespace KcpShmem;

namespace {
constexpr int kIncomplete = -3;

int InitializeWindow(uint8_t* arena, uint32_t rank, uint32_t world, uint32_t pe, uint32_t heads,
                     uint32_t exchangeMode, const GatherWindow& window, int64_t* words)
{
    if (!arena || !words || rank >= world || words[kForwardWindowHeader + rank] != pe) {
        return ACLSHMEM_INVALID_VALUE;
    }
    for (uint32_t i = 0; i < world; ++i) {
        const auto target = words[kForwardWindowHeader + i];
        if (target < 0 || target >= world ||
            std::find(words + kForwardWindowHeader, words + kForwardWindowHeader + i, target) !=
            words + kForwardWindowHeader + i) {
            return ACLSHMEM_INVALID_VALUE;
        }
    }
    words[0] = exchangeMode;
    words[1] = rank;
    words[2] = reinterpret_cast<int64_t>(arena);
    words[3] = window.bytes;
    words[4] = heads;
    const auto reset = aclrtMemset(arena, window.bytes, 0, window.bytes);
    if (reset != ACL_SUCCESS) {
        return reset;
    }
    std::vector<uint32_t> freeLines(static_cast<size_t>(window.signals) * kLine / sizeof(uint32_t));
    for (uint32_t i = 0; i < window.signals; ++i) {
        freeLines[static_cast<size_t>(i) * kLine / sizeof(uint32_t)] = 1U;
    }
    const auto size = freeLines.size() * sizeof(uint32_t);
    return aclrtMemcpy(arena + window.free, size, freeLines.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
}

int CheckWindow(uint8_t* arena, const GatherWindow& window, uint32_t epoch)
{
    if (epoch == 0) {
        return ACL_SUCCESS;
    }
    uint32_t completion = 0;
    const auto status = aclrtMemcpy(&completion, sizeof(completion),
        arena + window.completed, sizeof(completion),
        ACL_MEMCPY_DEVICE_TO_HOST);
    if (status != ACL_SUCCESS) {
        return status;
    }
    return completion == epoch ? ACL_SUCCESS : kIncomplete;
}
}

extern "C" int kcp_shmem_initialize_windows(const uint8_t* bytes, size_t capacity,
    uint32_t pe, uint32_t world, uint32_t mode, uint32_t heads, uint32_t exchangeMode, bool reserveReverse)
{
    if (world < 2 || world > INT32_MAX || heads == 0 || heads > 128 || mode == 0 ||
        exchangeMode < kExchangeAllGather || exchangeMode > kExchangeScan ||
        (reserveReverse && exchangeMode != kExchangeAllGather)) {
        return ACLSHMEM_INVALID_VALUE;
    }
    uint64_t bytesNeeded = BuildGatherWindow(world, heads, exchangeMode).bytes;
    if (reserveReverse) {
        bytesNeeded += BuildGatherWindow(world, heads, kExchangeAllGather, false).bytes;
    }
    constexpr uint64_t alignment = 2 * 1024 * 1024;
    const uint64_t heapBytes = ((bytesNeeded + alignment - 1) / alignment + 1) * alignment;
    return InitializeShmem(bytes, capacity, pe, world, mode, heapBytes);
}

extern "C" uint8_t* kcp_shmem_allocate_forward(uint32_t world, uint32_t heads, uint32_t exchangeMode)
{
    return static_cast<uint8_t*>(aclshmem_malloc(BuildGatherWindow(world, heads, exchangeMode).bytes));
}

extern "C" int kcp_shmem_context_forward(uint8_t* arena, uint32_t rank, uint32_t world,
    uint32_t pe, uint32_t heads, uint32_t exchangeMode, int64_t* words)
{
    return InitializeWindow(arena, rank, world, pe, heads, exchangeMode,
                            BuildGatherWindow(world, heads, exchangeMode), words);
}

extern "C" int kcp_shmem_check_forward(uint8_t* arena, uint32_t world, uint32_t heads, uint32_t exchangeMode,
                                       uint32_t epoch)
{
    return CheckWindow(arena, BuildGatherWindow(world, heads, exchangeMode), epoch);
}

extern "C" uint8_t* kcp_shmem_allocate_reverse(uint32_t world, uint32_t heads)
{
    return static_cast<uint8_t*>(aclshmem_malloc(BuildGatherWindow(world, heads, kExchangeAllGather, false).bytes));
}

extern "C" int kcp_shmem_context_reverse(uint8_t* arena, uint32_t rank, uint32_t world, uint32_t pe,
                                        uint32_t heads, int64_t* words)
{
    const auto status = InitializeWindow(arena, world - 1 - rank, world, pe, heads, kExchangeAllGather,
                                         BuildGatherWindow(world, heads, kExchangeAllGather, false), words);
    if (status == ACL_SUCCESS) {
        words[kForwardWindowHeader + world] = kReverseContextVersion;
        words[kForwardWindowHeader + world + 1] = 0;
        words[kForwardWindowHeader + world + 2] = 0;
    }
    return status;
}

extern "C" int kcp_shmem_check_reverse(uint8_t* arena, uint32_t world, uint32_t heads, uint32_t epoch)
{
    return CheckWindow(arena, BuildGatherWindow(world, heads, kExchangeAllGather, false), epoch);
}

extern "C" void kcp_shmem_free_reverse(uint8_t* arena)
{
    aclshmem_free(arena);
}
