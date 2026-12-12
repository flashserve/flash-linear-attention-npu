// Copying summaries and publishing slot signals share the same SHMEM transport.
#pragma once

#include "kcp_shmem/kcp_shmem_context.h"

#include "kernel_operator.h"
#include "shmem.h"

namespace KcpShmem {
using namespace AscendC;

constexpr uint64_t kWaitCycles = 4'000'000'000;
constexpr uint32_t kError = kShmemForwardError;

__aicore__ inline void Mark(GM_ADDR addr, uint32_t value, uint32_t payloadPresent = 0)
{
    LocalTensor<uint32_t> line(TPosition::VECCALC, 0, kLine / sizeof(uint32_t));
    GlobalTensor<uint32_t> flag;
    flag.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(addr));
    Duplicate(line, uint32_t{0}, kLine / sizeof(uint32_t));
    PipeBarrier<PIPE_ALL>();
    line.SetValue(0, value);
    line.SetValue(1, payloadPresent);
    PipeBarrier<PIPE_ALL>();
    DataCopy(flag, line, kLine / sizeof(uint32_t));
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline bool Wait(GM_ADDR addr, uint32_t epoch, uint32_t lines = 1, bool requirePayload = false)
{
    const uint32_t words = lines * kLine / sizeof(uint32_t);
    LocalTensor<uint32_t> local(TPosition::VECCALC, 0, words);
    GlobalTensor<uint32_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(addr));
    const auto start = GetSystemCycle();
    do {
        DataCopy(local, flags, words);
        PipeBarrier<PIPE_ALL>();
        uint32_t ready = 0;
        for (uint32_t i = 0; i < words; i += kLine / sizeof(uint32_t)) {
            const auto value = local.GetValue(i);
            if (value == kError && epoch != kError) {
                return false;
            }
            if (value == epoch && requirePayload && local.GetValue(i + 1) != 1U) {
                return false;
            }
            ready += value == epoch;
        }
        if (ready == lines) {
            return true;
        }
    } while (epoch != kError && GetSystemCycle() - start <= kWaitCycles);
    return false;
}

// A control worker owns one staging line. Both payload and notifications
// use the same PE-dispatched put and complete before staging is reused.
__aicore__ inline void PutBytes(GM_ADDR dst, GM_ADDR src, uint32_t bytes, uint32_t peer)
{
    aclshmem_putmem_nbi(dst, src, bytes, peer);
    aclshmem_quiet();
}

__aicore__ inline void Publish(GM_ADDR dst, GM_ADDR staging, uint32_t value, uint32_t peer,
                               uint32_t payloadPresent = 0)
{
    Mark(staging, value, payloadPresent);
    PutBytes(dst, staging, kLine, peer);
}

} // namespace KcpShmem
