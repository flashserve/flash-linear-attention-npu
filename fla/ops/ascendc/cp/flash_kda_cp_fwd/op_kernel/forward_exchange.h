// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "kcp_shmem/forward_window.h"
#include "kernel_operator.h"

#if defined(__DAV_C310_VEC__) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201)
#include "slot_transport.h"
#endif

namespace KcpShmem {
using namespace AscendC;

struct ForwardCaches {
    GM_ADDR h0;
    GM_ADDR aqk;
    GM_ADDR akk;
    GM_ADDR gk;
    GM_ADDR w;
    GM_ADDR qg;
    GM_ADDR kg;
    GM_ADDR vNew;
    GM_ADDR h;
    GM_ADDR qHat;
    GM_ADDR kHat;
    GM_ADDR qRstd;
    GM_ADDR kRstd;
    GM_ADDR betaEff;
    uint32_t chunks;
};

struct GatherForward {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR gate;
    GM_ADDR beta;
    GM_ADDR alpha;
    GM_ADDR bias;
    GM_ADDR offsets;
    GM_ADDR output;
    GM_ADDR finalState;
    GM_ADDR arena;
    __gm__ const int64_t* rankToPe;
    GatherWindow window;
    uint32_t rank, ranks, firstSource, tokens, segments, heads, workers, epoch, gateFlags, saveFinal;
    uint32_t controlWorker;
    uint32_t exchangeMode;
    uint32_t postNumRanks;
    float queryScale;
    float lowerBound;
    bool stateVFirst;
    bool relativeScores;
    uint32_t wholeWorldSequence;  // 1 = Scan wave, 2 = relay wave, 3 = relay head
    bool useGateInKernel;
    bool useQkL2Norm;
    bool useBetaSigmoid;
    const uint64_t (*inputStrides)[3];
    ForwardCaches caches;

    __aicore__ inline GM_ADDR Slot(uint32_t source, uint32_t head = 0) const
    {
        return arena + source * window.payloadBytes + head * kSummary;
    }

    __aicore__ inline GM_ADDR State(uint32_t head) const
    {
        return arena + window.states + head * kState;
    }
};

#if defined(__DAV_C310_VEC__) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201)
__aicore__ inline void TraceGather(uint32_t stage)
{
#if defined(KCP_SHMEM_SCAN_TIMESTAMPS)
    PrintTimeStamp(0x10020U + stage);
#endif
}

__aicore__ inline void GatherSend(const GatherForward& p, uint32_t firstHead = 0, uint32_t lastHead = 0)
{
    auto* sent = p.arena + p.window.sent;
    if (Wait(sent, kError)) {
        return;
    }
    bool healthy = true;
    if (p.postNumRanks != 0) {
        TraceGather(0);
    }
    const bool direct = p.exchangeMode == kExchangeDirect;
    const uint32_t begin = direct ? p.rank + 1 : 0;
    const uint32_t end = direct ? p.rank + p.postNumRanks + 1 : p.ranks;
    const uint32_t limit = lastHead == 0 ? p.heads : lastHead;
    const bool finish = limit == p.heads;
    bool started = false;
    for (uint32_t peer = begin; peer < end && healthy; ++peer) {
        if (peer == p.rank) {
            continue;
        }
        const bool needsSummary = peer > p.rank && peer - p.rank <= p.postNumRanks;
        const bool hasPayload = p.postNumRanks != 0 &&
            (p.exchangeMode == kExchangeAllGather || needsSummary);
        if (firstHead != 0 && !hasPayload) {
            continue;
        }
        if (firstHead == 0) {
            auto* credit = p.arena + p.window.free + uint64_t{peer} * kLine;
            healthy = Wait(credit, 1U);
            if (!healthy) {
                break;
            }
            Mark(credit, 0U);
            aclshmem_quiet();
        }
        if (healthy) {
            const uint32_t pe = p.rankToPe[peer];
            if (hasPayload) {
                if (!started) {
                    TraceGather(1);
                    started = true;
                }
                auto* payload = p.Slot(p.rank, firstHead);
                PutBytes(payload, payload, (limit - firstHead) * kSummary, pe);
            }
            // Payload peers keep their credit reserved across both waves.
            // Signal-only peers can observe this epoch after the first wave.
            if (finish || !hasPayload) {
                Publish(p.arena + p.window.ready + uint64_t{p.rank} * kLine,
                        p.arena + p.window.staging, p.epoch, pe, hasPayload);
            }
        }
    }
    if (finish || !healthy) {
        Mark(sent, healthy ? p.epoch : kError);
    }
}

__aicore__ inline void GatherReceive(const GatherForward& p)
{
    auto* received = p.arena + p.window.received;
    if (Wait(received, kError)) {
        return;
    }
    const bool direct = p.exchangeMode == kExchangeDirect;
    const uint32_t begin = direct ? p.firstSource : 0;
    const uint32_t end = direct ? p.rank : p.ranks;
    bool healthy = true;
    for (uint32_t source = begin; source < end && healthy; ++source) {
        if (source != p.rank) {
            const bool required = source >= p.firstSource && source < p.rank;
            healthy = Wait(p.arena + p.window.ready + uint64_t{source} * kLine, p.epoch, 1, required);
        }
    }
    Mark(received, healthy ? p.epoch : kError);
    if (healthy) {
        TraceGather(2);
    }
}

__aicore__ inline void GatherRelease(const GatherForward& p)
{
    const bool received = Wait(p.arena + p.window.received, p.epoch);
    if (received) {
        const bool direct = p.exchangeMode == kExchangeDirect;
        const uint32_t begin = direct ? p.firstSource : 0;
        const uint32_t end = direct ? p.rank : p.ranks;
        for (uint32_t source = begin; source < end; ++source) {
            if (source != p.rank) {
                Publish(p.arena + p.window.free + uint64_t{p.rank} * kLine,
                        p.arena + p.window.staging + kLine, 1U, p.rankToPe[source]);
            }
        }
    }
    const bool sent = Wait(p.arena + p.window.sent, p.epoch);
    Mark(p.arena + p.window.completed, received && sent ? p.epoch : kError);
}

__aicore__ inline bool ScanSendRound(const GatherForward& p, uint32_t distance, uint32_t slot)
{
    auto* credit = p.arena + p.window.free + uint64_t{slot} * kLine;
    if (Wait(p.arena + p.window.received, kError) || !Wait(credit, 1U)) {
        return false;
    }
    Mark(credit, 0);
    const uint32_t peer = p.rankToPe[p.rank + distance];
#if defined(__DAV_C310_VEC__)
    // A continuation rank's first state is the E half of its farthest
    // receive. Nearer receives and rounds that feed a send still need M.
    const uint32_t peerRank = p.rank + distance;
    const uint32_t sequenceStart = p.segments == 1 ? p.firstSource : p.rank;
    const uint32_t peerPrefix = peerRank - sequenceStart;
    const uint32_t peerSuffix = p.postNumRanks - distance;
    const bool seedOnly = distance > peerPrefix / 2 && distance > peerSuffix / 2;
    const auto* transport = aclshmemi_get_state();
    constexpr uint32_t stateWidth = 128;
    constexpr uint32_t rowBytes = stateWidth * sizeof(float);
    static_assert(stateWidth * rowBytes == kState);
    static_assert(2 * kState == kSummary);
    const uint32_t rowCapacity = transport->mte_config.ub_size / rowBytes;
    if (seedOnly && transport->topo_list[peer] == ACLSHMEM_TRANSPORT_MTE && rowCapacity != 0) {
        const uint32_t tileRows = rowCapacity < stateWidth ? rowCapacity : stateWidth;
        auto* scratch = reinterpret_cast<__ubuf__ float*>(transport->mte_config.aclshmem_ub);
        const auto event = static_cast<TEventID>(transport->mte_config.sync_id);
        for (uint32_t head = 0; head < p.heads; ++head) {
            auto* destination = reinterpret_cast<__gm__ float*>(p.Slot(slot, head));
            auto* source = reinterpret_cast<__gm__ float*>(p.Slot(p.window.signals, head));
            for (uint32_t row = 0; row < stateWidth; row += tileRows) {
                const uint32_t remaining = stateWidth - row;
                const uint32_t rows = tileRows < remaining ? tileRows : remaining;
                const non_contiguous_copy_param copy{rows, stateWidth, 2 * stateWidth, 2 * stateWidth};
                const uint32_t offset = row * 2 * stateWidth;
                aclshmemx_mte_put_nbi(destination + offset, source + offset, scratch,
                                    transport->mte_config.ub_size, copy, peer, event);
                SetFlag<HardEvent::MTE3_MTE2>(event);
                WaitFlag<HardEvent::MTE3_MTE2>(event);
            }
        }
        aclshmem_quiet();
    } else
#endif
    {
        PutBytes(p.Slot(slot), p.Slot(p.window.signals), p.heads * kSummary, peer);
    }
    Publish(p.arena + p.window.ready + uint64_t{slot} * kLine,
            p.arena + p.window.staging, p.epoch, peer, 1);
    return true;
}

__aicore__ inline bool ScanReceiveRound(const GatherForward& p, uint32_t slot)
{
    const bool healthy = Wait(p.arena + p.window.ready + uint64_t{slot} * kLine, p.epoch, 1, true);
    if (!healthy) {
        Mark(p.arena + p.window.received, kError);
    }
    return healthy;
}

#if defined(KCP_SHMEM_SCAN_PREPARE_MTE_CONTROL) && defined(__DAV_C310_VEC__)
__aicore__ inline bool CanPrepareScanControl(const GatherForward& p, uint32_t pre)
{
    constexpr uint64_t prefixScratchBytes = 16 * 1024;
    const auto* state = aclshmemi_get_state();
    const uint64_t offset = state->mte_config.aclshmem_ub;
    const uint32_t bytes = state->mte_config.ub_size;
    // Both the prefix merge and the credit publication must stay below
    // the first pair's live Q/K/gate factors. Quiet can touch other engines.
    if (offset >= prefixScratchBytes || bytes < kLine || bytes > prefixScratchBytes - offset ||
        aclshmemi_filter_unsupported_quiet_transports(aclshmemi_get_quiet_transport_mask()) != 0) {
        return false;
    }
    for (uint32_t distance = 1; distance <= pre; distance <<= 1) {
        const int32_t peer = static_cast<int32_t>(p.rankToPe[p.rank - distance]);
        if (state->topo_list[peer] != ACLSHMEM_TRANSPORT_MTE) {
            return false;
        }
    }
    return true;
}
#endif

__aicore__ inline void ScanRelease(const GatherForward& p, uint32_t pre, bool healthy)
{
    if (healthy) {
        for (uint32_t distance = 1, slot = 0; distance <= pre; distance <<= 1, ++slot) {
            Publish(p.arena + p.window.free + uint64_t{slot} * kLine,
                    p.arena + p.window.staging + kLine, 1, p.rankToPe[p.rank - distance]);
        }
    }
    const bool sent = Wait(p.arena + p.window.sent, p.epoch);
    Mark(p.arena + p.window.completed, sent && healthy ? p.epoch : kError);
}
#endif
} // namespace KcpShmem
