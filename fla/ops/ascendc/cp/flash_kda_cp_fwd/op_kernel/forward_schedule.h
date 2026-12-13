// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "forward_exchange.h"
namespace KcpShmem {
__aicore__ inline void WaveEvent(const GatherForward& p, uint32_t stage, uint32_t item)
{
    (void)p; (void)stage; (void)item;
}
}
#include "head_summary.h"
#include "state_relay.h"

namespace KcpShmem {

template<bool Cube, class Compute>
__aicore__ inline void RunScanForward(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane, bool tailForwardReady)
{
    const uint32_t pre = p.rank - p.firstSource;
    const uint32_t post = p.postNumRanks;
    const uint32_t limit = pre > post ? pre : post;
    const bool compute = worker < p.workers;
#if defined(KCP_SHMEM_SCAN_PREPARE_RECEIVER) && defined(__DAV_C310_VEC__)
    const bool prepareReceiver = !p.relativeScores && compute && pre != 0 && post == 0 &&
        p.segments == 1 && worker < p.heads && p.heads <= p.workers && p.caches.h0 == nullptr;
    const bool prepareFirstPair = prepareReceiver && (worker != p.controlWorker
#if defined(KCP_SHMEM_SCAN_PREPARE_MTE_CONTROL)
        || (pre >= 2 && CanPrepareScanControl(p, pre))
#endif
    );
#endif
    uint32_t receivedRounds = 0;
#if !defined(__DAV_C310_CUBE__)
    bool healthy = true;
    if constexpr (!Cube) {
        if (worker == p.controlWorker) {
            healthy = !Wait(p.arena + (lane == 0 ? p.window.sent : p.window.received), kError);
        }
    }
#endif
    for (uint32_t distance = 1, slot = 0; distance <= limit; distance <<= 1, ++slot) {
        const bool receive = distance <= pre;
#if !defined(__DAV_C310_CUBE__)
        if constexpr (!Cube) {
            // The sender reads the inclusive suffix after composition drains.
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 0 && distance <= post && healthy) {
                healthy = ScanSendRound(p, distance, slot);
            }
            if (worker == p.controlWorker && lane == 1 && receive && healthy) {
                healthy = ScanReceiveRound(p, slot);
            }
#if defined(KCP_SHMEM_SCAN_PREPARE_RECEIVER) && defined(__DAV_C310_VEC__)
            if (slot == 0 && prepareFirstPair) {
                // At a receive-only rank, a shared control lane can prepare
                // here after its first receive and before subsequent rounds.
                work.PrepareScanFirstPair();
            }
#endif
            SyncAll<true>();
        }
#endif
        if (receive) {
            ++receivedRounds;
        }
        // A packed seam may have unrelated incoming and outgoing sequences.
        if (compute && receive && p.segments == 1 && distance <= post / 2) {
            for (uint32_t head = worker; head < p.heads; head += p.workers) {
                work.template ScanApply<true>(slot, head);
            }
        }
    }
    if (compute && receivedRounds != 0) {
        // The farthest interval is earliest. Apply the nearer intervals next.
        for (uint32_t head = worker; head < p.heads; head += p.workers) {
            work.SeedState(receivedRounds - 1, head);
            for (uint32_t slot = receivedRounds - 1; slot > 0; --slot) {
                work.template ScanApply<false>(slot - 1, head);
            }
        }
    }
#if !defined(__DAV_C310_CUBE__)
    if constexpr (!Cube) {
        if (worker == p.controlWorker && lane == 0) {
            Mark(p.arena + p.window.sent, healthy ? p.epoch : kError);
        }
        // All readers have finished with the slots before credits are returned.
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 1) {
            ScanRelease(p, pre, healthy);
        }
    }
#endif
    if (compute) {
        const uint32_t remainingSegments = p.segments - static_cast<uint32_t>(tailForwardReady);
        for (uint32_t segment = 0; segment < remainingSegments; ++segment) {
#if defined(KCP_SHMEM_SCAN_PREPARE_RECEIVER) && defined(__DAV_C310_VEC__)
            work.RunSegment(segment, segment == 0 && pre != 0, prepareFirstPair);
#else
            work.RunSegment(segment, segment == 0 && pre != 0);
#endif
        }
    }
}

template<bool Cube, class Compute>
__aicore__ inline void RunForwardSchedule(const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
    const bool compute = worker < p.workers;
#if defined(KCP_SHMEM_REUSE_ZERO_TAIL) && (defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__))
    const bool packedRelay = (p.ranks == 6 && p.wholeWorldSequence >= 4) ||
                             (p.ranks == 4 && (p.wholeWorldSequence == 5 || p.wholeWorldSequence == 9) && (p.heads == 32 || p.heads == 96));
    if (packedRelay && p.workers == 28 &&
        !p.relativeScores && p.useGateInKernel && !p.saveFinal && p.caches.h0 == nullptr) {
        if (p.exchangeMode == kExchangeScan && p.controlWorker == 27) {
            StateRelay(p, work, worker, lane);
            return;
        }
        if (p.exchangeMode == kExchangeNone) {
            for (uint32_t segment = 0; segment < p.segments; ++segment) {
                work.PackedLocal(segment);
            }
#if defined(__DAV_C310_VEC__)
            if (worker == 0 && lane == 0 && !Wait(p.arena + p.window.completed, kError)) {
                Mark(p.arena + p.window.completed, p.epoch);
            }
#endif
            return;
        }
    }
    if (p.workers == 28 && p.controlWorker == 27 && p.segments == 1 &&
        !p.relativeScores && p.useGateInKernel && p.caches.h0 == nullptr) {
        if (p.wholeWorldSequence >= 2 && (p.ranks == 4 || p.ranks == 8) &&
            (p.heads == 32 || p.heads == 96) && p.exchangeMode == kExchangeScan) {
            StateRelay(p, work, worker, lane);
            return;
        }
        if (p.wholeWorldSequence == 1 && p.ranks == 4 && p.heads == 32 &&
            p.exchangeMode == kExchangeGatherPruned) {
            HeadSummary32Forward<false>(p, work, worker, lane);
            return;
        }
        if (p.wholeWorldSequence == 1 && p.ranks == 4 && p.heads == 96) {
            if (p.exchangeMode == kExchangeGatherPruned) {
                HeadSummaryForward<false>(p, work, worker, lane);
                return;
            }
            if (p.exchangeMode == kExchangeScan) {
                HeadSummaryForward<true>(p, work, worker, lane);
                return;
            }
        }
    }
#endif
    const bool localDirect = p.exchangeMode == kExchangeDirect && p.firstSource == p.rank && p.postNumRanks == 0;
    if (p.exchangeMode == kExchangeNone || localDirect) {
        if (compute) {
            for (uint32_t segment = 0; segment < p.segments; ++segment) {
                work.RunSegment(segment, false);
            }
        }
#if !defined(__DAV_C310_CUBE__)
        if constexpr (!Cube) {
            // The host drains the stream before reading the completion word.
            if (worker == 0 && lane == 0 && !Wait(p.arena + p.window.completed, kError)) {
                Mark(p.arena + p.window.completed, p.epoch);
            }
        }
#endif
        return;
    }
    const bool incoming = p.firstSource < p.rank;
    const bool scan = p.exchangeMode == kExchangeScan;
#if defined(KCP_SHMEM_REUSE_ZERO_TAIL) && (defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__))
    // A packed rank can receive for its first sequence and start a different
    // sequence in its tail. The tail's zero-state forward already produces E.
    const bool reuseTail = !p.relativeScores && p.postNumRanks != 0 && (!incoming || p.segments > 1) &&
        (p.caches.h0 == nullptr || !p.useGateInKernel);
#else
    constexpr bool reuseTail = false;
#endif
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
    // The control worker owns no head in the second wave. Send the first
    // wave's completed state while other groups finish the remaining heads.
    const bool stagedSend = p.exchangeMode == kExchangeGatherPruned && !p.relativeScores &&
        !p.useGateInKernel && p.postNumRanks != 0 && p.heads > p.workers &&
        p.heads - p.workers <= p.controlWorker;
#endif
    if (p.postNumRanks != 0) {
        const uint32_t sendSlot = scan ? p.window.signals : p.rank;
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
        const uint32_t waves = stagedSend ? 2 : 1;
        for (uint32_t wave = 0; wave < waves; ++wave) {
            const uint32_t firstHead = wave * p.workers;
            const uint32_t lastHead = stagedSend && wave == 0 ? p.workers : p.heads;
            if (compute && firstHead + worker < lastHead) {
#if defined(KCP_SHMEM_REUSE_ZERO_TAIL)
                if (reuseTail) {
                    work.ForwardZeroTail(sendSlot, firstHead, lastHead);
                } else
#endif
                {
                    work.Summary(sendSlot, firstHead, lastHead);
                }
            }
#if defined(__DAV_C310_VEC__)
            SyncAll<true>();
            if (stagedSend && wave == 0 && worker == p.controlWorker && lane == 0) {
                GatherSend(p, 0, p.workers);
            }
#endif
        }
#else
        if (compute) {
            work.Summary(sendSlot);
        }
        if constexpr (!Cube) {
            SyncAll<true>();
        }
#endif
    }
    if (scan) {
        RunScanForward<Cube>(p, work, worker, lane, reuseTail);
        return;
    }
    if constexpr (Cube) {
        if (!compute) {
            return;
        }
#if !defined(__DAV_C310_CUBE__)
    } else if (worker == p.controlWorker) {
        // A shared group's AIC can wait on its local AIV handoff while
        // these two lanes publish and receive the current summaries.
        if (lane == 0) {
#if defined(__DAV_C310_VEC__)
            GatherSend(p, stagedSend ? p.workers : 0);
#else
            GatherSend(p);
#endif
        } else {
            GatherReceive(p);
        }
#endif
    }
    const uint32_t remainingSegments = p.segments - static_cast<uint32_t>(reuseTail);
    for (uint32_t phase = 0; phase <= remainingSegments; ++phase) {
        const bool dependent = compute && incoming && phase + 1 == remainingSegments;
        const bool last = phase == remainingSegments;
        if (dependent) {
#if !defined(__DAV_C310_CUBE__)
            if constexpr (!Cube) {
                // Keep the MIX command sequence matched on failure. The
                // completion word carries the failed receive to the caller.
                Wait(p.arena + p.window.received, p.epoch);
            }
#endif
            work.Merge();
        }
#if !defined(__DAV_C310_CUBE__)
        if constexpr (!Cube) {
            if (!compute || dependent || (last && !incoming)) {
                SyncAll<true>();
                if (worker == p.controlWorker && lane == 1) {
                    GatherRelease(p);
                }
                if (!compute) {
                    return;
                }
                if (dependent && worker == 0 && lane == 0) {
                    TraceGather(3);
                    TraceGather(4);
                }
            }
        }
#endif
        if (last) {
            break;
        }
        const uint32_t segment = dependent ? 0 : phase + static_cast<uint32_t>(incoming);
        work.RunSegment(segment, dependent);
    }
}

} // namespace KcpShmem
