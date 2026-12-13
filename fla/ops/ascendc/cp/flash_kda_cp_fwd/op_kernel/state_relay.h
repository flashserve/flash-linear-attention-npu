// CP4 contiguous raw inference. All offsets are symmetric across PEs.
#pragma once
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
namespace KcpShmem {
constexpr uint32_t kRelayWidth = 28;
constexpr uint32_t kRelayHeads = 96;

#if defined(__DAV_C310_VEC__)
// Scratch block 31 is never assigned to a worker on the guarded 28-group path.
// The diagnostic ring ends inside block 30. Fallback kernels use workers 0..27.
__aicore__ inline GM_ADDR RelayLine(const GatherForward& p, uint32_t index)
{
    return p.arena + p.window.scratch + 31 * kPrefixWorker + index * kLine;
}
enum RelayLines : uint32_t {
    kIncoming = 0, kProduced = kIncoming + kRelayHeads,
    kStage = kProduced + 2 * kRelayHeads, kCredit = kStage + kRelayWidth,
    kFailed, kProbeAck, kProbeStage, kRelayLinesEnd
};
static_assert(kRelayLinesEnd * kLine <= kPrefixWorker);

__aicore__ inline bool RelayWait(const GatherForward& p, GM_ADDR signal, uint32_t count = 1)
{
    if (Wait(signal, p.epoch, count)) { return true; }
    Mark(RelayLine(p, kFailed), kError);
    return false;
}

__aicore__ inline void RelaySend(const GatherForward& p, uint32_t worker, uint32_t first, uint32_t count)
{
    if (!RelayWait(p, RelayLine(p, kProduced + 2 * first), 2 * count) ||
        !RelayWait(p, RelayLine(p, kCredit))) { return; }
    const uint32_t peer = p.rankToPe[p.rank + 1];
    WaveEvent(p, 41, first);
    PutBytes(p.Slot(0) + first * kState, p.Slot(p.window.signals) + first * kState, count * kState, peer);
    WaveEvent(p, 42, first);
    Publish(RelayLine(p, kIncoming + first), RelayLine(p, kStage + worker), p.epoch, peer, 1);
    WaveEvent(p, 43, first);
}
#endif

template<class Compute>
__aicore__ inline void StateRelay(const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
    const bool packedWave = p.wholeWorldSequence == 9;
    const bool packed = p.wholeWorldSequence >= 4;
    const bool byHead = p.wholeWorldSequence >= 3;
    const bool incoming = packed ? p.firstSource < p.rank : p.rank != 0;
    const bool outgoing = packed ? p.postNumRanks != 0 : p.rank + 1 < p.ranks;
    const bool tailFirst = p.wholeWorldSequence == 5 && outgoing && p.segments > 1;
#if defined(__DAV_C310_VEC__)
    if (outgoing && worker == p.controlWorker && lane == 0) {
        GM_ADDR credit = p.arena + p.window.free;
        if (Wait(credit, 1)) {
            Mark(credit, 0);
            Mark(RelayLine(p, kCredit), p.epoch);
        } else {
            Mark(RelayLine(p, kCredit), kError);
            Mark(RelayLine(p, kFailed), kError);
        }
    }
#endif
    if (packed) {
        for (uint32_t step = 0; step < p.segments; ++step) {
            // An outgoing tail with a local start has no incoming dependency.
            // The consumer can process its other independent sequences before its first one.
            uint32_t segment = step;
            if (outgoing && p.segments > 1) {
                segment = step == 0 ? p.segments - 1 : step - 1;
            }
            if ((p.wholeWorldSequence == 5 || packedWave) && incoming && p.segments > 1) {
                if (outgoing) {
                    segment = step == 0 ? p.segments - 1 : (step + 1 == p.segments ? 0 : step);
                } else {
                    segment = step + 1 == p.segments ? 0 : step + 1;
                }
            }
            const bool initial = incoming && segment == 0;
            const bool send = outgoing && segment + 1 == p.segments;
            // Move only independent segment heads. The producer and consumer of
            // each boundary state retain their original physical worker assignments.
            const uint32_t logicalWorker = initial || send ? worker :
                (worker + segment * (p.heads % kRelayWidth)) % kRelayWidth;
            for (uint32_t first = 0; first < p.heads; first += kRelayWidth) {
                const uint32_t head = first + logicalWorker;
                if (head >= p.heads) { continue; }
#if defined(__DAV_C310_VEC__)
                if (initial) { RelayWait(p, RelayLine(p, kIncoming + (packedWave ? first : head))); }
#endif
                work.PackedHead(head, initial, send, segment);
#if defined(__DAV_C310_VEC__)
                if (send) {
                    PipeBarrier<PIPE_ALL>();
                    Mark(RelayLine(p, kProduced + 2 * head + lane), p.epoch);
                    if (lane == 0 && (!packedWave || worker == 0)) {
                        const uint32_t remaining = p.heads - first;
                        const uint32_t count = remaining < kRelayWidth ? remaining : kRelayWidth;
                        RelaySend(p, worker, packedWave ? first : head, packedWave ? count : 1);
                    }
                }
#endif
            }
        }
    } else {
        for (uint32_t first = 0; first < p.heads; first += kRelayWidth) {
            const uint32_t head = first + worker;
            const uint32_t count = p.heads - first < kRelayWidth ? p.heads - first : kRelayWidth;
            if (worker < count) {
                for (uint32_t step = 0; step < p.segments; ++step) {
                    const uint32_t segment = tailFirst ? (step == 0 ? p.segments - 1 : step - 1) : step;
                    const bool initial = incoming && segment == 0;
                    const bool send = outgoing && segment + 1 == p.segments;
                    WaveEvent(p, 40, head);
#if defined(__DAV_C310_VEC__)
                    if (initial) {
                        RelayWait(p, RelayLine(p, kIncoming + (byHead ? head : first)));
                        WaveEvent(p, 44, head);
                    }
#endif
                    work.RelayHead(first, first + count, initial, send, segment);
                    WaveEvent(p, 45, head);
#if defined(__DAV_C310_VEC__)
#ifdef KCP_RELAY_PROBE
                    if (p.tokens == 1024 && p.rank == 1 && head == 5 && lane == 0) {
                        // Completion of the real forward implies its first H0 MMAD has issued.
                        Publish(RelayLine(p, kProbeAck), RelayLine(p, kProbeStage), p.epoch, p.rankToPe[0]);
                    }
                    if (p.tokens == 1024 && p.rank == 0 && head == 0 && lane == 0) {
                        WaveEvent(p, 46, head);
                        if (byHead) {
                            RelayWait(p, RelayLine(p, kProbeAck));
                        } else {
                            const auto start = GetSystemCycle();
                            while (GetSystemCycle() - start < 5000000) {}
                        }
                        WaveEvent(p, 47, head);
                    }
#endif
                    if (send) {
                        PipeBarrier<PIPE_ALL>();
                        Mark(RelayLine(p, kProduced + 2 * head + lane), p.epoch);
                        if (byHead && lane == 0) { RelaySend(p, worker, head, 1); }
                    }
#endif
                }
            }
#if defined(__DAV_C310_VEC__)
            if (outgoing && !byHead && worker == p.controlWorker && lane == 0) {
                RelaySend(p, worker, first, count);
            }
#endif
        }
    }
#if defined(__DAV_C310_VEC__)
    SyncAll<true>();
    if (worker == p.controlWorker && lane == 1) {
        if (incoming) {
            Publish(p.arena + p.window.free, p.arena + p.window.staging + kLine, 1, p.rankToPe[p.rank - 1]);
        }
        const bool ok = !Wait(p.arena + p.window.completed, kError) &&
                        !Wait(RelayLine(p, kFailed), kError);
        Mark(p.arena + p.window.sent, ok ? p.epoch : kError);
        Mark(p.arena + p.window.received, ok ? p.epoch : kError);
        Mark(p.arena + p.window.completed, ok ? p.epoch : kError);
    }
#endif
}
} // namespace KcpShmem
#endif
