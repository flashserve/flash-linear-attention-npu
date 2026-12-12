// Per-head ordered exchange for the guarded CP4, H96, 28-group raw path.
#pragma once
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
namespace KcpShmem {
constexpr uint32_t kHeadWidth = 28;
constexpr uint32_t kHeadCount = 96;
#if defined(__DAV_C310_VEC__)
enum HeadSignals : uint32_t {
    HeadIncoming, HeadProduced = 4 * kHeadCount, HeadComposed = HeadProduced + 2 * kHeadCount,
    HeadDrained = HeadComposed + 2 * kHeadCount, HeadStage = HeadDrained + kHeadCount,
    HeadCredit = HeadStage + kHeadWidth, HeadFailure, HeadLines
};
static_assert(HeadLines * kLine <= kPrefixWorker);

__aicore__ inline GM_ADDR HeadLine(const GatherForward& p, uint32_t idx)
{
    return p.arena + p.window.scratch + 31 * kPrefixWorker + idx * kLine;
}

__aicore__ inline bool HeadWait(const GatherForward& p, uint32_t idx, uint32_t count = 1)
{
    if (Wait(HeadLine(p, idx), p.epoch, count)) { return true; }
    Mark(HeadLine(p, HeadFailure), kError);
    return false;
}

// Every payload peer holds its original whole-slot credit until all heads drain.
template<bool Scan>
__aicore__ inline void HeadCredits(const GatherForward& p, bool finish)
{
    for (uint32_t slot = 0; slot < p.window.signals; ++slot) {
        const uint32_t peer = Scan ? p.rank + (1U << slot) : slot;
        if (peer == p.rank || peer >= p.ranks) { continue; }
        if (!finish) {
            auto* free = p.arena + p.window.free + slot * kLine;
            if (!Wait(free, 1)) {
                Mark(HeadLine(p, HeadCredit), kError);
                Mark(HeadLine(p, HeadFailure), kError);
                return;
            }
            Mark(free, 0);
            if (!Scan && peer < p.rank) {
                // This source has no payload for that peer at any head.
                Publish(p.arena + p.window.ready + p.rank * kLine, p.arena + p.window.staging,
                        p.epoch, p.rankToPe[peer], 0);
            }
        } else if (Scan || peer > p.rank) {
            Publish(p.arena + p.window.ready + (Scan ? slot : p.rank) * kLine,
                    p.arena + p.window.staging, p.epoch, p.rankToPe[peer], peer > p.rank);
        }
    }
    if (!finish) { Mark(HeadLine(p, HeadCredit), p.epoch); }
}

template<bool Scan>
__aicore__ inline void HeadPut(const GatherForward& p, uint32_t head, uint32_t dest,
                               uint32_t slot, uint32_t worker)
{
    const uint32_t channel = Scan ? slot : p.rank;
    const uint32_t tag = Scan ? slot * 128 + head : head * 8 + dest;
    WaveEvent(p, Scan ? 11 : 5, tag);
    PutBytes(p.Slot(channel, head), p.Slot(Scan ? p.window.signals : p.rank, head),
             kSummary, p.rankToPe[dest]);
    WaveEvent(p, Scan ? 12 : 6, tag);
    Publish(HeadLine(p, channel * kHeadCount + head), HeadLine(p, HeadStage + worker),
            p.epoch, p.rankToPe[dest], 1);
}
#endif

template<bool Scan, class Compute>
__aicore__ inline void HeadSummaryForward(const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
#if defined(__DAV_C310_VEC__)
    const bool controller = worker == p.controlWorker && lane == 0;
    if (controller) { HeadCredits<Scan>(p, false); }
#endif
    for (uint32_t begin = 0; begin < 4;) {
        // Once head 56 is reached the mixed ranks publish the last two waves
        // consecutively so rank 3 can consume tail H0 during their local forwards.
        const uint32_t depth = (Scan || begin == 2) && (p.rank == 1 || p.rank == 2) ? 2 : 1;
        for (uint32_t b = begin; b < begin + depth; ++b) {
            const uint32_t first = b * kHeadWidth, head = first + worker;
            if (head >= kHeadCount || p.rank == 3) { continue; }
            const uint32_t last = first + kHeadWidth < kHeadCount ? first + kHeadWidth : kHeadCount;
            WaveEvent(p, 1, head);
            const uint32_t source = Scan ? p.window.signals : p.rank;
            if (p.rank == 0) { work.ForwardZeroTail(source, first, last); }
            else { work.Summary(source, first, last); }
            WaveEvent(p, 2, head);
#if defined(__DAV_C310_VEC__)
            PipeBarrier<PIPE_ALL>();
            Mark(HeadLine(p, HeadProduced + 2 * head + lane), p.epoch);
            if (lane == 0 && HeadWait(p, HeadProduced + 2 * head, 2) && HeadWait(p, HeadCredit)) {
                if constexpr (Scan) {
                    HeadPut<true>(p, head, p.rank + 1, 0, worker);
                    if (p.rank == 1) { Mark(HeadLine(p, HeadDrained + head), p.epoch); }
                    if (p.rank == 0) { HeadPut<true>(p, head, 2, 1, worker); }
                } else {
                    for (uint32_t peer = p.rank + 1; peer < p.ranks; ++peer) {
                        HeadPut<false>(p, head, peer, 0, worker);
                    }
                }
            }
#endif
            if constexpr (Scan) {
                if (p.rank == 1) {
#if defined(__DAV_C310_VEC__)
                    HeadWait(p, head);
                    WaveEvent(p, 37, head);
                    HeadWait(p, HeadDrained + head);
#endif
                    WaveEvent(p, 15, head);
                    work.template ScanApply<true>(0, head);
                    WaveEvent(p, 16, head);
#if defined(__DAV_C310_VEC__)
                    PipeBarrier<PIPE_ALL>();
                    Mark(HeadLine(p, HeadComposed + 2 * head + lane), p.epoch);
                    if (lane == 0 && HeadWait(p, HeadComposed + 2 * head, 2) && HeadWait(p, HeadCredit)) {
                        HeadPut<true>(p, head, 3, 1, worker);
                    }
#endif
                }
            }
        }
        for (uint32_t b = begin; b < begin + depth; ++b) {
            const uint32_t wave = b * kHeadWidth;
            // The tail's local forward and local summary have independent inputs.
            // Workers 0..11 publish the summary, workers 12..23 consume upstream H0.
            const bool splitTail = b == 3 && (p.rank == 1 || p.rank == 2);
            if (splitTail && worker < 12) { continue; }
            const uint32_t first = splitTail ? wave - 12 : wave;
            const uint32_t head = first + worker;
            if (head >= kHeadCount || p.rank == 0) { continue; }
            const uint32_t last = wave + kHeadWidth < kHeadCount ? wave + kHeadWidth : kHeadCount;
            const uint32_t seed = Scan && p.rank >= 2 ? 1 : 0;
#if defined(__DAV_C310_VEC__)
            HeadWait(p, seed * kHeadCount + head);
            WaveEvent(p, 37, seed * 128 + head);
#endif
            WaveEvent(p, 17, head);
            work.SeedState(seed, head);
            const uint32_t sources = Scan ? (p.rank >= 2 ? 2 : 1) : p.rank;
            for (uint32_t i = 1; i < sources; ++i) {
                const uint32_t slot = Scan ? 0 : i;
#if defined(__DAV_C310_VEC__)
                HeadWait(p, slot * kHeadCount + head);
                WaveEvent(p, 37, slot * 128 + head);
#endif
                work.template ScanApply<false>(slot, head);
            }
#if defined(__DAV_C310_VEC__)
            PipeBarrier<PIPE_ALL>();
#endif
            WaveEvent(p, 18, head);
            work.RunRange(first, last);
        }
        begin += depth;
    }
#if defined(__DAV_C310_VEC__)
    SyncAll<true>();
    if (controller) {
        bool ok = !Wait(HeadLine(p, HeadFailure), kError);
        if (ok) { HeadCredits<Scan>(p, true); }
        Mark(p.arena + p.window.sent, ok ? p.epoch : kError);
        if constexpr (Scan) {
            for (uint32_t slot = 0; (1U << slot) <= p.rank && ok; ++slot) {
                ok = ScanReceiveRound(p, slot);
            }
            ScanRelease(p, p.rank, ok);
        } else {
            GatherReceive(p);
            GatherRelease(p);
        }
    }
#endif
}
template<bool Scan, class Compute>
__aicore__ inline void HeadSummary32Forward(const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
#if defined(__DAV_C310_VEC__)
    const bool controller = worker == p.controlWorker && lane == 0;
    if (controller) { HeadCredits<Scan>(p, false); }
#endif
    for (uint32_t begin = 0; begin < 2;) {
        // Once head 0 is reached the mixed ranks publish the last two waves
        // consecutively so rank 3 can consume tail H0 during their local forwards.
        const uint32_t depth = (Scan || begin == 0) && (p.rank == 1 || p.rank == 2) ? 2 : 1;
        for (uint32_t b = begin; b < begin + depth; ++b) {
            const uint32_t first = b * kHeadWidth, head = first + worker;
            if (head >= 32 || p.rank == 3) { continue; }
            const uint32_t last = first + kHeadWidth < 32 ? first + kHeadWidth : 32;
            WaveEvent(p, 1, head);
            const uint32_t source = Scan ? p.window.signals : p.rank;
            if (p.rank == 0) { work.ForwardZeroTail(source, first, last); }
            else { work.Summary(source, first, last); }
            WaveEvent(p, 2, head);
#if defined(__DAV_C310_VEC__)
            PipeBarrier<PIPE_ALL>();
            Mark(HeadLine(p, HeadProduced + 2 * head + lane), p.epoch);
            if (lane == 0 && HeadWait(p, HeadProduced + 2 * head, 2) && HeadWait(p, HeadCredit)) {
                if constexpr (Scan) {
                    HeadPut<true>(p, head, p.rank + 1, 0, worker);
                    if (p.rank == 1) { Mark(HeadLine(p, HeadDrained + head), p.epoch); }
                    if (p.rank == 0) { HeadPut<true>(p, head, 2, 1, worker); }
                } else {
                    for (uint32_t peer = p.rank + 1; peer < p.ranks; ++peer) {
                        HeadPut<false>(p, head, peer, 0, worker);
                    }
                }
            }
#endif
            if constexpr (Scan) {
                if (p.rank == 1) {
#if defined(__DAV_C310_VEC__)
                    HeadWait(p, head);
                    WaveEvent(p, 37, head);
                    HeadWait(p, HeadDrained + head);
#endif
                    WaveEvent(p, 15, head);
                    work.template ScanApply<true>(0, head);
                    WaveEvent(p, 16, head);
#if defined(__DAV_C310_VEC__)
                    PipeBarrier<PIPE_ALL>();
                    Mark(HeadLine(p, HeadComposed + 2 * head + lane), p.epoch);
                    if (lane == 0 && HeadWait(p, HeadComposed + 2 * head, 2) && HeadWait(p, HeadCredit)) {
                        HeadPut<true>(p, head, 3, 1, worker);
                    }
#endif
                }
            }
        }
        for (uint32_t b = begin; b < begin + depth; ++b) {
            const uint32_t wave = b * kHeadWidth;
            // The tail's local forward and local summary have independent inputs.
            // Workers 0..3 publish the summary, workers 4..7 consume upstream H0.
            const bool splitTail = b == 1 && (p.rank == 1 || p.rank == 2);
            if (splitTail && worker < 4) { continue; }
            const uint32_t first = splitTail ? wave - 4 : wave;
            const uint32_t head = first + worker;
            if (head >= 32 || p.rank == 0) { continue; }
            const uint32_t last = wave + kHeadWidth < 32 ? wave + kHeadWidth : 32;
            const uint32_t seed = Scan && p.rank >= 2 ? 1 : 0;
#if defined(__DAV_C310_VEC__)
            HeadWait(p, seed * kHeadCount + head);
            WaveEvent(p, 37, seed * 128 + head);
#endif
            WaveEvent(p, 17, head);
            work.SeedState(seed, head);
            const uint32_t sources = Scan ? (p.rank >= 2 ? 2 : 1) : p.rank;
            for (uint32_t i = 1; i < sources; ++i) {
                const uint32_t slot = Scan ? 0 : i;
#if defined(__DAV_C310_VEC__)
                HeadWait(p, slot * kHeadCount + head);
                WaveEvent(p, 37, slot * 128 + head);
#endif
                work.template ScanApply<false>(slot, head);
            }
#if defined(__DAV_C310_VEC__)
            PipeBarrier<PIPE_ALL>();
#endif
            WaveEvent(p, 18, head);
            work.RunRange(first, last);
        }
        begin += depth;
    }
#if defined(__DAV_C310_VEC__)
    SyncAll<true>();
    if (controller) {
        bool ok = !Wait(HeadLine(p, HeadFailure), kError);
        if (ok) { HeadCredits<Scan>(p, true); }
        Mark(p.arena + p.window.sent, ok ? p.epoch : kError);
        if constexpr (Scan) {
            for (uint32_t slot = 0; (1U << slot) <= p.rank && ok; ++slot) {
                ok = ScanReceiveRound(p, slot);
            }
            ScanRelease(p, p.rank, ok);
        } else {
            GatherReceive(p);
            GatherRelease(p);
        }
    }
#endif
}
} // namespace KcpShmem
#endif
