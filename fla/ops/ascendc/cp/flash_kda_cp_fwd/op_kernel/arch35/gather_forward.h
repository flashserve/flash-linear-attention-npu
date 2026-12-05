// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "../forward_schedule.h"

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#include "../affine_rows.h"
#if defined(KCP_SHMEM_SCAN_L1_SUMMARY)
#include "chunk32_l1_summary.h"
#else
#include "chunk32_summary.h"
#endif
#include "chunk32_w_cache.h"
#include "../chunk_recurrence.h"

namespace KcpShmem {
using namespace AscendC;
using Arch35::WindowForward;
using Arch35::tokens_per_group;

constexpr bool kIsCube =
#if defined(__DAV_C310_CUBE__)
    true;
#else
    false;
#endif

constexpr uint32_t kDim = KcpSummary32::kDim;
constexpr uint32_t kRowsPerLane = kDim / 2;
constexpr uint16_t kProductInput = 8;
constexpr uint16_t kProductOutput = 9;
static_assert(KcpSummary32::kScratchBytes <= kPrefixWorker);
static_assert(KcpSummary32::kPayload * sizeof(float) == kSummary);

__aicore__ inline void GatherMerge(const GatherForward& p, uint32_t worker, uint32_t lane)
{
    auto* product = p.arena + p.window.scratch + uint64_t{worker} * kPrefixWorker;
#if defined(__DAV_C310_CUBE__)
    TPipe pipe;
    KcpState::ChunkGemmTiles<64, kDim, float> gemm;
    gemm.Init(pipe);
#endif
    for (uint32_t head = worker; head < p.heads; head += p.workers) {
#if defined(__DAV_C310_VEC__)
        MovePrefixRows(p.State(head), p.Slot(p.firstSource, head), lane, kDim, 2 * kDim);
#endif
        for (uint32_t source = p.firstSource + 1; source < p.rank; ++source) {
            auto* summary = p.Slot(source, head);
#if defined(__DAV_C310_CUBE__)
            CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput);
            CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput + 16);
            gemm.template Run<kDim, kDim, kDim, float>(
                summary + kDim * sizeof(float), p.State(head), product, 2 * kDim);
            CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput);
            CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput + 16);
#else
            CrossCoreSetFlag<4, PIPE_MTE3>(kProductInput);
            CrossCoreWaitFlag<4, PIPE_MTE2>(kProductOutput);
            MovePrefixRows(p.State(head), product, lane, kDim, kDim, summary);
#endif
        }
    }
}

#if defined(__DAV_C310_VEC__)
using GatherForwardVector = WindowForward<bfloat16_t, true, true>;

__aicore__ inline void BindGatherForwardVector(
    GatherForwardVector& forward, const GatherForward& p, uint32_t windows, uint32_t segment, uint32_t head)
{
    union { float value; uint32_t bits; } bound{p.lowerBound}, eps{1.0e-6f};
    forward.Init(windows, 0, bound.bits, p.alpha, p.gate, p.q, p.k, p.v, p.beta,
                 p.bias, p.output, p.output, nullptr, p.finalState, 0, p.saveFinal, p.tokens,
                 1, p.heads * p.segments, p.heads, p.workers, 2,
                 reinterpret_cast<uint64_t>(p.offsets), eps.bits, p.gateFlags);
    forward.SetStateVFirst(p.stateVFirst);
    forward.queryScale = p.queryScale;
    forward.inputStrides = p.inputStrides;
    forward.template BindTaskVarlen<int32_t, true>(segment * p.heads + head);
}
#endif

template<bool SaveTraining>
__aicore__ inline void GatherRunSegment(
    const GatherForward& p, uint32_t worker, uint32_t lane, uint32_t segment, bool initial,
    [[maybe_unused]] bool firstPairReady, [[maybe_unused]] GM_ADDR outbound = nullptr)
{
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t length = bounds[segment + 1] - bounds[segment];
    const uint32_t windows = (length + tokens_per_group - 1) / tokens_per_group;
    const auto& cache = p.caches;
#if defined(__DAV_C310_CUBE__)
    WindowForward<bfloat16_t> forward;
#else
    GatherForwardVector forward;
#endif
    for (uint32_t head = worker; head < p.heads; head += p.workers) {
#if defined(__DAV_C310_CUBE__)
        forward.Init();
        if constexpr (SaveTraining) {
            forward.BindValueCache(cache.vNew, head, p.tokens, bounds[segment], length);
        }
        forward.ProcessTask(windows);
        if constexpr (SaveTraining) {
            KcpWCache::Run({cache.w, cache.akk, cache.kHat, cache.gk, cache.betaEff},
                          uint64_t{head} * p.tokens + bounds[segment], length);
        }
#else
        BindGatherForwardVector(forward, p, windows, segment, head);
        if (initial) {
            forward.has_istate = 1;
            forward.istate_gm.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(p.State(head)) + lane * kRowsPerLane * kDim);
        }
        forward.BindStateCache(cache.h, cache.chunks, segment, head);
        if constexpr (SaveTraining) {
            forward.BindMatrixCache(cache.aqk, cache.akk, head);
            forward.BindPrepareCache({cache.qHat, cache.kHat, cache.qRstd, cache.kRstd, cache.betaEff}, head);
            forward.BindActivationCache({cache.gk, cache.qg, cache.kg}, head);
            GM_ADDR saved = segment == 0 ? cache.h0 + head * kState : nullptr;
            forward.ProcessBoundTask(windows, false, nullptr, true, saved);
        } else {
#if defined(KCP_SHMEM_SCAN_PREPARE_RECEIVER)
            // Binding reset the cursor. Pair 0 is already in UB on the prepared path.
            forward.gqkdb_cnt = static_cast<uint32_t>(firstPairReady);
#endif
            GM_ADDR outgoing = outbound == nullptr ? nullptr : outbound + head * kSummary;
            forward.ProcessBoundTask(windows, firstPairReady, outgoing, false);
        }
        PipeBarrier<PIPE_ALL>();
        if constexpr (SaveTraining) {
            KcpWCache::Run({cache.w, cache.akk, cache.kHat, cache.gk, cache.betaEff},
                          uint64_t{head} * p.tokens + bounds[segment], length, lane);
        }
#endif
    }
}

template <bool Compose>
__aicore__ inline void ApplyScanProduct(const GatherForward& p, uint32_t worker, uint32_t lane,
                                       uint32_t slot, uint32_t head)
{
    GM_ADDR earlier = p.Slot(slot, head);
    GM_ADDR later = Compose ? p.Slot(p.window.signals, head) : earlier;
    GM_ADDR rhs = Compose ? earlier : p.State(head);
    GM_ADDR product = p.arena + p.window.scratch + uint64_t{worker} * kPrefixWorker;
#if defined(__DAV_C310_CUBE__)
    TPipe pipe;
    KcpState::ChunkGemmTiles<64, kDim, float> gemm;
    gemm.Init(pipe);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput + 16);
    constexpr uint32_t cols = Compose ? 2 * kDim : kDim;
    gemm.template Run<kDim, cols, kDim, float>(later + kDim * sizeof(float), rhs, product, 2 * kDim);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput + 16);
#else
    CrossCoreSetFlag<4, PIPE_MTE3>(kProductInput);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductOutput);
    if constexpr (Compose) {
        MovePrefixRows(later + kDim * sizeof(float), product + kDim * sizeof(float), lane, 2 * kDim, 2 * kDim);
        MovePrefixRows(later, product, lane, 2 * kDim, 2 * kDim, later);
    } else {
        MovePrefixRows(p.State(head), product, lane, kDim, kDim, later);
    }
#endif
}

template<bool ContiguousHeadMajor>
class ForwardComputeArch35 {
public:
    __aicore__ inline ForwardComputeArch35(const GatherForward& p, GM_ADDR workspace, uint32_t worker, uint32_t lane)
        : p_(p), workspace_(workspace), worker_(worker), lane_(lane)
    {}

    __aicore__ inline void Summary(uint32_t sendSlot)
    {
        if constexpr (!ContiguousHeadMajor) {
            if (!p_.safeGate || !p_.useGateInKernel) {
                RunChunkRecurrence<kIsCube, false>(p_, workspace_, p_.segments - 1, nullptr, p_.Slot(sendSlot));
                return;
            }
        }
        const uint32_t first = (p_.segments - 1) * p_.heads;
        KcpSummary32::Schedule schedule{p_.tokens, p_.heads, first + p_.heads, p_.workers, p_.offsets};
        schedule.firstTask = first;
        schedule.payloadBase = first;
        schedule.scratchStride = kPrefixWorker;
        schedule.gateFlags = p_.gateFlags;
        schedule.lowerBound = p_.lowerBound;
        schedule.inputStrides = p_.inputStrides;
#if defined(KCP_SHMEM_SCAN_RELEASE_DELTA)
        KcpSummary32::Run<int32_t, true, true, true>(
#elif defined(KCP_SHMEM_SCAN_SCORE_OVERLAP)
        KcpSummary32::Run<int32_t, true, true>(
#else
        KcpSummary32::Run<int32_t, true>(
#endif
            {p_.k, p_.v, p_.gate, p_.beta, p_.alpha, p_.bias, p_.Slot(sendSlot), p_.arena + p_.window.scratch, nullptr},
            schedule);
    }

#if defined(KCP_SHMEM_REUSE_ZERO_TAIL)
    __aicore__ inline void ForwardZeroTail(uint32_t sendSlot)
    {
        GatherRunSegment<false>(p_, worker_, lane_, p_.segments - 1, false, false, p_.Slot(sendSlot));
    }
#endif

#if defined(KCP_SHMEM_SCAN_PREPARE_RECEIVER) && defined(__DAV_C310_VEC__)
    __aicore__ inline void PrepareScanFirstPair()
    {
        // This path owns one head. Its local qplus starts at byte 16384,
        // above the prefix product's 16 KiB scratch window.
        const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
        const uint32_t length = bounds[1] - bounds[0];
        const uint32_t windows = (length + tokens_per_group - 1) / tokens_per_group;
        GatherForwardVector forward;
        BindGatherForwardVector(forward, p_, windows, 0, worker_);
        forward.PrepareBoundTaskFirstPair();
    }
#endif

    __aicore__ inline void RunSegment(uint32_t segment, bool initial, bool firstPairReady = false)
    {
        if constexpr (!ContiguousHeadMajor) {
            if (!p_.safeGate || !p_.useGateInKernel) {
                RunChunkRecurrence<kIsCube, true>(p_, workspace_, segment, initial ? p_.State(0) : nullptr,
                                                 p_.saveFinal ? p_.finalState : nullptr);
                return;
            }
        }
        if (p_.caches.h0 != nullptr) {
            GatherRunSegment<true>(p_, worker_, lane_, segment, initial, false);
        } else {
            GatherRunSegment<false>(p_, worker_, lane_, segment, initial, firstPairReady);
        }
    }

    __aicore__ inline void Merge()
    {
        GatherMerge(p_, worker_, lane_);
    }

    __aicore__ inline void SeedState(uint32_t slot, uint32_t head)
    {
#if defined(__DAV_C310_VEC__)
        MovePrefixRows(p_.State(head), p_.Slot(slot, head), lane_, kDim, 2 * kDim);
#endif
    }

    template<bool Compose>
    __aicore__ inline void ScanApply(uint32_t slot, uint32_t head)
    {
        ApplyScanProduct<Compose>(p_, worker_, lane_, slot, head);
    }

private:
    const GatherForward& p_;
    GM_ADDR workspace_;
    uint32_t worker_;
    uint32_t lane_;
};

template<bool ContiguousHeadMajor>
__aicore__ inline void RunGatherForward(const GatherForward& p, GM_ADDR workspace)
{
#if defined(__DAV_C310_CUBE__)
    constexpr bool cube = true;
    const uint32_t worker = GetBlockIdx();
    constexpr uint32_t lane = 0;
#else
    constexpr bool cube = false;
    const uint32_t worker = GetBlockIdx() / GetSubBlockNum();
    const uint32_t lane = GetSubBlockIdx();
#endif
    ForwardComputeArch35<ContiguousHeadMajor> compute(p, workspace, worker, lane);
    RunForwardSchedule<cube>(p, compute, worker, lane);
}
} // namespace KcpShmem
#endif
