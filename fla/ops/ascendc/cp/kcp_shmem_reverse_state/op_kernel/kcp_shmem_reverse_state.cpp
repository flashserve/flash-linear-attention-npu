// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "kernel_operator.h"
#include "kcp_shmem_reverse_state_tiling.h"

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#include "chunk32_bwd_recompute.h"
#include "forward_exchange.h"

namespace {
using namespace AscendC;
using namespace KcpShmem;

constexpr uint16_t kMergeInput = 1;
constexpr uint16_t kMergeOutput = 10;
static_assert(kReverseWorkerScratch == KcpReverse32::kScratchBytes);
static_assert(kReversePartialBytes == KcpReverse32::kGradPartialFloats * sizeof(float));
static_assert(kReverseGradWorkerBytes ==
    KcpReverse32::kLocalGradBytes + KcpReverse32::kGradExchangeBytes + kReversePartialBytes +
    KcpReverse32::kStateBytes + kState);

struct GradientBuffers {
    GM_ADDR v;
    GM_ADDR gate;
    GM_ADDR qHat;
    GM_ADDR kHat;
    GM_ADDR qRstd;
    GM_ADDR kRstd;
    GM_ADDR aLog;
    GM_ADDR bias;
    GM_ADDR h;
    GM_ADDR vNew;
    GM_ADDR h0;
    GM_ADDR dQ;
    GM_ADDR dK;
    GM_ADDR dGate;
    GM_ADDR dBeta;
    GM_ADDR dAlpha;
    GM_ADDR dBias;
};

__aicore__ inline bool Decode(GM_ADDR descriptor, GM_ADDR offsets, const KcpShmemReverseStateTiling& td,
                              GatherForward& p)
{
    const auto* words = reinterpret_cast<__gm__ const int64_t*>(descriptor);
    const auto rank = words[1];
    const auto address = static_cast<uint64_t>(words[2]);
    const auto capacity = words[4];
    if (words[0] != kExchangeAllGather || rank < 0 || rank >= td.ranks ||
        address == 0 || address % kLine != 0 || capacity < td.heads || capacity > 128 ||
        td.postNumRanks > rank || td.preNumRanks >= td.ranks - rank ||
        words[kForwardWindowHeader + td.ranks] != kReverseContextVersion) {
        return false;
    }
    const auto window = BuildGatherWindow(td.ranks, capacity, kExchangeAllGather, false);
    if (words[3] != window.bytes) {
        return false;
    }
    const auto* peers = words + kForwardWindowHeader;
    for (uint32_t i = 0; i < td.ranks; ++i) {
        if (peers[i] < 0 || peers[i] >= td.ranks) {
            return false;
        }
    }
#if defined(__DAV_C310_VEC__)
    if (aclshmem_my_pe() != peers[rank] || aclshmem_n_pes() != td.ranks) {
        return false;
    }
#endif
    p.rank = rank;
    p.ranks = td.ranks;
    p.firstSource = rank - td.postNumRanks;
    p.postNumRanks = td.preNumRanks;
    p.heads = td.heads;
    p.epoch = td.epoch;
    p.arena = reinterpret_cast<GM_ADDR>(address);
    p.rankToPe = peers;
    p.window = window;
    const auto* cuts = reinterpret_cast<__gm__ const int32_t*>(offsets);
    if (cuts[0] != 0 || cuts[td.segments] != td.tokens) {
        return false;
    }
    uint32_t chunks = 0;
    for (uint32_t i = 0; i < td.segments; ++i) {
        if (cuts[i + 1] <= cuts[i]) {
            return false;
        }
        const uint32_t rows = cuts[i + 1] - cuts[i];
        chunks += (rows + KcpReverse32::kChunk - 1) / KcpReverse32::kChunk;
    }
    return !td.fullGrad || (td.recompute ? chunks <= td.chunks : chunks == td.chunks);
}

#if defined(__DAV_C310_VEC__)
__aicore__ inline void AddSummary(GM_ADDR dst, GM_ADDR additive, GM_ADDR product)
{
    using namespace KcpReverse32;
    auto a = Local<float>(kFloat0, kHalfStateElems);
    auto b = Local<float>(kFloat1, kHalfStateElems);
    DataCopy(a, Gm<float>(additive), kHalfStateElems);
    DataCopy(b, Gm<float>(product), kHalfStateElems);
    PipeBarrier<PIPE_ALL>();
    Add(a, a, b, kHalfStateElems);
    PipeBarrier<PIPE_ALL>();
    DataCopy(Gm<float>(dst), a, kHalfStateElems);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ClearPartials(GM_ADDR part, uint32_t heads, uint32_t lane)
{
    using namespace KcpReverse32;
    auto zero = Local<float>(0, kDim / 2);
    Duplicate(zero, 0.0f, kDim / 2);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t head = 0; head < heads; ++head) {
        auto dst = Gm<float>(part + head * kReversePartialBytes);
        DataCopy(dst[lane * kGradAlphaLane], zero, kGradAlphaLane);
        DataCopy(dst[2 * kGradAlphaLane + lane * (kDim / 2)], zero, kDim / 2);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FinishParamGradients(const GradientBuffers& grad, const KcpShmemReverseStateTiling& td,
    GM_ADDR allPartials, uint32_t owner, uint32_t lane)
{
    using namespace KcpReverse32;
    constexpr uint32_t cols = kDim / 2;
    auto sum = Local<float>(0, cols);
    auto temp = Local<float>(cols * sizeof(float), cols);
    for (uint32_t head = owner; head < td.heads; head += td.workers) {
        float alpha = 0.0f;
        Duplicate(sum, 0.0f, cols);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t worker = 0; worker < td.workers; ++worker) {
            auto part = Gm<float>(allPartials + (worker * td.heads + head) * kReversePartialBytes);
            if (lane == 0 && grad.dAlpha) {
                DataCopy(temp, part, 2 * kGradAlphaLane);
                PipeBarrier<PIPE_ALL>();
                alpha += temp.GetValue(0) + temp.GetValue(kGradAlphaLane);
            }
            if (grad.dBias) {
                DataCopy(temp, part[2 * kGradAlphaLane + lane * cols], cols);
                PipeBarrier<PIPE_ALL>();
                Add(sum, sum, temp, cols);
                PipeBarrier<PIPE_ALL>();
            }
        }
        if (lane == 0 && grad.dAlpha) {
            temp.SetValue(0, alpha);
            PipeBarrier<PIPE_ALL>();
            LocalGrad::StoreScalars(grad.dAlpha + head * sizeof(float), temp, 1);
        }
        if (grad.dBias) {
            DataCopy(Gm<float>(grad.dBias)[head * kDim + lane * cols], sum, cols);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
#endif

__aicore__ inline void Run(KcpReverse32::Inputs inputs, const GatherForward& p,
    const KcpShmemReverseStateTiling& td, GradientBuffers grad,
    GM_ADDR offsets, GM_ADDR dEntry, GM_ADDR dValue, GM_ADDR workspace)
{
#if defined(__DAV_C310_CUBE__)
    const uint32_t owner = GetBlockIdx();
    if (owner >= td.workers) {
        return;
    }
    TPipe pipe;
    KcpReverse32::Worker worker;
    worker.Init(pipe);
    KcpState::ChunkGemmTiles<64, 64, float> merge;
    merge.Init(pipe);
#else
    const uint32_t owner = GetBlockIdx() / GetSubBlockNum();
    const uint32_t lane = GetSubBlockIdx();
    const uint32_t half = lane * kState / 2;
    if (owner >= td.workers) {
        SyncAll<true>();
        if (lane == 0) {
            GatherSend(p);
        } else {
            GatherReceive(p);
        }
        SyncAll<true>();
        SyncAll<true>();
        if (lane == 1) {
            GatherRelease(p);
        }
        return;
    }
#endif

    const uint64_t workerBytes = kReverseWorkerBytes + (td.fullGrad ? kReverseGradWorkerBytes : 0);
    const uint64_t allPartialBytes = td.fullGrad ? uint64_t{td.workers} * td.heads * kReversePartialBytes : 0;
    GM_ADDR work = workspace + allPartialBytes + owner * workerBytes;
    const auto scratch = KcpReverse32::GetScratch(work);
    GM_ADDR terminal = work + kReverseWorkerScratch;
    GM_ADDR allPartials = workspace;
    GM_ADDR partial = allPartials + owner * td.heads * kReversePartialBytes;
#if defined(__DAV_C310_VEC__)
    if (td.fullGrad) {
        ClearPartials(partial, td.heads, lane);
    }
#endif
    const auto* cuts = reinterpret_cast<__gm__ const int32_t*>(offsets);
    if (td.recompute) {
        using namespace KcpReverse32;
        const uint64_t bf16Panel = uint64_t{td.heads} * td.tokens * kDim * sizeof(bfloat16_t);
        inputs.gk = workspace + allPartialBytes + td.workers * workerBytes;
        inputs.w = inputs.gk + 2 * bf16Panel;
        inputs.qg = inputs.w + bf16Panel;
        inputs.kg = inputs.qg + bf16Panel;
        grad.vNew = inputs.kg + bf16Panel;
        grad.h = grad.vNew + bf16Panel;
        uint32_t prefixChunks = 0;
        uint32_t prefixSegment = 0;
        for (uint32_t id = owner; id < td.segments * td.heads; id += td.workers) {
            const uint32_t segment = id / td.heads;
            const uint32_t head = id % td.heads;
            const SegmentHead task{static_cast<uint32_t>(cuts[segment]), static_cast<uint32_t>(cuts[segment + 1]),
                                   head, td.heads, td.tokens};
#if defined(__DAV_C310_CUBE__)
            worker.Reconstruct(task, scratch);
#else
            while (prefixSegment < segment) {
                const uint32_t rows = cuts[prefixSegment + 1] - cuts[prefixSegment];
                prefixChunks += (rows + kChunk - 1) / kChunk;
                ++prefixSegment;
            }
            GM_ADDR initial = segment == 0 ? grad.h0 + head * kState : nullptr;
            const ReplayInputs raw{grad.qHat, grad.kHat, grad.v, grad.gate, grad.aLog, grad.bias,
                                   td.scale, td.lowerBound, td.fp32Gate != 0};
            const ReplayOutputs out{inputs.gk, inputs.w, inputs.qg, inputs.kg, grad.vNew,
                grad.h + (uint64_t{prefixChunks} * td.heads + head) * kStateBytes};
            Reconstruct(task, scratch, raw, inputs, out, initial, terminal, lane);
#endif
        }
    }
    if (td.exchange) {
        if (td.preNumRanks != 0) {
            const bool propagate = td.segments == 1 && td.postNumRanks != 0;
            for (uint32_t head = owner; head < td.heads; head += td.workers) {
                const KcpReverse32::SegmentHead task{0, static_cast<uint32_t>(cuts[1]), head, td.heads, td.tokens};
#if defined(__DAV_C310_CUBE__)
                worker.Run(task, scratch, false);
                if (propagate) {
                    worker.Run(task, scratch, false, true);
                }
#else
                GM_ADDR outgoing = p.Slot(p.rank, head);
                KcpReverse32::Run(inputs, task, scratch, nullptr, outgoing, nullptr, lane);
                if (propagate) {
                    KcpReverse32::Run(inputs, task, scratch, nullptr, outgoing + kState, nullptr, lane, true);
                }
#endif
            }
        }
#if defined(__DAV_C310_VEC__)
        SyncAll<true>();
        SyncAll<true>();
#endif
    }
    uint32_t prefixChunks = 0;
    uint32_t prefixSegment = 0;
    for (uint32_t id = owner; id < td.segments * td.heads; id += td.workers) {
        const uint32_t segment = id / td.heads;
        const uint32_t head = id % td.heads;
        const bool incoming = segment + 1 == td.segments && td.postNumRanks != 0;
        if (incoming) {
#if defined(__DAV_C310_VEC__)
            KcpReverse32::InitState(terminal + half, p.Slot(p.firstSource, head) + half);
#endif
            for (uint32_t source = p.firstSource + 1; source < p.rank; ++source) {
                GM_ADDR summary = p.Slot(source, head);
#if defined(__DAV_C310_CUBE__)
                CrossCoreWaitFlag<4, PIPE_MTE2>(kMergeInput);
                CrossCoreWaitFlag<4, PIPE_MTE2>(kMergeInput + 16);
                merge.Run<128, 128, 128, float>(summary + kState, terminal, scratch.next);
                CrossCoreSetFlag<4, PIPE_FIX>(kMergeOutput);
                CrossCoreSetFlag<4, PIPE_FIX>(kMergeOutput + 16);
#else
                CrossCoreSetFlag<4, PIPE_MTE3>(kMergeInput);
                CrossCoreWaitFlag<4, PIPE_MTE2>(kMergeOutput);
                AddSummary(terminal + half, summary + half, scratch.next + half);
#endif
            }
        }
        const KcpReverse32::SegmentHead task{static_cast<uint32_t>(cuts[segment]),
            static_cast<uint32_t>(cuts[segment + 1]), head, td.heads, td.tokens};
        if (td.fullGrad) {
            using namespace KcpReverse32;
            while (prefixSegment < segment) {
                const uint32_t rows = cuts[prefixSegment + 1] - cuts[prefixSegment];
                prefixChunks += (rows + kChunk - 1) / kChunk;
                ++prefixSegment;
            }
            const uint64_t token = uint64_t{head} * td.tokens + task.begin;
            const uint64_t bf16 = token * kDim * sizeof(bfloat16_t);
            const uint64_t scalarFp32 = token * sizeof(float);
            const uint64_t gate = td.fp32Gate ? token * kDim * sizeof(float) : bf16;
            const uint64_t beta = td.fp32Beta ? scalarFp32 : token * sizeof(bfloat16_t);
            GM_ADDR localWork = work + kReverseWorkerBytes;
            GM_ADDR columns = localWork + kLocalGradBytes;
            GM_ADDR localPartial = columns + kGradExchangeBytes;
            GM_ADDR preciseEntry = localPartial + kReversePartialBytes;
            GM_ADDR rankBias = grad.bias ? grad.bias + head * kDim * sizeof(float) : nullptr;
            GM_ADDR biasPart = grad.dBias ? localPartial + 2 * kGradAlphaLane * sizeof(float) : nullptr;
            auto gradScratch = GetLocalGradScratch(localWork, scratch.dO);
            gradScratch.operands.stateTLo = preciseEntry + kState;
            const ChunkGradient epilogue{gradScratch, GetLocalGradExchange(columns),
                {grad.qHat + bf16, grad.kHat + bf16, grad.qRstd + scalarFp32, grad.kRstd + scalarFp32,
                 inputs.qg + bf16, inputs.kg + bf16, inputs.gk + token * kDim * sizeof(float), grad.v + bf16,
                 grad.gate + gate, inputs.betaEff + scalarFp32, grad.aLog + head * sizeof(float), rankBias},
                {grad.dQ + bf16, grad.dK + bf16, grad.dGate + gate, grad.dBeta + beta, localPartial, biasPart},
                grad.h + (uint64_t{prefixChunks} * td.heads + head) * kStateBytes, grad.vNew + bf16,
                td.scale, td.lowerBound, td.fp32Gate != 0, td.fp32Beta != 0, td.heads,
                partial + head * kReversePartialBytes, preciseEntry, segment == 0 ? grad.h0 + head * kState : nullptr};
#if defined(__DAV_C310_CUBE__)
            worker.Run(task, scratch, true, false, epilogue);
#else
            KcpReverse32::Run(inputs, task, scratch, incoming ? terminal : nullptr, terminal, dValue, lane,
                             false, epilogue);
#endif
            continue;
        }
#if defined(__DAV_C310_CUBE__)
        worker.Run(task, scratch, true);
#else
        KcpReverse32::Run(inputs, task, scratch, incoming ? terminal : nullptr,
                         dEntry + uint64_t{id} * kState, dValue, lane);
#endif
    }
#if defined(__DAV_C310_VEC__)
    if (td.exchange || td.fullGrad) {
        SyncAll<true>();
    }
    if (td.fullGrad) {
        FinishParamGradients(grad, td, allPartials, owner, lane);
    }
    if (!td.exchange && owner == 0 && lane == 0 && !Wait(p.arena + p.window.completed, kError)) {
        Mark(p.arena + p.window.completed, p.epoch);
    }
#endif
}
} // namespace
#endif

extern "C" __global__ __aicore__ void kcp_shmem_reverse_state(GM_ADDR commContext, GM_ADDR aqk, GM_ADDR qg,
    GM_ADDR kg, GM_ADDR w, GM_ADDR dOutput, GM_ADDR akk, GM_ADDR gk, GM_ADDR betaEff, GM_ADDR offsets,
    GM_ADDR v, GM_ADDR gate, GM_ADDR beta, GM_ADDR qHat, GM_ADDR kHat, GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR aLog, GM_ADDR bias, GM_ADDR h, GM_ADDR vNew, GM_ADDR h0, GM_ADDR dEntry, GM_ADDR dValue,
    GM_ADDR dQ, GM_ADDR dK, GM_ADDR dGate, GM_ADDR dBeta, GM_ADDR dAlpha, GM_ADDR dBias,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(KcpShmemReverseStateTiling);
    GET_TILING_DATA(td, tiling);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    GatherForward p{};
    if (Decode(commContext, offsets, td, p)) {
        Run({aqk, qg, kg, w, gk, dOutput, akk, betaEff}, p, td,
            {v, gate, qHat, kHat, qRstd, kRstd, aLog, bias, h, vNew, h0, dQ, dK, dGate, dBeta, dAlpha, dBias},
            offsets, dEntry, dValue, workspace);
    } else {
#if defined(__DAV_C310_VEC__)
        if (p.arena != nullptr && AscendC::GetBlockIdx() == 0) {
            Mark(p.arena + p.window.completed, kError);
        }
#endif
    }
#endif
}
