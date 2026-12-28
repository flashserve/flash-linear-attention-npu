/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef CHUNK_FWD_H_UTILS_H
#define CHUNK_FWD_H_UTILS_H

#include "chunk_fwd_h_struct.h"

#include "chunk_fwd_h_policy.h"

namespace GDN {

template <AscendC::HardEvent Event>
__aicore__ inline void FwdHEmptyStateFence(AscendC::TPipe &pipe)
{
    const auto id = pipe.FetchEventID(Event);
    AscendC::SetFlag<Event>(id);
    AscendC::WaitFlag<Event>(id);
}

// A2 and A5 skip empty spans during the scan. Only the first AIV of each
// core writes its assigned empty slots, in the original physical state layout.
template <typename StateT>
__aicore__ inline void FwdHStoreEmptyStates(const FwdHKernelArgs &args)
{
    const uint32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    if (AscendC::GetSubBlockIdx() != 0 || core >= args.tiling.tokenBatch) {
        return;
    }
    AscendC::GlobalTensor<int64_t> cu;
    cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(args.cuSeqlens));
    AscendC::GlobalTensor<StateT> out, initial;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(args.finalState));
    if (args.tiling.useInitialState) {
        initial.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(args.initialState));
    }
    for (uint32_t seq = core; seq < args.tiling.tokenBatch; seq += AscendC::GetBlockNum()) {
        if (cu.GetValue(seq) != cu.GetValue(seq + 1)) {
            continue;
        }
        constexpr uint32_t elements = FWD_H_K * FWD_H_V;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        // A5 Fixpipe may write the first P tile before the AIV starts its scan.
        // Keep scratch beyond both 64 KiB P/D slots until MTE3 finishes.
        constexpr uint32_t scratchBase = FWD_H_UB_BF16_STATE_BASE;
#else
        constexpr uint32_t scratchBase = 0;
#endif
        pipe.InitBuffer(buffer, scratchBase + elements * sizeof(StateT));
        auto state = buffer.Get<StateT>()[scratchBase / sizeof(StateT)];
        if (!args.tiling.useInitialState) {
            AscendC::Duplicate(state, static_cast<StateT>(0), elements);
            FwdHEmptyStateFence<AscendC::HardEvent::V_MTE3>(pipe);
        }
        for (uint32_t hv = 0; hv < args.tiling.vNumHead; ++hv) {
            const uint64_t offset = (static_cast<uint64_t>(seq) * args.tiling.vNumHead + hv) * elements;
            if (args.tiling.useInitialState) {
                AscendC::DataCopy(state, initial[offset], elements);
                FwdHEmptyStateFence<AscendC::HardEvent::MTE2_MTE3>(pipe);
            }
            AscendC::DataCopy(out[offset], state, elements);
            // Protect scratch from the next initial state load or the scan.
            if (args.tiling.useInitialState || hv + 1 == args.tiling.vNumHead) {
                FwdHEmptyStateFence<AscendC::HardEvent::MTE3_MTE2>(pipe);
            }
        }
        FwdHEmptyStateFence<AscendC::HardEvent::MTE3_V>(pipe);
    }
}

__aicore__ inline uint32_t FwdHCeilDiv(uint32_t value, uint32_t divisor)
{
    return (value + divisor - 1) / divisor;
}

__aicore__ inline uint32_t FwdHAlignCube(uint32_t value)
{
    return (value + 15U) & ~15U;
}

// varlen 前缀游标：sequence 随 work unit 循环严格递增，各序列的 chunk 数只算一次，
// 换序列时增量推进——替代按 sequence 从 0 重扫 cu_seqlens 的 O(N) 读。
struct FwdHSequenceCursor {
    uint32_t prefix = 0;
    uint32_t totalChunks = 0;
    uint32_t nextSequence = 0;
};

__aicore__ inline FwdHSequenceSpan FwdHResolveSequence(const FwdHKernelArgs &args, uint32_t sequence,
                                                       FwdHSequenceCursor &cursor)
{
    FwdHSequenceSpan span{};
    span.sequence = sequence;
    if (args.tiling.isVariedLen == 0) {
        span.physicalBatch = sequence;
        span.tokenBegin = 0;
        span.length = static_cast<uint32_t>(args.tiling.seqlen);
        span.chunkCount = FwdHCeilDiv(span.length, FWD_H_CHUNK);
        span.chunkPrefix = sequence * span.chunkCount;
        span.totalChunks = static_cast<uint32_t>(args.tiling.shapeBatch) * span.chunkCount;
        return span;
    }

    AscendC::GlobalTensor<int64_t> cu;
    cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(args.cuSeqlens));
    if (cursor.nextSequence == 0) {
        uint32_t totalChunks = 0;
        for (uint32_t seq = 0; seq < static_cast<uint32_t>(args.tiling.tokenBatch); ++seq) {
            const int64_t seqBegin = cu.GetValue(seq);
            const int64_t seqEnd = cu.GetValue(seq + 1);
            totalChunks += FwdHCeilDiv(static_cast<uint32_t>(seqEnd - seqBegin), FWD_H_CHUNK);
        }
        cursor.totalChunks = totalChunks;
        cursor.nextSequence = 1;
    }
    while (cursor.nextSequence <= sequence) {
        const uint32_t seq = cursor.nextSequence;
        const int64_t seqBegin = cu.GetValue(seq - 1U);
        const int64_t seqEnd = cu.GetValue(seq);
        cursor.prefix += FwdHCeilDiv(static_cast<uint32_t>(seqEnd - seqBegin), FWD_H_CHUNK);
        cursor.nextSequence = seq + 1U;
    }
    const int64_t begin = cu.GetValue(sequence);
    const int64_t end = cu.GetValue(sequence + 1);
    span.physicalBatch = 0;
    span.tokenBegin = static_cast<uint32_t>(begin);
    span.length = static_cast<uint32_t>(end - begin);
    span.chunkCount = FwdHCeilDiv(span.length, FWD_H_CHUNK);
    span.chunkPrefix = cursor.prefix;
    span.totalChunks = cursor.totalChunks;
    return span;
}

template <FwdHGateMode GATE_MODE>
__aicore__ inline uint32_t FwdHHeadRoundsPerSequence(const FwdHRuntimeTiling &tiling)
{
    if constexpr (GATE_MODE == FwdHGateMode::KEY_GK) {
        return FwdHCeilDiv(static_cast<uint32_t>(tiling.vNumHead), FWD_H_AIC_HEAD_SLOTS);
    }

    const uint32_t hk = static_cast<uint32_t>(tiling.kNumHead);
    const uint32_t groupSize = static_cast<uint32_t>(tiling.vNumHead) / hk;
    if (groupSize >= FWD_H_AIC_HEAD_SLOTS) {
        return hk * FwdHCeilDiv(groupSize, FWD_H_AIC_HEAD_SLOTS);
    }
    const uint32_t keysPerRound = FWD_H_AIC_HEAD_SLOTS / groupSize;
    return FwdHCeilDiv(hk, keysPerRound);
}

template <FwdHGateMode GATE_MODE>
__aicore__ inline FwdHHeadRoundPlan FwdHBuildHeadRange(const FwdHRuntimeTiling &tiling,
    uint32_t hvBegin, uint32_t headCount)
{
    FwdHHeadRoundPlan plan{};
    const uint32_t hv = static_cast<uint32_t>(tiling.vNumHead);
    const uint32_t hk = static_cast<uint32_t>(tiling.kNumHead);
    const uint32_t groupSize = GATE_MODE == FwdHGateMode::SCALAR_G ? hv / hk : 1;
    const uint32_t remainingHeads = hv > hvBegin ? hv - hvBegin : 0;
    plan.activeHeadCount = headCount < remainingHeads ? headCount : remainingHeads;
    if (plan.activeHeadCount > FWD_H_AIC_HEAD_SLOTS) {
        plan.activeHeadCount = FWD_H_AIC_HEAD_SLOTS;
    }

    for (uint32_t roundHead = 0; roundHead < plan.activeHeadCount; ++roundHead) {
        FwdHHeadBinding &head = plan.heads[roundHead];
        head.roundHead = roundHead;
        head.hv = hvBegin + roundHead;
        head.kh = GATE_MODE == FwdHGateMode::SCALAR_G ? head.hv / groupSize : head.hv;
#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201)
        head.aiv = 0;                     // 1:1 恒指向唯一 AIV
        head.localSlot = roundHead;       // 两个独立 head 槽，不循环覆盖
#else
        head.aiv = roundHead & 1U;
        head.localSlot = roundHead >> 1U;
#endif

        uint32_t kgSlot = plan.requiredKhCount;
        for (uint32_t consumer = 0; consumer < roundHead; ++consumer) {
            if (plan.heads[consumer].kh == head.kh) {
                kgSlot = plan.heads[consumer].kgSlot;
                break;
            }
        }
        if (kgSlot == plan.requiredKhCount) {
            ++plan.requiredKhCount;
        }
        head.kgSlot = kgSlot;
    }
    return plan;
}

template <FwdHGateMode GATE_MODE>
__aicore__ inline FwdHHeadRoundPlan FwdHBuildHeadRound(const FwdHRuntimeTiling &tiling,
    uint32_t round)
{
    const uint32_t hv = static_cast<uint32_t>(tiling.vNumHead);
    const uint32_t hk = static_cast<uint32_t>(tiling.kNumHead);
    const uint32_t groupSize = GATE_MODE == FwdHGateMode::SCALAR_G ? hv / hk : 1;
    uint32_t hvBegin = round * FWD_H_AIC_HEAD_SLOTS;
    uint32_t activeHeadCount = 0;
    if constexpr (GATE_MODE == FwdHGateMode::SCALAR_G) {
        if (groupSize >= FWD_H_AIC_HEAD_SLOTS) {
            const uint32_t roundsPerKey = FwdHCeilDiv(groupSize, FWD_H_AIC_HEAD_SLOTS);
            const uint32_t kh = round / roundsPerKey;
            const uint32_t groupRound = round % roundsPerKey;
            hvBegin = kh * groupSize + groupRound * FWD_H_AIC_HEAD_SLOTS;
            const uint32_t groupRemain = groupSize - groupRound * FWD_H_AIC_HEAD_SLOTS;
            activeHeadCount = groupRemain < FWD_H_AIC_HEAD_SLOTS
                                  ? groupRemain
                                  : FWD_H_AIC_HEAD_SLOTS;
        } else {
            const uint32_t keysPerRound = FWD_H_AIC_HEAD_SLOTS / groupSize;
            const uint32_t khBegin = round * keysPerRound;
            const uint32_t activeKeys = hk - khBegin < keysPerRound ? hk - khBegin : keysPerRound;
            hvBegin = khBegin * groupSize;
            activeHeadCount = activeKeys * groupSize;
        }
    } else {
        activeHeadCount = hv > hvBegin ? hv - hvBegin : 0;
    }
    return FwdHBuildHeadRange<GATE_MODE>(tiling, hvBegin, activeHeadCount);
}

__aicore__ inline FwdHKgBinding FwdHBuildKgBinding(const FwdHHeadRoundPlan &plan,
                                                   uint32_t kgSlot)
{
    FwdHKgBinding binding{};
    binding.slot = static_cast<uint8_t>(kgSlot);
    bool found = false;
    for (uint32_t consumer = 0; consumer < plan.activeHeadCount; ++consumer) {
        const FwdHHeadBinding &head = plan.heads[consumer];
        if (head.kgSlot != kgSlot) {
            continue;
        }
        if (!found) {
            binding.kh = head.kh;
            binding.firstConsumer = static_cast<uint8_t>(consumer);
            found = true;
        }
        binding.lastConsumer = static_cast<uint8_t>(consumer);
    }
    return binding;
}

__aicore__ inline FwdHChunkSpan FwdHBuildChunk(const FwdHSequenceSpan &sequence, uint32_t chunk)
{
    FwdHChunkSpan span{};
    span.chunk = chunk;
    span.globalChunk = sequence.chunkPrefix + chunk;
    span.tokenBegin = sequence.tokenBegin + chunk * FWD_H_CHUNK;
    span.validTokens = sequence.length - chunk * FWD_H_CHUNK;
    if (span.validTokens > FWD_H_CHUNK) {
        span.validTokens = FWD_H_CHUNK;
    }
    span.first = chunk == 0;
    span.last = chunk + 1 == sequence.chunkCount;
    return span;
}

template <FwdHGateMode GATE_MODE>
__aicore__ inline FwdHWorkUnit FwdHResolveWorkUnit(const FwdHKernelArgs &args, uint32_t workUnitId,
                                                   FwdHSequenceCursor &cursor)
{
    const uint32_t rounds = FwdHHeadRoundsPerSequence<GATE_MODE>(args.tiling);
    const uint32_t sequence = workUnitId / rounds;
    const uint32_t round = workUnitId % rounds;
    return {FwdHResolveSequence(args, sequence, cursor),
            FwdHBuildHeadRound<GATE_MODE>(args.tiling, round)};
}

template <FwdHGateMode GATE_MODE>
__aicore__ inline uint32_t FwdHTotalWorkUnits(const FwdHRuntimeTiling &tiling)
{
    const uint32_t sequenceCount = tiling.isVariedLen != 0
                                       ? static_cast<uint32_t>(tiling.tokenBatch)
                                       : static_cast<uint32_t>(tiling.shapeBatch);
    return sequenceCount * FwdHHeadRoundsPerSequence<GATE_MODE>(tiling);
}

__aicore__ inline uint32_t FwdHSequenceCount(const FwdHRuntimeTiling &tiling)
{
    return tiling.isVariedLen != 0 ? static_cast<uint32_t>(tiling.tokenBatch)
                                   : static_cast<uint32_t>(tiling.shapeBatch);
}

__aicore__ inline uint32_t FwdHTotalHeadTasks(const FwdHRuntimeTiling &tiling)
{
    return FwdHSequenceCount(tiling) * static_cast<uint32_t>(tiling.vNumHead);
}

__aicore__ inline FwdHCoreHeadRange FwdHResolveCoreHeadRange(const FwdHRuntimeTiling &tiling,
                                                              uint32_t coreIdx,
                                                              uint32_t coreNum)
{
    const uint32_t totalHeads = FwdHTotalHeadTasks(tiling);
    if (coreNum == 0 || coreIdx >= coreNum || totalHeads == 0) {
        return {};
    }
    // P1 host-injected balanced partition (varlen): spans cover [0, totalHeads)
    // with span count == blockDim == coreNum. Every core (AIC and both AIV
    // subblocks) reads the same GM table, so partitions agree by construction.
    // Table/core mismatch or empty table keeps the original uniform split.
    if (tiling.coreBoundCount == coreNum) {
        const uint32_t begin = coreIdx == 0 ? 0
            : static_cast<uint32_t>(tiling.coreBoundsGm[coreIdx - 1U]);
        const uint32_t end = static_cast<uint32_t>(tiling.coreBoundsGm[coreIdx]);
        if (begin <= end && end <= totalHeads) {
            return {begin, end};
        }
    }
    const uint32_t headsPerCore = FwdHCeilDiv(totalHeads, coreNum);
    const uint32_t begin = coreIdx * headsPerCore;
    uint32_t end = begin + headsPerCore;
    if (end > totalHeads) {
        end = totalHeads;
    }
    return {begin, end};
}

__aicore__ inline uint64_t FwdHInputOffset(const FwdHRuntimeTiling &tiling,
                                           uint32_t physicalBatch, uint32_t head,
                                           uint32_t tokenBegin, uint32_t dim)
{
    return ((static_cast<uint64_t>(physicalBatch) * tiling.vNumHead + head) * tiling.seqlen +
            tokenBegin) * dim;
}

__aicore__ inline uint64_t FwdHKOffset(const FwdHRuntimeTiling &tiling,
                                       uint32_t physicalBatch, uint32_t kh,
                                       uint32_t tokenBegin)
{
    if ((tiling.layout == GDN::FwdHLayout::BSND)) {
        return ((static_cast<uint64_t>(physicalBatch) * tiling.seqlen + tokenBegin) *
                tiling.kNumHead + kh) * FWD_H_K;
    }
    return ((static_cast<uint64_t>(physicalBatch) * tiling.kNumHead + kh) * tiling.seqlen +
            tokenBegin) * FWD_H_K;
}

__aicore__ inline uint64_t FwdHHOffset(const FwdHRuntimeTiling &tiling,
                                       const FwdHSequenceSpan &sequence, uint32_t hv,
                                       uint32_t globalChunk)
{
    if (tiling.isVariedLen != 0) {
        return (static_cast<uint64_t>(globalChunk) * tiling.vNumHead +
                hv) * FWD_H_K * FWD_H_V;
    }
    const uint32_t chunksPerSequence = FwdHCeilDiv(static_cast<uint32_t>(tiling.seqlen), FWD_H_CHUNK);
    return ((static_cast<uint64_t>(sequence.physicalBatch) * chunksPerSequence +
                globalChunk - sequence.chunkPrefix) * tiling.vNumHead + hv) * FWD_H_K * FWD_H_V;
}

template <bool STATE_V_FIRST>
__aicore__ inline uint64_t FwdHStateOffset(const FwdHRuntimeTiling &tiling,
                                           uint32_t sequence, uint32_t hv, uint32_t k, uint32_t v)
{
    const uint64_t base = (static_cast<uint64_t>(sequence) * tiling.vNumHead + hv) * FWD_H_K * FWD_H_V;
    if constexpr (STATE_V_FIRST) {
        return base + static_cast<uint64_t>(v) * FWD_H_K + k;
    }
    return base + static_cast<uint64_t>(k) * FWD_H_V + v;
}

} // namespace GDN

#endif // CHUNK_FWD_H_UTILS_H
