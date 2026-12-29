/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software under the BSD 3-Clause License.
 */
#ifndef ARCH22_CHUNK_FWD_H_CP_H
#define ARCH22_CHUNK_FWD_H_CP_H

#include "chunk_fwd_h_cube.h"
#include "chunk_fwd_h_vec.h"
#include "chunk_fwd_h_cp_mixed_vec.h"

namespace GDN {

// Mode 2 uses both AIVs of the same AIC. SyncAll on arch22 reserves IDs 11..13.
constexpr uint16_t FWD_H_CP_PRODUCT_READY = 9;
constexpr uint16_t FWD_H_CP_SEED_READY = 10;

// Each compact chain owns the gap before its original sequence. The last
// chain for each head also owns the trailing gap. No cu_seqlens rescan.
template <typename StateT>
__aicore__ inline void FwdHCpWriteGaps(const FwdHKernelArgs &args, uint32_t chain)
{
    const auto &t = args.tiling;
    if (!t.storeFinalState || !t.isVariedLen || t.batch == t.tokenBatch) {
        return;
    }
    const uint32_t heads = t.vNumHead;
    const uint32_t compact = chain / heads;
    const uint32_t hv = chain % heads;
    const uint32_t original = t.coreBoundsGm[2 * compact];
    const uint32_t begin = compact == 0 ? 0 : t.coreBoundsGm[2 * (compact - 1)] + 1;
    GM_ADDR initial = t.useInitialState ? args.initialState : nullptr;
    if (begin < original) {
        FwdHWriteSkippedHeads<StateT>(initial, args.finalState,
            static_cast<uint64_t>(begin) * heads + hv, original - begin, heads);
    }
    if (compact + 1 == t.batch && original + 1 < t.tokenBatch) {
        FwdHWriteSkippedHeads<StateT>(initial, args.finalState,
            static_cast<uint64_t>(original + 1) * heads + hv, t.tokenBatch - original - 1, heads);
    }
}

// The compact sequence index addresses scratch. Only public state pointers
// need a displacement back to the original sequence (including empty slots).
template <bool STATE_FP32>
__aicore__ inline FwdHSequenceSpan FwdHCpSequence(const FwdHKernelArgs &args, uint32_t compact,
                                                  uint64_t &stateDelta)
{
    if (!args.tiling.isVariedLen) {
        FwdHSequenceCursor cursor{};
        return FwdHResolveSequence(args, compact, cursor);
    }
    const auto *map = args.tiling.coreBoundsGm;
    const uint32_t original = static_cast<uint32_t>(map[2 * compact]);
    AscendC::GlobalTensor<int64_t> cu;
    cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(args.cuSeqlens));
    FwdHSequenceSpan span{};
    span.sequence = compact;
    span.tokenBegin = static_cast<uint32_t>(cu.GetValue(original));
    span.length = static_cast<uint32_t>(cu.GetValue(original + 1)) - span.tokenBegin;
    span.chunkCount = FwdHCeilDiv(span.length, FWD_H_CHUNK);
    span.chunkPrefix = static_cast<uint32_t>(map[2 * compact + 1]);
    constexpr uint32_t bytes = STATE_FP32 ? FWD_H_STATE_FP32_BYTES : FWD_H_STATE_BF16_BYTES;
    stateDelta = static_cast<uint64_t>(original - compact) * args.tiling.vNumHead * bytes;
    return span;
}

struct FwdHCpMemory {
    static constexpr uint64_t HEAD_BYTES = FWD_H_STATE_FP32_BYTES;
    uint64_t headsBytes;
    GM_ADDR a;
    GM_ADDR b;
    GM_ADDR seed;
    GM_ADDR identity;
    GM_ADDR product;
    GM_ADDR zero;

    __aicore__ explicit FwdHCpMemory(const FwdHKernelArgs &args)
    {
        headsBytes = static_cast<uint64_t>(args.tiling.batch) * args.tiling.vNumHead * HEAD_BYTES;
        a = args.workspace + args.tiling.cpWorkspaceOffset;
        b = a + args.tiling.cpSegments * headsBytes;
        seed = b + args.tiling.cpSegments * headsBytes;
        identity = seed + args.tiling.cpSegments * headsBytes;
        product = identity + headsBytes;
        zero = product + headsBytes;
    }
};

struct FwdHCpCoreWorkArch22 {
    uint32_t segment = 0;
    uint32_t batch = 0;
    uint32_t hvBegin = 0;
    uint32_t headCount = 0;
};

__aicore__ inline FwdHCpCoreWorkArch22 FwdHCpBuildCoreWork(
    uint32_t core, uint32_t coreCount, uint32_t segments, uint32_t batches,
    uint32_t heads, bool replay)
{
    const uint32_t groups = segments - 1;
    const uint32_t batchPairCores = (heads + 1) / 2;
    const uint32_t pairCores = batches * batchPairCores;
    const uint32_t extraPerBatch = heads - batchPairCores;
    const uint32_t extraPerGroup = batches * extraPerBatch;
    const uint32_t extra = coreCount - groups * pairCores;
    uint32_t groupBegin = 0;
    for (uint32_t group = 0; group < groups; ++group) {
        // Expand the first summary groups and the last replay groups first.
        const uint32_t priority = replay ? groups - 1 - group : group;
        const uint32_t precedingExtra = priority * extraPerGroup;
        uint32_t groupExtra = extra > precedingExtra ? extra - precedingExtra : 0;
        if (groupExtra > extraPerGroup) {
            groupExtra = extraPerGroup;
        }
        const uint32_t groupCores = pairCores + groupExtra;
        if (core < groupBegin + groupCores) {
            uint32_t localCore = core - groupBegin;
            for (uint32_t batch = 0; batch < batches; ++batch) {
                const uint32_t batchExtra = groupExtra < extraPerBatch ? groupExtra : extraPerBatch;
                const uint32_t batchCores = batchPairCores + batchExtra;
                if (localCore < batchCores) {
                    const uint32_t dualHeadCores = heads - batchCores;
                    FwdHCpCoreWorkArch22 work{};
                    work.segment = replay ? group + 1 : group;
                    work.batch = batch;
                    work.hvBegin = localCore < dualHeadCores ? 2 * localCore : localCore + dualHeadCores;
                    work.headCount = localCore < dualHeadCores ? 2 : 1;
                    return work;
                }
                localCore -= batchCores;
                groupExtra -= batchExtra;
            }
        }
        groupBegin += groupCores;
    }
    return {};
}

__aicore__ inline void FwdHCpSetSequence(FwdHWorkUnit &unit, uint32_t totalChunks,
                                        uint32_t totalTokens, uint32_t segments, uint32_t segment)
{
    const uint32_t baseChunks = totalChunks / (segments + 1);
    const uint32_t firstChunks = 2 * baseChunks;
    // Preserve the measured five-segment balance, including the 20-AIC schedule.
    const uint32_t middleChunks = segments == 5 ? baseChunks - 2 : baseChunks;
    const uint32_t begin = segment == 0 ? 0 : firstChunks + (segment - 1) * middleChunks;
    const uint32_t end = segment + 1 == segments ? totalChunks : firstChunks + segment * middleChunks;
    const uint32_t tokenOffset = begin * FWD_H_CHUNK;
    unit.sequence.tokenBegin += tokenOffset;
    const uint32_t tokenEnd = segment + 1 == segments ? totalTokens : end * FWD_H_CHUNK;
    unit.sequence.length = tokenEnd - tokenOffset;
    unit.sequence.chunkCount = end - begin;
    unit.sequence.totalChunks = totalChunks;
}

// Short, infrequent prefix stages use explicit full-pipe fences. They run
// outside the production pipeline and cannot alias its resident UB state.
class FwdHCpVector {
    static constexpr uint32_t STATE_ELEMENTS = FWD_H_K * FWD_H_V;
    static constexpr uint32_t SLICE_ELEMENTS = STATE_ELEMENTS / FWD_H_AIV_COUNT;

    __aicore__ inline void Init(uint32_t elements)
    {
        GetTPipePtr()->InitBuffer(buffer_, 2 * elements * sizeof(float));
        x_ = buffer_.Get<float>();
        y_ = x_[elements];
    }

public:
    __aicore__ inline void Initialize(const FwdHCpMemory &mem, uint32_t chain)
    {
        Init(STATE_ELEMENTS);
        for (uint32_t offset = 0; offset < 128 * 128; offset += 8192) {
            AscendC::Duplicate(x_[offset], 0.0f, 8192);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t row = 0; row < 128; ++row) {
            x_.SetValue(row * 128 + row, 1.0f);
        }
        const auto scalarReady = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE3);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(scalarReady);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(scalarReady);
        WriteFloat(mem.identity + chain * FwdHCpMemory::HEAD_BYTES, x_, STATE_ELEMENTS);
        if (chain == 0) {
            auto zeroU = y_.ReinterpretCast<bfloat16_t>();
            AscendC::Duplicate(zeroU, static_cast<bfloat16_t>(0), FWD_H_CHUNK * FWD_H_V);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::GlobalTensor<bfloat16_t> zero;
            zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mem.zero));
            AscendC::DataCopy(zero, zeroU, FWD_H_CHUNK * FWD_H_V);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Add(const FwdHCpMemory &mem, uint32_t segment, uint32_t chain, uint32_t subblock)
    {
        Init(SLICE_ELEMENTS);
        // Split contiguous physical rows for both KV and VK layouts.
        const uint64_t slice = chain * FwdHCpMemory::HEAD_BYTES + subblock * SLICE_ELEMENTS * sizeof(float);
        ReadSlice(mem.product + slice, x_);
        ReadSlice(mem.b + segment * mem.headsBytes + slice, y_);
        AscendC::Add(x_, x_, y_, SLICE_ELEMENTS);
        AscendC::PipeBarrier<PIPE_ALL>();
        WriteFloat(mem.seed + (segment + 1) * mem.headsBytes + slice, x_, SLICE_ELEMENTS);
    }

private:
    __aicore__ inline void ReadSlice(GM_ADDR address, AscendC::LocalTensor<float> tensor)
    {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(address));
        AscendC::DataCopy(tensor, gm, SLICE_ELEMENTS);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void WriteFloat(GM_ADDR address, AscendC::LocalTensor<float> tensor, uint32_t elements)
    {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(address));
        AscendC::DataCopy(gm, tensor, elements);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_{};
    AscendC::LocalTensor<float> x_, y_;
};

template <typename GateT, typename Policy, bool STATE_V_FIRST, bool STORE_V_NEW = true>
__aicore__ inline void FwdHCpPass(const FwdHKernelArgs &args,
                                  const FwdHWorkUnit &unit)
{
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        ChunkFwdHCubeArch22<Policy, STATE_V_FIRST> cube;
        cube.Init(args);
        cube.ProcessCp(unit);
    }
    if ASCEND_IS_AIV {
        // Cube emits D in the state's physical order for either layout.
        constexpr bool bulkState = Policy::DENSE_T16 && Policy::STORE_FINAL &&
            Policy::GATE_MODE == FwdHGateMode::SCALAR_G;
        constexpr bool bulkStage1 = bulkState && std::is_same<GateT, float>::value;
        if (unit.sequence.length % FWD_H_CHUNK != 0) {
            ChunkFwdHVecArch22<GateT, Policy, STATE_V_FIRST, STORE_V_NEW,
                              bulkState, false> vec;
            vec.Init(args);
            vec.ProcessCp(unit);
        } else {
            ChunkFwdHVecArch22<GateT, Policy, STATE_V_FIRST, STORE_V_NEW,
                              bulkState, bulkStage1> vec;
            vec.Init(args);
            vec.ProcessCp(unit);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

struct FwdHCpMixedMemory {
    uint64_t stride;
    GM_ADDR transform;
    GM_ADDR response;
    GM_ADDR seed;
    GM_ADDR identity;
    GM_ADDR product;

    __aicore__ explicit FwdHCpMixedMemory(const FwdHKernelArgs &args)
    {
        const uint32_t segments = args.tiling.cpSegments;
        stride = static_cast<uint64_t>(args.tiling.batch) * args.tiling.vNumHead * FWD_H_STATE_FP32_BYTES;
        transform = args.workspace + args.tiling.cpWorkspaceOffset;
        response = transform + (segments - 2) * stride;
        seed = response + (segments - 2) * stride;
        identity = seed + (segments - 1) * stride;
        product = identity + stride;
    }
};

class FwdHCpMixedPrefix {
    static constexpr uint32_t HALF = FWD_H_K * FWD_H_V / 2;
public:
    __aicore__ inline void Init(uint32_t core, uint32_t sub)
    {
        offset_ = (static_cast<uint64_t>(core) * 2 + sub) * HALF;
        GetTPipePtr()->InitBuffer(buffer_, 2 * HALF * sizeof(float));
        x_ = buffer_.Get<float>();
        y_ = x_[HALF];
    }

    __aicore__ inline void Constants(const FwdHCpMixedMemory &mem, uint32_t sub)
    {
        AscendC::Duplicate(x_, 0.0f, HALF);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0; r < FWD_H_K / 2; ++r) {
            x_.SetValue(r * (FWD_H_K + 1) + sub * (FWD_H_K / 2), 1.0f);
        }
        auto id = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE3);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(id);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(id);
        AscendC::DataCopy(FwdHCpGm<float>(mem.identity, offset_), x_, HALF);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Add(const FwdHCpMixedMemory &mem, uint32_t p)
    {
        AscendC::DataCopy(x_, FwdHCpGm<float>(mem.product, offset_), HALF);
        AscendC::DataCopy(y_, FwdHCpGm<float>(mem.response + (p - 1) * mem.stride, offset_), HALF);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Add(x_, x_, y_, HALF);
        AscendC::PipeBarrier<PIPE_ALL>();
        // Slot p holds S_{p+1} for both the next prefix product and replay.
        AscendC::DataCopy(FwdHCpGm<float>(mem.seed + p * mem.stride, offset_), x_, HALF);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    uint64_t offset_ = 0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_{};
    AscendC::LocalTensor<float> x_, y_;
};

template <typename GateT, typename Policy, bool VK, FwdHCpScanKind KIND, bool HANDOFF = false>
__aicore__ inline void FwdHCpMixedScan(const FwdHKernelArgs &args, const FwdHWorkUnit &unit)
{
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        // All scans consume H published by the AIV, including the first chunk with an initial state.
        ChunkFwdHCubeArch22<Policy, VK, KIND == FwdHCpScanKind::SUMMARY> cube;
        cube.Init(args);
        cube.ProcessCp(unit);
        if constexpr (HANDOFF) {
            AscendC::CrossCoreWaitFlag<0x2, PIPE_FIX>(FWD_H_ROUND_DONE_FLAG);
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FWD_H_ROUND_ACK_FLAG);
        }
    }
    if ASCEND_IS_AIV {
        FwdHCpMixedVec<GateT, Policy, VK, KIND> vec;
        vec.Run(args, unit);
        if constexpr (HANDOFF) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FWD_H_ROUND_DONE_FLAG);
            AscendC::CrossCoreWaitFlag<0x2, PIPE_V>(FWD_H_ROUND_ACK_FLAG);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename GateT, typename Policy, bool VK>
__aicore__ inline void FwdHCpMixed(const FwdHKernelArgs &args)
{
    using ScanPolicy = FwdHCompilePolicy<Policy::GATE_MODE, Policy::USE_EXP2, true, true>;
    uint32_t core = AscendC::GetBlockIdx();
    uint32_t sub = 0;
    if ASCEND_IS_AIV {
        core /= AscendC::GetSubBlockNum();
        sub = AscendC::GetSubBlockIdx();
    }
    const uint32_t heads = args.tiling.vNumHead;
    const uint32_t chains = args.tiling.batch * heads;
    const uint32_t group = core / chains;
    const uint32_t chain = core % chains;
    const uint32_t segments = args.tiling.cpSegments;
    const FwdHCpMixedMemory mem(args);
    if ASCEND_IS_AIV {
        if (core < chains) {
            if (sub == 0) {
                FwdHCpWriteGaps<bfloat16_t>(args, core);
            }
            AscendC::TPipe pipe;
            FwdHCpMixedPrefix prefix;
            prefix.Init(core, sub);
            prefix.Constants(mem, sub);
        }
    }
    AscendC::SyncAll<false>();

    uint64_t stateDelta = 0;
    const auto seq = FwdHCpSequence<false>(args, chain / heads, stateDelta);
    FwdHWorkUnit unit{seq, FwdHBuildHeadRange<Policy::GATE_MODE>(args.tiling, chain % heads, 1)};
    FwdHCpSetSequence(unit, seq.chunkCount, seq.length, segments, group);
    FwdHKernelArgs local = args;
    local.tiling.gatedEngine = 0;
    local.tiling.storeFinalState = true;
    if (group == 0) {
        if (local.tiling.useInitialState) {
            local.initialState += stateDelta;
        }
        local.finalState = mem.seed;
        FwdHCpMixedScan<GateT, ScanPolicy, VK, FwdHCpScanKind::FIRST>(local, unit);
    } else {
        // State stays in UB, so the kDecay slots can hold two private H snapshots.
        local.h = args.workspace + args.tiling.kDecayWorkspaceOffset +
            static_cast<uint64_t>(core) * FWD_H_AIC_HEAD_SLOTS * FWD_H_STATE_FP32_BYTES;
        local.tiling.useInitialState = false;
        local.finalState = mem.response + (group - 1) * mem.stride;
        FwdHCpMixedScan<GateT, ScanPolicy, VK, FwdHCpScanKind::SUMMARY, true>(local, unit);
        local.tiling.useInitialState = true;
        local.initialState = mem.identity;
        local.finalState = mem.transform + (group - 1) * mem.stride;
        local.tiling.cpZeroU = true;
        FwdHCpMixedScan<GateT, ScanPolicy, VK, FwdHCpScanKind::SUMMARY>(local, unit);
    }
    AscendC::SyncAll<false>();

    if (core < chains) {
        for (uint32_t p = 1; p + 1 < segments; ++p) {
            if ASCEND_IS_AIC {
                const uint64_t offset = static_cast<uint64_t>(core) * FWD_H_STATE_FP32_BYTES;
                GM_ADDR m = mem.transform + (p - 1) * mem.stride + offset;
                GM_ADDR s = mem.seed + (p - 1) * mem.stride + offset;
                AscendC::TPipe pipe;
                ChunkFwdHCubeArch22<ScanPolicy, VK> cube;
                cube.Init(args);
                cube.MergeCpFp32(VK ? s : m, VK ? m : s, mem.product + offset);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FWD_H_CP_PRODUCT_READY);
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FWD_H_CP_SEED_READY);
            }
            if ASCEND_IS_AIV {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FWD_H_CP_PRODUCT_READY);
                AscendC::TPipe pipe;
                FwdHCpMixedPrefix prefix;
                prefix.Init(core, sub);
                prefix.Add(mem, p);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FWD_H_CP_SEED_READY);
            }
        }
    }
    // Other groups replay from seeds written by the first group.
    AscendC::SyncAll<false>();

    unit.sequence = seq;
    FwdHCpSetSequence(unit, seq.chunkCount, seq.length, segments, group + 1);
    local = args;
    local.h += static_cast<uint64_t>((unit.sequence.tokenBegin - seq.tokenBegin) / FWD_H_CHUNK) *
        heads * FWD_H_STATE_BF16_BYTES;
    local.tiling.gatedEngine = 0;
    local.tiling.storeFinalState = group + 2 == segments && args.tiling.storeFinalState;
    local.tiling.useInitialState = true;
    local.initialState = mem.seed + group * mem.stride;
    if (local.tiling.storeFinalState) {
        local.finalState += stateDelta;
    }
    FwdHCpMixedScan<GateT, ScanPolicy, VK, FwdHCpScanKind::REPLAY>(local, unit);
}

template <typename GateT, typename CpPolicy, bool STATE_V_FIRST>
__aicore__ inline void FwdHCpFp32(const FwdHKernelArgs &args)
{
    // CP maps at most two heads to a core, even for packed sequences.
    // Each AIV owns one local slot, so the larger T16 tiles are safe.
    uint32_t core = AscendC::GetBlockIdx();
    uint32_t subblock = 0;
    if ASCEND_IS_AIV {
        core /= AscendC::GetSubBlockNum();
        subblock = AscendC::GetSubBlockIdx();
    }
    const uint32_t heads = args.tiling.vNumHead;
    const uint32_t batches = args.tiling.batch;
    const uint32_t chains = batches * heads;
    const uint32_t coreCount = AscendC::GetBlockNum();
    const uint32_t segments = args.tiling.cpSegments;
    const FwdHCpMemory mem(args);
    if ASCEND_IS_AIV {
        const uint32_t chain = core * FWD_H_AIV_COUNT + subblock;
        if (chain < chains) {
            FwdHCpWriteGaps<float>(args, chain);
            AscendC::TPipe pipe;
            FwdHCpVector vector;
            vector.Initialize(mem, chain);
        }
    }
    AscendC::SyncAll<false>();

    // Only S-1 segments need summaries; spend spare cores on their heads.
    const FwdHCpCoreWorkArch22 summary =
        FwdHCpBuildCoreWork(core, coreCount, segments, batches, heads, false);
    const uint32_t segment = summary.segment;
    FwdHWorkUnit unit{};
    uint64_t summaryDelta = 0;
    unit.sequence = FwdHCpSequence<true>(args, summary.batch, summaryDelta);
    const uint32_t summaryTokenBegin = unit.sequence.tokenBegin;
    FwdHCpSetSequence(unit, unit.sequence.chunkCount, unit.sequence.length, segments, segment);
    unit.headRound = FwdHBuildHeadRange<CpPolicy::GATE_MODE>(
        args.tiling, summary.hvBegin, summary.headCount);
    FwdHKernelArgs local = args;
    // Keep full input/batch strides; only the segment's output H origin moves.
    local.h += static_cast<uint64_t>((unit.sequence.tokenBegin - summaryTokenBegin) / FWD_H_CHUNK) *
        heads * FWD_H_STATE_BF16_BYTES;
    local.tiling.gatedEngine = 0;
    local.tiling.storeFinalState = true;
    local.tiling.useInitialState = segment == 0 && args.tiling.useInitialState;
    if (local.tiling.useInitialState) {
        local.initialState += summaryDelta;
    }
    // The first pass computes the real S_1, including the user's initial state.
    local.finalState = segment == 0 ? mem.seed + mem.headsBytes
        : mem.b + segment * mem.headsBytes;
    if (segment == 0) {
        FwdHCpPass<GateT, CpPolicy, STATE_V_FIRST>(local, unit);
    } else {
        // Only internal segments need both B and M. Replay publishes their v_new.
        FwdHCpPass<GateT, CpPolicy, STATE_V_FIRST, false>(local, unit);
        local.tiling.useInitialState = true;
        local.initialState = mem.identity;
        local.finalState = mem.a + segment * mem.headsBytes;
        local.u = mem.zero;
        local.tiling.cpZeroU = true;
        FwdHCpPass<GateT, CpPolicy, STATE_V_FIRST, false>(local, unit);
    }
    // Each block owns disjoint summary outputs. Publish them and S_1 together.
    AscendC::SyncAll<false>();
    // The AIC and both of its AIVs advance one chain independently of other cores.
    if (core < chains) {
        for (uint32_t p = 1; p + 1 < segments; ++p) {
            if ASCEND_IS_AIC {
                const uint64_t head = core * FwdHCpMemory::HEAD_BYTES;
                const uint64_t offset = p * mem.headsBytes + head;
                GM_ADDR m = mem.a + offset;
                GM_ADDR s = mem.seed + offset;
                AscendC::TPipe pipe;
                ChunkFwdHCubeArch22<CpPolicy, STATE_V_FIRST> cube;
                cube.Init(args);
                // VK stores both operands transposed, so compute S^T @ M^T.
                cube.MergeCpFp32(STATE_V_FIRST ? s : m, STATE_V_FIRST ? m : s, mem.product + head);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FWD_H_CP_PRODUCT_READY);
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FWD_H_CP_SEED_READY);
            }
            if ASCEND_IS_AIV {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FWD_H_CP_PRODUCT_READY);
                AscendC::TPipe pipe;
                FwdHCpVector vector;
                vector.Add(mem, p, core, subblock);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FWD_H_CP_SEED_READY);
            }
        }
    }
    // Replay can read another core's seed and overwrite its B scratch.
    AscendC::SyncAll<false>();
    const FwdHCpCoreWorkArch22 replay =
        FwdHCpBuildCoreWork(core, coreCount, segments, batches, heads, true);
    uint64_t replayDelta = 0;
    unit.sequence = FwdHCpSequence<true>(args, replay.batch, replayDelta);
    const uint32_t sequenceTokenBegin = unit.sequence.tokenBegin;
    FwdHCpSetSequence(unit, unit.sequence.chunkCount, unit.sequence.length, segments, replay.segment);
    unit.headRound = FwdHBuildHeadRange<CpPolicy::GATE_MODE>(
        args.tiling, replay.hvBegin, replay.headCount);
    local = args;
    local.h += static_cast<uint64_t>((unit.sequence.tokenBegin - sequenceTokenBegin) / FWD_H_CHUNK) *
        heads * FWD_H_STATE_BF16_BYTES;
    local.tiling.gatedEngine = 0;
    local.tiling.storeFinalState = true;
    local.tiling.cpZeroU = false;
    local.tiling.useInitialState = true;
    local.initialState = mem.seed + replay.segment * mem.headsBytes;
    local.finalState = replay.segment + 1 == segments && args.tiling.storeFinalState
        ? args.finalState + replayDelta : mem.b + replay.segment * mem.headsBytes;
    // Segment zero's public H/v_new already came from its first summary pass.
    FwdHCpPass<GateT, CpPolicy, STATE_V_FIRST>(local, unit);
}

template <typename GateT, typename Policy, bool STATE_V_FIRST>
__aicore__ inline void RunFwdHCpArch22(const FwdHKernelArgs &args)
{
    if constexpr (Policy::STATE_FP32) {
        FwdHCpFp32<GateT, Policy, STATE_V_FIRST>(args);
    } else {
        FwdHCpMixed<GateT, Policy, STATE_V_FIRST>(args);
    }
}

} // namespace GDN
#endif // ARCH22_CHUNK_FWD_H_CP_H
