/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software under the BSD 3-Clause License.
 */
#ifndef ARCH22_CHUNK_FWD_H_CP_H
#define ARCH22_CHUNK_FWD_H_CP_H

#include "chunk_fwd_h_cube.h"
#include "chunk_fwd_h_vec.h"

namespace GDN {

struct FwdHCpMemory {
    static constexpr uint64_t HEAD_BYTES = 128 * 128 * sizeof(float);
    uint64_t headsBytes;
    GM_ADDR a;
    GM_ADDR b;
    GM_ADDR seed;
    GM_ADDR identity;
    GM_ADDR left;
    GM_ADDR right;
    GM_ADDR product;
    GM_ADDR zero;

    __aicore__ explicit FwdHCpMemory(const FwdHKernelArgs &args)
    {
        headsBytes = static_cast<uint64_t>(args.tiling.batch) * args.tiling.vNumHead * HEAD_BYTES;
        a = args.workspace + args.tiling.cpWorkspaceOffset;
        b = a + args.tiling.cpSegments * headsBytes;
        seed = b + args.tiling.cpSegments * headsBytes;
        identity = seed + args.tiling.cpSegments * headsBytes;
        left = identity + headsBytes;
        right = left + headsBytes / 2;
        product = right + headsBytes / 2;
        zero = product + headsBytes;
    }
};

struct FwdHCpCoreWork {
    uint32_t segment = 0;
    uint32_t batch = 0;
    uint32_t hvBegin = 0;
    uint32_t headCount = 0;
};

__aicore__ inline FwdHCpCoreWork FwdHCpBuildCoreWork(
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
                    FwdHCpCoreWork work{};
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
                                        uint32_t segments, uint32_t segment)
{
    const uint32_t baseChunks = totalChunks / (segments + 1);
    const uint32_t firstChunks = 2 * baseChunks;
    // Preserve the measured five-segment balance, including the 20-AIC schedule.
    const uint32_t middleChunks = segments == 5 ? baseChunks - 2 : baseChunks;
    const uint32_t begin = segment == 0 ? 0 : firstChunks + (segment - 1) * middleChunks;
    const uint32_t end = segment + 1 == segments ? totalChunks : firstChunks + segment * middleChunks;
    unit.sequence.tokenBegin = begin * FWD_H_CHUNK;
    unit.sequence.length = (end - begin) * FWD_H_CHUNK;
    unit.sequence.chunkCount = end - begin;
    unit.sequence.totalChunks = totalChunks;
}

// Short, infrequent prefix stages use explicit full-pipe fences. They run
// outside the production pipeline and cannot alias its resident UB state.
class FwdHCpVector {
public:
    __aicore__ inline void Init()
    {
        GetTPipePtr()->InitBuffer(buffer_, 192 * 1024);
        auto raw = buffer_.Get<uint8_t>();
        x_ = raw.template ReinterpretCast<float>();
        y_ = raw[64 * 1024].template ReinterpretCast<float>();
        bfX_ = raw[128 * 1024].template ReinterpretCast<bfloat16_t>();
        bfY_ = raw[160 * 1024].template ReinterpretCast<bfloat16_t>();
    }

    __aicore__ inline void Initialize(const FwdHCpMemory &mem, uint32_t chain)
    {
        for (uint32_t offset = 0; offset < 128 * 128; offset += 8192) {
            AscendC::Duplicate(x_[offset], 0.0f, 8192);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t row = 0; row < 128; ++row) {
            x_.SetValue(row * 128 + row, 1.0f);
        }
        const auto scalarReady = GetTPipePtr()->AllocEventID<AscendC::HardEvent::S_V>();
        AscendC::SetFlag<AscendC::HardEvent::S_V>(scalarReady);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(scalarReady);
        for (uint32_t offset = 0; offset < 128 * 128; offset += 8192) {
            AscendC::Adds(x_[offset], x_[offset], 0.0f, 8192);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::S_V>(scalarReady);
        WriteFloat(mem.identity + chain * FwdHCpMemory::HEAD_BYTES, x_);
        if (chain == 0) {
            AscendC::Duplicate(bfX_, static_cast<bfloat16_t>(0), 64 * 128);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::GlobalTensor<bfloat16_t> zero;
            zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mem.zero));
            AscendC::DataCopy(zero, bfX_, 64 * 128);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <bool SEED_RESIDENT = false, bool STATE_V_FIRST = true>
    __aicore__ inline void Prepare(const FwdHCpMemory &mem, uint32_t segment, uint32_t chain)
    {
        const uint64_t head = chain * FwdHCpMemory::HEAD_BYTES;
        if constexpr (!SEED_RESIDENT) {
            ReadFloat(mem.seed + segment * mem.headsBytes + head, x_);
        }
        ReadFloat(mem.a + segment * mem.headsBytes + head, y_);
        for (uint32_t offset = 0; offset < 128 * 128; offset += 8192) {
            AscendC::Cast(bfX_[offset], x_[offset], AscendC::RoundMode::CAST_RINT, 8192);
            AscendC::Cast(bfY_[offset], y_[offset], AscendC::RoundMode::CAST_RINT, 8192);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<bfloat16_t> left, right;
        left.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mem.left + head / 2));
        right.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mem.right + head / 2));
        if constexpr (STATE_V_FIRST) {
            AscendC::DataCopy(left, bfX_, 128 * 128);
            AscendC::DataCopy(right, bfY_, 128 * 128);
        } else {
            AscendC::DataCopy(left, bfY_, 128 * 128);
            AscendC::DataCopy(right, bfX_, 128 * 128);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Add(const FwdHCpMemory &mem, uint32_t segment, uint32_t chain)
    {
        const uint64_t head = chain * FwdHCpMemory::HEAD_BYTES;
        ReadFloat(mem.product + head, x_);
        ReadFloat(mem.b + segment * mem.headsBytes + head, y_);
        for (uint32_t offset = 0; offset < 128 * 128; offset += 8192) {
            AscendC::Add(x_[offset], x_[offset], y_[offset], 8192);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        WriteFloat(mem.seed + (segment + 1) * mem.headsBytes + head, x_);
    }

private:
    __aicore__ inline void ReadFloat(GM_ADDR address, AscendC::LocalTensor<float> tensor)
    {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(address));
        AscendC::DataCopy(tensor, gm, 128 * 128);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void WriteFloat(GM_ADDR address, AscendC::LocalTensor<float> tensor)
    {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(address));
        AscendC::DataCopy(gm, tensor, 128 * 128);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_{};
    AscendC::LocalTensor<float> x_, y_;
    AscendC::LocalTensor<bfloat16_t> bfX_, bfY_;
};

template <typename GateT, typename Policy, bool STATE_V_FIRST, bool STORE_V_NEW = true,
          bool RING_H = false, bool PUBLISH_SEED = false>
__aicore__ inline void FwdHCpPass(const FwdHKernelArgs &args,
                                  const FwdHWorkUnit &unit)
{
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        ChunkFwdHCubeArch22<Policy, STATE_V_FIRST, RING_H> cube;
        cube.Init(args);
        cube.ProcessCp(unit);
        if constexpr (PUBLISH_SEED) {
            AscendC::CrossCoreWaitFlag<0x2, PIPE_FIX>(FwdHAicPeerFlag(FWD_H_ROUND_DONE_FLAG, 0, 0));
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FwdHAicPeerFlag(FWD_H_ROUND_ACK_FLAG, 0, 0));
        }
    }
    if ASCEND_IS_AIV {
        // Cube emits D in the state's physical order for either layout.
        constexpr bool bulkState = Policy::DENSE_T16 && Policy::STORE_FINAL;
        constexpr bool bulkStage1 = bulkState && std::is_same<GateT, float>::value;
        ChunkFwdHVecArch22<GateT, Policy, STATE_V_FIRST, STORE_V_NEW,
                          bulkState, bulkStage1, RING_H> vec;
        vec.Init(args);
        vec.ProcessCp(unit);
        if constexpr (PUBLISH_SEED) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FwdHAivLocalFlag(FWD_H_ROUND_DONE_FLAG, 0));
            AscendC::CrossCoreWaitFlag<0x2, PIPE_V>(FwdHAivLocalFlag(FWD_H_ROUND_ACK_FLAG, 0));
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// BF16 chunk rounding is nonlinear: obtain each seed by replaying the exact prefix.
template <typename GateT, typename Policy, bool STATE_V_FIRST>
__aicore__ inline void FwdHCpExactReplay(const FwdHKernelArgs &args)
{
    static_assert(!Policy::STATE_FP32 && Policy::GATE_MODE == FwdHGateMode::SCALAR_G,
                  "Exact CP prefix replay is for BF16 scalar-gate state");
    using PrefixPolicy = FwdHCompilePolicy<Policy::GATE_MODE, Policy::USE_EXP2,
        Policy::STATE_FP32, true, Policy::DENSE_T16>;
    uint32_t core = AscendC::GetBlockIdx();
    if ASCEND_IS_AIV {
        core /= AscendC::GetSubBlockNum();
    }
    const uint32_t segment = core / 8;
    const uint32_t segments = args.tiling.cpSegments;
    const uint32_t begin = 176 * segment / segments;
    const uint32_t end = 176 * (segment + 1) / segments;
    const FwdHCpMemory mem(args);
    FwdHWorkUnit unit{};
    unit.sequence.totalChunks = 176;
    unit.headRound = FwdHBuildHeadRange<Policy::GATE_MODE>(args.tiling, core % 8, 1);
    if (begin != 0) {
        unit.sequence.length = begin * FWD_H_CHUNK;
        unit.sequence.chunkCount = begin;
        FwdHKernelArgs prefix = args;
        prefix.tiling.gatedEngine = 0;
        prefix.tiling.storeFinalState = true;
        // Two BF16 H chunks occupy one FP32-sized heads slot.
        prefix.h = mem.zero + 64 * 128 * sizeof(bfloat16_t) +
            segment * mem.headsBytes;
        prefix.finalState = mem.seed + segment * mem.headsBytes;
        FwdHCpPass<GateT, PrefixPolicy, STATE_V_FIRST, false, true, true>(prefix, unit);
    }
    // The local mode2 handoff publishes both seed slices before replay's first S0.
    unit.sequence.tokenBegin = begin * FWD_H_CHUNK;
    unit.sequence.length = (end - begin) * FWD_H_CHUNK;
    unit.sequence.chunkCount = end - begin;
    FwdHKernelArgs local = args;
    local.tiling.gatedEngine = 0;
    local.h += static_cast<uint64_t>(begin) * 8 * FWD_H_STATE_BF16_BYTES;
    if (segment != 0) {
        local.tiling.useInitialState = true;
        local.initialState = mem.seed + segment * mem.headsBytes;
    }
    // Keep bulk enabled for all chunks; nofinal's unused terminal update stays private.
    local.tiling.storeFinalState = true;
    local.finalState = segment + 1 == segments && Policy::STORE_FINAL ? args.finalState
        : mem.b + segment * mem.headsBytes;
    FwdHCpPass<GateT, PrefixPolicy, STATE_V_FIRST>(local, unit);
}

template <typename GateT, typename Policy, bool STATE_V_FIRST>
__aicore__ inline bool RunFwdHCp(const FwdHKernelArgs &args)
{
    if constexpr (Policy::GATE_MODE != FwdHGateMode::SCALAR_G) {
        return false;
    } else if constexpr (!Policy::STATE_FP32) {
        if (args.tiling.cpSegments < 2) {
            return false;
        }
        FwdHCpExactReplay<GateT, Policy, STATE_V_FIRST>(args);
        return true;
    } else {
        if (args.tiling.cpSegments < 2) {
            return false;
        }
        using CpPolicy = FwdHCompilePolicy<Policy::GATE_MODE, Policy::USE_EXP2,
            true, true, Policy::DENSE_T16>;
        uint32_t core = AscendC::GetBlockIdx();
        uint32_t subblock = 0;
        if ASCEND_IS_AIV {
            core /= AscendC::GetSubBlockNum();
            subblock = AscendC::GetSubBlockIdx();
        }
        const uint32_t heads = args.tiling.vNumHead;
        const uint32_t batches = args.tiling.batch;
        const uint32_t chains = batches * heads;
        const uint32_t pairCores = (chains + 1) / 2;
        const uint32_t chain = core * 2 + subblock;
        const uint32_t coreCount = AscendC::GetBlockNum();
        const uint32_t segments = args.tiling.cpSegments;
        const uint32_t totalChunks =
            (args.tiling.seqlen + FWD_H_CHUNK - 1) / FWD_H_CHUNK;
        const FwdHCpMemory mem(args);
        if ASCEND_IS_AIV {
            if (core < pairCores && chain < chains) {
                AscendC::TPipe pipe;
                FwdHCpVector vector;
                vector.Init();
                vector.Initialize(mem, chain);
            }
        }
        AscendC::SyncAll<false>();

        // Only S-1 segments need summaries; spend spare cores on their heads.
        const FwdHCpCoreWork summary =
            FwdHCpBuildCoreWork(core, coreCount, segments, batches, heads, false);
        const uint32_t segment = summary.segment;
        FwdHWorkUnit unit{};
        unit.sequence.sequence = summary.batch;
        unit.sequence.physicalBatch = summary.batch;
        FwdHCpSetSequence(unit, totalChunks, segments, segment);
        unit.headRound = FwdHBuildHeadRange<Policy::GATE_MODE>(
            args.tiling, summary.hvBegin, summary.headCount);
        FwdHKernelArgs local = args;
        // Keep full input/batch strides; only the segment's output H origin moves.
        local.h += static_cast<uint64_t>(unit.sequence.tokenBegin / FWD_H_CHUNK) *
            heads * FWD_H_STATE_BF16_BYTES;
        local.tiling.gatedEngine = 0;
        local.tiling.storeFinalState = true;
        local.tiling.useInitialState = segment == 0 && args.tiling.useInitialState;
        // The first pass computes the real S_1, including the user's initial state.
        local.finalState = segment == 0 ? mem.seed + mem.headsBytes
            : mem.b + segment * mem.headsBytes;
        if (segment + 1 < segments) {
            // Only segment zero keeps the B pass's public v_new.
            if (segment == 0) {
                FwdHCpPass<GateT, CpPolicy, STATE_V_FIRST>(local, unit);
            } else {
                FwdHCpPass<GateT, CpPolicy, STATE_V_FIRST, false>(local, unit);
            }
        }
        local.tiling.useInitialState = true;
        local.initialState = mem.identity;
        local.finalState = mem.a + segment * mem.headsBytes;
        local.u = mem.zero;
        local.tiling.cpZeroU = true;
        // A_0 is unnecessary: the first pass already computed the true S_1.
        if (segment > 0 && segment + 1 < segments) {
            FwdHCpPass<GateT, CpPolicy, STATE_V_FIRST, false>(local, unit);
        }
        // Each block owns disjoint summary outputs. Publish them and S_1 together.
        AscendC::SyncAll<false>();
        if ASCEND_IS_AIV {
            if (core < pairCores && chain < chains && segments > 2) {
                AscendC::TPipe pipe;
                FwdHCpVector vector;
                vector.Init();
                vector.Prepare<false, STATE_V_FIRST>(mem, 1, chain);
            }
        }
        AscendC::SyncAll<false>();
        for (uint32_t p = 1; p + 1 < segments; ++p) {
            if ASCEND_IS_AIC {
                // One product per batch/head chain, regardless of scan mapping.
                if (core < chains) {
                    AscendC::TPipe pipe;
                    ChunkFwdHCubeArch22<CpPolicy, STATE_V_FIRST> cube;
                    cube.Init(args);
                    cube.MergeCp(mem.left + core * FwdHCpMemory::HEAD_BYTES / 2,
                        mem.right + core * FwdHCpMemory::HEAD_BYTES / 2,
                        mem.product + core * FwdHCpMemory::HEAD_BYTES);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            AscendC::SyncAll<false>();
            if ASCEND_IS_AIV {
                if (core < pairCores && chain < chains) {
                    AscendC::TPipe pipe;
                    FwdHCpVector vector;
                    vector.Init();
                    vector.Add(mem, p, chain);
                    // Add leaves seed[p+1,chain] in x_ after its GM write.
                    // Prepare can reuse it instead of reloading the same seed.
                    if (p + 2 < segments) {
                        vector.Prepare<true, STATE_V_FIRST>(mem, p + 1, chain);
                    }
                }
            }
            AscendC::SyncAll<false>();
        }
        const FwdHCpCoreWork replay =
            FwdHCpBuildCoreWork(core, coreCount, segments, batches, heads, true);
        unit.sequence.sequence = replay.batch;
        unit.sequence.physicalBatch = replay.batch;
        FwdHCpSetSequence(unit, totalChunks, segments, replay.segment);
        unit.headRound = FwdHBuildHeadRange<Policy::GATE_MODE>(
            args.tiling, replay.hvBegin, replay.headCount);
        local = args;
        local.h += static_cast<uint64_t>(unit.sequence.tokenBegin / FWD_H_CHUNK) *
            heads * FWD_H_STATE_BF16_BYTES;
        local.tiling.gatedEngine = 0;
        local.tiling.storeFinalState = true;
        local.tiling.cpZeroU = false;
        local.tiling.useInitialState = true;
        local.initialState = mem.seed + replay.segment * mem.headsBytes;
        local.finalState = replay.segment + 1 == segments && Policy::STORE_FINAL ? args.finalState
            : mem.b + replay.segment * mem.headsBytes;
        // Segment zero's public H/v_new already came from its first summary pass.
        FwdHCpPass<GateT, CpPolicy, STATE_V_FIRST>(local, unit);
        return true;
    }
}

} // namespace GDN
#endif // ARCH22_CHUNK_FWD_H_CP_H
