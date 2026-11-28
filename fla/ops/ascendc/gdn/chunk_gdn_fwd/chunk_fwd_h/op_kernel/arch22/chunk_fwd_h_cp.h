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
    static constexpr uint64_t HEADS_BYTES = 8 * HEAD_BYTES;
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
        a = args.workspace + args.tiling.cpWorkspaceOffset;
        b = a + args.tiling.cpSegments * HEADS_BYTES;
        seed = b + args.tiling.cpSegments * HEADS_BYTES;
        identity = seed + args.tiling.cpSegments * HEADS_BYTES;
        left = identity + HEADS_BYTES;
        right = left + HEADS_BYTES / 2;
        product = right + HEADS_BYTES / 2;
        zero = product + HEADS_BYTES;
    }
};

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

    __aicore__ inline void Initialize(const FwdHCpMemory &mem, uint32_t hv)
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
        WriteFloat(mem.identity + hv * FwdHCpMemory::HEAD_BYTES, x_);
        if (hv == 0) {
            AscendC::Duplicate(bfX_, static_cast<bfloat16_t>(0), 64 * 128);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::GlobalTensor<bfloat16_t> zero;
            zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mem.zero));
            AscendC::DataCopy(zero, bfX_, 64 * 128);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <bool SEED_RESIDENT = false>
    __aicore__ inline void Prepare(const FwdHCpMemory &mem, uint32_t segment, uint32_t hv)
    {
        const uint64_t head = hv * FwdHCpMemory::HEAD_BYTES;
        if constexpr (!SEED_RESIDENT) {
            ReadFloat(mem.seed + segment * FwdHCpMemory::HEADS_BYTES + head, x_);
        }
        ReadFloat(mem.a + segment * FwdHCpMemory::HEADS_BYTES + head, y_);
        for (uint32_t offset = 0; offset < 128 * 128; offset += 8192) {
            AscendC::Cast(bfX_[offset], x_[offset], AscendC::RoundMode::CAST_RINT, 8192);
            AscendC::Cast(bfY_[offset], y_[offset], AscendC::RoundMode::CAST_RINT, 8192);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<bfloat16_t> left, right;
        left.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mem.left + head / 2));
        right.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mem.right + head / 2));
        AscendC::DataCopy(left, bfX_, 128 * 128);
        AscendC::DataCopy(right, bfY_, 128 * 128);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Add(const FwdHCpMemory &mem, uint32_t segment, uint32_t hv)
    {
        const uint64_t head = hv * FwdHCpMemory::HEAD_BYTES;
        ReadFloat(mem.product + head, x_);
        ReadFloat(mem.b + segment * FwdHCpMemory::HEADS_BYTES + head, y_);
        for (uint32_t offset = 0; offset < 128 * 128; offset += 8192) {
            AscendC::Add(x_[offset], x_[offset], y_[offset], 8192);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        WriteFloat(mem.seed + (segment + 1) * FwdHCpMemory::HEADS_BYTES + head, x_);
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
        ChunkFwdHVecArch22<GateT, Policy, STATE_V_FIRST, STORE_V_NEW,
                          Policy::DENSE_T16, Policy::DENSE_T16> vec;
        vec.Init(args);
        vec.ProcessCp(unit);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename GateT, typename Policy, bool STATE_V_FIRST>
__aicore__ inline bool RunFwdHCp(const FwdHKernelArgs &args)
{
    if constexpr (!(std::is_same<GateT, float>::value &&
                    Policy::GATE_MODE == FwdHGateMode::SCALAR_G && Policy::USE_EXP2 &&
                    Policy::STATE_FP32 && Policy::STORE_FINAL && STATE_V_FIRST)) {
        return false;
    } else {
        if (args.tiling.cpSegments < 2) {
            return false;
        }
        uint32_t core = AscendC::GetBlockIdx();
        uint32_t subblock = 0;
        if ASCEND_IS_AIV {
            core /= AscendC::GetSubBlockNum();
            subblock = AscendC::GetSubBlockIdx();
        }
        const uint32_t hvBegin = (core % 4) * 2;
        const uint32_t hv = hvBegin + subblock;
        const uint32_t segments = args.tiling.cpSegments;
        const FwdHCpMemory mem(args);
        if ASCEND_IS_AIV {
            if (core < 4) {
                AscendC::TPipe pipe;
                FwdHCpVector vector;
                vector.Init();
                vector.Initialize(mem, hv);
            }
        }
        AscendC::SyncAll<false>();

        // Segment zero needs one summary pass; middle segments need B and A.
        // P5 shifts middle chunks into the faster CG1 replay-only tail.
        // P5 gives the first summary eight AICs; init/prefix retain their head mapping.
        const bool singleSummaryHead = segments == 5 && core < 8;
        const uint32_t segment = segments == 5
            ? (singleSummaryHead ? 0 : 1 + (core - 8) / 4) : core / 4;
        const uint32_t summaryHvBegin = singleSummaryHead ? core : hvBegin;
        const uint32_t segmentChunks = 176 / (segments + 1);
        const uint32_t firstSegmentChunks = 2 * segmentChunks;
        const uint32_t middleSegmentChunks = segments == 5 ? 27 : segmentChunks;
        const uint32_t begin = segment == 0 ? 0
            : firstSegmentChunks + (segment - 1) * middleSegmentChunks;
        const uint32_t end = segment + 1 == segments ? 176
            : firstSegmentChunks + segment * middleSegmentChunks;
        FwdHWorkUnit unit{};
        unit.sequence.tokenBegin = begin * FWD_H_CHUNK;
        unit.sequence.length = (end - begin) * FWD_H_CHUNK;
        unit.sequence.chunkCount = end - begin;
        unit.sequence.totalChunks = 176;
        unit.headRound = FwdHBuildHeadRange<Policy::GATE_MODE>(
            args.tiling, summaryHvBegin, singleSummaryHead ? 1 : 2);
        FwdHKernelArgs local = args;
        // Keep input strides at T=11264; only the local output H origin moves.
        local.h += static_cast<uint64_t>(begin) * 8 * FWD_H_STATE_BF16_BYTES;
        local.tiling.gatedEngine = 0;
        local.tiling.useInitialState = false;
        // B_0 is S_1; its only consumer reads seed[1], so write it there directly.
        local.finalState = segment == 0 ? mem.seed + FwdHCpMemory::HEADS_BYTES
            : mem.b + segment * FwdHCpMemory::HEADS_BYTES;
        if (segment + 1 < segments) {
            // Only segment zero keeps the B pass's public v_new.
            if (segment == 0) {
                FwdHCpPass<GateT, Policy, STATE_V_FIRST>(local, unit);
            } else {
                FwdHCpPass<GateT, Policy, STATE_V_FIRST, false>(local, unit);
            }
        }
        local.tiling.useInitialState = true;
        local.initialState = mem.identity;
        local.finalState = mem.a + segment * FwdHCpMemory::HEADS_BYTES;
        local.u = mem.zero;
        local.tiling.cpZeroU = true;
        // A_0 is unnecessary because S_0 is zero.
        if (segment > 0 && segment + 1 < segments) {
            FwdHCpPass<GateT, Policy, STATE_V_FIRST, false>(local, unit);
        }
        // Each block owns disjoint summary outputs. Publish them and S_1 together.
        AscendC::SyncAll<false>();
        if ASCEND_IS_AIV {
            if (core < 4 && segments > 2) {
                AscendC::TPipe pipe;
                FwdHCpVector vector;
                vector.Init();
                vector.Prepare(mem, 1, hv);
            }
        }
        AscendC::SyncAll<false>();
        for (uint32_t p = 1; p + 1 < segments; ++p) {
            if ASCEND_IS_AIC {
                // MergeCp uses global phase barriers, so head products can run
                // on eight AICs independently of the scan's head-pair mapping.
                if (core < 8) {
                    AscendC::TPipe pipe;
                    ChunkFwdHCubeArch22<Policy, STATE_V_FIRST> cube;
                    cube.Init(args);
                    cube.MergeCp(mem.left + core * FwdHCpMemory::HEAD_BYTES / 2,
                        mem.right + core * FwdHCpMemory::HEAD_BYTES / 2,
                        mem.product + core * FwdHCpMemory::HEAD_BYTES);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            AscendC::SyncAll<false>();
            if ASCEND_IS_AIV {
                if (core < 4) {
                    AscendC::TPipe pipe;
                    FwdHCpVector vector;
                    vector.Init();
                    vector.Add(mem, p, hv);
                    // Add leaves seed[p+1,hv] in this object's x_ after its GM write.
                    // Prepare can reuse it instead of reloading the same seed.
                    if (p + 2 < segments) {
                        vector.Prepare<true>(mem, p + 1, hv);
                    }
                }
            }
            AscendC::SyncAll<false>();
        }
        if (segments == 5) {
            // Use the four idle replay AICs to give the longer tail one head per AIC.
            const bool singleHead = core >= 12;
            const uint32_t replaySegment = singleHead ? 4 : 1 + core / 4;
            const uint32_t replayHvBegin = singleHead ? core - 12 : (core % 4) * 2;
            const uint32_t replayBegin = firstSegmentChunks + (replaySegment - 1) * middleSegmentChunks;
            const uint32_t replayEnd = replaySegment + 1 == segments ? 176
                : firstSegmentChunks + replaySegment * middleSegmentChunks;
            unit.sequence.tokenBegin = replayBegin * FWD_H_CHUNK;
            unit.sequence.length = (replayEnd - replayBegin) * FWD_H_CHUNK;
            unit.sequence.chunkCount = replayEnd - replayBegin;
            unit.headRound = FwdHBuildHeadRange<Policy::GATE_MODE>(
                args.tiling, replayHvBegin, singleHead ? 1 : 2);
            local = args;
            local.h += static_cast<uint64_t>(replayBegin) * 8 * FWD_H_STATE_BF16_BYTES;
            local.tiling.gatedEngine = 0;
            local.tiling.cpZeroU = false;
            local.tiling.useInitialState = true;
            local.initialState = mem.seed + replaySegment * FwdHCpMemory::HEADS_BYTES;
            local.finalState = replaySegment + 1 == segments ? args.finalState
                : mem.b + replaySegment * FwdHCpMemory::HEADS_BYTES;
            FwdHCpPass<GateT, Policy, STATE_V_FIRST>(local, unit);
            return true;
        }
        local.u = args.u;
        local.tiling.cpZeroU = false;
        local.tiling.useInitialState = segment != 0;
        local.initialState = mem.seed + segment * FwdHCpMemory::HEADS_BYTES;
        local.finalState = segment + 1 == segments ? args.finalState
            : mem.b + segment * FwdHCpMemory::HEADS_BYTES;
        // Segment zero already produced its final public H/v_new in the B pass;
        // it was never overwritten by the transform pass.
        if (segment != 0) {
            FwdHCpPass<GateT, Policy, STATE_V_FIRST>(local, unit);
        }
        return true;
    }
}

} // namespace GDN
#endif // ARCH22_CHUNK_FWD_H_CP_H
