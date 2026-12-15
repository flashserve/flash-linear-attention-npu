/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef ARCH22_CHUNK_FWD_H_VEC_H
#define ARCH22_CHUNK_FWD_H_VEC_H

#include <type_traits>

#include "../chunk_fwd_h_policy.h"
#include "../chunk_fwd_h_utils.h"

namespace GDN {

constexpr float FWD_H_ARCH22_LN2 = 0.69314718055994530942f;

// A2 向量 API 间无硬件 RAW 追踪，S1/S3 计算路径的中间屏障为必要保护，勿剪除。
template <typename GateT, typename CompilePolicy, bool STATE_V_FIRST>
class ChunkFwdHVecArch22 {
public:
    __aicore__ inline void Init(const FwdHKernelArgs &args)
    {
        args_ = args;
        coreIdx_ = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        coreNum_ = AscendC::GetBlockNum();
        aiv_ = AscendC::GetSubBlockIdx();
        InitBuffers();
        InitEvents();
    }

    __aicore__ inline void InitEvents()
    {
        for (uint32_t slot = 0; slot < FWD_H_AIV_HEAD_SLOTS; ++slot) {
            for (uint32_t buf = 0; buf < TILE_BUFS; ++buf) {
                ioFreeEvent_[slot][buf] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
                ioReadyEvent_[slot][buf] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
                ioDoneEvent_[slot][buf] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, buf));
            }
            scalarReadEvent_[slot] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_S>();
            scalarWriteEvent_[slot] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::S_V>();
        }
    }

    __aicore__ inline AscendC::TEventID IoFreeEvent(uint32_t slot, uint32_t buf) const
    {
        return ioFreeEvent_[slot][buf];
    }

    __aicore__ inline AscendC::TEventID IoReadyEvent(uint32_t slot, uint32_t buf) const
    {
        return ioReadyEvent_[slot][buf];
    }

    __aicore__ inline AscendC::TEventID IoDoneEvent(uint32_t slot, uint32_t buf) const
    {
        return ioDoneEvent_[slot][buf];
    }

    __aicore__ inline AscendC::TEventID ScalarReadEvent(uint32_t slot) const
    {
        return scalarReadEvent_[slot];
    }

    __aicore__ inline AscendC::TEventID ScalarWriteEvent(uint32_t slot) const
    {
        return scalarWriteEvent_[slot];
    }

    __aicore__ inline void Process()
    {
        const FwdHCoreHeadRange range =
            FwdHResolveCoreHeadRange(args_.tiling, coreIdx_, coreNum_);
        const uint32_t headsPerSequence = static_cast<uint32_t>(args_.tiling.vNumHead);
        uint32_t cachedSequence = FwdHSequenceCount(args_.tiling);
        FwdHSequenceSpan sequenceSpan{};
        FwdHSequenceCursor sequenceCursor{};
        for (uint32_t cursor = range.begin; cursor < range.end;) {
            const uint32_t sequence = cursor / headsPerSequence;
            const uint32_t hvBegin = cursor - sequence * headsPerSequence;
            uint32_t unitHeads = range.end - cursor;
            const uint32_t sequenceRemain = headsPerSequence - hvBegin;
            if (unitHeads > sequenceRemain) {
                unitHeads = sequenceRemain;
            }
            if (unitHeads > FWD_H_AIC_HEAD_SLOTS) {
                unitHeads = FWD_H_AIC_HEAD_SLOTS;
            }
            if (sequence != cachedSequence) {
                sequenceSpan = FwdHResolveSequence(args_, sequence, sequenceCursor);
                cachedSequence = sequence;
            }
            const FwdHWorkUnit unit{
                sequenceSpan,
                FwdHBuildHeadRange<CompilePolicy::GATE_MODE>(args_.tiling, hvBegin, unitHeads)};
            cursor += unitHeads;
            if (unit.sequence.chunkCount != 0 && unit.headRound.activeHeadCount != 0) {
                ProcessWorkUnit(unit, cursor < range.end);
            } else if (unit.sequence.chunkCount == 0 && unit.headRound.activeHeadCount != 0 &&
                       args_.tiling.chunkSize == 64) {
                CopyEmptyFinalState(unit);
            }
        }
        for (uint32_t slot = 0; slot < FWD_H_AIV_HEAD_SLOTS; ++slot) {
            for (uint32_t buf = 0; buf < TILE_BUFS; ++buf) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, buf));
            }
        }
        for (uint32_t slot = 0; slot < FWD_H_AIV_HEAD_SLOTS; ++slot) {
            for (uint32_t buf = 0; buf < TILE_BUFS; ++buf) {
                GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, buf));
                GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_V>(IoReadyEvent(slot, buf));
                GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, buf));
            }
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_S>(ScalarReadEvent(slot));
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::S_V>(ScalarWriteEvent(slot));
        }
    }

private:
    using PType = std::conditional_t<CompilePolicy::STATE_FP32, float, bfloat16_t>;
    // T16：dense 专用 TILE_ROWS=16（host tiling key 保证 dense 且每 AIV 单 head 链才选）。
    static constexpr uint32_t TILE_ROWS = CompilePolicy::DENSE_T16 ? 16 : 8;
    static constexpr uint32_t TILE_ELEMENTS = TILE_ROWS * FWD_H_V;
    static constexpr uint32_t LOCAL_SLOT_BYTES = 32 * 1024;
    static constexpr uint32_t LOCAL0_BASE = 0;
    static constexpr uint32_t LOCAL1_BASE = LOCAL_SLOT_BYTES;
    static constexpr uint32_t STATE0_BASE = 64 * 1024;
    static constexpr uint32_t STATE1_BASE = 96 * 1024;
    // STATE_FP32 常驻布局：两个 local slot 的 FP32 rolling state 各 64KB，占
    // [64K,192K)；该模板下 stateBf16_ 是死代码，不再初始化（BF16 路径布局不变）。
    static constexpr uint32_t FP32_STATE0_BASE = 64 * 1024;
    static constexpr uint32_t FP32_STATE1_BASE = 128 * 1024;
    // tile 双缓冲布局（每 slot 32K 内）：raw 双份 [0,8K)、cast [8K,12K)、calc
    // [12K,16K)、io/right 双份 [16K,24K)、gate/alpha/share [24K,28K)。
    static constexpr uint32_t RAW_BASE = 0;
    static constexpr uint32_t RAW_BUF_BYTES = 4 * 1024;
    static constexpr uint32_t CAST_BASE = 8 * 1024;
    static constexpr uint32_t CALC_BASE = 12 * 1024;
    static constexpr uint32_t IO_BASE = 16 * 1024;
    static constexpr uint32_t IO_BUF_ELEMS = TILE_ELEMENTS;
    static constexpr uint32_t RIGHT_BASE = 20 * 1024;
    static constexpr uint32_t RIGHT_BUF_ELEMS = TILE_ELEMENTS;
    static constexpr uint32_t GATE_RAW_BASE = 24 * 1024;
    static constexpr uint32_t GATE_FP32_BASE = 25 * 1024;
    static constexpr uint32_t ALPHA_BASE = 26 * 1024;
    static constexpr uint32_t SHARE_BASE = 27 * 1024;
    // T16 单 slot 大缓冲布局（slot1 与 FP32 state1 静态闲置）：raw 双份 8K/份、
    // io/right 双份 4K/份、calc 双份 8K/份（跨 tile RAW 保护）、cast 8K；
    // [64K,128K) 为本 head 的 FP32 state。
    static constexpr uint32_t T16_RAW_BASE = 0;
    static constexpr uint32_t T16_RAW_BUF_BYTES = 8 * 1024;
    static constexpr uint32_t T16_IO_BASE = 16 * 1024;
    static constexpr uint32_t T16_IO_BUF_BYTES = 4 * 1024;
    static constexpr uint32_t T16_RIGHT_BASE = 24 * 1024;
    static constexpr uint32_t T16_RIGHT_BUF_BYTES = 4 * 1024;
    static constexpr uint32_t T16_CAST_BASE = 32 * 1024;
    static constexpr uint32_t T16_CALC_BASE = 40 * 1024;
    static constexpr uint32_t T16_CALC_BYTES = 8 * 1024;
    // T16 尾部区 [56K,64K)：gate/gateFp32/alpha 各 1K、share 4K——不得与 calc
    // 双份 [40K,56K) 重叠（重叠会互相覆写）。
    static constexpr uint32_t T16_GATE_RAW_BASE = 56 * 1024;
    static constexpr uint32_t T16_GATE_FP32_BASE = 57 * 1024;
    static constexpr uint32_t T16_ALPHA_BASE = 58 * 1024;
    static constexpr uint32_t T16_SHARE_BASE = 59 * 1024;
    static constexpr uint32_t TILE_BUFS = 2;
    // N3：g(scalar)+FP32 的 S3 融合开关（三步压两步，Axpy dst=src·scalar+dst）。
    static constexpr bool G_FP32_AXPY =
        CompilePolicy::STATE_FP32 && (CompilePolicy::GATE_MODE == FwdHGateMode::SCALAR_G);

    __aicore__ inline uint32_t TileBuf(uint32_t row) const
    {
        return (row / TILE_ROWS) & 1U;
    }

    // calc tile 寻址：T16 双份（跨 tile RAW 保护）；T8 恒用 [0]（[1] 未初始化）。
    __aicore__ inline AscendC::LocalTensor<float> CalcBuf(uint32_t slot,
                                                          uint32_t buf) const
    {
        if constexpr (CompilePolicy::DENSE_T16) {
            return calc_[slot][buf];
        } else {
            return calc_[slot][0];
        }
    }

    // raw_ 双份 per-buf 元素步进：T16 8K/份、T8 4K/份。
    static constexpr uint32_t RAW_BUF_ELEMS =
        (CompilePolicy::DENSE_T16 ? T16_RAW_BUF_BYTES : RAW_BUF_BYTES) / sizeof(float);
    static constexpr uint32_t T16_RAW_ELEMS_P =
        (CompilePolicy::DENSE_T16 ? T16_RAW_BUF_BYTES : RAW_BUF_BYTES) / sizeof(PType);
    static constexpr uint32_t T16_RAW_ELEMS_B =
        (CompilePolicy::DENSE_T16 ? T16_RAW_BUF_BYTES : RAW_BUF_BYTES) / sizeof(bfloat16_t);

    __aicore__ inline uint32_t LocalBase(uint32_t slot) const
    {
        return slot == 0 ? LOCAL0_BASE : LOCAL1_BASE;
    }

    __aicore__ inline uint32_t TileRows(uint32_t rows) const
    {
        return rows < TILE_ROWS ? rows : TILE_ROWS;
    }

    __aicore__ inline void InitBuffers()
    {
        GetTPipePtr()->InitBuffer(ubBuf_, 192 * 1024);
        AscendC::LocalTensor<uint8_t> ub = ubBuf_.Get<uint8_t>();
        if constexpr (CompilePolicy::DENSE_T16) {
            // T16 单 slot 大缓冲：本 AIV 绑定的 head 恒落 localSlot 0。
            static_assert(T16_RAW_BASE == 0 && T16_IO_BASE == 16 * 1024 &&
                              T16_RIGHT_BASE == 24 * 1024 && T16_CAST_BASE == 32 * 1024 &&
                              T16_CALC_BASE == 40 * 1024 && T16_CALC_BYTES == 8 * 1024 &&
                              T16_GATE_RAW_BASE == 56 * 1024,
                          "T16 layout must stay within the 64K single-slot window");
            for (uint32_t slot = 0; slot < FWD_H_AIV_HEAD_SLOTS; ++slot) {
                const uint32_t base = LocalBase(slot);
                raw_[slot] = ub[base + T16_RAW_BASE].template ReinterpretCast<uint8_t>();
                cast_[slot] = ub[base + T16_CAST_BASE].template ReinterpretCast<float>();
                for (uint32_t buf = 0; buf < TILE_BUFS; ++buf) {
                    io_[slot][buf] =
                        ub[base + T16_IO_BASE + buf * T16_IO_BUF_BYTES]
                            .template ReinterpretCast<bfloat16_t>();
                    right_[slot][buf] =
                        ub[base + T16_RIGHT_BASE + buf * T16_RIGHT_BUF_BYTES]
                            .template ReinterpretCast<bfloat16_t>();
                    calc_[slot][buf] =
                        ub[base + T16_CALC_BASE + buf * T16_CALC_BYTES]
                            .template ReinterpretCast<float>();
                }
                gateRaw_[slot] = ub[base + T16_GATE_RAW_BASE].template ReinterpretCast<GateT>();
                gateFp32_[slot] = ub[base + T16_GATE_FP32_BASE].template ReinterpretCast<float>();
                alpha_[slot] = ub[base + T16_ALPHA_BASE].template ReinterpretCast<float>();
                share_[slot] = ub[base + T16_SHARE_BASE].template ReinterpretCast<uint8_t>();
            }
        } else {
            for (uint32_t slot = 0; slot < FWD_H_AIV_HEAD_SLOTS; ++slot) {
                const uint32_t base = LocalBase(slot);
                raw_[slot] = ub[base + RAW_BASE].template ReinterpretCast<uint8_t>();
                cast_[slot] = ub[base + CAST_BASE].template ReinterpretCast<float>();
                calc_[slot][0] = ub[base + CALC_BASE].template ReinterpretCast<float>();
                for (uint32_t buf = 0; buf < TILE_BUFS; ++buf) {
                    io_[slot][buf] = ub[base + IO_BASE + buf * IO_BUF_ELEMS * sizeof(bfloat16_t)]
                                         .template ReinterpretCast<bfloat16_t>();
                    right_[slot][buf] =
                        ub[base + RIGHT_BASE + buf * RIGHT_BUF_ELEMS * sizeof(bfloat16_t)]
                            .template ReinterpretCast<bfloat16_t>();
                }
                gateRaw_[slot] = ub[base + GATE_RAW_BASE].template ReinterpretCast<GateT>();
                gateFp32_[slot] = ub[base + GATE_FP32_BASE].template ReinterpretCast<float>();
                alpha_[slot] = ub[base + ALPHA_BASE].template ReinterpretCast<float>();
                share_[slot] = ub[base + SHARE_BASE].template ReinterpretCast<uint8_t>();
            }
        }
        if constexpr (CompilePolicy::STATE_FP32) {
            stateFp32_[0] = ub[FP32_STATE0_BASE].template ReinterpretCast<float>();
            stateFp32_[1] = ub[FP32_STATE1_BASE].template ReinterpretCast<float>();
        } else {
            stateBf16_[0] = ub[STATE0_BASE].template ReinterpretCast<bfloat16_t>();
            stateBf16_[1] = ub[STATE1_BASE].template ReinterpretCast<bfloat16_t>();
        }
    }

    __aicore__ inline uint64_t UOffset(const FwdHWorkUnit &unit, const FwdHChunkSpan &chunk,
                                       const FwdHHeadBinding &head, uint32_t row) const
    {
        return FwdHInputOffset(args_.tiling, unit.sequence.physicalBatch, head.hv,
                               chunk.tokenBegin + row, FWD_H_V);
    }

    __aicore__ inline uint64_t GateOffset(const FwdHWorkUnit &unit, const FwdHChunkSpan &chunk,
                                          const FwdHHeadBinding &head) const
    {
        const uint32_t dim = CompilePolicy::GATE_MODE == FwdHGateMode::SCALAR_G ? 1 : FWD_H_K;
        return FwdHInputOffset(args_.tiling, unit.sequence.physicalBatch, head.hv,
                               chunk.tokenBegin, dim);
    }

    __aicore__ inline uint64_t HOffset(const FwdHWorkUnit &unit, const FwdHChunkSpan &chunk,
                                       const FwdHHeadBinding &head) const
    {
        return FwdHHOffset(args_.tiling, unit.sequence, head.hv, chunk.globalChunk);
    }

    __aicore__ inline uint64_t ScratchByteOffset(int64_t base, uint32_t slot,
                                                  uint32_t slotBytes) const
    {
        return static_cast<uint64_t>(base) +
            (static_cast<uint64_t>(coreIdx_) * FWD_H_AIC_HEAD_SLOTS + slot) * slotBytes;
    }

    __aicore__ inline float ReadScalar(const AscendC::LocalTensor<float> &tensor,
                                       uint32_t index, uint32_t slot) const
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(ScalarReadEvent(slot));
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(ScalarReadEvent(slot));
        const float value = tensor.GetValue(index);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(ScalarWriteEvent(slot));
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(ScalarWriteEvent(slot));
        return value;
    }

    __aicore__ inline void PrepareScalarGate(uint32_t slot, uint32_t validTokens)
    {
        if constexpr (std::is_same<GateT, float>::value) {
            AscendC::Adds(gateFp32_[slot], gateRaw_[slot], 0.0f, validTokens);
        } else {
            AscendC::Cast(gateFp32_[slot], gateRaw_[slot], AscendC::RoundMode::CAST_NONE,
                          validTokens);
        }
        AscendC::PipeBarrier<PIPE_V>();
        const float last = ReadScalar(gateFp32_[slot], validTokens - 1, slot);
        AscendC::Duplicate(cast_[slot], last, validTokens);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(gateFp32_[slot], cast_[slot], gateFp32_[slot], validTokens);
        AscendC::Duplicate(alpha_[slot], last, 1);
        if constexpr (CompilePolicy::USE_EXP2) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(gateFp32_[slot], gateFp32_[slot], FWD_H_ARCH22_LN2, validTokens);
            AscendC::Muls(alpha_[slot], alpha_[slot], FWD_H_ARCH22_LN2, 1);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(gateFp32_[slot], gateFp32_[slot], validTokens);
        AscendC::Exp(alpha_[slot], alpha_[slot], 1);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PrepareKeyGate(uint32_t slot)
    {
        if constexpr (std::is_same<GateT, float>::value) {
            AscendC::Adds(gateFp32_[slot], gateRaw_[slot], 0.0f, FWD_H_K);
        } else {
            AscendC::Cast(gateFp32_[slot], gateRaw_[slot], AscendC::RoundMode::CAST_NONE,
                          FWD_H_K);
        }
        if constexpr (CompilePolicy::USE_EXP2) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(gateFp32_[slot], gateFp32_[slot], FWD_H_ARCH22_LN2, FWD_H_K);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax(cast_[slot], gateFp32_[slot], cast_[slot][FWD_H_K], FWD_H_K);
        keyGateSplit_[slot] = ReadScalar(cast_[slot], 0, slot) > 80.0f;
        if (keyGateSplit_[slot]) {
            AscendC::Mins(gateFp32_[slot], gateFp32_[slot], 320.0f, FWD_H_K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(gateFp32_[slot], gateFp32_[slot], -320.0f, FWD_H_K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(gateFp32_[slot], gateFp32_[slot], 0.25f, FWD_H_K);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Exp(gateFp32_[slot], gateFp32_[slot], FWD_H_K);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyEmptyFinalState(const FwdHWorkUnit &unit)
    {
        if constexpr (!CompilePolicy::STORE_FINAL) return;
        using namespace AscendC;
        // Empty state is an exact byte copy, independent of state layout.
        // Reuse the existing owner/IO events without starting a Cube round.
        constexpr uint32_t elementBytes=CompilePolicy::STATE_FP32?4:2;
        constexpr uint32_t blockBytes=256;
        constexpr uint32_t stateBytes=FWD_H_K*FWD_H_V*elementBytes;
        const uint32_t pairs=FwdHMode2PairCount(unit.headRound.activeHeadCount);
        for(uint32_t pair=0;pair<pairs;++pair) {
            if(!FwdHMode2PairHasHead(unit.headRound.activeHeadCount,pair,aiv_))continue;
            const auto &head=unit.headRound.heads[pair*2+aiv_];
            const uint32_t slot=head.localSlot;
            const uint64_t base=FwdHStateOffset<STATE_V_FIRST>(args_.tiling,
                unit.sequence.sequence,head.hv,0,0)*elementBytes;
            GlobalTensor<uint8_t> initial,finalState;
            if(args_.tiling.useInitialState)
                initial.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args_.initialState)+base);
            finalState.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args_.finalState)+base);
            auto bytes=io_[slot][0].template ReinterpretCast<uint8_t>();
            for(uint32_t offset=0;offset<stateBytes;offset+=blockBytes) {
                WaitFlag<HardEvent::MTE3_MTE2>(IoFreeEvent(slot,0));
                if(args_.tiling.useInitialState)DataCopy(bytes,initial[offset],blockBytes);
                SetFlag<HardEvent::MTE2_V>(IoReadyEvent(slot,0));
                WaitFlag<HardEvent::MTE2_V>(IoReadyEvent(slot,0));
                if(!args_.tiling.useInitialState)
                    Duplicate(bytes.template ReinterpretCast<float>(),0.0F,blockBytes/4);
                SetFlag<HardEvent::V_MTE3>(IoDoneEvent(slot,0));
                WaitFlag<HardEvent::V_MTE3>(IoDoneEvent(slot,0));
                DataCopy(finalState[offset],bytes,blockBytes);
                SetFlag<HardEvent::MTE3_MTE2>(IoFreeEvent(slot,0));
            }
            // Leave exactly one free credit for the ordinary next work/drain.
            WaitFlag<HardEvent::MTE3_MTE2>(IoFreeEvent(slot,0));
            SetFlag<HardEvent::MTE3_MTE2>(IoFreeEvent(slot,0));
        }
    }

    __aicore__ inline void RunSMinusOne(const FwdHWorkUnit &unit)
    {
        // S-1：StateT=FP32 且存在 initial_state 时，逐 tile 执行 H0=cast_BF16(R0)，
        // GM 物理顺序原生遵循 state_v_first，不依赖外部转置。
        if constexpr (!CompilePolicy::STATE_FP32) {
            return;
        }
        if (args_.tiling.useInitialState == 0) {
            return;
        }
        AscendC::GlobalTensor<float> initial;
        AscendC::GlobalTensor<bfloat16_t> h;
        initial.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.initialState));
        h.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args_.h));
        const uint32_t pairCount = FwdHMode2PairCount(unit.headRound.activeHeadCount);
        for (uint32_t pairSlot = 0; pairSlot < pairCount; ++pairSlot) {
            if (FwdHMode2PairHasHead(unit.headRound.activeHeadCount, pairSlot, aiv_)) {
                const FwdHHeadBinding &head = unit.headRound.heads[pairSlot * 2U + aiv_];
                const uint32_t slot = head.localSlot;
                const uint64_t stateBase = FwdHStateOffset<STATE_V_FIRST>(
                    args_.tiling, unit.sequence.sequence, head.hv, 0, 0);
                const FwdHChunkSpan first = FwdHBuildChunk(unit.sequence, 0);
                for (uint32_t row = 0; row < FWD_H_K; row += TILE_ROWS) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, 0));
                    // FP32 state 常驻：initial_state 直接读入常驻区，S3 全程不再经 GM。
                    AscendC::DataCopy(stateFp32_[slot][row * FWD_H_V],
                                      initial[stateBase + row * FWD_H_V], TILE_ELEMENTS);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(IoReadyEvent(slot, 0));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(IoReadyEvent(slot, 0));
                    AscendC::Cast(io_[slot][0], stateFp32_[slot][row * FWD_H_V],
                                  AscendC::RoundMode::CAST_RINT, TILE_ELEMENTS);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, 0));
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, 0));
                    AscendC::DataCopy(h[HOffset(unit, first, head) + row * FWD_H_V],
                                      io_[slot][0], TILE_ELEMENTS);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, 0));
                }
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(
                FwdHAivLocalFlag(FWD_H_H_READY_FLAG, pairSlot));
        }
    }

    template <bool HAS_P>
    __aicore__ inline void PrefetchStage1Head(const FwdHWorkUnit &unit,
                                              const FwdHChunkSpan &chunk,
                                              const FwdHHeadBinding &head)
    {
        const uint32_t slot = head.localSlot;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, 0));
        AscendC::GlobalTensor<bfloat16_t> u;
        u.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args_.u));
        const uint32_t firstRows = TileRows(chunk.validTokens);
        AscendC::DataCopy(io_[slot][0], u[UOffset(unit, chunk, head, 0)], firstRows * FWD_H_V);
        if constexpr (HAS_P) {
            const uint64_t pByteOffset = ScratchByteOffset(args_.tiling.vWorkspaceOffset,
                                                           head.roundHead,
                                                           FWD_H_TOKEN_MATRIX_FP32_BYTES);
            AscendC::GlobalTensor<PType> p;
            p.SetGlobalBuffer(reinterpret_cast<__gm__ PType *>(args_.workspace + pByteOffset));
            AscendC::LocalTensor<PType> rawP =
                raw_[slot].template ReinterpretCast<PType>();
            AscendC::DataCopy(rawP, p, firstRows * FWD_H_V);
        }
        if constexpr (CompilePolicy::GATE_MODE == FwdHGateMode::SCALAR_G) {
            if (CompilePolicy::STORE_FINAL || !chunk.last) {
                AscendC::GlobalTensor<GateT> gate;
                gate.SetGlobalBuffer(reinterpret_cast<__gm__ GateT *>(args_.g));
                AscendC::DataCopyPadExtParams<GateT> pad{false, 0, 0, 0};
                const uint32_t gateBytes = static_cast<uint32_t>(chunk.validTokens * sizeof(GateT));
                AscendC::DataCopyExtParams copy{1, gateBytes, 0, 0, 0};
                AscendC::DataCopyPad(gateRaw_[slot], gate[GateOffset(unit, chunk, head)], copy, pad);
            }
        }
        if (chunk.first && !CompilePolicy::STATE_FP32 && args_.tiling.useInitialState != 0) {
            AscendC::GlobalTensor<bfloat16_t> initial;
            initial.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args_.initialState));
            const uint64_t offset = FwdHStateOffset<STATE_V_FIRST>(
                args_.tiling, unit.sequence.sequence, head.hv, 0, 0);
            AscendC::DataCopy(stateBf16_[slot], initial[offset], FWD_H_K * FWD_H_V);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(IoReadyEvent(slot, 0));
    }

    template <bool HAS_P>
    __aicore__ inline void LoadStage1Tile(const FwdHWorkUnit &unit,
                                          const FwdHChunkSpan &chunk,
                                          const FwdHHeadBinding &head,
                                          uint32_t row)
    {
        const uint32_t slot = head.localSlot;
        const uint32_t rows = TileRows(chunk.validTokens - row);
        const uint32_t buf = TileBuf(row);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, buf));
        AscendC::GlobalTensor<bfloat16_t> u;
        u.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args_.u));
        AscendC::DataCopy(io_[slot][buf], u[UOffset(unit, chunk, head, row)], rows * FWD_H_V);
        if constexpr (HAS_P) {
            const uint64_t pByteOffset = ScratchByteOffset(args_.tiling.vWorkspaceOffset,
                                                           head.roundHead,
                                                           FWD_H_TOKEN_MATRIX_FP32_BYTES);
            AscendC::GlobalTensor<PType> p;
            p.SetGlobalBuffer(reinterpret_cast<__gm__ PType *>(args_.workspace + pByteOffset));
            AscendC::LocalTensor<PType> rawP =
                raw_[slot].template ReinterpretCast<PType>();
            AscendC::DataCopy(rawP[buf * (T16_RAW_ELEMS_P)],
                              p[row * FWD_H_V], rows * FWD_H_V);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(IoReadyEvent(slot, buf));
    }

    // tile 0 的 IoReady wait 与 gate 预处理（读 MTE2 装载的 gateRaw_，须在 wait
    // 之后）一并内联进 Compute；wait 总数与 set/wait 配对不变。
    template <bool HAS_P, bool WRITE_RIGHT>
    __aicore__ inline void ComputeStage1Tile(const FwdHWorkUnit &unit,
                                             const FwdHChunkSpan &chunk,
                                             const FwdHHeadBinding &head,
                                             uint32_t row)
    {
        const uint32_t slot = head.localSlot;
        const uint32_t rows = TileRows(chunk.validTokens - row);
        const uint32_t elements = rows * FWD_H_V;
        const uint32_t buf = TileBuf(row);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(IoReadyEvent(slot, buf));
        if (row == 0) {
            if constexpr (WRITE_RIGHT && CompilePolicy::GATE_MODE == FwdHGateMode::SCALAR_G) {
                PrepareScalarGate(slot, chunk.validTokens);
            }
        }
        AscendC::Cast(CalcBuf(slot, buf), io_[slot][buf], AscendC::RoundMode::CAST_NONE, elements);
        AscendC::PipeBarrier<PIPE_V>();

        if constexpr (HAS_P) {
            if constexpr (std::is_same<PType, float>::value) {
                AscendC::LocalTensor<float> rawF =
                    raw_[slot].template ReinterpretCast<float>();
                AscendC::Sub(CalcBuf(slot, buf), CalcBuf(slot, buf),
                             rawF[buf * RAW_BUF_ELEMS],
                             elements);
            } else {
                AscendC::LocalTensor<bfloat16_t> rawB =
                    raw_[slot].template ReinterpretCast<bfloat16_t>();
                AscendC::Cast(cast_[slot], rawB[buf * (T16_RAW_ELEMS_B)],
                              AscendC::RoundMode::CAST_NONE, elements);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Sub(CalcBuf(slot, buf), CalcBuf(slot, buf), cast_[slot], elements);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(io_[slot][buf], CalcBuf(slot, buf), AscendC::RoundMode::CAST_RINT, elements);
        if constexpr (WRITE_RIGHT) {
            if constexpr (CompilePolicy::GATE_MODE == FwdHGateMode::SCALAR_G) {
                uint32_t dstShape[2] = {rows, FWD_H_V};
                uint32_t srcShape[2] = {rows, 1};
                // Broadcast 的 gate 广播临时须随 tile buf 走：双缓冲下 tile t 的
                // MTE2 与 compute(t-1) 并行，固定写 buf0 会覆盖在途数据。
                AscendC::Broadcast<float, 2, 1>(
                    raw_[slot].template ReinterpretCast<float>()[buf * RAW_BUF_ELEMS],
                    gateFp32_[slot][row], dstShape, srcShape, share_[slot]);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(CalcBuf(slot, buf), CalcBuf(slot, buf),
                             raw_[slot].template ReinterpretCast<float>()[buf * RAW_BUF_ELEMS],
                             elements);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Cast(right_[slot][buf], CalcBuf(slot, buf),
                              AscendC::RoundMode::CAST_RINT, elements);
            }
        }

        AscendC::GlobalTensor<bfloat16_t> vNew;
        vNew.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args_.vNew));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, buf));
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, buf));
        AscendC::DataCopy(vNew[UOffset(unit, chunk, head, row)], io_[slot][buf], elements);
        if constexpr (WRITE_RIGHT) {
            const uint64_t rightOffset = args_.tiling.vUpdateWorkspaceOffset / sizeof(bfloat16_t) +
                FwdHCoreSlotOffset(coreIdx_, head.roundHead, FWD_H_CHUNK * FWD_H_V) +
                row * FWD_H_V;
            AscendC::GlobalTensor<bfloat16_t> rightGm;
            rightGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args_.workspace));
            if constexpr (CompilePolicy::GATE_MODE == FwdHGateMode::SCALAR_G) {
                AscendC::DataCopy(rightGm[rightOffset], right_[slot][buf], elements);
            } else {
                AscendC::DataCopy(rightGm[rightOffset], io_[slot][buf], elements);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, buf));
    }

    template <bool HAS_P, bool WRITE_RIGHT>
    __aicore__ inline void ConsumeStage1Head(const FwdHWorkUnit &unit,
                                             const FwdHChunkSpan &chunk,
                                             const FwdHHeadBinding &head)
    {
        // Stage1：V_new=cast_BF16(fp32(U)-fp32(P))；g-only 同时生成
        // V_new_g=cast_BF16(E(g_last-g_i)*V_new_fp32)，gk-only 的 right 即 V_new。
        const uint32_t slot = head.localSlot;
        // stateBf16_ 零化在 tile 0 进 Compute 前发射（与 io_/gateRaw_ 区域不相交）。
        if (chunk.first && args_.tiling.useInitialState == 0) {
            if constexpr (!CompilePolicy::STATE_FP32) {
                AscendC::Duplicate(stateBf16_[slot], static_cast<bfloat16_t>(0), FWD_H_K * FWD_H_V);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        ComputeStage1Tile<HAS_P, WRITE_RIGHT>(unit, chunk, head, 0);
        for (uint32_t row = TILE_ROWS; row < chunk.validTokens; row += TILE_ROWS) {
            LoadStage1Tile<HAS_P>(unit, chunk, head, row);
            ComputeStage1Tile<HAS_P, WRITE_RIGHT>(unit, chunk, head, row);
        }
        if (chunk.first && (!CompilePolicy::STATE_FP32 || args_.tiling.useInitialState == 0)) {
            AscendC::GlobalTensor<bfloat16_t> h;
            h.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args_.h));
            if constexpr (!CompilePolicy::STATE_FP32) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, 0));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, 0));
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, 0));
                AscendC::DataCopy(h[HOffset(unit, chunk, head)], stateBf16_[slot], FWD_H_K * FWD_H_V);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, 0));
            } else {
                // STATE_FP32：stateBf16_ 区已被常驻 state 占用，H0=0 的 h 输出经
                // raw_（S1 结束后空闲）作零值中转；禁止经 io_/calc_（末 tile 的
                // v_new MTE3 仍在途，V 写会与其竞态）。
                for (uint32_t row = 0; row < FWD_H_K; row += TILE_ROWS) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, 0));
                    AscendC::LocalTensor<bfloat16_t> zeroTile =
                        raw_[slot].template ReinterpretCast<bfloat16_t>();
                    AscendC::Duplicate(zeroTile, static_cast<bfloat16_t>(0), TILE_ELEMENTS);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, 0));
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, 0));
                    AscendC::DataCopy(h[HOffset(unit, chunk, head) + row * FWD_H_V],
                                      zeroTile, TILE_ELEMENTS);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, 0));
                }
            }
        }
    }

    __aicore__ inline void RunStage1(const FwdHWorkUnit &unit, const FwdHChunkSpan &chunk)
    {
        // Stage1：V_new=cast_BF16(fp32(U)-fp32(P))；g-only 同时生成
        // V_new_g=cast_BF16(E(g_last-g_i)*V_new_fp32)，gk-only 的右矩阵就是 V_new。
        const bool hasP = !(chunk.first && args_.tiling.useInitialState == 0);
        const bool writeRight = CompilePolicy::STORE_FINAL || !chunk.last;
        const uint32_t pairCount = FwdHMode2PairCount(unit.headRound.activeHeadCount);
        for (uint32_t pairSlot = 0; pairSlot < pairCount; ++pairSlot) {
            if (hasP && pairSlot > 0) {
                // A2/A3 的跨核 wait 会阻塞全部流水；先消费已 ready 的 ping，不能让它
                // 等待下一个 pair 的 P_READY。无 P 时保留 pong MTE2 与 ping VEC 的重叠。
                CompleteStage1Pair(unit, chunk, pairSlot - 1U, hasP, writeRight);
            }
            if (hasP) {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(
                    FwdHAivLocalFlag(FWD_H_P_READY_FLAG, pairSlot));
            }
            if (FwdHMode2PairHasHead(unit.headRound.activeHeadCount, pairSlot, aiv_)) {
                const FwdHHeadBinding &head = unit.headRound.heads[pairSlot * 2U + aiv_];
                if (hasP) {
                    PrefetchStage1Head<true>(unit, chunk, head);
                } else {
                    PrefetchStage1Head<false>(unit, chunk, head);
                }
            }
            if (!hasP && pairSlot > 0) {
                CompleteStage1Pair(unit, chunk, pairSlot - 1U, hasP, writeRight);
            }
        }
        if (pairCount > 0) {
            CompleteStage1Pair(unit, chunk, pairCount - 1U, hasP, writeRight);
        }
    }

    __aicore__ inline void CompleteStage1Pair(const FwdHWorkUnit &unit,
                                              const FwdHChunkSpan &chunk,
                                              uint32_t pairSlot, bool hasP,
                                              bool writeRight)
    {
        if (FwdHMode2PairHasHead(unit.headRound.activeHeadCount, pairSlot, aiv_)) {
            const FwdHHeadBinding &head = unit.headRound.heads[pairSlot * 2U + aiv_];
            DispatchStage1(unit, chunk, head, hasP, writeRight);
        }
        if (hasP) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_V>(
                FwdHAivLocalFlag(FWD_H_P_FREE_FLAG, pairSlot));
        }
        if (writeRight) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(
                FwdHAivLocalFlag(FWD_H_RIGHT_READY_FLAG, pairSlot));
        }
    }

    __aicore__ inline void DispatchStage1(const FwdHWorkUnit &unit, const FwdHChunkSpan &chunk,
                                          const FwdHHeadBinding &head, bool hasP, bool writeRight)
    {
        if (hasP) {
            writeRight ? ConsumeStage1Head<true, true>(unit, chunk, head)
                       : ConsumeStage1Head<true, false>(unit, chunk, head);
        } else {
            writeRight ? ConsumeStage1Head<false, true>(unit, chunk, head)
                       : ConsumeStage1Head<false, false>(unit, chunk, head);
        }
    }

    __aicore__ inline void PrefetchStage3Head(const FwdHWorkUnit &unit,
                                              const FwdHChunkSpan &chunk,
                                              const FwdHHeadBinding &head)
    {
        const uint32_t slot = head.localSlot;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, 0));
        const uint64_t dByteOffset = ScratchByteOffset(args_.tiling.hWorkspaceOffset,
                                                       head.roundHead,
                                                       FWD_H_STATE_FP32_BYTES);
        AscendC::GlobalTensor<float> d;
        d.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace + dByteOffset));
        AscendC::DataCopy(raw_[slot].template ReinterpretCast<float>(), d, TILE_ELEMENTS);
        // STATE_FP32 的 rolling state 常驻 UB，不再从 GM（initial/kDecayWorkspace）读取。
        if constexpr (CompilePolicy::GATE_MODE == FwdHGateMode::KEY_GK) {
            AscendC::GlobalTensor<GateT> gk;
            gk.SetGlobalBuffer(reinterpret_cast<__gm__ GateT *>(args_.gk));
            const uint64_t offset = GateOffset(unit, chunk, head) +
                static_cast<uint64_t>(chunk.validTokens - 1) * FWD_H_K;
            AscendC::DataCopy(gateRaw_[slot], gk[offset], FWD_H_K);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(IoReadyEvent(slot, 0));
    }

    __aicore__ inline void LoadStage3Tile(const FwdHWorkUnit &unit,
                                          const FwdHChunkSpan &chunk,
                                          const FwdHHeadBinding &head,
                                          uint32_t row)
    {
        const uint32_t slot = head.localSlot;
        const uint32_t buf = TileBuf(row);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, buf));
        const uint64_t dByteOffset = ScratchByteOffset(args_.tiling.hWorkspaceOffset,
                                                       head.roundHead,
                                                       FWD_H_STATE_FP32_BYTES);
        AscendC::GlobalTensor<float> d;
        d.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace + dByteOffset));
        AscendC::LocalTensor<float> rawF = raw_[slot].template ReinterpretCast<float>();
        AscendC::DataCopy(rawF[buf * RAW_BUF_ELEMS],
                          d[row * FWD_H_V], TILE_ELEMENTS);
        // STATE_FP32 的 rolling state 常驻 UB，不再从 GM（kDecayWorkspace）读取。
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(IoReadyEvent(slot, buf));
    }

    // 同 S1：WAIT_READY 维收掉（4→2 实例），tile 0 的 IoReady wait 与 KEY_GK 的
    // gate 预处理（读 MTE2 装载的 gk 尾行）内联进 Compute。
    template <bool WRITE_H>
    __aicore__ inline void ComputeStage3Tile(const FwdHWorkUnit &unit,
                                             const FwdHChunkSpan &chunk,
                                             const FwdHHeadBinding &head,
                                             uint32_t row, float alphaValue)
    {
        const uint32_t slot = head.localSlot;
        const uint32_t buf = TileBuf(row);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(IoReadyEvent(slot, buf));
        if (row == 0) {
            if constexpr (CompilePolicy::GATE_MODE == FwdHGateMode::KEY_GK) {
                PrepareKeyGate(slot);
            }
        }
        if constexpr (G_FP32_AXPY) {
            // N3 融合路径：calc 先装 D（raw_ 已由 Load/Prefetch 经 IoReadyEvent 就绪），
            // Axpy 原地并入 state·α，替代旧三步两屏障（省一次向量算子+一次屏障）。
            AscendC::LocalTensor<float> rawF = raw_[slot].template ReinterpretCast<float>();
            AscendC::Adds(CalcBuf(slot, buf), rawF[buf * RAW_BUF_ELEMS],
                          0.0f, TILE_ELEMENTS);
            AscendC::PipeBarrier<PIPE_V>();
            if (!(chunk.first && args_.tiling.useInitialState == 0)) {
                // rolling state 跨 tile RAW 同旧路径由 V pipe FIFO 保序；首 chunk 无
                // 初态时 state 分量为 0，Axpy 跳过（calc=D 即终值）。
                AscendC::Axpy(CalcBuf(slot, buf), stateFp32_[slot][row * FWD_H_V],
                              alphaValue, TILE_ELEMENTS);
            }
        }
        if constexpr (!G_FP32_AXPY && CompilePolicy::STATE_FP32) {
            if (chunk.first && args_.tiling.useInitialState == 0) {
                AscendC::Duplicate(CalcBuf(slot, buf), 0.0f, TILE_ELEMENTS);
            } else {
                // rolling state 常驻 UB：V pipe 内同序拷贝（RAW 于上一 tile 写回，
                // 由同 pipe FIFO 保序），不再经 GM kDecayWorkspace。
                AscendC::Adds(CalcBuf(slot, buf), stateFp32_[slot][row * FWD_H_V], 0.0f,
                              TILE_ELEMENTS);
            }
        }
        if constexpr (!CompilePolicy::STATE_FP32) {
            AscendC::Cast(CalcBuf(slot, buf), stateBf16_[slot][row * FWD_H_V],
                          AscendC::RoundMode::CAST_NONE, TILE_ELEMENTS);
        }
        AscendC::PipeBarrier<PIPE_V>();

        if constexpr (!G_FP32_AXPY) {
            if constexpr (CompilePolicy::GATE_MODE == FwdHGateMode::SCALAR_G) {
                AscendC::Muls(CalcBuf(slot, buf), CalcBuf(slot, buf), alphaValue, TILE_ELEMENTS);
            } else if constexpr (STATE_V_FIRST) {
                for (uint32_t localRow = 0; localRow < TILE_ROWS; ++localRow) {
                    AscendC::Mul(CalcBuf(slot, buf)[localRow * FWD_H_V],
                                 CalcBuf(slot, buf)[localRow * FWD_H_V], gateFp32_[slot], FWD_H_V);
                }
                if (keyGateSplit_[slot]) {
                    for (uint32_t rep = 1; rep < 4; ++rep) {
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t localRow = 0; localRow < TILE_ROWS; ++localRow) {
                            AscendC::Mul(CalcBuf(slot, buf)[localRow * FWD_H_V],
                                         CalcBuf(slot, buf)[localRow * FWD_H_V],
                                         gateFp32_[slot], FWD_H_V);
                        }
                    }
                }
            } else {
                uint32_t dstShape[2] = {TILE_ROWS, FWD_H_V};
                uint32_t srcShape[2] = {TILE_ROWS, 1};
                AscendC::Broadcast<float, 2, 1>(cast_[slot], gateFp32_[slot][row],
                                                dstShape, srcShape, share_[slot]);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(CalcBuf(slot, buf), CalcBuf(slot, buf), cast_[slot], TILE_ELEMENTS);
                if (keyGateSplit_[slot]) {
                    for (uint32_t rep = 1; rep < 4; ++rep) {
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(CalcBuf(slot, buf), CalcBuf(slot, buf),
                                     cast_[slot], TILE_ELEMENTS);
                    }
                }
            }
            AscendC::PipeBarrier<PIPE_V>();

            {
                AscendC::LocalTensor<float> rawF = raw_[slot].template ReinterpretCast<float>();
                AscendC::Add(CalcBuf(slot, buf), CalcBuf(slot, buf),
                             rawF[buf * RAW_BUF_ELEMS], TILE_ELEMENTS);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        if constexpr (CompilePolicy::STATE_FP32) {
            // 结果写回常驻区（V pipe 写）；final_state 输出改走小缓冲 tile 循环，
            // 不再占用 MTE3 窗口（S3 尾部只剩 H 的写出）。末 tile 写回后 V pipe FIFO
            // 保证后续（同 head 下一 chunk S3、跨 head 的 S-1 种子）读到最终值，
            // 不再需要 MTE3_GM→MTE2 的跨 pipe 往返同步。
            AscendC::Adds(stateFp32_[slot][row * FWD_H_V], CalcBuf(slot, buf), 0.0f,
                          TILE_ELEMENTS);
            if constexpr (!WRITE_H) {
                if constexpr (CompilePolicy::STORE_FINAL) {
                    // calc_ 不得直接作 MTE3 源：双缓冲下 V 写 calc_(t+1) 与 MTE3 读
                    // calc_(t) 失去排序，须经 raw_[buf] 中转（D 已被本 tile 消费完）。
                    AscendC::LocalTensor<float> rawF = raw_[slot].template ReinterpretCast<float>();
                    AscendC::Adds(rawF[buf * RAW_BUF_ELEMS],
                                  CalcBuf(slot, buf), 0.0f, TILE_ELEMENTS);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, buf));
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, buf));
                    AscendC::GlobalTensor<float> finalState;
                    finalState.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.finalState));
                    const uint64_t finalOffset = FwdHStateOffset<STATE_V_FIRST>(
                        args_.tiling, unit.sequence.sequence, head.hv, 0, 0) + row * FWD_H_V;
                    AscendC::DataCopy(finalState[finalOffset],
                                      rawF[buf * RAW_BUF_ELEMS],
                                      TILE_ELEMENTS);
                }
            }
        } else {
            AscendC::Cast(stateBf16_[slot][row * FWD_H_V], CalcBuf(slot, buf),
                          AscendC::RoundMode::CAST_RINT, TILE_ELEMENTS);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (!WRITE_H) {
                // Terminal BF16 state has no per-tile MTE3 copy. Bridge V to MTE3 before
                // releasing the slot so the next MTE2 cannot overwrite raw_ early.
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, buf));
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, buf));
            }
        }
        if constexpr (WRITE_H) {
            AscendC::Cast(io_[slot][buf], CalcBuf(slot, buf), AscendC::RoundMode::CAST_RINT,
                          TILE_ELEMENTS);
            AscendC::GlobalTensor<bfloat16_t> h;
            h.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args_.h));
            const FwdHChunkSpan next = FwdHBuildChunk(unit.sequence, chunk.chunk + 1);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, buf));
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, buf));
            AscendC::DataCopy(h[HOffset(unit, next, head) + row * FWD_H_V], io_[slot][buf], TILE_ELEMENTS);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, buf));
    }

    template <bool WRITE_H>
    __aicore__ inline void ConsumeStage3Head(const FwdHWorkUnit &unit,
                                             const FwdHChunkSpan &chunk,
                                             const FwdHHeadBinding &head)
    {
        // Stage3：g-only 为 R_next=E(g_last)R+D；gk-only 为
        // R_next[k,v]=E(gk_last[k])R[k,v]+D[k,v]，所有算术均为 FP32。
        const uint32_t slot = head.localSlot;
        // tile 0 的 IoReady wait 已内联 ComputeStage3Tile（其后的 KEY_GK gate 预处理
        // 读 MTE2 装载的 gk 尾行，依赖该 wait）——此处不再预 wait（消费型事件，
        // 双 wait 死锁）。alpha 是 chunk·head 常量（Stage1 的 PrepareScalarGate 经
        // V pipe 写入，V_S/S_V 自同步）：整个 head 的 16 个 tile 只需一次标量读。
        float alphaValue = 0.0f;
        if constexpr (CompilePolicy::GATE_MODE == FwdHGateMode::SCALAR_G) {
            alphaValue = ReadScalar(alpha_[slot], 0, slot);
        }
        ComputeStage3Tile<WRITE_H>(unit, chunk, head, 0, alphaValue);
        for (uint32_t row = TILE_ROWS; row < FWD_H_K; row += TILE_ROWS) {
            LoadStage3Tile(unit, chunk, head, row);
            ComputeStage3Tile<WRITE_H>(unit, chunk, head, row, alphaValue);
        }
        if constexpr (!WRITE_H) {
            if constexpr (CompilePolicy::STORE_FINAL) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, 0));
                const uint64_t finalOffset = FwdHStateOffset<STATE_V_FIRST>(
                    args_.tiling, unit.sequence.sequence, head.hv, 0, 0);
                if constexpr (!CompilePolicy::STATE_FP32) {
                    AscendC::GlobalTensor<bfloat16_t> finalState;
                    finalState.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args_.finalState));
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, 0));
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(IoDoneEvent(slot, 0));
                    AscendC::DataCopy(finalState[finalOffset], stateBf16_[slot], FWD_H_K * FWD_H_V);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, 0));
            }
        }
    }

    __aicore__ inline void CompleteStage3Pair(const FwdHWorkUnit &unit,
                                              const FwdHChunkSpan &chunk,
                                              uint32_t pairSlot, bool writeH)
    {
        if (FwdHMode2PairHasHead(unit.headRound.activeHeadCount, pairSlot, aiv_)) {
            const FwdHHeadBinding &head = unit.headRound.heads[pairSlot * 2U + aiv_];
            writeH ? ConsumeStage3Head<true>(unit, chunk, head)
                   : ConsumeStage3Head<false>(unit, chunk, head);
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_V>(
            FwdHAivLocalFlag(FWD_H_D_FREE_FLAG, pairSlot));
        if (writeH) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(
                FwdHAivLocalFlag(FWD_H_H_READY_FLAG, pairSlot));
        }
    }

    __aicore__ inline void RunStage3(const FwdHWorkUnit &unit, const FwdHChunkSpan &chunk)
    {
        // Stage3：g-only 为 R_next=E(g_last)R+D；gk-only 为
        // R_next[k,v]=E(gk_last[k])R[k,v]+D[k,v]，并按需生成下一 H 或 final_state。
        const bool writeH = !chunk.last;
        const uint32_t pairCount = FwdHMode2PairCount(unit.headRound.activeHeadCount);
        for (uint32_t pairSlot = 0; pairSlot < pairCount; ++pairSlot) {
            if (pairSlot > 0) {
                // 先消费已完成 MTE2 的 ping，再等待下一 pair 的 D_READY。
                CompleteStage3Pair(unit, chunk, pairSlot - 1U, writeH);
            }
            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(
                FwdHAivLocalFlag(FWD_H_D_READY_FLAG, pairSlot));
            if (FwdHMode2PairHasHead(unit.headRound.activeHeadCount, pairSlot, aiv_)) {
                const FwdHHeadBinding &head = unit.headRound.heads[pairSlot * 2U + aiv_];
                PrefetchStage3Head(unit, chunk, head);
            }
        }
        if (pairCount > 0) {
            CompleteStage3Pair(unit, chunk, pairCount - 1U, writeH);
        }
    }

    __aicore__ inline void ProcessWorkUnit(const FwdHWorkUnit &unit, bool hasNextWorkUnit)
    {
        const bool hasCubeWork = args_.tiling.useInitialState || CompilePolicy::STORE_FINAL ||
            args_.tiling.seqlen > static_cast<int64_t>(FWD_H_CHUNK);
        const uint32_t localHeads = FwdHAivHeadCount(unit.headRound.activeHeadCount, aiv_);
        const uint32_t pairCount = FwdHMode2PairCount(unit.headRound.activeHeadCount);
        if (args_.tiling.useInitialState == 0 && unit.sequence.chunkCount > 1) {
            // 首 chunk 没有 Stage0/P 消费链。为第二个 chunk 的 Stage0 提供一次 P scratch
            // 初始 free credit；后续 chunk 的 credit 都由前一 chunk 的 Stage1 产生。
            for (uint32_t pairSlot = 0; pairSlot < pairCount; ++pairSlot) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_V>(
                    FwdHAivLocalFlag(FWD_H_P_FREE_FLAG, pairSlot));
            }
        }
        RunSMinusOne(unit);
        for (uint32_t chunkId = 0; chunkId < unit.sequence.chunkCount; ++chunkId) {
            const FwdHChunkSpan chunk = FwdHBuildChunk(unit.sequence, chunkId);
            if (chunkId > 0) {
                for (uint32_t pairSlot = 0; pairSlot < pairCount; ++pairSlot) {
                    AscendC::CrossCoreWaitFlag<0x2, PIPE_V>(
                        FwdHAivLocalFlag(FWD_H_RIGHT_FREE_FLAG, pairSlot));
                }
            }
            RunStage1(unit, chunk);
            if (CompilePolicy::STORE_FINAL || !chunk.last) {
                RunStage3(unit, chunk);
            }
        }
        if constexpr (CompilePolicy::STORE_FINAL) {
            for (uint32_t pairSlot = 0; pairSlot < pairCount; ++pairSlot) {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_V>(
                    FwdHAivLocalFlag(FWD_H_RIGHT_FREE_FLAG, pairSlot));
            }
        }
        // 跨 head_round 前把本轮所有 VEC->MTE3 写回收口，避免与下一轮 AIC 预取交叠。
        for (uint32_t slot = 0; slot < localHeads; ++slot) {
            for (uint32_t buf = 0; buf < TILE_BUFS; ++buf) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, buf));
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(IoFreeEvent(slot, buf));
            }
        }
        if (hasCubeWork && hasNextWorkUnit) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FwdHAivLocalFlag(FWD_H_ROUND_DONE_FLAG, 0));
            AscendC::CrossCoreWaitFlag<0x2, PIPE_V>(FwdHAivLocalFlag(FWD_H_ROUND_ACK_FLAG, 0));
        }
    }

    FwdHKernelArgs args_{};
    uint32_t coreIdx_ = 0;
    uint32_t coreNum_ = 1;
    uint32_t aiv_ = 0;
    AscendC::TEventID ioFreeEvent_[FWD_H_AIV_HEAD_SLOTS][TILE_BUFS]{};
    AscendC::TEventID ioReadyEvent_[FWD_H_AIV_HEAD_SLOTS][TILE_BUFS]{};
    AscendC::TEventID ioDoneEvent_[FWD_H_AIV_HEAD_SLOTS][TILE_BUFS]{};
    AscendC::TEventID scalarReadEvent_[FWD_H_AIV_HEAD_SLOTS]{};
    AscendC::TEventID scalarWriteEvent_[FWD_H_AIV_HEAD_SLOTS]{};
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf_{};
    AscendC::LocalTensor<uint8_t> raw_[FWD_H_AIV_HEAD_SLOTS]{};
    AscendC::LocalTensor<float> cast_[FWD_H_AIV_HEAD_SLOTS]{};
    // calc 双份：T16 布局下 tile 内单 buf 无法靠 buf 交替规避跨 tile RAW
    //（A2 向量指令无硬件 RAW 追踪，vec.h 头部 R6 警示）；T8 布局恒用 [0]
    //（第二份不初始化，行为与单份等价——InitBuffers 的 else 分支只填 [0]）。
    AscendC::LocalTensor<float> calc_[FWD_H_AIV_HEAD_SLOTS][TILE_BUFS]{};
    AscendC::LocalTensor<bfloat16_t> io_[FWD_H_AIV_HEAD_SLOTS][TILE_BUFS]{};
    AscendC::LocalTensor<bfloat16_t> right_[FWD_H_AIV_HEAD_SLOTS][TILE_BUFS]{};
    AscendC::LocalTensor<GateT> gateRaw_[FWD_H_AIV_HEAD_SLOTS]{};
    AscendC::LocalTensor<float> gateFp32_[FWD_H_AIV_HEAD_SLOTS]{};
    AscendC::LocalTensor<float> alpha_[FWD_H_AIV_HEAD_SLOTS]{};
    AscendC::LocalTensor<uint8_t> share_[FWD_H_AIV_HEAD_SLOTS]{};
    AscendC::LocalTensor<bfloat16_t> stateBf16_[FWD_H_AIV_HEAD_SLOTS]{};
    AscendC::LocalTensor<float> stateFp32_[FWD_H_AIV_HEAD_SLOTS]{};
    bool keyGateSplit_[FWD_H_AIV_HEAD_SLOTS]{};
};

} // namespace GDN

// KV256 C64 implementation.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
// Empty-sequence state transfer only: preserve every FP32 bit, including -0
// and subnormals. No arithmetic, Cast, snapshot or cross-core transaction.
namespace GDN::Arch22::EmptyState {
template<uint32_t Pitch>
__aicore__ inline void Copy(AscendC::TPipe &pipe,
    AscendC::TQue<AscendC::TPosition::VECIN,2> &queue,
    GM_ADDR initial,GM_ADDR finalState,uint32_t k,uint32_t v,uint32_t validN) {
    using namespace AscendC;
    if(finalState==nullptr)return;
    const auto ready=pipe.AllocEventID<HardEvent::V_MTE3>();
    const auto free=pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    const uint32_t bytes=validN*4,rounded=(bytes+31U)&~31U;
    const uint32_t gap=(Pitch*4-rounded)/32;
    for(uint32_t row=0;row<k;row+=16) {
        const uint32_t rows=k-row<16?k-row:16;
        auto tmp=queue.template AllocTensor<float>();
        if(initial!=nullptr) {
            GlobalTensor<float> src;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial)+uint64_t(row)*v);
            DataCopyExtParams cp{static_cast<uint16_t>(rows),bytes,(v-validN)*4,gap,0};
            DataCopyPadExtParams<float> pad{false,0,0,0};
            DataCopyPad(tmp,src,cp,pad);
        }
        queue.EnQue(tmp);tmp=queue.template DeQue<float>();
        if(initial==nullptr)Duplicate(tmp,0.0F,rows*Pitch);
        // Queue DeQue waits MTE2→V; V→MTE3 gives a transitive raw-copy edge.
        SetFlag<HardEvent::V_MTE3>(ready);WaitFlag<HardEvent::V_MTE3>(ready);
        GlobalTensor<float> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(finalState)+uint64_t(row)*v);
        DataCopyExtParams cp{static_cast<uint16_t>(rows),bytes,gap,(v-validN)*4,0};
        DataCopyPad(dst,tmp,cp);
        SetFlag<HardEvent::MTE3_MTE2>(free);WaitFlag<HardEvent::MTE3_MTE2>(free);
        queue.FreeTensor(tmp); // DMA consumer retired before queue reuse.
    }
    pipe.ReleaseEventID<HardEvent::V_MTE3>(ready);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(free);
}
}

// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
namespace GDN::Arch22::FwdH256 {
__aicore__ inline uint16_t HReadyFlag(uint32_t ps) { return static_cast<uint16_t>(0 + ps); }
__aicore__ inline uint16_t PReadyFlag(uint32_t ps) { return static_cast<uint16_t>(2 + ps); }
__aicore__ inline uint16_t PFreeFlag(uint32_t ps)  { return static_cast<uint16_t>(4 + ps); }
__aicore__ inline uint16_t VReadyFlag(uint32_t ps) { return static_cast<uint16_t>(6 + ps); }
__aicore__ inline uint16_t DReadyFlag(uint32_t ps) { return static_cast<uint16_t>(8 + ps); }
__aicore__ inline uint16_t DFreeFlag(uint32_t ps)  { return static_cast<uint16_t>(10 + ps); }
constexpr uint16_t DONE = 12, ACK = 13;

struct Args {
    GM_ADDR w; GM_ADDR u; GM_ADDR kg; GM_ADDR g; GM_ADDR initial;
    GM_ADDR h; GM_ADDR v; GM_ADDR final; GM_ADDR scratch;
    GM_ADDR cu;
    uint32_t batch, heads, tokens, vSplits, exp2, blocks, chunkSize;
};
__aicore__ inline GM_ADDR Offset(GM_ADDR p, uint64_t floats) { return p + floats * 4; }
__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

struct Work {
    uint32_t batch, head, splitIdx, pairSlots, vTile, vcolBase, chunks, length, tokenBase, chunkBase;
    __aicore__ Work(const Args &a, uint32_t task) {
        const uint32_t splits = a.vSplits > 0 ? a.vSplits : 1U;
        splitIdx = task % splits;
        head = (task / splits) % a.heads;
        batch = task / (splits * a.heads);
        pairSlots = splits == 8U ? 1U : 2U;
        vTile = 256U / (splits * pairSlots * 2U);
        vcolBase = splitIdx * (pairSlots * 2U * vTile);
        const uint32_t bt = a.chunkSize ? a.chunkSize : 64U;
        tokenBase = 0; chunkBase = 0; length = a.tokens; chunks = (length + bt - 1) / bt;
        if (a.cu != nullptr) {
            const __gm__ int64_t *cu = reinterpret_cast<const __gm__ int64_t *>(a.cu);
            tokenBase = static_cast<uint32_t>(cu[batch]);
            length = static_cast<uint32_t>(cu[batch + 1] - cu[batch]);
            chunks = (length + bt - 1) / bt;
            for (uint32_t seq = 0; seq < batch; ++seq)
                chunkBase += (static_cast<uint32_t>(cu[seq + 1] - cu[seq]) + bt - 1) / bt;
        }
    }
    __aicore__ inline uint32_t Vcol(uint32_t ps, uint32_t lane) const {
        return vcolBase + (ps * 2U + lane) * vTile;
    }
    __aicore__ inline uint64_t Input(const Args &a, uint32_t token) const {
        return (uint64_t(a.cu == nullptr ? batch * a.heads + head : head) * a.tokens +
                tokenBase + token) * 256;
    }
    __aicore__ inline uint64_t State(const Args &a, uint32_t ps, uint32_t lane) const {
        return (uint64_t(batch) * a.heads + head) * 65536 + Vcol(ps, lane);
    }
    __aicore__ inline uint64_t Snapshot(const Args &a, uint32_t chunk, uint32_t ps, uint32_t lane) const {
        const uint64_t flat = a.cu == nullptr
            ? uint64_t(batch) * chunks + chunk : uint64_t(chunkBase) + chunk;
        return ((flat * a.heads + head) * 65536) + Vcol(ps, lane);
    }
    __aicore__ inline bool MergeLanes() const {
        return vTile <= 32U;
    }
    __aicore__ inline uint32_t SlotStride() const {
        return MergeLanes() ? (2U * vTile) : vTile;
    }
    __aicore__ inline uint64_t SlotFloats() const {
        return static_cast<uint64_t>(320U) * vTile; // P[64*vTile] + D[256*vTile]
    }
    __aicore__ inline GM_ADDR PairBase(const Args &a, uint32_t core, uint32_t ps) const {
        const uint64_t pairFloats = static_cast<uint64_t>(320U) * 2U * vTile;
        return Offset(a.scratch, (uint64_t(core) * pairSlots + ps) * pairFloats);
    }
    __aicore__ inline GM_ADDR PSlot(const Args &a, uint32_t core, uint32_t ps, uint32_t lane) const {
        if (MergeLanes()) return Offset(PairBase(a, core, ps), lane * vTile);
        return Offset(PairBase(a, core, ps), uint64_t(lane) * SlotFloats());
    }
    __aicore__ inline GM_ADDR DSlot(const Args &a, uint32_t core, uint32_t ps, uint32_t lane) const {
        if (MergeLanes()) return Offset(PairBase(a, core, ps), uint64_t(64U) * 2U * vTile + lane * vTile);
        return Offset(PairBase(a, core, ps), uint64_t(lane) * SlotFloats() + uint64_t(64U) * vTile);
    }
};

class Vector {
    AscendC::TPipe &pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf_, gateBuf_, broadcastBuf_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> in_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_;
    event_t vmte3_, mte3v_, vs_, sv_;
    using F = AscendC::LocalTensor<float>;
    F stateBase_, gate_, broadcast_;

    __aicore__ inline F StateSlot(uint32_t ps, uint32_t vTile) const {
        return stateBase_[ps * 256U * vTile];
    }
    __aicore__ inline void Read(F dst, GM_ADDR src, uint32_t rows, uint32_t cols, uint32_t stride) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(cols * 4), static_cast<uint32_t>((stride - cols) * 4), 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(dst, gm, cp, pad);
    }
    __aicore__ inline void Write(GM_ADDR dst, F src, uint32_t rows, uint32_t cols, uint32_t stride) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(cols * 4), 0, static_cast<uint32_t>((stride - cols) * 4), 0};
        AscendC::DataCopyPad(gm, src, cp);
    }
    __aicore__ inline void StoreStateDirect(GM_ADDR dst, F st, uint32_t vTile) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vmte3_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vmte3_);
        Write(dst, st, 256, vTile, 256);
    }
    __aicore__ inline void LoadS1(const Args &a, const Work &w, uint32_t ps, uint32_t lane,
                                  uint32_t start, uint32_t row, uint32_t rows, GM_ADDR p, bool hasP) {
        const uint32_t vt = w.vTile;
        auto in = in_.AllocTensor<float>();
        Read(in, Offset(a.u, w.Input(a, start + row) + w.Vcol(ps, lane)), rows, vt, 256);
        if (hasP) Read(in[1024], Offset(p, uint64_t(row) * w.SlotStride()), rows, vt, w.SlotStride());
        in_.EnQue(in);
    }
    __aicore__ inline void S1(const Args &a, const Work &w, uint32_t ps, uint32_t lane,
                              uint32_t start, uint32_t rows, GM_ADDR p, bool hasP) {
        using namespace AscendC;
        const uint32_t vt = w.vTile;
        const uint32_t step = (vt <= 16U) ? 64U : ((vt <= 32U) ? 32U : 16U);
        LoadS1(a, w, ps, lane, start, 0, Min(step, rows), p, hasP);
        for (uint32_t row = 0; row < rows; row += step) {
            if (row + step < rows) LoadS1(a, w, ps, lane, start, row + step, Min(step, rows - row - step), p, hasP);
            auto in = in_.DeQue<float>();
            auto out = out_.AllocTensor<float>();
            const uint32_t n = Min(step, rows - row);
            if (hasP) Sub(out, in, in[1024], n * vt);
            else Adds(out, in, 0.0F, n * vt);
            in_.FreeTensor(in);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            // Write v_new directly to GM; Cube S2 reads v_new from GM (zero right workspace copy).
            Write(Offset(a.v, w.Input(a, start + row) + w.Vcol(ps, lane)), out, n, vt, 256);
            out_.FreeTensor(out);
        }
    }
    __aicore__ inline void LoadD(GM_ADDR d, uint32_t row, uint32_t step, uint32_t vt, uint32_t stride) {
        auto in = in_.AllocTensor<float>();
        Read(in, Offset(d, uint64_t(row) * stride), step, vt, stride);
        in_.EnQue(in);
    }
    __aicore__ inline void S3(const Args &a, const Work &w, uint32_t ps, uint32_t lane,
                              uint32_t chunk, GM_ADDR d, bool splitGate) {
        using namespace AscendC;
        const uint32_t vt = w.vTile;
        const uint32_t step = (vt <= 32U) ? 128U : 64U;
        auto st = StateSlot(ps, vt);
        // Ensure any previous MTE3 direct store from st has retired before modifying st.
        SetFlag<HardEvent::MTE3_V>(mte3v_);
        WaitFlag<HardEvent::MTE3_V>(mte3v_);
        const bool storeH = chunk + 1 < w.chunks;
        const bool storeFinal = !storeH && (a.final != nullptr);
        GM_ADDR dstBase = storeH ? Offset(a.h, w.Snapshot(a, chunk + 1, ps, lane))
                                 : (storeFinal ? Offset(a.final, w.State(a, ps, lane)) : nullptr);
        const uint32_t dStride = w.SlotStride();
        LoadD(d, 0, step, vt, dStride);
        BinaryRepeatParams rp{1, 1, 0, static_cast<uint8_t>(vt / 8), static_cast<uint8_t>(vt / 8), 1};
        for (uint32_t row = 0; row < 256; row += step) {
            if (row + step < 256) LoadD(d, row + step, step, vt, dStride);
            auto in = in_.DeQue<float>();
            Mul(st[row * vt], st[row * vt], broadcast_[row * 8], vt, static_cast<uint8_t>(step), rp);
            PipeBarrier<PIPE_V>();
            if (splitGate) {
                for (uint32_t rep = 1; rep < 4; ++rep) {
                    Mul(st[row * vt], st[row * vt], broadcast_[row * 8], vt, static_cast<uint8_t>(step), rp);
                    PipeBarrier<PIPE_V>();
                }
            }
            Add(st[row * vt], st[row * vt], in, step * vt);
            in_.FreeTensor(in);
            if (dstBase != nullptr) {
                SetFlag<HardEvent::V_MTE3>(vmte3_);
                WaitFlag<HardEvent::V_MTE3>(vmte3_);
                Write(Offset(dstBase, uint64_t(row) * 256), st[row * vt], step, vt, 256);
            }
        }
    }
public:
    __aicore__ explicit Vector(AscendC::TPipe &pipe) : pipe_(pipe) {}
    __aicore__ inline void Init() {
        pipe_.InitBuffer(stateBuf_, 131072);
        pipe_.InitBuffer(gateBuf_, 1024);
        pipe_.InitBuffer(broadcastBuf_, 8192);
        pipe_.InitBuffer(in_, 2, 16384);
        pipe_.InitBuffer(out_, 2, 4096);
        stateBase_ = stateBuf_.Get<float>();
        gate_ = gateBuf_.Get<float>();
        broadcast_ = broadcastBuf_.Get<float>();
        vmte3_ = static_cast<event_t>(pipe_.AllocEventID<AscendC::HardEvent::V_MTE3>());
        mte3v_ = static_cast<event_t>(pipe_.AllocEventID<AscendC::HardEvent::MTE3_V>());
        vs_ = static_cast<event_t>(pipe_.AllocEventID<AscendC::HardEvent::V_S>());
        sv_ = static_cast<event_t>(pipe_.AllocEventID<AscendC::HardEvent::S_V>());
    }
    __aicore__ inline void End() {
        pipe_.ReleaseEventID<AscendC::HardEvent::V_MTE3>(vmte3_);
        pipe_.ReleaseEventID<AscendC::HardEvent::MTE3_V>(mte3v_);
        pipe_.ReleaseEventID<AscendC::HardEvent::V_S>(vs_);
        pipe_.ReleaseEventID<AscendC::HardEvent::S_V>(sv_);
    }
    __aicore__ inline void Run(const Args &a, const Work &w, uint32_t core, uint32_t lane) {
        using namespace AscendC;
        if (w.chunks == 0) {
            if (a.final) {
                for (uint32_t ps = 0; ps < w.pairSlots; ++ps) {
                    EmptyState::Copy<64>(pipe_, in_,
                        a.initial ? Offset(a.initial, w.State(a, ps, lane)) : nullptr,
                        Offset(a.final, w.State(a, ps, lane)), 256, 256, w.vTile);
                }
            }
            return;
        }
        const uint32_t vt = w.vTile;
        // Initialize all pairSlots' resident states and write h[0] directly from state_.
        for (uint32_t ps = 0; ps < w.pairSlots; ++ps) {
            auto st = StateSlot(ps, vt);
            SetFlag<HardEvent::MTE3_V>(mte3v_);
            WaitFlag<HardEvent::MTE3_V>(mte3v_);
            if (a.initial) {
                for (uint32_t row = 0; row < 256; row += 64) {
                    auto in = in_.AllocTensor<float>();
                    Read(in, Offset(a.initial, w.State(a, ps, lane) + uint64_t(row) * 256), 64, vt, 256);
                    in_.EnQue(in);
                    in = in_.DeQue<float>();
                    Adds(st[row * vt], in, 0.0F, 64 * vt);
                    in_.FreeTensor(in);
                }
            } else {
                Duplicate(st, 0.0F, 256 * vt);
            }
            PipeBarrier<PIPE_V>();
            StoreStateDirect(Offset(a.h, w.Snapshot(a, 0, ps, lane)), st, vt);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(HReadyFlag(ps));
        }

        const uint32_t bt = a.chunkSize ? a.chunkSize : 64U;
        for (uint32_t c = 0; c < w.chunks; ++c) {
            const uint32_t start = c * bt, rows = Min(bt, w.length - start);
            const bool hasP = (a.initial != nullptr) || (c > 0);
            const bool update = (c + 1 < w.chunks) || (a.final != nullptr);
            // Prepare gate once per chunk (shared across pairSlots).
            bool splitGate = false;
            if (update) {
                auto in = in_.AllocTensor<float>();
                GlobalTensor<float> gg;
                gg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(a.g));
                DataCopy(in, gg[w.Input(a, start + rows - 1)], 256);
                in_.EnQue(in);
                in = in_.DeQue<float>();
                if (a.exp2) Muls(gate_, in, 0.6931471805599453F, 256);
                else Adds(gate_, in, 0.0F, 256);
                in_.FreeTensor(in);
                PipeBarrier<PIPE_V>();
                ReduceMax(broadcast_, gate_, broadcast_[256], 256);
                SetFlag<HardEvent::V_S>(vs_);
                WaitFlag<HardEvent::V_S>(vs_);
                splitGate = broadcast_.GetValue(0) > 80.0F;
                SetFlag<HardEvent::S_V>(sv_);
                WaitFlag<HardEvent::S_V>(sv_);
                if (splitGate) {
                    Mins(gate_, gate_, 320.0F, 256); PipeBarrier<PIPE_V>();
                    Maxs(gate_, gate_, -320.0F, 256); PipeBarrier<PIPE_V>();
                    Muls(gate_, gate_, 0.25F, 256); PipeBarrier<PIPE_V>();
                }
                Exp(gate_, gate_, 256);
                PipeBarrier<PIPE_V>();
                Brcb(broadcast_, gate_, 32, {1, 8});
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t ps = 0; ps < w.pairSlots; ++ps) {
                GM_ADDR p = w.PSlot(a, core, ps, lane);
                if (hasP) CrossCoreWaitFlag<0x2, PIPE_MTE2>(PReadyFlag(ps));
                S1(a, w, ps, lane, start, rows, p, hasP);
                if (hasP) CrossCoreSetFlag<0x2, PIPE_MTE2>(PFreeFlag(ps));
                if (update) CrossCoreSetFlag<0x2, PIPE_MTE3>(VReadyFlag(ps));
            }
            if (update) {
                for (uint32_t ps = 0; ps < w.pairSlots; ++ps) {
                    GM_ADDR d = w.DSlot(a, core, ps, lane);
                    CrossCoreWaitFlag<0x2, PIPE_MTE2>(DReadyFlag(ps));
                    S3(a, w, ps, lane, c, d, splitGate);
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(DFreeFlag(ps));
                    if (c + 1 < w.chunks) CrossCoreSetFlag<0x2, PIPE_MTE3>(HReadyFlag(ps));
                }
            }
        }
        SetFlag<HardEvent::MTE3_V>(mte3v_);
        WaitFlag<HardEvent::MTE3_V>(mte3v_);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(DONE);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(ACK);
    }
};
} // namespace GDN::Arch22::FwdH256
#endif


#endif // ARCH22_CHUNK_FWD_H_VEC_H
