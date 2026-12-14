/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef ARCH22_CHUNK_GDN2_FWD_PREPARE_VEC_H
#define ARCH22_CHUNK_GDN2_FWD_PREPARE_VEC_H

#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "../chunk_gdn2_fwd_prepare_policy.h"
#include "../chunk_gdn2_fwd_prepare_struct.h"
#include "../chunk_gdn2_fwd_prepare_utils.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "../arch35/chunk_gdn2_fwd_prepare_operands_vec.h"
#include "../arch35/chunk_gdn2_fwd_prepare_score_vec.h"
#endif

namespace Gdn2Prepare::Arch22 {

// softplus 的 log1p 补偿：u=exp(-|x|)，log1p(u)=Ln(1+u)+r/(1+u)，
// r=u-(fl(1+u)-1)。两个 FP32 临时区固定复用共享 scratch 的前 7 KiB（与 V1Vf
// 同一约定）：scratch 之后紧邻第二份 private 槽，0x1F00 起是 sequence-major 的
// beta gather 偏移表，因此临时区不得越过 0x1C00。

template <typename GateT, typename BetaT, typename CompilePolicy>
class ChunkGdn2FwdPrepareVec {
    using DataT = std::conditional_t<CompilePolicy::fp16, half, bfloat16_t>;
    using Domain = ExpDomainTraits<CompilePolicy::useExp2>;

public:
    __aicore__ inline void Init(const PrepareKernelArgs &args, AscendC::TPipe *pipe)
    {
        args_ = args;
        pipe_ = pipe;
        workgroup_ = WorkgroupId();
        aiv_ = AscendC::GetSubBlockIdx();
        coreCount_ = args_.tiling.usedCoreNum;
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.q));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.k));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.v));
        gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ GateT *>(args_.rawGate));
        bGateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.bGate));
        wGateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.wGate));
        if (args_.dtBias != nullptr) {
            dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.dtBias));
        }
        if (args_.aLog != nullptr) {
            aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.aLog));
        }
        qgScaledGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ DataT *>(args_.qgScaled));
        kgGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.kg));
        gkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.gk));
        aqkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.aqk));
        if constexpr (CompilePolicy::outputAkk) {
            akkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.akk));
        }
        if (!args_.tiling.forwardOnly) {
            if constexpr (CompilePolicy::outputQg) {
                qgGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.qg));
            }
            if constexpr (CompilePolicy::outputRecomputeAux) {
                qHatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.qHat));
                kHatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.kHat));
                qRstdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.qRstd));
                kRstdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.kRstd));
            }
        }
        if (coreCount_ == 0) {
            return;
        }
        const uint32_t ubBytes = UseA5FourHeadPipeline(args.tiling) ? Arch22Ub::kA5FourHeadBytes
                                                                 : Arch22Ub::kUsableBytes;
        pipe_->InitBuffer(ubBuf_, ubBytes);
        // 每种 HardEvent 有独立 ID 池。这里保留 Alloc/Release，让后续
        // 基础 API 能看到占用状态；注释给出 CANN 9.1 分配器的预期返回值。
        scalarRead_ = pipe_->AllocEventID<AscendC::HardEvent::V_S>(); // ID 0
        scalarWrite_ = pipe_->AllocEventID<AscendC::HardEvent::S_V>(); // ID 0
        if (args_.tiling.inputSequenceMajor) {
            auto offsets = ubBuf_.Get<uint8_t>()[Arch22Ub::kBetaGatherOffsets]
                               .template ReinterpretCast<uint32_t>();
            for (uint32_t row = 0; row < Shape::kChunkRows; ++row) {
                offsets.SetValue(row, row * 32U);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(scalarWrite_);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(scalarWrite_);
        }
        sharedFree_ = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>(); // ID 0
        // 两个 pair 分时复用共享 G/scratch；初始许可只发布一次。
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
        ioFree_[0] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE2>(); // ID 0
        ioFree_[1] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE2>(); // ID 1
        inputReady_[0] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>(); // ID 0
        inputReady_[1] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>(); // ID 1
        outputReady_[0] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>(); // ID 0
        outputReady_[1] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>(); // ID 1
        mte3ToV_[0] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>(); // ID 0
        mte3ToV_[1] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>(); // ID 1
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[0]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[1]);
    }

    __aicore__ inline void Process()
    {
        if (coreCount_ == 0) {
            return;
        }
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        if (UseA5PreparePipeline(args_.tiling)) {
            ProcessPerHead();
        } else
#endif
        {
            ProcessPrefix();
        }
        ReleaseEvents();
    }


#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    // Two independent generations, not four heads per AIC. In bank b:
    // 0+b: payload, 2+b: raw scores, 4+b: inverse and RHS, 6+b: GM free.
    __aicore__ inline void ProcessDual()
    {
        if (coreCount_ == 0) return;
        GM_ADDR origin = args_.workspace;
        const uint64_t bankBytes = static_cast<uint64_t>(coreCount_) *
                                   Workspace::kArch22WorkgroupStride;
        const uint32_t total = TotalWorkItems(args_.tiling);
        uint32_t generation = 0;
        for (uint64_t index = workgroup_; index < total; index += coreCount_) {
            const uint32_t work = static_cast<uint32_t>(index);
            uint32_t globalChunk = 0, partition = 0;
            DecodeWorkItem(args_.tiling, work, globalChunk, partition);
            ChunkRange chunk{};
            if (!ResolveChunk(args_, globalChunk, chunk)) continue;
            uint32_t begin = 0, end = 0;
            HeadRange(args_.tiling, partition, begin, end);
            const uint16_t bank = static_cast<uint16_t>(generation++ & 1U);
            args_.workspace = origin + bank * bankBytes;
            currentWork_ = work;
            // Both lanes join every exchange, including an odd last head.
            const bool active = begin + aiv_ < end;
            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(6 + bank);
            if (active) {
                // Same UB contents survive V1 only in this full-tile V6-before-V3 schedule.
                dualTile_ = chunk.validRows == 64;
                ++slotUseCount_;
                StageV0(chunk, begin + aiv_, aiv_, 0);
                StageV1(chunk, aiv_, 0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[0]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[0]);
            } else {
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(bank);
            // C2 and V6 use different GM ranges. V6 must never precede V3
            // on reset risk: that path borrows the RHS relay for raw scores.
            if (active) StageV6(chunk, begin + aiv_, aiv_, 0);
            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(2 + bank);
            if (active) {
                StageV3(chunk, begin + aiv_, aiv_, 0);
            } else {
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            // V6 stores precede V3 on the same AIV, so a single final
            // publication covers both. No RHS prefetch before this point.
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(4 + bank);
        }
        AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(6);
        AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(7);
        ReleaseEvents();
    }
#endif

private:
    template <typename T>
    __aicore__ inline void LoadRows128(AscendC::LocalTensor<T> dst,
        AscendC::GlobalTensor<T> &src,uint64_t offset,uint32_t rows,uint32_t gap)
    {
        const uint32_t dim=args_.tiling.headDim;
        if(dim<Shape::kHeadDim) {
            AscendC::Duplicate(dst,static_cast<T>(0),rows*Shape::kHeadDim);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
        }
        AscendC::DataCopyPad(dst,src[offset],AscendC::DataCopyExtParams{
            static_cast<uint16_t>(rows),static_cast<uint32_t>(dim*sizeof(T)),gap,
            static_cast<uint32_t>((Shape::kHeadDim-dim)*sizeof(T)/32),0},
            AscendC::DataCopyPadExtParams<T>{false,0,0,0});
    }
    template <typename T>
    __aicore__ inline void StoreRows128(AscendC::GlobalTensor<T> &dst,
        uint64_t offset,AscendC::LocalTensor<T> src,uint32_t rows)
    {
        const uint32_t dim=args_.tiling.headDim;
        AscendC::DataCopyPad(dst[offset],src,AscendC::DataCopyExtParams{
            static_cast<uint16_t>(rows),static_cast<uint32_t>(dim*sizeof(T)),
            static_cast<uint32_t>((Shape::kHeadDim-dim)*sizeof(T)/32),0,0});
    }
    __aicore__ inline void ProcessPrefix()
    {
        const uint32_t total = TotalWorkItems(args_.tiling);
        for (uint32_t work = workgroup_; work < total; work += coreCount_) {
            uint32_t globalChunk = 0, partition = 0;
            DecodeWorkItem(args_.tiling, work, globalChunk, partition);
            ChunkRange chunk{};
            if (!ResolveChunk(args_, globalChunk, chunk)) continue;
            uint32_t begin = 0, end = 0;
            HeadRange(args_.tiling, partition, begin, end);
            if (args_.tiling.stopStage >= 2) AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(2);
            if (begin + aiv_ < end) {
                currentWork_ = work;
                ++slotUseCount_;
                StageV0(chunk, begin + aiv_, aiv_, 0);
                if (args_.tiling.stopStage >= 1) {
                    StageV1(chunk, aiv_, 0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[0]);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[0]);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[0]);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[0]);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
                }
            }
            // Both AIVs participate even if this head partition has only one head.
            if (args_.tiling.stopStage >= 2) AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(0);
            if (args_.tiling.stopStage >= 3) {
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(2);
                if(begin+aiv_<end) StageV3(chunk,begin+aiv_,aiv_,0);
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(0);
            }
            if (args_.tiling.stopStage >= 6) {
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(2);
                if(begin+aiv_<end) StageV6(chunk,begin+aiv_,aiv_,0);
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(0);
            }
        }
        if (args_.tiling.stopStage >= 2) AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(2);
    }

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
    __aicore__ inline void ProcessPerHeadBaseline()
    {
        using namespace A5PrepareSignal;
        bool usedSlot = false;
        const uint32_t total = TotalWorkItems(args_.tiling);
        for (uint32_t work = workgroup_; work < total; work += coreCount_) {
            uint32_t globalChunk = 0, partition = 0;
            DecodeWorkItem(args_.tiling, work, globalChunk, partition);
            ChunkRange chunk{};
            if (!ResolveChunk(args_, globalChunk, chunk)) {
                continue;
            }
            uint32_t begin = 0, end = 0;
            HeadRange(args_.tiling, partition, begin, end);
            const uint32_t valueHead = begin + aiv_;
            if (valueHead >= end) {
                continue;
            }
            usedSlot = true;
            StageV0(chunk, valueHead, aiv_, 0);
            StageV1(chunk, aiv_, 0);
            AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(kPayloadReady);

            AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(kScoreReady);
            StageV3(chunk, valueHead, aiv_, 0);
            AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(kPayloadReady);

            StageV6(chunk, valueHead, aiv_, 0);
            // C4 has acknowledged V3 before the reused ready reaches AIC.
            AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE3>(kV3Consumed);
            AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(kPayloadReady);
        }
        if (usedSlot) {
            AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE3>(kSlotFree);
        }
    }

    __aicore__ inline void ProcessPerHead()
    {
        if (!UseA5FourHeadPipeline(args_.tiling)) {
            ProcessPerHeadBaseline();
            return;
        }
        using namespace A5PrepareSignal;
        const uint32_t slots = UseA5FourHeadPipeline(args_.tiling) ? 2 : 1;
        bool usedSlot[2] = {};
        const uint32_t total = TotalWorkItems(args_.tiling);
        for (uint32_t work = workgroup_; work < total; work += coreCount_) {
            uint32_t globalChunk = 0, partition = 0;
            DecodeWorkItem(args_.tiling, work, globalChunk, partition);
            ChunkRange chunk{};
            if (!ResolveChunk(args_, globalChunk, chunk)) {
                continue;
            }
            uint32_t begin = 0, end = 0;
            HeadRange(args_.tiling, partition, begin, end);
            for (uint16_t slot = 0; slot < slots; ++slot) {
                const uint32_t head = slot * Shape::kAivPerAic + aiv_;
                if (begin + head >= end) {
                    break;
                }
                usedSlot[slot] = true;
                StageV0(chunk, begin + head, head, 0);
                StageV1(chunk, head, 0);
                AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(kPayloadReady + slot);
            }
            for (uint16_t slot = 0; slot < slots; ++slot) {
                const uint32_t head = slot * Shape::kAivPerAic + aiv_;
                if (begin + head >= end) {
                    break;
                }
                AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(kScoreReady + slot);
                StageV3(chunk, begin + head, head, 0);
                AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(kPayloadReady + slot);

                StageV6(chunk, begin + head, head, 0);
                // C4 has acknowledged V3 before the reused ready reaches AIC.
                AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE3>(kV3Consumed + slot);
                AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(kPayloadReady + slot);
            }
        }
        for (uint16_t slot = 0; slot < slots; ++slot) {
            if (usedSlot[slot]) {
                AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE3>(kSlotFree + slot);
            }
        }
    }
#endif

    __aicore__ inline void ReleaseEvents()
    {
        for (uint32_t bank = 0; bank < 2; ++bank) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[bank]);
            ReleasePairEvents(bank);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
        pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(sharedFree_);
        pipe_->ReleaseEventID<AscendC::HardEvent::V_S>(scalarRead_);
        pipe_->ReleaseEventID<AscendC::HardEvent::S_V>(scalarWrite_);
    }

    __aicore__ inline float ReadScalar(AscendC::LocalTensor<float> tensor,
                                       uint32_t index)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(scalarRead_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(scalarRead_);
        const float value = tensor.GetValue(index);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(scalarWrite_);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(scalarWrite_);
        return value;
    }

    __aicore__ inline void ReleasePairEvents(uint32_t pair)
    {
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(inputReady_[pair]);
        pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
    }

    __aicore__ inline uint32_t EraseGateOffset(uint32_t localHead) const
    {
        return UseA5FourHeadPipeline(args_.tiling) && A5PrepareSignal::LocalSlot(localHead) == 1
            ? Arch22Ub::kA5SecondEraseGate : Arch22Ub::kEraseGate;
    }

    // A5 full safe/no-norm CG4 only: two resident BF16 Q/K pairs per AIV.
    // UB in KiB: Q0/K0 0:32, Q1 32:48, G 80:112, erase gates 112:176,
    // FIX mailboxes 176:216, K1 232:248. V1 temp 48:80 and 200:232.
    // The second mailbox may overlap V1 temp only before its MTE3 ready:
    // C2(slot1) cannot produce that FIX until it sees the corresponding flag.
    // V3 uses 80:112 and the released FIX mailbox. W/V use 48:80 and 216:232.
    __aicore__ inline bool ResidentQK(const ChunkRange &chunk) const
    {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        if constexpr (CompilePolicy::normMode != QkNormMode::L2 &&
                      CompilePolicy::gateMode == GateMode::SafeSigmoid &&
                      Domain::useExp2 && std::is_same_v<GateT, float> && !CompilePolicy::fp16) {
            return UseA5FourHeadPipeline(args_.tiling) && chunk.validRows == 64 &&
                   args_.aLog != nullptr && args_.tiling.lowerBound >= -5.0F &&
                   args_.tiling.lowerBound < 0.0F;
        }
#endif
        return false;
    }

    // The slot0 Q/K and B offsets are unchanged. This layout reuses the
    // original 248 KiB allocation and does not add a register transfer or DMA.
    static constexpr uint32_t kResidentQ1 = 32 * 1024;
    static constexpr uint32_t kResidentK1 = 232 * 1024;
    static constexpr uint32_t kResidentW = 48 * 1024;
    static constexpr uint32_t kResidentV = 216 * 1024;
    static constexpr uint32_t kResidentG = 80 * 1024;
    static constexpr uint32_t kResidentKPlus = 200 * 1024;
    static_assert(kResidentK1 + 16 * 1024 == Arch22Ub::kA5FourHeadBytes);
    static_assert(Arch22Ub::kA5RawScoreBase + Workspace::kArch22RawScoreBytes <= kResidentKPlus);
    static_assert(Arch22Ub::kA5RawScoreBase + 2 * Workspace::kArch22RawScoreBytes == kResidentV);

    __aicore__ inline void StageV0(const ChunkRange &chunk, uint32_t valueHead,
                                   uint32_t localHead, uint32_t pair)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);
        const uint32_t base = Arch22Ub::kPrivateBase[pair];
        auto ub = ubBuf_.Get<uint8_t>();
        const bool kept = ResidentQK(chunk);
        const bool second = kept && A5PrepareSignal::LocalSlot(localHead) == 1;
        auto q = ub[second ? kResidentQ1 : base + Arch22Ub::kQ].template ReinterpretCast<DataT>();
        auto k = ub[second ? kResidentK1 : base + Arch22Ub::kK].template ReinterpretCast<DataT>();
        const uint32_t gateBase = sizeof(GateT) == 4 ? (kept ? kResidentG : Arch22Ub::kSharedG)
                                                     : base + Arch22Ub::kGateOrKMinus;
        auto gate = ub[gateBase].template ReinterpretCast<GateT>();
        auto betaStrided = ub[base + Arch22Ub::kBetaRawStrided]
                               .template ReinterpretCast<BetaT>();
        auto beta = ub[base + Arch22Ub::kBetaRaw].template ReinterpretCast<BetaT>();
        auto betaEff = ub[base + Arch22Ub::kBetaEff].template ReinterpretCast<float>();
        auto dtBias = ub[base + Arch22Ub::kDtBias].template ReinterpretCast<float>();
        auto aLog = ub[base + Arch22Ub::kALog].template ReinterpretCast<float>();
        auto qRstd = ub[base + Arch22Ub::kQRstd].template ReinterpretCast<float>();
        auto kRstd = ub[base + Arch22Ub::kKRstd].template ReinterpretCast<float>();
        auto g = ub[kept ? kResidentG : Arch22Ub::kSharedG].template ReinterpretCast<float>();
        auto scratch = ub[Arch22Ub::kSharedScratch].template ReinterpretCast<float>();
        const uint32_t qkHead = QkHeadForValueHead(args_.tiling, valueHead);
        const uint64_t qkOffset = QkInputOffset(args_.tiling, chunk, qkHead);
        const uint64_t gateOffset =
            RawGateInputOffset(args_.tiling, chunk, valueHead);
        const uint64_t betaOffset =
            BetaInputOffset(args_.tiling, chunk, valueHead);
        const uint64_t headOutputOffset =
            HeadTensorOffset(args_.tiling, chunk, valueHead, args_.tiling.headDim);
        const uint32_t dim=args_.tiling.headDim;
        const uint32_t qkStride=args_.tiling.inputSequenceMajor?
            (args_.tiling.qkHeadNum-1)*dim*sizeof(DataT):0;
        const uint32_t gateStride=args_.tiling.inputSequenceMajor?
            (args_.tiling.valueHeadNum-1)*dim*sizeof(GateT):0;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
        LoadRows128(q,qGm_,qkOffset,chunk.validRows,qkStride);
        LoadRows128(k,kGm_,qkOffset,chunk.validRows,qkStride);
        LoadRows128(gate,gateGm_,gateOffset,chunk.validRows,gateStride);
        auto bGate=ub[second ? Arch22Ub::kWriteGate : EraseGateOffset(localHead)].template ReinterpretCast<float>();
        const uint32_t vectorGateGap=args_.tiling.inputSequenceMajor?
            (args_.tiling.valueHeadNum-1)*dim*sizeof(float):0;
        LoadRows128(bGate,bGateGm_,gateOffset,chunk.validRows,vectorGateGap);
        AscendC::DataCopyPadExtParams<float> fp32Pad{false,0,0,0};
        if constexpr (CompilePolicy::gateMode != GateMode::PrecomputedStep) {
            if (args_.tiling.hasDtBias) {
                // 公开接口将 dt_bias 固定为展平的 [HV,K]。
                LoadRows128(dtBias,dtBiasGm_,valueHead*dim,1,0);
            }
            if (args_.aLog != nullptr) {
                // 公开接口将 a_log 固定为 [HV]。
                AscendC::DataCopyPad(aLog, aLogGm_[valueHead],
                    AscendC::DataCopyExtParams{
                        1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                    fp32Pad);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReady_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReady_[pair]);
        // 本 Stage 的一次向量计算完成 Q/K 可选 L2 norm、beta 变换、
        // gate 变换和逐 token cumsum，并生成后续 Stage 所需中间量。
        // tileBuf 复用 kMinus 所在的私有区（V1 之前未被使用；BF16 gate
        // 场景下 gate 自身也在此区，但已整体 Cast 到 g，可以安全复用）。
        V0Vf(q, k, qRstd, kRstd, gate, beta, betaEff, dtBias, aLog, g,
             scratch, ub[base + Arch22Ub::kGateOrKMinus]
                          .template ReinterpretCast<float>(),
             ub[Arch22Ub::kWriteGate].template ReinterpretCast<float>(),
             chunk.validRows, UseA5FullChunkForward(args_.tiling, chunk));
        // Trace uses the V0-complete scalar-beta temporary area. 32B per
        // field allows aligned Duplicate and reuses the existing V_MTE3 edge.
        auto trace = ub[base + Arch22Ub::kBetaRawStrided].template ReinterpretCast<uint32_t>();
        if (args_.tiling.stopStage != 7) {
            const uint32_t fields[8] = {0x47444E32U, coreCount_, workgroup_, aiv_,
                currentWork_, chunk.globalChunk, slotUseCount_, 0x7U};
            for (uint32_t i = 0; i < 8; ++i) AscendC::Duplicate(trace[i*8], fields[i], 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        if (UseA5PreparePipeline(args_.tiling)) {
            // Let V0 load and compute while the previous slot drains on AIC.
            AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE3>(
                A5PrepareSignal::kSlotFree + A5PrepareSignal::LocalSlot(localHead));
        }
#endif
        const uint64_t slot = PrepareSlotBase(args_.tiling, workgroup_, localHead);
        AscendC::GlobalTensor<DataT> qhatContext;
        AscendC::GlobalTensor<DataT> khatContext;
        qhatContext.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.workspace + slot + Workspace::kQHat));
        khatContext.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.workspace + slot + Workspace::kKHat));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (!kept && !dualTile_) {
#else
        if (!kept) {
#endif
            AscendC::DataCopy(qhatContext, q, chunk.validRows * Shape::kHeadDim);
            AscendC::DataCopy(khatContext, k, chunk.validRows * Shape::kHeadDim);
        }
        if (!args_.tiling.forwardOnly) {
            AscendC::GlobalTensor<float> betaContext;
            betaContext.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                args_.workspace + slot + Workspace::kBetaEff));
            AscendC::DataCopyPad(betaContext, betaEff, AscendC::DataCopyExtParams{
                1, static_cast<uint32_t>(chunk.validRows * sizeof(float)), 0, 0, 0});
        }
        // Q/K 保存量按 HK 写回。GVA 中只有 QK 头组的第一个 HV 是 owner，
        // 其余 HV 仍保留各自 workspace context，供本 kernel 的 V1/V6 使用。
        if (!args_.tiling.forwardOnly && IsQkOutputOwner(args_.tiling, valueHead)) {
            const uint64_t qkOutputOffset = QkHeadTensorOffset(
                args_.tiling, chunk, qkHead, args_.tiling.headDim);
            const uint64_t rstdOutputOffset =
                QkHeadScalarOffset(args_.tiling, chunk, qkHead);
            if constexpr (CompilePolicy::outputRecomputeAux) {
                StoreRows128(qHatGm_,qkOutputOffset,q,chunk.validRows);
            }
            if constexpr (CompilePolicy::outputRecomputeAux) {
                StoreRows128(kHatGm_,qkOutputOffset,k,chunk.validRows);
            }
            if constexpr (CompilePolicy::outputRecomputeAux) {
                AscendC::DataCopyPad(qRstdGm_[rstdOutputOffset], qRstd,
                    AscendC::DataCopyExtParams{
                        1, static_cast<uint32_t>(chunk.validRows * sizeof(float)),
                        0, 0, 0});
            }
            if constexpr (CompilePolicy::outputRecomputeAux) {
                AscendC::DataCopyPad(kRstdGm_[rstdOutputOffset], kRstd,
                    AscendC::DataCopyExtParams{
                        1, static_cast<uint32_t>(chunk.validRows * sizeof(float)),
                        0, 0, 0});
            }
        }
        StoreRows128(gkGm_,headOutputOffset,g,chunk.validRows);
        if (args_.tiling.stopStage != 7) {
            AscendC::GlobalTensor<uint32_t> traceGm;
            const uint64_t traceBase = static_cast<uint64_t>(coreCount_) * Workspace::kArch22WorkgroupStride;
            traceGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(args_.workspace + traceBase));
            AscendC::DataCopy(traceGm[(static_cast<uint64_t>(currentWork_)*2+aiv_)*64], trace, 64);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
    }

    // FP32 score operands stream through one 32KiB UB matrix. Q/K remain
    // BF16 normalized source tensors and are not overwritten by this Stage.
    __aicore__ inline void StoreResetRelay(AscendC::GlobalTensor<float> dst,
        AscendC::LocalTensor<float> src, uint32_t count, uint32_t pair)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::DataCopy(dst, src, count);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
    }

    __aicore__ inline void SumScoreProduct(AscendC::LocalTensor<float> dst,
        AscendC::LocalTensor<float> product, AscendC::LocalTensor<float> scratch)
    {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        asc_vf_call<Arch35::Detail::SumScoreProduct>(
            (__ubuf__ float *)dst.GetPhyAddr(), (__ubuf__ float *)product.GetPhyAddr());
#else
        AscendC::ReduceSum(dst,product,scratch,Shape::kHeadDim);
#endif
    }

    // Score intervals use the actual increments from V0. Both relay regions
    // are free after the prior head's slot release and until this head's V6.
    __aicore__ inline void BuildResetRelays(const ChunkRange &chunk,
        AscendC::LocalTensor<DataT> q, AscendC::LocalTensor<DataT> k,
        AscendC::LocalTensor<float> eraseGate, AscendC::LocalTensor<float> increments,
        AscendC::LocalTensor<float> raw, AscendC::LocalTensor<float> scratch,
        uint64_t slot, uint32_t pair)
    {
        constexpr uint32_t D = Shape::kHeadDim;
        auto interval = scratch;
        auto decayedKey = scratch[D];
        auto key = scratch[2*D];
        auto query = scratch[3*D];
        auto erase = scratch[4*D];
        auto product = scratch[5*D];
        auto sums = scratch[6*D];
        auto reduce = scratch[7*D];
        const uint32_t elements = Workspace::kArch22RawScoreBytes/sizeof(float);
        AscendC::Duplicate(raw, 0.0F, elements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(scalarRead_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(scalarRead_);
        uint32_t bandOffset = 0;
        for (uint32_t first = 0; first < chunk.validRows; first += Shape::kSubChunkRows) {
            const uint32_t n = first+Shape::kSubChunkRows;
            const uint32_t rows = chunk.validRows < n ? chunk.validRows-first : Shape::kSubChunkRows;
            for (uint32_t i = first; i < first+rows; ++i) {
                AscendC::Cast(query, q[i*D], AscendC::RoundMode::CAST_NONE, D);
                AscendC::Cast(erase, k[i*D], AscendC::RoundMode::CAST_NONE, D);
                AscendC::Duplicate(interval, 0.0F, D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(erase, erase, eraseGate[i*D], D);
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t col = i+1; col > 0; --col) {
                    const uint32_t j = col-1;
                    AscendC::Exp(decayedKey, interval, D);
                    AscendC::Cast(key, k[j*D], AscendC::RoundMode::CAST_NONE, D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(decayedKey, decayedKey, key, D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(product, decayedKey, query, D);
                    AscendC::PipeBarrier<PIPE_V>();
                    SumScoreProduct(sums, product, reduce);
                    raw.SetValue(bandOffset+(i-first)*n+j, ReadScalar(sums,0));
                    if (j != i) {
                        AscendC::Mul(product, decayedKey, erase, D);
                        AscendC::PipeBarrier<PIPE_V>();
                        SumScoreProduct(sums, product, reduce);
                        raw.SetValue(bandOffset+(rows+i-first)*n+j, ReadScalar(sums,0));
                    }
                    AscendC::Add(interval, interval, increments[j*D], D);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            bandOffset += 2*rows*n;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(scalarWrite_);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(scalarWrite_);
        // Publish the scalar-produced scores through a Vector write first.
        AscendC::Adds(raw, raw, 0.0F, bandOffset);
        AscendC::GlobalTensor<float> relay;
        relay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+slot+Workspace::kArch22RhsKBetaG));
        StoreResetRelay(relay,raw,bandOffset,pair);

        AscendC::Duplicate(interval, 0.0F, D);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t row=chunk.validRows; row>0; --row) {
            const uint32_t pos = (row-1)*D;
            AscendC::Muls(raw[pos], interval, Domain::stepScale, D);
            AscendC::Add(interval, interval, increments[pos], D);
            AscendC::PipeBarrier<PIPE_V>();
        }
        relay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+slot+Workspace::kArch22RhsVBeta));
        StoreResetRelay(relay,raw,chunk.validRows*D,pair);
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    // V0 is complete. Q, K and the prefix stay live until V6. Reuse the
    // dead scalar/normalization slots for one 16x128 factor; the W gate
    // region holds one FP32 cast of K, then Kplus, then the V6 gate.
    __aicore__ inline void BuildDualFullScore(
        AscendC::LocalTensor<DataT> q, AscendC::LocalTensor<DataT> k,
        AscendC::LocalTensor<float> g, AscendC::LocalTensor<float> bGate,
        AscendC::LocalTensor<float> temp, AscendC::GlobalTensor<float> payload,
        AscendC::GlobalTensor<float> snapshot, uint32_t pair)
    {
        constexpr uint32_t D = Shape::kHeadDim;
        constexpr uint32_t size = 64 * D;
        constexpr float lo = Domain::StoredBound(ExpDomain::kV1Bf16LowerBase2);
        constexpr float hi = Domain::StoredBound(ExpDomain::kV1Bf16UpperBase2);
        static_assert(Arch22Ub::kBetaRawStrided + 16 * D * sizeof(float) == Arch22Ub::kPrivateBytes);
        static_assert(Arch22Ub::kWriteGate + size * sizeof(float) <= Arch22Ub::kUsableBytes);
        auto ub = ubBuf_.Get<uint8_t>();
        auto kPlus = ub[Arch22Ub::kWriteGate].template ReinterpretCast<float>();
        auto factor = ub[Arch22Ub::kBetaRawStrided].template ReinterpretCast<float>();
        AscendC::Cast(kPlus, k, AscendC::RoundMode::CAST_NONE, size);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t band = 0; band < 4; ++band) {
            const uint32_t rows = 16 * (band + 1);
            const uint32_t count = rows * D;
            SubRowMinusTile(temp, g[(16 * band + 8) * D], g, rows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(temp, temp, lo, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(temp, temp, hi, count);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (Domain::useExp2) {
                AscendC::Muls(temp, temp, Domain::expInputScale, count);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Exp(temp, temp, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(temp, kPlus, temp, count);
            AscendC::PipeBarrier<PIPE_V>();
            const uint32_t off = ScorePayload::kKMinus[band] / sizeof(float);
            PutScore(payload[off], temp, count, pair, snapshot[off]);
        }
        AscendC::Cast(temp, q, AscendC::RoundMode::CAST_NONE, size);
        AscendC::Mul(kPlus, kPlus, bGate, size);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t band = 0; band < 4; ++band) {
            const uint32_t off = 16 * band * D;
            ComputePlusFactor(factor, g[off], g[off + 8 * D], 16);
            AscendC::Mul(temp[off], temp[off], factor, 16 * D);
            AscendC::Mul(kPlus[off], kPlus[off], factor, 16 * D);
            AscendC::PipeBarrier<PIPE_V>();
        }
        constexpr uint32_t qo = ScorePayload::kQPlus / sizeof(float);
        constexpr uint32_t ko = ScorePayload::kKPlus / sizeof(float);
        PutScore(payload[qo], temp, size, pair, snapshot[qo]);
        PutScore(payload[ko], kPlus, size, pair, snapshot[ko]);
    }
#endif

    __aicore__ inline void StageV1(const ChunkRange &chunk, uint32_t localHead,
                                   uint32_t pair)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
        auto ub=ubBuf_.Get<uint8_t>();
        const bool kept = ResidentQK(chunk);
        const bool second = kept && A5PrepareSignal::LocalSlot(localHead) == 1;
        auto q=ub[second ? kResidentQ1 : Arch22Ub::kQ].template ReinterpretCast<DataT>();
        auto k=ub[second ? kResidentK1 : Arch22Ub::kK].template ReinterpretCast<DataT>();
        auto temp=ub[kept ? kResidentW : Arch22Ub::kGateOrKMinus].template ReinterpretCast<float>();
        auto g=ub[kept ? kResidentG : Arch22Ub::kSharedG].template ReinterpretCast<float>();
        auto bGate=ub[second ? Arch22Ub::kWriteGate : EraseGateOffset(localHead)].template ReinterpretCast<float>();
        auto scratch=ub[Arch22Ub::kSharedScratch].template ReinterpretCast<float>();
        auto factor=scratch;auto stage=scratch[7*Shape::kHeadDim];
        const uint64_t slot = PrepareSlotBase(args_.tiling, workgroup_, localHead);
        AscendC::GlobalTensor<float> payload,snapshot;
        payload.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+slot+Workspace::kPayload));
        if (resetRisk_) {
            auto increments = ub[Arch22Ub::kWriteGate].template ReinterpretCast<float>();
            BuildResetRelays(chunk,q,k,bGate,increments,temp,scratch,slot,pair);
        }
        const uint64_t traceBase=static_cast<uint64_t>(coreCount_)*Workspace::kArch22WorkgroupStride;
        const uint64_t snapshotBase=traceBase+static_cast<uint64_t>(TotalWorkItems(args_.tiling))*512+
            (static_cast<uint64_t>(currentWork_)*2+aiv_)*Shape::kScorePayloadBytes;
        snapshot.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+snapshotBase));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (dualTile_) {
            BuildDualFullScore(q, k, g, bGate, temp, payload, snapshot, pair);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);
            return;
        }
#endif
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        if constexpr (!CompilePolicy::fp16) {
            if (UseA5FullChunkForward(args_.tiling, chunk)) {
                auto kPlus = ub[kept ? kResidentKPlus : Arch22Ub::kWriteGate].template ReinterpretCast<float>();
                StageV1FullChunk(q, k, g, bGate, temp, kPlus, payload, snapshot, pair, localHead);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);
                return;
            }
            else if(UseA5PreparePipeline(args_.tiling) && !resetRisk_ && chunk.validRows>0 && chunk.validRows<64 &&
                    CompilePolicy::gateMode==GateMode::SafeSigmoid && args_.tiling.lowerBound>=-5.0F) {
                auto kPlus=ub[Arch22Ub::kWriteGate].template ReinterpretCast<float>();
                constexpr uint32_t D=Shape::kHeadDim;
                auto kr=(__ubuf__ bfloat16_t*)k.GetPhyAddr();auto gp=(__ubuf__ float*)g.GetPhyAddr();
                auto tmp=(__ubuf__ float*)temp.GetPhyAddr();
                const bool liveOnly=UseA5FourHeadPipeline(args_.tiling);
                const uint32_t livePadded=liveOnly?CeilDiv(chunk.validRows,16)*16:64;
                for(uint16_t b=0;b<(liveOnly?livePadded/16:4);++b) {
                    const uint16_t start=16*b, prefix=start+16, end=chunk.validRows<prefix?chunk.validRows:prefix;
                    if(start>=end || end!=prefix) {
                        if(liveOnly) AscendC::Duplicate(temp[end*D],0.0f,(prefix-end)*D);
                        else AscendC::Duplicate(temp,0.0f,prefix*D);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if(start<end) asc_vf_call<Arch35::Detail::BuildKMinusTail<CompilePolicy::useExp2>>(
                        kr,gp,tmp,end,static_cast<uint16_t>((start+end)/2));
                    const uint32_t off=ScorePayload::kKMinus[b]/sizeof(float);
                    PutScore(payload[off],temp,prefix*D,pair,snapshot[off]);
                }
                if(liveOnly) {
                    if(livePadded>chunk.validRows) {const uint32_t a=chunk.validRows*D,n=(livePadded-chunk.validRows)*D;
                        AscendC::Duplicate(temp[a],0.0f,n);AscendC::Duplicate(kPlus[a],0.0f,n);}
                } else {AscendC::Duplicate(temp,0.0f,64*D);AscendC::Duplicate(kPlus,0.0f,64*D);}
                AscendC::PipeBarrier<PIPE_V>();
                asc_vf_call<Arch35::Detail::BuildPlusTail<CompilePolicy::useExp2>>(
                    (__ubuf__ bfloat16_t*)q.GetPhyAddr(),kr,gp,(__ubuf__ float*)bGate.GetPhyAddr(),
                    tmp,(__ubuf__ float*)kPlus.GetPhyAddr(),static_cast<uint16_t>(chunk.validRows));
                constexpr uint32_t qo=ScorePayload::kQPlus/sizeof(float),ko=ScorePayload::kKPlus/sizeof(float);
                PutScore(payload[qo],temp,livePadded*D,pair,snapshot[qo]);PutScore(payload[ko],kPlus,livePadded*D,pair,snapshot[ko]);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);
                return;
            }
        }
#endif
        const uint32_t active=CeilDiv(chunk.validRows,16);
        constexpr float lo=Domain::StoredBound(ExpDomain::kV1Bf16LowerBase2);
        constexpr float hi=Domain::StoredBound(ExpDomain::kV1Bf16UpperBase2);
        for(uint32_t band=0;band<4;++band) {
            const uint32_t prefix=16*(band+1);
            AscendC::Duplicate(temp,0.0F,prefix*Shape::kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
            if(band<active) {
                const uint32_t end=chunk.validRows<prefix?chunk.validRows:prefix;
                const uint32_t mid=(band*16+end)/2;
                for(uint32_t row=0;row<end;row+=7) {
                    const uint32_t rows=end-row<7?end-row:7, count=rows*Shape::kHeadDim;
                    SubRowMinusTile(factor,g[mid*Shape::kHeadDim],g[row*Shape::kHeadDim],rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Maxs(factor,factor,lo,count);AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(factor,factor,hi,count);AscendC::PipeBarrier<PIPE_V>();
                    if constexpr(Domain::useExp2) {AscendC::Muls(factor,factor,Domain::expInputScale,count);AscendC::PipeBarrier<PIPE_V>();}
                    AscendC::Exp(factor,factor,count);AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(stage,k[row*Shape::kHeadDim],AscendC::RoundMode::CAST_NONE,count);AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(temp[row*Shape::kHeadDim],stage,factor,count);AscendC::PipeBarrier<PIPE_V>();
                }
            }
            PutScore(payload[ScorePayload::kKMinus[band]/sizeof(float)],temp,prefix*Shape::kHeadDim,pair,
                     snapshot[ScorePayload::kKMinus[band]/sizeof(float)]);
        }
        if (args_.tiling.forwardOnly) {
            // w_gate is first loaded in S6. During S1 this region can
            // hold Kplus alongside Qplus, so each tile computes Exp once.
            auto kPlus = ub[Arch22Ub::kWriteGate].template ReinterpretCast<float>();
            constexpr uint32_t matrixElements = Shape::kChunkRows * Shape::kHeadDim;
            AscendC::Duplicate(temp, 0.0F, matrixElements);
            AscendC::Duplicate(kPlus, 0.0F, matrixElements);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t band = 0; band < active; ++band) {
                const uint32_t begin = band * 16;
                const uint32_t end = chunk.validRows < begin + 16 ? chunk.validRows : begin + 16;
                const uint32_t mid = (begin + end) / 2;
                for (uint32_t row = begin; row < end; row += 7) {
                    const uint32_t rows = end - row < 7 ? end - row : 7;
                    const uint32_t count = rows * Shape::kHeadDim;
                    const uint32_t offset = row * Shape::kHeadDim;
                    ComputePlusFactor(factor, g[offset], g[mid * Shape::kHeadDim], rows);
                    AscendC::Cast(stage, q[offset], AscendC::RoundMode::CAST_NONE, count);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(temp[offset], stage, factor, count);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(stage, k[offset], AscendC::RoundMode::CAST_NONE, count);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(stage, stage, bGate[offset], count);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(kPlus[offset], stage, factor, count);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            PutScore(payload[ScorePayload::kQPlus / sizeof(float)], temp,
                     matrixElements, pair, snapshot[ScorePayload::kQPlus / sizeof(float)]);
            PutScore(payload[ScorePayload::kKPlus / sizeof(float)], kPlus,
                     matrixElements, pair, snapshot[ScorePayload::kKPlus / sizeof(float)]);
        } else {
            for(uint32_t operand=0;operand<2;++operand) {
                AscendC::Duplicate(temp,0.0F,Shape::kChunkRows*Shape::kHeadDim);AscendC::PipeBarrier<PIPE_V>();
                for(uint32_t band=0;band<active;++band) {
                    const uint32_t begin=band*16,end=chunk.validRows<begin+16?chunk.validRows:begin+16,mid=(begin+end)/2;
                    for(uint32_t row=begin;row<end;row+=7) {
                        const uint32_t rows=end-row<7?end-row:7,count=rows*Shape::kHeadDim;
                        ComputePlusFactor(factor, g[row*Shape::kHeadDim], g[mid*Shape::kHeadDim], rows);
                        if(operand==0) AscendC::Cast(stage,q[row*Shape::kHeadDim],AscendC::RoundMode::CAST_NONE,count);
                        else AscendC::Cast(stage,k[row*Shape::kHeadDim],AscendC::RoundMode::CAST_NONE,count);
                        AscendC::PipeBarrier<PIPE_V>();
                        if(operand==1) {AscendC::Mul(stage,stage,bGate[row*Shape::kHeadDim],count);AscendC::PipeBarrier<PIPE_V>();}
                        AscendC::Mul(temp[row*Shape::kHeadDim],stage,factor,count);AscendC::PipeBarrier<PIPE_V>();
                    }
                }
                const uint32_t offset=operand==0?ScorePayload::kQPlus:ScorePayload::kKPlus;
                PutScore(payload[offset/sizeof(float)],temp,Shape::kChunkRows*Shape::kHeadDim,pair,snapshot[offset/sizeof(float)]);
            }
        }
        auto trace=ub[Arch22Ub::kSharedG].template ReinterpretCast<uint32_t>();
        if(args_.tiling.stopStage!=7) {
            const uint32_t fields[8]={0x47444E32U,coreCount_,workgroup_,aiv_,currentWork_,chunk.globalChunk,slotUseCount_,0xFU};
            for(uint32_t i=0;i<8;++i) AscendC::Duplicate(trace[8*i],fields[i],8);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
            AscendC::GlobalTensor<uint32_t> dst;
            dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(args_.workspace+traceBase));
            AscendC::DataCopy(dst[(static_cast<uint64_t>(currentWork_)*2+aiv_)*64],trace,64);
            // D64 reuses sharedG for the next gate zero-fill. Complete this
            // trace read before that Vector write can reuse the UB region.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);
    }

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
    __aicore__ inline void StageV1FullChunk(AscendC::LocalTensor<bfloat16_t> q,
        AscendC::LocalTensor<bfloat16_t> k, AscendC::LocalTensor<float> g,
        AscendC::LocalTensor<float> b, AscendC::LocalTensor<float> temp,
        AscendC::LocalTensor<float> kPlus, AscendC::GlobalTensor<float> payload,
        AscendC::GlobalTensor<float> snapshot, uint32_t pair, uint32_t localHead)
    {
        auto kRows = (__ubuf__ bfloat16_t *)k.GetPhyAddr();
        auto gate = (__ubuf__ float *)g.GetPhyAddr();
        auto score = (__ubuf__ float *)temp.GetPhyAddr();
        // The W-gate scratch is dead until BuildPlus. Alternate it with
        // the original K-minus temp: a producing VF can overlap the prior
        // DMA, without overwriting either live source. Same GM planes & math.
        const bool twoMinus = !CompilePolicy::fp16 && CompilePolicy::useExp2 &&
            CompilePolicy::gateMode == GateMode::SafeSigmoid && args_.tiling.lowerBound >= -5.0F &&
            args_.tiling.stopStage == 7 && UseA5FourHeadPipeline(args_.tiling);
        if (twoMinus) {
            const bool privateL1 = DirectMinusLaunch<CompilePolicy>(args_.tiling);
            for (uint16_t band = 0; band < Shape::kSubChunkCount; ++band) {
                const uint32_t bank = band & 1U;
                if (band >= 2) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[bank]);
                }
                auto dst = bank == 0 ? temp : kPlus;
                const uint16_t prefix = Shape::kPrefixRows[band];
                if (privateL1) {
                    asc_vf_call<Arch35::Detail::BuildKMinusNz<CompilePolicy::useExp2>>(
                        kRows, gate, (__ubuf__ float *)dst.GetPhyAddr(), prefix);
                } else {
                    asc_vf_call<Arch35::Detail::BuildKMinus<CompilePolicy::useExp2>>(
                        kRows, gate, (__ubuf__ float *)dst.GetPhyAddr(), prefix);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[bank]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[bank]);
                const uint32_t off = ScorePayload::kKMinus[band] / sizeof(float);
                if (privateL1) {
                    AscendC::LocalTensor<float> slab(AscendC::TPosition::A1,
                        DirectMinusByte(localHead, band), prefix * Shape::kHeadDim);
                    AscendC::DataCopy(slab, dst,
                        AscendC::DataCopyParams(1, static_cast<uint16_t>(prefix * 16), 0, 0));
                } else {
                    AscendC::DataCopy(payload[off], dst, prefix * Shape::kHeadDim);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[bank]);
            }
            // BuildPlus writes both UB regions; both final reads must have
            // drained before it starts. Return with no outstanding event.
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[1]);
        } else {
            for (uint16_t band = 0; band < Shape::kSubChunkCount; ++band) {
                const uint16_t prefix = Shape::kPrefixRows[band];
                asc_vf_call<Arch35::Detail::BuildKMinus<CompilePolicy::useExp2>>(
                    kRows, gate, score, prefix);
                const uint32_t offset = ScorePayload::kKMinus[band] / sizeof(float);
                PutScore(payload[offset], temp, prefix * Shape::kHeadDim, pair, snapshot[offset]);
            }
        }
        asc_vf_call<Arch35::Detail::BuildPlus<CompilePolicy::useExp2>>(
            (__ubuf__ bfloat16_t *)q.GetPhyAddr(), kRows, gate,
            (__ubuf__ float *)b.GetPhyAddr(), score, (__ubuf__ float *)kPlus.GetPhyAddr());
        constexpr uint32_t elements = Shape::kChunkRows * Shape::kHeadDim;
        constexpr uint32_t qOffset = ScorePayload::kQPlus / sizeof(float);
        constexpr uint32_t kOffset = ScorePayload::kKPlus / sizeof(float);
        PutScore(payload[qOffset], temp, elements, pair, snapshot[qOffset]);
        PutScore(payload[kOffset], kPlus, elements, pair, snapshot[kOffset]);
    }
#endif

    __aicore__ inline void ComputePlusFactor(AscendC::LocalTensor<float> factor,
        AscendC::LocalTensor<float> g, AscendC::LocalTensor<float> reference,
        uint32_t rows)
    {
        const uint32_t count = rows * Shape::kHeadDim;
        constexpr float lo = Domain::StoredBound(ExpDomain::kV1Bf16LowerBase2);
        constexpr float hi = Domain::StoredBound(ExpDomain::kV1Bf16UpperBase2);
        SubTileMinusRow(factor, g, reference, rows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(factor, factor, lo, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(factor, factor, hi, count);
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (Domain::useExp2) {
            AscendC::Muls(factor, factor, Domain::expInputScale, count);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Exp(factor, factor, count);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PutScore(AscendC::GlobalTensor<float> dst,
        AscendC::LocalTensor<float> src,uint32_t count,uint32_t pair,
        AscendC::GlobalTensor<float> snapshot)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::DataCopy(dst,src,count);
        if(args_.tiling.stopStage!=7) AscendC::DataCopy(snapshot,src,count);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
    }

    __aicore__ inline void StageV3(const ChunkRange &chunk, uint32_t valueHead,
                                   uint32_t localHead, uint32_t pair)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);
        const bool kept = ResidentQK(chunk);
        const uint32_t base = kept ? kResidentG : Arch22Ub::kPrivateBase[pair];
        auto ub = ubBuf_.Get<uint8_t>();
        auto raw = ub[kept ? A5RawScoreOffset(args_.tiling, localHead) : base + Arch22Ub::kV3CompactRaw].template ReinterpretCast<float>();
        auto aqk = ub[base + Arch22Ub::kV3Aqk].template ReinterpretCast<DataT>();
        auto lkk = ub[base + Arch22Ub::kV3Lkk].template ReinterpretCast<float>();
        auto b = ub[base + Arch22Ub::kV3B].template ReinterpretCast<float>();
        auto x0 = ub[base + Arch22Ub::kV3X0].template ReinterpretCast<float>();
        auto x1 = ub[base + Arch22Ub::kV3X1].template ReinterpretCast<float>();
        auto negX1 = ub[base + Arch22Ub::kV3NegX1].template ReinterpretCast<float>();
        auto akkPack = ub[base + Arch22Ub::kV3AkkPack]
                           .template ReinterpretCast<DataT>();
        const uint64_t slot = PrepareSlotBase(args_.tiling, workgroup_, localHead);
        const uint32_t active = CeilDiv(chunk.validRows, Shape::kSubChunkRows);
        uint32_t compactElements = 0;
        for (uint32_t s = 0; s < active; ++s) {
            const uint32_t remaining =
                chunk.validRows - s * Shape::kSubChunkRows;
            const uint32_t rows = remaining < Shape::kSubChunkRows
                                      ? remaining
                                      : Shape::kSubChunkRows;
            const uint32_t bandElements =
                2 * rows * Shape::kPrefixRows[s];
            compactElements += bandElements;
        }
        AscendC::GlobalTensor<float> rawScoreRelay;
        rawScoreRelay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kArch22CubeRelay),
            Workspace::kArch22RawScoreBytes / sizeof(float));
        // C2 按四段连续写入独占 relay；尾 band 只包含有效行。
        // The C2 ready flag already precedes V3's MTE2-to-V fence. Keep
        // that fence for both the direct UB and the GM relay paths.
        if (resetRisk_) {
            rawScoreRelay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                args_.workspace + slot + Workspace::kArch22RhsKBetaG));
        }
        const bool tailMail=CompilePolicy::useExp2 && !CompilePolicy::fp16 && CompilePolicy::gateMode==GateMode::SafeSigmoid && UseA5FourHeadPipeline(args_.tiling) && args_.tiling.lowerBound>=-5.0F && chunk.validRows>0 && chunk.validRows<64;
        if (resetRisk_ || (!UseA5FullChunkForward(args_.tiling, chunk) && !tailMail)) {
            AscendC::DataCopy(raw, rawScoreRelay, compactElements);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReady_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReady_[pair]);
        if (kept) {
            // V3 uses [80,112) KiB plus its own ScoreReady mailbox.
            // MTE2 loads W [48,80) and V [216,232) during inversion.
            // V6 waits for this stream after loading G to [80,112).
            const uint32_t gap = args_.tiling.inputSequenceMajor ?
                (args_.tiling.valueHeadNum - 1) * args_.tiling.headDim : 0;
            auto earlyW = ub[kResidentW].template ReinterpretCast<float>();
            auto earlyV = ub[kResidentV].template ReinterpretCast<DataT>();
            LoadRows128(earlyW, wGateGm_, RawGateInputOffset(args_.tiling, chunk, valueHead),
                        chunk.validRows, gap * sizeof(float));
            LoadRows128(earlyV, vGm_, ValueInputOffset(args_.tiling, chunk, valueHead),
                        chunk.validRows, gap * sizeof(DataT));
        }
        // Same private ticket and ScoreReady as the full route. FIX publishes padded last band;
        // copy valid Q and K rows into the existing compact V3 input, excluding padding.
        if (tailMail && !resetRisk_) {
            auto box=ub[A5RawScoreOffset(args_.tiling,localHead)].template ReinterpretCast<float>();
            const uint32_t band=active-1, n=16*active, rows=chunk.validRows-16*band;
            const uint32_t start=16*16*band*active;
            if (rows==16) {
                AscendC::DataCopy(raw,box,compactElements);
            } else {
                AscendC::DataCopy(raw,box,start+rows*n);
                AscendC::DataCopy(raw[start+rows*n],box[start+16*n],rows*n);
            }
            AscendC::PipeBarrier<PIPE_V>();
        } else if (UseA5FourHeadPipeline(args_.tiling) && UseA5FullChunkForward(args_.tiling,chunk)) {
            auto mailbox = ub[A5RawScoreOffset(args_.tiling, localHead)]
                               .template ReinterpretCast<float>();
            if (!kept) {
                AscendC::DataCopy(raw, mailbox, compactElements);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        if constexpr (!CompilePolicy::fp16) {
          if(UseA5FourHeadPipeline(args_.tiling) && chunk.validRows>0 && chunk.validRows<=16) {
            auto shortBf=ub[base+Arch22Ub::kV3X0].template ReinterpretCast<bfloat16_t>();
            asc_vf_call<Arch35::Detail::InvertOneShortLeaf>((__ubuf__ float*)raw.GetPhyAddr(),
                (__ubuf__ bfloat16_t*)aqk.GetPhyAddr(),(__ubuf__ float*)lkk.GetPhyAddr(),
                (__ubuf__ bfloat16_t*)shortBf.GetPhyAddr(),args_.tiling.scale,static_cast<uint16_t>(chunk.validRows));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
            const uint64_t out=AOutputOffset(args_.tiling,chunk,valueHead);
            AscendC::DataCopy(aqkGm_[out],aqk,chunk.validRows*64);
            AscendC::DataCopy(akkGm_[out],shortBf,chunk.validRows*64);
            // BI: short BF16 C7 directly reads the just-published public Akk.
            // No private FP32 inverse reader exists in this <=16 CG4 case.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);return;
          }
          if(UseA5FourHeadPipeline(args_.tiling) && chunk.validRows>16) {
            // raw 0xD000..0x11000, lkk 0x2000..0x6000, public BF16 temporary
            // 0x9000..0xB000 (otherwise x0/x1), Aqk 0..0x2000: all disjoint.
            auto panelBf=ub[kept ? 104 * 1024 : base+Arch22Ub::kV3X0].template ReinterpretCast<bfloat16_t>();
            if(chunk.validRows==64) {
              if (kept) {
                asc_vf_call<Arch35::Detail::InvertFourPanels<true>>((__ubuf__ float*)raw.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)aqk.GetPhyAddr(),(__ubuf__ float*)lkk.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)panelBf.GetPhyAddr(),(__ubuf__ float*)raw[4096].GetPhyAddr(),args_.tiling.scale);
              } else {
                asc_vf_call<Arch35::Detail::InvertFourPanels<false>>((__ubuf__ float*)raw.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)aqk.GetPhyAddr(),(__ubuf__ float*)lkk.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)panelBf.GetPhyAddr(),(__ubuf__ float*)ub[base+Arch22Ub::kV3Leaf0].GetPhyAddr(),args_.tiling.scale);
              }
            } else if(chunk.validRows<=32) {
            asc_vf_call<Arch35::Detail::InvertTwoPanelsTail>((__ubuf__ float*)raw.GetPhyAddr(),
                (__ubuf__ bfloat16_t*)aqk.GetPhyAddr(),(__ubuf__ float*)lkk.GetPhyAddr(),
                (__ubuf__ bfloat16_t*)panelBf.GetPhyAddr(),(__ubuf__ float*)ub[base+Arch22Ub::kV3Leaf0].GetPhyAddr(),args_.tiling.scale,static_cast<uint16_t>(chunk.validRows));
            } else if(chunk.validRows<=48) {
            asc_vf_call<Arch35::Detail::InvertThreePanelsTail>((__ubuf__ float*)raw.GetPhyAddr(),
                (__ubuf__ bfloat16_t*)aqk.GetPhyAddr(),(__ubuf__ float*)lkk.GetPhyAddr(),
                (__ubuf__ bfloat16_t*)panelBf.GetPhyAddr(),(__ubuf__ float*)ub[base+Arch22Ub::kV3Leaf0].GetPhyAddr(),args_.tiling.scale,static_cast<uint16_t>(chunk.validRows));
            } else {
            asc_vf_call<Arch35::Detail::InvertFourPanelsTail>((__ubuf__ float*)raw.GetPhyAddr(),
                (__ubuf__ bfloat16_t*)aqk.GetPhyAddr(),(__ubuf__ float*)lkk.GetPhyAddr(),
                (__ubuf__ bfloat16_t*)panelBf.GetPhyAddr(),(__ubuf__ float*)ub[base+Arch22Ub::kV3Leaf0].GetPhyAddr(),args_.tiling.scale,static_cast<uint16_t>(chunk.validRows));
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
            const uint64_t out=AOutputOffset(args_.tiling,chunk,valueHead);
            AscendC::DataCopy(aqkGm_[out],aqk,chunk.validRows*64);
            AscendC::DataCopy(akkGm_[out],panelBf,chunk.validRows*64);
            AscendC::GlobalTensor<float> panelGm;
            panelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+slot+Workspace::kArch22AkkFp32));
            AscendC::DataCopy(panelGm,raw,chunk.validRows<=32?2048:(chunk.validRows<=48?3072:4096));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);
            return;
          }
        }
#endif
        // 本 Stage 一次完成因果 mask、scale、beta 和两个 32x32 叶逆，
        // 生成 Aqk/B/X0/X1/negX1/稳定 Akk；negX1 供 C5 做普通 Mmad。
        // Leaf0 区在 V3 内不被其它 buffer 使用，借给 Gather 的偏移表。
        auto coeffOffsetInt =
            ub[base + Arch22Ub::kV3Leaf0].template ReinterpretCast<int32_t>();
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        if constexpr (!CompilePolicy::fp16) {
            if (UseA5FullChunkForward(args_.tiling, chunk)) {
                asc_vf_call<Arch35::Detail::InvertScore<false>>(
                    (__ubuf__ float *)raw.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)aqk.GetPhyAddr(),
                    (__ubuf__ float *)lkk.GetPhyAddr(),
                    (__ubuf__ float *)b.GetPhyAddr(),
                    (__ubuf__ float *)x0.GetPhyAddr(),
                    (__ubuf__ float *)x1.GetPhyAddr(),
                    (__ubuf__ float *)negX1.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)akkPack.GetPhyAddr(), args_.tiling.scale, static_cast<uint16_t>(Shape::kChunkRows));
            } else if (UseA5PreparePipeline(args_.tiling) && !resetRisk_ &&
                       CompilePolicy::gateMode == GateMode::SafeSigmoid &&
                       args_.tiling.lowerBound >= -5.0F && chunk.validRows > 0 &&
                       chunk.validRows < Shape::kChunkRows) {
                asc_vf_call<Arch35::Detail::InvertScore<true>>(
                    (__ubuf__ float *)raw.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)aqk.GetPhyAddr(),
                    (__ubuf__ float *)lkk.GetPhyAddr(),
                    (__ubuf__ float *)b.GetPhyAddr(),
                    (__ubuf__ float *)x0.GetPhyAddr(),
                    (__ubuf__ float *)x1.GetPhyAddr(),
                    (__ubuf__ float *)negX1.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)akkPack.GetPhyAddr(), args_.tiling.scale, static_cast<uint16_t>(chunk.validRows));
            } else {
                V3Vf(raw, aqk, lkk, b, x0, x1, negX1, akkPack,
                     coeffOffsetInt, chunk.validRows, args_.tiling.scale);
            }
        } else
#endif
        {
            V3Vf(raw, aqk, lkk, b, x0, x1, negX1, akkPack,
                 coeffOffsetInt, chunk.validRows, args_.tiling.scale);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::DataCopy(aqkGm_[AOutputOffset(args_.tiling, chunk, valueHead)],
                          aqk, chunk.validRows * Shape::kChunkRows);
        // C4 固定读取完整 64x64 矩阵，因此补零后的中转矩阵始终写入
        // 工作空间；公开 Akk 只有 T 行，尾 chunk 只能写有效行。
        AscendC::GlobalTensor<DataT> akkRelay;
        akkRelay.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(
            args_.workspace + slot + Workspace::kPayload + Workspace::kAkk));
        AscendC::DataCopy(akkRelay, akkPack,
                          Shape::kChunkRows * Shape::kChunkRows);
        if constexpr (CompilePolicy::outputAkk) {
            const uint64_t outputOffset =
                AOutputOffset(args_.tiling, chunk, valueHead);
            const uint32_t topRows = chunk.validRows < 32
                                         ? chunk.validRows
                                         : 32;
            AscendC::DataCopyPad(
                akkGm_[outputOffset], akkPack,
                AscendC::DataCopyExtParams{
                    1, static_cast<uint32_t>(
                           topRows * Shape::kChunkRows * sizeof(DataT)),
                    0, 0, 0});
            if (chunk.validRows > 32) {
                const uint32_t bottomRows = chunk.validRows - 32;
                constexpr uint32_t kBottomRightOffset =
                    32 * Shape::kChunkRows + 32;
                AscendC::DataCopyPad(
                    akkGm_[outputOffset + kBottomRightOffset],
                    akkPack[kBottomRightOffset],
                    AscendC::DataCopyExtParams{
                        static_cast<uint16_t>(bottomRows),
                        32 * sizeof(DataT), 2, 64, 0});
            }
        }
        if (chunk.validRows > 32) {
            AscendC::GlobalTensor<float> payload;
            payload.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                args_.workspace + slot + Workspace::kPayload));
            AscendC::DataCopy(payload[Workspace::kX0 / sizeof(float)], x0, 1024);
            AscendC::DataCopy(payload[Workspace::kNegX1 / sizeof(float)], negX1, 1024);
            AscendC::DataCopy(payload[Workspace::kB / sizeof(float)], b, 1024);
        }
        AscendC::GlobalTensor<float> snapshot;
        if(args_.tiling.stopStage!=7) {
            const uint64_t base=static_cast<uint64_t>(coreCount_)*Workspace::kArch22WorkgroupStride+
                static_cast<uint64_t>(TotalWorkItems(args_.tiling))*(512+2*Shape::kScorePayloadBytes+2*Workspace::kArch22RawScoreBytes);
            snapshot.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+base+
                (static_cast<uint64_t>(currentWork_)*2+aiv_)*0x7000));
            AscendC::DataCopy(snapshot,x0,1024);
            AscendC::DataCopy(snapshot[1024],negX1,1024);
            AscendC::DataCopy(snapshot[2048],b,1024);
        }
        // 公开 Akk 的 BF16 store 完成后，复用已死亡的 raw score 区构造内部 FP32 Akk。
        // [0xD000,0x11000) 位于当前 private slot 内，不覆盖 x0/x1。
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
        auto akkFp32 = ub[base + Arch22Ub::kV3CompactRaw].template ReinterpretCast<float>();
        AscendC::Duplicate(akkFp32, 0.0f, 4096);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopy(akkFp32, x0, AscendC::DataCopyParams(32, 4, 0, 4));
        AscendC::DataCopy(akkFp32[32 * 64 + 32], x1,
                          AscendC::DataCopyParams(32, 4, 0, 4));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::GlobalTensor<float> akkFp32Relay;
        akkFp32Relay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kArch22AkkFp32));
        AscendC::DataCopy(akkFp32Relay, akkFp32, 4096);
        if(args_.tiling.stopStage!=7) AscendC::DataCopy(snapshot[3072],akkFp32,4096);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);
    }

    __aicore__ inline void StageV6(const ChunkRange &chunk, uint32_t valueHead,
                                   uint32_t localHead, uint32_t pair)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);
        const uint32_t base = Arch22Ub::kPrivateBase[pair];
        auto ub = ubBuf_.Get<uint8_t>();
        const bool kept = ResidentQK(chunk);
        const bool second = kept && A5PrepareSignal::LocalSlot(localHead) == 1;
        auto qg = ub[second ? kResidentQ1 : base + Arch22Ub::kV6Qg].template ReinterpretCast<DataT>();
        auto qgScaled = ub[kept ? kResidentG : Arch22Ub::kV6QgScaled].template ReinterpretCast<DataT>();
        auto kg = ub[second ? kResidentK1 : base + Arch22Ub::kV6Kg].template ReinterpretCast<DataT>();
        auto vBeta = ub[kept ? kResidentV : base + Arch22Ub::kV6VBeta].template ReinterpretCast<DataT>();
        auto g = ub[kept ? kResidentG : Arch22Ub::kSharedG].template ReinterpretCast<float>();
        auto scratch = ub[Arch22Ub::kSharedScratch].template ReinterpretCast<float>();
        auto bGate=ub[second ? Arch22Ub::kWriteGate : EraseGateOffset(localHead)].template ReinterpretCast<float>();
        auto wGate=ub[kept ? kResidentW : Arch22Ub::kWriteGate].template ReinterpretCast<float>();
        const uint64_t slot = PrepareSlotBase(args_.tiling, workgroup_, localHead);
        AscendC::GlobalTensor<DataT> qhat;
        AscendC::GlobalTensor<DataT> khat;
        qhat.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.workspace + slot + Workspace::kQHat));
        khat.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.workspace + slot + Workspace::kKHat));
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (!kept && !dualTile_) {
#else
        if (!kept) {
#endif
            AscendC::DataCopy(qg, qhat, chunk.validRows * Shape::kHeadDim);
            AscendC::DataCopy(kg, khat, chunk.validRows * Shape::kHeadDim);
        }
        const uint32_t vectorGateGap=args_.tiling.inputSequenceMajor?
            (args_.tiling.valueHeadNum-1)*args_.tiling.headDim*sizeof(float):0;
        const uint64_t gateOffset = RawGateInputOffset(args_.tiling, chunk, valueHead);
        if (!kept) {
            LoadRows128(wGate, wGateGm_, gateOffset, chunk.validRows, vectorGateGap);
        }
        const bool fullA5 = UseA5FullChunkForward(args_.tiling, chunk);
        // Both slots retain their erase gate. The shared running gate is
        // restored from gk while C4/C5 consume the slot's V3 outputs.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (!dualTile_) {
#else
        if (!fullA5 || UseA5FourHeadPipeline(args_.tiling)) {
#endif
            LoadRows128(g, gkGm_, HeadTensorOffset(args_.tiling, chunk, valueHead,
                        args_.tiling.headDim), chunk.validRows, 0);
        }
        const uint32_t vStride=args_.tiling.inputSequenceMajor?
            (args_.tiling.valueHeadNum-1)*args_.tiling.headDim*sizeof(DataT):0;
        if (!kept) {
            LoadRows128(vBeta,vGm_,ValueInputOffset(args_.tiling,chunk,valueHead),chunk.validRows,vStride);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReady_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReady_[pair]);
        AscendC::GlobalTensor<float> kBetaRelay;
        AscendC::GlobalTensor<float> vBetaRelay;
        kBetaRelay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kArch22RhsKBetaG));
        vBetaRelay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kArch22RhsVBeta));
        AscendC::GlobalTensor<float> kSnapshot,vSnapshot;
        const uint64_t debugBase=static_cast<uint64_t>(coreCount_)*Workspace::kArch22WorkgroupStride+
            static_cast<uint64_t>(TotalWorkItems(args_.tiling))*(512+2*Shape::kScorePayloadBytes+2*Workspace::kArch22RawScoreBytes+2*0x7000+2*0x1000)+
            (static_cast<uint64_t>(currentWork_)*2+aiv_)*0x10000;
        kSnapshot.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+debugBase));
        vSnapshot.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+debugBase+0x8000));
        bool builtRhs = false;
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        if constexpr (!CompilePolicy::fp16) {
            const bool tailRhs=UseA5PreparePipeline(args_.tiling) && chunk.validRows>0 && chunk.validRows<64 &&
                CompilePolicy::gateMode==GateMode::SafeSigmoid && args_.tiling.lowerBound>=-5.0F;
            if (UseA5FourHeadPipeline(args_.tiling) && chunk.validRows > 0 && chunk.validRows < 64 && CompilePolicy::gateMode == GateMode::SafeSigmoid && args_.tiling.lowerBound >= -5.0F && !resetRisk_) {
                asc_vf_call<Arch35::Detail::BuildTailFlaBfRhs<CompilePolicy::useExp2>>(
                    (__ubuf__ bfloat16_t *)qg.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)kg.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)vBeta.GetPhyAddr(), (__ubuf__ float *)g.GetPhyAddr(),
                    (__ubuf__ float *)bGate.GetPhyAddr(), (__ubuf__ float *)wGate.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)qgScaled.GetPhyAddr(), args_.tiling.scale, static_cast<uint16_t>(chunk.validRows));
                    AscendC::GlobalTensor<bfloat16_t> kbf,vbf;
                    kbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args_.workspace+slot+Workspace::kArch22RhsKBetaG));
                    vbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args_.workspace+slot+Workspace::kArch22RhsVBeta));
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
                    AscendC::DataCopy(kbf,qg.template ReinterpretCast<bfloat16_t>(),(((chunk.validRows+15)/16)*16)*128);
                    AscendC::DataCopy(vbf,vBeta.template ReinterpretCast<bfloat16_t>(),(((chunk.validRows+15)/16)*16)*128);
                builtRhs = true;
            } else if (tailRhs && !resetRisk_) {
                asc_vf_call<Arch35::Detail::BuildFullRhs<CompilePolicy::useExp2,true>>(
                    (__ubuf__ bfloat16_t *)qg.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)kg.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)vBeta.GetPhyAddr(), (__ubuf__ float *)g.GetPhyAddr(),
                    (__ubuf__ float *)bGate.GetPhyAddr(), (__ubuf__ float *)wGate.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)qgScaled.GetPhyAddr(), args_.tiling.scale,static_cast<uint16_t>(chunk.validRows));
                const uint32_t elements=(chunk.validRows>32?64u:32u)*Shape::kHeadDim;
                StoreRhsFp32(kBetaRelay, bGate, elements, pair, kSnapshot);
                StoreRhsFp32(vBetaRelay, wGate, elements, pair, vSnapshot);
                builtRhs = true;
            } else if (fullA5 && !resetRisk_) {
                if (UseA5FourHeadPipeline(args_.tiling) && chunk.validRows==64) {
                asc_vf_call<Arch35::Detail::BuildFlaBfRhs<CompilePolicy::useExp2>>(
                    (__ubuf__ bfloat16_t *)qg.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)kg.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)vBeta.GetPhyAddr(), (__ubuf__ float *)g.GetPhyAddr(),
                    (__ubuf__ float *)bGate.GetPhyAddr(), (__ubuf__ float *)wGate.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)qgScaled.GetPhyAddr(), args_.tiling.scale);
                    AscendC::GlobalTensor<bfloat16_t> kbf,vbf;
                    kbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args_.workspace+slot+Workspace::kArch22RhsKBetaG));
                    vbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args_.workspace+slot+Workspace::kArch22RhsVBeta));
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
                    AscendC::DataCopy(kbf,qg.template ReinterpretCast<bfloat16_t>(),64*128);
                    AscendC::DataCopy(vbf,vBeta.template ReinterpretCast<bfloat16_t>(),64*128);
                } else {
                asc_vf_call<Arch35::Detail::BuildFullRhs<CompilePolicy::useExp2,false>>(
                    (__ubuf__ bfloat16_t *)qg.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)kg.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)vBeta.GetPhyAddr(), (__ubuf__ float *)g.GetPhyAddr(),
                    (__ubuf__ float *)bGate.GetPhyAddr(), (__ubuf__ float *)wGate.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)qgScaled.GetPhyAddr(), args_.tiling.scale,64);
                constexpr uint32_t elements = Shape::kChunkRows * Shape::kHeadDim;
                StoreRhsFp32(kBetaRelay, bGate, elements, pair, kSnapshot);
                StoreRhsFp32(vBetaRelay, wGate, elements, pair, vSnapshot);
                }
                builtRhs = true;
            }
        }
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (dualTile_) {
            // V6 uses V in [0x8000,0xC000). Both score matrices have
            // retired; [0xC000,0x12000) can hold two FP32 blocks of 24 rows.
            static_assert(Arch22Ub::kV6KBetaG + 2 * 24 * Shape::kHeadDim * sizeof(float) ==
                          Arch22Ub::kPrivateBytes);
            auto largeScratch = ub[Arch22Ub::kV6KBetaG].template ReinterpretCast<float>();
            V6Vf(qg, qgScaled, kg, vBeta, g, bGate, wGate, largeScratch,
                 chunk.validRows, args_.tiling.scale, kBetaRelay, vBetaRelay,
                 pair, kSnapshot, vSnapshot, true);
            builtRhs = true;
        }
#endif
        if (!builtRhs) {
            V6Vf(qg, qgScaled, kg, vBeta, g, bGate, wGate, scratch,
                 chunk.validRows, args_.tiling.scale, kBetaRelay, vBetaRelay,
                 pair, kSnapshot, vSnapshot, fullA5);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        const uint64_t out =
            HeadTensorOffset(args_.tiling, chunk, valueHead, args_.tiling.headDim);
        // 完成共享与私有输出的 MTE3 读取后，才允许下一任务复用对应 UB。
        StoreRows128(qgScaledGm_,out,qgScaled,chunk.validRows);
        if constexpr (CompilePolicy::outputMode == OutputMode::Save) {
            if (!args_.tiling.forwardOnly) {
                StoreRows128(qgGm_,out,qg,chunk.validRows);
            }
        }
        StoreRows128(kgGm_,out,kg,chunk.validRows);
        // Also protect private Q/K: D64's next V0 zero-fills them on V,
        // which is not ordered by the existing MTE3_MTE2 input-DMA edge.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
        // 写侧加固（保守）：这两份 relay 马上会被 AIC 的 C7 跨核读回。只靠
        // ready 跨核 flag 时，MTE3 写缓冲/L2 里的数据可能还没对读侧可见，读侧
        // 就会拿到 relay 的旧内容（现场表现为单个 work item 的 U 整块错、同一
        // Stage 的 W 正常）。先把两份 relay clean 出去再放行下一步。
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(kBetaRelay);
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(vBetaRelay);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ioFree_[pair]);
        // 等待全部输出读完，同时保护共享 G 与下一次 D64 V0 的私有 Q/K 清零。
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
    }

    // 行广播二元运算：把 128 lane 的行张量广播到 rows 行。
    // fp32 一次 repeat 只有 64 lane，因此按低/高半行各下发一条指令，
    // 广播侧用 repeatStride=0，一次 replace 内 8 个 block 连续读取。
    __aicore__ inline void SubTileMinusRow(AscendC::LocalTensor<float> dst,
                                           AscendC::LocalTensor<float> tile,
                                           AscendC::LocalTensor<float> row,
                                           uint32_t rows)
    {
        const uint8_t rowStride =
            static_cast<uint8_t>(Shape::kHeadDim * sizeof(float) / 32);
        AscendC::Sub(dst, tile, row, 64, static_cast<uint8_t>(rows),
                     {1, 1, 1, rowStride, rowStride, 0});
        AscendC::Sub(dst[64], tile[64], row[64], 64,
                     static_cast<uint8_t>(rows),
                     {1, 1, 1, rowStride, rowStride, 0});
    }

    __aicore__ inline void SubRowMinusTile(AscendC::LocalTensor<float> dst,
                                           AscendC::LocalTensor<float> row,
                                           AscendC::LocalTensor<float> tile,
                                           uint32_t rows)
    {
        const uint8_t rowStride =
            static_cast<uint8_t>(Shape::kHeadDim * sizeof(float) / 32);
        AscendC::Sub(dst, row, tile, 64, static_cast<uint8_t>(rows),
                     {1, 1, 1, rowStride, 0, rowStride});
        AscendC::Sub(dst[64], row[64], tile[64], 64,
                     static_cast<uint8_t>(rows),
                     {1, 1, 1, rowStride, 0, rowStride});
    }

    __aicore__ inline void AddRowToTile(AscendC::LocalTensor<float> dst,
                                        AscendC::LocalTensor<float> tile,
                                        AscendC::LocalTensor<float> row,
                                        uint32_t rows)
    {
        const uint8_t rowStride =
            static_cast<uint8_t>(Shape::kHeadDim * sizeof(float) / 32);
        AscendC::Add(dst, tile, row, 64, static_cast<uint8_t>(rows),
                     {1, 1, 1, rowStride, rowStride, 0});
        AscendC::Add(dst[64], tile[64], row[64], 64,
                     static_cast<uint8_t>(rows),
                     {1, 1, 1, rowStride, rowStride, 0});
    }

    // 逐行标量缩放（fp32，行宽 128 lane = 两个 repeat）：
    // dataBlockStride 不支持 0，所以先把“每行 1 个 block”的 Brcb 展开
    // 复制成“每行 8 个相同 block”（正好填满一个 64 lane repeat），
    // 再用 repStride=8 让每个 repeat 取到自己那一行。
    __aicore__ inline void ReplicateRowScalarsToRepeat(
        AscendC::LocalTensor<float> dstTile,
        AscendC::LocalTensor<float> rowScalars, uint32_t rows)
    {
        for (uint8_t block = 0; block < 8; ++block) {
            AscendC::DataCopy(dstTile[8 * block], rowScalars,
                              AscendC::DataCopyParams(
                                  static_cast<uint16_t>(rows), 1, 0, 7));
        }
    }

    __aicore__ inline void MulTileByRowScalars(
        AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> tile,
        AscendC::LocalTensor<float> rowScalarRepeat, uint32_t rows)
    {
        const uint8_t rowStride =
            static_cast<uint8_t>(Shape::kHeadDim * sizeof(float) / 32);
        AscendC::Mul(dst, tile, rowScalarRepeat, 64,
                     static_cast<uint8_t>(rows),
                     {1, 1, 1, rowStride, rowStride, 8});
        AscendC::Mul(dst[64], tile[64], rowScalarRepeat, 64,
                     static_cast<uint8_t>(rows),
                     {1, 1, 1, rowStride, rowStride, 8});
    }

    // 单位下三角逆的右看消元：对 leafRows 阶单位下三角块求 X=(I+L)^-1。
    // 每轮需要“L 的第 k 列按行复制成 4 个 block”的系数张量。这里用带元素
    // 偏移的 Gather 直接从 lkk 取：dst 的第 j 行 32 个 lane 全取
    // lkk[lkkBase + (k+1+j)*rowStride + k]，等价于该列复制 4 个 block，
    // 一条指令替代原来的 1 次 DataCopy + 1 次 Brcb + 4 次 DataCopy。
    // 偏移张量与 k 无关（只随行变化），k 由 srcBaseAddr 吸收。
    __aicore__ inline void SolveLeafRightLooking(
        AscendC::LocalTensor<float> x, AscendC::LocalTensor<float> lkk,
        AscendC::LocalTensor<uint32_t> coeffOffset,
        AscendC::LocalTensor<float> coeffTile,
        AscendC::LocalTensor<float> prod, uint32_t leafRows, uint32_t lkkBase,
        uint32_t rowStride)
    {
        constexpr uint32_t kLeaf = 32;
        constexpr uint8_t kLeafRepStride =
            static_cast<uint8_t>(kLeaf * sizeof(float) / 32);
        for (uint32_t k = 0; k + 1 < leafRows; ++k) {
            const uint32_t rows = leafRows - k - 1;
            // (k+1+j)*rowStride + k = (lkkBase + (rowStride+1)*k) + rowStride*(j+1)
            const uint32_t baseElems = lkkBase + (rowStride + 1) * k;
            AscendC::Gather(coeffTile, lkk, coeffOffset,
                            static_cast<uint32_t>(baseElems * sizeof(float)),
                            rows * kLeaf);
            AscendC::PipeBarrier<PIPE_V>();
            // src0 用 repStride=0 反复读取 X[k,:]，src1 是逐行不同的系数，
            // dst 是 k 以下各行。
            AscendC::Mul(prod, x[k * kLeaf], coeffTile, kLeaf,
                         static_cast<uint8_t>(rows),
                         {1, 1, 1, kLeafRepStride, 0, kLeafRepStride});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(x[(k + 1) * kLeaf], x[(k + 1) * kLeaf], prod,
                         static_cast<int32_t>(rows * kLeaf));
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void V0Vf(
        AscendC::LocalTensor<DataT> q, AscendC::LocalTensor<DataT> k,
        AscendC::LocalTensor<float> qRstd, AscendC::LocalTensor<float> kRstd,
        AscendC::LocalTensor<GateT> gate, AscendC::LocalTensor<BetaT> beta,
        AscendC::LocalTensor<float> betaEff, AscendC::LocalTensor<float> dtBias,
        AscendC::LocalTensor<float> aLog, AscendC::LocalTensor<float> g,
        AscendC::LocalTensor<float> scratch,
        AscendC::LocalTensor<float> tileBuf, AscendC::LocalTensor<float> resetIncrements,
        uint32_t validRows, bool fullA5)
    {
        // Private forward-only branch; raw FP32 gate aliases shared g. The pack-wide
        // input-ready event already precedes this consumer; per-token prefix is unchanged.
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        if constexpr (CompilePolicy::normMode != QkNormMode::L2 &&
            CompilePolicy::gateMode==GateMode::SafeSigmoid && Domain::useExp2 &&
            std::is_same_v<GateT,float> && !CompilePolicy::fp16) {
            if (UseA5FourHeadPipeline(args_.tiling) && args_.tiling.forwardOnly &&
                args_.tiling.stopStage==7 && args_.aLog!=nullptr &&
                args_.tiling.lowerBound>=-5.0F && args_.tiling.lowerBound<0.0F &&
                validRows>0 && validRows<=Shape::kChunkRows) {
                resetRisk_=false;
                if(args_.tiling.hasDtBias) asc_vf_call<Arch35::Detail::SafeGateResident<true>>(
                    (__ubuf__ float*)g.GetPhyAddr(),(__ubuf__ float*)dtBias.GetPhyAddr(),
                    (__ubuf__ float*)aLog.GetPhyAddr(),(uint16_t)validRows,args_.tiling.lowerBound,Domain::stepScale);
                else asc_vf_call<Arch35::Detail::SafeGateResident<false>>(
                    (__ubuf__ float*)g.GetPhyAddr(),(__ubuf__ float*)dtBias.GetPhyAddr(),
                    (__ubuf__ float*)aLog.GetPhyAddr(),(uint16_t)validRows,args_.tiling.lowerBound,Domain::stepScale);
                if(validRows<Shape::kChunkRows) {
                    const uint32_t n=(Shape::kChunkRows-validRows)*Shape::kHeadDim;
                    AscendC::Duplicate(q[validRows*Shape::kHeadDim],static_cast<DataT>(0),n);
                    AscendC::Duplicate(k[validRows*Shape::kHeadDim],static_cast<DataT>(0),n);
                    AscendC::Duplicate(g[validRows*Shape::kHeadDim],0.0F,n);
                }
                return;
            }
        }
#endif
        const uint32_t count = validRows * Shape::kHeadDim;
        if constexpr (CompilePolicy::normMode == QkNormMode::L2) {
            // 每行按冻结语义执行 x * rsqrt(sum(x^2) + epsilon)。AR
            // ReduceSum 以 isReuseSource=true 调用，归约复用平方结果区；
            // 传入的临时区从 1 KiB 对齐地址开始，不额外占用 UB。
            uint32_t reduceShape[2] = {1, Shape::kHeadDim};
            for (uint32_t row = 0; row < validRows; ++row) {
                AscendC::Cast(scratch, q[row * Shape::kHeadDim],
                              AscendC::RoundMode::CAST_NONE, Shape::kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(scratch[Shape::kHeadDim], scratch, scratch,
                             Shape::kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
                    betaEff, scratch[Shape::kHeadDim],
                    scratch[2 * Shape::kHeadDim]
                        .template ReinterpretCast<uint8_t>(),
                    reduceShape, true);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(betaEff, betaEff, args_.tiling.epsilon, 1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sqrt(betaEff, betaEff, 1);
                auto qOne = scratch[3 * Shape::kHeadDim];
                AscendC::Duplicate(qOne, 1.0F, 1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Div(betaEff, qOne, betaEff, 1);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(scalarRead_);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(scalarRead_);
                const float qScale = betaEff.GetValue(0);
                qRstd.SetValue(row, qScale);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(scalarWrite_);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(scalarWrite_);
                AscendC::Muls(scratch, scratch, qScale, Shape::kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(q[row * Shape::kHeadDim], scratch,
                              AscendC::RoundMode::CAST_RINT, Shape::kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Cast(scratch, k[row * Shape::kHeadDim],
                              AscendC::RoundMode::CAST_NONE, Shape::kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(scratch[Shape::kHeadDim], scratch, scratch,
                             Shape::kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
                    betaEff, scratch[Shape::kHeadDim],
                    scratch[2 * Shape::kHeadDim]
                        .template ReinterpretCast<uint8_t>(),
                    reduceShape, true);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(betaEff, betaEff, args_.tiling.epsilon, 1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sqrt(betaEff, betaEff, 1);
                auto kOne = scratch[3 * Shape::kHeadDim];
                AscendC::Duplicate(kOne, 1.0F, 1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Div(betaEff, kOne, betaEff, 1);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(scalarRead_);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(scalarRead_);
                const float kScale = betaEff.GetValue(0);
                kRstd.SetValue(row, kScale);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(scalarWrite_);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(scalarWrite_);
                AscendC::Muls(scratch, scratch, kScale, Shape::kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(k[row * Shape::kHeadDim], scratch,
                              AscendC::RoundMode::CAST_RINT, Shape::kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            // 固定输出合同下 Identity 仍写确定值；反向关闭 L2Norm 时不会
            // 使用 rstd，但不能留下未初始化输出。
            AscendC::Duplicate(qRstd, 1.0F, validRows);
            AscendC::Duplicate(kRstd, 1.0F, validRows);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Compatibility coefficient for inherited downstream helpers. It is
        // constant one, never derived from either GDN2 gate and never exported.
        if (!args_.tiling.forwardOnly) {
            AscendC::Duplicate(betaEff, 1.0F, validRows);
        }

        if constexpr (std::is_same_v<GateT, float>) {
            AscendC::Adds(g, gate, 0.0F, count);
        } else {
            AscendC::Cast(g, gate, AscendC::RoundMode::CAST_NONE, count);
        }
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (CompilePolicy::gateMode != GateMode::PrecomputedStep) {
            float gateA = 1.0F;
            if (args_.aLog != nullptr) {
                // a_h = exp(A_log[h])，不能直接把 A_log 当成乘数。
                AscendC::Exp(aLog, aLog, 1);
                AscendC::PipeBarrier<PIPE_V>();
                gateA = ReadScalar(aLog, 0);
            }
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
            if constexpr (CompilePolicy::gateMode == GateMode::SafeSigmoid && Domain::useExp2 &&
                          std::is_same_v<GateT, float> && !CompilePolicy::fp16) {
                if (args_.tiling.forwardOnly && args_.tiling.stopStage == 7 &&
                    args_.tiling.lowerBound >= -5.0F && args_.tiling.lowerBound < 0.0F &&
                    validRows > 0 && validRows <= Shape::kChunkRows) {
                    resetRisk_ = false;
                    if (args_.tiling.hasDtBias) {
                        asc_vf_call<Arch35::Detail::SafeGatePrefix<true>>(
                            (__ubuf__ float *)g.GetPhyAddr(), (__ubuf__ float *)dtBias.GetPhyAddr(),
                            static_cast<uint16_t>(validRows), -gateA, args_.tiling.lowerBound, Domain::stepScale);
                    } else {
                        asc_vf_call<Arch35::Detail::SafeGatePrefix<false>>(
                            (__ubuf__ float *)g.GetPhyAddr(), (__ubuf__ float *)dtBias.GetPhyAddr(),
                            static_cast<uint16_t>(validRows), -gateA, args_.tiling.lowerBound, Domain::stepScale);
                    }
                    if (validRows < Shape::kChunkRows) {
                        const uint32_t n=(Shape::kChunkRows-validRows)*Shape::kHeadDim;
                        AscendC::Duplicate(q[validRows*Shape::kHeadDim],static_cast<DataT>(0),n);
                        AscendC::Duplicate(k[validRows*Shape::kHeadDim],static_cast<DataT>(0),n);
                        AscendC::Duplicate(g[validRows*Shape::kHeadDim],0.0F,n);
                    }
                    return;
                }
            }
#endif
            if (args_.tiling.hasDtBias) {
                // dtBias 是 [K] 行向量，整块广播下发，避免逐行一次 Add。
                AddRowToTile(g, g, dtBias, validRows);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if constexpr (!CompilePolicy::safeGate &&
                          CompilePolicy::gateMode == GateMode::Softplus) {
                // deltaG=-a*(max(x,0)+log(1+exp(-abs(x))))，其中
                // log1p(u)=Ln(1+u)+r/(1+u)，r=u-(fl(1+u)-1)。直接取 Ln(1+u)
                // 会把 1+u 的舍入按 1/u 放大（u=exp(-|x|) 越小越明显），双标杆
                // L1 下会超限，故用补偿项抵消。
                //
                // 两个 FP32 临时区只能落在共享 scratch 的前 7 KiB：scratch 之后
                // 紧邻第二份 private 槽（q/k/gate/kMinus/score），0x1F00 起又是
                // sequence-major 的 beta gather 偏移表，因此按 7 行一个 tile
                // 下发，与 V1Vf 使用同一段 scratch 的约定保持一致。
                const float factor = -gateA;
                constexpr uint32_t kLog1pRows = 7;
                constexpr uint32_t kLog1pElems = kLog1pRows * Shape::kHeadDim;
                auto gateSum = scratch;
                auto gateResidual = scratch[kLog1pElems];
                for (uint32_t rowBegin = 0; rowBegin < validRows;
                     rowBegin += kLog1pRows) {
                    const uint32_t rows = validRows - rowBegin < kLog1pRows
                                              ? validRows - rowBegin
                                              : kLog1pRows;
                    const uint32_t elems = rows * Shape::kHeadDim;
                    const uint32_t offset = rowBegin * Shape::kHeadDim;
                    AscendC::Abs(tileBuf, g[offset], elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(tileBuf, tileBuf, -1.0F, elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(tileBuf, tileBuf, elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(gateSum, tileBuf, 1.0F, elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(gateResidual, gateSum, -1.0F, elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    // r = u - (fl(1+u) - 1)：补偿 1+u 的舍入残差。
                    AscendC::Sub(gateResidual, tileBuf, gateResidual, elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(tileBuf, gateSum, 0.0F, elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Ln(tileBuf, tileBuf, elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    // log1p(u) = Ln(1+u) + r/(1+u)
                    AscendC::Div(gateResidual, gateResidual, gateSum, elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(tileBuf, tileBuf, gateResidual, elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Maxs(g[offset], g[offset], 0.0F, elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(tileBuf, tileBuf, g[offset], elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(g[offset], tileBuf, factor, elems);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            } else {
                // deltaG=lower_bound/(1+exp(-a*x))。
                // 整块一次下发，替代原先每行 5 条指令。
                const float negativeA = -gateA;
                AscendC::Muls(tileBuf, g, negativeA, count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(tileBuf, tileBuf, count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tileBuf, tileBuf, 1.0F, count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Duplicate(g, args_.tiling.lowerBound, count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Div(g, g, tileBuf, count);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        resetRisk_ = false;
        if (args_.tiling.stopStage >= 3 &&
            !(CompilePolicy::gateMode == GateMode::SafeSigmoid && args_.tiling.lowerBound >= -5.0F)) {
            // A jump over 8 natural-log units can exceed the factor range
            // of a midpoint-anchored 16-row band. The usual raw safe gate
            // is binned by Host, so its increments need no reduction.
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
            asc_vf_call<Arch35::Detail::MaxAbsIncrement>(
                (__ubuf__ float *)scratch.GetPhyAddr(), (__ubuf__ float *)g.GetPhyAddr(),
                static_cast<uint16_t>(validRows));
#else
            AscendC::Abs(tileBuf, g, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax(scratch, tileBuf, scratch[128], count);
#endif
            resetRisk_ = ReadScalar(scratch, 0) > 8.0F;
            if (resetRisk_) {
                AscendC::Adds(resetIncrements, g, 0.0F, count);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        if constexpr (Domain::useExp2) {
            AscendC::Muls(g, g, Domain::stepScale, count);
            AscendC::PipeBarrier<PIPE_V>();
        }
        // Keep the sequential FP32 accumulation order in both paths.
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        if (fullA5) {
            asc_vf_call<Arch35::Detail::AccumulateFullGate>((__ubuf__ float *)g.GetPhyAddr());
            return;
        }
#endif
        for (uint32_t row = 1; row < validRows; ++row) {
            AscendC::Add(g[row * Shape::kHeadDim],
                         g[row * Shape::kHeadDim],
                         g[(row - 1) * Shape::kHeadDim], Shape::kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (validRows < Shape::kChunkRows) {
            const uint32_t tail =
                (Shape::kChunkRows - validRows) * Shape::kHeadDim;
            AscendC::Duplicate(q[validRows * Shape::kHeadDim],
                               static_cast<DataT>(0), tail);
            AscendC::Duplicate(k[validRows * Shape::kHeadDim],
                               static_cast<DataT>(0), tail);
            AscendC::Duplicate(g[validRows * Shape::kHeadDim], 0.0F, tail);
        }
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    // Tile 8 pivots at a time in retired V3 storage. Per pivot, gather only
    // 64 FP32 scalars and expand each to one 32-byte block. rowStride=1,
    // blockStride=0 reuses that block across 32 columns. Both leaves keep
    // the original increasing pivot order and *two* FP32 roundings.
    __aicore__ inline void SolvePairedLeaf32(
        AscendC::LocalTensor<float> x0, AscendC::LocalTensor<float> x1,
        AscendC::LocalTensor<float> lkk, AscendC::LocalTensor<int32_t> index,
        AscendC::LocalTensor<float> retiredRaw, AscendC::LocalTensor<float> product)
    {
        // index: [0x6000,0x6900), product: [0xB000,0xD000) before negX1.
        // gathered+coefficients: [0xD000,0x11800) before BF16 Akk packing.
        auto rowBase = index[512];
        auto gathered = retiredRaw;
        auto coefficients = retiredRaw[512];
        AscendC::CreateVecIndex(rowBase, 0, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(rowBase, rowBase, static_cast<int32_t>(64 * sizeof(float)), 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(rowBase[32], rowBase[32], static_cast<int32_t>(32 * sizeof(float)), 32);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t begin = 0; begin < 31; begin += 8) {
            const uint32_t count = 31 - begin < 8 ? 31 - begin : 8;
            for (uint32_t j = 0; j < count; ++j) {
                AscendC::Adds(index[j * 64], rowBase, static_cast<int32_t>((begin + j) * sizeof(float)), 64);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(gathered, lkk, index.template ReinterpretCast<uint32_t>(), 0, 64 * count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(coefficients, gathered, static_cast<uint8_t>(8 * count), {1, 8});
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t k = begin + j;
                const uint8_t rows = static_cast<uint8_t>(31 - k);
                const uint32_t next = (k + 1) * 32;
                auto c = coefficients[j * 512 + (k + 1) * 8];
                AscendC::Mul(product, x0[k * 32], c, 32, rows, {1, 1, 0, 4, 0, 1});
                AscendC::Mul(product[1024], x1[k * 32], c[256], 32, rows, {1, 1, 0, 4, 0, 1});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(x0[next], x0[next], product, static_cast<int32_t>(rows * 32));
                AscendC::Sub(x1[next], x1[next], product[1024], static_cast<int32_t>(rows * 32));
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
    }
#endif

    __aicore__ inline void V3Vf(
        AscendC::LocalTensor<float> raw,
        AscendC::LocalTensor<DataT> aqk,
        AscendC::LocalTensor<float> lkk,
        AscendC::LocalTensor<float> b, AscendC::LocalTensor<float> x0,
        AscendC::LocalTensor<float> x1, AscendC::LocalTensor<float> negX1,
        AscendC::LocalTensor<DataT> akkPack,
        AscendC::LocalTensor<int32_t> coeffOffsetInt, uint32_t validRows,
        float scale)
    {
        AscendC::Duplicate(aqk, static_cast<DataT>(0),
                           Shape::kChunkRows * Shape::kChunkRows);
        AscendC::Duplicate(b, 0.0F, 1024);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        const bool paired = args_.tiling.forwardOnly && args_.tiling.stopStage == 7 &&
                            !CompilePolicy::fp16 && validRows == 64;
        // The coefficient gather addresses the entire diagonal blocks.
        // Upper entries are never multiplied, but define them explicitly.
        if (paired) AscendC::Duplicate(lkk, 0.0F, 4096);
#endif
        // C2 按 s 堆叠 [rawAqk, rawAkk]，s 之前的 FP32 元素数为
        // subChunkRows^2*s*(s+1)。按全局行解包后，
        // 每个循环不再需要根据行号分支。
        // rawAqk 段的 scale 整体下发一次，随后逐行 Cast 进 Aqk；
        // Akk 段不乘 scale，只能按 s 分别处理。
        const uint32_t activeBands = CeilDiv(validRows, Shape::kSubChunkRows);
        for (uint32_t s = 0; s < activeBands; ++s) {
            const uint32_t remaining = validRows - s * Shape::kSubChunkRows;
            const uint32_t bandRows = remaining < Shape::kSubChunkRows
                                          ? remaining
                                          : Shape::kSubChunkRows;
            const uint32_t band = Shape::kSubChunkRows *
                                  Shape::kSubChunkRows * s * (s + 1);
            AscendC::Muls(raw[band], raw[band], scale,
                          bandRows * Shape::kPrefixRows[s]);
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t globalRow = 0; globalRow < validRows; ++globalRow) {
            const uint32_t s = globalRow / Shape::kSubChunkRows;
            const uint32_t row = globalRow % Shape::kSubChunkRows;
            const uint32_t n = Shape::kPrefixRows[s];
            const uint32_t stackedBand = Shape::kSubChunkRows *
                                         Shape::kSubChunkRows * s * (s + 1);
            auto rawAqk = raw[stackedBand + row * n];
            const uint32_t aqkCount = globalRow + 1;
            AscendC::Cast(aqk[globalRow * Shape::kChunkRows], rawAqk,
                          AscendC::RoundMode::CAST_RINT, aqkCount);
        }

        const uint32_t topRows = validRows < 32 ? validRows : 32;
        // raw Akk already includes the K-vector erase gate in C2.
        // No scalar beta is loaded, broadcast, or applied after reduction.
        // A00 的第 0 行没有严格下三角元素，从第 1 行开始写。
        for (uint32_t globalRow = 1; globalRow < topRows; ++globalRow) {
            const uint32_t s = globalRow / Shape::kSubChunkRows;
            const uint32_t row = globalRow % Shape::kSubChunkRows;
            const uint32_t n = Shape::kPrefixRows[s];
            const uint32_t stackedBand = Shape::kSubChunkRows *
                                         Shape::kSubChunkRows * s * (s + 1);
            const uint32_t bandRemaining =
                validRows - s * Shape::kSubChunkRows;
            const uint32_t bandRows =
                bandRemaining < Shape::kSubChunkRows
                    ? bandRemaining
                    : Shape::kSubChunkRows;
            auto rawAkk = raw[stackedBand + bandRows * n +
                              row * n];
            AscendC::Adds(lkk[globalRow * Shape::kChunkRows], rawAkk,
                          0.0F, globalRow);
        }

        if (validRows > 32) {
            constexpr uint32_t firstBottomRow = 32;
            constexpr uint32_t firstBottomSubChunk =
                firstBottomRow / Shape::kSubChunkRows;
            constexpr uint32_t firstBottomN =
                Shape::kPrefixRows[firstBottomSubChunk];
            constexpr uint32_t firstBottomBand =
                Shape::kSubChunkRows * Shape::kSubChunkRows *
                firstBottomSubChunk * (firstBottomSubChunk + 1);
            const uint32_t firstBottomRemaining =
                validRows - firstBottomSubChunk * Shape::kSubChunkRows;
            const uint32_t firstBottomBandRows =
                firstBottomRemaining < Shape::kSubChunkRows
                    ? firstBottomRemaining
                    : Shape::kSubChunkRows;
            auto firstBottomRawAkk =
                raw[firstBottomBand + firstBottomBandRows * firstBottomN];
            AscendC::Adds(b, firstBottomRawAkk, 0.0F, 32);

            // 第 32 行的 L11 长度为 0，单独处理后，余下行同时写 B 和 L11。
            for (uint32_t globalRow = firstBottomRow + 1;
                 globalRow < validRows; ++globalRow) {
                const uint32_t s = globalRow / Shape::kSubChunkRows;
                const uint32_t row = globalRow % Shape::kSubChunkRows;
                const uint32_t n = Shape::kPrefixRows[s];
                const uint32_t stackedBand = Shape::kSubChunkRows *
                                             Shape::kSubChunkRows * s *
                                             (s + 1);
                const uint32_t bandRemaining =
                    validRows - s * Shape::kSubChunkRows;
                const uint32_t bandRows =
                    bandRemaining < Shape::kSubChunkRows
                        ? bandRemaining
                        : Shape::kSubChunkRows;
                auto rawAkk = raw[stackedBand + bandRows * n +
                                  row * n];
                AscendC::Adds(b[(globalRow - 32) * 32], rawAkk,
                              0.0F, 32);
                AscendC::Adds(lkk[globalRow * Shape::kChunkRows + 32],
                              rawAkk[32], 0.0F,
                              globalRow - 32);
            }
        }

        AscendC::PipeBarrier<PIPE_V>();
        // I+Lkk=[[A00,0],[B,A11]]；在同一次 VF 中求两个 32 阶单位下三角逆。
        AscendC::Duplicate(x0, 0.0F, 1024);
        AscendC::Duplicate(x1, 0.0F, 1024);
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t bottomRows = validRows > 32 ? validRows - 32 : 0;
        // FP32 向量指令要求 UB 首地址按 32 Byte 对齐，不能直接从
        // x[row, row] 发起长度为 1 的 Duplicate。按对角元素在 32 Byte
        // block 内的 lane 分组：同一 lane 相邻两个对角元素跨 8 行，
        // repeat stride 为 8 * 4 + 1 = 33 个 block。
        constexpr uint32_t kFp32PerBlock = 8;
        constexpr uint16_t kDiagonalBlockStride = 1;
        constexpr uint8_t kDiagonalRepeatStride = 33;
        const uint32_t topDiagonalLanes =
            topRows < kFp32PerBlock ? topRows : kFp32PerBlock;
        for (uint32_t lane = 0; lane < topDiagonalLanes; ++lane) {
            uint64_t diagonalMask[2] = {1ULL << lane, 0};
            const uint8_t repeat = static_cast<uint8_t>(
                CeilDiv(topRows - lane, kFp32PerBlock));
            AscendC::Duplicate(x0[lane * 32], 1.0F, diagonalMask, repeat,
                               kDiagonalBlockStride, kDiagonalRepeatStride);
        }
        const uint32_t bottomDiagonalLanes =
            bottomRows < kFp32PerBlock ? bottomRows : kFp32PerBlock;
        for (uint32_t lane = 0; lane < bottomDiagonalLanes; ++lane) {
            uint64_t diagonalMask[2] = {1ULL << lane, 0};
            const uint8_t repeat = static_cast<uint8_t>(
                CeilDiv(bottomRows - lane, kFp32PerBlock));
            AscendC::Duplicate(x1[lane * 32], 1.0F, diagonalMask, repeat,
                               kDiagonalBlockStride, kDiagonalRepeatStride);
        }
        AscendC::PipeBarrier<PIPE_V>();
        // 单位下三角逆：X[i,:]=-sum(k<i,L[i,k]*X[k,:])，X[i,i]=1。
        // 系数靠 Gather 每次只取一列，偏移张量与 k 无关，只随行号变化：
        // offsets[i] = 256 * (i / 32 + 1) 字节，用 4 条矢量指令生成本次调用的
        // 偏移表（Leaf0 区在 V3 内空闲）；系数区与乘积区放在已消费的
        // compact raw 低地址。
        // 每个 dst 行 32 个 lane 共用一个偏移，行数取两个叶里更大的那个。
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (paired) {
            SolvePairedLeaf32(x0, x1, lkk, coeffOffsetInt, raw, negX1);
        } else {
#endif
            constexpr uint32_t kLeafLanes = 32;
            const uint32_t coeffCount =
                (topRows > bottomRows ? topRows : bottomRows) * kLeafLanes;
            AscendC::CreateVecIndex(coeffOffsetInt, 0, coeffCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ShiftRight(coeffOffsetInt, coeffOffsetInt, 5, coeffCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(coeffOffsetInt, coeffOffsetInt, 1, coeffCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(coeffOffsetInt, coeffOffsetInt,
                          static_cast<int32_t>(Shape::kChunkRows * sizeof(float)),
                          coeffCount);
            AscendC::PipeBarrier<PIPE_V>();
            auto coeffOffset = coeffOffsetInt.template ReinterpretCast<uint32_t>();
            auto coeffTile = raw;
            auto prodTile = raw[2048];
            SolveLeafRightLooking(x0, lkk, coeffOffset, coeffTile, prodTile,
                                  topRows, 0, Shape::kChunkRows);
            SolveLeafRightLooking(x1, lkk, coeffOffset, coeffTile, prodTile,
                                  bottomRows, 32 * Shape::kChunkRows + 32,
                                  Shape::kChunkRows);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        }
#endif
        // B 已在解包 rawAkk 时直接写入；其余行保持零。
        AscendC::PipeBarrier<PIPE_V>();
        // C5 直接执行普通 MMAD：negX1@T，不依赖不存在的 negate 参数。
        AscendC::Muls(negX1, x1, -1.0F, 1024);
        AscendC::PipeBarrier<PIPE_V>();

        // q00=X0、q01=0、q11=X1；q10 留给 C5 的 negX1@T。
        AscendC::Duplicate(akkPack, static_cast<DataT>(0), 4096);
        AscendC::PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (paired) {
            // 4 blocks per row = 32 FP32 inputs or 64 BF16 destinations.
            AscendC::UnaryRepeatParams pairedCast{1, 1, 4, 4};
            AscendC::Cast(akkPack, x0, AscendC::RoundMode::CAST_RINT, 32, 32, pairedCast);
            AscendC::Cast(akkPack[32 * 64 + 32], x1, AscendC::RoundMode::CAST_RINT, 32, 32, pairedCast);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
#endif
        for (uint32_t row = 0; row < topRows; ++row) {
            AscendC::Cast(akkPack[row * Shape::kChunkRows],
                          x0[row * 32], AscendC::RoundMode::CAST_RINT, 32);
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t row = 0; row < bottomRows; ++row) {
            AscendC::Cast(
                akkPack[(row + 32) * Shape::kChunkRows + 32],
                x1[row * 32], AscendC::RoundMode::CAST_RINT, 32);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void V6Vf(
        AscendC::LocalTensor<DataT> qg,
        AscendC::LocalTensor<DataT> qgScaled,
        AscendC::LocalTensor<DataT> kg,
        AscendC::LocalTensor<DataT> vBeta,
        AscendC::LocalTensor<float> g,
        AscendC::LocalTensor<float> bGate,
        AscendC::LocalTensor<float> wGate,
        AscendC::LocalTensor<float> scratch, uint32_t validRows, float scale,
        AscendC::GlobalTensor<float> kBetaRelay,
        AscendC::GlobalTensor<float> vBetaRelay, uint32_t pair,
        AscendC::GlobalTensor<float> kSnapshot, AscendC::GlobalTensor<float> vSnapshot,
        bool bulkRhs)
    {
        const uint32_t rhsRows = validRows > 32 ? 64 : 32;
        if (validRows == 0) {
            return;
        }
        const uint32_t last = (validRows - 1) * Shape::kHeadDim;
        constexpr float directMin =
            Domain::StoredBound(ExpDomain::kV6LowerBase2);
        constexpr float directMax =
            Domain::StoredBound(ExpDomain::kV6UpperBase2);
        // 同样的公式按整块（8 行）下发，逐行只影响行列步长参数，
        // 数学与舍入顺序与逐行版本完全一致。
        // 与 V1 相同：共享 scratch 前 7 KiB 可用（0x1F00 起是 beta gather
        // 偏移表），因此每块 7 行 FP32。
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        const uint32_t kTileRows = bulkRhs ? 24 : 7;
        const uint32_t kTileElems = kTileRows * Shape::kHeadDim;
#else
        constexpr uint32_t kTileRows = 7;
        constexpr uint32_t kTileElems = kTileRows * Shape::kHeadDim;
#endif
        auto factor = scratch;
        auto stage = scratch[kTileElems];
        for (uint32_t rowBegin = 0; rowBegin < validRows;
             rowBegin += kTileRows) {
            const uint32_t rows = validRows - rowBegin < kTileRows
                                      ? validRows - rowBegin
                                      : kTileRows;
            const uint32_t elems = rows * Shape::kHeadDim;
            const uint32_t offset = rowBegin * Shape::kHeadDim;
            // E(G)=exp(clamp(g[row]))：这里刻意不减 g[last]，与 arch35 的
            // V6 语义（qg/qBeta 用行内累计量，kg 才用 g[last]-g[row]）一致。
            AscendC::Maxs(factor, g[offset], directMin, elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(factor, factor, directMax, elems);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (Domain::useExp2) {
                AscendC::Muls(factor, factor, Domain::expInputScale, elems);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Exp(factor, factor, elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(stage, qg[offset], AscendC::RoundMode::CAST_NONE,
                          elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(stage, stage, factor, elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qg[offset], stage, AscendC::RoundMode::CAST_RINT,
                          elems);
            AscendC::PipeBarrier<PIPE_V>();
            // FP32 erase RHS, no row-scalar beta or intermediate BF16 round.
            AscendC::Cast(stage,kg[offset],AscendC::RoundMode::CAST_NONE,elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(stage,stage,bGate[offset],elems);
            AscendC::PipeBarrier<PIPE_V>();
            if (bulkRhs) {
                // Keep the FP32 RHS in the consumed gate tile until the
                // whole chunk can be stored with one DMA.
                AscendC::Mul(bGate[offset], stage, factor, elems);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::Mul(stage, stage, factor, elems);
                StoreRhsFp32(kBetaRelay[offset], stage, elems, pair, kSnapshot[offset]);
            }
            // E'(G)=exp(clamp(g[last]-g[row]))
            if (resetRisk_) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(sharedFree_);
                AscendC::DataCopy(factor, vBetaRelay[offset], elems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReady_[pair]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReady_[pair]);
            } else {
                SubRowMinusTile(factor, g[last], g[offset], rows);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Maxs(factor, factor, directMin, elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(factor, factor, directMax, elems);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (Domain::useExp2) {
                AscendC::Muls(factor, factor, Domain::expInputScale, elems);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Exp(factor, factor, elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(stage, kg[offset], AscendC::RoundMode::CAST_NONE,
                          elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(stage, stage, factor, elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(kg[offset], stage, AscendC::RoundMode::CAST_RINT,
                          elems);
            AscendC::PipeBarrier<PIPE_V>();
            // qgScaled 从已舍入的 BF16 qg 中间量回读。正序处理时，BF16 输出
            // 只覆盖已经消费完的 FP32 G 低地址，不会覆盖后续 G 行。
            AscendC::Cast(stage, qg[offset], AscendC::RoundMode::CAST_NONE,
                          elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(stage, stage, scale, elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qgScaled[offset], stage,
                          AscendC::RoundMode::CAST_RINT, elems);
            AscendC::PipeBarrier<PIPE_V>();
        }
        // V_beta 同样只做一次 FP32 缩放，复用已经建立的 beta 广播。
        for (uint32_t rowBegin = 0; rowBegin < validRows;
             rowBegin += kTileRows) {
            const uint32_t rows = validRows - rowBegin < kTileRows
                                      ? validRows - rowBegin
                                      : kTileRows;
            const uint32_t elems = rows * Shape::kHeadDim;
            const uint32_t offset = rowBegin * Shape::kHeadDim;
            AscendC::Cast(stage, vBeta[offset], AscendC::RoundMode::CAST_NONE,
                          elems);
            AscendC::PipeBarrier<PIPE_V>();
            if (bulkRhs) {
                AscendC::Mul(wGate[offset], stage, wGate[offset], elems);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::Mul(stage, stage, wGate[offset], elems);
                AscendC::PipeBarrier<PIPE_V>();
                StoreRhsFp32(vBetaRelay[offset], stage, elems, pair, vSnapshot[offset]);
            }
        }
        if (bulkRhs) {
            constexpr uint32_t elements = Shape::kChunkRows * Shape::kHeadDim;
            StoreRhsFp32(kBetaRelay, bGate, elements, pair, kSnapshot);
            StoreRhsFp32(vBetaRelay, wGate, elements, pair, vSnapshot);
            return;
        }
        // C7 按 32/64 行计算，尾行的两个 RHS 必须明确补零。
        AscendC::Duplicate(stage, 0.0f, kTileElems);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t row = validRows; row < rhsRows; row += kTileRows) {
            const uint32_t rows = rhsRows - row < kTileRows ? rhsRows - row : kTileRows;
            StoreRhsFp32(kBetaRelay[row * Shape::kHeadDim], stage,
                         rows * Shape::kHeadDim, pair, kSnapshot[row * Shape::kHeadDim]);
            StoreRhsFp32(vBetaRelay[row * Shape::kValueDim], stage,
                         rows * Shape::kValueDim, pair, vSnapshot[row * Shape::kValueDim]);
        }
    }

    __aicore__ inline void StoreRhsFp32(AscendC::GlobalTensor<float> dst,
                                        AscendC::LocalTensor<float> src,
                                        uint32_t count, uint32_t pair,
                                        AscendC::GlobalTensor<float> snapshot)
    {
        // 所有行宽均为 512B。scratch 在下一个 Vector 操作前必须完成 MTE3 读取。
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady_[pair]);
        AscendC::DataCopy(dst, src, count);
        if(args_.tiling.stopStage!=7) AscendC::DataCopy(snapshot,src,count);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV_[pair]);
    }

    uint32_t currentWork_ = 0;
    uint32_t slotUseCount_ = 0;
    PrepareKernelArgs args_{};
    AscendC::TPipe *pipe_ = nullptr;
    uint32_t workgroup_ = 0;
    uint32_t aiv_ = 0;
    uint32_t coreCount_ = 0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf_{};
    AscendC::TEventID ioFree_[2]{};
    AscendC::TEventID inputReady_[2]{};
    AscendC::TEventID outputReady_[2]{};
    AscendC::TEventID mte3ToV_[2]{};
    bool resetRisk_{};
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    bool dualTile_ = false;
#endif
    AscendC::TEventID scalarRead_{};
    AscendC::TEventID scalarWrite_{};
    AscendC::TEventID sharedFree_{};
    AscendC::GlobalTensor<DataT> qGm_{};
    AscendC::GlobalTensor<DataT> kGm_{};
    AscendC::GlobalTensor<DataT> vGm_{};
    AscendC::GlobalTensor<GateT> gateGm_{};
    AscendC::GlobalTensor<float> bGateGm_{};
    AscendC::GlobalTensor<float> wGateGm_{};
    AscendC::GlobalTensor<float> dtBiasGm_{};
    AscendC::GlobalTensor<float> aLogGm_{};
    AscendC::GlobalTensor<DataT> qgGm_{};
    AscendC::GlobalTensor<DataT> qgScaledGm_{};
    AscendC::GlobalTensor<DataT> kgGm_{};
    AscendC::GlobalTensor<float> gkGm_{};
    AscendC::GlobalTensor<DataT> aqkGm_{};
    AscendC::GlobalTensor<DataT> akkGm_{};
    AscendC::GlobalTensor<DataT> qHatGm_{};
    AscendC::GlobalTensor<DataT> kHatGm_{};
    AscendC::GlobalTensor<float> qRstdGm_{};
    AscendC::GlobalTensor<float> kRstdGm_{};
};

} // namespace Gdn2Prepare::Arch22

#endif // ARCH22_CHUNK_GDN2_FWD_PREPARE_VEC_H
