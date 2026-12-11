/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef ARCH35_CHUNK_GDN2_FWD_PREPARE_CUBE_H
#define ARCH35_CHUNK_GDN2_FWD_PREPARE_CUBE_H

#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"

#include "../chunk_gdn2_fwd_prepare_struct.h"
#include "../chunk_gdn2_fwd_prepare_utils.h"

namespace Gdn2Prepare::Arch35 {

constexpr AscendC::FixpipeConfig kFixpipeNz = {
    AscendC::CO2Layout::NZ, false};
constexpr AscendC::FixpipeConfig kFixpipeRawScoreToUb = {
    AscendC::CO2Layout::ROW_MAJOR, true};

template <typename CompilePolicy>
class ChunkGdn2FwdPrepareCube {
    using DataT = std::conditional_t<CompilePolicy::fp16, half, bfloat16_t>;
public:
    __aicore__ inline void Init(const PrepareKernelArgs &args, AscendC::TPipe *pipe)
    {
        args_ = args;
        pipe_ = pipe;
        workgroup_ = WorkgroupId();
        coreCount_ = args_.tiling.usedCoreNum;
        if (coreCount_ == 0) {
            return;
        }
        wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.w));
        uGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.u));

        pipe_->InitBuffer(l1Buf_, L1::kPeak);
        pipe_->InitBuffer(l0ABuf_, 0x10000);
        pipe_->InitBuffer(l0BBuf_, 0x10000);
        pipe_->InitBuffer(l0CBuf_, 0x10000);

        // 每种 HardEvent 有独立 ID 池。保留 Alloc/Release，并把 CANN 9.1
        // 分配器的预期返回值直接列在申请现场，便于逐项核对。
        mte2ToMte1_ = pipe_->AllocEventID<AscendC::HardEvent::MTE2_MTE1>(); // ID 0
        mte1ToM_ = pipe_->AllocEventID<AscendC::HardEvent::MTE1_M>(); // ID 0
        // AIC 的 TPipe::Init 已在 M_MTE1 池占用 0、1、2。
        mToMte1_ = pipe_->AllocEventID<AscendC::HardEvent::M_MTE1>(); // ID 3
        mToFix_ = pipe_->AllocEventID<AscendC::HardEvent::M_FIX>(); // ID 0
        fixToM_ = pipe_->AllocEventID<AscendC::HardEvent::FIX_M>(); // ID 0
        fixToMte2_[0] = pipe_->AllocEventID<AscendC::HardEvent::FIX_MTE2>(); // ID 0
        fixToMte2_[1] = pipe_->AllocEventID<AscendC::HardEvent::FIX_MTE2>(); // ID 1
        tReady_[0] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_MTE1>(); // ID 1
        tReady_[1] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_MTE1>(); // ID 2
        fixToMte1_[0] = pipe_->AllocEventID<AscendC::HardEvent::FIX_MTE1>(); // ID 0
        fixToMte1_[1] = pipe_->AllocEventID<AscendC::HardEvent::FIX_MTE1>(); // ID 1
        // RHS 专用 L1 lane 的写后读事件（MTE1 → MTE2），独立 ID 池，ID 0。
        rhsLaneFree_ = pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE2>(); // ID 0
        scoreLaneFree_ = pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE2>(); // ID 1
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(scoreLaneFree_);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fixToM_);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(rhsLaneFree_);
    }

    __aicore__ inline void Process()
    {
        if (coreCount_ == 0) {
            return;
        }
        if (UseA5PreparePipeline(args_.tiling)) {
            ProcessPerHead();
        } else {
            ProcessPrefix();
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fixToM_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(rhsLaneFree_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(scoreLaneFree_);
        ReleaseEvents();
    }

private:
    __aicore__ inline void ProcessPrefix()
    {
        const uint32_t total = TotalWorkItems(args_.tiling);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(2);
        for (uint32_t work=workgroup_;work<total;work+=coreCount_) {
            uint32_t globalChunk=0,partition=0;
            DecodeWorkItem(args_.tiling,work,globalChunk,partition);
            ChunkRange chunk{};
            if(!ResolveChunk(args_,globalChunk,chunk)) continue;
            uint32_t begin=0,end=0;HeadRange(args_.tiling,partition,begin,end);
            currentWork_=work;
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(0);
            if(args_.tiling.stopStage>=7) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(scoreLaneFree_);
            for(uint32_t head=0;head<end-begin;++head) StageC2(chunk,head);
            AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(2);
            if(args_.tiling.stopStage>=3) {
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(0);
                if(args_.tiling.stopStage>=5) {
                    for(uint32_t head=0;head<end-begin;++head) StageC4(chunk,head);
                    for(uint32_t head=0;head<end-begin;++head) {
                        StageC5(chunk,begin+head,head);
                        if(chunk.validRows>32 && args_.tiling.stopStage<7) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[head]);
                    }
                }
                AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(2);
                if(args_.tiling.stopStage>=6) {
                    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(0);
                    if(args_.tiling.stopStage>=7) {
                        StageC7(chunk,begin,end-begin,0,2);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(scoreLaneFree_);
                    } else {
                        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE2>(2);
                    }
                }
            }
        }
    }

    __aicore__ inline void ProcessPerHead()
    {
        using namespace A5PrepareSignal;
        bool initialized[2] = {};
        const uint32_t total = TotalWorkItems(args_.tiling);
        for (uint32_t work = workgroup_; work < total; work += coreCount_) {
            uint32_t globalChunk = 0, partition = 0;
            DecodeWorkItem(args_.tiling, work, globalChunk, partition);
            ChunkRange chunk{};
            if (!ResolveChunk(args_, globalChunk, chunk)) {
                continue;
            }
            currentWork_ = work;
            uint32_t begin = 0, end = 0;
            HeadRange(args_.tiling, partition, begin, end);
            const uint32_t heads = end - begin;
            for (uint32_t head = 0; head < heads; ++head) {
                if (!initialized[head]) {
                    AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(head * kAivStride + kSlotFree);
                    initialized[head] = true;
                }
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(scoreLaneFree_);
            for (uint32_t head = 0; head < heads; ++head) {
                AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(head * kAivStride + kPayloadReady);
                StageC2(chunk, head);
                AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(head * kAivStride + kScoreReady);
            }
            for (uint32_t head = 0; head < heads; ++head) {
                AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(head * kAivStride + kPayloadReady);
                StageC4(chunk, head);
                AscendC::CrossCoreSetFlag<0x4, PIPE_MTE2>(head * kAivStride + kV3Consumed);
            }
            for (uint32_t head = 0; head < heads; ++head) {
                StageC5(chunk, begin + head, head);
            }
            for (uint32_t head = 0; head < heads; ++head) {
                AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(head * kAivStride + kPayloadReady);
            }
            StageC7(chunk, begin, heads, 0, kSlotFree);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(scoreLaneFree_);
        }
    }

    __aicore__ inline uint32_t ActiveSubChunks(uint32_t validRows) const
    {
        const uint32_t count = CeilDiv(validRows, Shape::kSubChunkRows);
        return count > Shape::kSubChunkCount ? Shape::kSubChunkCount : count;
    }

    __aicore__ inline void StageC2(const ChunkRange &chunk,
                                   uint32_t localHead)
    {
        const uint64_t slot = WorkspaceSlotBase(
            workgroup_, localHead, Workspace::kArch22WorkgroupStride,
            Workspace::kArch22SlotStride);
        AscendC::GlobalTensor<float> payload;
        payload.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kPayload));
        auto l1Bytes = l1Buf_.Get<uint8_t>();
        auto scoreL1 = l1Bytes[L1::kHeadLane[localHead]].template ReinterpretCast<float>();
        auto l0A = l0ABuf_.Get<float>();
        auto l0B = l0BBuf_.Get<float>();
        auto l0C = l0CBuf_.Get<float>();

        // 每个源矩阵只搬一次；MTE2 在搬运时把 ND 转为 L1 NZ。
        AscendC::Nd2NzParams copy{};
        copy.ndNum = 1;
        copy.dValue = Shape::kHeadDim;
        copy.srcDValue = Shape::kHeadDim;
        copy.srcNdMatrixStride = 0;
        copy.dstNzNStride = 1;
        copy.dstNzMatrixStride = 0;
        copy.nValue = Shape::kChunkRows;
        copy.dstNzC0Stride = Shape::kChunkRows;
        // C2 读入的 V1 payload 同样来自 AIV，按同一方式加固。
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(payload);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::DataCopy(scoreL1[ScorePayload::kQPlus / sizeof(float)],
                          payload[ScorePayload::kQPlus / sizeof(float)], copy);
        AscendC::DataCopy(scoreL1[ScorePayload::kKPlus / sizeof(float)],
                          payload[ScorePayload::kKPlus / sizeof(float)], copy);
        for (uint32_t s = 0; s < Shape::kSubChunkCount; ++s) {
            copy.nValue = Shape::kPrefixRows[s];
            copy.dstNzC0Stride = Shape::kPrefixRows[s];
            AscendC::DataCopy(scoreL1[ScorePayload::kKMinus[s] / sizeof(float)],
                              payload[ScorePayload::kKMinus[s] / sizeof(float)], copy);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);

        const uint32_t active = ActiveSubChunks(chunk.validRows);
        const bool directRawScore = UseA5FullChunkForward(args_.tiling, chunk);
        AscendC::GlobalTensor<float> rawScoreRelay;
        rawScoreRelay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kArch22CubeRelay),
            Workspace::kArch22RawScoreBytes / sizeof(float));
        AscendC::GlobalTensor<float> rawSnapshot;
        if(args_.tiling.stopStage!=7) {
            const uint64_t base=static_cast<uint64_t>(coreCount_)*Workspace::kArch22WorkgroupStride+
                static_cast<uint64_t>(TotalWorkItems(args_.tiling))*(512+2*Shape::kScorePayloadBytes);
            rawSnapshot.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+base+
                (static_cast<uint64_t>(currentWork_)*2+localHead)*Workspace::kArch22RawScoreBytes));
        }
        for (uint32_t s = 0; s < active; ++s) {
            const uint32_t n = Shape::kPrefixRows[s];
            const uint32_t stackedBand = Shape::kSubChunkRows *
                                         Shape::kSubChunkRows * s * (s + 1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);

            // Ascend950 L0A is zN. Q/K occupy adjacent 16-row fractals
            // in each K band of the stacked [32,128] operand.
            auto qPlus = scoreL1[ScorePayload::kQPlus / sizeof(float)];
            auto kPlus = scoreL1[ScorePayload::kKPlus / sizeof(float)];
            LoadA(l0A, qPlus, 16, 128, 64, s, 32);
            LoadA(l0A[16 * 8], kPlus, 16, 128, 64, s, 32);
            // zN[n,128] is the physical nZ[128,n] of Kminus.T.
            auto minus = scoreL1[ScorePayload::kKMinus[s] / sizeof(float)];
            LoadBTranspose(l0B, minus, n, 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fixToM_);

            AscendC::SetHF32Mode(false);
            AscendC::MmadParams mmad{};
            mmad.m = 32;
            mmad.n = n;
            mmad.k = Shape::kHeadDim;
            mmad.cmatrixInitVal = true;
            mmad.cmatrixSource = false;
            mmad.unitFlag = 0;
            // 一次 MMAD 同时得到上半 rawAqk 和下半 rawAkk。
            AscendC::Mmad(l0C, l0A, l0B, mmad);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mToFix_);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mToFix_);
            uint32_t rows = chunk.validRows - s * Shape::kSubChunkRows;
            if (rows > Shape::kSubChunkRows) {
                rows = Shape::kSubChunkRows;
            }
            if (directRawScore) {
                // V1 drains its last read of this region before C2 starts.
                // The first AIV TPipe allocation starts at byte zero.
                constexpr uint32_t rawBase =
                    Arch22Ub::kPrivateBase[0] + Arch22Ub::kV3CompactRaw;
                AscendC::LocalTensor<float> rawUb(AscendC::TPosition::VECCALC,
                    rawBase + stackedBand * sizeof(float), 2 * Shape::kSubChunkRows * n);
                AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fix{};
                fix.nSize = n;
                fix.mSize = 2 * Shape::kSubChunkRows;
                fix.srcStride = 2 * Shape::kSubChunkRows;
                fix.dstStride = n;
                fix.quantPre = QuantMode_t::NoQuant;
                fix.dualDstCtl = 0;
                fix.subBlockId = localHead;
                AscendC::Fixpipe<float, float, kFixpipeRawScoreToUb>(rawUb, l0C, fix);
            } else if (rows == Shape::kSubChunkRows) {
                auto fix = AscendC::FixpipeParamsV220(
                    n, 2 * Shape::kSubChunkRows,
                    2 * Shape::kSubChunkRows, n, false);
                fix.quantPre = QuantMode_t::NoQuant;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(
                    rawScoreRelay[stackedBand], l0C, fix);
                if(args_.tiling.stopStage!=7) AscendC::Fixpipe<float,float,AscendC::CFG_ROW_MAJOR>(rawSnapshot[stackedBand], l0C, fix);
            } else {
                auto fix = AscendC::FixpipeParamsV220(
                    n, rows, 2 * Shape::kSubChunkRows, n, false);
                fix.quantPre = QuantMode_t::NoQuant;
                // 尾 sub-chunk 只写有效的 Qplus/Kplus 行。FP32 L0C
                // 的基础分形为 16x16，下半 16 行从第二个 M1 分形开始。
                constexpr uint32_t kLowerM1Offset = 16 * 16;
                const uint32_t relayElements = rows * n;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(
                    rawScoreRelay[stackedBand], l0C, fix);
                if(args_.tiling.stopStage!=7) AscendC::Fixpipe<float,float,AscendC::CFG_ROW_MAJOR>(rawSnapshot[stackedBand], l0C, fix);
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(
                    rawScoreRelay[stackedBand + relayElements],
                    l0C[kLowerM1Offset], fix);
                if(args_.tiling.stopStage!=7) AscendC::Fixpipe<float,float,AscendC::CFG_ROW_MAJOR>(rawSnapshot[stackedBand + relayElements], l0C[kLowerM1Offset], fix);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fixToM_);
        }
    }

    __aicore__ inline void StageC4(const ChunkRange &chunk,
                                   uint32_t localHead)
    {
        const uint64_t slot = WorkspaceSlotBase(
            workgroup_, localHead, Workspace::kArch22WorkgroupStride,
            Workspace::kArch22SlotStride);
        auto l1Bytes = l1Buf_.Get<uint8_t>();
        auto akkL1 = l1Bytes[L1::kHeadLane[localHead] + Arch22L1::kAkkInHeadLane]
                         .template ReinterpretCast<float>();
        AscendC::GlobalTensor<float> akkSource;
        akkSource.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kArch22AkkFp32));
        AscendC::Nd2NzParams akkCopy{};
        akkCopy.ndNum = 1;
        akkCopy.nValue = Shape::kChunkRows;
        akkCopy.dValue = Shape::kChunkRows;
        akkCopy.srcDValue = Shape::kChunkRows;
        akkCopy.srcNdMatrixStride = 0;
        akkCopy.dstNzNStride = 1;
        akkCopy.dstNzC0Stride = Shape::kChunkRows;
        akkCopy.dstNzMatrixStride = 0;
        AscendC::DataCopy(akkL1, akkSource, akkCopy);

        if (chunk.validRows <= 32) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
            return;
        }

        AscendC::GlobalTensor<float> payload;
        payload.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kPayload));
        auto bL1 = l1Bytes[L1::kHeadLane[localHead]].template ReinterpretCast<float>();
        auto x0L1 = l1Bytes[L1::kX0 + localHead * L1::kQuadrantStride]
                        .template ReinterpretCast<float>();
        auto negX1L1 = l1Bytes[L1::kNegX1 + localHead * L1::kQuadrantStride]
                           .template ReinterpretCast<float>();
        auto tL1 = l1Bytes[L1::kT + localHead * L1::kQuadrantStride]
                       .template ReinterpretCast<float>();
        AscendC::GlobalTensor<float> tRelay;
        tRelay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kArch22TRelay),
            Shape::kQuadrantFp32Bytes / sizeof(float));
        AscendC::Nd2NzParams copy{};
        copy.ndNum = 1;
        copy.nValue = 32;
        copy.dValue = 32;
        copy.srcDValue = 32;
        copy.srcNdMatrixStride = 0;
        copy.dstNzNStride = 1;
        copy.dstNzC0Stride = 32;
        copy.dstNzMatrixStride = 0;
        // C4 读入的 V3 产物（B/X0/negX1）同样来自 AIV，按同一方式加固。
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(payload);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::DataCopy(bL1, payload[Workspace::kB / sizeof(float)], copy);
        AscendC::DataCopy(x0L1, payload[Workspace::kX0 / sizeof(float)], copy);
        AscendC::DataCopy(negX1L1, payload[Workspace::kNegX1 / sizeof(float)], copy);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);

        // T[32,32] = B[32,32] @ X0[32,32]。
        auto l0A = l0ABuf_.Get<float>();
        auto l0B = l0BBuf_.Get<float>();
        auto l0C = l0CBuf_.Get<float>();
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
        LoadA(l0A, bL1, 32, 32, 32);
        LoadB(l0B, x0L1, 32, 32, 32);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fixToM_);
        AscendC::SetHF32Mode(false);
        AscendC::MmadParams tMmad{};
        tMmad.m = 32;
        tMmad.n = 32;
        tMmad.k = 32;
        tMmad.cmatrixInitVal = true;
        tMmad.cmatrixSource = false;
        tMmad.unitFlag = 0;
        AscendC::Mmad(l0C, l0A, l0B, tMmad);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mToFix_);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mToFix_);

        auto fix = AscendC::FixpipeParamsV220(32, 32, 32, 32, false);
        fix.quantPre = QuantMode_t::NoQuant;
        // DAV_C310 NZ dstStride is in elements, unlike C220's 32-byte
        // blocks. FP32 channel-split C0=8: each plane is 32*8 elements.
        fix.dstStride = 32 * 8;
        fix.isChannelSplit = true;
        // Keep the common FP32 16x8 NZ GM relay contract for T;
        // 再原样搬回 L1 供 C5 消费。
        AscendC::Fixpipe<float, float, kFixpipeNz>(
            tRelay, l0C, fix);
        if(args_.tiling.stopStage!=7) {
            const uint64_t base=static_cast<uint64_t>(coreCount_)*Workspace::kArch22WorkgroupStride+
                static_cast<uint64_t>(TotalWorkItems(args_.tiling))*(512+2*Shape::kScorePayloadBytes+2*Workspace::kArch22RawScoreBytes+2*0x7000);
            AscendC::GlobalTensor<float> snapshot;
            snapshot.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+base+
                (static_cast<uint64_t>(currentWork_)*2+localHead)*0x1000));
            auto nd=AscendC::FixpipeParamsV220(32,32,32,32,false);
            nd.quantPre=QuantMode_t::NoQuant;
            AscendC::Fixpipe<float,float,AscendC::CFG_ROW_MAJOR>(snapshot,l0C,nd);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fixToM_);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[localHead]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[localHead]);
        AscendC::DataCopy(tL1, tRelay, AscendC::DataCopyParams(1, 128, 0, 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[localHead]);
    }

    __aicore__ inline void StageC5(const ChunkRange &chunk, uint32_t valueHead,
                                   uint32_t localHead)
    {
        if (chunk.validRows <= 32) {
            return;
        }
        auto l1Bytes = l1Buf_.Get<uint8_t>();
        auto negX1L1 = l1Bytes[L1::kNegX1 + localHead * L1::kQuadrantStride]
                           .template ReinterpretCast<float>();
        auto tL1 = l1Bytes[L1::kT + localHead * L1::kQuadrantStride]
                       .template ReinterpretCast<float>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[localHead]);

        // Akk[32:M,0:32] = negX1[32:M,0:32] @ T[32,32]。
        auto l0A = l0ABuf_.Get<float>();
        auto l0B = l0BBuf_.Get<float>();
        auto l0C = l0CBuf_.Get<float>();
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
        LoadA(l0A, negX1L1, 32, 32, 32);
        LoadB(l0B, tL1, 32, 32, 32);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fixToM_);
        AscendC::SetHF32Mode(false);
        AscendC::MmadParams akkMmad{};
        akkMmad.m = 32;
        akkMmad.n = 32;
        akkMmad.k = 32;
        akkMmad.cmatrixInitVal = true;
        akkMmad.cmatrixSource = false;
        akkMmad.unitFlag = 0;
        AscendC::Mmad(l0C, l0A, l0B, akkMmad);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mToFix_);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mToFix_);

        const uint32_t bottomRows = chunk.validRows - 32;
        // FP32 结果经 GM ND 转为 L1 NZ，保留 V3 已写入的两个对角块。
        const uint64_t slot = WorkspaceSlotBase(
            workgroup_, localHead, Workspace::kArch22WorkgroupStride,
            Workspace::kArch22SlotStride);
        AscendC::GlobalTensor<float> akkSource;
        akkSource.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kArch22AkkFp32));
        auto l1Fix = AscendC::FixpipeParamsV220(32, 32, 32, 64, false);
        auto akkL1 = l1Bytes[L1::kHeadLane[localHead] + Arch22L1::kAkkInHeadLane]
                         .template ReinterpretCast<float>();
        AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(
            akkSource[32 * 64], l0C, l1Fix);
        if(args_.tiling.stopStage!=7) {
            const uint64_t base=static_cast<uint64_t>(coreCount_)*Workspace::kArch22WorkgroupStride+
                static_cast<uint64_t>(TotalWorkItems(args_.tiling))*(512+2*Shape::kScorePayloadBytes+2*Workspace::kArch22RawScoreBytes);
            AscendC::GlobalTensor<float> snapshot;
            snapshot.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+base+
                (static_cast<uint64_t>(currentWork_)*2+localHead)*0x7000+0x3000));
            AscendC::Fixpipe<float,float,AscendC::CFG_ROW_MAJOR>(snapshot[32*64],l0C,l1Fix);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[localHead]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[localHead]);
        AscendC::Nd2NzParams akkCopy{};
        akkCopy.ndNum = 1;
        akkCopy.nValue = 64;
        akkCopy.dValue = 64;
        akkCopy.srcDValue = 64;
        akkCopy.dstNzNStride = 1;
        akkCopy.dstNzC0Stride = 64;
        AscendC::DataCopy(akkL1, akkSource, akkCopy);
        if constexpr (CompilePolicy::outputAkk) {
            AscendC::GlobalTensor<DataT> akkOutput;
            akkOutput.SetGlobalBuffer(
                reinterpret_cast<__gm__ DataT *>(args_.akk) +
                    AOutputOffset(args_.tiling, chunk, valueHead) +
                    32 * Shape::kChunkRows,
                bottomRows * Shape::kChunkRows);
            auto outputFix = AscendC::FixpipeParamsV220(
                32, bottomRows, 32, Shape::kChunkRows, false);
            outputFix.quantPre = (CompilePolicy::fp16 ? QuantMode_t::F322F16 : QuantMode_t::F322BF16);
            AscendC::Fixpipe<DataT, float, AscendC::CFG_ROW_MAJOR>(
                akkOutput, l0C, outputFix);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[localHead]);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fixToM_);
    }

    __aicore__ inline void StageC7(const ChunkRange &chunk,
                                   uint32_t groupBegin,
                                   uint32_t activeHeads,
                                   uint32_t pair,
                                   uint16_t freeFlagId)
    {
        const uint32_t m = chunk.validRows > 32 ? 64 : 32;
        auto l1Bytes = l1Buf_.Get<uint8_t>();
        // 两个 pair 复用两条 FP32 lane；等待上一 pair 的最后一次 MTE1 读取。
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(rhsLaneFree_);
        AscendC::Nd2NzParams copy{};
        copy.ndNum = 1;
        copy.nValue = m;
        copy.dValue = Shape::kHeadDim;
        copy.srcDValue = Shape::kHeadDim;
        copy.dstNzNStride = 1;
        copy.dstNzC0Stride = m;
        for (uint32_t headInPair = 0; headInPair < 2; ++headInPair) {
            const uint32_t localHead = pair * 2 + headInPair;
            if (localHead >= activeHeads) {
                continue;
            }
            const uint64_t slot = WorkspaceSlotBase(
                workgroup_, localHead, Workspace::kArch22WorkgroupStride,
                Workspace::kArch22SlotStride);
            auto kBetaL1 = l1Bytes[Arch22L1::kRhsLane[headInPair]]
                               .template ReinterpretCast<float>();
            auto vBetaL1 = l1Bytes[Arch22L1::kRhsLane[headInPair] + Arch22L1::kRhsVBeta]
                               .template ReinterpretCast<float>();
            AscendC::GlobalTensor<float> kBetaRelay, vBetaRelay;
            kBetaRelay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                args_.workspace + slot + Workspace::kArch22RhsKBetaG));
            vBetaRelay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                args_.workspace + slot + Workspace::kArch22RhsVBeta));
            AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                              AscendC::DcciDst::CACHELINE_OUT>(kBetaRelay);
            AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                              AscendC::DcciDst::CACHELINE_OUT>(vBetaRelay);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            AscendC::DataCopy(kBetaL1, kBetaRelay, copy);
            AscendC::DataCopy(vBetaL1, vBetaRelay, copy);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
        // 两个 RHS 均已离开 GM，维持原有的提前归还协议。
        if (UseA5PreparePipeline(args_.tiling)) {
            for (uint32_t head = 0; head < activeHeads; ++head) {
                AscendC::CrossCoreSetFlag<0x4, PIPE_MTE2>(
                    head * A5PrepareSignal::kAivStride + freeFlagId);
            }
        } else {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(freeFlagId);
        }

        for (uint32_t headInPair = 0; headInPair < 2; ++headInPair) {
            const uint32_t localHead = pair * 2 + headInPair;
            if (localHead >= activeHeads) {
                continue;
            }
            if (chunk.validRows > 32) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[localHead]);
            }
            auto akkL1 = l1Bytes[L1::kHeadLane[localHead] + Arch22L1::kAkkInHeadLane]
                             .template ReinterpretCast<float>();
            auto l0A = l0ABuf_.Get<float>();
            auto l0B = l0BBuf_.Get<float>();
            auto l0C = l0CBuf_.Get<float>();
            const uint64_t out = HeadTensorOffset(
                args_.tiling, chunk, groupBegin + localHead, args_.tiling.headDim);
            AscendC::SetHF32Mode(false);
            for (uint32_t rhs = 0; rhs < 2; ++rhs) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
                LoadA(l0A, akkL1, m, m, 64);
                auto rhsL1 = l1Bytes[Arch22L1::kRhsLane[headInPair] + rhs * Arch22L1::kRhsVBeta]
                                 .template ReinterpretCast<float>();
                LoadB(l0B, rhsL1, m, 128, m);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fixToM_);
                AscendC::MmadParams mm{};
                mm.m = m;
                mm.n = Shape::kHeadDim;
                mm.k = m;
                mm.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0A, l0B, mm);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mToFix_);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mToFix_);
                auto fix = AscendC::FixpipeParamsV220(
                    args_.tiling.headDim, chunk.validRows, m, args_.tiling.headDim, false);
                fix.quantPre = (CompilePolicy::fp16 ? QuantMode_t::F322F16 : QuantMode_t::F322BF16);
                if (rhs == 0) {
                    AscendC::Fixpipe<DataT, float, AscendC::CFG_ROW_MAJOR>(wGm_[out], l0C, fix);
                } else {
                    AscendC::Fixpipe<DataT, float, AscendC::CFG_ROW_MAJOR>(uGm_[out], l0C, fix);
                }
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fixToM_);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(rhsLaneFree_);
    }

    // FP32 C0=8, M0/N0=16. See CATLASS ascend950 copies:
    // L1 zN -> L0A zN; L1 zN -> L0B nZ (transpose physical data).
    __aicore__ inline void LoadA(AscendC::LocalTensor<float> dst,
        AscendC::LocalTensor<float> src, uint32_t m, uint32_t k,
        uint32_t srcRows, uint32_t rowFractal = 0, uint32_t dstRows = 0)
    {
        AscendC::LoadData2DParamsV2 p{};
        p.mStartPosition = rowFractal;
        p.mStep = m / 16;
        p.kStep = k / 8;
        p.srcStride = srcRows / 16;
        p.dstStride = (dstRows == 0 ? m : dstRows) / 16;
        p.ifTranspose = false;
        AscendC::LoadData(dst, src, p);
    }
    __aicore__ inline void LoadB(AscendC::LocalTensor<float> dst,
        AscendC::LocalTensor<float> src, uint32_t k, uint32_t n,
        uint32_t srcRows)
    {
        AscendC::LoadData2DParamsV2 p{};
        p.mStep = k / 16;
        p.kStep = ((n / 8 + 1) / 2) * 2;
        p.srcStride = srcRows / 16;
        p.dstStride = n / 16;
        p.ifTranspose = true;
        AscendC::LoadData(dst, src, p);
    }
    __aicore__ inline void LoadBTranspose(AscendC::LocalTensor<float> dst,
        AscendC::LocalTensor<float> src, uint32_t n, uint32_t k)
    {
        AscendC::LoadData2DParamsV2 p{};
        p.mStep = n / 16;
        p.kStep = k / 8;
        p.srcStride = n / 16;
        p.dstStride = n / 16;
        p.ifTranspose = false;
        AscendC::LoadData(dst, src, p);
    }

    __aicore__ inline void ReleaseEvents()
    {
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_M>(mte1ToM_);
        pipe_->ReleaseEventID<AscendC::HardEvent::M_MTE1>(mToMte1_);
        pipe_->ReleaseEventID<AscendC::HardEvent::M_FIX>(mToFix_);
        pipe_->ReleaseEventID<AscendC::HardEvent::FIX_M>(fixToM_);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(rhsLaneFree_);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(scoreLaneFree_);
        for (uint32_t head = 0; head < Shape::kHeadsPerGroup; ++head) {
            pipe_->ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[head]);
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(tReady_[head]);
            pipe_->ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(fixToMte1_[head]);
        }
    }

    uint32_t currentWork_ = 0;
    PrepareKernelArgs args_{};
    AscendC::TPipe *pipe_ = nullptr;
    uint32_t workgroup_ = 0;
    uint32_t coreCount_ = 0;
    AscendC::TBuf<AscendC::TPosition::A1> l1Buf_{};
    AscendC::TBuf<AscendC::TPosition::A2> l0ABuf_{};
    AscendC::TBuf<AscendC::TPosition::B2> l0BBuf_{};
    AscendC::TBuf<AscendC::TPosition::CO1> l0CBuf_{};
    AscendC::TEventID mte2ToMte1_{};
    AscendC::TEventID mte1ToM_{};
    AscendC::TEventID mToMte1_{};
    AscendC::TEventID mToFix_{};
    AscendC::TEventID fixToM_{};
    AscendC::TEventID fixToMte2_[Shape::kHeadsPerGroup]{};
    AscendC::TEventID tReady_[Shape::kHeadsPerGroup]{};
    AscendC::TEventID fixToMte1_[Shape::kHeadsPerGroup]{};
    AscendC::TEventID scoreLaneFree_{};
    AscendC::TEventID rhsLaneFree_{};
    AscendC::GlobalTensor<DataT> wGm_{};
    AscendC::GlobalTensor<DataT> uGm_{};
};

} // namespace Gdn2Prepare::Arch35

#endif // ARCH35_CHUNK_GDN2_FWD_PREPARE_CUBE_H
