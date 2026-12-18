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

    __aicore__ inline void ProcessPerHeadBaseline()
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

    __aicore__ inline void ProcessPerHead()
    {
        if (!UseA5FourHeadPipeline(args_.tiling)) {
            ProcessPerHeadBaseline();
            return;
        }
        using namespace A5PrepareSignal;
        bool initialized[Shape::kA5FourHeadGroup] = {};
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
                    AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(CubeFlag(kSlotFree, head));
                    initialized[head] = true;
                }
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(scoreLaneFree_);
            for (uint32_t head = 0; head < heads; ++head) {
                if (head == Shape::kHeadsPerGroup) {
                    WaitForL1Reads();
                }
                AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(CubeFlag(kPayloadReady, head));
                StageC2(chunk, head);
                AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(CubeFlag(kScoreReady, head));
            }
            if (heads > Shape::kHeadsPerGroup) {
                // V3 for the first pair can be ready while the second C2 is
                // still reading the reused score lanes.
                WaitForL1Reads();
            }
            for (uint32_t first = 0; first < heads; first += Shape::kHeadsPerGroup) {
                const uint32_t limit = first + Shape::kHeadsPerGroup;
                const uint32_t last = heads < limit ? heads : limit;
                for (uint32_t head = first; head < last; ++head) {
                    AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(CubeFlag(kPayloadReady, head));
                    StageC4(chunk, head);
                    AscendC::CrossCoreSetFlag<0x4, PIPE_MTE2>(CubeFlag(kV3Consumed, head));
                }
                for (uint32_t head = first; head < last; ++head) {
                    StageC5(chunk, begin + head, head);
                }
                for (uint32_t head = first; head < last; ++head) {
                    AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(CubeFlag(kPayloadReady, head));
                }
                StageC7(chunk, begin, heads, first / Shape::kHeadsPerGroup, kSlotFree);
                if (last < heads) {
                    // C7 still reads Akk from the first pair's L1 lanes.
                    WaitForL1Reads();
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(scoreLaneFree_);
        }
    }

    __aicore__ inline void WaitForL1Reads()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(scoreLaneFree_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(scoreLaneFree_);
    }

    __aicore__ inline uint32_t ActiveSubChunks(uint32_t validRows) const
    {
        const uint32_t count = CeilDiv(validRows, Shape::kSubChunkRows);
        return count > Shape::kSubChunkCount ? Shape::kSubChunkCount : count;
    }

    __aicore__ inline void StageC2(const ChunkRange &chunk,
                                   uint32_t localHead)
    {
        const uint64_t slot = PrepareSlotBase(args_.tiling, workgroup_, localHead);
        AscendC::GlobalTensor<float> payload;
        payload.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kPayload));
        const uint32_t lane = localHead % Shape::kHeadsPerGroup;
        auto l1Bytes = l1Buf_.Get<uint8_t>();
        auto scoreL1 = l1Bytes[L1::kHeadLane[lane]].template ReinterpretCast<float>();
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
        const uint32_t used=ActiveSubChunks(chunk.validRows);
        const bool liveOnly=UseA5FourHeadPipeline(args_.tiling) && chunk.validRows>0 && chunk.validRows<64 &&
            !CompilePolicy::fp16 && CompilePolicy::gateMode==GateMode::SafeSigmoid && args_.tiling.lowerBound>=-5.0F;
        copy.nValue = liveOnly?16*used:Shape::kChunkRows;
        copy.dstNzC0Stride = Shape::kChunkRows;
        // C2 读入的 V1 payload 同样来自 AIV，按同一方式加固。
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(payload);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::DataCopy(scoreL1[ScorePayload::kQPlus / sizeof(float)],
                          payload[ScorePayload::kQPlus / sizeof(float)], copy);
        AscendC::DataCopy(scoreL1[ScorePayload::kKPlus / sizeof(float)],
                          payload[ScorePayload::kKPlus / sizeof(float)], copy);
        const bool privateL1 = DirectMinusLaunch<CompilePolicy>(args_.tiling);
        for (uint32_t s = 0; s < (privateL1 ? 0U : (liveOnly ? used : Shape::kSubChunkCount)); ++s) {
            copy.nValue = Shape::kPrefixRows[s];
            copy.dstNzC0Stride = Shape::kPrefixRows[s];
            AscendC::DataCopy(scoreL1[ScorePayload::kKMinus[s] / sizeof(float)],
                              payload[ScorePayload::kKMinus[s] / sizeof(float)], copy);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);

        const uint32_t active = ActiveSubChunks(chunk.validRows);
        // DTM: same padded [2x16,n] direct FIX as full; V3 compacts final band.
        const bool directRawScore = UseA5FullChunkForward(args_.tiling, chunk) || (CompilePolicy::useExp2 && !CompilePolicy::fp16 && CompilePolicy::gateMode==GateMode::SafeSigmoid && UseA5FourHeadPipeline(args_.tiling) && args_.tiling.lowerBound>=-5.0F && chunk.validRows>0 && chunk.validRows<64);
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
            auto minus = privateL1 ? l1Bytes[DirectMinusByte(localHead, s)].template ReinterpretCast<float>()
                                   : scoreL1[ScorePayload::kKMinus[s] / sizeof(float)];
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
                const uint32_t rawBase = A5RawScoreOffset(args_.tiling, localHead);
                AscendC::LocalTensor<float> rawUb(AscendC::TPosition::VECCALC,
                    rawBase + stackedBand * sizeof(float), 2 * Shape::kSubChunkRows * n);
                AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fix{};
                fix.nSize = n;
                fix.mSize = 2 * Shape::kSubChunkRows;
                fix.srcStride = 2 * Shape::kSubChunkRows;
                fix.dstStride = n;
                fix.quantPre = QuantMode_t::NoQuant;
                fix.dualDstCtl = 0;
                fix.subBlockId = localHead % Shape::kAivPerAic;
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
        // V3 has already published BF16 Aqk/Akk and C5 is a no-op for <=16.
        // Keep the outer V3Consumed ack on PIPE_MTE2; no private FP32 relay.
        if(UseA5FourHeadPipeline(args_.tiling) && chunk.validRows>0 && chunk.validRows<=16) return;

        const uint64_t slot = PrepareSlotBase(args_.tiling, workgroup_, localHead);
        const uint32_t lane = localHead % Shape::kHeadsPerGroup;
        auto l1Bytes = l1Buf_.Get<uint8_t>();
        auto akkL1 = l1Bytes[L1::kHeadLane[lane] + Arch22L1::kAkkInHeadLane]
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
        if(UseA5FourHeadPipeline(args_.tiling) && chunk.validRows>16 && chunk.validRows<=32) {
            akkCopy.nValue=32;akkCopy.dValue=32; // GM row stride and physical L1 tile-row stride remain 64.
        }
        if(UseA5FourHeadPipeline(args_.tiling) && chunk.validRows>32 && chunk.validRows<=48) {
            akkCopy.nValue=48;akkCopy.dValue=48; // source stride 64, destination NZ row stride 64.
        }
        AscendC::DataCopy(akkL1, akkSource, akkCopy);

        if(UseA5FourHeadPipeline(args_.tiling)&&chunk.validRows>16) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
            return; // C5 owns coefficient expansion, including publishing the actual Akk.
        }
        if (chunk.validRows <= 32) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
            return;
        }

        AscendC::GlobalTensor<float> payload;
        payload.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kPayload));
        auto bL1 = l1Bytes[L1::kHeadLane[lane]].template ReinterpretCast<float>();
        auto x0L1 = l1Bytes[L1::kX0 + lane * L1::kQuadrantStride]
                        .template ReinterpretCast<float>();
        auto negX1L1 = l1Bytes[L1::kNegX1 + lane * L1::kQuadrantStride]
                           .template ReinterpretCast<float>();
        auto tL1 = l1Bytes[L1::kT + lane * L1::kQuadrantStride]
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
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[lane]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[lane]);
        AscendC::DataCopy(tL1, tRelay, AscendC::DataCopyParams(1, 128, 0, 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[lane]);
    }

    __aicore__ inline void StageC5(const ChunkRange &chunk, uint32_t valueHead,
                                   uint32_t localHead)
    {
        if(UseA5FourHeadPipeline(args_.tiling)&&chunk.validRows>16) {
          const uint32_t lane=localHead%Shape::kHeadsPerGroup;
          auto l1Bytes=l1Buf_.Get<uint8_t>();
          auto akkL1=l1Bytes[L1::kHeadLane[lane]+Arch22L1::kAkkInHeadLane].template ReinterpretCast<float>();
          auto l0A=l0ABuf_.Get<float>();auto l0B=l0BBuf_.Get<float>();auto l0C=l0CBuf_.Get<float>();
          const uint64_t slot=PrepareSlotBase(args_.tiling,workgroup_,localHead);
          AscendC::GlobalTensor<float> panelGm;
          panelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+slot+Workspace::kArch22AkkFp32));
          AscendC::GlobalTensor<DataT> akkOut;
          akkOut.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(args_.akk)+AOutputOffset(args_.tiling,chunk,valueHead));
          // Recursively complete X_bottom,left = X_bottom * (-L_cross * X_top).
          // Two 16x16 joins then one 32x32 join; all FP32 until public BF16.
          auto tmpL1=l1Bytes[L1::kT+lane*L1::kQuadrantStride].template ReinterpretCast<float>();
          AscendC::GlobalTensor<float> tmpGm;
          tmpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args_.workspace+slot+Workspace::kArch22TRelay));
          // Two independent 16x16 products fit the diagonal blocks of a single
          // [A0;A1]*[B0 B1] (32x16)*(16x32) multiply. Off-diagonal results
          // live only in scratch L0C and are never published or reused.
          const bool packedLevel = !CompilePolicy::fp16 && CompilePolicy::useExp2 &&
              CompilePolicy::gateMode==GateMode::SafeSigmoid && args_.tiling.lowerBound>=-5.0F &&
              args_.tiling.stopStage==7 && chunk.validRows==64 && UseA5FullChunkForward(args_.tiling,chunk);
          if (packedLevel) {
            for (uint32_t phase=0;phase<2;++phase) {
              AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
              for(uint32_t g=0;g<2;++g) {
                const uint32_t base=32*g,bottom=base+16;
                const uint32_t xt=base*64+base*8,xb=bottom*64+bottom*8,xc=base*64+bottom*8;
                LoadA(l0A[g*128],akkL1[phase?xb:xc],16,16,64,0,32);
                AscendC::LoadData2DParamsV2 bp{};
                bp.mStep=1;bp.kStep=2;bp.srcStride=phase?1:4;bp.dstStride=2;bp.ifTranspose=true;
                if (phase) {AscendC::LoadData(l0B[g*128],tmpL1[g*256],bp);}
                else {AscendC::LoadData(l0B[g*128],akkL1[xt],bp);}
              }
              AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
              AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
              AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fixToM_);
              AscendC::SetHF32Mode(false);AscendC::MmadParams mm{};
              mm.m=32;mm.n=32;mm.k=16;mm.cmatrixInitVal=true;
              AscendC::Mmad(l0C,l0A,l0B,mm);
              AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
              AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mToFix_);AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mToFix_);
              for(uint32_t g=0;g<2;++g) {
                const uint32_t base=32*g,bottom=base+16,xc=base*64+bottom*8;
                // FP32 CO1 before channel split is NZ, source C0=16 values.
                const uint32_t cOff=g*(16*32+16*16);
                AscendC::DataCopyCO12DstParams cp{};cp.nSize=16;cp.mSize=16;cp.srcStride=32;
                cp.dstStride=phase?64:16;cp.quantPre=QuantMode_t::NoQuant;cp.nz2ndEn=false;
                cp.reluPre=false;cp.unitFlag=0;cp.channelSplit=true;
                if(!phase){AscendC::DataCopy(tmpL1[g*256],l0C[cOff],cp);}
                else {
                  AscendC::DataCopy(akkL1[xc],l0C[cOff],cp);
                  auto fx=AscendC::FixpipeParamsV220(16,16,32,64,false);fx.quantPre=QuantMode_t::F322BF16;
                  AscendC::Fixpipe<DataT,float,AscendC::CFG_ROW_MAJOR>(akkOut[bottom*64+base],l0C[cOff],fx);
                }
              }
              AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fixToM_);
              AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(fixToMte1_[lane]);
              AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(fixToMte1_[lane]);
            }
          }
          for(uint32_t join=packedLevel?2U:0U;join<3;++join) {
            const uint32_t d=join<2?16u:32u, base=join==1?32u:0u, bottom=base+d;
            if(chunk.validRows<=bottom) continue;
            const uint32_t liveBottom=chunk.validRows-bottom<d?chunk.validRows-bottom:d;
            const uint32_t xt=base*64+base*8, xb=bottom*64+bottom*8, xc=base*64+bottom*8;
            // In the final 32+16 tail join, only the first 16 bottom rows and
            // first 16 columns of X_bottom exist. Previous FP32 tile order is unchanged.
            const uint32_t m=(join==2 && chunk.validRows<=48)?16u:d;
            for(uint32_t stage=0;stage<2;++stage) {
              const uint32_t k=stage==0?d:m;
              AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
              if(stage==0) {LoadA(l0A,akkL1[xc],m,k,64);LoadB(l0B,akkL1[xt],d,d,64);}
              else {LoadA(l0A,akkL1[xb],m,k,64);LoadB(l0B,tmpL1,k,d,m);}
              AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
              AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fixToM_);AscendC::SetHF32Mode(false);
              AscendC::MmadParams mm{};mm.m=m;mm.n=d;mm.k=k;mm.cmatrixInitVal=true;
              AscendC::Mmad(l0C,l0A,l0B,mm);AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
              AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mToFix_);AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mToFix_);
              AscendC::DataCopyCO12DstParams cp{};cp.nSize=d;cp.mSize=m;cp.dstStride=stage==0?m:64;cp.srcStride=m;
              cp.quantPre=QuantMode_t::NoQuant;cp.nz2ndEn=false;cp.reluPre=false;cp.unitFlag=0;cp.channelSplit=true;
              if(stage==0) {AscendC::DataCopy(tmpL1,l0C,cp);}
              else {
                // Final join is the last user of private FP32 panels. The BF16
                // four-head full path below refills this lane from the PUBLIC matrix
                // before it is read. All earlier recursive joins still need their L1 copy.
                const bool publicReloadOnly = !CompilePolicy::fp16 &&
                    chunk.validRows == 64 && args_.tiling.stopStage == 7 &&
                    UseA5FullChunkForward(args_.tiling,chunk);
                if (join != 2 || !publicReloadOnly) {
                    AscendC::DataCopy(akkL1[xc],l0C,cp);
                }
                auto fix=AscendC::FixpipeParamsV220(d,liveBottom,m,64,false);fix.quantPre=QuantMode_t::F322BF16;
                AscendC::Fixpipe<DataT,float,AscendC::CFG_ROW_MAJOR>(akkOut[bottom*64+base],l0C,fix);
              }
              AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fixToM_);
              AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(fixToMte1_[lane]);
              AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(fixToMte1_[lane]);
            }
          }
          if(chunk.validRows>32) {AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[lane]);}
          return;
        }

        if (chunk.validRows <= 32) {
            return;
        }
        const uint32_t lane = localHead % Shape::kHeadsPerGroup;
        auto l1Bytes = l1Buf_.Get<uint8_t>();
        auto negX1L1 = l1Bytes[L1::kNegX1 + lane * L1::kQuadrantStride]
                           .template ReinterpretCast<float>();
        auto tL1 = l1Bytes[L1::kT + lane * L1::kQuadrantStride]
                       .template ReinterpretCast<float>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[lane]);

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
        const uint64_t slot = PrepareSlotBase(args_.tiling, workgroup_, localHead);
        AscendC::GlobalTensor<float> akkSource;
        akkSource.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            args_.workspace + slot + Workspace::kArch22AkkFp32));
        auto l1Fix = AscendC::FixpipeParamsV220(32, 32, 32, 64, false);
        auto akkL1 = l1Bytes[L1::kHeadLane[lane] + Arch22L1::kAkkInHeadLane]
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
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[lane]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[lane]);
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
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[lane]);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fixToM_);
    }

    // FLA b0de6fc8: public BF16 Akk and BF16(k*b*exp(G)), BF16(v*w),
    // FP32 dot accumulation, BF16 W/U. C2 and C4/C5 stay in full FP32.
    __aicore__ inline void StageC7FlaBf(const ChunkRange &chunk,uint32_t groupBegin,
        uint32_t activeHeads,uint32_t pair,uint16_t freeFlagId) {
        using namespace A5PrepareSignal;
        auto l1=l1Buf_.Get<uint8_t>();
        // C2's last MTE1 read precedes WaitForL1Reads. Only then borrow the
        // retired K+ lane for K and V. The return edge is scoreLaneFree_
        // after BOTH C7 MTE1 reads, never the earlier kSlotFree to AIV.
        const bool privateL1 = DirectMinusLaunch<CompilePolicy>(args_.tiling);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(rhsLaneFree_);
        // C5 has finished all cross-quadrant public GM FIX stores before we
        // replace its dead private FP32 Akk L1 scratch with the public BF16 matrix.
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[0]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[0]);
        AscendC::Nd2NzParams cp{};cp.ndNum=1;cp.nValue=64;cp.dstNzNStride=1;cp.dstNzC0Stride=64;
        for(uint32_t h=0;h<2;++h) {
            const uint32_t head=pair*2+h;if(head>=activeHeads)continue;
            const uint64_t slot=PrepareSlotBase(args_.tiling,workgroup_,head);
            AscendC::GlobalTensor<bfloat16_t> matrix,kb,vb;
            matrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args_.akk)+AOutputOffset(args_.tiling,chunk,groupBegin+head));
            kb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args_.workspace+slot+Workspace::kArch22RhsKBetaG));
            vb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args_.workspace+slot+Workspace::kArch22RhsVBeta));
            AscendC::DataCacheCleanAndInvalid<bfloat16_t,AscendC::CacheLine::ENTIRE_DATA_CACHE,AscendC::DcciDst::CACHELINE_OUT>(matrix);
            AscendC::DataCacheCleanAndInvalid<bfloat16_t,AscendC::CacheLine::ENTIRE_DATA_CACHE,AscendC::DcciDst::CACHELINE_OUT>(kb);
            AscendC::DataCacheCleanAndInvalid<bfloat16_t,AscendC::CacheLine::ENTIRE_DATA_CACHE,AscendC::DcciDst::CACHELINE_OUT>(vb);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            auto al=l1[L1::kHeadLane[h]+Arch22L1::kAkkInHeadLane].template ReinterpretCast<bfloat16_t>();
            auto kl=l1[privateL1 ? L1::kHeadLane[h]+0x8000 : Arch22L1::kRhsLane[h]].template ReinterpretCast<bfloat16_t>();
            auto vl=l1[privateL1 ? L1::kHeadLane[h]+0xC000 : Arch22L1::kRhsLane[h]+Arch22L1::kRhsVBeta].template ReinterpretCast<bfloat16_t>();
            cp.dValue=64;cp.srcDValue=64;AscendC::DataCopy(al,matrix,cp);
            cp.dValue=128;cp.srcDValue=128;AscendC::DataCopy(kl,kb,cp);AscendC::DataCopy(vl,vb,cp);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
        for(uint32_t h=0;h<2 && pair*2+h<activeHeads;++h)
            AscendC::CrossCoreSetFlag<0x4,PIPE_MTE2>(CubeFlag(freeFlagId,pair*2+h));
        for(uint32_t h=0;h<2 && pair*2+h<activeHeads;++h) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[h]);
            auto al=l1[L1::kHeadLane[h]+Arch22L1::kAkkInHeadLane].template ReinterpretCast<bfloat16_t>();
            auto kl=l1[privateL1 ? L1::kHeadLane[h]+0x8000 : Arch22L1::kRhsLane[h]].template ReinterpretCast<bfloat16_t>();
            auto vl=l1[privateL1 ? L1::kHeadLane[h]+0xC000 : Arch22L1::kRhsLane[h]+Arch22L1::kRhsVBeta].template ReinterpretCast<bfloat16_t>();
            auto la=l0ABuf_.Get<bfloat16_t>();auto lb=l0BBuf_.Get<bfloat16_t>();auto lc=l0CBuf_.Get<float>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
            AscendC::LoadData2DParamsV2 aa{};aa.mStep=4;aa.kStep=4;aa.srcStride=4;aa.dstStride=4;aa.ifTranspose=false;
            AscendC::LoadData(la,al,aa);
            AscendC::LoadData2DParamsV2 bb{};bb.mStep=4;bb.kStep=8;bb.srcStride=4;bb.dstStride=8;bb.ifTranspose=true;
            AscendC::LoadData(lb,kl,bb);AscendC::LoadData(lb[8192],vl,bb);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fixToM_);
            AscendC::SetHF32Mode(false);AscendC::MmadParams mm{};mm.m=64;mm.n=128;mm.k=64;mm.cmatrixInitVal=true;
            AscendC::Mmad(lc,la,lb,mm);AscendC::Mmad(lc[8192],la,lb[8192],mm);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mToFix_);AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mToFix_);
            const uint64_t dst=HeadTensorOffset(args_.tiling,chunk,groupBegin+pair*2+h,128);
            auto fx=AscendC::FixpipeParamsV220(128,64,64,128,false);fx.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<DataT,float,AscendC::CFG_ROW_MAJOR>(wGm_[dst],lc,fx);
            AscendC::Fixpipe<DataT,float,AscendC::CFG_ROW_MAJOR>(uGm_[dst],lc[8192],fx);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fixToM_);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(rhsLaneFree_);
    }

    __aicore__ inline void StageC7TailFlaBf(const ChunkRange &chunk,uint32_t groupBegin,
        uint32_t activeHeads,uint32_t pair,uint16_t freeFlagId) {
        using namespace A5PrepareSignal;
        const uint32_t live=chunk.validRows, m=((live+15)/16)*16, blocks=m/16;
        auto l1=l1Buf_.Get<uint8_t>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(rhsLaneFree_);
        // C5 has finished all cross-quadrant public GM FIX stores before we
        // replace its dead private FP32 Akk L1 scratch with the public BF16 matrix.
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[0]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(fixToMte2_[0]);
        AscendC::Nd2NzParams cp{};cp.ndNum=1;cp.nValue=m;cp.dstNzNStride=1;cp.dstNzC0Stride=m;
        for(uint32_t h=0;h<2;++h) {
            const uint32_t head=pair*2+h;if(head>=activeHeads)continue;
            const uint64_t slot=PrepareSlotBase(args_.tiling,workgroup_,head);
            AscendC::GlobalTensor<bfloat16_t> matrix,kb,vb;
            matrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args_.akk)+AOutputOffset(args_.tiling,chunk,groupBegin+head));
            kb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args_.workspace+slot+Workspace::kArch22RhsKBetaG));
            vb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args_.workspace+slot+Workspace::kArch22RhsVBeta));
            AscendC::DataCacheCleanAndInvalid<bfloat16_t,AscendC::CacheLine::ENTIRE_DATA_CACHE,AscendC::DcciDst::CACHELINE_OUT>(matrix);
            AscendC::DataCacheCleanAndInvalid<bfloat16_t,AscendC::CacheLine::ENTIRE_DATA_CACHE,AscendC::DcciDst::CACHELINE_OUT>(kb);
            AscendC::DataCacheCleanAndInvalid<bfloat16_t,AscendC::CacheLine::ENTIRE_DATA_CACHE,AscendC::DcciDst::CACHELINE_OUT>(vb);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            auto al=l1[L1::kHeadLane[h]+Arch22L1::kAkkInHeadLane].template ReinterpretCast<bfloat16_t>();
            auto kl=l1[Arch22L1::kRhsLane[h]].template ReinterpretCast<bfloat16_t>();
            auto vl=l1[Arch22L1::kRhsLane[h]+Arch22L1::kRhsVBeta].template ReinterpretCast<bfloat16_t>();
            cp.nValue=live;cp.dValue=m;cp.srcDValue=64;AscendC::DataCopy(al,matrix,cp);
            cp.nValue=m;cp.dValue=128;cp.srcDValue=128;AscendC::DataCopy(kl,kb,cp);AscendC::DataCopy(vl,vb,cp);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1_);
        for(uint32_t h=0;h<2 && pair*2+h<activeHeads;++h)
            AscendC::CrossCoreSetFlag<0x4,PIPE_MTE2>(CubeFlag(freeFlagId,pair*2+h));
        for(uint32_t h=0;h<2 && pair*2+h<activeHeads;++h) {
            if(live > 32) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[h]);
            auto al=l1[L1::kHeadLane[h]+Arch22L1::kAkkInHeadLane].template ReinterpretCast<bfloat16_t>();
            auto kl=l1[Arch22L1::kRhsLane[h]].template ReinterpretCast<bfloat16_t>();
            auto vl=l1[Arch22L1::kRhsLane[h]+Arch22L1::kRhsVBeta].template ReinterpretCast<bfloat16_t>();
            auto la=l0ABuf_.Get<bfloat16_t>();auto lb=l0BBuf_.Get<bfloat16_t>();auto lc=l0CBuf_.Get<float>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
            AscendC::LoadData2DParamsV2 aa{};aa.mStep=blocks;aa.kStep=blocks;aa.srcStride=blocks;aa.dstStride=blocks;aa.ifTranspose=false;
            AscendC::LoadData(la,al,aa);
            AscendC::LoadData2DParamsV2 bb{};bb.mStep=blocks;bb.kStep=8;bb.srcStride=blocks;bb.dstStride=8;bb.ifTranspose=true;
            AscendC::LoadData(lb,kl,bb);AscendC::LoadData(lb[8192],vl,bb);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mte1ToM_);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fixToM_);
            AscendC::SetHF32Mode(false);AscendC::MmadParams mm{};mm.m=m;mm.n=128;mm.k=m;mm.cmatrixInitVal=true;
            AscendC::Mmad(lc,la,lb,mm);AscendC::Mmad(lc[8192],la,lb[8192],mm);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mToMte1_);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mToFix_);AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mToFix_);
            const uint64_t dst=HeadTensorOffset(args_.tiling,chunk,groupBegin+pair*2+h,128);
            auto fx=AscendC::FixpipeParamsV220(128,live,m,128,false);fx.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<DataT,float,AscendC::CFG_ROW_MAJOR>(wGm_[dst],lc,fx);
            AscendC::Fixpipe<DataT,float,AscendC::CFG_ROW_MAJOR>(uGm_[dst],lc[8192],fx);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fixToM_);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(rhsLaneFree_);
    }

    __aicore__ inline void StageC7(const ChunkRange &chunk,
                                   uint32_t groupBegin,
                                   uint32_t activeHeads,
                                   uint32_t pair,
                                   uint16_t freeFlagId)
    {
        if constexpr (!CompilePolicy::fp16) {
            if (UseA5FourHeadPipeline(args_.tiling) && chunk.validRows > 0 && chunk.validRows < 64 && CompilePolicy::gateMode == GateMode::SafeSigmoid && args_.tiling.lowerBound >= -5.0F) {
                StageC7TailFlaBf(chunk,groupBegin,activeHeads,pair,freeFlagId);
                return;
            }
            if (UseA5FourHeadPipeline(args_.tiling) && UseA5FullChunkForward(args_.tiling,chunk)) {
                StageC7FlaBf(chunk,groupBegin,activeHeads,pair,freeFlagId);
                return;
            }
        }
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
            const uint64_t slot = PrepareSlotBase(args_.tiling, workgroup_, localHead);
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
            using namespace A5PrepareSignal;
            const uint32_t first = pair * Shape::kHeadsPerGroup;
            const uint32_t limit = first + Shape::kHeadsPerGroup;
            for (uint32_t head = first; head < limit && head < activeHeads; ++head) {
                AscendC::CrossCoreSetFlag<0x4, PIPE_MTE2>(
                    CubeFlag(freeFlagId, head));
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
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(tReady_[headInPair]);
            }
            auto akkL1 = l1Bytes[L1::kHeadLane[headInPair] + Arch22L1::kAkkInHeadLane]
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
