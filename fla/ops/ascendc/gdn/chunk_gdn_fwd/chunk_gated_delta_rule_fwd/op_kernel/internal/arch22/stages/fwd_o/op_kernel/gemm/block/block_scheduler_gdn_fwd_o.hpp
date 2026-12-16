/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef CATLASS_GEMM_SCHEDULER_GDN_FWD_O_HPP
#define CATLASS_GEMM_SCHEDULER_GDN_FWD_O_HPP

#include "../../chunk_fwd_o_struct.h"
#include "../../../../../../common/gdn_core_budget_policy.h"

constexpr uint32_t GDN_FWD_O_PING_PONG_STAGES = 2;

namespace Catlass::Gemm::Block {


struct GDNFwdOOffsets {
    int64_t qkOffset;
    int64_t ovOffset;
    int64_t hOffset;
    int64_t gOffset;
    int64_t attnWorkOffset;
    int64_t hvWorkOffset;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    int64_t hWorkOffset;
#endif
    uint32_t vBlockOffset;
    uint32_t vBlockDim;
    bool isFinalState;
    uint32_t blockTokens;
    // for debug
    uint32_t batchIdx;
    uint32_t headIdx;
    uint32_t chunkIdx;
    // ho idle pipeline notify key, only written on the new path
    uint32_t compactSequence;
    uint32_t localChunk;

};

template <int kStaticV = 0, int kStaticBT = 0>
struct BlockSchedulerGdnFwdO {
    uint32_t shapeBatch;
    uint32_t seqlen;
    uint32_t kNumHead;
    uint32_t vNumHead;
    uint32_t kHeadDim;
    __aicore__ inline uint32_t ValueDim() const
    {
        if constexpr (kStaticV != 0) {
            return static_cast<uint32_t>(kStaticV);
        } else {
            return vHeadDimRuntime_;
        }
    }

    uint32_t vHeadDimRuntime_;
    __aicore__ inline uint32_t ChunkSize() const
    {
        if constexpr (kStaticBT != 0) {
            return static_cast<uint32_t>(kStaticBT);
        } else {
            return chunkSizeRuntime_;
        }
    }

    uint32_t chunkSizeRuntime_;
    uint32_t isVariedLen;
    uint32_t tokenBatch;
    uint32_t numChunks{0};
    uint32_t vBlockSize{128};

    uint32_t taskIdx;
    uint32_t cubeCoreIdx;
    uint32_t cubeCoreNum;
    // 旧式 IBSet/IBWait 流水的有效 lane 数 L=min(N, READY_BANKS)，随实际任务形状推导。
    uint32_t pipelineLanes{0};
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    uint32_t hWorkStages{GDN_FWD_O_PING_PONG_STAGES};
    uint32_t hWorkSlotMask{GDN_FWD_O_PING_PONG_STAGES - 1};
    CATLASS_DEVICE
    void ConfigureHWorkRing(bool enableH4) {
        hWorkStages = enableH4 ? 4 : GDN_FWD_O_PING_PONG_STAGES;
        hWorkSlotMask = hWorkStages - 1;
    }
#endif
    uint32_t taskNum;
    uint32_t headGroups;

    bool isRunning;
    bool chunkPipeline{false};
    bool taskAffinity{false};
    bool idlePipeline{false};
    uint32_t idleLogicalCount{0};
    bool processNewTask {true};
    bool firstLoop {true};
    bool lastLoop {false};
    GDNFwdOOffsets offsets[GDN_FWD_O_PING_PONG_STAGES];
    int32_t currStage{GDN_FWD_O_PING_PONG_STAGES - 1};

    uint32_t baseTaskIdx;
    uint32_t chunkIdx;
    uint32_t headInnerIdx;
    uint32_t vHeadIdx;
    uint32_t kHeadIdx;
    uint32_t shapeBatchIdx;
    uint32_t tokenBatchIdx;

    uint32_t batchChunkIdx;
    uint32_t batchChunkStartIdx;
    uint32_t tokenOffset;
    uint32_t batchChunks;
    uint32_t batchTokens;
    uint32_t pipelineHeadIdx{0};
    uint32_t pipelineLaneIdx{0};

    AscendC::GlobalTensor<int64_t> gmSeqlen;
    AscendC::GlobalTensor<int64_t> gmChunkOffsets;

    Arch::CrossCoreFlag cube1Done[GDN_FWD_O_PING_PONG_STAGES] = {0, 1};
    Arch::CrossCoreFlag vec1Done[GDN_FWD_O_PING_PONG_STAGES] = {2, 3};
    Arch::CrossCoreFlag cube3Done[GDN_FWD_O_PING_PONG_STAGES] = {4, 5};
    Arch::CrossCoreFlag vec2Done[GDN_FWD_O_PING_PONG_STAGES] = {6, 7};

    CATLASS_DEVICE
    BlockSchedulerGdnFwdO() {}

    CATLASS_DEVICE
    void Init(GM_ADDR cu_seqlens, GM_ADDR chunk_offsets, const GDN::GdnMegaArch22FwdOTilingData *tilingData,
              uint32_t coreIdx, uint32_t coreNum, bool enableChunkPipeline = false,
              bool enableTaskAffinity = false) {
        shapeBatch = tilingData->shapeBatch;
        seqlen = tilingData->seqlen;
        kNumHead = tilingData->kNumHead;
        vNumHead = tilingData->vNumHead;
        kHeadDim = tilingData->kHeadDim;
        if constexpr (kStaticV == 0) {
            vHeadDimRuntime_ = tilingData->vHeadDim;
        }
        if constexpr (kStaticBT == 0) {
            chunkSizeRuntime_ = tilingData->chunkSize;
        }
        isVariedLen = tilingData->isVariedLen;
        tokenBatch = tilingData->tokenBatch;

        gmSeqlen.SetGlobalBuffer((__gm__ int64_t *)cu_seqlens);
        gmChunkOffsets.SetGlobalBuffer((__gm__ int64_t *)chunk_offsets);

        if (isVariedLen) {
            for (uint32_t b = 1; b <= tokenBatch; b++) {
                numChunks += (gmSeqlen.GetValue(b) - gmSeqlen.GetValue(b - 1) + ChunkSize() - 1) / ChunkSize();
            }
        } else {
            numChunks = (seqlen + ChunkSize() - 1) / ChunkSize();
        }

        cubeCoreIdx = coreIdx;
        cubeCoreNum = coreNum;
        vBlockSize = ValueDim();
        taskNum = shapeBatch * numChunks * vNumHead;
        headGroups = vNumHead / kNumHead;
        chunkPipeline = enableChunkPipeline;
        taskAffinity = enableTaskAffinity;
        if (chunkPipeline) {
            const uint32_t consumerCoreBegin = vNumHead;
            // 有效 lane 数由任务形状推导，不再固定为 2；单 chunk 时 L=1。
            pipelineLanes = numChunks < GDN::GDN_HO_READY_BANKS ? numChunks : GDN::GDN_HO_READY_BANKS;
            // 消费者上界用 uint64 计算，并显式核对不超过实际启动核数，
            // 避免一侧错误准入时映射到不存在的核组而漏掉任务。
            const uint64_t consumerCoreEnd =
                static_cast<uint64_t>(consumerCoreBegin) +
                static_cast<uint64_t>(vNumHead) * pipelineLanes;
            if (pipelineLanes == 0 || cubeCoreIdx < consumerCoreBegin ||
                static_cast<uint64_t>(cubeCoreIdx) >= consumerCoreEnd ||
                consumerCoreEnd > static_cast<uint64_t>(cubeCoreNum)) {
                taskIdx = taskNum;
                isRunning = false;
            } else {
                const uint32_t consumerIdx = cubeCoreIdx - consumerCoreBegin;
                // 消费者相对序号 g -> head=floor(g/L)、lane=g%L；每个 (head, lane)
                // 从 lane 开始、每次 +L 覆盖该 head 的 chunk。O 任务按
                // chunk-major/head-minor 排布，起始序号 = lane*H + head。
                pipelineHeadIdx = consumerIdx / pipelineLanes;
                pipelineLaneIdx = consumerIdx % pipelineLanes;
                taskIdx = pipelineLaneIdx * vNumHead + pipelineHeadIdx;
                isRunning = taskIdx < taskNum;
            }
        } else if (taskAffinity) {
            taskIdx = 0;
            isRunning = taskNum > 0 && cubeCoreNum > 0;
        } else {
            taskIdx = cubeCoreIdx * GDN_FWD_O_PING_PONG_STAGES;
            isRunning = taskIdx < taskNum;
        }

    }

    CATLASS_DEVICE
    void ConfigureIdlePipeline(uint32_t producerCount) {
        // New mechanism on: old chunkPipeline and taskAffinity are both off.
        chunkPipeline = false;
        taskAffinity = false;
        idlePipeline = true;
        idleLogicalCount = producerCount < cubeCoreNum ? cubeCoreNum - producerCount : 0;
        processNewTask = true;
        headInnerIdx = 0;
        if (cubeCoreIdx < producerCount || idleLogicalCount == 0) {
            taskIdx = taskNum;
            isRunning = false;
            return;
        }
        // Consumers borrow the normal double-task round robin over the logical
        // suffix [P, C). cubeCoreIdx/cubeCoreNum stay physical so workspace
        // slots keep the full-C reservation.
        taskIdx = (cubeCoreIdx - producerCount) * GDN_FWD_O_PING_PONG_STAGES;
        isRunning = taskIdx < taskNum;
    }

    CATLASS_DEVICE
    uint32_t GetCompactSequenceIdx(uint32_t rawSequenceIdx) const {
        uint32_t compactSequenceIdx = 0;
        for (uint32_t sequence = 0; sequence < rawSequenceIdx; ++sequence) {
            compactSequenceIdx += gmSeqlen.GetValue(sequence + 1) > gmSeqlen.GetValue(sequence);
        }
        return compactSequenceIdx;
    }

    CATLASS_DEVICE
    bool IsTaskOwnedByCore(uint32_t candidateTaskIdx) const {
        const uint32_t candidateBatchIdx = candidateTaskIdx / (numChunks * vNumHead);
        const uint32_t candidateChunkIdx =
            (candidateTaskIdx - candidateBatchIdx * numChunks * vNumHead) / vNumHead;
        const uint32_t candidateHeadIdx = candidateTaskIdx % vNumHead;
        const uint32_t hBatchIdx = isVariedLen
                                       ? GetCompactSequenceIdx(gmChunkOffsets.GetValue(2 * candidateChunkIdx))
                                       : candidateBatchIdx;
        const uint32_t hTaskIdx = hBatchIdx * vNumHead + candidateHeadIdx;
        // FwdH assigns task wave * coreNum + coreIdx, so every dependent O
        // chunk must stay on hTaskIdx % coreNum. The old two-tasks-per-core
        // formula no longer matched FwdH after its wave scheduler was added.
        return cubeCoreNum > 0 && (hTaskIdx % cubeCoreNum) == cubeCoreIdx;
    }

    CATLASS_DEVICE
    void InitTask() {
        uint32_t curTaskIdx;
        if (chunkPipeline) {
            curTaskIdx = taskIdx;
            if (unlikely(curTaskIdx >= taskNum)) {
                isRunning = false;
                currStage = (currStage + 1) % GDN_FWD_O_PING_PONG_STAGES;
                return;
            }
            taskIdx += pipelineLanes * vNumHead;
        } else if (taskAffinity) {
            while (taskIdx < taskNum && !IsTaskOwnedByCore(taskIdx)) {
                ++taskIdx;
            }
            if (unlikely(taskIdx >= taskNum)) {
                isRunning = false;
                currStage = (currStage + 1) % GDN_FWD_O_PING_PONG_STAGES;
                return;
            }
            curTaskIdx = taskIdx++;
        } else {
            if (processNewTask) {
                headInnerIdx = 0;
                baseTaskIdx = taskIdx;
            } else {
                headInnerIdx = (headInnerIdx + 1) % GDN_FWD_O_PING_PONG_STAGES;
            }
            curTaskIdx = baseTaskIdx + headInnerIdx;
            if (unlikely(curTaskIdx >= taskNum)) {
                isRunning = false;
                processNewTask = true;
                currStage = (currStage + 1) % GDN_FWD_O_PING_PONG_STAGES;
                return;
            }
        }

        shapeBatchIdx = curTaskIdx / (numChunks * vNumHead);
        chunkIdx = (curTaskIdx - shapeBatchIdx * numChunks * vNumHead) / vNumHead;
        vHeadIdx = curTaskIdx % vNumHead;
        kHeadIdx = vHeadIdx / headGroups;
        tokenBatchIdx = isVariedLen ? gmChunkOffsets.GetValue(2 * chunkIdx) : 0;
        batchChunkIdx = isVariedLen ? gmChunkOffsets.GetValue(2 * chunkIdx + 1) : chunkIdx;
        batchChunkStartIdx = chunkIdx - batchChunkIdx;
        tokenOffset = isVariedLen ? gmSeqlen.GetValue(tokenBatchIdx) : 0;
        batchTokens = isVariedLen ? (gmSeqlen.GetValue(tokenBatchIdx + 1) - tokenOffset) : seqlen;
        uint32_t vBlockOffset = 0;
        uint32_t vBlockDim = vBlockSize;
        const int64_t tokenStart = static_cast<int64_t>(tokenOffset) +
                                   static_cast<int64_t>(batchChunkIdx) * ChunkSize();
        const int64_t qkRowOffset = (static_cast<int64_t>(shapeBatchIdx) * kNumHead + kHeadIdx) * seqlen +
                                    tokenStart;
        const int64_t ovRowOffset = (static_cast<int64_t>(shapeBatchIdx) * vNumHead + vHeadIdx) * seqlen +
                                    tokenStart;
        const int64_t hBlockOffset = ((static_cast<int64_t>(shapeBatchIdx) * numChunks + chunkIdx) * vNumHead + vHeadIdx) *
                                     kHeadDim;
        const int64_t workStageOffset =
            static_cast<int64_t>(cubeCoreIdx) * GDN_FWD_O_PING_PONG_STAGES + currStage;
        offsets[currStage].qkOffset = qkRowOffset * kHeadDim;
        offsets[currStage].ovOffset = ovRowOffset * ValueDim() + vBlockOffset;
        offsets[currStage].hOffset = hBlockOffset * ValueDim() + vBlockOffset;
        offsets[currStage].gOffset = ovRowOffset;
        offsets[currStage].attnWorkOffset = workStageOffset * ChunkSize() * ChunkSize();
        offsets[currStage].hvWorkOffset = workStageOffset * ChunkSize() * vBlockSize;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        // 原 owner 的连续 pair 每次跨 2*C；两 AIV 用相同 task ordinal 寻址。
        // mask=1 保持原两槽地址，mask=3 才启用每 core 独立四槽。
        if constexpr (kStaticBT == 64 && kStaticV == 128) {
            const uint32_t pairParity = (static_cast<uint64_t>(curTaskIdx) /
                                         (2ULL * cubeCoreNum)) & 1;
            const uint32_t hSlot = (currStage + 2 * pairParity) & hWorkSlotMask;
            offsets[currStage].hWorkOffset =
                (static_cast<int64_t>(cubeCoreIdx) * hWorkStages + hSlot) * ChunkSize() * vBlockSize;
        } else {
            offsets[currStage].hWorkOffset = offsets[currStage].hvWorkOffset;
        }
#endif
        offsets[currStage].vBlockOffset = vBlockOffset;
        offsets[currStage].vBlockDim = vBlockDim;
        offsets[currStage].isFinalState = chunkIdx == (numChunks - 1) || (isVariedLen && gmChunkOffsets.GetValue(2 * chunkIdx + 3) == 0);
        offsets[currStage].blockTokens = offsets[currStage].isFinalState ? (batchTokens - batchChunkIdx * ChunkSize()) : ChunkSize();
        offsets[currStage].batchIdx = shapeBatchIdx;
        offsets[currStage].headIdx = vHeadIdx;
        offsets[currStage].chunkIdx = chunkIdx;
        if (idlePipeline) {
            // Varlen: shapeBatchIdx is always 0 and chunkIdx is global, so the
            // notify key needs the compact sequence and the local chunk.
            offsets[currStage].compactSequence =
                isVariedLen ? GetCompactSequenceIdx(tokenBatchIdx) : shapeBatchIdx;
            offsets[currStage].localChunk = isVariedLen ? batchChunkIdx : chunkIdx;
        }

        if (!chunkPipeline && !taskAffinity) {
            processNewTask = headInnerIdx == GDN_FWD_O_PING_PONG_STAGES - 1;
            if (processNewTask) {
                taskIdx += GDN_FWD_O_PING_PONG_STAGES * (idlePipeline ? idleLogicalCount : cubeCoreNum);
            }
        }

        currStage = (currStage + 1) % GDN_FWD_O_PING_PONG_STAGES;
    }

    CATLASS_DEVICE
    uint32_t GetCurStageId() const {
        return (currStage + GDN_FWD_O_PING_PONG_STAGES - 1) % GDN_FWD_O_PING_PONG_STAGES;
    }

    CATLASS_DEVICE
    uint32_t GetPrevStageId() const {
        return (currStage + GDN_FWD_O_PING_PONG_STAGES - 2) % GDN_FWD_O_PING_PONG_STAGES;
    }


};

template <int kStaticV = 0, int kStaticBT = 0>
struct BlockSchedulerGdnFwdOCube : public BlockSchedulerGdnFwdO<kStaticV, kStaticBT> {
    using Base = BlockSchedulerGdnFwdO<kStaticV, kStaticBT>;
    using Base::offsets;
    using Base::firstLoop;
    using Base::isRunning;
    using Base::kHeadDim;
    using Base::GetCurStageId;
    using Base::GetPrevStageId;

    CATLASS_DEVICE
    BlockSchedulerGdnFwdOCube() {}

    CATLASS_DEVICE
    void Init(GM_ADDR cu_seqlens, GM_ADDR chunk_offsets, const GDN::GdnMegaArch22FwdOTilingData *tilingData,
              bool enableChunkPipeline = false, bool enableTaskAffinity = false) {
        BlockSchedulerGdnFwdO<kStaticV, kStaticBT>::Init(cu_seqlens, chunk_offsets, tilingData, AscendC::GetBlockIdx(),
                                    AscendC::GetBlockNum(), enableChunkPipeline, enableTaskAffinity);
    }

    CATLASS_DEVICE
    bool NeedProcessCube1() {
        return true;
    }

    CATLASS_DEVICE
    GDNFwdOOffsets& GetCube1Offsets() {
        return offsets[GetCurStageId()];
    }

    CATLASS_DEVICE
    GemmCoord GetCube1Shape() {
        GDNFwdOOffsets& cube1Offsets = GetCube1Offsets();
        return GemmCoord{cube1Offsets.blockTokens, cube1Offsets.blockTokens, kHeadDim};
    }

    CATLASS_DEVICE
    bool NeedProcessCube23() {
        if (unlikely(firstLoop)) {
            firstLoop = false;
            return false;
        }
        return true;
    }

    CATLASS_DEVICE
    GDNFwdOOffsets& GetCube23Offsets() {
        return offsets[GetPrevStageId()];
    }

    CATLASS_DEVICE
    GemmCoord GetCube2Shape() {
        GDNFwdOOffsets& cube2Offsets = GetCube23Offsets();
        return GemmCoord{cube2Offsets.blockTokens, cube2Offsets.vBlockDim, kHeadDim};
    }

    CATLASS_DEVICE
    GemmCoord GetCube3Shape() {
        GDNFwdOOffsets& cube2Offsets = GetCube23Offsets();
        return GemmCoord{cube2Offsets.blockTokens, cube2Offsets.vBlockDim, cube2Offsets.blockTokens};
    }

};

template <int kStaticV = 0, int kStaticBT = 0>
struct BlockSchedulerGdnFwdOVec : public BlockSchedulerGdnFwdO<kStaticV, kStaticBT> {
    using Base = BlockSchedulerGdnFwdO<kStaticV, kStaticBT>;
    using Base::offsets;
    using Base::firstLoop;
    using Base::isRunning;
    using Base::kHeadDim;
    using Base::GetCurStageId;
    using Base::GetPrevStageId;

    CATLASS_DEVICE
    BlockSchedulerGdnFwdOVec() {}

    CATLASS_DEVICE
    void Init(GM_ADDR cu_seqlens, GM_ADDR chunk_offsets, const GDN::GdnMegaArch22FwdOTilingData *tilingData,
              bool enableChunkPipeline = false, bool enableTaskAffinity = false) {
        BlockSchedulerGdnFwdO<kStaticV, kStaticBT>::Init(cu_seqlens, chunk_offsets, tilingData,
                                    AscendC::GetBlockIdx() / AscendC::GetSubBlockNum(), AscendC::GetBlockNum(),
                                    enableChunkPipeline, enableTaskAffinity);
    }

    CATLASS_DEVICE
    bool NeedProcessVec1() {
        return isRunning;
    }

    CATLASS_DEVICE
    bool NeedProcessVec2() {
        if (unlikely(firstLoop)) {
            firstLoop = false;
            return false;
        }
        return true;
    }

    CATLASS_DEVICE
    GDNFwdOOffsets& GetVec1Offsets() {
        return offsets[GetCurStageId()];
    }

    CATLASS_DEVICE
    GDNFwdOOffsets& GetVec2Offsets() {
        return offsets[GetPrevStageId()];
    }

};

}  // namespace Catlass::Gemm::Block

#endif // CATLASS_GEMM_SCHEDULER_GDN_FWD_O_HPP
