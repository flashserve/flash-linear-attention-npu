/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_gated_delta_rule_bwd_dhu_common.h
 * \brief A6 kernel helpers for chunk_gated_delta_rule_bwd_dhu.
 */

#ifndef CHUNK_GATED_DELTA_RULE_BWD_DHU_ARCH92_COMMON_H
#define CHUNK_GATED_DELTA_RULE_BWD_DHU_ARCH92_COMMON_H

#ifndef CATLASS_ARCH
#define CATLASS_ARCH 9201
#endif

#include "kernel_operator.h"
#include "../chunk_gated_delta_rule_bwd_dhu_struct.h"

namespace GDN {

// Mode 4 uses the same ID for the ready and free directions of each CV slot.
constexpr uint32_t CV_BUFFER_COUNT = DhuArch92::SLOT_COUNT;
constexpr uint32_t TERM_Q_SLOT = CV_BUFFER_COUNT - 1;
constexpr uint32_t CV_TILE_ROWS = 64;
constexpr int64_t WORKSPACE_HEAD_STRIDE = 4;
constexpr int64_t WORKSPACE_BUFFER_COUNT = 8;

// At 64 rows, dvState and termW each use at most slots 0 and 1. Slot 2 holds termQ until state update.
__aicore__ inline bool DhuUseLocalTermQ(const ChunkGatedDeltaRuleBwdDhuTilingData &tiling)
{
    return tiling.stateResident != 0 && tiling.headsPerTask == 1 && tiling.vecRow == CV_TILE_ROWS;
}

struct DhuTask {
    int64_t seqIdx;
    int64_t hvBase;
    int64_t vOffset;
};

__aicore__ inline uint32_t DhuValueCols(const ChunkGatedDeltaRuleBwdDhuTilingData &tiling)
{
    // Host doubles taskNum for two V shards, keeping headWindowNum and the GM stride unchanged.
    return tiling.taskNum > tiling.seqNum * tiling.headWindowNum ? tiling.V / 2 : tiling.V;
}

__aicore__ inline DhuTask DhuDecodeTask(const ChunkGatedDeltaRuleBwdDhuTilingData &tiling,
                                        int64_t taskIdx, uint32_t cols)
{
    const bool split = cols != tiling.V;
    const int64_t window = split ? taskIdx / 2 : taskIdx;
    const int64_t seq = window / tiling.headWindowNum;
    const int64_t head = (window - seq * tiling.headWindowNum) * tiling.headsPerTask;
    return {seq, head, split ? (taskIdx % 2) * cols : 0};
}

enum class DhuReadyFlag : uint16_t {
    Dh = 3,
    Qg = 4,
    Dv2 = 5,
    DvState = 6,
    TermW = 7,
    None = 0xff,
};


template <DhuReadyFlag Flag, pipe_t Pipe>
__aicore__ inline void DhuSetReady()
{
    AscendC::CrossCoreSetFlag<0x4, Pipe>(static_cast<uint16_t>(Flag));
}

template <DhuReadyFlag Flag, pipe_t Pipe>
__aicore__ inline void DhuWaitReady()
{
    AscendC::CrossCoreWaitFlag<0x4, Pipe>(static_cast<uint16_t>(Flag));
}

__aicore__ inline uint32_t DhuNextSlot(uint32_t slot)
{
    return slot + 1U == DhuArch92::SLOT_COUNT ? 0U : slot + 1U;
}

__aicore__ inline uint32_t DhuAlignCubeK(uint32_t tokens)
{
    constexpr uint32_t CUBE_K_ALIGN = 16;
    return (tokens + CUBE_K_ALIGN - 1) / CUBE_K_ALIGN * CUBE_K_ALIGN;
}

struct ChunkInfo {
    int64_t seqIdx = 0;
    int64_t chunkIdx = 0;
    int64_t bIdx = 0;
    int64_t tokenStart = 0;
    int64_t chunkLen = 0;
    int64_t outputChunkIdx = 0;
    bool valid = false;
};

struct SeqInfo {
    int64_t seqIdx = 0;
    int64_t bIdx = 0;
    int64_t tokenStart = 0;
    int64_t tokenEnd = 0;
    int64_t chunkCnt = 0;
    int64_t outputChunkBase = 0;
    bool valid = false;
    bool empty = false;
};

__aicore__ inline int64_t Min(int64_t a, int64_t b)
{
    return a < b ? a : b;
}

__aicore__ inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return b == 0 ? 0 : (a + b - 1) / b;
}

__aicore__ inline bool ChunkIndexMatches(
    GM_ADDR chunkIndices, int64_t outputIdx, int64_t seqIdx, int64_t chunkIdx)
{
    if (chunkIndices == nullptr || outputIdx < 0) {
        return false;
    }

    AscendC::GlobalTensor<int64_t> chunkIndicesTensor;
    chunkIndicesTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(chunkIndices));
    return chunkIndicesTensor.GetValue(2 * outputIdx) == seqIdx &&
           chunkIndicesTensor.GetValue(2 * outputIdx + 1) == chunkIdx;
}

__aicore__ inline void GetSeqInfo(
    GM_ADDR cuSeqlens, const ChunkGatedDeltaRuleBwdDhuTilingData &tiling, int64_t seqIdx, SeqInfo &seqInfo)
{
    seqInfo.valid = false;
    seqInfo.empty = false;
    seqInfo.seqIdx = seqIdx;
    seqInfo.bIdx = 0;
    seqInfo.tokenStart = 0;
    seqInfo.tokenEnd = 0;
    seqInfo.chunkCnt = 0;
    seqInfo.outputChunkBase = 0;

    if (cuSeqlens == nullptr) {
        if (seqIdx < 0 || seqIdx >= tiling.B) {
            return;
        }

        seqInfo.bIdx = seqIdx;
        seqInfo.tokenStart = 0;
        seqInfo.tokenEnd = tiling.T;
        seqInfo.chunkCnt = tiling.chunkNumForT;
        seqInfo.valid = seqInfo.chunkCnt > 0;
        return;
    }

    if (seqIdx < 0 || seqIdx >= tiling.seqNum) {
        return;
    }

    AscendC::GlobalTensor<int64_t> cuSeqlensTensor;
    cuSeqlensTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cuSeqlens));
    int64_t prev = cuSeqlensTensor.GetValue(0);
    if (prev < 0 || prev > tiling.T) {
        return;
    }

    int64_t outputChunkBase = 0;
    for (int64_t curSeq = 0; curSeq < seqIdx; ++curSeq) {
        const int64_t next = cuSeqlensTensor.GetValue(curSeq + 1);
        if (next < prev || next > tiling.T) {
            return;
        }
        outputChunkBase += CeilDiv(next - prev, tiling.chunkSize);
        prev = next;
    }

    const int64_t seqEnd = cuSeqlensTensor.GetValue(seqIdx + 1);
    if (seqEnd < prev || seqEnd > tiling.T) {
        return;
    }

    seqInfo.bIdx = 0;
    seqInfo.tokenStart = prev;
    seqInfo.tokenEnd = seqEnd;
    seqInfo.chunkCnt = CeilDiv(seqEnd - prev, tiling.chunkSize);
    seqInfo.outputChunkBase = outputChunkBase;
    seqInfo.valid = seqInfo.chunkCnt > 0;
    seqInfo.empty = seqEnd == prev;
}

__aicore__ inline int64_t FindVarlenChunkOutputIdx(
    GM_ADDR chunkIndices, const ChunkGatedDeltaRuleBwdDhuTilingData &tiling, int64_t seqIdx, int64_t chunkIdx)
{
    if (chunkIndices == nullptr) {
        return -1;
    }

    AscendC::GlobalTensor<int64_t> chunkIndicesTensor;
    chunkIndicesTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(chunkIndices));
    for (int64_t outputIdx = 0; outputIdx < tiling.totalChunkNum; ++outputIdx) {
        if (chunkIndicesTensor.GetValue(2 * outputIdx) == seqIdx &&
            chunkIndicesTensor.GetValue(2 * outputIdx + 1) == chunkIdx) {
            return outputIdx;
        }
    }
    return -1;
}

__aicore__ inline void GetChunkInfoBySeqChunk(
    GM_ADDR chunkIndices, const ChunkGatedDeltaRuleBwdDhuTilingData &tiling,
    const SeqInfo &seqInfo, int64_t localChunkIdx, ChunkInfo &chunkInfo)
{
    chunkInfo.valid = false;
    chunkInfo.seqIdx = seqInfo.seqIdx;
    chunkInfo.chunkIdx = localChunkIdx;
    chunkInfo.bIdx = 0;
    chunkInfo.tokenStart = 0;
    chunkInfo.chunkLen = 0;
    chunkInfo.outputChunkIdx = 0;

    if (!seqInfo.valid || localChunkIdx < 0 || localChunkIdx >= seqInfo.chunkCnt) {
        return;
    }

    const int64_t tokenStart = seqInfo.tokenStart + localChunkIdx * tiling.chunkSize;
    const int64_t tokenEnd = Min(tokenStart + tiling.chunkSize, seqInfo.tokenEnd);
    if (tokenStart < seqInfo.tokenStart || tokenStart >= seqInfo.tokenEnd || tokenEnd <= tokenStart) {
        return;
    }

    int64_t outputChunkIdx = localChunkIdx;
    if (chunkIndices != nullptr) {
        outputChunkIdx = seqInfo.outputChunkBase + localChunkIdx;
        if (outputChunkIdx >= tiling.totalChunkNum ||
            !ChunkIndexMatches(chunkIndices, outputChunkIdx, seqInfo.seqIdx, localChunkIdx)) {
            outputChunkIdx = FindVarlenChunkOutputIdx(chunkIndices, tiling, seqInfo.seqIdx, localChunkIdx);
        }
        if (outputChunkIdx < 0) {
            return;
        }
    }

    chunkInfo.bIdx = seqInfo.bIdx;
    chunkInfo.tokenStart = tokenStart;
    chunkInfo.chunkLen = tokenEnd - tokenStart;
    chunkInfo.outputChunkIdx = outputChunkIdx;
    chunkInfo.valid = true;
}

} // namespace GDN

#endif // CHUNK_GATED_DELTA_RULE_BWD_DHU_ARCH92_COMMON_H
