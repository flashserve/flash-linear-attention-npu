/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

/*!
 * \file chunk_kda_fwd_fused_tiling_processor.h
 * \brief Pure C++ zero-GE tiling processor for A5 chunk_kda_fwd_fused.
 */

#ifndef CHUNK_KDA_FWD_FUSED_TILING_PROCESSOR_H
#define CHUNK_KDA_FWD_FUSED_TILING_PROCESSOR_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../op_kernel/chunk_kda_fwd_fused_struct.h"

namespace optiling {

constexpr uint64_t KDA_FD32_CHUNK_TOKENS = 128;
constexpr uint64_t KDA_FD32_HEAD_DIM = 128;
constexpr float KDA_FD32_EPSILON = 1.0e-6F;

struct ChunkKdaFwdFusedPlan {
    KdaFd32TilingData tiling{};
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
};

inline uint64_t KdaFd32Fp32Bits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint64_t>(bits);
}

inline uint64_t KdaFd32Fp32BitsToBf16Pattern(float value)
{
    return KdaFd32Fp32Bits(value) >> 16;
}

inline bool BuildChunkKdaFwdFusedPlan(
    uint64_t headNum, uint64_t hvNum, uint64_t hvReal, uint64_t seqLen,
    float scale, float lowerBound,
    bool hasInitialState, bool outputFinalState,
    bool isVarlen, uint64_t nSeq, bool headMajorVarlen, bool outTokenMajor,
    bool gIsFp32, bool betaIsFp32, uint32_t aicCount,
    ChunkKdaFwdFusedPlan &plan)
{
    if (seqLen == 0 || headNum == 0 || hvNum < headNum || hvNum % headNum != 0 ||
        hvReal == 0 || hvNum % hvReal != 0) {
        return false;
    }
    if (isVarlen && nSeq == 0) {
        return false;
    }
    const uint64_t stateHeads = isVarlen ? nSeq * hvNum : hvNum;
    const uint64_t taskCount = stateHeads;
    const uint64_t blockNum = std::min<uint64_t>(taskCount, aicCount);
    if (blockNum == 0) {
        return false;
    }

    plan = {};
    plan.tiling.nChunks = isVarlen ? 0 : (seqLen + KDA_FD32_CHUNK_TOKENS - 1) / KDA_FD32_CHUNK_TOKENS;
    plan.tiling.scaleBf16 = KdaFd32Fp32BitsToBf16Pattern(scale);
    plan.tiling.gateScaleBits = KdaFd32Fp32Bits(lowerBound);
    plan.tiling.headNum = headNum;
    plan.tiling.seqLen = seqLen;
    plan.tiling.hasInitialState = hasInitialState ? 1 : 0;
    plan.tiling.outputFinalState = outputFinalState ? 1 : 0;
    plan.tiling.qkGroup = hvNum / headNum;
    plan.tiling.taskCount = taskCount;
    plan.tiling.hvNumReal = hvReal;
    plan.tiling.blockNum = blockNum;
    plan.tiling.varlenMode = headMajorVarlen ? 2 : (isVarlen ? 1 : 0);
    plan.tiling.outTokenMajor = (!isVarlen && outTokenMajor) ? 1 : 0;
    plan.tiling.epsilonBits = KdaFd32Fp32Bits(KDA_FD32_EPSILON);
    plan.tiling.gateFlags = (gIsFp32 ? 1ULL : 0ULL) | (betaIsFp32 ? 2ULL : 0ULL);

    plan.blockDim = static_cast<uint32_t>(blockNum);
    plan.workspaceSize = 0;
    return true;
}

} // namespace optiling

#endif // CHUNK_KDA_FWD_FUSED_TILING_PROCESSOR_H
