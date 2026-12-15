/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#pragma once

#include "chunk_kda_fwd_launch.h"

namespace ascend_ops::ChunkKdaFwdDirect {

// ChunkKdaFwd's single-kernel path has a different numerical contract from the
// three-stage path for small tensors. The public Python dispatcher uses both.
struct FusedTiling {
    int64_t batch, seqNum, qHeadNum, vHeadNum, seqlen, totalChunks;
    enum class Stage : uint32_t { Full, Prepare, Recurrent, Finalize };
    Stage stage = Stage::Full;
    static constexpr int64_t kHeadDim = 128, vHeadDim = 128, chunkSize = 64, inputRank = 4;
    float scale, lowerBound;
    bool hasInitialState, isVarLen, safeGate, inputSequenceMajor, useGateInKernel, hasALog, hasDtBias;
    bool computeGateInPrepare, fusePostWu, fusePostWuIntoFwdH, useDenseFwdH;
    bool storeFinalState, storeQG;
    static constexpr bool storeGk = true, storeW = true, storeU = true, storeKg = true, storeVNew = true, storeH = true;
    static constexpr int64_t gkStorageOffset = 0, wStorageOffset = 0, uStorageOffset = 0;
    static constexpr int64_t kgStorageOffset = 0, vNewStorageOffset = 0, hStorageOffset = 0;
    int64_t gateDataType, gateUsedCoreNum, prepareUsedCoreNum, postWuUsedCoreNum, outputUsedCoreNum;
    int64_t finalStateStorageOffset, qgStorageOffset, qgScaledOffset;
    int64_t prepareAqkFp32Offset, prepareAkkFp32Offset, prepareScratchOffset;
    int64_t postWuScratchOffset, outputScratchOffset, fwdHWorkspaceBaseOffset;
    int64_t vWorkspaceOffset, vUpdateWorkspaceOffset, kDecayWorkspaceOffset, hWorkspaceOffset;
    int64_t numSeqWorkspaceOffset, numChunksWorkspaceOffset;
};

size_t BuildFusedTiling(const LaunchPlan &plan, FusedTiling &tiling, uint32_t cores, size_t sys, bool arch35);
void LaunchFused(const LaunchPlan &plan, const FusedTiling &tiling, aclrtStream stream);

} // namespace ascend_ops::ChunkKdaFwdDirect
