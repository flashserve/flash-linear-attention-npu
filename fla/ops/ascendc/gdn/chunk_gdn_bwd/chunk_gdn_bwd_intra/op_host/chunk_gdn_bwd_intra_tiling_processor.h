/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_GDN_BWD_INTRA_TILING_PROCESSOR_H
#define CHUNK_GDN_BWD_INTRA_TILING_PROCESSOR_H

#include <cstddef>
#include <cstdint>
#include <limits>

#include "chunk_gdn_bwd_intra_schedule.h"
#include "../op_kernel/chunk_gdn_bwd_intra_struct.h"

namespace optiling {

constexpr size_t INTRA_Q_IDX = 0;
constexpr size_t INTRA_K_IDX = 1;
constexpr size_t INTRA_V_IDX = 2;
constexpr size_t INTRA_G_IDX = 3;
constexpr size_t INTRA_BETA_IDX = 4;
constexpr size_t INTRA_A_IDX = 5;
constexpr size_t INTRA_DO_IDX = 6;
constexpr size_t INTRA_CU_SEQLENS_IDX = 7;
constexpr size_t INTRA_CHUNK_INDICES_IDX = 8;
constexpr size_t INTRA_SCALE_ATTR_IDX = 0;
constexpr size_t INTRA_CHUNK_SIZE_ATTR_IDX = 1;
constexpr size_t INTRA_USE_EXP2_ATTR_IDX = 2;
constexpr size_t INTRA_LAYOUT_ATTR_IDX = 3;

struct ChunkGdnBwdIntraPlanInput {
    int64_t batch = 0;
    int64_t qkHeads = 0;
    int64_t valueHeads = 0;
    int64_t seqlen = 0;
    int64_t keyDim = 128;
    int64_t valueDim = 128;
    int64_t chunkSize = 64;
    int64_t layout = GDN::IntraLayout::BNSD;
    bool isVarlen = false;
    int64_t varlenChunkCount = 0;
    bool useExp2 = false;
    float scale = 1.0F;
    uint32_t cores = 0;
    bool isArch22 = false;
    bool isArch92 = false;
    size_t libApiWorkspaceBytes = 0;
};

struct ChunkGdnBwdIntraPlan {
    GDN::ChunkGdnBwdIntraTilingData tiling{};
    uint32_t blockDim = 0;
    size_t workspaceBytes = 0;
};

inline bool BuildChunkGdnBwdIntraPlan(
    const ChunkGdnBwdIntraPlanInput &in,
    ChunkGdnBwdIntraPlan &plan)
{
    if (in.batch <= 0 || in.qkHeads <= 0 || in.valueHeads <= 0 || in.seqlen <= 0 ||
        in.keyDim != 128 || in.valueDim != 128 || in.chunkSize != 64 || in.cores == 0) {
        return false;
    }
    if (in.valueHeads % in.qkHeads != 0) {
        return false;
    }
    const int64_t headRatio = in.valueHeads / in.qkHeads;
    if (headRatio < 1 || headRatio > IntraMaxGvaRatio(in.isArch22, in.isArch92)) {
        return false;
    }
    if (in.isVarlen && (in.batch != 1 || in.varlenChunkCount <= 0)) {
        return false;
    }
    const int64_t chunksPerBatch = in.seqlen / in.chunkSize + (in.seqlen % in.chunkSize != 0);
    uint64_t fixedChunks = 0;
    if (!IntraCheckedMultiply(static_cast<uint64_t>(in.batch),
                              static_cast<uint64_t>(chunksPerBatch), fixedChunks) ||
        fixedChunks > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    const int64_t chunkCount = in.isVarlen ? in.varlenChunkCount : static_cast<int64_t>(fixedChunks);

    IntraSchedule schedule{};
    if (!BuildIntraSchedule(chunkCount, in.valueHeads, in.qkHeads, in.cores,
                            in.isArch22, in.isArch92, in.libApiWorkspaceBytes, schedule)) {
        return false;
    }
    plan = ChunkGdnBwdIntraPlan{};
    plan.tiling.batch = in.batch;
    plan.tiling.qkHeads = in.qkHeads;
    plan.tiling.valueHeads = in.valueHeads;
    plan.tiling.seqlen = in.seqlen;
    plan.tiling.keyDim = in.keyDim;
    plan.tiling.valueDim = in.valueDim;
    plan.tiling.chunkSize = in.chunkSize;
    plan.tiling.chunksPerBatch = chunksPerBatch;
    plan.tiling.chunkCount = chunkCount;
    plan.tiling.cg = schedule.cg;
    plan.tiling.hvSliceCount = schedule.hvSlices;
    plan.tiling.workCount = schedule.workCount;
    plan.tiling.blockDim = schedule.blockDim;
    plan.tiling.layout = in.layout;
    plan.tiling.isVarlen = in.isVarlen ? 1 : 0;
    plan.tiling.useExp2 = in.useExp2 ? 1 : 0;
    plan.tiling.scale = in.scale;
    plan.tiling.reserved = in.isArch22 ? 2201U : 0U;
    plan.tiling.groupSize = headRatio;
    plan.blockDim = schedule.blockDim;
    plan.workspaceBytes = schedule.workspaceBytes;
    return true;
}

} // namespace optiling

#endif // CHUNK_GDN_BWD_INTRA_TILING_PROCESSOR_H
