/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_fwd_h_tiling_processor.h
 * \brief Tiling computation decoupled from gert::TilingContext.
 *
 * The caller is responsible for resolving framework-specific information (shapes, dtypes,
 * platform core number, lib-api workspace size) into the plain context struct below. The
 * processor then fills ChunkFwdHPlainTilingData together with the block
 * dim and the total workspace size, mirroring exactly the original Tiling4ChunkFwdH.
 */

#ifndef CHUNK_FWD_H_TILING_PROCESSOR_H
#define CHUNK_FWD_H_TILING_PROCESSOR_H

#include <cstddef>
#include <cstdint>
#include "../op_kernel/chunk_fwd_h_struct.h"

namespace optiling {

static constexpr size_t CHUNK_FWD_H_WORKSPACE_RSV_BYTE = 16 * 1024 * 1024;
static constexpr size_t CHUNK_FWD_H_GM_ALIGN = 512;
static constexpr int64_t CHUNK_FWD_H_ROUND_HEAD_SLOTS = 4;
static constexpr int64_t CHUNK_FWD_H_CHUNK_SIZE = 64;
static constexpr int64_t CHUNK_FWD_H_K_DIM = 128;
static constexpr int64_t CHUNK_FWD_H_V_DIM = 128;
// A2 CP admission and segment planning.
static constexpr uint32_t CHUNK_FWD_H_A2_CP_MIN_BASE_CHUNKS = 16;
static constexpr uint32_t CHUNK_FWD_H_A2_CP_MIN_SCAN_CHUNKS = 80;
static constexpr uint32_t CHUNK_FWD_H_A2_CP_LONG_SCAN_CHUNKS = 128;
static constexpr uint32_t CHUNK_FWD_H_A2_CP_MIN_SEGMENTS = 3;
static constexpr uint32_t CHUNK_FWD_H_A2_CP_MIN_CORES_PER_CHAIN = 2;
static constexpr uint32_t CHUNK_FWD_H_A2_CP_MAX_HEADS_PER_CORE = 2;
static constexpr uint32_t CHUNK_FWD_H_A2_CP_CHAIN_RATIO_NUM = 3;
static constexpr uint32_t CHUNK_FWD_H_A2_CP_CHAIN_RATIO_DEN = 10;
// P1 均衡分区的序列数上限：超此值回退均分（大 N 下各核窗口覆盖上百序列，
// 长度按大数定律自然平均化，均衡收益趋零；同时封顶 attr 序列化与 host tiling 延迟）
static constexpr int64_t CHUNK_FWD_H_MAX_SEQ_COUNTS = 65536;

// Plain, framework-agnostic inputs needed to compute the tiling.
struct ChunkFwdHTilingContext {
    // shapes
    int64_t seqlen;        // k.dim(2)
    int64_t kNumHead;      // k.dim(1)
    int64_t kHeadDim;      // k.dim(3)
    int64_t vNumHead;      // u.dim(1)
    int64_t vHeadDim;      // u.dim(3)
    int64_t shapeBatchDim; // k.dim(0)
    // variable length
    bool hasCuSeqlens;
    int64_t cuSeqlensDim0; // length of cu_seqlens (only used when hasCuSeqlens)
    bool useInitialState;
    // attrs
    bool storeFinalState;
    int64_t layout = GDN::FwdHLayout::BNSD;
    int64_t chunkSize;
    // P1: per-sequence chunk counts read from cu_seqlens on host (aclnn/l0op layer);
    // nullptr / zero count means dense path — kernel keeps uniform head partition.
    const int64_t *seqChunkCounts;
    int64_t seqCount;
    // platform
    uint32_t aicCoreNum;
    size_t libApiWorkSpaceSize;
    // gated 复用 eligible（与 kernel 侧 FwdHGatedReusable 同条件）；eligible 时
    // blockDim 恒 aicCoreNum（gated 调度要求全核参与，收缩会致 flag 配对残缺）。
    bool gatedEligible = false;
    bool cpEligible = false;
    bool cpStateFp32 = true;
    // 链摊满 soc 门控：由 tiling.cpp 注入（DAV_2201 白名单，A5 恒 false）。
    bool spreadChainsAllowed = false;
};

class ChunkFwdHTilingProcessor {
public:
    explicit ChunkFwdHTilingProcessor(const ChunkFwdHTilingContext &ctx) : ctx_(ctx) {}

    // Fills the plain tiling struct, the block dim and the total workspace size.
    void Process(::ChunkFwdHPlainTilingData &tiling,
                 uint32_t &blockDim, size_t &workspaceSize, uint64_t *cpMinChunks = nullptr) const
    {
        tiling.layout = ctx_.layout;
        int64_t isVariedLen;
        int64_t shapeBatch;
        int64_t tokenBatch;
        int64_t batch;

        if (!ctx_.hasCuSeqlens) {
            isVariedLen = 0;
            shapeBatch = ctx_.shapeBatchDim;
            tokenBatch = 1;
            batch = shapeBatch;
        } else {
            isVariedLen = 1;
            shapeBatch = 1;
            tokenBatch = ctx_.cuSeqlensDim0 - 1;
            batch = tokenBatch;
        }

        const uint64_t effectiveSequenceCount = static_cast<uint64_t>(batch);
        const uint64_t totalHeadTasks =
            effectiveSequenceCount * static_cast<uint64_t>(ctx_.vNumHead);
        const uint64_t physicalAicCores = static_cast<uint64_t>(ctx_.aicCoreNum);
        const uint64_t headsPerCore =
            (totalHeadTasks + physicalAicCores - 1) / physicalAicCores;
        // Keep the verified uniform launch policy. The experimental F variable-length
        // spread partition is disabled. Upstream compact-packing (CP) may still
        // reduce blockDim below this value after its own admission checks.
        blockDim = ctx_.gatedEligible
            ? static_cast<uint32_t>(physicalAicCores)
            : static_cast<uint32_t>((totalHeadTasks + headsPerCore - 1) / headsPerCore);
        constexpr int64_t chunkSize = CHUNK_FWD_H_CHUNK_SIZE;
        constexpr int64_t kHeadDim = CHUNK_FWD_H_K_DIM;
        constexpr int64_t vHeadDim = CHUNK_FWD_H_V_DIM;

        tiling.cpSegments = 0;
        // F variable-length core bounds are intentionally disabled. Clear the
        // compatibility fields before CP planning so a failed CP admission
        // always falls back to the uniform partition.
        tiling.coreBoundCount = 0;
        for (int64_t &bound : tiling.coreTaskBounds) {
            bound = 0;
        }
        // Only CP compacts the scan batch. tokenBatch always retains the
        // original packed sequence count for empty-state output and checks.
        tiling.batch = batch;
        uint64_t minChunks = 0;
        if (ctx_.cpEligible && ctx_.kHeadDim == kHeadDim && ctx_.vHeadDim == vHeadDim &&
            ctx_.chunkSize == chunkSize &&
            (ctx_.layout == GDN::FwdHLayout::BNSD || ctx_.layout == GDN::FwdHLayout::BSND)) {
            PlanCpArch22(tiling, batch, blockDim, minChunks);
        }
        // No experimental F partition is generated when CP is not selected.
        // coreBoundCount remains zero, which preserves the uniform kernel path.
        if (cpMinChunks != nullptr) {
            *cpMinChunks = minChunks;
        }

        const int64_t activeAicCoreNum = static_cast<int64_t>(blockDim);
        size_t workspaceOffset = ctx_.libApiWorkSpaceSize;
        workspaceOffset += CHUNK_FWD_H_WORKSPACE_RSV_BYTE;

        tiling.vWorkspaceOffset = static_cast<int64_t>(workspaceOffset);
        workspaceOffset += AlignUp(static_cast<size_t>(activeAicCoreNum * CHUNK_FWD_H_ROUND_HEAD_SLOTS *
                                                        chunkSize * vHeadDim * sizeof(float)));

        tiling.vUpdateWorkspaceOffset = static_cast<int64_t>(workspaceOffset);
        workspaceOffset += AlignUp(static_cast<size_t>(activeAicCoreNum * CHUNK_FWD_H_ROUND_HEAD_SLOTS *
                                                        chunkSize * vHeadDim * sizeof(uint16_t)));

        tiling.kDecayWorkspaceOffset = static_cast<int64_t>(workspaceOffset);
        workspaceOffset += AlignUp(static_cast<size_t>(activeAicCoreNum * CHUNK_FWD_H_ROUND_HEAD_SLOTS *
                                                        kHeadDim * vHeadDim * sizeof(float)));

        tiling.hWorkspaceOffset = static_cast<int64_t>(workspaceOffset);
        workspaceOffset += AlignUp(static_cast<size_t>(activeAicCoreNum * CHUNK_FWD_H_ROUND_HEAD_SLOTS *
                                                        kHeadDim * vHeadDim * sizeof(float)));

        tiling.cpWorkspaceOffset = static_cast<int64_t>(AlignUp(workspaceOffset));
        if (tiling.cpSegments >= CHUNK_FWD_H_A2_CP_MIN_SEGMENTS) {
            const size_t segments = tiling.cpSegments;
            const size_t chainBytes = static_cast<size_t>(tiling.batch) * ctx_.vNumHead *
                kHeadDim * vHeadDim * sizeof(float);
            // FP32: M, B and seeds per segment, plus identity and product.
            // BF16: M/B for internal segments, FP32 seeds, identity and product.
            const size_t matrices = ctx_.cpStateFp32 ? (3 * segments + 2) * chainBytes
                : (2 * (segments - 2) + (segments - 1) + 2) * chainBytes;
            const size_t zeroUBytes = ctx_.cpStateFp32 ? chunkSize * vHeadDim * sizeof(uint16_t) : 0;
            workspaceOffset = static_cast<size_t>(tiling.cpWorkspaceOffset) + matrices + zeroUBytes;
        }
        workspaceOffset += CHUNK_FWD_H_WORKSPACE_RSV_BYTE;
        workspaceSize = workspaceOffset;

        tiling.seqlen = ctx_.seqlen;
        tiling.kNumHead = ctx_.kNumHead;
        tiling.vNumHead = ctx_.vNumHead;
        tiling.kHeadDim = ctx_.kHeadDim;
        tiling.vHeadDim = ctx_.vHeadDim;
        tiling.chunkSize = chunkSize;
        tiling.useInitialState = ctx_.useInitialState;
        tiling.storeFinalState = ctx_.storeFinalState;
        tiling.isVariedLen = isVariedLen;
        tiling.shapeBatch = shapeBatch;
        tiling.tokenBatch = tokenBatch;
        // gated 引擎启用位：与 blockDim/workspace 同源决策（ctx_.gatedEligible）
        // 非 CP 路径上原样落盘，kernel 分派以此为充分条件，漏设会让 gated
        // 用例静默降级通用路径（精度不敏感、perf 掉 ~30%，只有 perf canary 能发现）。
        tiling.gatedEngine = ctx_.gatedEligible && tiling.cpSegments == 0 ? 1 : 0;
    }

private:
    // Empty sequences have no scan work. Keep original indices for user state
    // and packed H, and use compact indices for all intermediate matrices.
    void PlanCpArch22(::ChunkFwdHPlainTilingData &tiling, int64_t batch, uint32_t &blockDim,
                      uint64_t &minChunks) const
    {
        const uint64_t cores = ctx_.aicCoreNum;
        const uint64_t heads = ctx_.vNumHead;
        uint64_t active = 0;
        if (ctx_.hasCuSeqlens) {
            if (ctx_.seqChunkCounts == nullptr || ctx_.seqCount != batch || batch > UINT32_MAX) {
                return;
            }
            // CP never uses the ordinary per-core partition. Each pair stores
            // (original sequence, global chunk prefix). Fallback resets the table.
            uint64_t prefix = 0;
            for (int64_t i = 0; i < batch; ++i) {
                const int64_t count = ctx_.seqChunkCounts[i];
                if (count < 0 || count > ctx_.seqlen) {
                    return;
                }
                if (count == 0) {
                    continue;
                }
                if (active >= CHUNK_FWD_H_MAX_CORE_BOUNDS / 2 || prefix + count > UINT32_MAX) {
                    return;
                }
                tiling.coreTaskBounds[2 * active] = i;
                tiling.coreTaskBounds[2 * active + 1] = static_cast<int64_t>(prefix);
                prefix += count;
                const uint64_t chunks = static_cast<uint64_t>(count);
                minChunks = active == 0 || chunks < minChunks ? chunks : minChunks;
                ++active;
            }
        } else {
            active = static_cast<uint64_t>(batch);
            minChunks = (static_cast<uint64_t>(ctx_.seqlen) + CHUNK_FWD_H_CHUNK_SIZE - 1) /
                CHUNK_FWD_H_CHUNK_SIZE;
        }
        // C cores, A non-empty sequences, H value heads, L = A * H independent chains.
        // At least two groups must fit. Check before multiplying A and H.
        if (active == 0 || heads == 0 || active > cores / CHUNK_FWD_H_A2_CP_MIN_CORES_PER_CHAIN / heads) {
            return;
        }
        const uint64_t chains = active * heads;
        // Above L/C = 3/10, require a longer scan to amortize the CP overhead.
        const bool requireLongScan = chains * CHUNK_FWD_H_A2_CP_CHAIN_RATIO_DEN >
            cores * CHUNK_FWD_H_A2_CP_CHAIN_RATIO_NUM;
        const uint64_t minScanChunks = requireLongScan ? CHUNK_FWD_H_A2_CP_LONG_SCAN_CHUNKS
                                                       : CHUNK_FWD_H_A2_CP_MIN_SCAN_CHUNKS;
        if (minChunks < minScanChunks) {
            return;
        }
        // FP32: reserve Q = A * ceil(H / 2) cores per group and cap J at floor(C / Q).
        // BF16: each of the J - 1 groups uses L cores, so J <= 1 + floor(C / L).
        constexpr uint64_t headsPerCore = CHUNK_FWD_H_A2_CP_MAX_HEADS_PER_CORE;
        const uint64_t pairCores = active * ((heads + headsPerCore - 1) / headsPerCore);
        const uint64_t byCores = ctx_.cpStateFp32 ? cores / pairCores : 1 + cores / chains;
        // The first segment spans two base lengths. For the shortest sequence of N chunks,
        // q = floor(N / (J + 1)) >= q_min implies J <= floor(N / q_min) - 1.
        const uint64_t byLength = minChunks / CHUNK_FWD_H_A2_CP_MIN_BASE_CHUNKS - 1;
        const uint64_t segments = byCores < byLength ? byCores : byLength;
        if (segments < CHUNK_FWD_H_A2_CP_MIN_SEGMENTS) {
            return;
        }
        // Summary and replay each use J - 1 groups of up to L cores: blockDim = min(C, (J - 1) * L).
        const uint64_t scanCores = (segments - 1) * chains;
        blockDim = static_cast<uint32_t>(cores < scanCores ? cores : scanCores);
        tiling.cpSegments = segments;
        tiling.batch = active;
        tiling.coreBoundCount = 0;
    }

    // Mirrors the original "(x + GM_ALIGN) / GM_ALIGN * GM_ALIGN" alignment.
    static size_t AlignUp(size_t x)
    {
        return (x + CHUNK_FWD_H_GM_ALIGN - 1) / CHUNK_FWD_H_GM_ALIGN * CHUNK_FWD_H_GM_ALIGN;
    }

    const ChunkFwdHTilingContext &ctx_;
};


// Complete host tiling plan shared by aclnn (Tiling4ChunkFwdH) and <<<>>> direct launch.
struct ChunkFwdHPlan {
    ::ChunkFwdHPlainTilingData tiling{};
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    bool useCp = false;
    bool useT16 = false;
    bool storeScanState = false;
    uint64_t cpMinChunks = 0;
};

// Pure C++ entry shared by aclnn and <<<>>>: validates shapes/attrs, applies platform
// eligibility policy (DAV_2201 gated/CP/balanced/spread/T16), and computes tiling+workspace.
inline bool BuildChunkFwdHPlan(
    ChunkFwdHTilingContext ctx,
    bool isArch22,
    bool useG,
    bool stateFp32,
    bool saveNewValue,
    ChunkFwdHPlan &plan)
{
    if (ctx.aicCoreNum == 0 || !saveNewValue) {
        return false;
    }
    if (ctx.shapeBatchDim <= 0 || ctx.seqlen <= 0 || ctx.kNumHead <= 0 || ctx.vNumHead <= 0) {
        return false;
    }
    if (ctx.kHeadDim != CHUNK_FWD_H_K_DIM || ctx.vHeadDim != CHUNK_FWD_H_V_DIM ||
        ctx.chunkSize != CHUNK_FWD_H_CHUNK_SIZE) {
        return false;
    }
    if ((useG && ctx.vNumHead % ctx.kNumHead != 0) ||
        (!useG && ctx.kNumHead != ctx.vNumHead)) {
        return false;
    }
    ctx.gatedEligible = useG && isArch22;
    ctx.cpEligible = isArch22;
    ctx.cpStateFp32 = stateFp32;
    ctx.spreadChainsAllowed = isArch22;
    if (!isArch22) {
        ctx.seqChunkCounts = nullptr;
        ctx.seqCount = 0;
    }
    plan = ChunkFwdHPlan{};
    ChunkFwdHTilingProcessor processor(ctx);
    processor.Process(plan.tiling, plan.blockDim, plan.workspaceSize, &plan.cpMinChunks);
    plan.useCp = ctx.cpEligible && plan.tiling.cpSegments >= CHUNK_FWD_H_A2_CP_MIN_SEGMENTS;
    const bool denseT16Eligible = !plan.tiling.isVariedLen &&
        plan.tiling.batch * plan.tiling.vNumHead <= 2 * static_cast<int64_t>(plan.blockDim) &&
        plan.tiling.seqlen > 0 && isArch22;
    plan.storeScanState = plan.useCp || ctx.storeFinalState;
    plan.useT16 = plan.useCp ? ctx.cpStateFp32 : denseT16Eligible;
    return plan.blockDim > 0;
}

} // namespace optiling

#endif // CHUNK_FWD_H_TILING_PROCESSOR_H
