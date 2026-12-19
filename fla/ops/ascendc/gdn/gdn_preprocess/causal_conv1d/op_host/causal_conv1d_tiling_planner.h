/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d_tiling_planner.h
 * \brief CausalConv1d tiling planning utilities.
 */

#ifndef CAUSAL_CONV1D_TILING_PLANNER_H
#define CAUSAL_CONV1D_TILING_PLANNER_H

#include "causal_conv1d_tiling_utils.h"
#include "../op_kernel/causal_conv1d_tiling_data.h"

namespace optiling::causal_conv1d_host {

using namespace Ops::Transformer::OpTiling;

inline int64_t ComputeUbLimitedBaseDim(uint64_t ubSize);

// Widest update stride tier whose real UB footprint fits the platform budget.
// RegBase UPDATE uses the row layout in kUpdateRegbaseFootprintBytes; arch32
// still uses the shared kBytesPerElem layout. Returns -1 when no tier fits.
inline int64_t ChooseUpdateStrideCapTier(uint64_t ubSize, bool isRegbase)
{
    int64_t tier = -1;
    for (int64_t i = 0; i < kUpdateStrideTierCnt; ++i) {
        const int64_t footprintBytes =
            isRegbase ? static_cast<int64_t>(kUpdateRegbaseFootprintBytes[i])
                      : static_cast<int64_t>(kUpdateStrideTiers[i]) * kBytesPerElem;
        if (footprintBytes + FN_UB_RESERVED_BYTES <= static_cast<int64_t>(ubSize)) {
            tier = i;
        }
    }
    return tier;
}

// Narrowest tier whose compile-time stride covers the selected tile, so the UB
// footprint stays at the historical 4096 stride whenever it is sufficient.
inline int64_t ChooseUpdateStrideTier(int64_t baseDim)
{
    for (int64_t i = 0; i < kUpdateStrideTierCnt; ++i) {
        if (static_cast<int64_t>(kUpdateStrideTiers[i]) >= baseDim) {
            return i;
        }
    }
    return kUpdateStrideTierCnt - 1;
}

// Below this many tokens per sequence the per-task fixed cost dominates the
// narrower column tile, so the grid-fitting candidates above stay in charge.
inline constexpr int64_t kUpdateSplitMinSeqLen = 64;

inline DimTileChoice ChooseCanonicalUpdateBaseDimChoice(gert::TilingContext *context, int64_t batch, int64_t dim,
                                                        uint32_t coreNum, uint64_t ubSize, int64_t tileStride,
                                                        int64_t maxSeqLen)
{
    // Candidates are the canonical 768/512 tile widths and their multiples,
    // i.e. 256*k with k even or a multiple of 3, capped by both the platform UB
    // budget and the compile-time tile stride of the selected update instance.
    const int64_t maxBaseDim = std::min<int64_t>(ComputeUbLimitedBaseDim(ubSize), tileStride);

    auto chooseOnce = [&](bool requireExactDiv) -> DimTileChoice {
        DimTileChoice bestOver;
        int64_t bestOverGap = std::numeric_limits<int64_t>::max();
        DimTileChoice bestUnder;

        auto consider = [&](int64_t baseDim) {
            if (requireExactDiv && (dim % baseDim != 0)) {
                return;
            }

            const int64_t baseDimCnt = requireExactDiv ? (dim / baseDim) : CeilDivInt64(dim, baseDim);
            const int64_t gridSize = batch * baseDimCnt;
            if (gridSize <= 0) {
                return;
            }

            OP_LOGD(context,
                    "DimTile(update) candidate[%s]: baseDim[%ld], baseDimCnt[%ld], gridSize[%ld], coreNum[%u].",
                    requireExactDiv ? "exact" : "tail", baseDim, baseDimCnt, gridSize, coreNum);
            if (gridSize >= static_cast<int64_t>(coreNum)) {
                const int64_t gap = gridSize - static_cast<int64_t>(coreNum);
                if (gap < bestOverGap) {
                    bestOver = {baseDim, baseDimCnt, gridSize};
                    bestOverGap = gap;
                }
            } else if (gridSize > bestUnder.gridSize ||
                       (gridSize == bestUnder.gridSize && baseDim < bestUnder.baseDim)) {
                bestUnder = {baseDim, baseDimCnt, gridSize};
            }
        };

        // Descending k keeps the widest tile first when two candidates yield
        // the same grid size and visits each common multiple exactly once.
        for (int64_t k = maxBaseDim / 256; k >= 2; --k) {
            if ((k % 2) != 0 && (k % 3) != 0) {
                continue;
            }
            consider(256 * k);
        }

        return (bestOver.baseDim != 0) ? bestOver : bestUnder;
    };

    DimTileChoice result = chooseOnce(true);
    if (result.baseDim == 0) {
        result = chooseOnce(false);
    }

    // Every 256*k candidate can stay below coreNum (short dim, small batch),
    // which leaves AIVs idle. Fall back to the narrowest 16-aligned tile that
    // spreads the dim range over the remaining AIVs; column splitting is
    // channel-parallel, so accuracy is unaffected.
    const int64_t maxTilesPerSeq = static_cast<int64_t>(coreNum) / ((batch > 0) ? batch : 1);
    if (result.gridSize < static_cast<int64_t>(coreNum) && maxTilesPerSeq > 1 &&
        maxSeqLen >= kUpdateSplitMinSeqLen) {
        int64_t baseDim = AlignUpInt64(CeilDivInt64(dim, maxTilesPerSeq), DIM_ALIGN_ELEMS);
        if (baseDim < 1) {
            baseDim = DIM_ALIGN_ELEMS;
        }
        if (baseDim <= maxBaseDim) {
            const int64_t baseDimCnt = CeilDivInt64(dim, baseDim);
            const int64_t gridSize = batch * baseDimCnt;
            if (gridSize <= static_cast<int64_t>(coreNum) && gridSize > result.gridSize) {
                result = {baseDim, baseDimCnt, gridSize};
            }
        }
    }
    OP_LOGD(context, "DimTile(update) chosen: baseDim[%ld], baseDimCnt[%ld], gridSize[%ld].", result.baseDim,
            result.baseDimCnt, result.gridSize);
    return result;
}

inline int64_t ResolveFnTokenCoreBudget(int64_t baseDimCnt, uint32_t coreNum)
{
    if (baseDimCnt <= 0 || coreNum == 0) {
        return 0;
    }

    // baseDimCnt > 1 means the dim range is column-split and token tiles share
    // the cores with the column tiles; a single column tile owns every core.
    int64_t tokenCoreBudget = static_cast<int64_t>(coreNum);
    if (baseDimCnt > 1) {
        tokenCoreBudget = std::max<int64_t>(1, tokenCoreBudget / baseDimCnt);
    }
    return tokenCoreBudget;
}

inline VarlenTokenTileChoice ChooseFnTokenBlockChoice(int64_t cuSeqlen, int64_t baseDimCnt, uint32_t coreNum);

inline int64_t ComputeUbLimitedBaseDim(uint64_t ubSize)
{
    if (ubSize <= static_cast<uint64_t>(FN_UB_RESERVED_BYTES)) {
        return 0;
    }

    const int64_t budgetBytes = static_cast<int64_t>(ubSize) - FN_UB_RESERVED_BYTES;
    return AlignDownInt64(budgetBytes / kBytesPerElem, DIM_ALIGN_ELEMS);
}

// A6 FN variant: the 9201 kernel spends one extra calc float tile for hasBias
// (kA6FnBytesPerElem), so the FN base-dim cap must use that footprint. Every
// other target keeps ComputeUbLimitedBaseDim unchanged.
inline int64_t ComputeFnUbLimitedBaseDim(gert::TilingContext *context, uint64_t ubSize)
{
    if (!IsAscend960DT(context)) {
        return ComputeUbLimitedBaseDim(ubSize);
    }
    if (ubSize <= static_cast<uint64_t>(FN_UB_RESERVED_BYTES)) {
        return 0;
    }
    const int64_t budgetBytes = static_cast<int64_t>(ubSize) - FN_UB_RESERVED_BYTES;
    return AlignDownInt64(budgetBytes / kA6FnBytesPerElem, DIM_ALIGN_ELEMS);
}

inline DimTileChoice ChooseFnTokenFirstBaseDimChoice(int64_t dim, int64_t maxBaseDim)
{
    if (dim <= 0 || dim > maxBaseDim) {
        return {};
    }
    return {dim, 1, 1};
}

// Per-core token count for a dim co-split choice. Mirrors the token-block plan:
// the token budget shrinks by the dim-tile count, then tasks are strided across
// cores. Used only by the A6 work-balance heuristic below.
inline int64_t FnCoSplitTokensPerCore(int64_t cuSeqlen, int64_t baseDimCnt, uint32_t coreNum,
                                      int64_t *gridOut = nullptr)
{
    if (cuSeqlen <= 0 || baseDimCnt <= 0 || coreNum == 0) {
        return std::numeric_limits<int64_t>::max();
    }
    const int64_t budget = std::max<int64_t>(1, static_cast<int64_t>(coreNum) / baseDimCnt);
    const int64_t tokenBlockSize = CeilDivInt64(cuSeqlen, budget);
    const int64_t tokenBlockCnt = CeilDivInt64(cuSeqlen, tokenBlockSize);
    const int64_t gridSize = tokenBlockCnt * baseDimCnt;
    const int64_t blockDim = std::min<int64_t>(gridSize, budget * baseDimCnt);
    const int64_t rounds = CeilDivInt64(tokenBlockCnt, blockDim);
    if (gridOut != nullptr) {
        *gridOut = blockDim;
    }
    return rounds * tokenBlockSize;
}

// A6-only: pick the dim tile count that divides dim evenly and leaves each core
// with the smallest token x dim work. The canonical split can leave a core idle
// (e.g. dim=12288 -> 3x4096 runs 63 cores, while 12288/4 = 3072 fills all 64).
// Only replaces the canonical choice on a strict win in the caller.
inline DimTileChoice ChooseFnDimCoSplitBalancedByWork(gert::TilingContext *context, int64_t dim, int64_t cuSeqlen,
                                                      uint64_t ubSize, uint32_t coreNum)
{
    DimTileChoice best;
    if (dim <= 0 || cuSeqlen <= 0 || coreNum == 0) {
        return best;
    }
    const int64_t maxBaseDim = ComputeFnUbLimitedBaseDim(context, ubSize);
    if (maxBaseDim <= 0) {
        return best;
    }
    const int64_t maxCnt = std::min<int64_t>(static_cast<int64_t>(coreNum), dim / DIM_ALIGN_ELEMS);
    int64_t bestWork = std::numeric_limits<int64_t>::max();
    int64_t bestGrid = 0;
    for (int64_t cnt = 1; cnt <= maxCnt; ++cnt) {
        if (dim % cnt != 0) {
            continue;
        }
        const int64_t baseDim = dim / cnt;
        // Keep the tile wide enough to carry real Vector work: shrinking to a few
        // dozen elements per task only adds per-task Scalar prologue on shapes
        // that are already launch-bound, so cap the shrink at half the UB-limited
        // width. This still admits dim=12288 -> 3072x4 and dim=36864 -> 2304x16
        // while rejecting dim=4608 -> 96x48.
        if (baseDim <= 0 || (baseDim % DIM_ALIGN_ELEMS != 0) || baseDim > maxBaseDim || 2 * baseDim < maxBaseDim) {
            continue;
        }
        int64_t grid = 0;
        const int64_t tokensPerCore = FnCoSplitTokensPerCore(cuSeqlen, cnt, coreNum, &grid);
        const int64_t work = tokensPerCore * baseDim;
        if (work < bestWork || (work == bestWork && grid > bestGrid)) {
            bestWork = work;
            bestGrid = grid;
            best = {baseDim, cnt, cnt};
        }
    }
    return best;
}

inline DimTileChoice ChooseFnTokenDimCoSplitBaseDimChoice(gert::TilingContext *context, int64_t dim, uint64_t ubSize,
                                                          uint32_t coreNum)
{
    if (dim <= 0 || coreNum == 0) {
        return {};
    }

    const int64_t ubLimitedBaseDim = ComputeFnUbLimitedBaseDim(context, ubSize);
    if (ubLimitedBaseDim <= 0) {
        OP_LOGD(context, "FnDimCoSplit: UB budget is too small to form a valid baseDim.");
        return {};
    }

    // Split the dim range into equally sized column tiles instead of filling
    // the leading tile up to the UB limit: with one max-size tile plus a small
    // tail tile, the AIVs owning the tail only get a fraction of the work of
    // the others and the kernel finishes at the speed of the max-size tile.
    const int64_t minBaseDimCnt = std::max<int64_t>(1, CeilDivInt64(dim, ubLimitedBaseDim));
    if (minBaseDimCnt > static_cast<int64_t>(coreNum)) {
        OP_LOGD(context,
                "FnDimCoSplit: dim[%ld] needs at least %ld column tiles but coreNum[%u] cannot cover them.",
                dim, minBaseDimCnt, coreNum);
        return {};
    }

    auto buildChoice = [&](int64_t baseDimCnt) -> DimTileChoice {
        DimTileChoice choice;
        choice.baseDim = AlignUpInt64(CeilDivInt64(dim, baseDimCnt), DIM_ALIGN_ELEMS);
        if (choice.baseDim <= 0 || choice.baseDim > ubLimitedBaseDim) {
            return {};
        }
        choice.baseDimCnt = CeilDivInt64(dim, choice.baseDim);
        choice.gridSize = choice.baseDimCnt;
        return choice;
    };

    // Prefer the smallest tile count that divides coreNum so every AIV gets an
    // integer token budget and the whole grid is covered by coreNum blocks.
    DimTileChoice result;
    for (int64_t baseDimCnt = minBaseDimCnt; baseDimCnt <= static_cast<int64_t>(coreNum); ++baseDimCnt) {
        if (coreNum % baseDimCnt != 0) {
            continue;
        }
        result = buildChoice(baseDimCnt);
        if (result.baseDim > 0) {
            break;
        }
    }
    if (result.baseDim == 0) {
        result = buildChoice(minBaseDimCnt);
        if (result.baseDim <= 0) {
            OP_LOGD(context,
                    "FnDimCoSplit: dim[%ld], minBaseDimCnt[%ld], ubLimitedBaseDim[%ld] cannot form a valid split.",
                    dim, minBaseDimCnt, ubLimitedBaseDim);
            return {};
        }
    }

    OP_LOGD(context,
            "FnDimCoSplit: dim[%ld], ubLimitedBaseDim[%ld], baseDim[%ld], baseDimCnt[%ld], coreNum[%u].",
            dim, ubLimitedBaseDim, result.baseDim, result.baseDimCnt, coreNum);
    return result;
}

inline FnTokenSeqRangePlan BuildFnTokenSeqRangePlan(const int64_t *qslData, int64_t batch, int64_t tokenBlockSize,
                                                    int64_t tokenBlockCnt)
{
    FnTokenSeqRangePlan plan;
    if (qslData == nullptr || batch <= 0 || tokenBlockSize <= 0 || tokenBlockCnt <= 0 ||
        tokenBlockCnt > MAX_FN_TOKEN_SEQ_RANGE_COUNT) {
        return plan;
    }

    plan.enabled = true;
    plan.rangeCount = tokenBlockCnt;
    int64_t seq = 0;
    for (int64_t tokenTileId = 0; tokenTileId < tokenBlockCnt; ++tokenTileId) {
        const int64_t tokenStart = tokenTileId * tokenBlockSize;
        const int64_t tokenEnd = tokenStart + tokenBlockSize;

        while (seq < batch && qslData[seq + 1] <= tokenStart) {
            ++seq;
        }

        int64_t endSeq = seq;
        while (endSeq < batch && qslData[endSeq] < tokenEnd) {
            ++endSeq;
        }

        plan.tokenTileStartSeq[tokenTileId] = seq;
        plan.tokenTileEndSeq[tokenTileId] = endSeq;
    }
    return plan;
}

inline VarlenTokenTileChoice ChooseUnifiedFnTokenBlockPlan(gert::TilingContext *context,
                                                           const CausalConv1dTilingData &tiling,
                                                           const DimTileChoice &baseDimChoice,
                                                           uint32_t coreNum)
{
    VarlenTokenTileChoice tokenBlockChoice;
    if ((tiling.inputMode != 0 && tiling.inputMode != 1) || tiling.batch <= 0 || tiling.cuSeqlen <= 0 ||
        baseDimChoice.baseDimCnt <= 0 || coreNum == 0) {
        return tokenBlockChoice;
    }
    if (tiling.hasNumAcceptedTokens != 0) {
        OP_LOGD(context, "Varlen token tiling disabled: speculative decode still uses the existing seq mapping.");
        return tokenBlockChoice;
    }

    tokenBlockChoice = ChooseFnTokenBlockChoice(tiling.cuSeqlen, baseDimChoice.baseDimCnt, coreNum);

    OP_LOGD(context,
            "FnTokenTile: cuSeqlen[%ld], baseDimCnt[%ld], tokenBlockSize[%ld], "
            "tokenBlockCnt[%ld], gridSize[%ld].",
            tiling.cuSeqlen, baseDimChoice.baseDimCnt,
            tokenBlockChoice.tokenBlockSize, tokenBlockChoice.tokenBlockCnt, tokenBlockChoice.gridSize);
    return tokenBlockChoice;
}

inline VarlenTokenTileChoice ChooseFnTokenBlockChoice(int64_t cuSeqlen, int64_t baseDimCnt, uint32_t coreNum)
{
    VarlenTokenTileChoice tokenBlockChoice;
    const int64_t tokenCoreBudget = ResolveFnTokenCoreBudget(baseDimCnt, coreNum);
    if (cuSeqlen <= 0 || tokenCoreBudget <= 0) {
        return tokenBlockChoice;
    }

    tokenBlockChoice.enabled = true;
    const int64_t idealBlockSize = CeilDivInt64(cuSeqlen, tokenCoreBudget);
    tokenBlockChoice.tokenBlockSize = (idealBlockSize > 0) ? idealBlockSize : 1;
    tokenBlockChoice.tokenBlockCnt = CeilDivInt64(cuSeqlen, tokenBlockChoice.tokenBlockSize);
    tokenBlockChoice.gridSize = tokenBlockChoice.tokenBlockCnt * baseDimCnt;
    return tokenBlockChoice;
}

inline FnHostPlan ChooseFnHostPlan(gert::TilingContext *context, const CausalConv1dTilingData &tiling, uint64_t ubSize,
                                   uint32_t coreNum)
{
    FnHostPlan plan;
    if ((tiling.inputMode != 0 && tiling.inputMode != 1) || tiling.batch <= 0 || tiling.cuSeqlen <= 0 ||
        tiling.dim <= 0 || coreNum == 0) {
        return plan;
    }

    // The per-core tile stride is sized from the platform UB capacity, so the
    // single-column fast path is available up to that dynamic limit instead of
    // a fixed 4096. On A6 the FN kernel spends one extra calc tile (hasBias).
    const int64_t maxBaseDim = ComputeFnUbLimitedBaseDim(context, ubSize);
    if (maxBaseDim <= 0) {
        return plan;
    }

    if (tiling.dim <= maxBaseDim) {
        plan.baseDimChoice = ChooseFnTokenFirstBaseDimChoice(tiling.dim, maxBaseDim);
    } else {
        plan.baseDimChoice = ChooseFnTokenDimCoSplitBaseDimChoice(context, tiling.dim, ubSize, coreNum);
        // A6-only: re-check with the real token count. A tile count that leaves a
        // core idle (e.g. dim=12288 -> 3x4096 runs 63 cores) loses to one that
        // fills all cores even with narrower tiles. Only replaces on a strict win;
        // other SOCs keep the canonical co-split untouched.
        const DimTileChoice workBalanced =
            IsAscend960DT(context)
                ? ChooseFnDimCoSplitBalancedByWork(context, tiling.dim, tiling.cuSeqlen, ubSize, coreNum)
                : DimTileChoice{};
        if (workBalanced.baseDim > 0 && plan.baseDimChoice.baseDimCnt > 0) {
            const int64_t curWork =
                FnCoSplitTokensPerCore(tiling.cuSeqlen, plan.baseDimChoice.baseDimCnt, coreNum) *
                plan.baseDimChoice.baseDim;
            const int64_t newWork =
                FnCoSplitTokensPerCore(tiling.cuSeqlen, workBalanced.baseDimCnt, coreNum) * workBalanced.baseDim;
            if (newWork < curWork) {
                OP_LOGD(context,
                        "FnDimCoSplit: work-balanced dim[%ld] cuSeqlen[%ld] cnt[%ld] baseDim[%ld] "
                        "(was cnt[%ld] baseDim[%ld], work %ld -> %ld).",
                        tiling.dim, tiling.cuSeqlen, workBalanced.baseDimCnt, workBalanced.baseDim,
                        plan.baseDimChoice.baseDimCnt, plan.baseDimChoice.baseDim, curWork, newWork);
                plan.baseDimChoice = workBalanced;
            }
        }
    }

    if (plan.baseDimChoice.baseDim <= 0 || plan.baseDimChoice.baseDimCnt <= 0) {
        return {};
    }

    plan.baseDimChoice.gridSize = tiling.batch * plan.baseDimChoice.baseDimCnt;
    plan.tokenBlockChoice = ChooseUnifiedFnTokenBlockPlan(context, tiling, plan.baseDimChoice, coreNum);
    if (!plan.tokenBlockChoice.enabled || plan.tokenBlockChoice.tokenBlockSize <= 0 ||
        plan.tokenBlockChoice.tokenBlockCnt <= 0 || plan.tokenBlockChoice.gridSize <= 0) {
        return {};
    }
    return plan;
}

}

#endif
