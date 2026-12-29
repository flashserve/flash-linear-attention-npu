/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d_tiling_arch92.h
 * \brief CausalConv1d A6 (Ascend960DT / DAV_9201) specific host tiling.
 */

#ifndef CAUSAL_CONV1D_TILING_ARCH92_H
#define CAUSAL_CONV1D_TILING_ARCH92_H

#include <algorithm>
#include <limits>

#include "tiling/platform/platform_ascendc.h"
#include "../causal_conv1d_tiling_utils.h"
#include "../../op_kernel/causal_conv1d_tiling_data.h"

namespace optiling::causal_conv1d_host {
namespace arch92 {

// Platforms that run the shared RegBase kernel pipelines.
inline bool IsRegbaseArch(NpuArch npuArch)
{
    return npuArch == NpuArch::DAV_3510 || npuArch == NpuArch::DAV_9201;
}

inline bool IsAscend960DT(gert::TilingContext *context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return false;
    }
    const platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    return platform.GetCurNpuArch() == NpuArch::DAV_9201;
}

inline constexpr int32_t kFnCalcSlotCnt = kMaxWidth + 4;
inline constexpr int32_t kFnOutSlotCnt = 4;
inline constexpr int32_t kFnBytesPerElem = kRingSlotCnt * kElemBytes + kFnOutSlotCnt * kElemBytes +
                                           kFnCalcSlotCnt * static_cast<int32_t>(sizeof(float));

// Per-column bytes the FN UB budget charges. A6 carries its own calc/out slot
// layout; every other arch uses the shared byte layout.
inline int32_t FnBudgetBytesPerElem(gert::TilingContext *context)
{
    return IsAscend960DT(context) ? kFnBytesPerElem : kBytesPerElem;
}

inline int64_t ComputeFnUbLimitedBaseDim(uint64_t ubSize)
{
    if (ubSize <= static_cast<uint64_t>(FN_UB_RESERVED_BYTES)) {
        return 0;
    }
    const int64_t budgetBytes = static_cast<int64_t>(ubSize) - FN_UB_RESERVED_BYTES;
    return AlignDownInt64(budgetBytes / kFnBytesPerElem, DIM_ALIGN_ELEMS);
}

inline int64_t CoSplitTokensPerCore(int64_t cuSeqlen, int64_t baseDimCnt, uint32_t coreNum,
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

// Pick the evenly dividing dim tile count that leaves each core with the least
// token x dim work. dim=12288 -> 3x4096 leaves 63 cores busy, 3072x4 fills all.
inline DimTileChoice ChooseDimCoSplitBalancedByWork(int64_t dim, int64_t cuSeqlen, uint64_t ubSize,
                                                    uint32_t coreNum)
{
    DimTileChoice best;
    if (dim <= 0 || cuSeqlen <= 0 || coreNum == 0) {
        return best;
    }
    const int64_t maxBaseDim = ComputeFnUbLimitedBaseDim(ubSize);
    if (maxBaseDim <= 0) {
        return best;
    }
    const int64_t maxCnt = std::min<int64_t>(static_cast<int64_t>(coreNum), dim / DIM_ALIGN_ELEMS);
    int64_t bestWork = std::numeric_limits<int64_t>::max();
    int64_t bestGrid = 0;
    const int64_t minBaseDim = (cuSeqlen < static_cast<int64_t>(coreNum))
        ? static_cast<int64_t>(256)
        : (maxBaseDim / 2);
    for (int64_t cnt = 1; cnt <= maxCnt; ++cnt) {
        if (dim % cnt != 0) {
            continue;
        }
        const int64_t baseDim = dim / cnt;
        // When cuSeqlen < coreNum (e.g. short prefill on 64-core A6), allow
        // splitting dim down to 256 so all cores participate instead of sitting idle.
        if (baseDim <= 0 || (baseDim % DIM_ALIGN_ELEMS != 0) || baseDim > maxBaseDim || baseDim < minBaseDim) {
            continue;
        }
        int64_t grid = 0;
        const int64_t tokensPerCore = CoSplitTokensPerCore(cuSeqlen, cnt, coreNum, &grid);
        const int64_t work = tokensPerCore * baseDim;
        if (work < bestWork || (work == bestWork && grid > bestGrid)) {
            bestWork = work;
            bestGrid = grid;
            best = {baseDim, cnt, cnt};
        }
    }
    return best;
}

// Replace the canonical co-split choice only on a strict work win.
inline void RefineFnBaseDimChoice(gert::TilingContext *context, const CausalConv1dTilingData &tiling, uint64_t ubSize,
                                  uint32_t coreNum, DimTileChoice &choice)
{
    if (!IsAscend960DT(context) || choice.baseDim <= 0 || choice.baseDimCnt <= 0) {
        return;
    }
    const DimTileChoice balanced =
        ChooseDimCoSplitBalancedByWork(tiling.dim, tiling.cuSeqlen, ubSize, coreNum);
    if (balanced.baseDim <= 0) {
        return;
    }
    const int64_t curWork =
        CoSplitTokensPerCore(tiling.cuSeqlen, choice.baseDimCnt, coreNum) * choice.baseDim;
    const int64_t newWork = CoSplitTokensPerCore(tiling.cuSeqlen, balanced.baseDimCnt, coreNum) * balanced.baseDim;
    if (newWork < curWork) {
        OP_LOGD(context,
                "FnDimCoSplit: work-balanced dim[%ld] cuSeqlen[%ld] cnt[%ld] baseDim[%ld] "
                "(was cnt[%ld] baseDim[%ld], work %ld -> %ld).",
                tiling.dim, tiling.cuSeqlen, balanced.baseDimCnt, balanced.baseDim, choice.baseDimCnt,
                choice.baseDim, curWork, newWork);
        choice = balanced;
    }
}

} // namespace arch92
} // namespace optiling::causal_conv1d_host

#endif
