/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d_tiling_data.h
 * \brief CausalConv1d tiling data structure.
 */

#ifndef CAUSAL_CONV1D_TILING_DATA_H_
#define CAUSAL_CONV1D_TILING_DATA_H_

#include <cstdint>

// UB budget shared by host tiling and kernel buffer layout. The slot counts
// here drive both the host byte-per-element estimate and the kernel layout.
// An arch implementation header may predefine the slot macros before including
// this file; without one the legacy arch32 layout applies.
inline constexpr int32_t kMaxWidth = 4;
inline constexpr int32_t kElemBytes = 2;
inline constexpr int32_t kRingSlotCnt = 5;
#ifndef CAUSAL_CONV1D_OUT_SLOT_CNT
#define CAUSAL_CONV1D_OUT_SLOT_CNT 2
#endif
#ifndef CAUSAL_CONV1D_CALC_SLOT_EXTRA
#define CAUSAL_CONV1D_CALC_SLOT_EXTRA 4
#endif
#ifndef CAUSAL_CONV1D_FN_STATE2_IN_CURR
#define CAUSAL_CONV1D_FN_STATE2_IN_CURR 0
#endif
// RegBase archs spend the dead currF float slot on two more output slots so a
// token pair writes a ping-pong buffer while MTE3 drains; the measured deeper
// input prefetch variant (3 pair buffers, 2 out slots) regressed 16-33%, see
// docs/fn-hotloop-perf.md. Arch32 keeps the legacy 2-slot/currF layout.
inline constexpr int32_t kOutSlotCnt = CAUSAL_CONV1D_OUT_SLOT_CNT;
inline constexpr int32_t kCalcSlotCnt = kMaxWidth + CAUSAL_CONV1D_CALC_SLOT_EXTRA;
// Arch implementations that keep bias in biasF and the state2 recurrence in
// currF set this flag; otherwise state2 aliases onto biasF.
inline constexpr bool kFnState2InCurrSlot = (CAUSAL_CONV1D_FN_STATE2_IN_CURR != 0);
inline constexpr int32_t kBytesPerElem = kRingSlotCnt * kElemBytes + kOutSlotCnt * kElemBytes +
                                         kCalcSlotCnt * static_cast<int32_t>(sizeof(float));
// Compile-time update tile stride tiers. The update hot path keeps
// const-folded offsets, so the stride is a tiling-key dimension rather than a
// runtime value; host caps candidates at the widest tier fitting the UB budget
// and then selects the narrowest tier that covers the chosen tile.
inline constexpr int32_t kUpdateStrideTierCnt = 3;
inline constexpr int32_t kUpdateStrideTiers[kUpdateStrideTierCnt] = {4096, 5120, 8192};

// UPDATE RegBase UB layout (arch35/arch92): rows
//   [weight kMaxWidth | bias 1 | window W + (kMaxWidth-1) | out W]
// all at the compile-time stride. The window holds the (kMaxWidth-1) history
// rows followed by W token rows, so the newest tap row of token t is at
// (kMaxWidth-1+t) and the last kMaxWidth-1 rows of the sequence sit at
// [lastWinLen, lastWinLen+kMaxWidth-1) for the state writeback.
// Rows x elements x 2B must fit UB per tier: 24x5120x2 = 245,760 (950),
// 16x8192x2 = 262,144 (960).
inline constexpr int32_t kUpdateWinTokenCnt[kUpdateStrideTierCnt] = {8, 8, 4};
inline constexpr int32_t kUpdateFixedRowCnt = kMaxWidth + 1;
inline constexpr int32_t kUpdateTotalRowCnt(int32_t tier)
{
    return kUpdateFixedRowCnt + (kMaxWidth - 1) + 2 * kUpdateWinTokenCnt[tier];
}
// RegBase UPDATE footprint per tier: rows x stride x 2 B. The host update cap
// must use this table instead of the FN/arch32 kBytesPerElem layout; otherwise
// the 48 B/column RegBase tiers are under-counted by 2 B/column.
inline constexpr int32_t kUpdateRegbaseFootprintBytes[kUpdateStrideTierCnt] = {
    kUpdateStrideTiers[0] * kUpdateTotalRowCnt(0) * kElemBytes,
    kUpdateStrideTiers[1] * kUpdateTotalRowCnt(1) * kElemBytes,
    kUpdateStrideTiers[2] * kUpdateTotalRowCnt(2) * kElemBytes,
};

struct CausalConv1dTilingData {

    int64_t dim;
    int64_t cuSeqlen;
    int64_t seqLen;
    int64_t inputMode;

    int64_t width;

    int64_t stateLen;
    int64_t numCacheLines;
    int64_t convStateStride0;
    int64_t convStateStride1;

    int64_t batch;

    int64_t activationMode;
    int64_t padSlotId;
    int64_t hasBias;
    int64_t headNum;
    int64_t headDim;

    int64_t baseDim;
    int64_t baseDimCnt;

    int64_t hasNumAcceptedTokens;

    int64_t hasCacheIndices;
    int64_t hasInitialState;

    int64_t hasInitStateWorkspace;

    int64_t queryStartLocUseCpu;
    int64_t cacheIndicesUseCpu;
    int64_t hasInitialStateUseCpu;
    int64_t numAcceptedTokensUseCpu;
    int64_t queryStartLocDtype;
    int64_t cacheIndicesDtype;
    int64_t hasInitialStateDtype;
    int64_t numAcceptedTokensDtype;

    int64_t tokenBlockSize;
    int64_t tokenBlockCnt;

    int64_t hasExplicitTokenSeqRanges;
    int64_t explicitTokenSeqRangeCount;
    int64_t tokenTileStartSeq[128];
    int64_t tokenTileEndSeq[128];

    int64_t hasNullBlock;
    int64_t nullBlockId;
    int64_t maxQueryLen;
    // Appended after maxQueryLen so existing field offsets are unchanged.
    int64_t xTokenStride;

};
#endif
