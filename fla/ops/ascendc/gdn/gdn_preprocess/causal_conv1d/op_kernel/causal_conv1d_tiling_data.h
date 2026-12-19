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
inline constexpr int32_t kMaxWidth = 4;
inline constexpr int32_t kElemBytes = 2;
inline constexpr int32_t kRingSlotCnt = 5;
// RegBase archs spend the dead currF float slot on two more output slots so a
// token pair writes a ping-pong buffer while MTE3 drains; the measured deeper
// input prefetch variant (3 pair buffers, 2 out slots) regressed 16-33%, see
// docs/fn-hotloop-perf.md. Arch32 keeps the legacy 2-slot/currF layout.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
inline constexpr int32_t kOutSlotCnt = 4;
// 9201 lets the FN rolling path take hasBias: bias keeps the biasF slot and the
// state2 recurrence moves to a dedicated extra float slot (upstream 3510 aliases
// state2 onto biasF and never reads currF, which on RegBase already points one
// tile past this buffer). The extra tile is A6-only so 3510 stays byte-identical.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
inline constexpr int32_t kCalcSlotCnt = kMaxWidth + 4;
#else
inline constexpr int32_t kCalcSlotCnt = kMaxWidth + 3;
#endif
#else
inline constexpr int32_t kOutSlotCnt = 2;
inline constexpr int32_t kCalcSlotCnt = kMaxWidth + 4;
#endif
inline constexpr int32_t kBytesPerElem = kRingSlotCnt * kElemBytes + kOutSlotCnt * kElemBytes +
                                         kCalcSlotCnt * static_cast<int32_t>(sizeof(float));
// Host tiling compiles without __NPU_ARCH__, so it always sees the arch32 branch
// above (8 calc slots -> kBytesPerElem == 46). The A6 kernel spends one more
// float tile on calc (7 -> 8 slots) once hasBias is allowed, i.e. 50 B/elem.
// Keep that as a separate constant so host can size the A6 FN budget correctly
// without changing kBytesPerElem for any existing target.
inline constexpr int32_t kA6FnCalcSlotCnt = kMaxWidth + 4;
inline constexpr int32_t kA6FnBytesPerElem =
    kRingSlotCnt * kElemBytes + 4 * kElemBytes + kA6FnCalcSlotCnt * static_cast<int32_t>(sizeof(float));
// Tie the host-side A6 budget to the layout the kernel actually allocates, so
// editing any slot count breaks the build instead of letting host pick a tile
// wider than UB. On 9201 the shared layout already is the A6 one; everywhere
// else (host, 3510, arch32) they may differ by exactly the extra float tile.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
static_assert(kBytesPerElem == kA6FnBytesPerElem,
              "A6 kernel layout must equal the kA6FnBytesPerElem budget");
#else
static_assert(kA6FnBytesPerElem == kBytesPerElem + static_cast<int32_t>(sizeof(float)),
              "kA6FnBytesPerElem must stay one float tile above the shared layout");
#endif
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
