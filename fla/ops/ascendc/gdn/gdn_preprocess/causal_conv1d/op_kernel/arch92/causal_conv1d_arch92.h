/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d_arch92.h
 * \brief CausalConv1d A6 (Ascend960DT) specific kernel helpers.
 */

#ifndef CAUSAL_CONV1D_ARCH92_ARCH_H
#define CAUSAL_CONV1D_ARCH92_ARCH_H

// Arch selection consumed by the shared headers.
#define CAUSAL_CONV1D_USE_REGBASE 1
#define CAUSAL_CONV1D_OUT_SLOT_CNT 4
#define CAUSAL_CONV1D_CALC_SLOT_EXTRA 4
#define CAUSAL_CONV1D_FN_STATE2_IN_CURR 1
// The A6 FN rolling and UPDATE paths need their own implementations; the shared
// headers only call through these neutral hooks.
#define CAUSAL_CONV1D_FN_ROLLING_ARCH 1
#define CAUSAL_CONV1D_UPDATE_ARCH 1

#include "kernel_operator.h"
#include "../causal_conv1d_common.h"
#include "causal_conv1d_regbase.h"

namespace NsCausalConv1d {

using namespace AscendC;
using namespace NsCausalConv1dCommon;

namespace Arch92 {

inline constexpr int32_t kFnCalcSlotCnt = MAX_WIDTH + 4;
inline constexpr int32_t kFnOutSlotCnt = 4;
static_assert(kCalcSlotCnt == kFnCalcSlotCnt, "A6 calc layout must back currF");
static_assert(kOutSlotCnt == kFnOutSlotCnt, "A6 FN runs four output slots");
inline constexpr int32_t kFnBytesPerElem = kRingSlotCnt * kElemBytes + kFnOutSlotCnt * kElemBytes +
                                           kFnCalcSlotCnt * static_cast<int32_t>(sizeof(float));
static_assert(kBytesPerElem == kFnBytesPerElem, "A6 kernel layout must equal the A6 byte budget");

template <typename T, int32_t kTemplateWidth>
__aicore__ inline void ProcessFnRollingToken(LocalTensor<T> ringCurr, LocalTensor<float> weightW0,
                                             LocalTensor<float> state0F, LocalTensor<float> state1F,
                                             LocalTensor<float> state2F, LocalTensor<float> biasF, LocalTensor<T> out,
                                             uint32_t dataCount, uint32_t tileStep, bool hasActivation, bool hasBias)
{
    if (hasBias) {
        if (hasActivation) {
            ComputeFnRollingTokenRegbase<T, kTemplateWidth, true, true>(
                ringCurr, weightW0, state0F, state1F, state2F, biasF, out, dataCount, tileStep);
        } else {
            ComputeFnRollingTokenRegbase<T, kTemplateWidth, false, true>(
                ringCurr, weightW0, state0F, state1F, state2F, biasF, out, dataCount, tileStep);
        }
        return;
    }
    if (hasActivation) {
        ComputeFnRollingTokenRegbase<T, kTemplateWidth, true, false>(
            ringCurr, weightW0, state0F, state1F, state2F, biasF, out, dataCount, tileStep);
    } else {
        ComputeFnRollingTokenRegbase<T, kTemplateWidth, false, false>(
            ringCurr, weightW0, state0F, state1F, state2F, biasF, out, dataCount, tileStep);
    }
}

template <typename T, int32_t kTemplateWidth>
__aicore__ inline void ProcessFnRollingTokenPair(LocalTensor<T> ringA, LocalTensor<T> ringB, LocalTensor<float> weightW0,
                                                 LocalTensor<float> state0F, LocalTensor<float> state1F,
                                                 LocalTensor<float> state2F, LocalTensor<float> biasF, LocalTensor<T> outA,
                                                 LocalTensor<T> outB, uint32_t dataCount, uint32_t tileStep,
                                                 bool hasActivation, bool hasBias)
{
    if (hasBias) {
        if (hasActivation) {
            ComputeFnRollingTokenPairRegbase<T, kTemplateWidth, true, true>(
                ringA, ringB, weightW0, state0F, state1F, state2F, biasF, outA, outB, dataCount, tileStep);
        } else {
            ComputeFnRollingTokenPairRegbase<T, kTemplateWidth, false, true>(
                ringA, ringB, weightW0, state0F, state1F, state2F, biasF, outA, outB, dataCount, tileStep);
        }
        return;
    }
    if (hasActivation) {
        ComputeFnRollingTokenPairRegbase<T, kTemplateWidth, true, false>(
            ringA, ringB, weightW0, state0F, state1F, state2F, biasF, outA, outB, dataCount, tileStep);
    } else {
        ComputeFnRollingTokenPairRegbase<T, kTemplateWidth, false, false>(
            ringA, ringB, weightW0, state0F, state1F, state2F, biasF, outA, outB, dataCount, tileStep);
    }
}

__aicore__ inline bool IsFnRollingFastPathEnabled(const CausalConv1dTilingData *tilingData)
{
    return (tilingData != nullptr) && (tilingData->hasNumAcceptedTokens == 0);
}

// UB -> UB row copy. copy_ubuf_to_ubuf counts bursts and gaps in 32B blocks, so
// the burst length is rounded up; the extra elements land in the tile padding.
template <typename T>
__aicore__ inline void CopyRowsUbToUb(LocalTensor<T> dst, LocalTensor<T> src, int32_t rows, int32_t blockDim,
                                      int32_t tileStep)
{
    constexpr int32_t kBytesPerBlock = 32;
    const int32_t blockLen = (blockDim * static_cast<int32_t>(sizeof(T)) + kBytesPerBlock - 1) / kBytesPerBlock;
    const int32_t strideBlocks = tileStep * static_cast<int32_t>(sizeof(T)) / kBytesPerBlock;
    const int32_t rowGap = strideBlocks - blockLen;
    if (blockLen <= 0 || rowGap < 0 || blockLen > 65535 || rowGap > 65535) {
        return;
    }
    const DataCopyParams params{static_cast<uint16_t>(rows), static_cast<uint16_t>(blockLen),
                                static_cast<uint16_t>(rowGap), static_cast<uint16_t>(rowGap)};
    DataCopy(dst, src, params);
}

// A6 update writes y over x, so a later window's history rows in x GM already
// hold outputs. The previous window's token block is still intact in UB, so the
// history is shifted from there instead of re-reading x GM.
template <typename T>
__aicore__ inline void ShiftUpdateHistoryFromPreviousWindow(LocalTensor<T> region, const CausalConv1dTilingData *td,
                                                            int32_t baseDim, int32_t tileStep, int32_t winTokens)
{
    const int32_t histCount = static_cast<int32_t>(td->width) - 1;
    const int32_t histRow0 = kMaxWidth - static_cast<int32_t>(td->width);
    CopyRowsUbToUb(region[histRow0 * tileStep], region[(histRow0 + winTokens) * tileStep], histCount, baseDim,
                   tileStep);
}

} // namespace Arch92

namespace CausalConv1dArch {

using Arch92::ProcessFnRollingToken;
using Arch92::ProcessFnRollingTokenPair;
using Arch92::IsFnRollingFastPathEnabled;
using Arch92::ShiftUpdateHistoryFromPreviousWindow;

} // namespace CausalConv1dArch

} // namespace NsCausalConv1d

#endif
