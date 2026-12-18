/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d_common.h
 * \brief CausalConv1d shared constants, ring-buffer helpers and buffer layouts.
 */

#ifndef CAUSAL_CONV1D_COMMON_H
#define CAUSAL_CONV1D_COMMON_H

#include "kernel_operator.h"
#include "causal_conv1d_tiling_data.h"

namespace NsCausalConv1dCommon {

constexpr int32_t MAX_WIDTH = kMaxWidth;
constexpr int32_t TILE_STEP_ALIGN = 16;

__aicore__ inline int32_t SlotCurr(int32_t t)
{
    return (t + 3) % kRingSlotCnt;
}

__aicore__ inline int32_t SlotHist(int32_t t, int32_t i)
{
    return (t + 3 - i) % kRingSlotCnt;
}

__aicore__ inline int32_t SlotPrefetch(int32_t t)
{
    return (t + 4) % kRingSlotCnt;
}

// FromCalcBuf below lays out MAX_WIDTH + 4 float tiles:
// weightF[MAX_WIDTH], biasF, accF, tmpF, currF. Pin the allocation to that
// layout so an edit of any slot count fails the build instead of silently
// shifting every buffer. Only 3510 drops the trailing tile: it aliases state2
// onto biasF and must never read currF. 9201 reads currF (state2 when hasBias
// is on), so it must be allocated.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
static_assert(kCalcSlotCnt == MAX_WIDTH + 3, "3510 allocates through tmpF; currF stays unbacked");
#else
static_assert(kCalcSlotCnt == MAX_WIDTH + 4, "CalcBufLayout addresses MAX_WIDTH + 4 tiles");
#endif

struct CalcBufLayout {
    AscendC::LocalTensor<float> weightF;
    AscendC::LocalTensor<float> biasF;
    AscendC::LocalTensor<float> accF;
    AscendC::LocalTensor<float> tmpF;
    AscendC::LocalTensor<float> currF;

    __aicore__ inline CalcBufLayout() = default;

    __aicore__ static inline CalcBufLayout FromCalcBuf(AscendC::TBuf<AscendC::QuePosition::VECCALC> &calcBuf,
                                                       int32_t tileStep)
    {
        CalcBufLayout layout;
        AscendC::LocalTensor<float> calc = calcBuf.template Get<float>();
        layout.weightF = calc;
        layout.biasF = calc[MAX_WIDTH * tileStep];
        layout.accF = layout.biasF[tileStep];
        layout.tmpF = layout.accF[tileStep];
        // RegBase archs never read currF: its slot pays for the 2 extra output
        // slots (see kCalcSlotCnt in causal_conv1d_tiling_data.h).
        layout.currF = layout.tmpF[tileStep];
        return layout;
    }
};

}

#endif
