/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d_regbase.h
 * \brief CausalConv1d RegBase kernel implementation for arch92 (Ascend960DT).
 */

#ifndef CAUSAL_CONV1D_ARCH92_REGBASE_H
#define CAUSAL_CONV1D_ARCH92_REGBASE_H

namespace NsCausalConv1d {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint16_t REGBASE_VECTOR_LENGTH = VECTOR_REG_WIDTH / sizeof(float);

constexpr CastTrait CAST_TRAIT_B16_TO_B32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

constexpr CastTrait CAST_TRAIT_B32_TO_B16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename T, int32_t kTemplateWidth>
__aicore__ inline void RestoreFnLocalPartialsRegbase(
    LocalTensor<T> history, LocalTensor<float> weightF, LocalTensor<float> state0F, LocalTensor<float> state1F,
    LocalTensor<float> state2F, uint32_t dataCount, uint32_t tileStep)
{
    __ubuf__ T *historyAddr = (__ubuf__ T *)history.GetPhyAddr();
    __ubuf__ float *weightAddr = (__ubuf__ float *)weightF.GetPhyAddr();
    __ubuf__ float *state0Addr = (__ubuf__ float *)state0F.GetPhyAddr();
    __ubuf__ float *state1Addr = (__ubuf__ float *)state1F.GetPhyAddr();
    __ubuf__ float *state2Addr = (__ubuf__ float *)state2F.GetPhyAddr();

    uint16_t colLoopTimes = static_cast<uint16_t>(Ceil(dataCount, REGBASE_VECTOR_LENGTH));
    __VEC_SCOPE__
    {
        RegTensor<T> historyT;
        RegTensor<float> historyF;
        RegTensor<float> weight0F;
        RegTensor<float> weight1F;
        RegTensor<float> weight2F;
        RegTensor<float> state0F;
        RegTensor<float> state1F;
        RegTensor<float> state2F;
        RegTensor<float> tmpF;
        MaskReg pregLoop;
        for (uint16_t j = 0; j < colLoopTimes; ++j) {
            pregLoop = UpdateMask<float>(dataCount);
            LoadAlign<float>(weight0F, weightAddr + j * REGBASE_VECTOR_LENGTH);
            if constexpr (kTemplateWidth >= 3) {
                LoadAlign<float>(weight1F, weightAddr + tileStep + j * REGBASE_VECTOR_LENGTH);
            }
            if constexpr (kTemplateWidth >= 4) {
                LoadAlign<float>(weight2F, weightAddr + 2 * tileStep + j * REGBASE_VECTOR_LENGTH);
            }

            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(historyT, historyAddr + j * REGBASE_VECTOR_LENGTH);
            Cast<float, T, CAST_TRAIT_B16_TO_B32>(historyF, historyT, pregLoop);
            Mul(state0F, historyF, weight0F, pregLoop);

            if constexpr (kTemplateWidth >= 3) {
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(
                    historyT, historyAddr + tileStep + j * REGBASE_VECTOR_LENGTH);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(historyF, historyT, pregLoop);
                Mul(tmpF, historyF, weight1F, pregLoop);
                Add(state0F, state0F, tmpF, pregLoop);
                Mul(state1F, historyF, weight0F, pregLoop);
            }

            if constexpr (kTemplateWidth >= 4) {
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(
                    historyT, historyAddr + 2 * tileStep + j * REGBASE_VECTOR_LENGTH);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(historyF, historyT, pregLoop);
                Mul(tmpF, historyF, weight2F, pregLoop);
                Add(state0F, state0F, tmpF, pregLoop);
                Mul(tmpF, historyF, weight1F, pregLoop);
                Add(state1F, state1F, tmpF, pregLoop);
                Mul(state2F, historyF, weight0F, pregLoop);
            }

            StoreAlign<float>(state0Addr + j * REGBASE_VECTOR_LENGTH, state0F, pregLoop);
            if constexpr (kTemplateWidth >= 3) {
                StoreAlign<float>(state1Addr + j * REGBASE_VECTOR_LENGTH, state1F, pregLoop);
            }
            if constexpr (kTemplateWidth >= 4) {
                StoreAlign<float>(state2Addr + j * REGBASE_VECTOR_LENGTH, state2F, pregLoop);
            }
        }
    }
}

// hasBias: bias 在 silu 之前加进 output（out = act(acc + bias)），只读不参与
// state 递推，寄存器开销 1 个 RegTensor<float>。默认 false 时与上游等价。
template <typename T, int32_t kTemplateWidth, bool hasActivation, bool hasBias = false>
__aicore__ inline void ComputeFnRollingTokenRegbase(
    LocalTensor<T> ring, LocalTensor<float> weightF, LocalTensor<float> state0F, LocalTensor<float> state1F,
    LocalTensor<float> state2F, LocalTensor<float> biasF, LocalTensor<T> out, uint32_t dataCount, uint32_t tileStep)
{
    __ubuf__ T *ringAddr = (__ubuf__ T *)ring.GetPhyAddr();
    __ubuf__ float *weightAddr = (__ubuf__ float *)weightF.GetPhyAddr();
    __ubuf__ float *state0Addr = (__ubuf__ float *)state0F.GetPhyAddr();
    __ubuf__ float *state1Addr = (__ubuf__ float *)state1F.GetPhyAddr();
    __ubuf__ float *state2Addr = (__ubuf__ float *)state2F.GetPhyAddr();
    __ubuf__ float *biasAddr = (__ubuf__ float *)biasF.GetPhyAddr();
    __ubuf__ T *outAddr = (__ubuf__ T *)out.GetPhyAddr();

    uint16_t colLoopTimes = static_cast<uint16_t>(Ceil(dataCount, REGBASE_VECTOR_LENGTH));
    __VEC_SCOPE__
    {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        RegTensor<T> tokenT;
        RegTensor<float> tokenF;
        RegTensor<float> weight0F;
        RegTensor<float> weight1F;
        RegTensor<float> weight2F;
        RegTensor<float> weight3F;
        RegTensor<float> state0F;
        RegTensor<float> state1F;
        RegTensor<float> state2F;
        RegTensor<float> outputF;
        RegTensor<float> biasRegF;
        RegTensor<float> tmpF;
        MaskReg pregLoop;
        for (uint16_t j = 0; j < colLoopTimes; ++j) {
            pregLoop = UpdateMask<float>(dataCount);
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, ringAddr + j * REGBASE_VECTOR_LENGTH);
            Cast<float, T, CAST_TRAIT_B16_TO_B32>(tokenF, tokenT, pregLoop);
            LoadAlign<float>(weight0F, weightAddr + j * REGBASE_VECTOR_LENGTH);
            LoadAlign<float>(weight1F, weightAddr + tileStep + j * REGBASE_VECTOR_LENGTH);
            if constexpr (kTemplateWidth >= 3) {
                LoadAlign<float>(weight2F, weightAddr + 2 * tileStep + j * REGBASE_VECTOR_LENGTH);
            }
            if constexpr (kTemplateWidth >= 4) {
                LoadAlign<float>(weight3F, weightAddr + 3 * tileStep + j * REGBASE_VECTOR_LENGTH);
            }

            LoadAlign<float>(state0F, state0Addr + j * REGBASE_VECTOR_LENGTH);
            if constexpr (kTemplateWidth == 2) {
                Mul(tmpF, tokenF, weight1F, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                Mul(tmpF, tokenF, weight2F, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                Mul(tmpF, tokenF, weight3F, pregLoop);
            }
            Add(outputF, state0F, tmpF, pregLoop);

            if constexpr (kTemplateWidth == 2) {
                Mul(state0F, tokenF, weight0F, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                LoadAlign<float>(state1F, state1Addr + j * REGBASE_VECTOR_LENGTH);
                Mul(tmpF, tokenF, weight1F, pregLoop);
                Add(state0F, state1F, tmpF, pregLoop);
                Mul(state1F, tokenF, weight0F, pregLoop);
                StoreAlign<float>(state1Addr + j * REGBASE_VECTOR_LENGTH, state1F, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                LoadAlign<float>(state1F, state1Addr + j * REGBASE_VECTOR_LENGTH);
                LoadAlign<float>(state2F, state2Addr + j * REGBASE_VECTOR_LENGTH);
                Mul(tmpF, tokenF, weight2F, pregLoop);
                Add(state0F, state1F, tmpF, pregLoop);
                Mul(tmpF, tokenF, weight1F, pregLoop);
                Add(state1F, state2F, tmpF, pregLoop);
                Mul(state2F, tokenF, weight0F, pregLoop);
                StoreAlign<float>(state1Addr + j * REGBASE_VECTOR_LENGTH, state1F, pregLoop);
                StoreAlign<float>(state2Addr + j * REGBASE_VECTOR_LENGTH, state2F, pregLoop);
            }
            StoreAlign<float>(state0Addr + j * REGBASE_VECTOR_LENGTH, state0F, pregLoop);

            // hasBias：bias 叠加在激活之前（vllm 语义 out = act(acc + bias)）。
            if constexpr (hasBias) {
                LoadAlign<float>(biasRegF, biasAddr + j * REGBASE_VECTOR_LENGTH);
                Add(outputF, outputF, biasRegF, pregLoop);
            }

            if constexpr (hasActivation) {
                Muls(tmpF, outputF, -1.0f, pregLoop);
                Exp(tmpF, tmpF, pregLoop);
                Adds(tmpF, tmpF, 1.0f, pregLoop);
                Div(outputF, outputF, tmpF, pregLoop);
            }

            if constexpr (IsSameType<T, float>::value) {
                StoreAlign<float>(outAddr + j * REGBASE_VECTOR_LENGTH, outputF, pregLoop);
            } else {
                Cast<T, float, CAST_TRAIT_B32_TO_B16>(tokenT, outputF, pregLoop);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(outAddr + j * REGBASE_VECTOR_LENGTH, tokenT, pregLoop);
            }
        }
    }
}

// One UPDATE window: conv over `winLen` tokens of the window region, where
// region row r holds token (winStart - (kMaxWidth-1) + r). The newest tap of
// token t is region row (kMaxWidth-1+t); weight rows keep the op layout so
// row kWidth-1 is the newest tap.
template <typename T, int32_t kWidth, bool kHasBias, bool kHasActivation>
__aicore__ inline void ComputeUpdateWindowRegbase(LocalTensor<T> window, LocalTensor<T> weight, LocalTensor<T> bias,
                                                  LocalTensor<T> out, uint32_t winLen, uint32_t dataCount,
                                                  uint32_t rowStride)
{
    __ubuf__ T *winAddr = (__ubuf__ T *)window.GetPhyAddr();
    __ubuf__ T *weightAddr = (__ubuf__ T *)weight.GetPhyAddr();
    __ubuf__ T *biasAddr = (__ubuf__ T *)bias.GetPhyAddr();
    __ubuf__ T *outAddr = (__ubuf__ T *)out.GetPhyAddr();

    uint16_t colLoopTimes = static_cast<uint16_t>(Ceil(dataCount, REGBASE_VECTOR_LENGTH));
    __VEC_SCOPE__
    {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        RegTensor<T> tokenT;
        RegTensor<float> tokenF;
        RegTensor<float> weight0F;
        RegTensor<float> weight1F;
        RegTensor<float> weight2F;
        RegTensor<float> weight3F;
        RegTensor<float> biasF;
        RegTensor<float> accF;
        RegTensor<float> tmpF;
        MaskReg pregLoop;
        for (uint16_t j = 0; j < colLoopTimes; ++j) {
            pregLoop = UpdateMask<float>(dataCount);
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, weightAddr + j * REGBASE_VECTOR_LENGTH);
            Cast<float, T, CAST_TRAIT_B16_TO_B32>(weight0F, tokenT, pregLoop);
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, weightAddr + rowStride + j * REGBASE_VECTOR_LENGTH);
            Cast<float, T, CAST_TRAIT_B16_TO_B32>(weight1F, tokenT, pregLoop);
            if constexpr (kWidth >= 3) {
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, weightAddr + 2 * rowStride + j * REGBASE_VECTOR_LENGTH);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(weight2F, tokenT, pregLoop);
            }
            if constexpr (kWidth >= 4) {
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, weightAddr + 3 * rowStride + j * REGBASE_VECTOR_LENGTH);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(weight3F, tokenT, pregLoop);
            }
            if constexpr (kHasBias) {
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, biasAddr + j * REGBASE_VECTOR_LENGTH);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(biasF, tokenT, pregLoop);
            }
            for (uint16_t t = 0; t < winLen; ++t) {
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(
                    tokenT, winAddr + ((kMaxWidth - 1) + t) * rowStride + j * REGBASE_VECTOR_LENGTH);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(tokenF, tokenT, pregLoop);
                if constexpr (kWidth == 2) {
                    Mul(accF, tokenF, weight1F, pregLoop);
                } else if constexpr (kWidth == 3) {
                    Mul(accF, tokenF, weight2F, pregLoop);
                } else {
                    Mul(accF, tokenF, weight3F, pregLoop);
                }
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(
                    tokenT, winAddr + ((kMaxWidth - 2) + t) * rowStride + j * REGBASE_VECTOR_LENGTH);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(tokenF, tokenT, pregLoop);
                if constexpr (kWidth == 2) {
                    Mul(tmpF, tokenF, weight0F, pregLoop);
                } else if constexpr (kWidth == 3) {
                    Mul(tmpF, tokenF, weight1F, pregLoop);
                } else {
                    Mul(tmpF, tokenF, weight2F, pregLoop);
                }
                Add(accF, accF, tmpF, pregLoop);
                if constexpr (kWidth >= 3) {
                    LoadAlign<T, LoadDist::DIST_UNPACK_B16>(
                        tokenT, winAddr + ((kMaxWidth - 3) + t) * rowStride + j * REGBASE_VECTOR_LENGTH);
                    Cast<float, T, CAST_TRAIT_B16_TO_B32>(tokenF, tokenT, pregLoop);
                    if constexpr (kWidth == 3) {
                        Mul(tmpF, tokenF, weight0F, pregLoop);
                    } else {
                        Mul(tmpF, tokenF, weight1F, pregLoop);
                    }
                    Add(accF, accF, tmpF, pregLoop);
                }
                if constexpr (kWidth >= 4) {
                    LoadAlign<T, LoadDist::DIST_UNPACK_B16>(
                        tokenT, winAddr + (0 + t) * rowStride + j * REGBASE_VECTOR_LENGTH);
                    Cast<float, T, CAST_TRAIT_B16_TO_B32>(tokenF, tokenT, pregLoop);
                    Mul(tmpF, tokenF, weight0F, pregLoop);
                    Add(accF, accF, tmpF, pregLoop);
                }
                if constexpr (kHasBias) {
                    Add(accF, accF, biasF, pregLoop);
                }
                if constexpr (kHasActivation) {
                    Muls(tmpF, accF, -1.0f, pregLoop);
                    Exp(tmpF, tmpF, pregLoop);
                    Adds(tmpF, tmpF, 1.0f, pregLoop);
                    Div(accF, accF, tmpF, pregLoop);
                }
                Cast<T, float, CAST_TRAIT_B32_TO_B16>(tokenT, accF, pregLoop);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(
                    outAddr + t * rowStride + j * REGBASE_VECTOR_LENGTH, tokenT, pregLoop);
            }
        }
    }
}

template <typename T, int32_t kTemplateWidth, bool hasActivation, bool hasBias = false>
__aicore__ inline void ComputeFnRollingTokenPairRegbase(
    LocalTensor<T> ringA, LocalTensor<T> ringB, LocalTensor<float> weightF, LocalTensor<float> state0F,
    LocalTensor<float> state1F, LocalTensor<float> state2F, LocalTensor<float> biasF, LocalTensor<T> outA,
    LocalTensor<T> outB, uint32_t dataCount, uint32_t tileStep)
{
    __ubuf__ T *ringAAddr = (__ubuf__ T *)ringA.GetPhyAddr();
    __ubuf__ T *ringBAddr = (__ubuf__ T *)ringB.GetPhyAddr();
    __ubuf__ float *weightAddr = (__ubuf__ float *)weightF.GetPhyAddr();
    __ubuf__ float *state0Addr = (__ubuf__ float *)state0F.GetPhyAddr();
    __ubuf__ float *state1Addr = (__ubuf__ float *)state1F.GetPhyAddr();
    __ubuf__ float *state2Addr = (__ubuf__ float *)state2F.GetPhyAddr();
    __ubuf__ float *biasAddr = (__ubuf__ float *)biasF.GetPhyAddr();
    __ubuf__ T *outAAddr = (__ubuf__ T *)outA.GetPhyAddr();
    __ubuf__ T *outBAddr = (__ubuf__ T *)outB.GetPhyAddr();

    uint16_t colLoopTimes = static_cast<uint16_t>(Ceil(dataCount, REGBASE_VECTOR_LENGTH));
    __VEC_SCOPE__
    {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        RegTensor<T> tokenT;
        RegTensor<float> tokenF;
        RegTensor<float> weight0F;
        RegTensor<float> weight1F;
        RegTensor<float> weight2F;
        RegTensor<float> weight3F;
        RegTensor<float> state0F;
        RegTensor<float> state1F;
        RegTensor<float> state2F;
        RegTensor<float> outputF;
        RegTensor<float> biasRegF;
        RegTensor<float> tmpF;
        MaskReg pregLoop;
        for (uint16_t j = 0; j < colLoopTimes; ++j) {
            pregLoop = UpdateMask<float>(dataCount);
            LoadAlign<float>(weight0F, weightAddr + j * REGBASE_VECTOR_LENGTH);
            LoadAlign<float>(weight1F, weightAddr + tileStep + j * REGBASE_VECTOR_LENGTH);
            if constexpr (kTemplateWidth >= 3) {
                LoadAlign<float>(weight2F, weightAddr + 2 * tileStep + j * REGBASE_VECTOR_LENGTH);
            }
            if constexpr (kTemplateWidth >= 4) {
                LoadAlign<float>(weight3F, weightAddr + 3 * tileStep + j * REGBASE_VECTOR_LENGTH);
            }
            LoadAlign<float>(state0F, state0Addr + j * REGBASE_VECTOR_LENGTH);
            if constexpr (kTemplateWidth >= 3) {
                LoadAlign<float>(state1F, state1Addr + j * REGBASE_VECTOR_LENGTH);
            }
            if constexpr (kTemplateWidth >= 4) {
                LoadAlign<float>(state2F, state2Addr + j * REGBASE_VECTOR_LENGTH);
            }

            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, ringAAddr + j * REGBASE_VECTOR_LENGTH);
            Cast<float, T, CAST_TRAIT_B16_TO_B32>(tokenF, tokenT, pregLoop);
            if constexpr (kTemplateWidth == 2) {
                Mul(tmpF, tokenF, weight1F, pregLoop);
                Add(outputF, state0F, tmpF, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                Mul(tmpF, tokenF, weight2F, pregLoop);
                Add(outputF, state0F, tmpF, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                Mul(tmpF, tokenF, weight3F, pregLoop);
                Add(outputF, state0F, tmpF, pregLoop);
            }
            if constexpr (hasBias) {
                LoadAlign<float>(biasRegF, biasAddr + j * REGBASE_VECTOR_LENGTH);
                Add(outputF, outputF, biasRegF, pregLoop);
            }
            if constexpr (hasActivation) {
                Muls(tmpF, outputF, -1.0f, pregLoop);
                Exp(tmpF, tmpF, pregLoop);
                Adds(tmpF, tmpF, 1.0f, pregLoop);
                Div(outputF, outputF, tmpF, pregLoop);
            }
            if constexpr (IsSameType<T, float>::value) {
                StoreAlign<float>(outAAddr + j * REGBASE_VECTOR_LENGTH, outputF, pregLoop);
            } else {
                Cast<T, float, CAST_TRAIT_B32_TO_B16>(tokenT, outputF, pregLoop);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(outAAddr + j * REGBASE_VECTOR_LENGTH, tokenT, pregLoop);
            }
            if constexpr (kTemplateWidth == 2) {
                Mul(state0F, tokenF, weight0F, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                Mul(tmpF, tokenF, weight1F, pregLoop);
                Add(state0F, state1F, tmpF, pregLoop);
                Mul(state1F, tokenF, weight0F, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                Mul(tmpF, tokenF, weight2F, pregLoop);
                Add(state0F, state1F, tmpF, pregLoop);
                Mul(tmpF, tokenF, weight1F, pregLoop);
                Add(state1F, state2F, tmpF, pregLoop);
                Mul(state2F, tokenF, weight0F, pregLoop);
            }

            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, ringBAddr + j * REGBASE_VECTOR_LENGTH);
            Cast<float, T, CAST_TRAIT_B16_TO_B32>(tokenF, tokenT, pregLoop);
            if constexpr (kTemplateWidth == 2) {
                Mul(tmpF, tokenF, weight1F, pregLoop);
                Add(outputF, state0F, tmpF, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                Mul(tmpF, tokenF, weight2F, pregLoop);
                Add(outputF, state0F, tmpF, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                Mul(tmpF, tokenF, weight3F, pregLoop);
                Add(outputF, state0F, tmpF, pregLoop);
            }
            if constexpr (hasBias) {
                LoadAlign<float>(biasRegF, biasAddr + j * REGBASE_VECTOR_LENGTH);
                Add(outputF, outputF, biasRegF, pregLoop);
            }
            if constexpr (hasActivation) {
                Muls(tmpF, outputF, -1.0f, pregLoop);
                Exp(tmpF, tmpF, pregLoop);
                Adds(tmpF, tmpF, 1.0f, pregLoop);
                Div(outputF, outputF, tmpF, pregLoop);
            }
            if constexpr (IsSameType<T, float>::value) {
                StoreAlign<float>(outBAddr + j * REGBASE_VECTOR_LENGTH, outputF, pregLoop);
            } else {
                Cast<T, float, CAST_TRAIT_B32_TO_B16>(tokenT, outputF, pregLoop);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(outBAddr + j * REGBASE_VECTOR_LENGTH, tokenT, pregLoop);
            }
            if constexpr (kTemplateWidth == 2) {
                Mul(state0F, tokenF, weight0F, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                Mul(tmpF, tokenF, weight1F, pregLoop);
                Add(state0F, state1F, tmpF, pregLoop);
                Mul(state1F, tokenF, weight0F, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                Mul(tmpF, tokenF, weight2F, pregLoop);
                Add(state0F, state1F, tmpF, pregLoop);
                Mul(tmpF, tokenF, weight1F, pregLoop);
                Add(state1F, state2F, tmpF, pregLoop);
                Mul(state2F, tokenF, weight0F, pregLoop);
            }

            StoreAlign<float>(state0Addr + j * REGBASE_VECTOR_LENGTH, state0F, pregLoop);
            if constexpr (kTemplateWidth >= 3) {
                StoreAlign<float>(state1Addr + j * REGBASE_VECTOR_LENGTH, state1F, pregLoop);
            }
            if constexpr (kTemplateWidth >= 4) {
                StoreAlign<float>(state2Addr + j * REGBASE_VECTOR_LENGTH, state2F, pregLoop);
            }
        }
    }
}

}

#endif
