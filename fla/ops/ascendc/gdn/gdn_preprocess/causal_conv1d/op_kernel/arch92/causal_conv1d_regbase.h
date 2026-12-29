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
                MulAddDst(state0F, tokenF, weight1F, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                MulAddDst(state0F, tokenF, weight2F, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                MulAddDst(state0F, tokenF, weight3F, pregLoop);
            }
            if constexpr (hasBias) {
                LoadAlign<float>(biasRegF, biasAddr + j * REGBASE_VECTOR_LENGTH);
                Add(outputF, state0F, biasRegF, pregLoop);
            } else {
                Adds(outputF, state0F, 0.0f, pregLoop);
            }

            if constexpr (hasActivation) {
                Muls(tmpF, outputF, -1.0f, pregLoop);
                Exp(tmpF, tmpF, pregLoop);
            }

            // Overlap state updates with long-pipe SiLU Exp on A6's 3-issue pipeline.
            if constexpr (kTemplateWidth == 2) {
                Mul(state0F, tokenF, weight0F, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                LoadAlign<float>(state1F, state1Addr + j * REGBASE_VECTOR_LENGTH);
                MulAddDst(state1F, tokenF, weight1F, pregLoop);
                StoreAlign<float>(state0Addr + j * REGBASE_VECTOR_LENGTH, state1F, pregLoop);
                Mul(state1F, tokenF, weight0F, pregLoop);
                StoreAlign<float>(state1Addr + j * REGBASE_VECTOR_LENGTH, state1F, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                LoadAlign<float>(state1F, state1Addr + j * REGBASE_VECTOR_LENGTH);
                LoadAlign<float>(state2F, state2Addr + j * REGBASE_VECTOR_LENGTH);
                MulAddDst(state1F, tokenF, weight2F, pregLoop);
                MulAddDst(state2F, tokenF, weight1F, pregLoop);
                StoreAlign<float>(state0Addr + j * REGBASE_VECTOR_LENGTH, state1F, pregLoop);
                StoreAlign<float>(state1Addr + j * REGBASE_VECTOR_LENGTH, state2F, pregLoop);
                Mul(state2F, tokenF, weight0F, pregLoop);
                StoreAlign<float>(state2Addr + j * REGBASE_VECTOR_LENGTH, state2F, pregLoop);
            }
            if constexpr (kTemplateWidth == 2) {
                StoreAlign<float>(state0Addr + j * REGBASE_VECTOR_LENGTH, state0F, pregLoop);
            }

            if constexpr (hasActivation) {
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
        RegTensor<float> hist0F;
        RegTensor<float> hist1F;
        RegTensor<float> hist2F;
        MaskReg pregLoop;
        for (uint16_t j = 0; j < colLoopTimes; ++j) {
            pregLoop = UpdateMask<float>(dataCount);
            const uint32_t colOff = j * REGBASE_VECTOR_LENGTH;
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, weightAddr + colOff);
            Cast<float, T, CAST_TRAIT_B16_TO_B32>(weight0F, tokenT, pregLoop);
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, weightAddr + rowStride + colOff);
            Cast<float, T, CAST_TRAIT_B16_TO_B32>(weight1F, tokenT, pregLoop);
            if constexpr (kWidth >= 3) {
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, weightAddr + 2 * rowStride + colOff);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(weight2F, tokenT, pregLoop);
            }
            if constexpr (kWidth >= 4) {
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, weightAddr + 3 * rowStride + colOff);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(weight3F, tokenT, pregLoop);
            }
            if constexpr (kHasBias) {
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, biasAddr + colOff);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(biasF, tokenT, pregLoop);
            }
            // Preload initial sliding FP32 history rows once per channel vector
            // instead of reloading and recasting all kWidth rows on every token.
            if (winLen > 0) {
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(
                    tokenT, winAddr + (kMaxWidth - 2) * rowStride + colOff);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(hist0F, tokenT, pregLoop);
                if constexpr (kWidth >= 3) {
                    LoadAlign<T, LoadDist::DIST_UNPACK_B16>(
                        tokenT, winAddr + (kMaxWidth - 3) * rowStride + colOff);
                    Cast<float, T, CAST_TRAIT_B16_TO_B32>(hist1F, tokenT, pregLoop);
                }
                if constexpr (kWidth >= 4) {
                    LoadAlign<T, LoadDist::DIST_UNPACK_B16>(
                        tokenT, winAddr + (kMaxWidth - 4) * rowStride + colOff);
                    Cast<float, T, CAST_TRAIT_B16_TO_B32>(hist2F, tokenT, pregLoop);
                }
            }
            for (uint16_t t = 0; t < winLen; ++t) {
                LoadAlign<T, LoadDist::DIST_UNPACK_B16>(
                    tokenT, winAddr + ((kMaxWidth - 1) + t) * rowStride + colOff);
                Cast<float, T, CAST_TRAIT_B16_TO_B32>(tokenF, tokenT, pregLoop);
                if constexpr (kWidth == 2) {
                    Mul(accF, tokenF, weight1F, pregLoop);
                    MulAddDst(accF, hist0F, weight0F, pregLoop);
                } else if constexpr (kWidth == 3) {
                    Mul(accF, tokenF, weight2F, pregLoop);
                    MulAddDst(accF, hist0F, weight1F, pregLoop);
                    MulAddDst(accF, hist1F, weight0F, pregLoop);
                } else {
                    Mul(accF, tokenF, weight3F, pregLoop);
                    MulAddDst(accF, hist0F, weight2F, pregLoop);
                    MulAddDst(accF, hist1F, weight1F, pregLoop);
                    MulAddDst(accF, hist2F, weight0F, pregLoop);
                }
                if constexpr (kHasBias) {
                    Add(accF, accF, biasF, pregLoop);
                }
                if constexpr (kHasActivation) {
                    Muls(tmpF, accF, -1.0f, pregLoop);
                    Exp(tmpF, tmpF, pregLoop);
                }
                // Slide history registers while long-pipe SiLU Exp executes.
                if constexpr (kWidth >= 4) {
                    Adds(hist2F, hist1F, 0.0f, pregLoop);
                }
                if constexpr (kWidth >= 3) {
                    Adds(hist1F, hist0F, 0.0f, pregLoop);
                }
                Adds(hist0F, tokenF, 0.0f, pregLoop);
                if constexpr (kHasActivation) {
                    Adds(tmpF, tmpF, 1.0f, pregLoop);
                    Div(accF, accF, tmpF, pregLoop);
                }
                Cast<T, float, CAST_TRAIT_B32_TO_B16>(tokenT, accF, pregLoop);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(outAddr + t * rowStride + colOff, tokenT, pregLoop);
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
        RegTensor<float> tokenAF;
        RegTensor<float> tokenBF;
        RegTensor<float> weight0F;
        RegTensor<float> weight1F;
        RegTensor<float> weight2F;
        RegTensor<float> weight3F;
        RegTensor<float> state0F;
        RegTensor<float> state1F;
        RegTensor<float> state2F;
        RegTensor<float> outputAF;
        RegTensor<float> outputBF;
        RegTensor<float> biasRegF;
        RegTensor<float> siluAF;
        RegTensor<float> siluBF;
        MaskReg pregLoop;
        for (uint16_t j = 0; j < colLoopTimes; ++j) {
            pregLoop = UpdateMask<float>(dataCount);
            const uint32_t colOff = j * REGBASE_VECTOR_LENGTH;
            LoadAlign<float>(weight0F, weightAddr + colOff);
            LoadAlign<float>(weight1F, weightAddr + tileStep + colOff);
            if constexpr (kTemplateWidth >= 3) {
                LoadAlign<float>(weight2F, weightAddr + 2 * tileStep + colOff);
            }
            if constexpr (kTemplateWidth >= 4) {
                LoadAlign<float>(weight3F, weightAddr + 3 * tileStep + colOff);
            }
            if constexpr (hasBias) {
                LoadAlign<float>(biasRegF, biasAddr + colOff);
            }
            LoadAlign<float>(state0F, state0Addr + colOff);
            if constexpr (kTemplateWidth >= 3) {
                LoadAlign<float>(state1F, state1Addr + colOff);
            }
            if constexpr (kTemplateWidth >= 4) {
                LoadAlign<float>(state2F, state2Addr + colOff);
            }

            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, ringAAddr + colOff);
            Cast<float, T, CAST_TRAIT_B16_TO_B32>(tokenAF, tokenT, pregLoop);
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(tokenT, ringBAddr + colOff);
            Cast<float, T, CAST_TRAIT_B16_TO_B32>(tokenBF, tokenT, pregLoop);

            // Token A pre-activation output via MulAddDst.
            Adds(outputAF, state0F, 0.0f, pregLoop);
            if constexpr (kTemplateWidth == 2) {
                MulAddDst(outputAF, tokenAF, weight1F, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                MulAddDst(outputAF, tokenAF, weight2F, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                MulAddDst(outputAF, tokenAF, weight3F, pregLoop);
            }
            if constexpr (hasBias) {
                Add(outputAF, outputAF, biasRegF, pregLoop);
            }
            if constexpr (hasActivation) {
                Muls(siluAF, outputAF, -1.0f, pregLoop);
                Exp(siluAF, siluAF, pregLoop);
            }

            // Overlap Token A state update + Token B pre-activation output with Exp(siluAF).
            if constexpr (kTemplateWidth == 2) {
                Mul(state0F, tokenAF, weight0F, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                Adds(state0F, state1F, 0.0f, pregLoop);
                MulAddDst(state0F, tokenAF, weight1F, pregLoop);
                Mul(state1F, tokenAF, weight0F, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                Adds(state0F, state1F, 0.0f, pregLoop);
                MulAddDst(state0F, tokenAF, weight2F, pregLoop);
                Adds(state1F, state2F, 0.0f, pregLoop);
                MulAddDst(state1F, tokenAF, weight1F, pregLoop);
                Mul(state2F, tokenAF, weight0F, pregLoop);
            }

            Adds(outputBF, state0F, 0.0f, pregLoop);
            if constexpr (kTemplateWidth == 2) {
                MulAddDst(outputBF, tokenBF, weight1F, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                MulAddDst(outputBF, tokenBF, weight2F, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                MulAddDst(outputBF, tokenBF, weight3F, pregLoop);
            }
            if constexpr (hasBias) {
                Add(outputBF, outputBF, biasRegF, pregLoop);
            }
            if constexpr (hasActivation) {
                Muls(siluBF, outputBF, -1.0f, pregLoop);
                Exp(siluBF, siluBF, pregLoop);
                Adds(siluAF, siluAF, 1.0f, pregLoop);
                Div(outputAF, outputAF, siluAF, pregLoop);
            }

            // Overlap Token B state update with Exp(siluBF) and Div(outputAF).
            if constexpr (kTemplateWidth == 2) {
                Mul(state0F, tokenBF, weight0F, pregLoop);
            } else if constexpr (kTemplateWidth == 3) {
                Adds(state0F, state1F, 0.0f, pregLoop);
                MulAddDst(state0F, tokenBF, weight1F, pregLoop);
                Mul(state1F, tokenBF, weight0F, pregLoop);
            } else if constexpr (kTemplateWidth == 4) {
                Adds(state0F, state1F, 0.0f, pregLoop);
                MulAddDst(state0F, tokenBF, weight2F, pregLoop);
                Adds(state1F, state2F, 0.0f, pregLoop);
                MulAddDst(state1F, tokenBF, weight1F, pregLoop);
                Mul(state2F, tokenBF, weight0F, pregLoop);
            }

            if constexpr (hasActivation) {
                Adds(siluBF, siluBF, 1.0f, pregLoop);
                Div(outputBF, outputBF, siluBF, pregLoop);
            }

            if constexpr (IsSameType<T, float>::value) {
                StoreAlign<float>(outAAddr + colOff, outputAF, pregLoop);
                StoreAlign<float>(outBAddr + colOff, outputBF, pregLoop);
            } else {
                Cast<T, float, CAST_TRAIT_B32_TO_B16>(tokenT, outputAF, pregLoop);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(outAAddr + colOff, tokenT, pregLoop);
                Cast<T, float, CAST_TRAIT_B32_TO_B16>(tokenT, outputBF, pregLoop);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(outBAddr + colOff, tokenT, pregLoop);
            }
            StoreAlign<float>(state0Addr + colOff, state0F, pregLoop);
            if constexpr (kTemplateWidth >= 3) {
                StoreAlign<float>(state1Addr + colOff, state1F, pregLoop);
            }
            if constexpr (kTemplateWidth >= 4) {
                StoreAlign<float>(state2Addr + colOff, state2F, pregLoop);
            }
        }
    }
}

}

#endif
