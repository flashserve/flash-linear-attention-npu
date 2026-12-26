/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef RECURRENT_GATED_DELTA_RULE_ARCH92_H
#define RECURRENT_GATED_DELTA_RULE_ARCH92_H

#include <type_traits>

#include "kernel_operator.h"
#include "../recurrent_gated_delta_rule_struct.h"

namespace RecurrentGatedDeltaRuleV2 {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint32_t MAX_TOKEN_TILE = RecurrentGatedDeltaRule::RGDR_A6_MAX_TOKEN_TILE;
constexpr uint32_t SHORT_TOKEN_TILE = RecurrentGatedDeltaRule::RGDR_A6_SHORT_TOKEN_TILE;
constexpr uint32_t INPUT_BUFFERS = 2;
constexpr uint32_t STATE_BANKS = 3;
constexpr uint32_t STATE_IO_BUFFERS = 2;
static_assert(STATE_BANKS == 3U, "A6 state pipeline assumes 3 FP32 state banks");
constexpr uint32_t DATA_BLOCK_BYTES = 32;
constexpr uint32_t BF16_PER_BLOCK = DATA_BLOCK_BYTES / sizeof(bfloat16_t);
constexpr uint16_t FP32_PER_REG = VECTOR_REG_WIDTH / sizeof(float);
constexpr uint16_t REQUIRED_DIM = 2 * FP32_PER_REG;
constexpr uint64_t INVALID_STATE_SLOT = static_cast<uint64_t>(-1);

constexpr CastTrait FP32_TO_B16_ZERO = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::MERGING, RoundMode::CAST_RINT};
constexpr CastTrait FP32_TO_B16_ONE = {
    RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait B16_TO_FP32_ZERO = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait B16_TO_FP32_ONE = {
    RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};

template <typename inType, typename outType, typename stateType,
          typename gType, typename betaType,
          bool HAS_G, bool NORMALIZE_QK, bool RAW_GATE,
          bool BETA_SIGMOID, bool ALLOW_NEGATIVE,
          bool INITIAL_STATE, bool WRITE_FP32_STATE, bool WRITE_BF16_STATE,
          bool WAIT_PREV_STATE_STORE, bool PRECOMPUTED_NEG_EXP_A>
__simd_callee__ inline void RecurrentGatedDeltaRuleStepVf(
    __ubuf__ float *stateOut, __ubuf__ float *stateIn,
    __ubuf__ stateType *stateIo,
    __ubuf__ inType *keyRaw, __ubuf__ inType *queryRaw, __ubuf__ inType *valueRaw,
    __ubuf__ gType *gRaw, __ubuf__ betaType *betaRaw,
    __ubuf__ outType *output, uint16_t vRows,
    float scale, float aLog, float dtBias,
    RegTensor<float> &precomputedNegExpA)
{
    MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskFirst = CreateMask<float, MaskPattern::VL1>();

    RegTensor<float> key0;
    RegTensor<float> key1;
    RegTensor<float> updateKey0;
    RegTensor<float> updateKey1;
    RegTensor<float> query0;
    RegTensor<float> query1;
    RegTensor<float> scalarGate;

    {
        RegTensor<inType> keyPacked;
        RegTensor<inType> queryPacked;
        LoadAlign<inType, LoadDist::DIST_NORM>(keyPacked, keyRaw);
        LoadAlign<inType, LoadDist::DIST_NORM>(queryPacked, queryRaw);
        Cast<float, inType, B16_TO_FP32_ZERO>(key0, keyPacked, maskB16);
        Cast<float, inType, B16_TO_FP32_ZERO>(query0, queryPacked, maskB16);
        Cast<float, inType, B16_TO_FP32_ONE>(key1, keyPacked, maskB16);
        Cast<float, inType, B16_TO_FP32_ONE>(query1, queryPacked, maskB16);

        RegTensor<float> one;
        if constexpr (NORMALIZE_QK || BETA_SIGMOID) {
            Duplicate(one, 1.0f, maskFp32);
        }
        if constexpr (NORMALIZE_QK) {
            RegTensor<float> queryWork;
            RegTensor<float> keyWork;
            RegTensor<float> queryNorm;
            RegTensor<float> keyNorm;
            RegTensor<float> queryInvNorm;
            RegTensor<float> keyInvNorm;
            Mul(queryWork, query0, query0, maskFp32);
            Mul(keyWork, key0, key0, maskFp32);
            MulAddDst(queryWork, query1, query1, maskFp32);
            MulAddDst(keyWork, key1, key1, maskFp32);
            ReduceSum(queryNorm, queryWork, maskFp32);
            ReduceSum(keyNorm, keyWork, maskFp32);
            Adds(queryNorm, queryNorm, 1.0e-6f, maskFirst);
            Adds(keyNorm, keyNorm, 1.0e-6f, maskFirst);
            Sqrt(queryNorm, queryNorm, maskFirst);
            Sqrt(keyNorm, keyNorm, maskFirst);
            Div(queryInvNorm, one, queryNorm, maskFirst);
            Div(keyInvNorm, one, keyNorm, maskFirst);
            Muls(queryInvNorm, queryInvNorm, scale, maskFirst);
            Duplicate(queryWork, queryInvNorm, maskFp32);
            Duplicate(keyWork, keyInvNorm, maskFp32);
            Mul(query0, query0, queryWork, maskFp32);
            Mul(key0, key0, keyWork, maskFp32);
            Mul(query1, query1, queryWork, maskFp32);
            Mul(key1, key1, keyWork, maskFp32);
        } else {
            Muls(query0, query0, scale, maskFp32);
            Muls(query1, query1, scale, maskFp32);
        }

        if constexpr (HAS_G) {
            if constexpr (std::is_same<gType, float>::value) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(scalarGate, gRaw);
            } else {
                RegTensor<gType> gPacked;
                LoadAlign<gType, LoadDist::DIST_BRC_B16>(gPacked, gRaw);
                Cast<float, gType, B16_TO_FP32_ZERO>(scalarGate, gPacked, maskB16);
            }
        } else {
            (void)gRaw;
        }

        RegTensor<float> beta;
        if constexpr (std::is_same<betaType, float>::value) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(beta, betaRaw);
        } else {
            RegTensor<betaType> betaPacked;
            LoadAlign<betaType, LoadDist::DIST_BRC_B16>(betaPacked, betaRaw);
            Cast<float, betaType, B16_TO_FP32_ZERO>(beta, betaPacked, maskB16);
        }

        RegTensor<float> gateWork;
        RegTensor<float> localNegExpA;
        if constexpr (HAS_G && RAW_GATE) {
            Adds(scalarGate, scalarGate, dtBias, maskFp32);
        } else {
            (void)aLog;
            (void)dtBias;
        }
        if constexpr (!(HAS_G && RAW_GATE && PRECOMPUTED_NEG_EXP_A)) {
            (void)precomputedNegExpA;
        }
        if constexpr (BETA_SIGMOID) {
            Muls(beta, beta, -1.0f, maskFp32);
        }
        if constexpr (HAS_G && RAW_GATE && !PRECOMPUTED_NEG_EXP_A) {
            Duplicate(localNegExpA, aLog, maskFp32);
        }
        if constexpr (HAS_G && !RAW_GATE) {
            Exp(scalarGate, scalarGate, maskFp32);
        }
        if constexpr (HAS_G && RAW_GATE && !PRECOMPUTED_NEG_EXP_A) {
            Exp(localNegExpA, localNegExpA, maskFp32);
        }
        if constexpr (BETA_SIGMOID) {
            Exp(beta, beta, maskFp32);
        }
        if constexpr (HAS_G && RAW_GATE) {
            Exp(gateWork, scalarGate, maskFp32);
        }
        if constexpr (BETA_SIGMOID) {
            Adds(beta, beta, 1.0f, maskFp32);
        }
        if constexpr (HAS_G && RAW_GATE) {
            Adds(gateWork, gateWork, 1.0f, maskFp32);
        }
        if constexpr (HAS_G && RAW_GATE && !PRECOMPUTED_NEG_EXP_A) {
            Muls(localNegExpA, localNegExpA, -1.0f, maskFp32);
        }
        if constexpr (BETA_SIGMOID) {
            Div(beta, one, beta, maskFp32);
        }
        if constexpr (HAS_G && RAW_GATE) {
            Ln(gateWork, gateWork, maskFp32);
        }
        if constexpr (BETA_SIGMOID && ALLOW_NEGATIVE) {
            Muls(beta, beta, 2.0f, maskFp32);
        }
        if constexpr (HAS_G && RAW_GATE) {
            if constexpr (PRECOMPUTED_NEG_EXP_A) {
                Mul(scalarGate, gateWork, precomputedNegExpA, maskFp32);
            } else {
                Mul(scalarGate, gateWork, localNegExpA, maskFp32);
            }
            Exp(scalarGate, scalarGate, maskFp32);
        }
        Mul(updateKey0, key0, beta, maskFp32);
        Mul(updateKey1, key1, beta, maskFp32);
    }

    if constexpr (!WRITE_FP32_STATE) {
        (void)stateOut;
    }
    if constexpr (!WRITE_BF16_STATE) {
        (void)stateIo;
    }

    // Sunk after the token header so previous-step UB state stores overlap with
    // Q/K/g/beta vector ops before the next step reads stateIn.
    if constexpr (WAIT_PREV_STATE_STORE) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }

    UnalignRegForStore outputStore;
    __ubuf__ outType *outputAddr = output;
    #pragma unroll 1
    for (uint16_t row = 0; row < vRows; row += 4) {
        const uint32_t rowOffset0 = static_cast<uint32_t>(row) * REQUIRED_DIM;
        const uint32_t rowOffset1 = rowOffset0 + REQUIRED_DIM;
        const uint32_t rowOffset2 = rowOffset0 + 2U * REQUIRED_DIM;
        const uint32_t rowOffset3 = rowOffset0 + 3U * REQUIRED_DIM;

        RegTensor<float> s0, s1, s2, s3, s4, s5, s6, s7;
        if constexpr (INITIAL_STATE && !std::is_same<stateType, float>::value) {
            __ubuf__ stateType *initialState = (__ubuf__ stateType *)stateIn;
            RegTensor<stateType> sp0, sp1;
            LoadAlign<stateType, LoadDist::DIST_NORM>(sp0, initialState + rowOffset0);
            LoadAlign<stateType, LoadDist::DIST_NORM>(sp1, initialState + rowOffset1);
            Cast<float, stateType, B16_TO_FP32_ZERO>(s0, sp0, maskB16);
            Cast<float, stateType, B16_TO_FP32_ONE>(s1, sp0, maskB16);
            Cast<float, stateType, B16_TO_FP32_ZERO>(s2, sp1, maskB16);
            Cast<float, stateType, B16_TO_FP32_ONE>(s3, sp1, maskB16);
            LoadAlign<stateType, LoadDist::DIST_NORM>(sp0, initialState + rowOffset2);
            LoadAlign<stateType, LoadDist::DIST_NORM>(sp1, initialState + rowOffset3);
            Cast<float, stateType, B16_TO_FP32_ZERO>(s4, sp0, maskB16);
            Cast<float, stateType, B16_TO_FP32_ONE>(s5, sp0, maskB16);
            Cast<float, stateType, B16_TO_FP32_ZERO>(s6, sp1, maskB16);
            Cast<float, stateType, B16_TO_FP32_ONE>(s7, sp1, maskB16);
        } else {
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s0, s1, stateIn + rowOffset0);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s2, s3, stateIn + rowOffset1);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s4, s5, stateIn + rowOffset2);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s6, s7, stateIn + rowOffset3);
        }

        if constexpr (HAS_G) {
            Mul(s0, s0, scalarGate, maskFp32);
            Mul(s1, s1, scalarGate, maskFp32);
            Mul(s2, s2, scalarGate, maskFp32);
            Mul(s3, s3, scalarGate, maskFp32);
            Mul(s4, s4, scalarGate, maskFp32);
            Mul(s5, s5, scalarGate, maskFp32);
            Mul(s6, s6, scalarGate, maskFp32);
            Mul(s7, s7, scalarGate, maskFp32);
        }

        RegTensor<float> w0, w1, w2, w3;
        RegTensor<float> d0, d1, d2, d3;
        Mul(w0, s0, key0, maskFp32);
        Mul(w1, s2, key0, maskFp32);
        Mul(w2, s4, key0, maskFp32);
        Mul(w3, s6, key0, maskFp32);
        MulAddDst(w0, s1, key1, maskFp32);
        MulAddDst(w1, s3, key1, maskFp32);
        MulAddDst(w2, s5, key1, maskFp32);
        MulAddDst(w3, s7, key1, maskFp32);
        ReduceSum(d0, w0, maskFp32);
        ReduceSum(d1, w1, maskFp32);
        ReduceSum(d2, w2, maskFp32);
        ReduceSum(d3, w3, maskFp32);

        // Overlap 4 value loads + casts with the long-pipe ReduceSum latency (<=25 live regs).
        {
            RegTensor<inType> vp0, vp1;
            LoadAlign<inType, LoadDist::DIST_BRC_B16>(vp0, valueRaw + row);
            LoadAlign<inType, LoadDist::DIST_BRC_B16>(vp1, valueRaw + row + 1);
            Cast<float, inType, B16_TO_FP32_ZERO>(w0, vp0, maskB16);
            Cast<float, inType, B16_TO_FP32_ZERO>(w1, vp1, maskB16);
            LoadAlign<inType, LoadDist::DIST_BRC_B16>(vp0, valueRaw + row + 2);
            LoadAlign<inType, LoadDist::DIST_BRC_B16>(vp1, valueRaw + row + 3);
            Cast<float, inType, B16_TO_FP32_ZERO>(w2, vp0, maskB16);
            Cast<float, inType, B16_TO_FP32_ZERO>(w3, vp1, maskB16);
        }
        Duplicate(d0, d0, maskFp32);
        Duplicate(d1, d1, maskFp32);
        Duplicate(d2, d2, maskFp32);
        Duplicate(d3, d3, maskFp32);

        Sub(w0, w0, d0, maskFp32);
        Sub(w1, w1, d1, maskFp32);
        Sub(w2, w2, d2, maskFp32);
        Sub(w3, w3, d3, maskFp32);
        MulAddDst(s0, w0, updateKey0, maskFp32);
        MulAddDst(s1, w0, updateKey1, maskFp32);
        MulAddDst(s2, w1, updateKey0, maskFp32);
        MulAddDst(s3, w1, updateKey1, maskFp32);
        MulAddDst(s4, w2, updateKey0, maskFp32);
        MulAddDst(s5, w2, updateKey1, maskFp32);
        MulAddDst(s6, w3, updateKey0, maskFp32);
        MulAddDst(s7, w3, updateKey1, maskFp32);

        Mul(w0, s0, query0, maskFp32);
        Mul(w1, s2, query0, maskFp32);
        Mul(w2, s4, query0, maskFp32);
        Mul(w3, s6, query0, maskFp32);
        MulAddDst(w0, s1, query1, maskFp32);
        MulAddDst(w1, s3, query1, maskFp32);
        MulAddDst(w2, s5, query1, maskFp32);
        MulAddDst(w3, s7, query1, maskFp32);
        ReduceSum(d0, w0, maskFp32);
        ReduceSum(d1, w1, maskFp32);
        ReduceSum(d2, w2, maskFp32);
        ReduceSum(d3, w3, maskFp32);

        // Overlap state UB stores (and optional BF16 checkpoint casts) with output ReduceSums.
        if constexpr (WRITE_FP32_STATE) {
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(stateOut + rowOffset0, s0, s1, maskFp32);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(stateOut + rowOffset1, s2, s3, maskFp32);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(stateOut + rowOffset2, s4, s5, maskFp32);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(stateOut + rowOffset3, s6, s7, maskFp32);
        }
        if constexpr (!std::is_same<stateType, float>::value && WRITE_BF16_STATE) {
            RegTensor<stateType> sp0, sp1;
            Cast<stateType, float, FP32_TO_B16_ONE>(sp0, s1, maskFp32);
            Cast<stateType, float, FP32_TO_B16_ZERO>(sp0, s0, maskFp32);
            StoreAlign(stateIo + rowOffset0, sp0, maskB16);
            Cast<stateType, float, FP32_TO_B16_ONE>(sp1, s3, maskFp32);
            Cast<stateType, float, FP32_TO_B16_ZERO>(sp1, s2, maskFp32);
            StoreAlign(stateIo + rowOffset1, sp1, maskB16);
            Cast<stateType, float, FP32_TO_B16_ONE>(sp0, s5, maskFp32);
            Cast<stateType, float, FP32_TO_B16_ZERO>(sp0, s4, maskFp32);
            StoreAlign(stateIo + rowOffset2, sp0, maskB16);
            Cast<stateType, float, FP32_TO_B16_ONE>(sp1, s7, maskFp32);
            Cast<stateType, float, FP32_TO_B16_ZERO>(sp1, s6, maskFp32);
            StoreAlign(stateIo + rowOffset3, sp1, maskB16);
        }
        if constexpr (std::is_same<outType, float>::value) {
            StoreUnAlign(outputAddr, d0, outputStore, 1);
            StoreUnAlign(outputAddr, d1, outputStore, 1);
            StoreUnAlign(outputAddr, d2, outputStore, 1);
            StoreUnAlign(outputAddr, d3, outputStore, 1);
        } else {
            RegTensor<outType> out0, out1;
            Cast<outType, float, FP32_TO_B16_ZERO>(out0, d0, maskFirst);
            Cast<outType, float, FP32_TO_B16_ZERO>(out1, d1, maskFirst);
            StoreUnAlign(outputAddr, out0, outputStore, 1);
            StoreUnAlign(outputAddr, out1, outputStore, 1);
            Cast<outType, float, FP32_TO_B16_ZERO>(out0, d2, maskFirst);
            Cast<outType, float, FP32_TO_B16_ZERO>(out1, d3, maskFirst);
            StoreUnAlign(outputAddr, out0, outputStore, 1);
            StoreUnAlign(outputAddr, out1, outputStore, 1);
        }
    }
    StoreUnAlignPost(outputAddr, outputStore, 0);
}

template <typename inType, typename outType, typename stateType,
          typename gType, typename betaType,
          bool HAS_G, bool NORMALIZE_QK, bool RAW_GATE,
          bool BETA_SIGMOID, bool ALLOW_NEGATIVE,
          bool INITIAL_STATE, bool WRITE_FP32_STATE, bool WRITE_BF16_STATE>
__simd_vf__ inline void RecurrentGatedDeltaRuleVf(
    __ubuf__ float *stateOut, __ubuf__ float *stateIn,
    __ubuf__ stateType *stateIo,
    __ubuf__ inType *keyRaw, __ubuf__ inType *queryRaw, __ubuf__ inType *valueRaw,
    __ubuf__ gType *gRaw, __ubuf__ betaType *betaRaw,
    __ubuf__ outType *output, uint16_t vRows,
    float scale, float aLog, float dtBias)
{
    RegTensor<float> unusedNegExpA;
    RecurrentGatedDeltaRuleStepVf<inType, outType, stateType, gType, betaType,
                                  HAS_G, NORMALIZE_QK, RAW_GATE,
                                  BETA_SIGMOID, ALLOW_NEGATIVE,
                                  INITIAL_STATE, WRITE_FP32_STATE, WRITE_BF16_STATE,
                                  false, false>(
        stateOut, stateIn, stateIo,
        keyRaw, queryRaw, valueRaw, gRaw, betaRaw,
        output, vRows, scale, aLog, dtBias, unusedNegExpA);
}

// Single-body in-place multi-step VF for interior prefill runs: keeps the slim
// binary footprint while eliminating per-token VF launch, PipeBarrier<PIPE_V>,
// and repeated Exp(aLog) overhead across a 32-token tile.
template <typename inType, typename outType, typename stateType,
          typename gType, typename betaType,
          bool HAS_G, bool NORMALIZE_QK, bool RAW_GATE,
          bool BETA_SIGMOID, bool ALLOW_NEGATIVE>
__simd_vf__ inline void RecurrentGatedDeltaRuleMidRunVf(
    __ubuf__ float *stateBank,
    __ubuf__ inType *keyRaw, __ubuf__ inType *queryRaw, __ubuf__ inType *valueRaw,
    __ubuf__ gType *gRaw, __ubuf__ betaType *betaRaw,
    __ubuf__ outType *output, uint16_t tokenCount, uint16_t vRows,
    float scale, float aLog, float dtBias)
{
    constexpr uint32_t gStride = DATA_BLOCK_BYTES / sizeof(gType);
    constexpr uint32_t betaStride = DATA_BLOCK_BYTES / sizeof(betaType);
    RegTensor<float> negExpA;
    if constexpr (HAS_G && RAW_GATE) {
        MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
        Duplicate(negExpA, aLog, maskFp32);
        Exp(negExpA, negExpA, maskFp32);
        Muls(negExpA, negExpA, -1.0f, maskFp32);
    }
    #pragma unroll 1
    for (uint16_t step = 0; step < tokenCount; ++step) {
        const uint32_t qkOffset = static_cast<uint32_t>(step) * REQUIRED_DIM;
        const uint32_t voOffset = static_cast<uint32_t>(step) * vRows;
        RecurrentGatedDeltaRuleStepVf<inType, outType, stateType, gType, betaType,
                                      HAS_G, NORMALIZE_QK, RAW_GATE,
                                      BETA_SIGMOID, ALLOW_NEGATIVE,
                                      false, true, false, true, true>(
            stateBank, stateBank, nullptr,
            keyRaw + qkOffset, queryRaw + qkOffset, valueRaw + voOffset,
            gRaw + static_cast<uint32_t>(step) * gStride,
            betaRaw + static_cast<uint32_t>(step) * betaStride,
            output + voOffset, vRows,
            scale, aLog, dtBias, negExpA);
    }
}

constexpr uint8_t INPUT_MUTEX[INPUT_BUFFERS] = {3, 4};
constexpr uint8_t OUTPUT_MUTEX[INPUT_BUFFERS] = {5, 6};
constexpr uint8_t STATE_MUTEX[STATE_BANKS] = {7, 8, 9};
constexpr uint8_t STATE_IO_MUTEX[STATE_IO_BUFFERS] = {10, 11};
struct RGDRV2InitParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR g;
    GM_ADDR beta;
    GM_ADDR initState;
    GM_ADDR cuSeqlens;
    GM_ADDR ssmStateIndices;
    GM_ADDR aLog;
    GM_ADDR dtBias;
    GM_ADDR numAcceptedTokens;
    GM_ADDR attnOut;
    GM_ADDR finalState;
};

template <typename inType, typename outType, typename stateType, typename gType, typename betaType>
class RGDRV2 {
public:
    __aicore__ inline explicit RGDRV2(
        const RecurrentGatedDeltaRule::RecurrentGatedDeltaRuleTilingData *tilingData)
    {
        seqBatch_ = 0;
        seqStart_ = 0;
        seqEnd_ = 0;
        seqValid_ = false;
        cachedHead_ = static_cast<uint64_t>(-1);
        cachedALog_ = 0.0f;
        cachedDtBias_ = 0.0f;
        B_ = tilingData->b;
        T_ = tilingData->t;
        tokenTile_ = RecurrentGatedDeltaRule::SelectA6TokenTile(T_, B_);
        NK_ = tilingData->nk;
        NV_ = tilingData->nv;
        vStep_ = static_cast<uint16_t>(
            (tilingData->vStep == 32U || tilingData->vStep == 64U) ?
            tilingData->vStep : REQUIRED_DIM);
        const uint32_t vSlices = REQUIRED_DIM / vStep_;
        vSliceShift_ = vSlices == 4U ? 2U : (vSlices == 2U ? 1U : 0U);
        vSliceMask_ = vSlices - 1U;
        nvSlices_ = NV_ << vSliceShift_;
        qkGroupSize_ = NV_ / NK_;
        qkGroupShift_ = 0xFFU;
        if ((qkGroupSize_ & (qkGroupSize_ - 1U)) == 0U) {
            uint32_t shift = 0;
            uint32_t group = qkGroupSize_;
            while (group > 1U) {
                group >>= 1U;
                ++shift;
            }
            qkGroupShift_ = shift;
        }
        stateCapacity_ = tilingData->sBlockNum;
        ssmStateStride_ = tilingData->stateIndicesWidth;
        queryTokenStride_ = tilingData->queryStrides[0];
        queryHeadStride_ = tilingData->queryStrides[1];
        keyTokenStride_ = tilingData->keyStrides[0];
        keyHeadStride_ = tilingData->keyStrides[1];
        valueTokenStride_ = tilingData->valueStrides[0];
        valueHeadStride_ = tilingData->valueStrides[1];
        stateInStride0_ = tilingData->stateStrides[0];
        stateInStride1_ = tilingData->stateStrides[1];
        stateInStride2_ = tilingData->stateStrides[2];
        stateOutStride0_ = tilingData->stateStrides[0];
        stateOutStride1_ = tilingData->stateStrides[1];
        stateOutStride2_ = tilingData->stateStrides[2];
        scale_ = tilingData->scale;
        hasAcceptedTokens_ = tilingData->hasAcceptedTokens != 0;
        hasG_ = tilingData->hasGama != 0;
        hasDtBias_ = tilingData->hasDtBias != 0;
        useQkL2norm_ = tilingData->useQkL2NormInKernel != 0;
        useGateInKernel_ = tilingData->useGateInKernel != 0;
        useBetaSigmoid_ = tilingData->useBetaSigmoidInKernel != 0;
        allowNegEigval_ = tilingData->allowNegEigval != 0;
    }

    __aicore__ inline void Init(const RGDRV2InitParams &params)
    {
        blockIdx_ = GetBlockIdx();
        queryGm_.SetGlobalBuffer((__gm__ inType *)params.query);
        keyGm_.SetGlobalBuffer((__gm__ inType *)params.key);
        valueGm_.SetGlobalBuffer((__gm__ inType *)params.value);
        gGm_.SetGlobalBuffer((__gm__ gType *)params.g);
        betaGm_.SetGlobalBuffer((__gm__ betaType *)params.beta);
        initStateGm_.SetGlobalBuffer((__gm__ stateType *)params.initState);
        cuSeqlensInt32Gm_.SetGlobalBuffer((__gm__ int32_t *)params.cuSeqlens);
        stateIndicesInt32Gm_.SetGlobalBuffer((__gm__ int32_t *)params.ssmStateIndices);
        aLogGm_.SetGlobalBuffer((__gm__ float *)params.aLog);
        dtBiasGm_.SetGlobalBuffer((__gm__ float *)params.dtBias);
        acceptedInt32Gm_.SetGlobalBuffer((__gm__ int32_t *)params.numAcceptedTokens);
        attnOutGm_.SetGlobalBuffer((__gm__ outType *)params.attnOut);
        finalStateGm_.SetGlobalBuffer((__gm__ stateType *)params.finalState);
        queryAligned_ = (reinterpret_cast<uintptr_t>(params.query) & (DATA_BLOCK_BYTES - 1U)) == 0U;
        keyAligned_ = (reinterpret_cast<uintptr_t>(params.key) & (DATA_BLOCK_BYTES - 1U)) == 0U;
        valueAligned_ = (reinterpret_cast<uintptr_t>(params.value) & (DATA_BLOCK_BYTES - 1U)) == 0U;
        initStateAligned_ = (stateInStride2_ == REQUIRED_DIM) &&
                            ((reinterpret_cast<uintptr_t>(params.initState) & (DATA_BLOCK_BYTES - 1U)) == 0U);
        finalStateAligned_ = (stateOutStride2_ == REQUIRED_DIM) &&
                             ((reinterpret_cast<uintptr_t>(params.finalState) & (DATA_BLOCK_BYTES - 1U)) == 0U);
        attnOutAligned_ = (reinterpret_cast<uintptr_t>(params.attnOut) & (DATA_BLOCK_BYTES - 1U)) == 0U;
        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        if (useGateInKernel_) {
            DispatchQk<true, true>();
        } else if (hasG_) {
            DispatchQk<true, false>();
        } else {
            DispatchQk<false, false>();
        }
    }

private:
    struct TaskInfo {
        uint64_t batch;
        uint64_t head;
        uint64_t qkHead;
        uint64_t stateSlot;
        int64_t seq0;
        int64_t seq1;
        uint16_t vOffset;
    };

    __aicore__ inline void InitBuffers()
    {
        uint32_t offset = 0;
        constexpr uint32_t stateElements = REQUIRED_DIM * REQUIRED_DIM;
        constexpr uint32_t stateBytes = stateElements * sizeof(float);
        const uint32_t qkvElements = tokenTile_ * REQUIRED_DIM;
        const uint32_t scalarBytes = tokenTile_ * DATA_BLOCK_BYTES;
        const uint32_t outputElements = tokenTile_ * REQUIRED_DIM;
        for (uint32_t bank = 0; bank < STATE_BANKS; ++bank) {
            stateBanks_[bank] = LocalTensor<float>(TPosition::VECCALC, offset, stateElements);
            offset += stateBytes;
        }
        for (uint32_t buffer = 0; buffer < INPUT_BUFFERS; ++buffer) {
            qTile_[buffer] = LocalTensor<inType>(TPosition::VECCALC, offset, qkvElements);
            offset += qkvElements * sizeof(inType);
            kTile_[buffer] = LocalTensor<inType>(TPosition::VECCALC, offset, qkvElements);
            offset += qkvElements * sizeof(inType);
            vTile_[buffer] = LocalTensor<inType>(TPosition::VECCALC, offset, qkvElements);
            offset += qkvElements * sizeof(inType);
            gTile_[buffer] = LocalTensor<gType>(TPosition::VECCALC, offset,
                                               scalarBytes / sizeof(gType));
            offset += scalarBytes;
            betaTile_[buffer] = LocalTensor<betaType>(TPosition::VECCALC, offset,
                                                      scalarBytes / sizeof(betaType));
            offset += scalarBytes;
            attnTileOut_[buffer] = LocalTensor<outType>(TPosition::VECCALC, offset, outputElements);
            offset += outputElements * sizeof(outType);
        }
        if constexpr (!std::is_same<stateType, float>::value) {
            for (uint32_t buffer = 0; buffer < STATE_IO_BUFFERS; ++buffer) {
                stateIo_[buffer] = LocalTensor<stateType>(TPosition::VECCALC, offset, stateElements);
                offset += stateElements * sizeof(stateType);
            }
        }
    }

    template <bool HAS_G, bool RAW_GATE>
    __aicore__ inline void DispatchQk()
    {
        if (useQkL2norm_) {
            DispatchBeta<HAS_G, true, RAW_GATE>();
        } else {
            DispatchBeta<HAS_G, false, RAW_GATE>();
        }
    }

    template <bool HAS_G, bool NORMALIZE_QK, bool RAW_GATE>
    __aicore__ inline void DispatchBeta()
    {
        if (useBetaSigmoid_) {
            if (allowNegEigval_) {
                ProcessImpl<HAS_G, NORMALIZE_QK, RAW_GATE, true, true>();
            } else {
                ProcessImpl<HAS_G, NORMALIZE_QK, RAW_GATE, true, false>();
            }
        } else {
            ProcessImpl<HAS_G, NORMALIZE_QK, RAW_GATE, false, false>();
        }
    }

    template <bool HAS_G, bool NORMALIZE_QK, bool RAW_GATE,
              bool BETA_SIGMOID, bool ALLOW_NEGATIVE>
    __aicore__ inline void ProcessImpl()
    {
        const uint64_t taskNum = static_cast<uint64_t>(B_) * nvSlices_;
        const uint64_t taskStride = GetBlockNum();
        if (blockIdx_ >= taskNum) {
            return;
        }
        uint64_t taskIdx = blockIdx_;
        uint64_t curBatch = taskIdx / nvSlices_;
        uint32_t curHeadSlice = static_cast<uint32_t>(taskIdx - curBatch * nvSlices_);
        const uint64_t strideBatch = taskStride / nvSlices_;
        const uint32_t strideHeadSlice = static_cast<uint32_t>(taskStride - strideBatch * nvSlices_);

        TaskInfo task{};
        TaskInfo nextTask{};
        if (!PrepareNextTask(taskIdx, curBatch, curHeadSlice, taskNum, taskStride,
                             strideBatch, strideHeadSlice, task)) {
            return;
        }

        uint32_t initialBank = 0;
        uint32_t bufferPhase = 0;
        uint32_t stateIoPhase = 0;
        uint64_t prevSlot0 = INVALID_STATE_SLOT;
        uint64_t prevSlot1 = INVALID_STATE_SLOT;
        // Launch both initial-state and first-input MTE2 DMAs for task 0 before
        // scanning task 1 metadata so task 0 incurs zero scalar lookahead bubble.
        CopyInitialState(task, initialBank);
        CopyFirstInput<HAS_G>(task, bufferPhase);
        while (true) {
            const bool hasNextTask = PrepareNextTask(
                taskIdx, curBatch, curHeadSlice, taskNum, taskStride,
                strideBatch, strideHeadSlice, nextTask);
            uint32_t nextInitialBank = 0;
            if (task.seq1 - task.seq0 == 1) {
                ProcessSingleTokenHead<HAS_G, NORMALIZE_QK, RAW_GATE, BETA_SIGMOID, ALLOW_NEGATIVE>(
                    task, initialBank, nextTask, nextInitialBank, hasNextTask,
                    bufferPhase, stateIoPhase, prevSlot0, prevSlot1);
            } else {
                ProcessMultiTokenHead<HAS_G, NORMALIZE_QK, RAW_GATE, BETA_SIGMOID, ALLOW_NEGATIVE>(
                    task, initialBank, nextTask, nextInitialBank, hasNextTask,
                    bufferPhase, stateIoPhase, prevSlot0, prevSlot1);
            }
            if (!hasNextTask) {
                return;
            }
            task = nextTask;
            initialBank = nextInitialBank;
        }
    }

    __aicore__ inline bool PrepareNextTask(uint64_t &taskIdx, uint64_t &curBatch,
                                           uint32_t &curHeadSlice,
                                           uint64_t taskNum, uint64_t taskStride,
                                           uint64_t strideBatch, uint32_t strideHeadSlice,
                                           TaskInfo &task)
    {
        while (taskIdx < taskNum) {
            const uint64_t batch = curBatch;
            const uint32_t headSlice = curHeadSlice;
            taskIdx += taskStride;
            curBatch += strideBatch;
            curHeadSlice += strideHeadSlice;
            if (curHeadSlice >= nvSlices_) {
                curHeadSlice -= nvSlices_;
                ++curBatch;
            }
            UpdateSeq(batch);
            const int64_t seq0 = seqStart_;
            const int64_t seq1 = seqEnd_;
            if (seq0 < 0 || seq1 < seq0 || seq1 > static_cast<int64_t>(T_) ||
                (ssmStateStride_ > 0 && seq1 - seq0 > static_cast<int64_t>(ssmStateStride_))) {
                return false;
            }
            if (seq0 == seq1) {
                continue;
            }
            const uint64_t stateSlot = ResolveInitialStateSlot(batch, seq0,
                                                               static_cast<int32_t>(seq1 - seq0));
            if (stateSlot == INVALID_STATE_SLOT) {
                continue;
            }
            const uint32_t head = headSlice >> vSliceShift_;
            const uint16_t vOffset = static_cast<uint16_t>((headSlice & vSliceMask_) * vStep_);
            const uint64_t qkHead = qkGroupShift_ != 0xFFU ?
                static_cast<uint64_t>(head >> qkGroupShift_) :
                static_cast<uint64_t>(head / qkGroupSize_);
            task = {batch, static_cast<uint64_t>(head), qkHead, stateSlot, seq0, seq1, vOffset};
            return true;
        }
        return false;
    }

    __aicore__ inline void UpdateSeq(uint64_t batch)
    {
        if (seqValid_ && batch == seqBatch_) {
            return;
        }
        if (!seqValid_ || batch < seqBatch_) {
            seqBatch_ = 0;
            seqStart_ = static_cast<int64_t>(cuSeqlensInt32Gm_.GetValue(0));
            seqEnd_ = seqStart_ + static_cast<int64_t>(cuSeqlensInt32Gm_.GetValue(1));
            seqValid_ = true;
        }
        while (seqBatch_ < batch) {
            seqStart_ = seqEnd_;
            ++seqBatch_;
            seqEnd_ = seqStart_ + static_cast<int64_t>(cuSeqlensInt32Gm_.GetValue(seqBatch_ + 1));
        }
    }

    __aicore__ inline uint64_t StateMetadataOffset(uint64_t batch, int64_t seq0, int64_t token) const
    {
        return ssmStateStride_ == 0 ? static_cast<uint64_t>(token) :
               batch * ssmStateStride_ + static_cast<uint64_t>(token - seq0);
    }

    __aicore__ inline uint64_t LoadStateSlotAt(uint64_t metaOffset) const
    {
        const int64_t slot = static_cast<int64_t>(stateIndicesInt32Gm_.GetValue(metaOffset));
        return slot >= 0 && slot < static_cast<int64_t>(stateCapacity_) ?
               static_cast<uint64_t>(slot) : INVALID_STATE_SLOT;
    }

    __aicore__ inline uint64_t LoadStateSlot(uint64_t batch, int64_t seq0, int64_t token) const
    {
        return LoadStateSlotAt(StateMetadataOffset(batch, seq0, token));
    }

    __aicore__ inline uint64_t ResolveInitialStateSlot(uint64_t batch, int64_t seq0, int32_t seqLen) const
    {
        int64_t token = seq0;
        if (hasAcceptedTokens_) {
            const int64_t accepted = static_cast<int64_t>(acceptedInt32Gm_.GetValue(batch));
            const int64_t acceptedLimit = ssmStateStride_ > 0 ?
                static_cast<int64_t>(ssmStateStride_) : static_cast<int64_t>(seqLen);
            if (accepted <= 0 || accepted > acceptedLimit) {
                return INVALID_STATE_SLOT;
            }
            token += accepted - 1;
        }
        return LoadStateSlot(batch, seq0, token);
    }

    __aicore__ inline void CopyInitialState(const TaskInfo &task, uint32_t bank)
    {
        const uint64_t stateOffset = stateInStride0_ * task.stateSlot +
                                     stateInStride1_ * task.head +
                                     stateInStride2_ * task.vOffset;
        LocalTensor<stateType> stateInput = stateBanks_[bank].template ReinterpretCast<stateType>();
        Mutex::Lock<PIPE_MTE2>(STATE_MUTEX[bank]);
        if (initStateAligned_ && ((stateOffset * sizeof(stateType)) & (DATA_BLOCK_BYTES - 1U)) == 0U) {
            DataCopy(stateInput, initStateGm_[stateOffset],
                     static_cast<uint32_t>(vStep_) * REQUIRED_DIM);
        } else {
            const DataCopyExtParams params{
                vStep_, REQUIRED_DIM * sizeof(stateType),
                static_cast<uint32_t>((stateInStride2_ - REQUIRED_DIM) * sizeof(stateType)), 0, 0};
            const DataCopyPadExtParams<stateType> pad{false, 0, 0, static_cast<stateType>(0)};
            DataCopyPad(stateInput, initStateGm_[stateOffset], params, pad);
        }
        Mutex::Unlock<PIPE_MTE2>(STATE_MUTEX[bank]);
    }

    __aicore__ inline void CopyQkvRows(LocalTensor<inType> &dst, GlobalTensor<inType> &src,
                                       uint64_t baseOffset, uint64_t tokenStride,
                                       uint16_t cols, uint16_t rows)
    {
        DataCopyExtParams params{rows, static_cast<uint32_t>(cols * sizeof(inType)),
                                 static_cast<uint32_t>((tokenStride - cols) * sizeof(inType)),
                                 0, 0};
        DataCopyPadExtParams<inType> pad{false, 0, 0, static_cast<inType>(0)};
        DataCopyPad(dst, src[baseOffset], params, pad);
    }

    template <bool RAW_GATE>
    __aicore__ inline void LoadHeadGateScalars(uint64_t head, float &aLog, float &dtBias)
    {
        if constexpr (RAW_GATE) {
            if (head != cachedHead_) {
                cachedHead_ = head;
                cachedALog_ = aLogGm_.GetValue(head);
                cachedDtBias_ = hasDtBias_ ? dtBiasGm_.GetValue(head) : 0.0f;
            }
            aLog = cachedALog_;
            dtBias = cachedDtBias_;
        } else {
            aLog = 0.0f;
            dtBias = 0.0f;
        }
    }

    template <bool HAS_G>
    __aicore__ inline void CopySingleTokenInput(const TaskInfo &task, uint32_t buffer)
    {
        const uint64_t start = static_cast<uint64_t>(task.seq0);
        const uint64_t qOffset = start * queryTokenStride_ + task.qkHead * queryHeadStride_;
        const uint64_t kOffset = start * keyTokenStride_ + task.qkHead * keyHeadStride_;
        const uint64_t vGmOffset = start * valueTokenStride_ + task.head * valueHeadStride_ + task.vOffset;
        constexpr uint32_t qkBytes = REQUIRED_DIM * sizeof(inType);
        const uint32_t vBytes = static_cast<uint32_t>(vStep_) * sizeof(inType);
        const DataCopyExtParams qkParams{1, qkBytes, 0, 0, 0};
        const DataCopyExtParams vParams{1, vBytes, 0, 0, 0};
        const DataCopyPadExtParams<inType> qkvPad{false, 0, 0, static_cast<inType>(0)};
        Mutex::Lock<PIPE_MTE2>(INPUT_MUTEX[buffer]);
        if (queryAligned_ && ((qOffset * sizeof(inType)) & (DATA_BLOCK_BYTES - 1U)) == 0U) {
            DataCopy(qTile_[buffer], queryGm_[qOffset], REQUIRED_DIM);
        } else {
            DataCopyPad(qTile_[buffer], queryGm_[qOffset], qkParams, qkvPad);
        }
        if (keyAligned_ && ((kOffset * sizeof(inType)) & (DATA_BLOCK_BYTES - 1U)) == 0U) {
            DataCopy(kTile_[buffer], keyGm_[kOffset], REQUIRED_DIM);
        } else {
            DataCopyPad(kTile_[buffer], keyGm_[kOffset], qkParams, qkvPad);
        }
        if (valueAligned_ &&
            ((vGmOffset * sizeof(inType)) & (DATA_BLOCK_BYTES - 1U)) == 0U &&
            (vBytes & (DATA_BLOCK_BYTES - 1U)) == 0U) {
            DataCopy(vTile_[buffer], valueGm_[vGmOffset], vStep_);
        } else {
            DataCopyPad(vTile_[buffer], valueGm_[vGmOffset], vParams, qkvPad);
        }
        const uint64_t scalarOffset = start * NV_ + task.head;
        if constexpr (HAS_G) {
            constexpr uint32_t scalarRow = DATA_BLOCK_BYTES / sizeof(gType);
            const DataCopyExtParams gParams{1, static_cast<uint32_t>(sizeof(gType)), 0, 0, 0};
            const DataCopyPadExtParams<gType> gPad{
                false, 0, static_cast<uint8_t>(scalarRow - 1), static_cast<gType>(0)};
            DataCopyPad(gTile_[buffer], gGm_[scalarOffset], gParams, gPad);
        }
        constexpr uint32_t betaRow = DATA_BLOCK_BYTES / sizeof(betaType);
        const DataCopyExtParams betaParams{1, static_cast<uint32_t>(sizeof(betaType)), 0, 0, 0};
        const DataCopyPadExtParams<betaType> betaPad{
            false, 0, static_cast<uint8_t>(betaRow - 1), static_cast<betaType>(0)};
        DataCopyPad(betaTile_[buffer], betaGm_[scalarOffset], betaParams, betaPad);
        Mutex::Unlock<PIPE_MTE2>(INPUT_MUTEX[buffer]);
    }

    template <bool HAS_G>
    __aicore__ inline void CopyInputTile(uint32_t buffer, int64_t start, int64_t end,
                                         uint64_t qkHead, uint64_t valueHead, uint16_t vOffset)
    {
        const uint16_t rows = static_cast<uint16_t>(end - start);
        const uint64_t qOffset = static_cast<uint64_t>(start) * queryTokenStride_ +
                                 qkHead * queryHeadStride_;
        const uint64_t kOffset = static_cast<uint64_t>(start) * keyTokenStride_ +
                                 qkHead * keyHeadStride_;
        const uint64_t vGmOffset = static_cast<uint64_t>(start) * valueTokenStride_ +
                                   valueHead * valueHeadStride_ + vOffset;
        Mutex::Lock<PIPE_MTE2>(INPUT_MUTEX[buffer]);
        CopyQkvRows(qTile_[buffer], queryGm_, qOffset, queryTokenStride_, REQUIRED_DIM, rows);
        CopyQkvRows(kTile_[buffer], keyGm_, kOffset, keyTokenStride_, REQUIRED_DIM, rows);
        CopyQkvRows(vTile_[buffer], valueGm_, vGmOffset, valueTokenStride_, vStep_, rows);

        const uint64_t scalarOffset = static_cast<uint64_t>(start) * NV_ + valueHead;
        if constexpr (HAS_G) {
            constexpr uint32_t scalarRow = DATA_BLOCK_BYTES / sizeof(gType);
            DataCopyExtParams params{rows, static_cast<uint32_t>(sizeof(gType)),
                                     static_cast<uint32_t>((NV_ - 1) * sizeof(gType)), 0, 0};
            DataCopyPadExtParams<gType> pad{false, 0, static_cast<uint8_t>(scalarRow - 1),
                                           static_cast<gType>(0)};
            DataCopyPad(gTile_[buffer], gGm_[scalarOffset], params, pad);
        }
        constexpr uint32_t betaRow = DATA_BLOCK_BYTES / sizeof(betaType);
        DataCopyExtParams betaParams{rows, static_cast<uint32_t>(sizeof(betaType)),
                                     static_cast<uint32_t>((NV_ - 1) * sizeof(betaType)), 0, 0};
        DataCopyPadExtParams<betaType> betaPad{false, 0, static_cast<uint8_t>(betaRow - 1),
                                              static_cast<betaType>(0)};
        DataCopyPad(betaTile_[buffer], betaGm_[scalarOffset], betaParams, betaPad);
        Mutex::Unlock<PIPE_MTE2>(INPUT_MUTEX[buffer]);
    }

    template <bool HAS_G>
    __aicore__ inline void CopyFirstInput(const TaskInfo &task, uint32_t buffer)
    {
        if (task.seq1 - task.seq0 == 1) {
            CopySingleTokenInput<HAS_G>(task, buffer);
        } else {
            const int64_t tileSpan = static_cast<int64_t>(tokenTile_);
            const int64_t end = task.seq0 + tileSpan < task.seq1 ?
                                task.seq0 + tileSpan : task.seq1;
            CopyInputTile<HAS_G>(buffer, task.seq0, end, task.qkHead, task.head, task.vOffset);
        }
    }

    template <bool HAS_G, bool NORMALIZE_QK, bool RAW_GATE,
              bool BETA_SIGMOID, bool ALLOW_NEGATIVE,
              bool INITIAL_STATE, bool WRITE_FP32_STATE, bool WRITE_BF16_STATE>
    __aicore__ inline void ComputeOne(uint32_t inputBuffer, uint32_t outputBuffer,
                                      uint16_t token, uint32_t srcBank, uint32_t dstBank,
                                      uint32_t stateIoBuffer,
                                      float aLog, float dtBias)
    {
        constexpr uint32_t gStride = DATA_BLOCK_BYTES / sizeof(gType);
        constexpr uint32_t betaStride = DATA_BLOCK_BYTES / sizeof(betaType);
        __ubuf__ stateType *stateIoAddr;
        if constexpr (std::is_same<stateType, float>::value) {
            stateIoAddr = (__ubuf__ stateType *)stateBanks_[dstBank].GetPhyAddr();
        } else {
            stateIoAddr = (__ubuf__ stateType *)stateIo_[stateIoBuffer].GetPhyAddr();
        }
        RecurrentGatedDeltaRuleVf<inType, outType, stateType, gType, betaType,
                                  HAS_G, NORMALIZE_QK, RAW_GATE,
                                  BETA_SIGMOID, ALLOW_NEGATIVE,
                                  INITIAL_STATE, WRITE_FP32_STATE, WRITE_BF16_STATE>(
            (__ubuf__ float *)stateBanks_[dstBank].GetPhyAddr(),
            (__ubuf__ float *)stateBanks_[srcBank].GetPhyAddr(),
            stateIoAddr,
            (__ubuf__ inType *)kTile_[inputBuffer][token * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ inType *)qTile_[inputBuffer][token * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ inType *)vTile_[inputBuffer][static_cast<uint32_t>(token) * vStep_].GetPhyAddr(),
            (__ubuf__ gType *)gTile_[inputBuffer][token * gStride].GetPhyAddr(),
            (__ubuf__ betaType *)betaTile_[inputBuffer][token * betaStride].GetPhyAddr(),
            (__ubuf__ outType *)attnTileOut_[outputBuffer][static_cast<uint32_t>(token) * vStep_].GetPhyAddr(),
            vStep_, scale_, aLog, dtBias);
    }

    template <bool HAS_G, bool NORMALIZE_QK, bool RAW_GATE,
              bool BETA_SIGMOID, bool ALLOW_NEGATIVE>
    __aicore__ inline void ComputeMidRun(uint32_t inputBuffer, uint32_t outputBuffer,
                                         uint16_t startToken, uint16_t tokenCount,
                                         uint32_t bank, float aLog, float dtBias)
    {
        constexpr uint32_t gStride = DATA_BLOCK_BYTES / sizeof(gType);
        constexpr uint32_t betaStride = DATA_BLOCK_BYTES / sizeof(betaType);
        RecurrentGatedDeltaRuleMidRunVf<inType, outType, stateType, gType, betaType,
                                        HAS_G, NORMALIZE_QK, RAW_GATE,
                                        BETA_SIGMOID, ALLOW_NEGATIVE>(
            (__ubuf__ float *)stateBanks_[bank].GetPhyAddr(),
            (__ubuf__ inType *)kTile_[inputBuffer][static_cast<uint32_t>(startToken) * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ inType *)qTile_[inputBuffer][static_cast<uint32_t>(startToken) * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ inType *)vTile_[inputBuffer][static_cast<uint32_t>(startToken) * vStep_].GetPhyAddr(),
            (__ubuf__ gType *)gTile_[inputBuffer][static_cast<uint32_t>(startToken) * gStride].GetPhyAddr(),
            (__ubuf__ betaType *)betaTile_[inputBuffer][static_cast<uint32_t>(startToken) * betaStride].GetPhyAddr(),
            (__ubuf__ outType *)attnTileOut_[outputBuffer][static_cast<uint32_t>(startToken) * vStep_].GetPhyAddr(),
            tokenCount, vStep_, scale_, aLog, dtBias);
    }

    __aicore__ inline void CopyStateOut(uint32_t bank, uint32_t stateIoBuffer,
                                        uint64_t stateSlot, uint64_t head, uint16_t vOffset)
    {
        const uint64_t offset = stateOutStride0_ * stateSlot +
                                stateOutStride1_ * head +
                                stateOutStride2_ * vOffset;
        if (finalStateAligned_ && ((offset * sizeof(stateType)) & (DATA_BLOCK_BYTES - 1U)) == 0U) {
            const uint32_t count = static_cast<uint32_t>(vStep_) * REQUIRED_DIM;
            if constexpr (std::is_same<stateType, float>::value) {
                DataCopy(finalStateGm_[offset], stateBanks_[bank], count);
            } else {
                DataCopy(finalStateGm_[offset], stateIo_[stateIoBuffer], count);
            }
            return;
        }
        const DataCopyExtParams params{
            vStep_, REQUIRED_DIM * sizeof(stateType), 0,
            static_cast<uint32_t>((stateOutStride2_ - REQUIRED_DIM) * sizeof(stateType)), 0};
        if constexpr (std::is_same<stateType, float>::value) {
            DataCopyPad(finalStateGm_[offset], stateBanks_[bank], params);
        } else {
            DataCopyPad(finalStateGm_[offset], stateIo_[stateIoBuffer], params);
        }
    }

    __aicore__ inline void CopySingleTokenAttnOut(uint32_t buffer, int64_t seq0,
                                                  uint64_t head, uint16_t vOffset)
    {
        const uint64_t offset = (static_cast<uint64_t>(seq0) * NV_ + head) * REQUIRED_DIM + vOffset;
        const uint32_t outBytes = static_cast<uint32_t>(vStep_) * sizeof(outType);
        if (attnOutAligned_ &&
            ((offset * sizeof(outType)) & (DATA_BLOCK_BYTES - 1U)) == 0U &&
            (outBytes & (DATA_BLOCK_BYTES - 1U)) == 0U) {
            DataCopy(attnOutGm_[offset], attnTileOut_[buffer], vStep_);
        } else {
            const DataCopyExtParams params{1, outBytes, 0, 0, 0};
            DataCopyPad(attnOutGm_[offset], attnTileOut_[buffer], params);
        }
    }

    __aicore__ inline void CopyAttnOut(uint32_t buffer, int64_t start, uint16_t rows,
                                       uint64_t head, uint16_t vOffset)
    {
        const uint64_t offset = (static_cast<uint64_t>(start) * NV_ + head) * REQUIRED_DIM + vOffset;
        DataCopyExtParams params{
            rows, static_cast<uint32_t>(vStep_ * sizeof(outType)), 0,
            static_cast<uint64_t>(rows) == 1ULL ? 0U :
            static_cast<uint32_t>((static_cast<uint64_t>(NV_) * REQUIRED_DIM - vStep_) * sizeof(outType)), 0};
        DataCopyPad(attnOutGm_[offset], attnTileOut_[buffer], params);
    }

    // Dedicated single-token decode fast path: bypasses 32-token tile loops,
    // checkpoint run pre-scanning, and secondary state-bank locking, while
    // launching PIPE_V compute ahead of next-task MTE2 prefetch to avoid
    // task-0 startup bubbles.
    template <bool HAS_G, bool NORMALIZE_QK, bool RAW_GATE,
              bool BETA_SIGMOID, bool ALLOW_NEGATIVE>
    __aicore__ inline void ProcessSingleTokenHead(
        const TaskInfo &task, uint32_t bank,
        const TaskInfo &nextTask, uint32_t &nextInitialBank,
        bool hasNextTask, uint32_t &bufferPhase,
        uint32_t &stateIoPhase, uint64_t &prevSlot0, uint64_t &prevSlot1)
    {
        const uint32_t buf = bufferPhase;
        bufferPhase = buf ^ 1U;
        float aLog = 0.0f;
        float dtBias = 0.0f;
        LoadHeadGateScalars<RAW_GATE>(task.head, aLog, dtBias);
        const uint64_t outputSlot = hasAcceptedTokens_ ?
            LoadStateSlot(task.batch, task.seq0, task.seq0) : task.stateSlot;
        const bool storeCheckpoint = (outputSlot != INVALID_STATE_SLOT);
        const uint32_t stateIoBuffer = stateIoPhase;

        Mutex::Lock<PIPE_V>(INPUT_MUTEX[buf]);
        Mutex::Lock<PIPE_V>(OUTPUT_MUTEX[buf]);
        Mutex::Lock<PIPE_V>(STATE_MUTEX[bank]);
        if constexpr (std::is_same<stateType, float>::value) {
            ComputeOne<HAS_G, NORMALIZE_QK, RAW_GATE,
                       BETA_SIGMOID, ALLOW_NEGATIVE,
                       false, true, false>(
                buf, buf, 0, bank, bank, stateIoBuffer, aLog, dtBias);
        } else {
            if (storeCheckpoint) {
                Mutex::Lock<PIPE_V>(STATE_IO_MUTEX[stateIoBuffer]);
                ComputeOne<HAS_G, NORMALIZE_QK, RAW_GATE,
                           BETA_SIGMOID, ALLOW_NEGATIVE,
                           true, false, true>(
                    buf, buf, 0, bank, bank, stateIoBuffer, aLog, dtBias);
                Mutex::Unlock<PIPE_V>(STATE_IO_MUTEX[stateIoBuffer]);
            } else {
                ComputeOne<HAS_G, NORMALIZE_QK, RAW_GATE,
                           BETA_SIGMOID, ALLOW_NEGATIVE,
                           true, false, false>(
                    buf, buf, 0, bank, bank, stateIoBuffer, aLog, dtBias);
            }
        }
        Mutex::Unlock<PIPE_V>(STATE_MUTEX[bank]);
        Mutex::Unlock<PIPE_V>(INPUT_MUTEX[buf]);
        Mutex::Unlock<PIPE_V>(OUTPUT_MUTEX[buf]);

        // Overlap next-task MTE2 initial-state + single-token input DMA with
        // the ~2500-cycle VF execution just queued onto PIPE_V.
        if (hasNextTask) {
            nextInitialBank = (bank + 1U) % STATE_BANKS;
            CopyInitialState(nextTask, nextInitialBank);
            CopyFirstInput<HAS_G>(nextTask, bufferPhase);
        }

        if constexpr (!std::is_same<stateType, float>::value) {
            (void)prevSlot0;
            (void)prevSlot1;
            if (storeCheckpoint) {
                Mutex::Lock<PIPE_MTE3>(STATE_IO_MUTEX[stateIoBuffer]);
                CopyStateOut(bank, stateIoBuffer, outputSlot, task.head, task.vOffset);
                Mutex::Unlock<PIPE_MTE3>(STATE_IO_MUTEX[stateIoBuffer]);
                stateIoPhase ^= 1U;
            }
        } else {
            if (storeCheckpoint) {
                if (outputSlot == prevSlot0 || outputSlot == prevSlot1) {
                    PipeBarrier<PIPE_MTE3>();
                    prevSlot1 = INVALID_STATE_SLOT;
                } else {
                    prevSlot1 = prevSlot0;
                }
                prevSlot0 = outputSlot;
                Mutex::Lock<PIPE_MTE3>(STATE_MUTEX[bank]);
                CopyStateOut(bank, stateIoBuffer, outputSlot, task.head, task.vOffset);
                Mutex::Unlock<PIPE_MTE3>(STATE_MUTEX[bank]);
            } else {
                prevSlot1 = prevSlot0;
                prevSlot0 = INVALID_STATE_SLOT;
            }
        }

        Mutex::Lock<PIPE_MTE3>(OUTPUT_MUTEX[buf]);
        CopySingleTokenAttnOut(buf, task.seq0, task.head, task.vOffset);
        Mutex::Unlock<PIPE_MTE3>(OUTPUT_MUTEX[buf]);
    }

    template <bool HAS_G, bool NORMALIZE_QK, bool RAW_GATE,
              bool BETA_SIGMOID, bool ALLOW_NEGATIVE>
    __aicore__ inline void ProcessMultiTokenHead(
        const TaskInfo &task, uint32_t initialBank,
        const TaskInfo &nextTask, uint32_t &nextInitialBank,
        bool hasNextTask, uint32_t &bufferPhase,
        uint32_t &stateIoPhase, uint64_t &prevSlot0, uint64_t &prevSlot1)
    {
        float aLog = 0.0f;
        float dtBias = 0.0f;
        LoadHeadGateScalars<RAW_GATE>(task.head, aLog, dtBias);
        const uint64_t baseMetaOffset = StateMetadataOffset(task.batch, task.seq0, task.seq0);
        const int64_t tileSpan = static_cast<int64_t>(tokenTile_);
        uint32_t currentBank = initialBank;
        uint32_t tileIndex = 0;
        uint64_t curSlot = hasAcceptedTokens_ ?
            LoadStateSlotAt(baseMetaOffset) : task.stateSlot;
        for (int64_t start = task.seq0; start < task.seq1; start += tileSpan, ++tileIndex) {
            const int64_t end = start + tileSpan < task.seq1 ? start + tileSpan : task.seq1;
            const uint16_t rows = static_cast<uint16_t>(end - start);
            const uint32_t inputBuffer = (bufferPhase + tileIndex) & 1U;
            const uint32_t outputBuffer = inputBuffer;
            Mutex::Lock<PIPE_V>(INPUT_MUTEX[inputBuffer]);
            Mutex::Lock<PIPE_V>(OUTPUT_MUTEX[outputBuffer]);
            if (end < task.seq1) {
                const int64_t nextEnd = end + tileSpan < task.seq1 ?
                                        end + tileSpan : task.seq1;
                CopyInputTile<HAS_G>(inputBuffer ^ 1U, end, nextEnd,
                                     task.qkHead, task.head, task.vOffset);
            } else if (hasNextTask) {
                CopyFirstInput<HAS_G>(nextTask, inputBuffer ^ 1U);
            }

            uint16_t runStart = 0;
            while (runStart < rows) {
                uint16_t runEnd = runStart;
                uint64_t outputSlot = INVALID_STATE_SLOT;
                bool storeCheckpoint = false;
                bool isLastToken = false;
                while (true) {
                    const int64_t seqIndex = start + runEnd;
                    outputSlot = curSlot;
                    isLastToken = (seqIndex + 1) == task.seq1;
                    const uint64_t nextSlot = isLastToken ? INVALID_STATE_SLOT :
                        LoadStateSlotAt(baseMetaOffset + static_cast<uint64_t>((seqIndex + 1) - task.seq0));
                    curSlot = nextSlot;
                    storeCheckpoint = (outputSlot != INVALID_STATE_SLOT) &&
                                      (isLastToken || (nextSlot != outputSlot));
                    if (storeCheckpoint || (runEnd + 1U) == rows) {
                        break;
                    }
                    ++runEnd;
                }

                const uint32_t stateIoBuffer = stateIoPhase;
                uint32_t liveBank = currentBank;

                if constexpr (std::is_same<stateType, float>::value) {
                    Mutex::Lock<PIPE_V>(STATE_MUTEX[liveBank]);
                    ComputeMidRun<HAS_G, NORMALIZE_QK, RAW_GATE, BETA_SIGMOID, ALLOW_NEGATIVE>(
                        inputBuffer, outputBuffer, runStart,
                        static_cast<uint16_t>(runEnd - runStart + 1U),
                        liveBank, aLog, dtBias);
                    Mutex::Unlock<PIPE_V>(STATE_MUTEX[liveBank]);
                } else {
                    const bool isInitialRun = (tileIndex == 0U && runStart == 0U);
                    const uint32_t srcBank = currentBank;
                    liveBank = isInitialRun ? ((currentBank + 1U) % STATE_BANKS) : currentBank;
                    Mutex::Lock<PIPE_V>(STATE_MUTEX[srcBank]);
                    if (isInitialRun) {
                        Mutex::Lock<PIPE_V>(STATE_MUTEX[liveBank]);
                    }
                    if (storeCheckpoint) {
                        Mutex::Lock<PIPE_V>(STATE_IO_MUTEX[stateIoBuffer]);
                    }

                    uint16_t nextToken = runStart;
                    bool prevEmitted = false;
                    if (isInitialRun) {
                        if (runStart == runEnd) {
                            if (storeCheckpoint) {
                                ComputeOne<HAS_G, NORMALIZE_QK, RAW_GATE,
                                           BETA_SIGMOID, ALLOW_NEGATIVE,
                                           true, true, true>(
                                    inputBuffer, outputBuffer, 0, srcBank, liveBank,
                                    stateIoBuffer, aLog, dtBias);
                            } else {
                                ComputeOne<HAS_G, NORMALIZE_QK, RAW_GATE,
                                           BETA_SIGMOID, ALLOW_NEGATIVE,
                                           true, true, false>(
                                    inputBuffer, outputBuffer, 0, srcBank, liveBank,
                                    stateIoBuffer, aLog, dtBias);
                            }
                            nextToken = static_cast<uint16_t>(runEnd + 1U);
                        } else {
                            ComputeOne<HAS_G, NORMALIZE_QK, RAW_GATE,
                                       BETA_SIGMOID, ALLOW_NEGATIVE,
                                       true, true, false>(
                                inputBuffer, outputBuffer, 0, srcBank, liveBank,
                                stateIoBuffer, aLog, dtBias);
                            nextToken = 1U;
                            prevEmitted = true;
                        }
                    }

                    if (nextToken <= runEnd) {
                        const uint16_t midCount = static_cast<uint16_t>(
                            (storeCheckpoint ? runEnd : static_cast<uint16_t>(runEnd + 1U)) - nextToken);
                        if (midCount > 0U) {
                            if (prevEmitted) {
                                PipeBarrier<PIPE_V>();
                            }
                            ComputeMidRun<HAS_G, NORMALIZE_QK, RAW_GATE, BETA_SIGMOID, ALLOW_NEGATIVE>(
                                inputBuffer, outputBuffer, nextToken, midCount,
                                liveBank, aLog, dtBias);
                            prevEmitted = true;
                        }
                        if (storeCheckpoint) {
                            if (prevEmitted) {
                                PipeBarrier<PIPE_V>();
                            }
                            if (isLastToken) {
                                ComputeOne<HAS_G, NORMALIZE_QK, RAW_GATE,
                                           BETA_SIGMOID, ALLOW_NEGATIVE,
                                           false, false, true>(
                                    inputBuffer, outputBuffer, runEnd, liveBank, liveBank,
                                    stateIoBuffer, aLog, dtBias);
                            } else {
                                ComputeOne<HAS_G, NORMALIZE_QK, RAW_GATE,
                                           BETA_SIGMOID, ALLOW_NEGATIVE,
                                           false, true, true>(
                                    inputBuffer, outputBuffer, runEnd, liveBank, liveBank,
                                    stateIoBuffer, aLog, dtBias);
                            }
                        }
                    }

                    if (storeCheckpoint) {
                        Mutex::Unlock<PIPE_V>(STATE_IO_MUTEX[stateIoBuffer]);
                    }
                    if (isInitialRun) {
                        Mutex::Unlock<PIPE_V>(STATE_MUTEX[liveBank]);
                    }
                    Mutex::Unlock<PIPE_V>(STATE_MUTEX[srcBank]);
                }

                if (hasNextTask && isLastToken) {
                    nextInitialBank = (liveBank + 1U) % STATE_BANKS;
                    CopyInitialState(nextTask, nextInitialBank);
                }
                if constexpr (!std::is_same<stateType, float>::value) {
                    (void)prevSlot0;
                    (void)prevSlot1;
                    if (storeCheckpoint) {
                        Mutex::Lock<PIPE_MTE3>(STATE_IO_MUTEX[stateIoBuffer]);
                        CopyStateOut(liveBank, stateIoBuffer, outputSlot, task.head, task.vOffset);
                        Mutex::Unlock<PIPE_MTE3>(STATE_IO_MUTEX[stateIoBuffer]);
                        stateIoPhase ^= 1U;
                    }
                } else {
                    if (storeCheckpoint) {
                        if (outputSlot == prevSlot0 || outputSlot == prevSlot1) {
                            PipeBarrier<PIPE_MTE3>();
                            prevSlot1 = INVALID_STATE_SLOT;
                        } else {
                            prevSlot1 = prevSlot0;
                        }
                        prevSlot0 = outputSlot;
                        Mutex::Lock<PIPE_MTE3>(STATE_MUTEX[liveBank]);
                        CopyStateOut(liveBank, stateIoBuffer, outputSlot, task.head, task.vOffset);
                        Mutex::Unlock<PIPE_MTE3>(STATE_MUTEX[liveBank]);
                    } else {
                        prevSlot1 = prevSlot0;
                        prevSlot0 = INVALID_STATE_SLOT;
                    }
                }
                currentBank = liveBank;
                runStart = static_cast<uint16_t>(runEnd + 1U);
            }

            Mutex::Unlock<PIPE_V>(INPUT_MUTEX[inputBuffer]);
            Mutex::Unlock<PIPE_V>(OUTPUT_MUTEX[outputBuffer]);
            Mutex::Lock<PIPE_MTE3>(OUTPUT_MUTEX[outputBuffer]);
            CopyAttnOut(outputBuffer, start, rows, task.head, task.vOffset);
            Mutex::Unlock<PIPE_MTE3>(OUTPUT_MUTEX[outputBuffer]);
        }
        bufferPhase = (bufferPhase + tileIndex) & 1U;
    }

private:
    GlobalTensor<inType> queryGm_;
    GlobalTensor<inType> keyGm_;
    GlobalTensor<inType> valueGm_;
    GlobalTensor<gType> gGm_;
    GlobalTensor<betaType> betaGm_;
    GlobalTensor<stateType> initStateGm_;
    GlobalTensor<int32_t> cuSeqlensInt32Gm_;
    GlobalTensor<int32_t> stateIndicesInt32Gm_;
    GlobalTensor<int32_t> acceptedInt32Gm_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<float> dtBiasGm_;
    GlobalTensor<outType> attnOutGm_;
    GlobalTensor<stateType> finalStateGm_;

    LocalTensor<float> stateBanks_[STATE_BANKS];
    LocalTensor<stateType> stateIo_[STATE_IO_BUFFERS];
    LocalTensor<inType> qTile_[INPUT_BUFFERS];
    LocalTensor<inType> kTile_[INPUT_BUFFERS];
    LocalTensor<inType> vTile_[INPUT_BUFFERS];
    LocalTensor<gType> gTile_[INPUT_BUFFERS];
    LocalTensor<betaType> betaTile_[INPUT_BUFFERS];
    LocalTensor<outType> attnTileOut_[INPUT_BUFFERS];

    uint32_t B_;
    uint32_t T_;
    uint32_t tokenTile_;
    uint64_t seqBatch_;
    int64_t seqStart_;
    int64_t seqEnd_;
    bool seqValid_;
    uint32_t NK_;
    uint32_t NV_;
    uint32_t nvSlices_;
    uint32_t vSliceShift_;
    uint32_t vSliceMask_;
    uint16_t vStep_;
    uint32_t qkGroupSize_;
    uint32_t qkGroupShift_;
    uint32_t stateCapacity_;
    uint32_t ssmStateStride_;
    uint64_t queryTokenStride_;
    uint64_t queryHeadStride_;
    uint64_t keyTokenStride_;
    uint64_t keyHeadStride_;
    uint64_t valueTokenStride_;
    uint64_t valueHeadStride_;
    uint64_t stateInStride0_;
    uint64_t stateInStride1_;
    uint64_t stateInStride2_;
    uint64_t stateOutStride0_;
    uint64_t stateOutStride1_;
    uint64_t stateOutStride2_;
    uint64_t cachedHead_;
    float cachedALog_;
    float cachedDtBias_;
    bool hasAcceptedTokens_;
    bool hasG_;
    bool hasDtBias_;
    bool useQkL2norm_;
    bool useGateInKernel_;
    bool useBetaSigmoid_;
    bool allowNegEigval_;
    bool queryAligned_;
    bool keyAligned_;
    bool valueAligned_;
    bool initStateAligned_;
    bool finalStateAligned_;
    bool attnOutAligned_;
    float scale_;
    uint64_t blockIdx_;
};

} // namespace RecurrentGatedDeltaRuleV2

#endif // RECURRENT_GATED_DELTA_RULE_ARCH92_H
