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
constexpr uint32_t FP32_STATE_BANKS = 4;
constexpr uint32_t BF16_STATE_BANKS = 3;
constexpr uint32_t MAX_STATE_BANKS = 4;
constexpr uint32_t STATE_IO_BUFFERS = 2;
constexpr int64_t K_FIRST_MIN_TOKENS = 8;
constexpr uint32_t VF_SCRATCH_VECTORS = 4;
constexpr uint32_t DATA_BLOCK_BYTES = 32;
constexpr uint16_t FP32_PER_REG = VECTOR_REG_WIDTH / sizeof(float);
constexpr uint16_t REQUIRED_DIM = 2 * FP32_PER_REG;
constexpr uint32_t TRANSPOSE_BLOCK = 16;
constexpr uint64_t INVALID_STATE_SLOT = static_cast<uint64_t>(-1);

template <typename stateType>
constexpr uint32_t A6StateBanks()
{
    return std::is_same<stateType, float>::value ? FP32_STATE_BANKS : BF16_STATE_BANKS;
}

template <typename stateType>
constexpr uint32_t MaxA6UbBytes()
{
    constexpr uint32_t stateElements = REQUIRED_DIM * REQUIRED_DIM;
    constexpr uint32_t qkvElements = MAX_TOKEN_TILE * REQUIRED_DIM;
    constexpr uint32_t scalarBytes = MAX_TOKEN_TILE * DATA_BLOCK_BYTES;
    constexpr uint32_t ioBytes = std::is_same<stateType, float>::value ?
        0U : (STATE_IO_BUFFERS * stateElements * static_cast<uint32_t>(sizeof(stateType)));
    return A6StateBanks<stateType>() * stateElements * static_cast<uint32_t>(sizeof(float)) +
           INPUT_BUFFERS * (4U * qkvElements * static_cast<uint32_t>(sizeof(bfloat16_t)) +
                            2U * scalarBytes) +
           ioBytes + VF_SCRATCH_VECTORS * REQUIRED_DIM * static_cast<uint32_t>(sizeof(float));
}

constexpr uint32_t A6_UB_LIMIT_BYTES = 384U * 1024U;
constexpr uint32_t A6_UB_GUARD_BYTES = 4U * 1024U;
static_assert(MaxA6UbBytes<float>() + A6_UB_GUARD_BYTES <= A6_UB_LIMIT_BYTES,
              "A6 FP32 State UB exceeds the 384 KiB vector UB budget");
static_assert(MaxA6UbBytes<bfloat16_t>() + A6_UB_GUARD_BYTES <= A6_UB_LIMIT_BYTES,
              "A6 BF16 State UB exceeds the 384 KiB vector UB budget");

enum A6VfFlags : uint32_t {
    RGDR_VF_NORM = 1U << 0,
    RGDR_VF_RAW_GATE = 1U << 1,
    RGDR_VF_BETA_SIGMOID = 1U << 2,
    RGDR_VF_ALLOW_NEGATIVE = 1U << 3,
};

constexpr CastTrait FP32_TO_B16_ZERO = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::MERGING, RoundMode::CAST_RINT};
constexpr CastTrait FP32_TO_B16_ONE = {
    RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait FP32_TO_B16_WORD = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait B16_TO_FP32_ZERO = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait B16_TO_FP32_ONE = {
    RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};

template <typename T>
__simd_callee__ inline void LoadContiguous(RegTensor<float> &values, __ubuf__ T *source, MaskReg &mask)
{
    if constexpr (std::is_same<T, float>::value) {
        LoadAlign(values, source);
    } else {
        RegTensor<T> packed;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(packed, source);
        Cast<float, T, B16_TO_FP32_ZERO>(values, packed, mask);
    }
}

template <typename T>
__simd_callee__ inline void StoreContiguous(__ubuf__ T *target, RegTensor<float> &values, MaskReg &mask)
{
    if constexpr (std::is_same<T, float>::value) {
        StoreAlign(target, values, mask);
    } else {
        RegTensor<T> packed;
        Cast<T, float, FP32_TO_B16_WORD>(packed, values, mask);
        StoreAlign<T, StoreDist::DIST_PACK_B32>(target, packed, mask);
    }
}

template <typename stateType>
__simd_vf__ inline void CastB16BankToFp32Vf(__ubuf__ float *dst, __ubuf__ stateType *src)
{
    MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
    constexpr uint32_t stateElements = REQUIRED_DIM * REQUIRED_DIM;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < stateElements; offset += FP32_PER_REG) {
        RegTensor<float> values;
        LoadContiguous<stateType>(values, src + offset, maskFp32);
        StoreAlign(dst + offset, values, maskFp32);
    }
}

template <typename stateType>
__simd_vf__ inline void CastFp32BankToB16Vf(__ubuf__ stateType *dst, __ubuf__ float *src)
{
    MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
    constexpr uint32_t stateElements = REQUIRED_DIM * REQUIRED_DIM;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < stateElements; offset += FP32_PER_REG) {
        RegTensor<float> values;
        LoadAlign(values, src + offset);
        StoreContiguous<stateType>(dst + offset, values, maskFp32);
    }
}

template <typename inType, typename outType, typename stateType,
          typename gType, typename betaType,
          bool HAS_G, bool INITIAL_STATE, bool WRITE_FP32_STATE, bool WRITE_BF16_STATE,
          bool WAIT_PREV_STATE_STORE, bool PRECOMPUTED_NEG_EXP_A, bool FULL_V>
__simd_callee__ inline void RecurrentGatedDeltaRuleStepVf(
    __ubuf__ float *stateOut, __ubuf__ float *stateIn,
    __ubuf__ stateType *stateIo,
    __ubuf__ inType *keyRaw, __ubuf__ inType *queryRaw, __ubuf__ inType *valueRaw,
    __ubuf__ gType *gRaw, __ubuf__ betaType *betaRaw,
    __ubuf__ outType *output, __ubuf__ float *outputScratch,
    uint16_t vRows, uint32_t vfFlags,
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
        const bool normalizeQk = (vfFlags & RGDR_VF_NORM) != 0U;
        const bool rawGate = (vfFlags & RGDR_VF_RAW_GATE) != 0U;
        const bool betaSigmoid = (vfFlags & RGDR_VF_BETA_SIGMOID) != 0U;
        const bool allowNeg = (vfFlags & RGDR_VF_ALLOW_NEGATIVE) != 0U;

        RegTensor<inType> keyPacked;
        RegTensor<inType> queryPacked;
        LoadAlign<inType, LoadDist::DIST_NORM>(keyPacked, keyRaw);
        LoadAlign<inType, LoadDist::DIST_NORM>(queryPacked, queryRaw);
        Cast<float, inType, B16_TO_FP32_ZERO>(key0, keyPacked, maskB16);
        Cast<float, inType, B16_TO_FP32_ZERO>(query0, queryPacked, maskB16);
        Cast<float, inType, B16_TO_FP32_ONE>(key1, keyPacked, maskB16);
        Cast<float, inType, B16_TO_FP32_ONE>(query1, queryPacked, maskB16);

        RegTensor<float> one;
        if (normalizeQk || betaSigmoid) {
            Duplicate(one, 1.0f, maskFp32);
        }
        if (normalizeQk) {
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

        if (betaSigmoid) {
            Muls(beta, beta, -1.0f, maskFp32);
            Exp(beta, beta, maskFp32);
            Adds(beta, beta, 1.0f, maskFp32);
            Div(beta, one, beta, maskFp32);
            if (allowNeg) {
                Muls(beta, beta, 2.0f, maskFp32);
            }
        }

        if constexpr (HAS_G) {
            if (rawGate) {
                RegTensor<float> gateWork;
                Adds(scalarGate, scalarGate, dtBias, maskFp32);
                Exp(gateWork, scalarGate, maskFp32);
                Adds(gateWork, gateWork, 1.0f, maskFp32);
                Ln(gateWork, gateWork, maskFp32);
                if constexpr (PRECOMPUTED_NEG_EXP_A) {
                    Mul(scalarGate, gateWork, precomputedNegExpA, maskFp32);
                } else {
                    RegTensor<float> localNegExpA;
                    Duplicate(localNegExpA, aLog, maskFp32);
                    Exp(localNegExpA, localNegExpA, maskFp32);
                    Muls(localNegExpA, localNegExpA, -1.0f, maskFp32);
                    Mul(scalarGate, gateWork, localNegExpA, maskFp32);
                }
                Exp(scalarGate, scalarGate, maskFp32);
            } else {
                (void)aLog;
                (void)dtBias;
                (void)precomputedNegExpA;
                Exp(scalarGate, scalarGate, maskFp32);
            }
        } else {
            (void)rawGate;
            (void)aLog;
            (void)dtBias;
            (void)precomputedNegExpA;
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
    if constexpr (!(FULL_V && !std::is_same<outType, float>::value)) {
        (void)outputScratch;
    }

    // Sunk after the token header so previous-step UB state stores overlap with
    // Q/K/g/beta vector ops before the next step reads stateIn.
    if constexpr (WAIT_PREV_STATE_STORE) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }

    UnalignRegForStore outputStore;
    __ubuf__ float *outputScalarAddr = outputScratch;
    __ubuf__ outType *outputAddr = output;
    const uint16_t rowLimit = FULL_V ? REQUIRED_DIM : vRows;
    for (uint16_t row = 0; row < rowLimit; row += 2) {
        const uint32_t rowOffset = static_cast<uint32_t>(row) * REQUIRED_DIM;
        RegTensor<float> s0, s1, s2, s3;
        RegTensor<inType> vPacked0, vPacked1;
        if constexpr (INITIAL_STATE && !std::is_same<stateType, float>::value) {
            __ubuf__ stateType *initialState = (__ubuf__ stateType *)stateIn;
            RegTensor<stateType> sp0, sp1;
            LoadAlign<stateType, LoadDist::DIST_NORM>(sp0, initialState + rowOffset);
            LoadAlign<stateType, LoadDist::DIST_NORM>(sp1, initialState + rowOffset + REQUIRED_DIM);
            Cast<float, stateType, B16_TO_FP32_ZERO>(s0, sp0, maskB16);
            Cast<float, stateType, B16_TO_FP32_ONE>(s1, sp0, maskB16);
            Cast<float, stateType, B16_TO_FP32_ZERO>(s2, sp1, maskB16);
            Cast<float, stateType, B16_TO_FP32_ONE>(s3, sp1, maskB16);
        } else {
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s0, s1, stateIn + rowOffset);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s2, s3, stateIn + rowOffset + REQUIRED_DIM);
        }
        LoadAlign<inType, LoadDist::DIST_BRC_B16>(vPacked0, valueRaw + row);
        LoadAlign<inType, LoadDist::DIST_BRC_B16>(vPacked1, valueRaw + row + 1);

        if constexpr (HAS_G) {
            Mul(s0, s0, scalarGate, maskFp32);
            Mul(s2, s2, scalarGate, maskFp32);
            Mul(s1, s1, scalarGate, maskFp32);
            Mul(s3, s3, scalarGate, maskFp32);
        }

        RegTensor<float> v0, v1, w0, w1, d0, d1;
        Cast<float, inType, B16_TO_FP32_ZERO>(v0, vPacked0, maskB16);
        Cast<float, inType, B16_TO_FP32_ZERO>(v1, vPacked1, maskB16);
        Mul(w0, s0, key0, maskFp32);
        Mul(w1, s2, key0, maskFp32);
        MulAddDst(w0, s1, key1, maskFp32);
        MulAddDst(w1, s3, key1, maskFp32);
        ReduceSum(d0, w0, maskFp32);
        ReduceSum(d1, w1, maskFp32);
        Duplicate(d0, d0, maskFp32);
        Duplicate(d1, d1, maskFp32);

        Sub(v0, v0, d0, maskFp32);
        Sub(v1, v1, d1, maskFp32);
        MulAddDst(s0, v0, updateKey0, maskFp32);
        MulAddDst(s2, v1, updateKey0, maskFp32);
        MulAddDst(s1, v0, updateKey1, maskFp32);
        MulAddDst(s3, v1, updateKey1, maskFp32);

        Mul(w0, s0, query0, maskFp32);
        Mul(w1, s2, query0, maskFp32);
        MulAddDst(w0, s1, query1, maskFp32);
        MulAddDst(w1, s3, query1, maskFp32);
        ReduceSum(d0, w0, maskFp32);
        ReduceSum(d1, w1, maskFp32);

        if constexpr (WRITE_FP32_STATE) {
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(stateOut + rowOffset, s0, s1, maskFp32);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(
                stateOut + rowOffset + REQUIRED_DIM, s2, s3, maskFp32);
        }
        if constexpr (!std::is_same<stateType, float>::value && WRITE_BF16_STATE) {
            RegTensor<stateType> sp0, sp1;
            Cast<stateType, float, FP32_TO_B16_ONE>(sp0, s1, maskFp32);
            Cast<stateType, float, FP32_TO_B16_ZERO>(sp0, s0, maskFp32);
            StoreAlign(stateIo + rowOffset, sp0, maskB16);
            Cast<stateType, float, FP32_TO_B16_ONE>(sp1, s3, maskFp32);
            Cast<stateType, float, FP32_TO_B16_ZERO>(sp1, s2, maskFp32);
            StoreAlign(stateIo + rowOffset + REQUIRED_DIM, sp1, maskB16);
        }
        if constexpr (FULL_V && !std::is_same<outType, float>::value) {
            StoreUnAlign(outputScalarAddr, d0, outputStore, 1);
            StoreUnAlign(outputScalarAddr, d1, outputStore, 1);
        } else if constexpr (std::is_same<outType, float>::value) {
            StoreUnAlign(outputAddr, d0, outputStore, 1);
            StoreUnAlign(outputAddr, d1, outputStore, 1);
        } else {
            RegTensor<outType> out0;
            Cast<outType, float, FP32_TO_B16_ZERO>(out0, d0, maskFirst);
            StoreUnAlign(outputAddr, out0, outputStore, 1);
            Cast<outType, float, FP32_TO_B16_ZERO>(out0, d1, maskFirst);
            StoreUnAlign(outputAddr, out0, outputStore, 1);
        }
    }
    if constexpr (FULL_V && !std::is_same<outType, float>::value) {
        StoreUnAlignPost(outputScalarAddr, outputStore, 0);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        RegTensor<float> outLow, outHigh;
        LoadAlign<float>(outLow, outputScratch);
        LoadAlign<float>(outHigh, outputScratch + FP32_PER_REG);
        StoreContiguous<outType>(output, outLow, maskFp32);
        StoreContiguous<outType>(output + FP32_PER_REG, outHigh, maskFp32);
    } else {
        StoreUnAlignPost(outputAddr, outputStore, 0);
    }
}

template <typename inType, typename outType, typename stateType,
          typename gType, typename betaType,
          bool HAS_G, bool INITIAL_STATE, bool WRITE_FP32_STATE, bool WRITE_BF16_STATE,
          bool FULL_V>
__simd_vf__ inline void RecurrentGatedDeltaRuleVf(
    __ubuf__ float *stateOut, __ubuf__ float *stateIn,
    __ubuf__ stateType *stateIo,
    __ubuf__ inType *keyRaw, __ubuf__ inType *queryRaw, __ubuf__ inType *valueRaw,
    __ubuf__ gType *gRaw, __ubuf__ betaType *betaRaw,
    __ubuf__ outType *output, __ubuf__ float *outputScratch,
    uint16_t vRows, uint32_t vfFlags,
    float scale, float aLog, float dtBias)
{
    RegTensor<float> unusedNegExpA;
    RecurrentGatedDeltaRuleStepVf<inType, outType, stateType, gType, betaType,
                                  HAS_G, INITIAL_STATE, WRITE_FP32_STATE, WRITE_BF16_STATE,
                                  false, false, FULL_V>(
        stateOut, stateIn, stateIo,
        keyRaw, queryRaw, valueRaw, gRaw, betaRaw,
        output, outputScratch, vRows, vfFlags, scale, aLog, dtBias, unusedNegExpA);
}

// Single-body in-place multi-step VF for short multi-token runs (2 <= T < 8)
// and V-sliced prefill (vStep < 128).
template <typename inType, typename outType, typename stateType,
          typename gType, typename betaType, bool HAS_G>
__simd_vf__ inline void RecurrentGatedDeltaRuleMidRunVf(
    __ubuf__ float *stateBank,
    __ubuf__ inType *keyRaw, __ubuf__ inType *queryRaw, __ubuf__ inType *valueRaw,
    __ubuf__ gType *gRaw, __ubuf__ betaType *betaRaw,
    __ubuf__ outType *output, __ubuf__ float *outputScratch,
    uint16_t tokenCount, uint16_t vRows, uint32_t vfFlags,
    float scale, float aLog, float dtBias)
{
    constexpr uint32_t gStride = DATA_BLOCK_BYTES / sizeof(gType);
    constexpr uint32_t betaStride = DATA_BLOCK_BYTES / sizeof(betaType);
    RegTensor<float> negExpA;
    if constexpr (HAS_G) {
        if ((vfFlags & RGDR_VF_RAW_GATE) != 0U) {
            MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
            Duplicate(negExpA, aLog, maskFp32);
            Exp(negExpA, negExpA, maskFp32);
            Muls(negExpA, negExpA, -1.0f, maskFp32);
        }
    }
    #pragma unroll 1
    for (uint16_t step = 0; step < tokenCount; ++step) {
        const uint32_t qkOffset = static_cast<uint32_t>(step) * REQUIRED_DIM;
        const uint32_t voOffset = static_cast<uint32_t>(step) * vRows;
        RecurrentGatedDeltaRuleStepVf<inType, outType, stateType, gType, betaType,
                                      HAS_G, false, true, false, true, true, false>(
            stateBank, stateBank, nullptr,
            keyRaw + qkOffset, queryRaw + qkOffset, valueRaw + voOffset,
            gRaw + static_cast<uint32_t>(step) * gStride,
            betaRaw + static_cast<uint32_t>(step) * betaStride,
            output + voOffset, outputScratch, vRows, vfFlags,
            scale, aLog, dtBias, negExpA);
    }
}

// K-first zero-ReduceSum GDN recurrence step on transposed [K=128, V=128] FP32
// state bank: eliminates 256 of 258 horizontal ReduceSums per token and writes
// all 128 output lanes via 2 aligned vector stores.
template <typename inType, typename outType, typename gType, typename betaType, bool HAS_G>
__simd_callee__ inline void RecurrentGatedDeltaRuleKFirstStepVf(
    __ubuf__ float *stateBank,
    __ubuf__ inType *keyRaw, __ubuf__ inType *queryRaw, __ubuf__ inType *valueRaw,
    __ubuf__ gType *gRaw, __ubuf__ betaType *betaRaw,
    __ubuf__ outType *output,
    __ubuf__ float *scratchKey, __ubuf__ float *scratchQuery, __ubuf__ float *scratchDecayKey,
    uint32_t vfFlags, float scale, float aLog, float dtBias,
    RegTensor<float> &precomputedNegExpA)
{
    MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskFirst = CreateMask<float, MaskPattern::VL1>();

    RegTensor<float> scalarGate;
    RegTensor<float> beta;

    {
        const bool normalizeQk = (vfFlags & RGDR_VF_NORM) != 0U;
        const bool rawGate = (vfFlags & RGDR_VF_RAW_GATE) != 0U;
        const bool betaSigmoid = (vfFlags & RGDR_VF_BETA_SIGMOID) != 0U;
        const bool allowNeg = (vfFlags & RGDR_VF_ALLOW_NEGATIVE) != 0U;

        RegTensor<float> keyLow, keyHigh, queryLow, queryHigh;
        LoadContiguous<inType>(keyLow, keyRaw, maskFp32);
        LoadContiguous<inType>(keyHigh, keyRaw + FP32_PER_REG, maskFp32);
        LoadContiguous<inType>(queryLow, queryRaw, maskFp32);
        LoadContiguous<inType>(queryHigh, queryRaw + FP32_PER_REG, maskFp32);

        RegTensor<float> one;
        if (normalizeQk || betaSigmoid) {
            Duplicate(one, 1.0f, maskFp32);
        }
        if (normalizeQk) {
            RegTensor<float> qWork, kWork, qNorm, kNorm, qInv, kInv;
            Mul(qWork, queryLow, queryLow, maskFp32);
            Mul(kWork, keyLow, keyLow, maskFp32);
            MulAddDst(qWork, queryHigh, queryHigh, maskFp32);
            MulAddDst(kWork, keyHigh, keyHigh, maskFp32);
            ReduceSum(qNorm, qWork, maskFp32);
            ReduceSum(kNorm, kWork, maskFp32);
            Adds(qNorm, qNorm, 1.0e-6f, maskFirst);
            Adds(kNorm, kNorm, 1.0e-6f, maskFirst);
            Sqrt(qNorm, qNorm, maskFirst);
            Sqrt(kNorm, kNorm, maskFirst);
            Div(qInv, one, qNorm, maskFirst);
            Div(kInv, one, kNorm, maskFirst);
            Muls(qInv, qInv, scale, maskFirst);
            Duplicate(qWork, qInv, maskFp32);
            Duplicate(kWork, kInv, maskFp32);
            Mul(queryLow, queryLow, qWork, maskFp32);
            Mul(queryHigh, queryHigh, qWork, maskFp32);
            Mul(keyLow, keyLow, kWork, maskFp32);
            Mul(keyHigh, keyHigh, kWork, maskFp32);
        } else {
            Muls(queryLow, queryLow, scale, maskFp32);
            Muls(queryHigh, queryHigh, scale, maskFp32);
        }

        if constexpr (std::is_same<betaType, float>::value) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(beta, betaRaw);
        } else {
            RegTensor<betaType> betaPacked;
            LoadAlign<betaType, LoadDist::DIST_BRC_B16>(betaPacked, betaRaw);
            Cast<float, betaType, B16_TO_FP32_ZERO>(beta, betaPacked, maskB16);
        }
        if (betaSigmoid) {
            Muls(beta, beta, -1.0f, maskFp32);
            Exp(beta, beta, maskFp32);
            Adds(beta, beta, 1.0f, maskFp32);
            Div(beta, one, beta, maskFp32);
            if (allowNeg) {
                Muls(beta, beta, 2.0f, maskFp32);
            }
        }

        if constexpr (HAS_G) {
            if constexpr (std::is_same<gType, float>::value) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(scalarGate, gRaw);
            } else {
                RegTensor<gType> gPacked;
                LoadAlign<gType, LoadDist::DIST_BRC_B16>(gPacked, gRaw);
                Cast<float, gType, B16_TO_FP32_ZERO>(scalarGate, gPacked, maskB16);
            }
            if (rawGate) {
                RegTensor<float> gateWork;
                Adds(scalarGate, scalarGate, dtBias, maskFp32);
                Exp(gateWork, scalarGate, maskFp32);
                Adds(gateWork, gateWork, 1.0f, maskFp32);
                Ln(gateWork, gateWork, maskFp32);
                Mul(scalarGate, gateWork, precomputedNegExpA, maskFp32);
                Exp(scalarGate, scalarGate, maskFp32);
            } else {
                (void)aLog;
                (void)dtBias;
                (void)precomputedNegExpA;
                Exp(scalarGate, scalarGate, maskFp32);
            }
        } else {
            (void)gRaw;
            (void)rawGate;
            (void)aLog;
            (void)dtBias;
            (void)precomputedNegExpA;
        }

        StoreAlign(scratchQuery, queryLow, maskFp32);
        StoreAlign(scratchQuery + FP32_PER_REG, queryHigh, maskFp32);
        StoreAlign(scratchKey, keyLow, maskFp32);
        StoreAlign(scratchKey + FP32_PER_REG, keyHigh, maskFp32);
        if constexpr (HAS_G) {
            RegTensor<float> dkLow, dkHigh;
            Mul(dkLow, keyLow, scalarGate, maskFp32);
            Mul(dkHigh, keyHigh, scalarGate, maskFp32);
            StoreAlign(scratchDecayKey, dkLow, maskFp32);
            StoreAlign(scratchDecayKey + FP32_PER_REG, dkHigh, maskFp32);
        } else {
            (void)scratchDecayKey;
        }
    }

    // Orders both header scratch stores and previous-step stateBank stores
    // before Pass 1 reads predKey and stateBank.
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> deltaLow, deltaHigh;
    {
        __ubuf__ float *predKey = HAS_G ? scratchDecayKey : scratchKey;
        RegTensor<float> predLow0, predHigh0, predLow1, predHigh1;
        Duplicate(predLow0, 0.0f, maskFp32);
        Duplicate(predHigh0, 0.0f, maskFp32);
        Duplicate(predLow1, 0.0f, maskFp32);
        Duplicate(predHigh1, 0.0f, maskFp32);
        #pragma unroll 1
        for (uint16_t k = 0; k < REQUIRED_DIM; k += 2) {
            RegTensor<float> pk0, pk1, s0l, s0h, s1l, s1h;
            const uint32_t row0 = static_cast<uint32_t>(k) * REQUIRED_DIM;
            const uint32_t row1 = row0 + REQUIRED_DIM;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(pk0, predKey + k);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(pk1, predKey + k + 1U);
            LoadAlign<float>(s0l, stateBank + row0);
            LoadAlign<float>(s0h, stateBank + row0 + FP32_PER_REG);
            LoadAlign<float>(s1l, stateBank + row1);
            LoadAlign<float>(s1h, stateBank + row1 + FP32_PER_REG);
            MulAddDst(predLow0, s0l, pk0, maskFp32);
            MulAddDst(predHigh0, s0h, pk0, maskFp32);
            MulAddDst(predLow1, s1l, pk1, maskFp32);
            MulAddDst(predHigh1, s1h, pk1, maskFp32);
        }
        Add(predLow0, predLow0, predLow1, maskFp32);
        Add(predHigh0, predHigh0, predHigh1, maskFp32);

        RegTensor<float> vLow, vHigh;
        LoadContiguous<inType>(vLow, valueRaw, maskFp32);
        LoadContiguous<inType>(vHigh, valueRaw + FP32_PER_REG, maskFp32);
        Sub(deltaLow, vLow, predLow0, maskFp32);
        Sub(deltaHigh, vHigh, predHigh0, maskFp32);
        Mul(deltaLow, deltaLow, beta, maskFp32);
        Mul(deltaHigh, deltaHigh, beta, maskFp32);
    }

    RegTensor<float> outLow0, outHigh0, outLow1, outHigh1;
    Duplicate(outLow0, 0.0f, maskFp32);
    Duplicate(outHigh0, 0.0f, maskFp32);
    Duplicate(outLow1, 0.0f, maskFp32);
    Duplicate(outHigh1, 0.0f, maskFp32);
    #pragma unroll 1
    for (uint16_t k = 0; k < REQUIRED_DIM; k += 2) {
        RegTensor<float> k0, k1, q0, q1, s0l, s0h, s1l, s1h;
        const uint32_t row0 = static_cast<uint32_t>(k) * REQUIRED_DIM;
        const uint32_t row1 = row0 + REQUIRED_DIM;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(k0, scratchKey + k);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(k1, scratchKey + k + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(q0, scratchQuery + k);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(q1, scratchQuery + k + 1U);
        LoadAlign<float>(s0l, stateBank + row0);
        LoadAlign<float>(s0h, stateBank + row0 + FP32_PER_REG);
        LoadAlign<float>(s1l, stateBank + row1);
        LoadAlign<float>(s1h, stateBank + row1 + FP32_PER_REG);
        if constexpr (HAS_G) {
            Mul(s0l, s0l, scalarGate, maskFp32);
            Mul(s0h, s0h, scalarGate, maskFp32);
            Mul(s1l, s1l, scalarGate, maskFp32);
            Mul(s1h, s1h, scalarGate, maskFp32);
        }
        MulAddDst(s0l, deltaLow, k0, maskFp32);
        MulAddDst(s0h, deltaHigh, k0, maskFp32);
        MulAddDst(s1l, deltaLow, k1, maskFp32);
        MulAddDst(s1h, deltaHigh, k1, maskFp32);
        MulAddDst(outLow0, s0l, q0, maskFp32);
        MulAddDst(outHigh0, s0h, q0, maskFp32);
        MulAddDst(outLow1, s1l, q1, maskFp32);
        MulAddDst(outHigh1, s1h, q1, maskFp32);
        StoreAlign(stateBank + row0, s0l, maskFp32);
        StoreAlign(stateBank + row0 + FP32_PER_REG, s0h, maskFp32);
        StoreAlign(stateBank + row1, s1l, maskFp32);
        StoreAlign(stateBank + row1 + FP32_PER_REG, s1h, maskFp32);
    }
    Add(outLow0, outLow0, outLow1, maskFp32);
    Add(outHigh0, outHigh0, outHigh1, maskFp32);
    StoreContiguous<outType>(output, outLow0, maskFp32);
    StoreContiguous<outType>(output + FP32_PER_REG, outHigh0, maskFp32);
}

template <typename inType, typename outType, typename gType, typename betaType, bool HAS_G>
__simd_vf__ inline void RecurrentGatedDeltaRuleKFirstRunVf(
    __ubuf__ float *stateBank,
    __ubuf__ inType *keyRaw, __ubuf__ inType *queryRaw, __ubuf__ inType *valueRaw,
    __ubuf__ gType *gRaw, __ubuf__ betaType *betaRaw,
    __ubuf__ outType *output,
    __ubuf__ float *scratchKey, __ubuf__ float *scratchQuery, __ubuf__ float *scratchDecayKey,
    uint16_t tokenCount, uint32_t vfFlags,
    float scale, float aLog, float dtBias)
{
    constexpr uint32_t gStride = DATA_BLOCK_BYTES / sizeof(gType);
    constexpr uint32_t betaStride = DATA_BLOCK_BYTES / sizeof(betaType);
    RegTensor<float> negExpA;
    if constexpr (HAS_G) {
        if ((vfFlags & RGDR_VF_RAW_GATE) != 0U) {
            MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
            Duplicate(negExpA, aLog, maskFp32);
            Exp(negExpA, negExpA, maskFp32);
            Muls(negExpA, negExpA, -1.0f, maskFp32);
        }
    }
    #pragma unroll 1
    for (uint16_t step = 0; step < tokenCount; ++step) {
        const uint32_t vecOffset = static_cast<uint32_t>(step) * REQUIRED_DIM;
        RecurrentGatedDeltaRuleKFirstStepVf<inType, outType, gType, betaType, HAS_G>(
            stateBank,
            keyRaw + vecOffset, queryRaw + vecOffset, valueRaw + vecOffset,
            gRaw + static_cast<uint32_t>(step) * gStride,
            betaRaw + static_cast<uint32_t>(step) * betaStride,
            output + vecOffset,
            scratchKey, scratchQuery, scratchDecayKey,
            vfFlags, scale, aLog, dtBias, negExpA);
    }
}

constexpr uint8_t INPUT_MUTEX[INPUT_BUFFERS] = {3, 4};
constexpr uint8_t OUTPUT_MUTEX[INPUT_BUFFERS] = {5, 6};
constexpr uint8_t STATE_MUTEX[MAX_STATE_BANKS] = {7, 8, 9, 10};
constexpr uint8_t STATE_IO_MUTEX[STATE_IO_BUFFERS] = {11, 12};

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
    static constexpr uint32_t STATE_BANKS = A6StateBanks<stateType>();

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
        tokenTile_ = (tilingData->tokenTile == SHORT_TOKEN_TILE) ?
                     SHORT_TOKEN_TILE : MAX_TOKEN_TILE;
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
        useGateInKernel_ = tilingData->useGateInKernel != 0;
        const bool useBetaSigmoid = tilingData->useBetaSigmoidInKernel != 0;
        vfFlags_ = (tilingData->useQkL2NormInKernel != 0 ? RGDR_VF_NORM : 0U) |
                   (useGateInKernel_ ? RGDR_VF_RAW_GATE : 0U) |
                   (useBetaSigmoid ? RGDR_VF_BETA_SIGMOID : 0U) |
                   ((useBetaSigmoid && tilingData->allowNegEigval != 0) ? RGDR_VF_ALLOW_NEGATIVE : 0U);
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
        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        if (hasG_) {
            ProcessImpl<true>();
        } else {
            ProcessImpl<false>();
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
        constexpr uint32_t scratchBytes = REQUIRED_DIM * sizeof(float);
        scratchKey_ = LocalTensor<float>(TPosition::VECCALC, offset, REQUIRED_DIM);
        offset += scratchBytes;
        scratchQuery_ = LocalTensor<float>(TPosition::VECCALC, offset, REQUIRED_DIM);
        offset += scratchBytes;
        scratchDecayKey_ = LocalTensor<float>(TPosition::VECCALC, offset, REQUIRED_DIM);
        offset += scratchBytes;
        scratchOut_ = LocalTensor<float>(TPosition::VECCALC, offset, REQUIRED_DIM);
        offset += scratchBytes;
    }

    __aicore__ inline void Transpose128x128Fp32(LocalTensor<float> &dst, LocalTensor<float> &src) const
    {
        constexpr uint32_t elemsPerBlock = DATA_BLOCK_BYTES / sizeof(float);
        constexpr uint16_t repeatTimes = REQUIRED_DIM / elemsPerBlock;
        uint64_t dstList[TRANSPOSE_BLOCK];
        uint64_t srcList[TRANSPOSE_BLOCK];
        const uint64_t dstAddr = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
        const uint64_t srcAddr = reinterpret_cast<uint64_t>(src.GetPhyAddr());
        const TransDataTo5HDParams params{false, false, static_cast<uint8_t>(repeatTimes),
                                          REQUIRED_DIM, 1};
        for (uint32_t rowBlock = 0; rowBlock < REQUIRED_DIM; rowBlock += TRANSPOSE_BLOCK) {
            for (uint32_t i = 0; i < TRANSPOSE_BLOCK; ++i) {
                srcList[i] = srcAddr + (rowBlock + i) * REQUIRED_DIM * sizeof(float);
                dstList[i] = dstAddr +
                    (rowBlock + (i / 2U) * REQUIRED_DIM + (i % 2U) * elemsPerBlock) * sizeof(float);
            }
            TransDataTo5HD<float>(dstList, srcList, params);
        }
    }

    __aicore__ inline void Transpose128x128B16(LocalTensor<uint16_t> &dst,
                                               LocalTensor<uint16_t> &src) const
    {
        constexpr uint32_t elemsPerBlock = DATA_BLOCK_BYTES / sizeof(uint16_t);
        constexpr uint16_t repeatTimes = REQUIRED_DIM / elemsPerBlock;
        uint64_t dstList[TRANSPOSE_BLOCK];
        uint64_t srcList[TRANSPOSE_BLOCK];
        const uint64_t dstAddr = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
        const uint64_t srcAddr = reinterpret_cast<uint64_t>(src.GetPhyAddr());
        const TransDataTo5HDParams params{false, false, static_cast<uint8_t>(repeatTimes),
                                          REQUIRED_DIM, 1};
        for (uint32_t rowBlock = 0; rowBlock < REQUIRED_DIM; rowBlock += TRANSPOSE_BLOCK) {
            for (uint32_t i = 0; i < TRANSPOSE_BLOCK; ++i) {
                srcList[i] = srcAddr + (rowBlock + i) * REQUIRED_DIM * sizeof(uint16_t);
                dstList[i] = dstAddr + (rowBlock + i * REQUIRED_DIM) * sizeof(uint16_t);
            }
            TransDataTo5HD<uint16_t>(dstList, srcList, params);
        }
    }

    template <bool HAS_G>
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
        // Launch both initial-state and first-input MTE2 DMAs for task 0 before
        // scanning task 1 metadata so task 0 incurs zero scalar lookahead bubble.
        CopyInitialState(task, initialBank);
        CopyFirstInput<HAS_G>(task, bufferPhase);
        while (true) {
            const bool hasNextTask = PrepareNextTask(
                taskIdx, curBatch, curHeadSlice, taskNum, taskStride,
                strideBatch, strideHeadSlice, nextTask);
            uint32_t nextInitialBank = 0;
            const int64_t tokenCount = task.seq1 - task.seq0;
            if (tokenCount == 1) {
                ProcessSingleTokenHead<HAS_G>(
                    task, initialBank, nextTask, nextInitialBank, hasNextTask,
                    bufferPhase, stateIoPhase);
            } else if (tokenCount >= K_FIRST_MIN_TOKENS && vStep_ == REQUIRED_DIM) {
                ProcessPrefillKFirstHead<HAS_G>(
                    task, initialBank, nextTask, nextInitialBank, hasNextTask,
                    bufferPhase, stateIoPhase);
            } else {
                ProcessMultiTokenHead<HAS_G>(
                    task, initialBank, nextTask, nextInitialBank, hasNextTask,
                    bufferPhase, stateIoPhase);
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
        const DataCopyExtParams params{
            vStep_, REQUIRED_DIM * sizeof(stateType),
            static_cast<uint32_t>((stateInStride2_ - REQUIRED_DIM) * sizeof(stateType)), 0, 0};
        const DataCopyPadExtParams<stateType> pad{false, 0, 0, static_cast<stateType>(0)};
        Mutex::Lock<PIPE_MTE2>(STATE_MUTEX[bank]);
        DataCopyPad(stateInput, initStateGm_[stateOffset], params, pad);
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

    __aicore__ inline void LoadHeadGateScalars(uint64_t head, float &aLog, float &dtBias)
    {
        if (useGateInKernel_) {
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
        DataCopyPad(qTile_[buffer], queryGm_[qOffset], qkParams, qkvPad);
        DataCopyPad(kTile_[buffer], keyGm_[kOffset], qkParams, qkvPad);
        DataCopyPad(vTile_[buffer], valueGm_[vGmOffset], vParams, qkvPad);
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

    template <bool HAS_G, bool INITIAL_STATE, bool WRITE_FP32_STATE, bool WRITE_BF16_STATE,
              bool FULL_V>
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
                                  HAS_G, INITIAL_STATE, WRITE_FP32_STATE, WRITE_BF16_STATE,
                                  FULL_V>(
            (__ubuf__ float *)stateBanks_[dstBank].GetPhyAddr(),
            (__ubuf__ float *)stateBanks_[srcBank].GetPhyAddr(),
            stateIoAddr,
            (__ubuf__ inType *)kTile_[inputBuffer][token * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ inType *)qTile_[inputBuffer][token * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ inType *)vTile_[inputBuffer][static_cast<uint32_t>(token) * vStep_].GetPhyAddr(),
            (__ubuf__ gType *)gTile_[inputBuffer][token * gStride].GetPhyAddr(),
            (__ubuf__ betaType *)betaTile_[inputBuffer][token * betaStride].GetPhyAddr(),
            (__ubuf__ outType *)attnTileOut_[outputBuffer][static_cast<uint32_t>(token) * vStep_].GetPhyAddr(),
            (__ubuf__ float *)scratchOut_.GetPhyAddr(),
            vStep_, vfFlags_, scale_, aLog, dtBias);
    }

    template <bool HAS_G>
    __aicore__ inline void ComputeMidRun(uint32_t inputBuffer, uint32_t outputBuffer,
                                         uint16_t startToken, uint16_t tokenCount,
                                         uint32_t bank, float aLog, float dtBias)
    {
        constexpr uint32_t gStride = DATA_BLOCK_BYTES / sizeof(gType);
        constexpr uint32_t betaStride = DATA_BLOCK_BYTES / sizeof(betaType);
        RecurrentGatedDeltaRuleMidRunVf<inType, outType, stateType, gType, betaType, HAS_G>(
            (__ubuf__ float *)stateBanks_[bank].GetPhyAddr(),
            (__ubuf__ inType *)kTile_[inputBuffer][static_cast<uint32_t>(startToken) * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ inType *)qTile_[inputBuffer][static_cast<uint32_t>(startToken) * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ inType *)vTile_[inputBuffer][static_cast<uint32_t>(startToken) * vStep_].GetPhyAddr(),
            (__ubuf__ gType *)gTile_[inputBuffer][static_cast<uint32_t>(startToken) * gStride].GetPhyAddr(),
            (__ubuf__ betaType *)betaTile_[inputBuffer][static_cast<uint32_t>(startToken) * betaStride].GetPhyAddr(),
            (__ubuf__ outType *)attnTileOut_[outputBuffer][static_cast<uint32_t>(startToken) * vStep_].GetPhyAddr(),
            (__ubuf__ float *)scratchOut_.GetPhyAddr(),
            tokenCount, vStep_, vfFlags_, scale_, aLog, dtBias);
    }

    template <bool HAS_G>
    __aicore__ inline void ComputeKFirstRun(uint32_t inputBuffer, uint32_t outputBuffer,
                                            uint16_t startToken, uint16_t tokenCount,
                                            uint32_t bank, float aLog, float dtBias)
    {
        constexpr uint32_t gStride = DATA_BLOCK_BYTES / sizeof(gType);
        constexpr uint32_t betaStride = DATA_BLOCK_BYTES / sizeof(betaType);
        const uint32_t vecOffset = static_cast<uint32_t>(startToken) * REQUIRED_DIM;
        RecurrentGatedDeltaRuleKFirstRunVf<inType, outType, gType, betaType, HAS_G>(
            (__ubuf__ float *)stateBanks_[bank].GetPhyAddr(),
            (__ubuf__ inType *)kTile_[inputBuffer][vecOffset].GetPhyAddr(),
            (__ubuf__ inType *)qTile_[inputBuffer][vecOffset].GetPhyAddr(),
            (__ubuf__ inType *)vTile_[inputBuffer][vecOffset].GetPhyAddr(),
            (__ubuf__ gType *)gTile_[inputBuffer][static_cast<uint32_t>(startToken) * gStride].GetPhyAddr(),
            (__ubuf__ betaType *)betaTile_[inputBuffer][static_cast<uint32_t>(startToken) * betaStride].GetPhyAddr(),
            (__ubuf__ outType *)attnTileOut_[outputBuffer][vecOffset].GetPhyAddr(),
            (__ubuf__ float *)scratchKey_.GetPhyAddr(),
            (__ubuf__ float *)scratchQuery_.GetPhyAddr(),
            (__ubuf__ float *)scratchDecayKey_.GetPhyAddr(),
            tokenCount, vfFlags_, scale_, aLog, dtBias);
    }

    __aicore__ inline void CopyStateOut(uint32_t bank, uint32_t stateIoBuffer,
                                        uint64_t stateSlot, uint64_t head, uint16_t vOffset)
    {
        const uint64_t offset = stateOutStride0_ * stateSlot +
                                stateOutStride1_ * head +
                                stateOutStride2_ * vOffset;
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
        const DataCopyExtParams params{1, static_cast<uint32_t>(vStep_) * sizeof(outType), 0, 0, 0};
        DataCopyPad(attnOutGm_[offset], attnTileOut_[buffer], params);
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

    // Dedicated single-token decode fast path: issues next-task MTE2 prefetch
    // ahead of ComputeOne (matching 02705021/d407f191 overlap), keeps FP32
    // src/dst banks separate across 4 rotating banks, and uses batched vector
    // BF16 output casts when vStep == 128.
    template <bool HAS_G>
    __aicore__ inline void ProcessSingleTokenHead(
        const TaskInfo &task, uint32_t bank,
        const TaskInfo &nextTask, uint32_t &nextInitialBank,
        bool hasNextTask, uint32_t &bufferPhase,
        uint32_t &stateIoPhase)
    {
        const uint32_t buf = bufferPhase;
        bufferPhase = buf ^ 1U;
        if (hasNextTask) {
            if constexpr (std::is_same<stateType, float>::value) {
                nextInitialBank = (bank + 2U) % STATE_BANKS;
            } else {
                nextInitialBank = (bank + 1U) % STATE_BANKS;
            }
            CopyInitialState(nextTask, nextInitialBank);
            CopyFirstInput<HAS_G>(nextTask, bufferPhase);
        }

        float aLog = 0.0f;
        float dtBias = 0.0f;
        LoadHeadGateScalars(task.head, aLog, dtBias);
        const uint64_t outputSlot = hasAcceptedTokens_ ?
            LoadStateSlot(task.batch, task.seq0, task.seq0) : task.stateSlot;
        const bool storeCheckpoint = (outputSlot != INVALID_STATE_SLOT);
        const uint32_t stateIoBuffer = stateIoPhase;

        Mutex::Lock<PIPE_V>(INPUT_MUTEX[buf]);
        Mutex::Lock<PIPE_V>(OUTPUT_MUTEX[buf]);
        Mutex::Lock<PIPE_V>(STATE_MUTEX[bank]);
        uint32_t outBank = bank;
        const bool fullV = (vStep_ == REQUIRED_DIM);
        if constexpr (std::is_same<stateType, float>::value) {
            const uint32_t dstBank = (bank + 1U) % STATE_BANKS;
            outBank = dstBank;
            Mutex::Lock<PIPE_V>(STATE_MUTEX[dstBank]);
            if (fullV) {
                ComputeOne<HAS_G, false, true, false, true>(
                    buf, buf, 0, bank, dstBank, stateIoBuffer, aLog, dtBias);
            } else {
                ComputeOne<HAS_G, false, true, false, false>(
                    buf, buf, 0, bank, dstBank, stateIoBuffer, aLog, dtBias);
            }
            Mutex::Unlock<PIPE_V>(STATE_MUTEX[dstBank]);
        } else {
            if (storeCheckpoint) {
                Mutex::Lock<PIPE_V>(STATE_IO_MUTEX[stateIoBuffer]);
                if (fullV) {
                    ComputeOne<HAS_G, true, false, true, true>(
                        buf, buf, 0, bank, bank, stateIoBuffer, aLog, dtBias);
                } else {
                    ComputeOne<HAS_G, true, false, true, false>(
                        buf, buf, 0, bank, bank, stateIoBuffer, aLog, dtBias);
                }
                Mutex::Unlock<PIPE_V>(STATE_IO_MUTEX[stateIoBuffer]);
            } else {
                if (fullV) {
                    ComputeOne<HAS_G, true, false, false, true>(
                        buf, buf, 0, bank, bank, stateIoBuffer, aLog, dtBias);
                } else {
                    ComputeOne<HAS_G, true, false, false, false>(
                        buf, buf, 0, bank, bank, stateIoBuffer, aLog, dtBias);
                }
            }
        }
        Mutex::Unlock<PIPE_V>(STATE_MUTEX[bank]);
        Mutex::Unlock<PIPE_V>(INPUT_MUTEX[buf]);
        Mutex::Unlock<PIPE_V>(OUTPUT_MUTEX[buf]);

        if constexpr (!std::is_same<stateType, float>::value) {
            if (storeCheckpoint) {
                Mutex::Lock<PIPE_MTE3>(STATE_IO_MUTEX[stateIoBuffer]);
                CopyStateOut(outBank, stateIoBuffer, outputSlot, task.head, task.vOffset);
                Mutex::Unlock<PIPE_MTE3>(STATE_IO_MUTEX[stateIoBuffer]);
                stateIoPhase ^= 1U;
            }
        } else {
            if (storeCheckpoint) {
                Mutex::Lock<PIPE_MTE3>(STATE_MUTEX[outBank]);
                CopyStateOut(outBank, stateIoBuffer, outputSlot, task.head, task.vOffset);
                Mutex::Unlock<PIPE_MTE3>(STATE_MUTEX[outBank]);
            }
        }

        Mutex::Lock<PIPE_MTE3>(OUTPUT_MUTEX[buf]);
        CopySingleTokenAttnOut(buf, task.seq0, task.head, task.vOffset);
        Mutex::Unlock<PIPE_MTE3>(OUTPUT_MUTEX[buf]);
    }

    // K-first prefill engine for tokenCount >= K_FIRST_MIN_TOKENS && vStep == 128:
    // transposes the initial [V, K] state once into [K, V] in liveBank, executes
    // zero-ReduceSum multi-step FMA runs across 32-token tiles, and transposes
    // back only on emitted checkpoints.
    template <bool HAS_G>
    __aicore__ inline void ProcessPrefillKFirstHead(
        const TaskInfo &task, uint32_t initialBank,
        const TaskInfo &nextTask, uint32_t &nextInitialBank,
        bool hasNextTask, uint32_t &bufferPhase,
        uint32_t &stateIoPhase)
    {
        float aLog = 0.0f;
        float dtBias = 0.0f;
        LoadHeadGateScalars(task.head, aLog, dtBias);

        const uint32_t liveBank = (initialBank + 1U) % STATE_BANKS;
        const uint32_t scratchBank = (liveBank + 1U) % STATE_BANKS;
        Mutex::Lock<PIPE_V>(STATE_MUTEX[initialBank]);
        Mutex::Lock<PIPE_V>(STATE_MUTEX[liveBank]);
        if constexpr (std::is_same<stateType, float>::value) {
            Transpose128x128Fp32(stateBanks_[liveBank], stateBanks_[initialBank]);
        } else {
            Mutex::Lock<PIPE_V>(STATE_MUTEX[scratchBank]);
            LocalTensor<uint16_t> initB16 = stateBanks_[initialBank].template ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> scratchB16 = stateBanks_[scratchBank].template ReinterpretCast<uint16_t>();
            Transpose128x128B16(scratchB16, initB16);
            PipeBarrier<PIPE_V>();
            CastB16BankToFp32Vf<stateType>(
                (__ubuf__ float *)stateBanks_[liveBank].GetPhyAddr(),
                (__ubuf__ stateType *)stateBanks_[scratchBank].GetPhyAddr());
            Mutex::Unlock<PIPE_V>(STATE_MUTEX[scratchBank]);
        }
        PipeBarrier<PIPE_V>();
        Mutex::Unlock<PIPE_V>(STATE_MUTEX[initialBank]);

        const uint64_t baseMetaOffset = StateMetadataOffset(task.batch, task.seq0, task.seq0);
        const int64_t tileSpan = static_cast<int64_t>(tokenTile_);
        uint32_t tileIndex = 0;
        uint32_t exportPhase = 0;
        uint64_t prevSlot0 = INVALID_STATE_SLOT;
        uint64_t prevSlot1 = INVALID_STATE_SLOT;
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

                const uint16_t runLen = static_cast<uint16_t>(runEnd - runStart + 1U);
                ComputeKFirstRun<HAS_G>(inputBuffer, outputBuffer, runStart, runLen,
                                        liveBank, aLog, dtBias);

                if (hasNextTask && isLastToken) {
                    nextInitialBank = initialBank;
                    CopyInitialState(nextTask, nextInitialBank);
                }

                if constexpr (std::is_same<stateType, float>::value) {
                    if (storeCheckpoint) {
                        const uint32_t exportBank = (liveBank + 1U + exportPhase) % STATE_BANKS;
                        exportPhase ^= 1U;
                        PipeBarrier<PIPE_V>();
                        Mutex::Lock<PIPE_V>(STATE_MUTEX[exportBank]);
                        Transpose128x128Fp32(stateBanks_[exportBank], stateBanks_[liveBank]);
                        PipeBarrier<PIPE_V>();
                        Mutex::Unlock<PIPE_V>(STATE_MUTEX[exportBank]);
                        if (outputSlot == prevSlot0 || outputSlot == prevSlot1) {
                            PipeBarrier<PIPE_MTE3>();
                            prevSlot1 = INVALID_STATE_SLOT;
                        } else {
                            prevSlot1 = prevSlot0;
                        }
                        prevSlot0 = outputSlot;
                        Mutex::Lock<PIPE_MTE3>(STATE_MUTEX[exportBank]);
                        CopyStateOut(exportBank, 0U, outputSlot, task.head, 0U);
                        Mutex::Unlock<PIPE_MTE3>(STATE_MUTEX[exportBank]);
                    } else {
                        prevSlot1 = prevSlot0;
                        prevSlot0 = INVALID_STATE_SLOT;
                    }
                } else {
                    (void)prevSlot0;
                    (void)prevSlot1;
                    (void)exportPhase;
                    if (storeCheckpoint) {
                        const uint32_t stateIoBuffer = stateIoPhase;
                        PipeBarrier<PIPE_V>();
                        Mutex::Lock<PIPE_V>(STATE_MUTEX[scratchBank]);
                        Mutex::Lock<PIPE_V>(STATE_IO_MUTEX[stateIoBuffer]);
                        CastFp32BankToB16Vf<stateType>(
                            (__ubuf__ stateType *)stateBanks_[scratchBank].GetPhyAddr(),
                            (__ubuf__ float *)stateBanks_[liveBank].GetPhyAddr());
                        PipeBarrier<PIPE_V>();
                        LocalTensor<uint16_t> scratchB16 =
                            stateBanks_[scratchBank].template ReinterpretCast<uint16_t>();
                        LocalTensor<uint16_t> stateIoB16 =
                            stateIo_[stateIoBuffer].template ReinterpretCast<uint16_t>();
                        Transpose128x128B16(stateIoB16, scratchB16);
                        PipeBarrier<PIPE_V>();
                        Mutex::Unlock<PIPE_V>(STATE_IO_MUTEX[stateIoBuffer]);
                        Mutex::Unlock<PIPE_V>(STATE_MUTEX[scratchBank]);
                        Mutex::Lock<PIPE_MTE3>(STATE_IO_MUTEX[stateIoBuffer]);
                        CopyStateOut(liveBank, stateIoBuffer, outputSlot, task.head, 0U);
                        Mutex::Unlock<PIPE_MTE3>(STATE_IO_MUTEX[stateIoBuffer]);
                        stateIoPhase ^= 1U;
                    }
                }
                runStart = static_cast<uint16_t>(runEnd + 1U);
            }

            Mutex::Unlock<PIPE_V>(INPUT_MUTEX[inputBuffer]);
            Mutex::Unlock<PIPE_V>(OUTPUT_MUTEX[outputBuffer]);
            Mutex::Lock<PIPE_MTE3>(OUTPUT_MUTEX[outputBuffer]);
            CopyAttnOut(outputBuffer, start, rows, task.head, task.vOffset);
            Mutex::Unlock<PIPE_MTE3>(OUTPUT_MUTEX[outputBuffer]);
        }
        Mutex::Unlock<PIPE_V>(STATE_MUTEX[liveBank]);
        bufferPhase = (bufferPhase + tileIndex) & 1U;
    }

    template <bool HAS_G>
    __aicore__ inline void ProcessMultiTokenHead(
        const TaskInfo &task, uint32_t initialBank,
        const TaskInfo &nextTask, uint32_t &nextInitialBank,
        bool hasNextTask, uint32_t &bufferPhase,
        uint32_t &stateIoPhase)
    {
        float aLog = 0.0f;
        float dtBias = 0.0f;
        LoadHeadGateScalars(task.head, aLog, dtBias);
        const uint64_t baseMetaOffset = StateMetadataOffset(task.batch, task.seq0, task.seq0);
        const int64_t tileSpan = static_cast<int64_t>(tokenTile_);
        uint32_t currentBank = initialBank;
        uint32_t tileIndex = 0;
        uint64_t prevSlot0 = INVALID_STATE_SLOT;
        uint64_t prevSlot1 = INVALID_STATE_SLOT;
        uint64_t prevSlot2 = INVALID_STATE_SLOT;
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
                const uint32_t srcBank = currentBank;
                uint32_t liveBank = currentBank;

                if constexpr (std::is_same<stateType, float>::value) {
                    liveBank = (currentBank + 1U) % STATE_BANKS;
                    const bool lockSrcBank = (tileIndex == 0U && runStart == 0U);
                    if (lockSrcBank) {
                        Mutex::Lock<PIPE_V>(STATE_MUTEX[srcBank]);
                    }
                    Mutex::Lock<PIPE_V>(STATE_MUTEX[liveBank]);
                    ComputeOne<HAS_G, false, true, false, false>(
                        inputBuffer, outputBuffer, runStart, srcBank, liveBank,
                        stateIoBuffer, aLog, dtBias);
                    if (runEnd > runStart) {
                        PipeBarrier<PIPE_V>();
                        ComputeMidRun<HAS_G>(
                            inputBuffer, outputBuffer,
                            static_cast<uint16_t>(runStart + 1U),
                            static_cast<uint16_t>(runEnd - runStart),
                            liveBank, aLog, dtBias);
                    }
                    Mutex::Unlock<PIPE_V>(STATE_MUTEX[liveBank]);
                    if (lockSrcBank) {
                        Mutex::Unlock<PIPE_V>(STATE_MUTEX[srcBank]);
                    }
                } else {
                    const bool isInitialRun = (tileIndex == 0U && runStart == 0U);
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
                                ComputeOne<HAS_G, true, true, true, false>(
                                    inputBuffer, outputBuffer, 0, srcBank, liveBank,
                                    stateIoBuffer, aLog, dtBias);
                            } else {
                                ComputeOne<HAS_G, true, true, false, false>(
                                    inputBuffer, outputBuffer, 0, srcBank, liveBank,
                                    stateIoBuffer, aLog, dtBias);
                            }
                            nextToken = static_cast<uint16_t>(runEnd + 1U);
                        } else {
                            ComputeOne<HAS_G, true, true, false, false>(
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
                            ComputeMidRun<HAS_G>(
                                inputBuffer, outputBuffer, nextToken, midCount,
                                liveBank, aLog, dtBias);
                            prevEmitted = true;
                        }
                        if (storeCheckpoint) {
                            if (prevEmitted) {
                                PipeBarrier<PIPE_V>();
                            }
                            if (isLastToken) {
                                ComputeOne<HAS_G, false, false, true, false>(
                                    inputBuffer, outputBuffer, runEnd, liveBank, liveBank,
                                    stateIoBuffer, aLog, dtBias);
                            } else {
                                ComputeOne<HAS_G, false, true, true, false>(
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
                    uint32_t candidate = (liveBank + 1U) % STATE_BANKS;
                    if (candidate == srcBank) {
                        candidate = (candidate + 1U) % STATE_BANKS;
                    }
                    nextInitialBank = candidate;
                    Mutex::Lock<PIPE_V>(STATE_MUTEX[nextInitialBank]);
                    Mutex::Unlock<PIPE_V>(STATE_MUTEX[nextInitialBank]);
                    CopyInitialState(nextTask, nextInitialBank);
                }
                if constexpr (!std::is_same<stateType, float>::value) {
                    (void)prevSlot0;
                    (void)prevSlot1;
                    (void)prevSlot2;
                    if (storeCheckpoint) {
                        Mutex::Lock<PIPE_MTE3>(STATE_IO_MUTEX[stateIoBuffer]);
                        CopyStateOut(liveBank, stateIoBuffer, outputSlot, task.head, task.vOffset);
                        Mutex::Unlock<PIPE_MTE3>(STATE_IO_MUTEX[stateIoBuffer]);
                        stateIoPhase ^= 1U;
                    }
                } else {
                    if (storeCheckpoint) {
                        if (outputSlot == prevSlot0 || outputSlot == prevSlot1 ||
                            outputSlot == prevSlot2) {
                            PipeBarrier<PIPE_MTE3>();
                            prevSlot1 = INVALID_STATE_SLOT;
                            prevSlot2 = INVALID_STATE_SLOT;
                        } else {
                            prevSlot2 = prevSlot1;
                            prevSlot1 = prevSlot0;
                        }
                        prevSlot0 = outputSlot;
                        Mutex::Lock<PIPE_MTE3>(STATE_MUTEX[liveBank]);
                        CopyStateOut(liveBank, stateIoBuffer, outputSlot, task.head, task.vOffset);
                        Mutex::Unlock<PIPE_MTE3>(STATE_MUTEX[liveBank]);
                    } else {
                        prevSlot2 = prevSlot1;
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
    LocalTensor<float> scratchKey_;
    LocalTensor<float> scratchQuery_;
    LocalTensor<float> scratchDecayKey_;
    LocalTensor<float> scratchOut_;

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
    bool useGateInKernel_;
    uint32_t vfFlags_;
    float scale_;
    uint64_t blockIdx_;
};

} // namespace RecurrentGatedDeltaRuleV2

#endif // RECURRENT_GATED_DELTA_RULE_ARCH92_H
