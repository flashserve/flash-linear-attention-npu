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

constexpr uint32_t TOKEN_TILE = 4;
constexpr uint32_t INPUT_BUFFERS = 2;
constexpr uint32_t STATE_BANKS = 3;
constexpr uint32_t STATE_IO_BUFFERS = 2;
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

constexpr uint32_t RGDR_VF_HAS_G = 1U << 0;
constexpr uint32_t RGDR_VF_NORM_QK = 1U << 1;
constexpr uint32_t RGDR_VF_RAW_GATE = 1U << 2;
constexpr uint32_t RGDR_VF_BETA_SIGMOID = 1U << 3;
constexpr uint32_t RGDR_VF_ALLOW_NEG = 1U << 4;
constexpr uint32_t RGDR_VF_WRITE_FP32_STATE = 1U << 5;
constexpr uint32_t RGDR_VF_WRITE_BF16_STATE = 1U << 6;

template <typename inType, typename outType, typename stateType,
          typename gType, typename betaType, bool INITIAL_STATE>
__simd_vf__ inline void RecurrentGatedDeltaRuleVf(
    __ubuf__ float *stateOut, __ubuf__ float *stateIn,
    __ubuf__ stateType *stateIo,
    __ubuf__ inType *keyRaw, __ubuf__ inType *queryRaw, __ubuf__ inType *valueRaw,
    __ubuf__ gType *gRaw, __ubuf__ betaType *betaRaw,
    __ubuf__ outType *output, __ubuf__ float *outputScratch,
    float scale, float aLog, float dtBias, uint32_t vfFlags)
{
    const bool hasG = (vfFlags & RGDR_VF_HAS_G) != 0U;
    const bool normalizeQk = (vfFlags & RGDR_VF_NORM_QK) != 0U;
    const bool rawGate = (vfFlags & RGDR_VF_RAW_GATE) != 0U;
    const bool betaSigmoid = (vfFlags & RGDR_VF_BETA_SIGMOID) != 0U;
    const bool allowNegative = (vfFlags & RGDR_VF_ALLOW_NEG) != 0U;
    const bool writeFp32State = (vfFlags & RGDR_VF_WRITE_FP32_STATE) != 0U;
    const bool writeBf16State = (vfFlags & RGDR_VF_WRITE_BF16_STATE) != 0U;

    MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskFirst = CreateMask<float, MaskPattern::VL1>();

    RegTensor<inType> keyPacked;
    RegTensor<inType> queryPacked;
    RegTensor<inType> valuePacked;
    RegTensor<inType> valuePackedNext;
    RegTensor<gType> gPacked;
    RegTensor<betaType> betaPacked;
    RegTensor<stateType> statePacked;
    RegTensor<stateType> statePackedNext;
    RegTensor<outType> outputPacked;
    RegTensor<float> key0;
    RegTensor<float> key1;
    RegTensor<float> updateKey0;
    RegTensor<float> updateKey1;
    RegTensor<float> query0;
    RegTensor<float> query1;
    RegTensor<float> state0;
    RegTensor<float> state1;
    RegTensor<float> state2;
    RegTensor<float> state3;
    RegTensor<float> value;
    RegTensor<float> valueNext;
    RegTensor<float> scalarGate;
    RegTensor<float> beta;
    RegTensor<float> one;
    RegTensor<float> queryWork;
    RegTensor<float> keyWork;
    RegTensor<float> queryNorm;
    RegTensor<float> keyNorm;
    RegTensor<float> queryInvNorm;
    RegTensor<float> keyInvNorm;
    RegTensor<float> expA;
    RegTensor<float> dot0;
    RegTensor<float> dot1;
    RegTensor<float> dot;
    RegTensor<float> dotNext;
    RegTensor<float> delta;
    RegTensor<float> deltaNext;
    RegTensor<float> out0;
    RegTensor<float> out1;
    RegTensor<float> out2;
    RegTensor<float> outSum;
    RegTensor<float> outSumNext;
    UnalignRegForStore outputStore;
    __ubuf__ float *outputFloatAddr = outputScratch;
    __ubuf__ outType *outputAddr = output;
    uint32_t rowOffset = 0;
    uint16_t row = 0;

    LoadAlign<inType, LoadDist::DIST_NORM>(keyPacked, keyRaw);
    LoadAlign<inType, LoadDist::DIST_NORM>(queryPacked, queryRaw);
    Cast<float, inType, B16_TO_FP32_ZERO>(key0, keyPacked, maskB16);
    Cast<float, inType, B16_TO_FP32_ZERO>(query0, queryPacked, maskB16);
    Cast<float, inType, B16_TO_FP32_ONE>(key1, keyPacked, maskB16);
    Cast<float, inType, B16_TO_FP32_ONE>(query1, queryPacked, maskB16);

    Duplicate(one, 1.0f, maskFp32);
    if (normalizeQk) {
        Mul(dot0, query0, query0, maskFp32);
        Mul(out0, key0, key0, maskFp32);
        Mul(dot1, query1, query1, maskFp32);
        Mul(out1, key1, key1, maskFp32);
        Add(queryWork, dot0, dot1, maskFp32);
        Add(keyWork, out0, out1, maskFp32);
        ReduceSum(queryNorm, queryWork, maskFp32);
        ReduceSum(keyNorm, keyWork, maskFp32);
        Adds(queryNorm, queryNorm, 1.0e-6f, maskFirst);
        Adds(keyNorm, keyNorm, 1.0e-6f, maskFirst);
        Sqrt(queryNorm, queryNorm, maskFirst);
        Sqrt(keyNorm, keyNorm, maskFirst);
        Div(queryInvNorm, one, queryNorm, maskFirst);
        Div(keyInvNorm, one, keyNorm, maskFirst);
        Duplicate(queryWork, queryInvNorm, maskFp32);
        Duplicate(keyWork, keyInvNorm, maskFp32);
        Mul(query0, query0, queryWork, maskFp32);
        Mul(key0, key0, keyWork, maskFp32);
        Mul(query1, query1, queryWork, maskFp32);
        Mul(key1, key1, keyWork, maskFp32);
    }
    Muls(query0, query0, scale, maskFp32);
    Muls(query1, query1, scale, maskFp32);

    if (hasG) {
        if constexpr (std::is_same<gType, float>::value) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scalarGate, gRaw);
        } else {
            LoadAlign<gType, LoadDist::DIST_BRC_B16>(gPacked, gRaw);
            Cast<float, gType, B16_TO_FP32_ZERO>(scalarGate, gPacked, maskB16);
        }
    }

    if constexpr (std::is_same<betaType, float>::value) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(beta, betaRaw);
    } else {
        LoadAlign<betaType, LoadDist::DIST_BRC_B16>(betaPacked, betaRaw);
        Cast<float, betaType, B16_TO_FP32_ZERO>(beta, betaPacked, maskB16);
    }

    if (hasG && rawGate) {
        Adds(scalarGate, scalarGate, dtBias, maskFp32);
    }
    if (betaSigmoid) {
        Muls(beta, beta, -1.0f, maskFp32);
    }
    if (hasG && rawGate) {
        Duplicate(expA, aLog, maskFp32);
    }
    if (hasG && !rawGate) {
        Exp(scalarGate, scalarGate, maskFp32);
    }
    if (hasG && rawGate) {
        Exp(expA, expA, maskFp32);
    }
    if (betaSigmoid) {
        Exp(beta, beta, maskFp32);
    }
    if (hasG && rawGate) {
        Exp(queryWork, scalarGate, maskFp32);
    }
    if (betaSigmoid) {
        Adds(beta, beta, 1.0f, maskFp32);
    }
    if (hasG && rawGate) {
        Adds(queryWork, queryWork, 1.0f, maskFp32);
    }
    if (betaSigmoid) {
        Div(beta, one, beta, maskFp32);
    }
    if (hasG && rawGate) {
        Ln(queryWork, queryWork, maskFp32);
    }
    if (betaSigmoid && allowNegative) {
        Muls(beta, beta, 2.0f, maskFp32);
    }
    if (hasG && rawGate) {
        Mul(scalarGate, queryWork, expA, maskFp32);
        Muls(scalarGate, scalarGate, -1.0f, maskFp32);
        Exp(scalarGate, scalarGate, maskFp32);
    }
    Mul(updateKey0, key0, beta, maskFp32);
    Mul(updateKey1, key1, beta, maskFp32);

    for (row = 0; row < REQUIRED_DIM; row += 2) {
        rowOffset = static_cast<uint32_t>(row) * REQUIRED_DIM;
        if constexpr (INITIAL_STATE && !std::is_same<stateType, float>::value) {
            __ubuf__ stateType *initialState = (__ubuf__ stateType *)stateIn;
            LoadAlign<stateType, LoadDist::DIST_NORM>(statePacked, initialState + rowOffset);
            LoadAlign<stateType, LoadDist::DIST_NORM>(
                statePackedNext, initialState + rowOffset + REQUIRED_DIM);
            Cast<float, stateType, B16_TO_FP32_ZERO>(state0, statePacked, maskB16);
            Cast<float, stateType, B16_TO_FP32_ONE>(state1, statePacked, maskB16);
            Cast<float, stateType, B16_TO_FP32_ZERO>(state2, statePackedNext, maskB16);
            Cast<float, stateType, B16_TO_FP32_ONE>(state3, statePackedNext, maskB16);
        } else {
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(state0, state1, stateIn + rowOffset);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
                state2, state3, stateIn + rowOffset + REQUIRED_DIM);
        }
        LoadAlign<inType, LoadDist::DIST_BRC_B16>(valuePacked, valueRaw + row);
        LoadAlign<inType, LoadDist::DIST_BRC_B16>(valuePackedNext, valueRaw + row + 1);

        if (hasG) {
            Mul(state0, state0, scalarGate, maskFp32);
            Mul(state2, state2, scalarGate, maskFp32);
            Mul(state1, state1, scalarGate, maskFp32);
            Mul(state3, state3, scalarGate, maskFp32);
        }

        Cast<float, inType, B16_TO_FP32_ZERO>(value, valuePacked, maskB16);
        Cast<float, inType, B16_TO_FP32_ZERO>(valueNext, valuePackedNext, maskB16);
        Mul(dot0, state0, key0, maskFp32);
        Mul(out0, state2, key0, maskFp32);
        MulAddDst(dot0, state1, key1, maskFp32);
        MulAddDst(out0, state3, key1, maskFp32);
        ReduceSum(dot, dot0, maskFp32);
        ReduceSum(dotNext, out0, maskFp32);
        Duplicate(dot, dot, maskFp32);
        Duplicate(dotNext, dotNext, maskFp32);

        Sub(delta, value, dot, maskFp32);
        Sub(deltaNext, valueNext, dotNext, maskFp32);
        MulAddDst(state0, delta, updateKey0, maskFp32);
        MulAddDst(state2, deltaNext, updateKey0, maskFp32);
        MulAddDst(state1, delta, updateKey1, maskFp32);
        MulAddDst(state3, deltaNext, updateKey1, maskFp32);

        Mul(out0, state0, query0, maskFp32);
        Mul(out2, state2, query0, maskFp32);
        MulAddDst(out0, state1, query1, maskFp32);
        MulAddDst(out2, state3, query1, maskFp32);
        ReduceSum(outSum, out0, maskFp32);
        ReduceSum(outSumNext, out2, maskFp32);

        if constexpr (std::is_same<stateType, float>::value) {
            (void)writeFp32State;
            (void)writeBf16State;
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(
                stateOut + rowOffset, state0, state1, maskFp32);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(
                stateOut + rowOffset + REQUIRED_DIM, state2, state3, maskFp32);
        } else {
            if (writeFp32State) {
                StoreAlign<float, StoreDist::DIST_INTLV_B32>(
                    stateOut + rowOffset, state0, state1, maskFp32);
                StoreAlign<float, StoreDist::DIST_INTLV_B32>(
                    stateOut + rowOffset + REQUIRED_DIM, state2, state3, maskFp32);
            }
            if (writeBf16State) {
                Cast<stateType, float, FP32_TO_B16_ONE>(statePacked, state1, maskFp32);
                Cast<stateType, float, FP32_TO_B16_ZERO>(statePacked, state0, maskFp32);
                StoreAlign(stateIo + rowOffset, statePacked, maskB16);
                Cast<stateType, float, FP32_TO_B16_ONE>(statePackedNext, state3, maskFp32);
                Cast<stateType, float, FP32_TO_B16_ZERO>(statePackedNext, state2, maskFp32);
                StoreAlign(stateIo + rowOffset + REQUIRED_DIM, statePackedNext, maskB16);
            }
        }
        if constexpr (std::is_same<outType, float>::value) {
            (void)outputFloatAddr;
            StoreUnAlign(outputAddr, outSum, outputStore, 1);
            StoreUnAlign(outputAddr, outSumNext, outputStore, 1);
        } else {
            StoreUnAlign(outputFloatAddr, outSum, outputStore, 1);
            StoreUnAlign(outputFloatAddr, outSumNext, outputStore, 1);
        }
    }
    if constexpr (std::is_same<outType, float>::value) {
        StoreUnAlignPost(outputAddr, outputStore, 0);
    } else {
        StoreUnAlignPost(outputFloatAddr, outputStore, 0);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(out0, out1, outputScratch);
        Cast<outType, float, FP32_TO_B16_ONE>(outputPacked, out1, maskFp32);
        Cast<outType, float, FP32_TO_B16_ZERO>(outputPacked, out0, maskFp32);
        StoreAlign(outputAddr, outputPacked, maskB16);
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
        B_ = tilingData->b;
        T_ = tilingData->t;
        NK_ = tilingData->nk;
        NV_ = tilingData->nv;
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
        vfFlags_ = (hasG_ || useGateInKernel_ ? RGDR_VF_HAS_G : 0U) |
                   (tilingData->useQkL2NormInKernel != 0 ? RGDR_VF_NORM_QK : 0U) |
                   (useGateInKernel_ ? RGDR_VF_RAW_GATE : 0U) |
                   (useBetaSigmoid ? RGDR_VF_BETA_SIGMOID : 0U) |
                   (useBetaSigmoid && tilingData->allowNegEigval != 0 ? RGDR_VF_ALLOW_NEG : 0U);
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
        const uint64_t taskNum = static_cast<uint64_t>(B_) * NV_;
        const uint64_t taskStride = GetBlockNum();
        if (blockIdx_ >= taskNum) {
            return;
        }
        uint64_t taskIdx = blockIdx_;
        uint64_t curBatch = taskIdx / NV_;
        uint32_t curHead = static_cast<uint32_t>(taskIdx - curBatch * NV_);
        const uint64_t strideBatch = taskStride / NV_;
        const uint32_t strideHead = static_cast<uint32_t>(taskStride - strideBatch * NV_);

        TaskInfo task{};
        TaskInfo nextTask{};
        if (!PrepareNextTask(taskIdx, curBatch, curHead, taskNum, taskStride,
                             strideBatch, strideHead, task)) {
            return;
        }

        uint32_t initialBank = 0;
        uint32_t bufferPhase = 0;
        uint32_t stateIoPhase = 0;
        bool inputReady = false;
        CopyInitialState(task, initialBank);
        while (true) {
            const bool hasNextTask = PrepareNextTask(
                taskIdx, curBatch, curHead, taskNum, taskStride,
                strideBatch, strideHead, nextTask);
            const uint32_t nextInitialBank = hasNextTask ?
                NextInitialBank(initialBank, static_cast<uint32_t>(task.seq1 - task.seq0)) : 0;
            ProcessHead(task, initialBank, nextTask, nextInitialBank, hasNextTask,
                        bufferPhase, stateIoPhase, inputReady);
            if (!hasNextTask) {
                return;
            }
            task = nextTask;
            initialBank = nextInitialBank;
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
    };

    __aicore__ inline void InitBuffers()
    {
        uint32_t offset = 0;
        constexpr uint32_t stateElements = REQUIRED_DIM * REQUIRED_DIM;
        constexpr uint32_t stateBytes = stateElements * sizeof(float);
        constexpr uint32_t qkvElements = TOKEN_TILE * REQUIRED_DIM;
        constexpr uint32_t scalarBytes = TOKEN_TILE * DATA_BLOCK_BYTES;
        constexpr uint32_t outputElements = TOKEN_TILE * REQUIRED_DIM;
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
        outputScratch_ = LocalTensor<float>(TPosition::VECCALC, offset, REQUIRED_DIM);
    }

    __aicore__ inline uint32_t NextInitialBank(uint32_t initialBank, uint32_t tokenCount) const
    {
        if (tokenCount == 1) {
            return (initialBank + STATE_BANKS - 1U) % STATE_BANKS;
        }
        return (initialBank + tokenCount - 2U) % STATE_BANKS;
    }

    __aicore__ inline bool PrepareNextTask(uint64_t &taskIdx, uint64_t &curBatch, uint32_t &curHead,
                                           uint64_t taskNum, uint64_t taskStride,
                                           uint64_t strideBatch, uint32_t strideHead,
                                           TaskInfo &task)
    {
        while (taskIdx < taskNum) {
            const uint64_t batch = curBatch;
            const uint32_t head = curHead;
            taskIdx += taskStride;
            curBatch += strideBatch;
            curHead += strideHead;
            if (curHead >= NV_) {
                curHead -= NV_;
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
            const uint64_t qkHead = qkGroupShift_ != 0xFFU ?
                static_cast<uint64_t>(head >> qkGroupShift_) :
                static_cast<uint64_t>(head / qkGroupSize_);
            task = {batch, static_cast<uint64_t>(head), qkHead, stateSlot, seq0, seq1};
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

    __aicore__ inline uint64_t LoadStateSlot(uint64_t batch, int64_t seq0, int64_t token) const
    {
        const int64_t slot = static_cast<int64_t>(
            stateIndicesInt32Gm_.GetValue(StateMetadataOffset(batch, seq0, token)));
        return slot >= 0 && slot < static_cast<int64_t>(stateCapacity_) ?
               static_cast<uint64_t>(slot) : INVALID_STATE_SLOT;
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
        constexpr uint32_t stateElements = static_cast<uint32_t>(REQUIRED_DIM) * REQUIRED_DIM;
        const uint64_t stateOffset = stateInStride0_ * task.stateSlot + stateInStride1_ * task.head;
        LocalTensor<stateType> stateInput = stateBanks_[bank].template ReinterpretCast<stateType>();
        const bool dense = (stateInStride2_ == REQUIRED_DIM);
        const DataCopyExtParams params{
            static_cast<uint16_t>(dense ? 1U : REQUIRED_DIM),
            static_cast<uint32_t>((dense ? stateElements : static_cast<uint32_t>(REQUIRED_DIM)) * sizeof(stateType)),
            static_cast<uint32_t>(dense ? 0U : (stateInStride2_ - REQUIRED_DIM) * sizeof(stateType)), 0, 0};
        const DataCopyPadExtParams<stateType> pad{false, 0, 0, static_cast<stateType>(0)};
        Mutex::Lock<PIPE_MTE2>(STATE_MUTEX[bank]);
        DataCopyPad(stateInput, initStateGm_[stateOffset], params, pad);
        Mutex::Unlock<PIPE_MTE2>(STATE_MUTEX[bank]);
    }

    __aicore__ inline void PrefetchInitialState(const TaskInfo &task, uint32_t bank)
    {
        Mutex::Lock<PIPE_V>(STATE_MUTEX[bank]);
        Mutex::Unlock<PIPE_V>(STATE_MUTEX[bank]);
        CopyInitialState(task, bank);
    }

    __aicore__ inline void CopyQkvRows(LocalTensor<inType> &dst, GlobalTensor<inType> &src,
                                       uint64_t baseOffset, uint64_t tokenStride, uint16_t rows)
    {
        DataCopyExtParams params{rows, REQUIRED_DIM * sizeof(inType),
                                 static_cast<uint32_t>((tokenStride - REQUIRED_DIM) * sizeof(inType)),
                                 0, 0};
        DataCopyPadExtParams<inType> pad{false, 0, 0, static_cast<inType>(0)};
        DataCopyPad(dst, src[baseOffset], params, pad);
    }

    __aicore__ inline void CopyInputTile(uint32_t buffer, int64_t start, int64_t end,
                                         uint64_t qkHead, uint64_t valueHead)
    {
        const uint16_t rows = static_cast<uint16_t>(end - start);
        const uint64_t qOffset = static_cast<uint64_t>(start) * queryTokenStride_ +
                                 qkHead * queryHeadStride_;
        const uint64_t kOffset = static_cast<uint64_t>(start) * keyTokenStride_ +
                                 qkHead * keyHeadStride_;
        const uint64_t vOffset = static_cast<uint64_t>(start) * valueTokenStride_ +
                                 valueHead * valueHeadStride_;
        Mutex::Lock<PIPE_MTE2>(INPUT_MUTEX[buffer]);
        CopyQkvRows(qTile_[buffer], queryGm_, qOffset, queryTokenStride_, rows);
        CopyQkvRows(kTile_[buffer], keyGm_, kOffset, keyTokenStride_, rows);
        CopyQkvRows(vTile_[buffer], valueGm_, vOffset, valueTokenStride_, rows);

        const uint64_t scalarOffset = static_cast<uint64_t>(start) * NV_ + valueHead;
        if (hasG_) {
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

    __aicore__ inline void CopyFirstInputTile(const TaskInfo &task, uint32_t buffer)
    {
        const int64_t end = task.seq0 + TOKEN_TILE < task.seq1 ?
                            task.seq0 + TOKEN_TILE : task.seq1;
        CopyInputTile(buffer, task.seq0, end, task.qkHead, task.head);
    }

    template <bool INITIAL_STATE>
    __aicore__ inline void ComputeOne(uint32_t inputBuffer, uint32_t outputBuffer,
                                      uint16_t token, uint32_t srcBank, uint32_t dstBank,
                                      uint32_t stateIoBuffer,
                                      float aLog, float dtBias, uint32_t tokenVfFlags)
    {
        constexpr uint32_t gStride = DATA_BLOCK_BYTES / sizeof(gType);
        constexpr uint32_t betaStride = DATA_BLOCK_BYTES / sizeof(betaType);
        __ubuf__ stateType *stateIoAddr;
        if constexpr (std::is_same<stateType, float>::value) {
            stateIoAddr = (__ubuf__ stateType *)stateBanks_[dstBank].GetPhyAddr();
        } else {
            stateIoAddr = (__ubuf__ stateType *)stateIo_[stateIoBuffer].GetPhyAddr();
        }
        RecurrentGatedDeltaRuleVf<inType, outType, stateType, gType, betaType, INITIAL_STATE>(
            (__ubuf__ float *)stateBanks_[dstBank].GetPhyAddr(),
            (__ubuf__ float *)stateBanks_[srcBank].GetPhyAddr(),
            stateIoAddr,
            (__ubuf__ inType *)kTile_[inputBuffer][token * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ inType *)qTile_[inputBuffer][token * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ inType *)vTile_[inputBuffer][token * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ gType *)gTile_[inputBuffer][token * gStride].GetPhyAddr(),
            (__ubuf__ betaType *)betaTile_[inputBuffer][token * betaStride].GetPhyAddr(),
            (__ubuf__ outType *)attnTileOut_[outputBuffer][token * REQUIRED_DIM].GetPhyAddr(),
            (__ubuf__ float *)outputScratch_.GetPhyAddr(),
            scale_, aLog, dtBias, tokenVfFlags);
    }

    __aicore__ inline void CopyStateOut(uint32_t bank, uint32_t stateIoBuffer,
                                        uint64_t stateSlot, uint64_t head)
    {
        constexpr uint32_t stateElements = static_cast<uint32_t>(REQUIRED_DIM) * REQUIRED_DIM;
        const uint64_t offset = stateOutStride0_ * stateSlot + stateOutStride1_ * head;
        const bool dense = (stateOutStride2_ == REQUIRED_DIM);
        const DataCopyExtParams params{
            static_cast<uint16_t>(dense ? 1U : REQUIRED_DIM),
            static_cast<uint32_t>((dense ? stateElements : static_cast<uint32_t>(REQUIRED_DIM)) * sizeof(stateType)),
            0,
            static_cast<uint32_t>(dense ? 0U : (stateOutStride2_ - REQUIRED_DIM) * sizeof(stateType)), 0};
        if constexpr (std::is_same<stateType, float>::value) {
            DataCopyPad(finalStateGm_[offset], stateBanks_[bank], params);
        } else {
            DataCopyPad(finalStateGm_[offset], stateIo_[stateIoBuffer], params);
        }
    }

    __aicore__ inline void CopyAttnOut(uint32_t buffer, int64_t start, uint16_t rows, uint64_t head)
    {
        const uint64_t offset = (static_cast<uint64_t>(start) * NV_ + head) * REQUIRED_DIM;
        DataCopyExtParams params{rows, REQUIRED_DIM * sizeof(outType), 0,
                                 static_cast<uint32_t>((NV_ - 1) * REQUIRED_DIM * sizeof(outType)), 0};
        DataCopyPad(attnOutGm_[offset], attnTileOut_[buffer], params);
    }

    __aicore__ inline void ProcessHead(const TaskInfo &task, uint32_t initialBank,
                                       const TaskInfo &nextTask, uint32_t nextInitialBank,
                                       bool hasNextTask, uint32_t &bufferPhase,
                                       uint32_t &stateIoPhase, bool &inputReady)
    {
        if (!inputReady) {
            CopyFirstInputTile(task, bufferPhase);
        }
        inputReady = false;
        Mutex::Lock<PIPE_V>(STATE_MUTEX[initialBank]);
        Mutex::Unlock<PIPE_V>(STATE_MUTEX[initialBank]);

        const int64_t tokenCount = task.seq1 - task.seq0;
        if (hasNextTask && tokenCount == 1) {
            PrefetchInitialState(nextTask, nextInitialBank);
            CopyFirstInputTile(nextTask, bufferPhase ^ 1U);
            inputReady = true;
        }
        const float aLog = useGateInKernel_ ? aLogGm_.GetValue(task.head) : 0.0f;
        const float dtBias = useGateInKernel_ && hasDtBias_ ? dtBiasGm_.GetValue(task.head) : 0.0f;
        const int64_t prefetchToken = task.seq1 - (tokenCount > 1 ? 2 : 1);
        uint32_t currentBank = initialBank;
        uint32_t tileIndex = 0;
        uint64_t curSlot = hasAcceptedTokens_ ?
            LoadStateSlot(task.batch, task.seq0, task.seq0) : task.stateSlot;
        uint64_t prevSlot0 = INVALID_STATE_SLOT;
        uint64_t prevSlot1 = INVALID_STATE_SLOT;
        for (int64_t start = task.seq0; start < task.seq1; start += TOKEN_TILE, ++tileIndex) {
            const int64_t end = start + TOKEN_TILE < task.seq1 ? start + TOKEN_TILE : task.seq1;
            const uint16_t rows = static_cast<uint16_t>(end - start);
            const uint32_t inputBuffer = (bufferPhase + tileIndex) & 1U;
            const uint32_t outputBuffer = (bufferPhase + tileIndex) & 1U;
            Mutex::Lock<PIPE_V>(INPUT_MUTEX[inputBuffer]);
            Mutex::Lock<PIPE_V>(OUTPUT_MUTEX[outputBuffer]);

            for (uint16_t token = 0; token < rows; ++token) {
                const int64_t seqIndex = start + token;
                const uint64_t outputSlot = curSlot;
                const bool isLastToken = (seqIndex + 1) == task.seq1;
                const uint64_t nextSlot = isLastToken ?
                    INVALID_STATE_SLOT : LoadStateSlot(task.batch, task.seq0, seqIndex + 1);
                curSlot = nextSlot;
                // Lossless adjacent-slot folding & sentinel skip: skip checkpoint cast
                // and MTE3 store when outputSlot is a padding sentinel (-1 / out-of-range)
                // or when the immediately following token overwrites the same physical slot.
                const bool storeCheckpoint = (outputSlot != INVALID_STATE_SLOT) &&
                                             (isLastToken || (nextSlot != outputSlot));
                const uint32_t nextBank = (currentBank + 1U) % STATE_BANKS;
                // Persistent phase across emitted checkpoints ensures T=1 and odd-emit
                // tasks alternate between stateIo_[0] and stateIo_[1] for V/MTE3 overlap.
                const uint32_t stateIoBuffer = stateIoPhase;
                const uint32_t tokenVfFlags = vfFlags_ |
                    (!isLastToken ? RGDR_VF_WRITE_FP32_STATE : 0U) |
                    (storeCheckpoint ? RGDR_VF_WRITE_BF16_STATE : 0U);
                Mutex::Lock<PIPE_V>(STATE_MUTEX[nextBank]);
                if constexpr (std::is_same<stateType, float>::value) {
                    ComputeOne<false>(inputBuffer, outputBuffer, token, currentBank, nextBank,
                                      stateIoBuffer, aLog, dtBias, tokenVfFlags);
                } else {
                    if (storeCheckpoint) {
                        Mutex::Lock<PIPE_V>(STATE_IO_MUTEX[stateIoBuffer]);
                    }
                    if (tileIndex == 0 && token == 0) {
                        ComputeOne<true>(inputBuffer, outputBuffer, token, currentBank, nextBank,
                                         stateIoBuffer, aLog, dtBias, tokenVfFlags);
                    } else {
                        ComputeOne<false>(inputBuffer, outputBuffer, token, currentBank, nextBank,
                                          stateIoBuffer, aLog, dtBias, tokenVfFlags);
                    }
                    if (storeCheckpoint) {
                        Mutex::Unlock<PIPE_V>(STATE_IO_MUTEX[stateIoBuffer]);
                    }
                }
                Mutex::Unlock<PIPE_V>(STATE_MUTEX[nextBank]);
                if (hasNextTask && tokenCount > 1 && seqIndex == prefetchToken) {
                    PrefetchInitialState(nextTask, nextInitialBank);
                }
                if (token == 0 && end < task.seq1) {
                    const int64_t nextEnd = end + TOKEN_TILE < task.seq1 ?
                                            end + TOKEN_TILE : task.seq1;
                    CopyInputTile(inputBuffer ^ 1U, end, nextEnd, task.qkHead, task.head);
                } else if (token == 0 && hasNextTask && !inputReady) {
                    CopyFirstInputTile(nextTask, inputBuffer ^ 1U);
                    inputReady = true;
                }
                if constexpr (!std::is_same<stateType, float>::value) {
                    (void)prevSlot0;
                    (void)prevSlot1;
                    if (storeCheckpoint) {
                        Mutex::Lock<PIPE_MTE3>(STATE_IO_MUTEX[stateIoBuffer]);
                        CopyStateOut(nextBank, stateIoBuffer, outputSlot, task.head);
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
                        Mutex::Lock<PIPE_MTE3>(STATE_MUTEX[nextBank]);
                        CopyStateOut(nextBank, stateIoBuffer, outputSlot, task.head);
                        Mutex::Unlock<PIPE_MTE3>(STATE_MUTEX[nextBank]);
                    } else {
                        prevSlot1 = prevSlot0;
                        prevSlot0 = INVALID_STATE_SLOT;
                    }
                }
                currentBank = nextBank;
            }

            Mutex::Unlock<PIPE_V>(INPUT_MUTEX[inputBuffer]);
            Mutex::Unlock<PIPE_V>(OUTPUT_MUTEX[outputBuffer]);
            Mutex::Lock<PIPE_MTE3>(OUTPUT_MUTEX[outputBuffer]);
            CopyAttnOut(outputBuffer, start, rows, task.head);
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
    LocalTensor<float> outputScratch_;

    uint32_t B_;
    uint32_t T_;
    uint64_t seqBatch_;
    int64_t seqStart_;
    int64_t seqEnd_;
    bool seqValid_;
    uint32_t NK_;
    uint32_t NV_;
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
    uint32_t vfFlags_;
    bool hasAcceptedTokens_;
    bool hasG_;
    bool hasDtBias_;
    bool useGateInKernel_;
    float scale_;
    uint64_t blockIdx_;
};

} // namespace RecurrentGatedDeltaRuleV2

#endif // RECURRENT_GATED_DELTA_RULE_ARCH92_H
