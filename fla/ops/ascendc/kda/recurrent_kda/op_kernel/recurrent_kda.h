/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file recurrent_kda.h
 * \brief Single-kernel fused recurrent KDA implementation.
 */

#ifndef __RECURRENT_KDA_KERNEL_H_
#define __RECURRENT_KDA_KERNEL_H_

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "recurrent_kda_tiling_data.h"

namespace RecurrentKda {

using namespace matmul;
using namespace AscendC;
constexpr uint64_t BUFFER_NUM = 1;
constexpr uint64_t INPUT_BUFFER_NUM = 2;
constexpr uint32_t PACKED_INPUT_BUFFER_NUM = 2;
constexpr uint32_t MAX_OUT_BUFFER_NUM = 2;
// Input capacity per time window; logical sequences may contain more tokens.
constexpr uint64_t TOKEN_WINDOW = 8;
constexpr uint64_t BF16_NUM_PER_BLOCK = 16;
constexpr uint64_t FP32_NUM_PER_BLOCK = 8;
constexpr uint32_t REPEAT_LENTH = 64; // 256 bytes for float.
constexpr uint32_t MAX_REPEAT_TIME = 255;
constexpr uint32_t ADD_FOLD_REDUCE_MIN_K = 128;
constexpr uint64_t INVALID_STATE_SLOT = static_cast<uint64_t>(-1);
constexpr uint32_t STATE_TRANSPOSE_BLOCK = 16;
constexpr uint32_t DATA_BLOCK_BYTES = 32;
constexpr float QK_L2NORM_EPS = 1e-6f;

#ifndef RKDA_ENABLE_ADD_FOLD_REDUCE
#define RKDA_ENABLE_ADD_FOLD_REDUCE  1
#endif

struct RKDAInitParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR gate;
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

template <typename inType, typename outType, typename stateType>
class RKDA {
public:
    __aicore__ inline explicit RKDA(const RecurrentKdaTilingData *tilingData)
    {
        B_ = tilingData->b;
        T_ = tilingData->t;
        seqLen_ = tilingData->seqLen;
        NK_ = tilingData->nk;
        realK_ = tilingData->dk;
        NV_ = tilingData->nv;
        realV_ = tilingData->dv;
        stateCapacity_ = tilingData->sBlockNum;
        stateOutCapacity_ =
            (tilingData->stateOutCapacity > 0) ? tilingData->stateOutCapacity
                                               : (tilingData->tokenStateOutput == 1 ? tilingData->t : tilingData->sBlockNum);
        ssmStateLen_ = tilingData->ssmStateLen;
        ssmIndexStep_ = tilingData->ssmIndexStep > 1 ? tilingData->ssmIndexStep : 1;
        queryTokenStride_ = tilingData->queryTokenStride;
        queryHeadStride_ = tilingData->queryHeadStride;
        keyTokenStride_ = tilingData->keyTokenStride;
        keyHeadStride_ = tilingData->keyHeadStride;
        valueTokenStride_ = tilingData->valueTokenStride;
        valueHeadStride_ = tilingData->valueHeadStride;
        ssmStateStride_ = tilingData->ssmStateStride;
        stateInStride0_ = tilingData->stateInStride0;
        stateInStride1_ = tilingData->stateInStride1;
        stateInStride2_ = tilingData->stateInStride2;
        stateInStride3_ = tilingData->stateInStride3;
        stateOutStride0_ = tilingData->stateOutStride0;
        stateOutStride1_ = tilingData->stateOutStride1;
        stateOutStride2_ = tilingData->stateOutStride2;
        stateOutStride3_ = tilingData->stateOutStride3;
        scale_ = tilingData->scale;
        lowerBound_ = tilingData->lowerBound;
        hasCuSeqlens_ = (tilingData->hasCuSeqlens == 1);
        hasSsmStateIndices_ = (tilingData->hasSsmStateIndices == 1);
        hasAcceptedTokens_ = (tilingData->hasAcceptedTokens == 1);
        hasALog_ = (tilingData->hasALog == 1);
        hasDtBias_ = (tilingData->hasDtBias == 1);
        useQkL2norm_ = (tilingData->useQkL2norm == 1);
        useGateInKernel_ = (tilingData->useGateInKernel == 1);
        useBetaSigmoid_ = (tilingData->useBetaSigmoid == 1);
        allowNegEigval_ = (tilingData->allowNegEigval == 1);
        safeGate_ = (tilingData->safeGate == 1);
        stateVFirst_ = (tilingData->stateVFirst == 1);
        outputFinalState_ = (tilingData->outputFinalState == 1);
        inplaceFinalState_ = (tilingData->inplaceFinalState == 1);
        tokenStateOutput_ = (tilingData->tokenStateOutput == 1);
        shouldStoreState_ = (inplaceFinalState_ || outputFinalState_);
        needsPerTokenIndex_ = (inplaceFinalState_ || (!tokenStateOutput_ && outputFinalState_));
        gateDtype_ = tilingData->gateDtype;
        betaDtype_ = tilingData->betaDtype;
        cuSeqlensDtype_ = tilingData->cuSeqlensDtype;
        ssmStateIndicesDtype_ = tilingData->ssmStateIndicesDtype;
        acceptedTokensDtype_ = tilingData->acceptedTokensDtype;
        useAddFoldReduce_ = (RKDA_ENABLE_ADD_FOLD_REDUCE != 0);
        vStep_ = tilingData->vStep;
        vBlockNum_ = (tilingData->vBlockNum > 1U) ? tilingData->vBlockNum : 1U;
        curVBegin_ = 0U;
        curVEnd_ = realV_;
        nextVBegin_ = 0U;
        nextVEnd_ = realV_;
        stateOutBufferNum_ = (tilingData->stateOutBufferNum == MAX_OUT_BUFFER_NUM) ? MAX_OUT_BUFFER_NUM : BUFFER_NUM;
        attnOutBufferNum_ = (tilingData->attnOutBufferNum == MAX_OUT_BUFFER_NUM) ? MAX_OUT_BUFFER_NUM : BUFFER_NUM;
        restUbSize_ = tilingData->ubRestBytes;
        alignK_ = Ceil(tilingData->dk, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
        alignV_ = Ceil(tilingData->dv, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
        eventMte2ToVInitialized_ = false;
        eventVToMte2Initialized_ = false;
        eventVToSInitialized_ = false;
        eventVToMte3Initialized_ = false;
        eventMte3ToVInitialized_ = false;
    }

    __aicore__ inline void Init(const RKDAInitParams &initParams, TPipe *pipe)
    {
        uint64_t blockDim = GetBlockNum();
        blockIdx = GetBlockIdx();
        if (blockIdx >= blockDim) {
            return;
        }
        InitTaskRange(blockDim);
        pipe_ = pipe;
        SetGlobalTensors(initParams);
        InitLocalBuffers();
    }

    __aicore__ inline void SetGlobalTensors(const RKDAInitParams &initParams)
    {
        queryGm_.SetGlobalBuffer((__gm__ inType *)initParams.query, 0);
        keyGm_.SetGlobalBuffer((__gm__ inType *)initParams.key, 0);
        valueGm_.SetGlobalBuffer((__gm__ inType *)initParams.value, 0);
        gateFloatGm_.SetGlobalBuffer((__gm__ float *)initParams.gate, 0);
        gateBf16Gm_.SetGlobalBuffer((__gm__ bfloat16_t *)initParams.gate, 0);
        gateFp16Gm_.SetGlobalBuffer((__gm__ half *)initParams.gate, 0);
        betaFloatGm_.SetGlobalBuffer((__gm__ float *)initParams.beta, 0);
        betaBf16Gm_.SetGlobalBuffer((__gm__ bfloat16_t *)initParams.beta, 0);
        betaFp16Gm_.SetGlobalBuffer((__gm__ half *)initParams.beta, 0);
        initStateGm_.SetGlobalBuffer((__gm__ stateType *)initParams.initState, 0);
        cuSeqlensInt32Gm_.SetGlobalBuffer((__gm__ int32_t *)initParams.cuSeqlens, 0);
        cuSeqlensInt64Gm_.SetGlobalBuffer((__gm__ int64_t *)initParams.cuSeqlens, 0);
        ssmStateIndicesInt32Gm_.SetGlobalBuffer((__gm__ int32_t *)initParams.ssmStateIndices, 0);
        ssmStateIndicesInt64Gm_.SetGlobalBuffer((__gm__ int64_t *)initParams.ssmStateIndices, 0);
        aLogGm_.SetGlobalBuffer((__gm__ float *)initParams.aLog, 0);
        dtBiasGm_.SetGlobalBuffer((__gm__ float *)initParams.dtBias, 0);
        numAcceptedTokensInt32Gm_.SetGlobalBuffer((__gm__ int32_t *)initParams.numAcceptedTokens, 0);
        numAcceptedTokensInt64Gm_.SetGlobalBuffer((__gm__ int64_t *)initParams.numAcceptedTokens, 0);
        finalStateGm_.SetGlobalBuffer((__gm__ stateType *)initParams.finalState, 0);
        attnOutGm_.SetGlobalBuffer((__gm__ outType *)initParams.attnOut, 0);
    }

    __aicore__ inline void InitLocalBuffers()
    {
        uint32_t cubeSize = alignK_ * vStep_ * sizeof(float);
        uint32_t singleVSize = vStep_ * sizeof(float);
        uint32_t vSize = TOKEN_WINDOW * alignV_ * sizeof(float);
        uint32_t kSize = TOKEN_WINDOW * alignK_ * sizeof(float);
        uint32_t betaUbSize =
            Ceil(TOKEN_WINDOW * NV_, FP32_NUM_PER_BLOCK) * FP32_NUM_PER_BLOCK * sizeof(float);
        packedKOffset_ = TOKEN_WINDOW * alignK_;
        packedVOffset_ = 2 * packedKOffset_;
        packedGateOffset_ = packedVOffset_ + TOKEN_WINDOW * alignV_;
        uint32_t packedBytes =
            packedGateOffset_ * sizeof(inType) + TOKEN_WINDOW * alignK_ * sizeof(float);
        pipe_->InitBuffer(packedInQueue_, PACKED_INPUT_BUFFER_NUM, packedBytes);
        pipe_->InitBuffer(betaInQueue_, BUFFER_NUM, betaUbSize);
        pipe_->InitBuffer(stateInQueue_, INPUT_BUFFER_NUM, alignK_ * vStep_ * sizeof(stateType));
        pipe_->InitBuffer(stateOutQueue_, stateOutBufferNum_, alignK_ * vStep_ * sizeof(stateType));
        if (!stateVFirst_) {
            pipe_->InitBuffer(stateTransposeBuf_, alignK_ * vStep_ * sizeof(stateType));
        }
        pipe_->InitBuffer(attnOutQueue_, attnOutBufferNum_, vStep_ * sizeof(outType));
        pipe_->InitBuffer(tmpBuff, restUbSize_);
        pipe_->InitBuffer(scalarBuf_, 64);

        uint32_t buffOffset = 0;
        deltaInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(vStep_), buffOffset);
        buffOffset += singleVSize;
        attnInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(vStep_), buffOffset);
        buffOffset += singleVSize;
        vUbByteOffset_ = buffOffset;
        vInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(TOKEN_WINDOW * alignV_), buffOffset);
        buffOffset += vSize;
        qInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(TOKEN_WINDOW * alignK_), buffOffset);
        buffOffset += kSize;
        kInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(TOKEN_WINDOW * alignK_), buffOffset);
        buffOffset += kSize;
        stateInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(alignK_ * vStep_), buffOffset);
        buffOffset += cubeSize;
        broadTmpInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(alignK_ * vStep_), buffOffset);
        buffOffset += cubeSize;
        betaInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(betaUbSize / sizeof(float)), buffOffset);
        buffOffset += betaUbSize;
        gateInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(TOKEN_WINDOW * alignK_), buffOffset);

    }

    __aicore__ inline void SyncMte2ToV()
    {
        if (!eventMte2ToVInitialized_) {
            eventIdMte2ToV_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
            eventMte2ToVInitialized_ = true;
        }
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV_);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV_);
    }

    __aicore__ inline void SyncVToMte2()
    {
        if (!eventVToMte2Initialized_) {
            eventIdVToMte2_ = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();
            eventVToMte2Initialized_ = true;
        }
        SetFlag<HardEvent::V_MTE2>(eventIdVToMte2_);
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2_);
    }

    __aicore__ inline void SyncVToS()
    {
        if (!eventVToSInitialized_) {
            eventIdVToS_ = GetTPipePtr()->AllocEventID<HardEvent::V_S>();
            eventVToSInitialized_ = true;
        }
        SetFlag<HardEvent::V_S>(eventIdVToS_);
        WaitFlag<HardEvent::V_S>(eventIdVToS_);
    }

    __aicore__ inline void SyncVToMte3()
    {
        if (!eventVToMte3Initialized_) {
            eventIdVToMte3_ = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
            eventVToMte3Initialized_ = true;
        }
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
    }

    __aicore__ inline void SyncMte3ToV()
    {
        if (!eventMte3ToVInitialized_) {
            eventIdMte3ToV_ = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
            eventMte3ToVInitialized_ = true;
        }
        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV_);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV_);
    }

    __aicore__ inline void ReleaseEvents()
    {
        if (eventMte2ToVInitialized_) {
            GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(eventIdMte2ToV_);
            eventMte2ToVInitialized_ = false;
        }
        if (eventVToMte2Initialized_) {
            GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(eventIdVToMte2_);
            eventVToMte2Initialized_ = false;
        }
        if (eventVToSInitialized_) {
            GetTPipePtr()->ReleaseEventID<HardEvent::V_S>(eventIdVToS_);
            eventVToSInitialized_ = false;
        }
        if (eventVToMte3Initialized_) {
            GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(eventIdVToMte3_);
            eventVToMte3Initialized_ = false;
        }
        if (eventMte3ToVInitialized_) {
            GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(eventIdMte3ToV_);
            eventMte3ToVInitialized_ = false;
        }
    }

    __aicore__ inline void Process()
    {
        if (!ValidateCuSeqlens()) {
            ReleaseEvents();
            return;
        }
        for (uint64_t batch_i = 0; batch_i < B_; batch_i++) {
            int64_t seq0 = SequenceStart(batch_i);
            int64_t seq1 = SequenceEnd(batch_i);
            int64_t seqLen64 = seq1 - seq0;
            if (seqLen64 == 0) {
                if (!hasSsmStateIndices_ && !inplaceFinalState_ && outputFinalState_) {
                    uint64_t head_i = FindNextTaskHead(batch_i, 0);
                    const uint64_t headEnd = TaskHeadEnd(batch_i);
                    while (head_i < headEnd) {
                        uint64_t vBegin = 0;
                        uint64_t vEnd = 0;
                        HeadVRange(batch_i, head_i, vBegin, vEnd);
                        CopyEmptySequenceState(batch_i, head_i, vBegin, vEnd);
                        ++head_i;
                    }
                }
                continue;
            }
            int64_t seqLen = seqLen64;
            if (!ValidateStateSlots(batch_i, seq0, seqLen)) {
                ReleaseEvents();
                return;
            }

            uint64_t head_i = FindNextTaskHead(batch_i, 0);
            if (head_i == NV_) {
                continue;
            }
            uint64_t stateSlot = ResolveInitialStateSlot(batch_i, seq0, seqLen);
            if (stateSlot == INVALID_STATE_SLOT) {
                ReleaseEvents();
                return;
            }
            const int32_t firstWindowLen = static_cast<int32_t>(
                seqLen < static_cast<int64_t>(TOKEN_WINDOW) ? seqLen : TOKEN_WINDOW);
            if (seqLen <= static_cast<int64_t>(TOKEN_WINDOW)) {
                CopyInBeta(seq0, seq1);
            }
            PrefetchPackedInputs(seq0, firstWindowLen, head_i);
            // Select using the validated logical segment, including device cu_seqlens.
            if (seqLen == 1) {
                ProcessHeadTasks<1>(batch_i, seq0, seq1, head_i, stateSlot);
            } else if (seqLen <= static_cast<int64_t>(TOKEN_WINDOW)) {
                ProcessHeadTasks<-1>(batch_i, seq0, seq1, head_i, stateSlot);
            } else {
                ProcessHeadTasks<0>(batch_i, seq0, seq1, head_i, stateSlot);
            }
        }
        ReleaseEvents();
    }

private:
    __aicore__ inline bool ValidateCuSeqlens() const
    {
        if (!hasCuSeqlens_) {
            if (hasSsmStateIndices_ && ssmStateStride_ > 0 && needsPerTokenIndex_ &&
                static_cast<int64_t>(seqLen_) > static_cast<int64_t>(ssmStateStride_)) {
                return false;
            }
            return true;
        }
        int64_t seq0 = LoadCuSeqlens(0);
        if (seq0 != 0) {
            return false;
        }
        for (uint64_t i = 0; i < B_; i++) {
            int64_t seq1 = LoadCuSeqlens(i + 1);
            int64_t length = seq1 - seq0;
            if (seq1 < seq0 || seq1 > static_cast<int64_t>(T_) ||
                (hasSsmStateIndices_ && ssmStateStride_ > 0 && needsPerTokenIndex_ &&
                 length > static_cast<int64_t>(ssmStateStride_))) {
                return false;
            }
            seq0 = seq1;
        }
        return seq0 <= static_cast<int64_t>(T_);
    }

    __aicore__ inline int64_t LoadCuSeqlens(uint64_t index) const
    {
        return cuSeqlensDtype_ == 0 ? static_cast<int64_t>(cuSeqlensInt32Gm_.GetValue(index)) :
                                     cuSeqlensInt64Gm_.GetValue(index);
    }

    __aicore__ inline int64_t SequenceStart(uint64_t batchIdx) const
    {
        return hasCuSeqlens_ ? LoadCuSeqlens(batchIdx) : static_cast<int64_t>(batchIdx * seqLen_);
    }

    __aicore__ inline int64_t SequenceEnd(uint64_t batchIdx) const
    {
        return hasCuSeqlens_ ? LoadCuSeqlens(batchIdx + 1) :
                               static_cast<int64_t>((batchIdx + 1) * seqLen_);
    }

    __aicore__ inline int64_t LoadSsmStateIndex(uint64_t index) const
    {
        return ssmStateIndicesDtype_ == 0 ? static_cast<int64_t>(ssmStateIndicesInt32Gm_.GetValue(index)) :
                                           ssmStateIndicesInt64Gm_.GetValue(index);
    }

    __aicore__ inline int64_t LoadAcceptedTokens(uint64_t index) const
    {
        return acceptedTokensDtype_ == 0 ? static_cast<int64_t>(numAcceptedTokensInt32Gm_.GetValue(index)) :
                                          numAcceptedTokensInt64Gm_.GetValue(index);
    }

    __aicore__ inline uint64_t StateMetadataOffset(uint64_t batchIdx, int64_t seq0, int64_t tokenIdx) const
    {
        if (ssmStateStride_ == 0) {
            return static_cast<uint64_t>(tokenIdx);
        }
        return batchIdx * ssmStateStride_ + static_cast<uint64_t>(tokenIdx - seq0);
    }

    __aicore__ inline uint64_t LoadStateSlot(uint64_t batchIdx, int64_t seq0, int64_t tokenIdx) const
    {
        if (ssmStateStride_ > 0) {
            if (tokenIdx < seq0) {
                return INVALID_STATE_SLOT;
            }
            const uint64_t step = static_cast<uint64_t>(tokenIdx - seq0);
            if (step >= static_cast<uint64_t>(ssmStateStride_)) {
                return INVALID_STATE_SLOT;
            }
        } else if (tokenIdx < 0) {
            return INVALID_STATE_SLOT;
        }
        const uint64_t metaOffset = StateMetadataOffset(batchIdx, seq0, tokenIdx);
        if (ssmStateLen_ > 0 && metaOffset >= static_cast<uint64_t>(ssmStateLen_)) {
            return INVALID_STATE_SLOT;
        }
        int64_t stateSlot = LoadSsmStateIndex(metaOffset * ssmIndexStep_);
        if (stateSlot < 0 || stateSlot >= static_cast<int64_t>(stateCapacity_)) {
            return INVALID_STATE_SLOT;
        }
        return static_cast<uint64_t>(stateSlot);
    }

    __aicore__ inline bool ValidateStateSlots(uint64_t batchIdx, int64_t seq0, int64_t seqLen) const
    {
        if (!hasSsmStateIndices_) {
            return batchIdx < stateCapacity_ && (!shouldStoreState_ || batchIdx < stateOutCapacity_);
        }
        if (tokenStateOutput_ && seq0 + seqLen > static_cast<int64_t>(stateOutCapacity_)) {
            return false;
        }
        if (hasAcceptedTokens_) {
            int64_t acceptedTokenNum = LoadAcceptedTokens(batchIdx);
            const int64_t maxAccepted =
                (ssmStateStride_ > 0) ? static_cast<int64_t>(ssmStateStride_) : seqLen;
            if (acceptedTokenNum <= 0 || acceptedTokenNum > maxAccepted) {
                return false;
            }
            if (LoadStateSlot(batchIdx, seq0, seq0 + acceptedTokenNum - 1) == INVALID_STATE_SLOT) {
                return false;
            }
        } else {
            if (LoadStateSlot(batchIdx, seq0, seq0) == INVALID_STATE_SLOT) {
                return false;
            }
        }
        if (needsPerTokenIndex_) {
            if (ssmStateStride_ > 0 && seqLen > static_cast<int64_t>(ssmStateStride_)) {
                return false;
            }
            for (int64_t step = 0; step < seqLen; ++step) {
                const uint64_t slot = LoadStateSlot(batchIdx, seq0, seq0 + step);
                if (slot == INVALID_STATE_SLOT || slot >= stateOutCapacity_) {
                    return false;
                }
            }
        }
        return true;
    }

    __aicore__ inline uint64_t ResolveInitialStateSlot(uint64_t batchIdx, int64_t seq0, int64_t seqLen) const
    {
        if (!hasSsmStateIndices_) {
            return batchIdx;
        }
        int64_t tokenIdx = seq0;
        if (hasAcceptedTokens_) {
            tokenIdx = seq0 + LoadAcceptedTokens(batchIdx) - 1;
        }
        return LoadStateSlot(batchIdx, seq0, tokenIdx);
    }

    template <typename dataType>
    __aicore__ inline void CopyVectorIn(LocalTensor<dataType> &dst, GlobalTensor<dataType> &src, uint64_t offset,
                                        uint64_t count)
    {
        uint64_t rowBytes = count * sizeof(dataType);
        if (rowBytes >= 32 && rowBytes % 32 == 0) {
            DataCopy(dst, src[offset], static_cast<uint32_t>(count));
        } else {
            constexpr uint32_t epb = DATA_BLOCK_BYTES / sizeof(dataType);
            const uint32_t rowBlocks = Ceil(static_cast<uint32_t>(count), epb);
            const uint8_t rightPad = static_cast<uint8_t>(rowBlocks * epb - static_cast<uint32_t>(count));
            DataCopyExtParams params{1, static_cast<uint32_t>(rowBytes), 0, 0, 0};
            DataCopyPadExtParams<dataType> padParams{rightPad > 0, 0, rightPad, 0};
            DataCopyPad(dst, src[offset], params, padParams);
        }
    }

    template <typename T>
    __aicore__ inline void CopyRowsPadIn(LocalTensor<T> &dst, GlobalTensor<T> &src, uint64_t offset,
                                         uint16_t rows, uint32_t realLen, uint32_t alignLen,
                                         uint64_t srcRowStrideElems)
    {
        constexpr uint32_t epb = DATA_BLOCK_BYTES / sizeof(T);
        const uint32_t rowBlocks = Ceil(realLen, epb);
        const uint32_t ubRowBlocks = alignLen / epb;
        const uint32_t gapBlocks = ubRowBlocks - rowBlocks;
        const uint8_t rightPad = static_cast<uint8_t>(rowBlocks * epb - realLen);
        DataCopyExtParams params{
            rows, static_cast<uint32_t>(realLen * sizeof(T)),
            static_cast<uint32_t>((srcRowStrideElems - realLen) * sizeof(T)),
            gapBlocks, 0};
        DataCopyPadExtParams<T> padParams{rightPad > 0, 0, rightPad, 0};
        DataCopyPad(dst, src[offset], params, padParams);
    }

    template <typename srcT>
    __aicore__ __attribute__((noinline)) void ZeroGapBlocksFloat(LocalTensor<float> &dst, uint32_t rows,
                                                                 uint32_t realLen, uint32_t alignLen)
    {
        constexpr uint32_t epb = DATA_BLOCK_BYTES / sizeof(srcT);
        const uint32_t covered = Ceil(realLen, epb) * epb;
        if (covered < alignLen) {
            const uint32_t tailLen = alignLen - covered;
            for (uint32_t r = 0; r < rows; ++r) {
                Duplicate(dst[r * alignLen + covered], 0.0f, tailLen);
            }
        }
    }

    __aicore__ inline float ReadExpFloat(GlobalTensor<float> &tensor, uint64_t offset)
    {
        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        DataCopyParams params{1, static_cast<uint16_t>(sizeof(float)), 0, 0};
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyPad(scalar, tensor[offset], params, padParams);
        SyncMte2ToV();
        Exp(scalar, scalar, 1);
        PipeBarrier<PIPE_V>();
        SyncVToS();
        __ubuf__ float *ptr = (__ubuf__ float *)scalar.GetPhyAddr();
        return ptr[0];
    }

    __aicore__ inline float ExpScalar(float x)
    {
        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        Duplicate(scalar, x, 1);
        PipeBarrier<PIPE_V>();
        Exp(scalar, scalar, 1);
        PipeBarrier<PIPE_V>();
        SyncVToS();
        __ubuf__ float *ptr = (__ubuf__ float *)scalar.GetPhyAddr();
        return ptr[0];
    }

    __aicore__ inline float SigmoidScalar(float x)
    {
        float denom = 1.0f + ExpScalar(-x);
        return 1.0f / denom;
    }

    __aicore__ inline void NormalizeQKRows(int32_t seqLen)
    {
        const uint32_t rows = static_cast<uint32_t>(seqLen);
        const uint32_t elements = rows * alignK_;
        // L <= TOKEN_WINDOW <= vStep: the existing scratch and norm slices are sufficient.
        Mul(broadTmpInUb, qInUb, qInUb, elements);
        PipeBarrier<PIPE_V>();
        ReduceSumDispatch(deltaInUb, broadTmpInUb, rows);
        // The Q reduction must finish reading before K overwrites the square scratch.
        PipeBarrier<PIPE_V>();
        Mul(broadTmpInUb, kInUb, kInUb, elements);
        PipeBarrier<PIPE_V>();
        ReduceSumDispatch(attnInUb, broadTmpInUb, rows);
        PipeBarrier<PIPE_V>();
        Adds(deltaInUb, deltaInUb, QK_L2NORM_EPS, rows);
        Adds(attnInUb, attnInUb, QK_L2NORM_EPS, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(deltaInUb, deltaInUb, rows);
        Sqrt(attnInUb, attnInUb, rows);
        PipeBarrier<PIPE_V>();
        SyncVToS();

        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t rowOffset = row * alignK_;
            const float qNorm = deltaInUb.GetValue(row);
            const float kNorm = attnInUb.GetValue(row);
            if (qNorm > 0.0f) {
                Muls(qInUb[rowOffset], qInUb[rowOffset], 1.0f / qNorm, alignK_);
            }
            if (kNorm > 0.0f) {
                Muls(kInUb[rowOffset], kInUb[rowOffset], 1.0f / kNorm, alignK_);
            }
        }
        // All row outputs must be ready for the independent Q scale and later compute.
        PipeBarrier<PIPE_V>();
    }

    __aicore__ __attribute__((noinline)) void SoftplusVec(LocalTensor<float> xBuf, uint32_t count)
    {
        LocalTensor<float> uBuf = broadTmpInUb[0];
        LocalTensor<float> loBuf = broadTmpInUb[count];
        LocalTensor<float> wBuf = broadTmpInUb[2 * count];
        LocalTensor<float> polyBuf = broadTmpInUb[3 * count];

        Abs(uBuf, xBuf, count);
        PipeBarrier<PIPE_V>();
        Muls(uBuf, uBuf, -1.0f, count);
        Maxs(xBuf, xBuf, 0.0f, count);
        PipeBarrier<PIPE_V>();
        Exp(uBuf, uBuf, count);
        PipeBarrier<PIPE_V>();

        // Split u = exp(-|x|) at c = 1/64:
        //   lo = min(u, c), w = (u - lo) / (1 + c) = (u - lo) * (64/65).
        // When u <= c (including raw=-20, A_log=20), w == 0 so ln(1+w) == 0 and
        // the 3-term polynomial computes log1p(lo) without FP32 1+u cancellation.
        // When u > c, lo == c and log1p(c) + log1p((u - c)/(1 + c)) == log1p(u).
        Mins(loBuf, uBuf, 0.015625f, count);
        PipeBarrier<PIPE_V>();
        Sub(wBuf, uBuf, loBuf, count);
        Muls(polyBuf, loBuf, 1.0f / 3.0f, count);
        PipeBarrier<PIPE_V>();
        Muls(wBuf, wBuf, 64.0f / 65.0f, count);
        Adds(polyBuf, polyBuf, -0.5f, count);
        PipeBarrier<PIPE_V>();
        Adds(wBuf, wBuf, 1.0f, count);
        Mul(polyBuf, polyBuf, loBuf, count);
        PipeBarrier<PIPE_V>();
        Ln(wBuf, wBuf, count);
        Adds(polyBuf, polyBuf, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Mul(polyBuf, polyBuf, loBuf, count);
        Add(xBuf, xBuf, wBuf, count);
        PipeBarrier<PIPE_V>();
        Add(xBuf, xBuf, polyBuf, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ApplyGateInKernel(uint64_t head, int32_t seqLen)
    {
        uint32_t total = static_cast<uint32_t>(seqLen) * alignK_;
        float expA = hasALog_ ? ReadExpFloat(aLogGm_, head) : 1.0f;

        if (hasDtBias_) {
            if (realK_ < alignK_) {
                Duplicate(broadTmpInUb, 0.0f, alignK_);
                PipeBarrier<PIPE_V>();
            }
            SyncVToMte2();
            CopyVectorIn(broadTmpInUb, dtBiasGm_, head * realK_, realK_);
            SyncMte2ToV();
            for (int32_t row = 0; row < seqLen; ++row) {
                Add(gateInUb[row * alignK_], gateInUb[row * alignK_], broadTmpInUb, alignK_);
                PipeBarrier<PIPE_V>();
            }
        }

        if (safeGate_) {
            Muls(gateInUb, gateInUb, expA, total);
            PipeBarrier<PIPE_V>();
            Muls(broadTmpInUb, gateInUb, -1.0f, total);
            PipeBarrier<PIPE_V>();
            Mins(broadTmpInUb, broadTmpInUb, 80.0f, total);
            PipeBarrier<PIPE_V>();
            Exp(broadTmpInUb, broadTmpInUb, total);
            PipeBarrier<PIPE_V>();
            Adds(broadTmpInUb, broadTmpInUb, 1.0f, total);
            PipeBarrier<PIPE_V>();
            Duplicate(gateInUb, 1.0f, total);
            PipeBarrier<PIPE_V>();
            Div(gateInUb, gateInUb, broadTmpInUb, total);
            PipeBarrier<PIPE_V>();
            Muls(gateInUb, gateInUb, lowerBound_, total);
            PipeBarrier<PIPE_V>();
        } else {
            if (static_cast<uint32_t>(seqLen) * 4U <= vStep_) {
                SoftplusVec(gateInUb, total);
            } else {
                for (int32_t row = 0; row < seqLen; ++row) {
                    SoftplusVec(gateInUb[static_cast<uint32_t>(row) * alignK_], alignK_);
                }
            }
            Muls(gateInUb, gateInUb, -expA, total);
            PipeBarrier<PIPE_V>();
        }
    }

    // Keep the BF16 compatibility path. FP16 and FP32 query signatures
    // already specialize the required gate and beta inputs at build time.
    template <typename T>
    __aicore__ static inline uint32_t InputDtype(uint32_t tilingDtype)
    {
        if constexpr (std::is_same<inType, bfloat16_t>::value) {
            return tilingDtype;
        } else if constexpr (std::is_same<T, float>::value) {
            return 0;
        } else {
            return std::is_same<T, bfloat16_t>::value ? 1U : 2U;
        }
    }

    template <typename gateType>
    __aicore__ inline void CopyPackedGate(LocalTensor<inType> &packed, uint64_t gateOffset, int32_t seqLen)
    {
        LocalTensor<gateType> gateLocal = packed[packedGateOffset_].template ReinterpretCast<gateType>();
        const uint64_t gateRowStride = static_cast<uint64_t>(NV_) * realK_;
        if constexpr (std::is_same<gateType, float32_t>()) {
            CopyRowsPadIn<float>(gateLocal, gateFloatGm_, gateOffset, static_cast<uint16_t>(seqLen),
                                 realK_, alignK_, gateRowStride);
        } else if constexpr (std::is_same<gateType, bfloat16_t>()) {
            CopyRowsPadIn<bfloat16_t>(gateLocal, gateBf16Gm_, gateOffset, static_cast<uint16_t>(seqLen),
                                      realK_, alignK_, gateRowStride);
        } else {
            CopyRowsPadIn<half>(gateLocal, gateFp16Gm_, gateOffset, static_cast<uint16_t>(seqLen),
                                realK_, alignK_, gateRowStride);
        }
    }

    __aicore__ inline void PrefetchPackedInputs(int64_t seq0, int32_t seqLen, uint64_t head)
    {
        LocalTensor<inType> packed = packedInQueue_.AllocTensor<inType>();
        LocalTensor<inType> qLocal = packed;
        LocalTensor<inType> kLocal = packed[packedKOffset_];
        LocalTensor<inType> vLocal = packed[packedVOffset_];
        const uint64_t token = static_cast<uint64_t>(seq0);
        const uint64_t qkHead = head / (NV_ / NK_);
        CopyRowsPadIn<inType>(qLocal, queryGm_, token * queryTokenStride_ + qkHead * queryHeadStride_,
                              static_cast<uint16_t>(seqLen), realK_, alignK_, queryTokenStride_);
        CopyRowsPadIn<inType>(kLocal, keyGm_, token * keyTokenStride_ + qkHead * keyHeadStride_,
                              static_cast<uint16_t>(seqLen), realK_, alignK_, keyTokenStride_);
        CopyRowsPadIn<inType>(vLocal, valueGm_, token * valueTokenStride_ + head * valueHeadStride_,
                              static_cast<uint16_t>(seqLen), realV_, alignV_, valueTokenStride_);
        uint64_t gateOffset = (token * NV_ + head) * realK_;
        const uint32_t gateDtype = InputDtype<DTYPE_GATE>(gateDtype_);
        if (gateDtype == 0) {
            CopyPackedGate<float>(packed, gateOffset, seqLen);
        } else if (gateDtype == 1) {
            CopyPackedGate<bfloat16_t>(packed, gateOffset, seqLen);
        } else {
            CopyPackedGate<half>(packed, gateOffset, seqLen);
        }
        packedInQueue_.EnQue<inType>(packed);
    }

    __aicore__ inline void PreprocessQKVGate(int32_t seqLen, uint64_t head)
    {
        if (useQkL2norm_) {
            NormalizeQKRows(seqLen);
        }
        Muls(qInUb, qInUb, scale_, seqLen * alignK_);
        AscendC::PipeBarrier<PIPE_V>();
        if (useGateInKernel_) {
            ApplyGateInKernel(head, seqLen);
        }
        Exp(gateInUb, gateInUb, alignK_ * seqLen);
        AscendC::PipeBarrier<PIPE_V>();

    }

    __aicore__ inline void UnpackInputsToFloat(LocalTensor<inType> &packed, int32_t seqLen)
    {
        LocalTensor<inType> qLocal = packed;
        LocalTensor<inType> kLocal = packed[packedKOffset_];
        LocalTensor<inType> vLocal = packed[packedVOffset_];
        const uint32_t rows = static_cast<uint32_t>(seqLen);
        const uint32_t kElems = alignK_ * rows;
        const uint32_t vElems = alignV_ * rows;
        const uint32_t gateDtype = InputDtype<DTYPE_GATE>(gateDtype_);
        if (gateDtype == 0) {
            LocalTensor<float> gateLocal = packed[packedGateOffset_].template ReinterpretCast<float>();
            Adds(gateInUb, gateLocal, 0.0f, kElems);
            if (Ceil(realK_, FP32_NUM_PER_BLOCK) * FP32_NUM_PER_BLOCK < alignK_) {
                PipeBarrier<PIPE_V>();
                ZeroGapBlocksFloat<float>(gateInUb, rows, realK_, alignK_);
            }
        } else if (gateDtype == 1) {
            LocalTensor<bfloat16_t> gateLocal =
                packed[packedGateOffset_].template ReinterpretCast<bfloat16_t>();
            Cast(gateInUb, gateLocal, AscendC::RoundMode::CAST_NONE, kElems);
        } else {
            LocalTensor<half> gateLocal = packed[packedGateOffset_].template ReinterpretCast<half>();
            Cast(gateInUb, gateLocal, AscendC::RoundMode::CAST_NONE, kElems);
        }
        if constexpr (std::is_same<inType, float32_t>()) {
            Adds(qInUb, qLocal, 0.0f, kElems);
            Adds(kInUb, kLocal, 0.0f, kElems);
            Adds(vInUb, vLocal, 0.0f, vElems);
            if (Ceil(realK_, FP32_NUM_PER_BLOCK) * FP32_NUM_PER_BLOCK < alignK_ ||
                Ceil(realV_, FP32_NUM_PER_BLOCK) * FP32_NUM_PER_BLOCK < alignV_) {
                PipeBarrier<PIPE_V>();
                ZeroGapBlocksFloat<float>(qInUb, rows, realK_, alignK_);
                ZeroGapBlocksFloat<float>(kInUb, rows, realK_, alignK_);
                ZeroGapBlocksFloat<float>(vInUb, rows, realV_, alignV_);
            }
        } else {
            Cast(qInUb, qLocal, AscendC::RoundMode::CAST_NONE, kElems);
            Cast(kInUb, kLocal, AscendC::RoundMode::CAST_NONE, kElems);
            Cast(vInUb, vLocal, AscendC::RoundMode::CAST_NONE, vElems);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInQKVGate(int64_t seq0, int32_t seqLen, uint64_t head,
                                         bool hasNextHead, uint64_t nextHead)
    {
        LocalTensor<inType> packed = packedInQueue_.DeQue<inType>();
        UnpackInputsToFloat(packed, seqLen);

        // Keep the current raw slot owned until the producer acquires the other slot.
        if (hasNextHead) {
            PrefetchPackedInputs(seq0, seqLen, nextHead);
        }
        packedInQueue_.FreeTensor(packed);
        PreprocessQKVGate(seqLen, head);
    }

    __aicore__ inline void CopyInWindow(int32_t seqLen, uint64_t head, bool hasNextInput,
                                       int64_t nextStart, int32_t nextLen, uint64_t nextHead)
    {
        LocalTensor<inType> packed = packedInQueue_.DeQue<inType>();
        UnpackInputsToFloat(packed, seqLen);

        // Keep the current raw slot owned until the producer acquires the other slot.
        if (hasNextInput) {
            PrefetchPackedInputs(nextStart, nextLen, nextHead);
        }
        packedInQueue_.FreeTensor(packed);
        PreprocessQKVGate(seqLen, head);
    }

    template <typename transType>
    __aicore__ inline void TransposeStateMatrixTyped(const LocalTensor<transType> &dst,
                                                      const LocalTensor<transType> &src,
                                                      uint32_t rowCount, uint32_t columnCount,
                                                      uint32_t srcRowStride, uint32_t dstRowStride)
    {
        constexpr uint32_t elementsPerBlock = DATA_BLOCK_BYTES / sizeof(transType);
        uint64_t dstList[STATE_TRANSPOSE_BLOCK];
        uint64_t srcList[STATE_TRANSPOSE_BLOCK];
        uint64_t dstAddr = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
        uint64_t srcAddr = reinterpret_cast<uint64_t>(src.GetPhyAddr());
        uint16_t repeatTimes = static_cast<uint16_t>(columnCount / elementsPerBlock);
        TransDataTo5HDParams transposeParams{
            false, false, static_cast<uint8_t>(repeatTimes),
            static_cast<uint16_t>(repeatTimes > 1 ? dstRowStride : 0),
            static_cast<uint16_t>(repeatTimes > 1 ? 1 : 0)};
        for (uint32_t rowBlock = 0; rowBlock < rowCount; rowBlock += STATE_TRANSPOSE_BLOCK) {
            for (uint32_t i = 0; i < STATE_TRANSPOSE_BLOCK; ++i) {
                srcList[i] = srcAddr + (rowBlock + i) * srcRowStride * sizeof(transType);
                if constexpr (sizeof(transType) == sizeof(float)) {
                    dstList[i] = dstAddr +
                        (rowBlock + (i / 2) * dstRowStride + (i % 2) * elementsPerBlock) * sizeof(transType);
                } else {
                    dstList[i] = dstAddr + (rowBlock + i * dstRowStride) * sizeof(transType);
                }
            }
            TransDataTo5HD<transType>(dstList, srcList, transposeParams);
        }
    }

    __aicore__ inline void TransposeKFirstToVFirst(const LocalTensor<stateType> &dst,
                                                   const LocalTensor<stateType> &src,
                                                   uint32_t curSingleV)
    {
        if constexpr (std::is_same<stateType, float32_t>()) {
            TransposeStateMatrixTyped<float>(dst, src, alignK_, curSingleV, vStep_, alignK_);
        } else {
            TransposeStateMatrixTyped<uint16_t>(
                dst.template ReinterpretCast<uint16_t>(), src.template ReinterpretCast<uint16_t>(),
                alignK_, curSingleV, vStep_, alignK_);
        }
    }

    __aicore__ inline void TransposeVFirstToKFirst(const LocalTensor<stateType> &dst,
                                                   const LocalTensor<stateType> &src,
                                                   uint32_t curSingleV)
    {
        if constexpr (std::is_same<stateType, float32_t>()) {
            TransposeStateMatrixTyped<float>(dst, src, curSingleV, alignK_, alignK_, vStep_);
        } else {
            TransposeStateMatrixTyped<uint16_t>(
                dst.template ReinterpretCast<uint16_t>(), src.template ReinterpretCast<uint16_t>(),
                curSingleV, alignK_, alignK_, vStep_);
        }
    }

    __aicore__ inline void PrefetchState(uint64_t stateSlot, uint64_t head, uint64_t vOffset,
                                          uint32_t curSingleV)
    {
        LocalTensor<stateType> stateLocal = stateInQueue_.AllocTensor<stateType>();
        if (stateVFirst_) {
            uint64_t stateOffset =
                stateInStride0_ * stateSlot + stateInStride1_ * head + stateInStride2_ * vOffset;
            CopyRowsPadIn<stateType>(stateLocal, initStateGm_, stateOffset,
                                     static_cast<uint16_t>(curSingleV), realK_, alignK_, stateInStride2_);
        } else {
            uint64_t stateOffset = stateInStride0_ * stateSlot + stateInStride1_ * head +
                                   stateInStride3_ * vOffset;
            CopyRowsPadIn<stateType>(stateLocal, initStateGm_, stateOffset,
                                     static_cast<uint16_t>(realK_), curSingleV, vStep_, stateInStride2_);
        }
        stateInQueue_.EnQue<stateType>(stateLocal);
    }

    __aicore__ inline void LoadPrefetchedState(uint32_t curSingleV)
    {
        LocalTensor<stateType> stateLocal = stateInQueue_.DeQue<stateType>();
        if (stateVFirst_) {
            if constexpr (std::is_same<stateType, float32_t>()) {
                DataCopy(stateInUb, stateLocal, alignK_ * curSingleV);
                if (Ceil(realK_, FP32_NUM_PER_BLOCK) * FP32_NUM_PER_BLOCK < alignK_) {
                    PipeBarrier<PIPE_V>();
                    ZeroGapBlocksFloat<float>(stateInUb, curSingleV, realK_, alignK_);
                }
            } else {
                Cast(stateInUb, stateLocal, AscendC::RoundMode::CAST_NONE, alignK_ * curSingleV);
            }
            PipeBarrier<PIPE_V>();
        } else {
            const uint32_t alignedV =
                ((curSingleV & (STATE_TRANSPOSE_BLOCK - 1)) == 0)
                    ? curSingleV
                    : (Ceil(curSingleV, STATE_TRANSPOSE_BLOCK) * STATE_TRANSPOSE_BLOCK);
            if (realK_ < alignK_) {
                if constexpr (std::is_same<stateType, float32_t>()) {
                    Duplicate(stateLocal[realK_ * vStep_], 0.0f, (alignK_ - realK_) * vStep_);
                } else {
                    LocalTensor<uint16_t> stateU16 = stateLocal.template ReinterpretCast<uint16_t>();
                    Duplicate(stateU16[realK_ * vStep_], static_cast<uint16_t>(0),
                              (alignK_ - realK_) * vStep_);
                }
                PipeBarrier<PIPE_V>();
            }
            LocalTensor<stateType> stateTransposeLocal = stateTransposeBuf_.Get<stateType>();
            TransposeKFirstToVFirst(stateTransposeLocal, stateLocal, alignedV);
            PipeBarrier<PIPE_V>();
            if constexpr (std::is_same<stateType, float32_t>()) {
                Adds(stateInUb, stateTransposeLocal, 0.0f, alignK_ * curSingleV);
            } else {
                Cast(stateInUb, stateTransposeLocal, AscendC::RoundMode::CAST_NONE, alignK_ * curSingleV);
            }
            if (curSingleV < alignedV) {
                PipeBarrier<PIPE_V>();
                Duplicate(stateInUb[curSingleV * alignK_], 0.0f, (alignedV - curSingleV) * alignK_);
            }
            PipeBarrier<PIPE_V>();
        }
        stateInQueue_.FreeTensor(stateLocal);
    }


    __aicore__ inline void MatVecMul(const LocalTensor<float> &cubeTensor, const LocalTensor<float> &vecTensor,
                                     LocalTensor<float> &dstTensor, uint32_t cols, bool isAdd)
    {
        uint8_t repeatStride = alignK_ / FP32_NUM_PER_BLOCK;
        for (uint32_t i = 0; i < alignK_; i += REPEAT_LENTH) {
            uint64_t mask = Std::min(REPEAT_LENTH, alignK_ - i);
            for (uint32_t j = 0; j < cols; j += MAX_REPEAT_TIME) {
                uint64_t repeatTime = Std::min(MAX_REPEAT_TIME, cols - j);
                if (isAdd) {
                    MulAddDst(dstTensor[j * alignK_ + i], cubeTensor[j * alignK_ + i], vecTensor[i], mask, repeatTime,
                              {1, 1, 1, repeatStride, repeatStride, 0});
                } else {
                    Mul(dstTensor[j * alignK_ + i], cubeTensor[j * alignK_ + i], vecTensor[i], mask, repeatTime,
                        {1, 1, 1, repeatStride, repeatStride, 0});
                }
            }
        }
    }

    __aicore__ inline void ReduceSumBaseline(LocalTensor<float> &dstTensor, const LocalTensor<float> &srcTensor,
                                             uint32_t rows)
    {
        uint32_t stateShape[2] = {rows, alignK_};
        ReduceSum<float, Pattern::Reduce::AR, true>(dstTensor, srcTensor, stateShape, true);
    }

    __aicore__ inline bool CanUseK128AddFoldFastPath(uint32_t rows) const
    {
        if (alignK_ != ADD_FOLD_REDUCE_MIN_K) {
            return false;
        }
        if (rows == 0 || rows > MAX_REPEAT_TIME) {
            return false;
        }
        return true;
    }

    __aicore__ inline void ReduceSumAddFoldK128(LocalTensor<float> &dstTensor, LocalTensor<float> &srcTensor,
                                                uint32_t rows)
    {
        const uint8_t repeatTime = static_cast<uint8_t>(rows);
        const uint8_t rowRepStride = static_cast<uint8_t>(alignK_ / FP32_NUM_PER_BLOCK);

        Add(srcTensor[REPEAT_LENTH], srcTensor, srcTensor[REPEAT_LENTH], REPEAT_LENTH, repeatTime,
            {1, 1, 1, rowRepStride, rowRepStride, rowRepStride});
        AscendC::PipeBarrier<PIPE_V>();
        WholeReduceSum(dstTensor, srcTensor[REPEAT_LENTH], REPEAT_LENTH, repeatTime, 1, 1, rowRepStride);
    }

    __aicore__ inline void ReduceSumAddFold(LocalTensor<float> &dstTensor, LocalTensor<float> &srcTensor,
                                            uint32_t rows)
    {
        if (alignK_ < REPEAT_LENTH) {
            ReduceSumBaseline(dstTensor, srcTensor, rows);
            return;
        }

        if ((alignK_ & (alignK_ - 1)) != 0) {
            ReduceSumBaseline(dstTensor, srcTensor, rows);
            return;
        }

        if (CanUseK128AddFoldFastPath(rows)) {
            ReduceSumAddFoldK128(dstTensor, srcTensor, rows);
            return;
        }

        for (uint32_t row = 0; row < rows; ++row) {
            uint32_t rowOffset = row * alignK_;
            uint32_t activeLen = alignK_;
            while (activeLen > REPEAT_LENTH) {
                uint32_t half = activeLen >> 1;
                Add(srcTensor[rowOffset], srcTensor[rowOffset], srcTensor[rowOffset + half], half);
                AscendC::PipeBarrier<PIPE_V>();
                activeLen = half;
            }

            WholeReduceSum(dstTensor[row], srcTensor[rowOffset], REPEAT_LENTH, 1, 1, 1, FP32_NUM_PER_BLOCK);
        }
    }

    __aicore__ inline void ReduceSumDispatch(LocalTensor<float> &dstTensor, LocalTensor<float> &srcTensor,
                                             uint32_t rows)
    {
        if (rows == 0) {
            return;
        }
        if (useAddFoldReduce_ && CanUseK128AddFoldFastPath(rows)) {
            ReduceSumAddFoldK128(dstTensor, srcTensor, rows);
            return;
        }
        const uint8_t rowRepStride = static_cast<uint8_t>(alignK_ / FP32_NUM_PER_BLOCK);
        if (alignK_ <= REPEAT_LENTH) {
            for (uint32_t j = 0; j < rows; j += MAX_REPEAT_TIME) {
                const uint8_t repeatTime = static_cast<uint8_t>(Std::min(MAX_REPEAT_TIME, rows - j));
                WholeReduceSum(dstTensor[j], srcTensor[j * alignK_], alignK_, repeatTime, 1, 1, rowRepStride);
            }
            return;
        }
        if (alignK_ <= 2 * REPEAT_LENTH) {
            const uint32_t rem = alignK_ - REPEAT_LENTH;
            for (uint32_t j = 0; j < rows; j += MAX_REPEAT_TIME) {
                const uint8_t repeatTime = static_cast<uint8_t>(Std::min(MAX_REPEAT_TIME, rows - j));
                Add(srcTensor[j * alignK_], srcTensor[j * alignK_], srcTensor[j * alignK_ + REPEAT_LENTH],
                    rem, repeatTime, {1, 1, 1, rowRepStride, rowRepStride, rowRepStride});
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < rows; j += MAX_REPEAT_TIME) {
                const uint8_t repeatTime = static_cast<uint8_t>(Std::min(MAX_REPEAT_TIME, rows - j));
                WholeReduceSum(dstTensor[j], srcTensor[j * alignK_], REPEAT_LENTH, repeatTime, 1, 1, rowRepStride);
            }
            return;
        }
        if (useAddFoldReduce_ && alignK_ >= ADD_FOLD_REDUCE_MIN_K) {
            ReduceSumAddFold(dstTensor, srcTensor, rows);
            return;
        }
        ReduceSumBaseline(dstTensor, srcTensor, rows);
    }

    __aicore__ inline void Compute(uint32_t curSingleV, uint64_t curQKOffset, uint64_t curVOffset,
                                   bool storeStateNow)
    {
        MatVecMul(stateInUb, gateInUb[curQKOffset], stateInUb, curSingleV, false);
        AscendC::PipeBarrier<PIPE_V>();
        MatVecMul(stateInUb, kInUb[curQKOffset], broadTmpInUb, curSingleV, false);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceSumDispatch(deltaInUb, broadTmpInUb, curSingleV);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<float> vActive = tmpBuff.GetWithOffset<float>(
            curSingleV, vUbByteOffset_ + curVOffset * sizeof(float));
        Sub(deltaInUb, vActive, deltaInUb, curSingleV);
        AscendC::PipeBarrier<PIPE_V>();
        Muls(deltaInUb, deltaInUb, beta_, curSingleV);
        AscendC::PipeBarrier<PIPE_V>();
        // Keep one 32-byte block per residual instead of copying it across K.
        const uint32_t brcbRepeat = Ceil(curSingleV, FP32_NUM_PER_BLOCK);
        Brcb(broadTmpInUb, deltaInUb, brcbRepeat, {1, FP32_NUM_PER_BLOCK});
        AscendC::PipeBarrier<PIPE_V>();
        const uint8_t rowStride = static_cast<uint8_t>(alignK_ / FP32_NUM_PER_BLOCK);
        for (uint32_t k = 0; k < alignK_; k += REPEAT_LENTH) {
            const uint64_t mask = Std::min(REPEAT_LENTH, alignK_ - k);
            MulAddDst(stateInUb[k], broadTmpInUb, kInUb[curQKOffset + k],
                      mask, curSingleV, {1, 0, 1, rowStride, 1, 0});
        }
        AscendC::PipeBarrier<PIPE_V>();
        MatVecMul(stateInUb, qInUb[curQKOffset], broadTmpInUb, curSingleV, false);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceSumDispatch(attnInUb, broadTmpInUb, curSingleV);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<outType> attnOutLocal = attnOutQueue_.AllocTensor<outType>();
        if (storeStateNow) {
            LocalTensor<stateType> stateOutLocal = stateOutQueue_.AllocTensor<stateType>();
            if (stateVFirst_) {
                if constexpr (std::is_same<stateType, float32_t>()) {
                    DataCopy(stateOutLocal, stateInUb, alignK_ * curSingleV);
                } else {
                    Cast(stateOutLocal, stateInUb, AscendC::RoundMode::CAST_RINT, alignK_ * curSingleV);
                }
            } else {
                const uint32_t alignedV = Ceil(curSingleV, STATE_TRANSPOSE_BLOCK) * STATE_TRANSPOSE_BLOCK;
                if constexpr (std::is_same<stateType, float32_t>()) {
                    TransposeVFirstToKFirst(stateOutLocal, stateInUb, alignedV);
                } else {
                    LocalTensor<stateType> stateTransposeLocal = stateTransposeBuf_.Get<stateType>();
                    Cast(stateTransposeLocal, stateInUb, AscendC::RoundMode::CAST_RINT, alignK_ * alignedV);
                    AscendC::PipeBarrier<PIPE_V>();
                    TransposeVFirstToKFirst(stateOutLocal, stateTransposeLocal, alignedV);
                }
            }
            stateOutQueue_.EnQue<stateType>(stateOutLocal);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if constexpr (std::is_same<outType, float32_t>()) {
            Adds(attnOutLocal, attnInUb, 0.0f, curSingleV);
        } else if constexpr (std::is_same<outType, half>()) {
            Cast(attnOutLocal, attnInUb, AscendC::RoundMode::CAST_NONE, curSingleV);
        } else {
            Cast(attnOutLocal, attnInUb, AscendC::RoundMode::CAST_RINT, curSingleV);
        }
        attnOutQueue_.EnQue<outType>(attnOutLocal);
    }

    __aicore__ inline void CopyOutAttn(uint64_t attnOffset, uint32_t curSingleV)
    {
        LocalTensor<outType> attnLocal = attnOutQueue_.DeQue<outType>();
        DataCopyExtParams attnOutParams{1, static_cast<uint32_t>(curSingleV * sizeof(outType)), 0, 0, 0};
        DataCopyPad(attnOutGm_[attnOffset], attnLocal, attnOutParams);
        attnOutQueue_.FreeTensor(attnLocal);
    }

    __aicore__ __attribute__((noinline)) void CopyEmptySequenceState(uint64_t batchIdx, uint64_t head,
                                                                     uint64_t vBegin, uint64_t vEnd)
    {
        for (uint64_t v_i = vBegin; v_i < vEnd; v_i += vStep_) {
            uint32_t curSingleV = v_i + vStep_ > vEnd ? static_cast<uint32_t>(vEnd - v_i) : vStep_;
            PrefetchState(batchIdx, head, v_i, curSingleV);
            LocalTensor<stateType> stateInLocal = stateInQueue_.DeQue<stateType>();
            LocalTensor<stateType> stateOutLocal = stateOutQueue_.AllocTensor<stateType>();
            const uint32_t copyElems = stateVFirst_ ? (curSingleV * alignK_) : (realK_ * vStep_);
            DataCopy(stateOutLocal, stateInLocal, copyElems);
            stateInQueue_.FreeTensor(stateInLocal);
            stateOutQueue_.EnQue<stateType>(stateOutLocal);
            CopyOutState(batchIdx, head, v_i, curSingleV);
        }
    }

    __aicore__ inline void CopyOutState(uint64_t stateSlot, uint64_t head, uint64_t vOffset,
                                         uint32_t curSingleV)
    {
        LocalTensor<stateType> stateOutLocal = stateOutQueue_.DeQue<stateType>();
        if (stateSlot >= stateOutCapacity_) {
            stateOutQueue_.FreeTensor(stateOutLocal);
            return;
        }
        constexpr uint32_t epb = DATA_BLOCK_BYTES / sizeof(stateType);
        if (stateVFirst_) {
            uint64_t stateOffset =
                stateOutStride0_ * stateSlot + stateOutStride1_ * head + stateOutStride2_ * vOffset;
            const uint32_t rowBlocks = Ceil(realK_, epb);
            const uint32_t srcStride = (alignK_ / epb) - rowBlocks;
            const uint32_t dstStride = static_cast<uint32_t>(
                (stateOutStride2_ - realK_) * sizeof(stateType));
            DataCopyExtParams stateOutParams{static_cast<uint16_t>(curSingleV),
                                             static_cast<uint32_t>(realK_ * sizeof(stateType)),
                                             srcStride, dstStride, 0};
            DataCopyPad(finalStateGm_[stateOffset], stateOutLocal, stateOutParams);
        } else {
            uint64_t stateOffset = stateOutStride0_ * stateSlot + stateOutStride1_ * head +
                                   stateOutStride3_ * vOffset;
            const uint32_t rowBlocks = Ceil(curSingleV, epb);
            const uint32_t srcStride = (vStep_ / epb) - rowBlocks;
            const uint32_t dstStride = static_cast<uint32_t>(
                (stateOutStride2_ - curSingleV) * sizeof(stateType));
            DataCopyExtParams stateOutParams{static_cast<uint16_t>(realK_),
                                             static_cast<uint32_t>(curSingleV * sizeof(stateType)),
                                             srcStride, dstStride, 0};
            DataCopyPad(finalStateGm_[stateOffset], stateOutLocal, stateOutParams);
        }
        stateOutQueue_.FreeTensor(stateOutLocal);
    }

    template <typename betaType>
    __aicore__ inline void CopyInBetaTyped(int64_t seq0, int64_t seq1)
    {
        int64_t seqLen = seq1 - seq0;
        uint64_t betaCount = static_cast<uint64_t>(seqLen) * NV_;
        uint64_t betaBatchSize = Ceil(betaCount, FP32_NUM_PER_BLOCK) * FP32_NUM_PER_BLOCK;
        LocalTensor<betaType> betaLocal = betaInQueue_.AllocTensor<betaType>();
        if constexpr (std::is_same<betaType, float32_t>()) {
            CopyVectorIn(betaLocal, betaFloatGm_, static_cast<uint64_t>(seq0) * NV_, betaCount);
        } else if constexpr (std::is_same<betaType, bfloat16_t>()) {
            CopyVectorIn(betaLocal, betaBf16Gm_, static_cast<uint64_t>(seq0) * NV_, betaCount);
        } else {
            CopyVectorIn(betaLocal, betaFp16Gm_, static_cast<uint64_t>(seq0) * NV_, betaCount);
        }
        betaInQueue_.EnQue<betaType>(betaLocal);
        betaLocal = betaInQueue_.DeQue<betaType>();
        if constexpr (std::is_same<betaType, float32_t>()) {
            Adds(betaInUb, betaLocal, 0.0f, static_cast<uint32_t>(betaBatchSize));
        } else {
            Cast(betaInUb, betaLocal, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(betaBatchSize));
        }
        betaInQueue_.FreeTensor(betaLocal);
        PipeBarrier<PIPE_V>();
        SyncVToS();
    }

    __aicore__ inline void CopyInBeta(int64_t seq0, int64_t seq1)
    {
        const uint32_t betaDtype = InputDtype<DTYPE_BETA>(betaDtype_);
        if (betaDtype == 0) {
            CopyInBetaTyped<float>(seq0, seq1);
        } else if (betaDtype == 1) {
            CopyInBetaTyped<bfloat16_t>(seq0, seq1);
        } else {
            CopyInBetaTyped<half>(seq0, seq1);
        }
    }

    __aicore__ inline uint64_t StateSlotForToken(uint64_t batchIdx, int64_t seq0, int64_t tokenIdx) const
    {
        if (hasSsmStateIndices_) {
            return LoadStateSlot(batchIdx, seq0, tokenIdx);
        }
        return batchIdx;
    }

    __aicore__ inline float LoadBeta(uint64_t gbOffset)
    {
        float beta = betaInUb.GetValue(gbOffset);
        if (useBetaSigmoid_) {
            beta = SigmoidScalar(beta);
            if (allowNegEigval_) {
                beta *= 2.0f;
            }
        }
        return beta;
    }

    // A long, non-indexed V tile consumes its initial state only once. Use the
    // two free state input slots for beta, in step with the packed input queue.
    __aicore__ inline void PrefetchLongBeta(int64_t start, uint32_t len, uint64_t head)
    {
        auto slot = stateInQueue_.AllocTensor<float>();
        const uint64_t offset = static_cast<uint64_t>(start) * NV_ + head;
        const uint32_t betaDtype = InputDtype<DTYPE_BETA>(betaDtype_);
        if (betaDtype == 0) {
            CopyRowsPadIn(slot, betaFloatGm_, offset, len, 1, FP32_NUM_PER_BLOCK, NV_);
        } else if (betaDtype == 1) {
            auto src = slot.template ReinterpretCast<bfloat16_t>();
            CopyRowsPadIn(src, betaBf16Gm_, offset, len, 1, BF16_NUM_PER_BLOCK, NV_);
        } else {
            auto src = slot.template ReinterpretCast<half>();
            CopyRowsPadIn(src, betaFp16Gm_, offset, len, 1, BF16_NUM_PER_BLOCK, NV_);
        }
        stateInQueue_.EnQue<float>(slot);
    }

    __aicore__ inline void PrepareLongBeta(LocalTensor<float> dst, uint32_t len)
    {
        auto slot = stateInQueue_.DeQue<float>();
        const uint32_t betaDtype = InputDtype<DTYPE_BETA>(betaDtype_);
        if (betaDtype == 0) {
            WholeReduceSum(deltaInUb, slot, 1, len, 1, 1, 1);
        } else {
            if (betaDtype == 1) {
                Cast(broadTmpInUb, slot.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE,
                     len * BF16_NUM_PER_BLOCK);
            } else {
                Cast(broadTmpInUb, slot.template ReinterpretCast<half>(), RoundMode::CAST_NONE,
                     len * BF16_NUM_PER_BLOCK);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(deltaInUb, broadTmpInUb, 1, len, 1, 1, 2);
        }
        stateInQueue_.FreeTensor(slot);
        PipeBarrier<PIPE_V>();
        if (useBetaSigmoid_) {
            Muls(deltaInUb, deltaInUb, -1.0f, len);
            PipeBarrier<PIPE_V>();
            Exp(deltaInUb, deltaInUb, len);
            Duplicate(attnInUb, allowNegEigval_ ? 2.0f : 1.0f, len);
            PipeBarrier<PIPE_V>();
            Adds(deltaInUb, deltaInUb, 1.0f, len);
            PipeBarrier<PIPE_V>();
            Div(deltaInUb, attnInUb, deltaInUb, len);
            PipeBarrier<PIPE_V>();
        }
        Brcb(dst, deltaInUb, 1, {1, FP32_NUM_PER_BLOCK});
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t Width>
    __aicore__ inline void LongDot(LocalTensor<float> x, LocalTensor<float> dst, uint32_t rows)
    {
        constexpr uint8_t stride = Width / FP32_NUM_PER_BLOCK;
        Mul(broadTmpInUb, stateInUb, x, REPEAT_LENTH, rows, {1, 1, 1, stride, stride, 0});
        if constexpr (Width > REPEAT_LENTH) {
            Mul(broadTmpInUb[REPEAT_LENTH], stateInUb[REPEAT_LENTH], x[REPEAT_LENTH],
                Width - REPEAT_LENTH, rows, {1, 1, 1, stride, stride, 0});
            PipeBarrier<PIPE_V>();
            Add(broadTmpInUb, broadTmpInUb, broadTmpInUb[REPEAT_LENTH], Width - REPEAT_LENTH, rows,
                {1, 1, 1, stride, stride, stride});
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, broadTmpInUb, REPEAT_LENTH, rows, 1, 1, stride);
    }

    // Only the row dimension is parallel. The updated FP32 state remains in UB
    // for the next token, including when the next token is in another window.
    template <uint32_t Width>
    __aicore__ inline void LongWindow(LocalTensor<float> out, LocalTensor<float> beta, uint32_t len,
                                      uint32_t vBegin, uint32_t rows, uint32_t pitch)
    {
        constexpr uint8_t stride = Width / FP32_NUM_PER_BLOCK;
        for (uint32_t i = 0; i < len; ++i) {
            const uint32_t k = i * Width;
            Mul(stateInUb, stateInUb, gateInUb[k], REPEAT_LENTH, rows, {1, 1, 1, stride, stride, 0});
            if constexpr (Width > REPEAT_LENTH) {
                Mul(stateInUb[REPEAT_LENTH], stateInUb[REPEAT_LENTH], gateInUb[k + REPEAT_LENTH],
                    Width - REPEAT_LENTH, rows, {1, 1, 1, stride, stride, 0});
            }
            PipeBarrier<PIPE_V>();
            LongDot<Width>(kInUb[k], deltaInUb, rows);
            PipeBarrier<PIPE_V>();
            Sub(deltaInUb, vInUb[i * alignV_ + vBegin], deltaInUb, rows);
            PipeBarrier<PIPE_V>();
            Mul(deltaInUb, deltaInUb, beta[i * FP32_NUM_PER_BLOCK], rows, 1, {1, 1, 0, 8, 8, 0});
            PipeBarrier<PIPE_V>();
            Brcb(broadTmpInUb, deltaInUb, Ceil(rows, FP32_NUM_PER_BLOCK), {1, FP32_NUM_PER_BLOCK});
            PipeBarrier<PIPE_V>();
            MulAddDst(stateInUb, broadTmpInUb, kInUb[k], REPEAT_LENTH, rows, {1, 0, 1, stride, 1, 0});
            if constexpr (Width > REPEAT_LENTH) {
                MulAddDst(stateInUb[REPEAT_LENTH], broadTmpInUb, kInUb[k + REPEAT_LENTH],
                          Width - REPEAT_LENTH, rows, {1, 0, 1, stride, 1, 0});
            }
            PipeBarrier<PIPE_V>();
            LongDot<Width>(qInUb[k], out[i * pitch], rows);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void RunLongTile(uint64_t head, int64_t seq0, int64_t seq1, uint64_t stateSlot,
                                       uint32_t vBegin, uint32_t rows)
    {
        PrefetchState(stateSlot, head, vBegin, rows);
        LoadPrefetchedState(rows);
        PrefetchLongBeta(seq0, TOKEN_WINDOW, head);
        constexpr uint32_t epb = DATA_BLOCK_BYTES / sizeof(outType);
        const uint32_t pitch = Ceil(rows, epb) * epb;
        const uint64_t gmPitch = static_cast<uint64_t>(NV_) * realV_;
        for (int64_t start = seq0; start < seq1; start += TOKEN_WINDOW) {
            const int64_t left = seq1 - start;
            const uint32_t len = left < TOKEN_WINDOW ? left : TOKEN_WINDOW;
            const int64_t next = start + len;
            const uint32_t nextLen = seq1 - next < TOKEN_WINDOW ? seq1 - next : TOKEN_WINDOW;
            if (next < seq1) {
                PrefetchLongBeta(next, nextLen, head);
            }
            CopyInWindow(len, head, next < seq1, next, nextLen, head);

            // Between state load and final write, use a VECOUT state slot for
            // [8, pitch] FP32 results, 8 broadcast blocks and optional casts.
            // pitch <= 64 and 8*64 + 64 + 8*64/2 <= 32*64 FP32 elements.
            auto out = stateOutQueue_.AllocTensor<float>();
            auto beta = out[TOKEN_WINDOW * pitch];
            PrepareLongBeta(beta, len);
            if (alignK_ == 64) {
                LongWindow<64>(out, beta, len, vBegin, rows, pitch);
            } else if (alignK_ == 128) {
                LongWindow<128>(out, beta, len, vBegin, rows, pitch);
            } else {
                LongWindow<112>(out, beta, len, vBegin, rows, pitch);
            }
            constexpr bool fp32 = std::is_same<outType, float32_t>::value;
            const uint32_t castOffset = fp32 ? 0 : TOKEN_WINDOW * (pitch + FP32_NUM_PER_BLOCK);
            if constexpr (!fp32) {
                auto castOut = out[castOffset].template ReinterpretCast<outType>();
                constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast(castOut, out, mode, len * pitch);
            }
            stateOutQueue_.EnQue<float>(out);
            auto ready = stateOutQueue_.DeQue<float>();
            auto data = ready[castOffset].template ReinterpretCast<outType>();
            DataCopyExtParams params{static_cast<uint16_t>(len), static_cast<uint32_t>(rows * sizeof(outType)),
                                     0, static_cast<uint32_t>((gmPitch - rows) * sizeof(outType)), 0};
            DataCopyPad(attnOutGm_[start * gmPitch + head * realV_ + vBegin], data, params);
            stateOutQueue_.FreeTensor(ready);
        }
        if (shouldStoreState_) {
            auto dst = stateOutQueue_.AllocTensor<float>();
            if (stateVFirst_) {
                DataCopy(dst, stateInUb, alignK_ * rows);
            } else {
                TransposeVFirstToKFirst(dst, stateInUb, Ceil(rows, STATE_TRANSPOSE_BLOCK) * STATE_TRANSPOSE_BLOCK);
            }
            stateOutQueue_.EnQue<float>(dst);
            CopyOutState(stateSlot, head, vBegin, rows);
        }
    }

    // For the 5-way split with two adjacent tasks per core, each head has
    // two complete task pairs. Give these a half-width state each. A pair
    // straddling two heads has no complete pair and only drains its prefetch.
    __aicore__ inline bool CanRunWide() const
    {
        return realK_ == 128 && realV_ == 128 && vBlockNum_ == 5 &&
               static_cast<uint64_t>(B_) * NV_ * vBlockNum_ == 2ULL * GetBlockNum();
    }

    // Each queue slot holds at least 32 V columns. Assemble two halves into
    // a [128, 64] K-first matrix so that one repeat covers an entire V row.
    __aicore__ inline void WideState(LocalTensor<float> state, uint64_t slot,
                                     uint64_t head, uint32_t v, bool write)
    {
        for (uint32_t i = 0; i < 64; i += 32) {
            if (!write) {
                PrefetchState(slot, head, v + i, 32);
                auto src = stateInQueue_.DeQue<float>();
                if (stateVFirst_) {
                    TransposeStateMatrixTyped<float>(state[i], src, 32, 128, 128, 64);
                } else {
                    Adds(state[i], src, 0.0f, 32, 128, {1, 1, 8, static_cast<uint8_t>(vStep_ / 8)});
                }
                stateInQueue_.FreeTensor(src);
            } else {
                auto dst = stateOutQueue_.AllocTensor<float>();
                if (stateVFirst_) {
                    TransposeStateMatrixTyped<float>(dst, state[i], 128, 32, 64, 128);
                } else {
                    Adds(dst, state[i], 0.0f, 32, 128, {1, 1, static_cast<uint8_t>(vStep_ / 8), 8});
                }
                stateOutQueue_.EnQue<float>(dst);
                CopyOutState(slot, head, v + i, 32);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    // Fold K into 64 partial vectors, then reduce the rows in FP32.
    // Each x row is a single 32-byte broadcast block shared by all 64 lanes.
    __aicore__ inline void WideDot(LocalTensor<float> state, LocalTensor<float> x, LocalTensor<float> dst)
    {
        Mul(broadTmpInUb, state, x, 64, 64, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        MulAddDst(broadTmpInUb, state[4096], x[512], 64, 64, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t n = 2048; n > 64; n /= 2) {
            Add(broadTmpInUb, broadTmpInUb, broadTmpInUb[n], n);
            PipeBarrier<PIPE_V>();
        }
        Add(dst, broadTmpInUb, broadTmpInUb[64], 64);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void WideSteps(LocalTensor<float> state, LocalTensor<float> buf, uint32_t v, uint32_t len)
    {
        // Reuse the unpacked input slot (>=2560 floats) for output, beta,
        // residual and one broadcast operand. The last access ends at 1664.
        constexpr uint32_t betaOffset = TOKEN_WINDOW * 64;
        constexpr uint32_t deltaOffset = betaOffset + TOKEN_WINDOW * FP32_NUM_PER_BLOCK;
        auto beta = buf[betaOffset];
        auto delta = buf[deltaOffset];
        auto x = buf[deltaOffset + 64];
        PrepareLongBeta(beta, len);
        for (uint32_t i = 0; i < len; ++i) {
            Brcb(x, gateInUb[i * 128], 16, {1, 8});
            PipeBarrier<PIPE_V>();
            Mul(state, state, x, 64, 128, {1, 1, 0, 8, 8, 1});
            PipeBarrier<PIPE_V>();
            Brcb(x, kInUb[i * 128], 16, {1, 8});
            PipeBarrier<PIPE_V>();
            WideDot(state, x, delta);
            Sub(delta, vInUb[i * 128 + v], delta, 64);
            PipeBarrier<PIPE_V>();
            Mul(delta, delta, beta[i * 8], 64, 1, {1, 1, 0, 8, 8, 0});
            PipeBarrier<PIPE_V>();
            MulAddDst(state, delta, x, 64, 128, {1, 1, 0, 8, 0, 1});
            PipeBarrier<PIPE_V>();
            Brcb(x, qInUb[i * 128], 16, {1, 8});
            PipeBarrier<PIPE_V>();
            WideDot(state, x, buf[i * 64]);
        }
    }

    __aicore__ inline void RunWide(uint64_t head, int64_t seq0, int64_t seq1, uint64_t slot)
    {
        const uint32_t pairStart = coreTaskBegin_ % vBlockNum_;
        if (pairStart == 4) {
            auto first = packedInQueue_.DeQue<inType>();
            packedInQueue_.FreeTensor(first);
            return;
        }
        const uint32_t v = (pairStart / 2) * 64;
        // Combine the original state and scratch regions in tmpBuff. With
        // vStep 32, shift two blocks into the unused beta region when it
        // has room. This separates state and reduction reads in UB.
        const uint32_t skew = (vStep_ == 32 && NV_ >= 2) ? 16 : 0;
        const uint32_t stateOffset = (vStep_ * 2 + 3 * TOKEN_WINDOW * 128 + skew) * sizeof(float);
        auto state = tmpBuff.GetWithOffset<float>(128 * 64, stateOffset);
        WideState(state, slot, head, v, false);
        // The state output slot is free until the final store. Reuse it
        // for preprocessing and the 64 x 64 partial products each window.
        auto saved = broadTmpInUb;
        PrefetchLongBeta(seq0, TOKEN_WINDOW, head);
        for (int64_t start = seq0; start < seq1; start += TOKEN_WINDOW) {
            const uint32_t len = seq1 - start < TOKEN_WINDOW ? seq1 - start : TOKEN_WINDOW;
            const int64_t next = start + len;
            if (next < seq1) {
                const uint32_t nextLen = seq1 - next < TOKEN_WINDOW ? seq1 - next : TOKEN_WINDOW;
                PrefetchLongBeta(next, nextLen, head);
                PrefetchPackedInputs(next, nextLen, head);
            }
            auto packed = packedInQueue_.DeQue<inType>();
            auto out = stateOutQueue_.AllocTensor<float>();
            broadTmpInUb = out;
            UnpackInputsToFloat(packed, len);
            PreprocessQKVGate(len, head);
            auto buf = packed.template ReinterpretCast<float>();
            WideSteps(state, buf, v, len);
            auto result = out.template ReinterpretCast<outType>();
            if constexpr (std::is_same<outType, float32_t>::value) {
                DataCopy(result, buf, len * 64);
            } else {
                constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast(result, buf, mode, len * 64);
            }
            packedInQueue_.FreeTensor(packed);
            stateOutQueue_.EnQue<float>(out);
            auto ready = stateOutQueue_.DeQue<float>();
            auto data = ready.template ReinterpretCast<outType>();
            DataCopyExtParams params{static_cast<uint16_t>(len), 64 * sizeof(outType), 0,
                                     static_cast<uint32_t>((NV_ * 128 - 64) * sizeof(outType)), 0};
            DataCopyPad(attnOutGm_[(start * NV_ + head) * 128 + v], data, params);
            stateOutQueue_.FreeTensor(ready);
        }
        broadTmpInUb = saved;
        if (shouldStoreState_) {
            WideState(state, slot, head, v, true);
        }
    }

    __aicore__ inline void ProcessLongHeadTasks(uint64_t batchIdx, int64_t seq0, int64_t seq1,
                                               uint64_t head, uint64_t stateSlot)
    {
        if (CanRunWide()) {
            RunWide(head, seq0, seq1, stateSlot);
            return;
        }
        const uint64_t end = TaskHeadEnd(batchIdx);
        bool first = true;
        for (; head < end; ++head) {
            uint64_t beginV = 0;
            uint64_t endV = 0;
            HeadVRange(batchIdx, head, beginV, endV);
            for (uint32_t v = beginV; v < endV; v += vStep_) {
                if (!first) {
                    PrefetchPackedInputs(seq0, TOKEN_WINDOW, head);
                }
                first = false;
                const uint32_t rows = endV - v < vStep_ ? endV - v : vStep_;
                RunLongTile(head, seq0, seq1, stateSlot, v, rows);
            }
        }
    }

    template <int32_t ShortTokens>
    __aicore__ inline void ProcessHeadTasks(uint64_t batchIdx, int64_t seq0, int64_t seq1,
                                           uint64_t head, uint64_t stateSlot)
    {
        if constexpr (ShortTokens == 0 && std::is_same<stateType, float32_t>::value) {
            if (!hasSsmStateIndices_ && vStep_ >= 32 && vStep_ <= 64 && realK_ == realV_ &&
                (alignK_ == 64 || alignK_ == 112 || alignK_ == 128)) {
                ProcessLongHeadTasks(batchIdx, seq0, seq1, head, stateSlot);
                return;
            }
        }
        const uint64_t headEnd = TaskHeadEnd(batchIdx);
        bool statePrefetched = false;
        if (vBlockNum_ <= 1U) {
            while (head < headEnd) {
                uint64_t nextHead = head + 1;
                statePrefetched = ProcessHead<ShortTokens>(batchIdx, seq0, seq1, head, stateSlot,
                                                          statePrefetched, nextHead < headEnd, stateSlot, nextHead);
                head = nextHead;
            }
            return;
        }
        while (head < headEnd) {
            uint64_t nextHead = head + 1;
            uint64_t vBegin = 0;
            uint64_t vEnd = 0;
            HeadVRange(batchIdx, head, vBegin, vEnd);
            curVBegin_ = static_cast<uint32_t>(vBegin);
            curVEnd_ = static_cast<uint32_t>(vEnd);
            const bool hasNextHead = nextHead < headEnd;
            if (hasNextHead) {
                uint64_t nBegin = 0;
                uint64_t nEnd = 0;
                HeadVRange(batchIdx, nextHead, nBegin, nEnd);
                nextVBegin_ = static_cast<uint32_t>(nBegin);
                nextVEnd_ = static_cast<uint32_t>(nEnd);
            }
            statePrefetched = ProcessHead<ShortTokens>(batchIdx, seq0, seq1, head, stateSlot,
                                                      statePrefetched, hasNextHead, stateSlot, nextHead);
            head = nextHead;
        }
    }

    template <int32_t ShortTokens>
    __aicore__ inline bool ProcessHead(uint64_t batchIdx, int64_t seq0, int64_t seq1,
                                      uint64_t head_i, uint64_t stateSlot, bool statePrefetched,
                                      bool hasNextHead, uint64_t nextStateSlot, uint64_t nextHead)
    {
        const uint64_t vBegin = curVBegin_;
        const uint64_t vEnd = curVEnd_;
        const int64_t sequenceLength = seq1 - seq0;
        const bool windowed = ShortTokens == 0 && sequenceLength > static_cast<int64_t>(TOKEN_WINDOW);
        if (!windowed) {
            // Keep the baseline short-path order and bound the Beta view's live range.
            const int32_t shortLength =
                ShortTokens > 0 ? ShortTokens : static_cast<int32_t>(sequenceLength);
            CopyInQKVGate(seq0, shortLength, head_i, hasNextHead, nextHead);
            if (vBegin >= vEnd) {
                return false;
            }
        }
        LocalTensor<float> betaValues = scalarBuf_.GetWithOffset<float>(TOKEN_WINDOW, DATA_BLOCK_BYTES);
        if (!windowed) {
            const int32_t shortLength =
                ShortTokens > 0 ? ShortTokens : static_cast<int32_t>(sequenceLength);
            for (int32_t token = 0; token < shortLength; ++token) {
                betaValues.SetValue(token, LoadBeta(head_i + static_cast<uint64_t>(token) * NV_));
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        uint64_t nextVOffset = statePrefetched ? (vBegin + vStep_) : vBegin;
        uint32_t queuedBufferNum = statePrefetched ? 1 : 0;
        for (uint32_t bufferIdx = queuedBufferNum;
             bufferIdx < INPUT_BUFFER_NUM && nextVOffset < vEnd; ++bufferIdx) {
            uint32_t nextSingleV =
                nextVOffset + vStep_ > vEnd ? static_cast<uint32_t>(vEnd - nextVOffset) : vStep_;
            PrefetchState(stateSlot, head_i, nextVOffset, nextSingleV);
            nextVOffset += vStep_;
        }
        bool nextStatePrefetched = false;
        for (uint64_t v_i = vBegin; v_i < vEnd; v_i += vStep_) {
            uint32_t curSingleV = v_i + vStep_ > vEnd ? static_cast<uint32_t>(vEnd - v_i) : vStep_;
            LoadPrefetchedState(curSingleV);
            if (nextVOffset < vEnd) {
                uint32_t nextSingleV =
                    nextVOffset + vStep_ > vEnd ? static_cast<uint32_t>(vEnd - nextVOffset) : vStep_;
                PrefetchState(stateSlot, head_i, nextVOffset, nextSingleV);
                nextVOffset += vStep_;
            } else if (hasNextHead && !nextStatePrefetched && nextVBegin_ < nextVEnd_) {
                const uint32_t nextSpan = nextVEnd_ - nextVBegin_;
                uint32_t nextSingleV = nextSpan > vStep_ ? vStep_ : nextSpan;
                PrefetchState(nextStateSlot, nextHead, nextVBegin_, nextSingleV);
                nextStatePrefetched = true;
            }
            uint64_t pendingAttnOffset = 0;
            uint64_t pendingStateSlot = 0;
            bool hasPendingAttn = false;
            bool hasPendingState = false;
            int64_t windowStart = seq0;
            do {
                const int64_t remaining = seq1 - windowStart;
                const int32_t windowLen = ShortTokens > 0 ? ShortTokens :
                    (ShortTokens < 0 ? static_cast<int32_t>(sequenceLength) : static_cast<int32_t>(
                        remaining < static_cast<int64_t>(TOKEN_WINDOW) ? remaining : TOKEN_WINDOW));
                const int64_t windowEnd = ShortTokens < 0 ? seq1 : windowStart + windowLen;
                if (windowed) {
                    // The previous window must release its FP32 inputs and shared scratch.
                    PipeBarrier<PIPE_V>();
                    CopyInBeta(windowStart, windowEnd);

                    int64_t nextStart = windowEnd;
                    uint64_t nextInputHead = head_i;
                    bool hasNextInput = true;
                    if (windowEnd == seq1) {
                        nextStart = seq0;
                        if (v_i + vStep_ >= vEnd) {
                            hasNextInput = hasNextHead;
                            nextInputHead = nextHead;
                        }
                    }
                    const int64_t nextRemaining = seq1 - nextStart;
                    const int32_t nextLen = static_cast<int32_t>(
                        nextRemaining < static_cast<int64_t>(TOKEN_WINDOW) ? nextRemaining : TOKEN_WINDOW);
                    CopyInWindow(windowLen, head_i, hasNextInput, nextStart, nextLen, nextInputHead);
                    for (int32_t token = 0; token < windowLen; ++token) {
                        betaValues.SetValue(token, LoadBeta(head_i + static_cast<uint64_t>(token) * NV_));
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                }
                for (int64_t seq_i = windowStart; seq_i < windowEnd; seq_i++) {
                    uint64_t curQKOffset = static_cast<uint64_t>(seq_i - windowStart) * alignK_;
                    uint64_t curVOffset = static_cast<uint64_t>(seq_i - windowStart) * alignV_ + v_i;
                    uint64_t attnOffset = (static_cast<uint64_t>(seq_i) * NV_ + head_i) * realV_ + v_i;
                    const bool storeStateNow = shouldStoreState_ && (hasSsmStateIndices_ || seq_i == seq1 - 1);
                    uint64_t curStateOutSlot = 0;
                    if (storeStateNow) {
                        curStateOutSlot =
                            tokenStateOutput_ ? static_cast<uint64_t>(seq_i) : StateSlotForToken(batchIdx, seq0, seq_i);
                    }
                    beta_ = betaValues.GetValue(seq_i - windowStart);
                    Compute(curSingleV, curQKOffset, curVOffset, storeStateNow);
                    if (attnOutBufferNum_ == BUFFER_NUM) {
                        CopyOutAttn(attnOffset, curSingleV);
                    } else {
                        if (hasPendingAttn) {
                            CopyOutAttn(pendingAttnOffset, curSingleV);
                        }
                        pendingAttnOffset = attnOffset;
                        hasPendingAttn = true;
                    }
                    if (storeStateNow) {
                        if (stateOutBufferNum_ == BUFFER_NUM) {
                            CopyOutState(curStateOutSlot, head_i, v_i, curSingleV);
                        } else {
                            if (hasPendingState) {
                                CopyOutState(pendingStateSlot, head_i, v_i, curSingleV);
                            }
                            pendingStateSlot = curStateOutSlot;
                            hasPendingState = true;
                        }
                    }
                }
                if constexpr (ShortTokens != 0) {
                    break; // Short instantiations have no outer window loop at runtime.
                }
                windowStart = windowEnd;
            } while (windowStart < seq1);
            if (hasPendingAttn) {
                CopyOutAttn(pendingAttnOffset, curSingleV);
            }
            if (hasPendingState) {
                // The final two snapshots can target the same GM slot without another
                // queue allocation to wait for the preceding MTE3 write.
                if (!tokenStateOutput_ && hasSsmStateIndices_ && seq1 - seq0 > 1 &&
                    pendingStateSlot == StateSlotForToken(batchIdx, seq0, seq1 - 2)) {
                    int32_t eventId = GetTPipePtr()->AllocEventID<HardEvent::MTE3_S>();
                    SetFlag<HardEvent::MTE3_S>(eventId);
                    WaitFlag<HardEvent::MTE3_S>(eventId);
                    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_S>(eventId);
                }
                CopyOutState(pendingStateSlot, head_i, v_i, curSingleV);
            }
        }
        return nextStatePrefetched;
    }

    __aicore__ inline void InitTaskRange(uint64_t coreNum)
    {
        const uint64_t totalTasks = static_cast<uint64_t>(B_) * NV_ * vBlockNum_;
        const uint64_t baseTasks = totalTasks / coreNum;
        const uint64_t extraTasks = totalTasks % coreNum;
        coreTaskBegin_ = blockIdx * baseTasks + (blockIdx < extraTasks ? blockIdx : extraTasks);
        coreTaskEnd_ = coreTaskBegin_ + baseTasks + (blockIdx < extraTasks ? 1 : 0);
    }

    __aicore__ inline uint64_t TaskHeadEnd(uint64_t batchIdx) const
    {
        if (vBlockNum_ <= 1U) {
            const uint64_t sequenceBegin = batchIdx * NV_;
            if (coreTaskEnd_ <= sequenceBegin) {
                return 0;
            }
            const uint64_t headEnd = coreTaskEnd_ - sequenceBegin;
            return headEnd < NV_ ? headEnd : NV_;
        }
        return TaskHeadEndSplit(batchIdx);
    }

    __aicore__ __attribute__((noinline)) uint64_t TaskHeadEndSplit(uint64_t batchIdx) const
    {
        const uint64_t seqTaskCount = static_cast<uint64_t>(NV_) * vBlockNum_;
        const uint64_t sequenceBegin = batchIdx * seqTaskCount;
        if (coreTaskEnd_ <= sequenceBegin) {
            return 0;
        }
        const uint64_t batchEnd = coreTaskEnd_ < sequenceBegin + seqTaskCount
                                      ? (coreTaskEnd_ - sequenceBegin)
                                      : seqTaskCount;
        if (batchEnd == 0) {
            return 0;
        }
        return ((batchEnd - 1) / vBlockNum_) + 1;
    }

    __aicore__ inline uint64_t FindNextTaskHead(uint64_t batchIdx, uint64_t startHead) const
    {
        if (vBlockNum_ <= 1U) {
            const uint64_t sequenceBegin = batchIdx * NV_;
            const uint64_t requestedBegin = sequenceBegin + startHead;
            if (coreTaskBegin_ >= sequenceBegin + NV_ || coreTaskEnd_ <= requestedBegin) {
                return NV_;
            }
            const uint64_t task = coreTaskBegin_ > requestedBegin ? coreTaskBegin_ : requestedBegin;
            return task - sequenceBegin;
        }
        return FindNextTaskHeadSplit(batchIdx, startHead);
    }

    __aicore__ __attribute__((noinline)) uint64_t FindNextTaskHeadSplit(uint64_t batchIdx, uint64_t startHead) const
    {
        const uint64_t seqTaskCount = static_cast<uint64_t>(NV_) * vBlockNum_;
        const uint64_t sequenceBegin = batchIdx * seqTaskCount;
        const uint64_t requestedBegin = sequenceBegin + startHead * vBlockNum_;
        if (coreTaskBegin_ >= sequenceBegin + seqTaskCount || coreTaskEnd_ <= requestedBegin) {
            return NV_;
        }
        const uint64_t task = coreTaskBegin_ > requestedBegin ? coreTaskBegin_ : requestedBegin;
        return (task - sequenceBegin) / vBlockNum_;
    }

    __aicore__ __attribute__((noinline)) void ResolveVBlockRange(uint64_t vBlockIdx, uint64_t &vBegin, uint64_t &vEnd) const
    {
        if (vBlockNum_ <= 1) {
            vBegin = 0;
            vEnd = realV_;
            return;
        }
        constexpr uint32_t vUnit = FP32_NUM_PER_BLOCK;
        const uint32_t totalUnits = Ceil(realV_, vUnit);
        const uint32_t unitsBase = totalUnits / vBlockNum_;
        const uint32_t unitsExtra = totalUnits % vBlockNum_;
        const uint32_t vb = static_cast<uint32_t>(vBlockIdx);
        vBegin = static_cast<uint64_t>(vb * unitsBase + (vb < unitsExtra ? vb : unitsExtra)) * vUnit;
        vEnd = vBegin + static_cast<uint64_t>(unitsBase + (vb < unitsExtra ? 1U : 0U)) * vUnit;
        if (vEnd > realV_) {
            vEnd = realV_;
        }
    }

    __aicore__ __attribute__((noinline)) void HeadVRange(uint64_t batchIdx, uint64_t headIdx, uint64_t &vBegin, uint64_t &vEnd) const
    {
        if (vBlockNum_ <= 1) {
            vBegin = 0;
            vEnd = realV_;
            return;
        }
        const uint64_t headTaskBegin =
            (batchIdx * static_cast<uint64_t>(NV_) + headIdx) * static_cast<uint64_t>(vBlockNum_);
        const uint64_t headTaskEnd = headTaskBegin + vBlockNum_;
        const uint64_t tBegin = coreTaskBegin_ > headTaskBegin ? coreTaskBegin_ : headTaskBegin;
        const uint64_t tEnd = coreTaskEnd_ < headTaskEnd ? coreTaskEnd_ : headTaskEnd;
        if (tBegin >= tEnd) {
            vBegin = 0;
            vEnd = 0;
            return;
        }
        uint64_t tmp = 0;
        ResolveVBlockRange(tBegin - headTaskBegin, vBegin, tmp);
        ResolveVBlockRange((tEnd - 1) - headTaskBegin, tmp, vEnd);
    }

private:
    GlobalTensor<inType> queryGm_;
    GlobalTensor<inType> keyGm_;
    GlobalTensor<inType> valueGm_;
    GlobalTensor<float> gateFloatGm_;
    GlobalTensor<bfloat16_t> gateBf16Gm_;
    GlobalTensor<half> gateFp16Gm_;
    GlobalTensor<float> betaFloatGm_;
    GlobalTensor<bfloat16_t> betaBf16Gm_;
    GlobalTensor<half> betaFp16Gm_;
    GlobalTensor<stateType> initStateGm_;
    GlobalTensor<int32_t> cuSeqlensInt32Gm_;
    GlobalTensor<int64_t> cuSeqlensInt64Gm_;
    GlobalTensor<int32_t> ssmStateIndicesInt32Gm_;
    GlobalTensor<int64_t> ssmStateIndicesInt64Gm_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<float> dtBiasGm_;
    GlobalTensor<int32_t> numAcceptedTokensInt32Gm_;
    GlobalTensor<int64_t> numAcceptedTokensInt64Gm_;
    GlobalTensor<stateType> finalStateGm_;
    GlobalTensor<outType> attnOutGm_;
    TPipe *pipe_;
    TQue<QuePosition::VECIN, PACKED_INPUT_BUFFER_NUM> packedInQueue_;
    TQue<QuePosition::VECIN, 1> betaInQueue_;
    TQue<QuePosition::VECIN, INPUT_BUFFER_NUM> stateInQueue_;
    TQue<QuePosition::VECOUT, MAX_OUT_BUFFER_NUM> attnOutQueue_;
    TQue<QuePosition::VECOUT, MAX_OUT_BUFFER_NUM> stateOutQueue_;
    TBuf<TPosition::VECCALC> tmpBuff;
    TBuf<TPosition::VECCALC> stateTransposeBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_;
    uint32_t packedKOffset_;
    uint32_t packedVOffset_;
    uint32_t packedGateOffset_;
    LocalTensor<float> qInUb;
    LocalTensor<float> kInUb;
    LocalTensor<float> vInUb;
    LocalTensor<float> gateInUb;
    LocalTensor<float> betaInUb;
    LocalTensor<float> deltaInUb;
    LocalTensor<float> broadTmpInUb;
    LocalTensor<float> attnInUb;
    LocalTensor<float> stateInUb;
    TEventID eventIdMte2ToV_;
    TEventID eventIdVToMte2_;
    TEventID eventIdVToS_;
    TEventID eventIdVToMte3_;
    TEventID eventIdMte3ToV_;
    bool eventMte2ToVInitialized_;
    bool eventVToMte2Initialized_;
    bool eventVToSInitialized_;
    bool eventVToMte3Initialized_;
    bool eventMte3ToVInitialized_;
    uint32_t B_;
    uint32_t T_;
    uint32_t seqLen_;
    uint32_t NK_;
    uint32_t alignK_;
    uint32_t realK_;
    uint32_t NV_;
    uint32_t alignV_;
    uint32_t realV_;
    uint32_t stateCapacity_;
    uint32_t stateOutCapacity_;
    uint32_t ssmStateStride_;
    uint32_t ssmStateLen_;
    uint32_t ssmIndexStep_;
    uint64_t queryTokenStride_;
    uint64_t queryHeadStride_;
    uint64_t keyTokenStride_;
    uint64_t keyHeadStride_;
    uint64_t valueTokenStride_;
    uint64_t valueHeadStride_;
    uint64_t stateInStride0_;
    uint64_t stateInStride1_;
    uint64_t stateInStride2_;
    uint64_t stateInStride3_;
    uint64_t stateOutStride0_;
    uint64_t stateOutStride1_;
    uint64_t stateOutStride2_;
    uint64_t stateOutStride3_;
    uint32_t vStep_;
    uint32_t vBlockNum_;
    uint32_t curVBegin_;
    uint32_t curVEnd_;
    uint32_t nextVBegin_;
    uint32_t nextVEnd_;
    uint32_t vUbByteOffset_;
    uint32_t stateOutBufferNum_;
    uint32_t attnOutBufferNum_;
    uint32_t restUbSize_;
    uint32_t gateDtype_;
    uint32_t betaDtype_;
    uint32_t cuSeqlensDtype_;
    uint32_t ssmStateIndicesDtype_;
    uint32_t acceptedTokensDtype_;
    bool hasCuSeqlens_;
    bool hasSsmStateIndices_;
    bool hasAcceptedTokens_;
    bool hasALog_;
    bool hasDtBias_;
    bool useQkL2norm_;
    bool useGateInKernel_;
    bool useBetaSigmoid_;
    bool allowNegEigval_;
    bool safeGate_;
    bool stateVFirst_;
    bool outputFinalState_;
    bool inplaceFinalState_;
    bool tokenStateOutput_;
    bool shouldStoreState_;
    bool needsPerTokenIndex_;
    bool useAddFoldReduce_;
    float beta_;
    float scale_;
    float lowerBound_;
    uint64_t blockIdx;
    uint64_t coreTaskBegin_;
    uint64_t coreTaskEnd_;
};
} // namespace RecurrentKda

namespace RecurrentKdaArch22 {

using namespace AscendC;
using RecurrentKda::RecurrentKdaTilingData;

constexpr uint32_t SHORT_DATA_BLOCK_BYTES = 32U;
constexpr uint32_t SHORT_FP32_PER_BLOCK = 8U;
constexpr uint32_t SHORT_TOKEN_WINDOW = 8U;
constexpr uint64_t SHORT_INVALID_SLOT = static_cast<uint64_t>(-1);

template <typename inType, typename outType, bool StateVFirst>
class ShortCompactEngine {
public:
    __aicore__ inline void Run(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR beta,
                               GM_ADDR initState, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
                               GM_ADDR numAcceptedTokens, GM_ADDR attnOut, GM_ADDR finalState,
                               const RecurrentKdaTilingData &t)
    {
        const uint32_t blockDim = static_cast<uint32_t>(GetBlockNum());
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blockIdx >= blockDim) {
            return;
        }
        InitSocState();

        // Static UB layout (192 KiB = 49152 floats, zero TPipe overhead; disjoint regions <= 180 KiB):
        //   [0, 10240)    : h (40 KiB, supports up to 160x64 V-first or 64x64 K-first)
        //   [10240, 20480): tmp (40 KiB)
        //   [20480, 36864): ring/brcb (64 KiB:
        //       K-first: qb=[20480,24576), kb=[24576,28672), gb=[28672,32768), stateRing=[32768,36864)
        //                Note: for K<=64, tokens<=8: max brcb per tensor = 8*64*8 = 4096 floats (16 KiB).
        //                For stateRing: when indexed & tokens>1, tile<=4096 -> up to 4 slots if tile<=1024, or 2 slots in [32768,40960)
        //       V-first: stateRing=[20480,36864) -> 4 slots up to 4096 floats each!)
        //   [36864, 37376): q (512 floats)
        //   [37376, 37888): k (512 floats)
        //   [37888, 38400): g (512 floats)
        //   [38400, 39680): v (1280 floats, up to 8*160)
        //   [39680, 40960): out (1280 floats, up to 8*160)
        //   [40960, 41120): delta (160 floats)
        //   [41120, 41280): beta (160 floats)
        //   [41280, 43040): raw narrow inputs (1760 floats = 3520 half/bf16: q 512, k 512, v 1280, beta 128)
        //   [43040, 44320): result narrow output (1280 floats = 2560 half/bf16)
        //   [44320, 45344): meta (1024 floats = 4 KiB for cu_seqlens / indices / accepted)
        LocalTensor<float> ub(TPosition::VECCALC, 0, 46080);

        const uint32_t B = t.b;
        const uint32_t T = t.t;
        const uint32_t NV = t.nv;
        const uint32_t NK = t.nk;
        const uint32_t realK = t.dk;
        const uint32_t realV = t.dv;
        const uint32_t vBlockNum = t.vBlockNum > 1U ? t.vBlockNum : 1U;
        const bool hasCu = (t.hasCuSeqlens == 1U);
        const bool hasIdx = (t.hasSsmStateIndices == 1U);
        const bool hasAcc = (t.hasAcceptedTokens == 1U);
        const bool inplace = (t.inplaceFinalState == 1U);
        const bool outFinal = (t.outputFinalState == 1U);
        const bool shouldStore = (inplace || outFinal);
        const bool tokenStateOut = (t.tokenStateOutput == 1U);
        const bool needsPerTokenIdx = (inplace || (!tokenStateOut && outFinal));
        const uint32_t stateCap = t.sBlockNum;
        const uint32_t stateOutCap = t.stateOutCapacity > 0U ? t.stateOutCapacity : (tokenStateOut ? T : stateCap);

        // Zero-division task -> (batch, head, vBlockIdx) mapping (host guarantees 1 task/core).
        uint32_t bh = blockIdx;
        uint32_t vb = 0U;
        if (vBlockNum > 1U) {
            bh = 0U;
            vb = blockIdx;
            while (vb >= vBlockNum) {
                vb -= vBlockNum;
                ++bh;
            }
        }
        uint32_t batch = 0U;
        uint32_t head = bh;
        while (head >= NV) {
            head -= NV;
            ++batch;
        }
        if (batch >= B) {
            return;
        }

        // Resolve V range [vBegin, vEnd) without division.
        uint32_t vBegin = 0U;
        uint32_t vEnd = realV;
        if (vBlockNum > 1U) {
            const uint32_t totalUnits = (realV + SHORT_FP32_PER_BLOCK - 1U) >> 3;
            uint32_t uBase = 0U;
            uint32_t uRem = totalUnits;
            while (uRem >= vBlockNum) {
                uRem -= vBlockNum;
                ++uBase;
            }
            const uint32_t uStart = vb * uBase + (vb < uRem ? vb : uRem);
            const uint32_t uCount = uBase + (vb < uRem ? 1U : 0U);
            vBegin = uStart << 3;
            vEnd = (uStart + uCount) << 3;
            if (vEnd > realV) {
                vEnd = realV;
            }
        }
        const uint32_t rows = vEnd - vBegin;
        constexpr uint32_t inEpb = SHORT_DATA_BLOCK_BYTES / sizeof(inType);
        constexpr uint32_t outEpb = SHORT_DATA_BLOCK_BYTES / sizeof(outType);
        constexpr uint32_t vAlign = (inEpb > outEpb) ? inEpb : outEpb; // 8 for FP32, 16 for BF16/FP16
        const uint32_t pitch = ((rows + vAlign - 1U) / vAlign) * vAlign;
        const uint32_t alignK = ((realK + 15U) >> 4) << 4;
        const uint32_t pow2K = realK <= 8U ? 8U : (realK <= 16U ? 16U : (realK <= 32U ? 32U : 64U));
        const uint32_t kPitch = (pow2K < inEpb) ? inEpb : pow2K;
        const uint32_t qkDstPitch = StateVFirst ? alignK : kPitch;
        const uint32_t gDstPitch = StateVFirst ? alignK : pow2K;

        GlobalTensor<inType> queryGm;
        GlobalTensor<inType> keyGm;
        GlobalTensor<inType> valueGm;
        GlobalTensor<float> gateGm;
        GlobalTensor<inType> betaGm;
        GlobalTensor<outType> attnOutGm;
        GlobalTensor<float> initStateGm;
        GlobalTensor<float> finalStateGm;
        queryGm.SetGlobalBuffer((__gm__ inType *)query, 0);
        keyGm.SetGlobalBuffer((__gm__ inType *)key, 0);
        valueGm.SetGlobalBuffer((__gm__ inType *)value, 0);
        gateGm.SetGlobalBuffer((__gm__ float *)gate, 0);
        betaGm.SetGlobalBuffer((__gm__ inType *)beta, 0);
        attnOutGm.SetGlobalBuffer((__gm__ outType *)attnOut, 0);
        initStateGm.SetGlobalBuffer((__gm__ float *)initState, 0);
        finalStateGm.SetGlobalBuffer((__gm__ float *)finalState, 0);

        auto h = ub[0];
        auto tmp = ub[10240];
        auto q = ub[36864];
        auto k = ub[37376];
        auto g = ub[37888];
        auto v = ub[38400];
        auto out = ub[39680];
        auto delta = ub[40960];
        auto betaUb = ub[41120];
        auto raw = ub[41280].template ReinterpretCast<inType>();
        auto result = ub[43040].template ReinterpretCast<outType>();

        // Batch-load cu_seqlens, 1D/2D ssm_state_indices (up to 64 elems), and num_accepted_tokens
        // via int32_t CopyMetaBytes (zero DataCopyPad<int64_t> bloat, zero GM DCCI stalls).
        int64_t seq0 = 0;
        int64_t seq1 = 0;
        auto metaI32 = ub[44320].template ReinterpretCast<int32_t>();
        auto metaI64 = ub[44320].template ReinterpretCast<int64_t>();
        auto idxUb32 = ub[44848].template ReinterpretCast<int32_t>();
        auto idxUb64 = ub[44848].template ReinterpretCast<int64_t>();
        auto accUb32 = ub[45104].template ReinterpretCast<int32_t>();
        auto accUb64 = ub[45104].template ReinterpretCast<int64_t>();
        const uint32_t idxElems = (t.ssmStateStride > 0U) ? t.ssmStateLen : T;
        const bool batchIdx = hasIdx && t.ssmIndexStep <= 1U && idxElems > 0U && idxElems <= 64U;
        const bool batchAcc = hasIdx && hasAcc && B <= 64U;
        if (hasCu) {
            CopyMetaBytes(metaI32, cuSeqlens, (B + 1U) * ((t.cuSeqlensDtype == 0U) ? 4U : 8U));
        }
        if (batchIdx) {
            CopyMetaBytes(idxUb32, ssmStateIndices, idxElems * ((t.ssmStateIndicesDtype == 0U) ? 4U : 8U));
        }
        if (batchAcc) {
            CopyMetaBytes(accUb32, numAcceptedTokens, B * ((t.acceptedTokensDtype == 0U) ? 4U : 8U));
        }
        const bool hasMetaWave = (hasCu || batchIdx || batchAcc);
        if (hasMetaWave) {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        const bool hPrefetched = (!hasIdx && batch < stateCap);
        if (hPrefetched) {
            const uint64_t initOff0 =
                static_cast<uint64_t>(batch) * t.stateInStride0 + static_cast<uint64_t>(head) * t.stateInStride1;
            if constexpr (!StateVFirst) {
                CopyRowsPadIn(h, initStateGm, initOff0 + vBegin, static_cast<uint16_t>(realK), rows, pitch,
                              t.stateInStride2);
            } else {
                CopyRowsPadIn(h, initStateGm, initOff0 + static_cast<uint64_t>(vBegin) * t.stateInStride2,
                              static_cast<uint16_t>(rows), realK, alignK, t.stateInStride2);
            }
        }
        if (hasMetaWave) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        bool cuValid = true;
        if (hasCu) {
            int64_t prev = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(metaI32.GetValue(0))
                                                    : metaI64.GetValue(0);
            if (prev != 0) {
                cuValid = false;
            }
            for (uint32_t i = 0U; cuValid && i < B; ++i) {
                const int64_t cur = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(metaI32.GetValue(i + 1U))
                                                             : metaI64.GetValue(i + 1U);
                const int64_t len = cur - prev;
                if (cur < prev || cur > static_cast<int64_t>(T) ||
                    (hasIdx && t.ssmStateStride > 0U && needsPerTokenIdx &&
                     len > static_cast<int64_t>(t.ssmStateStride))) {
                    cuValid = false;
                    break;
                }
                if (i == batch) {
                    seq0 = prev;
                    seq1 = cur;
                }
                prev = cur;
            }
            if (cuValid && prev > static_cast<int64_t>(T)) {
                cuValid = false;
            }
        } else {
            if (hasIdx && t.ssmStateStride > 0U && needsPerTokenIdx &&
                static_cast<int64_t>(t.seqLen) > static_cast<int64_t>(t.ssmStateStride)) {
                cuValid = false;
            }
            seq0 = static_cast<int64_t>(batch) * static_cast<int64_t>(t.seqLen);
            seq1 = seq0 + static_cast<int64_t>(t.seqLen);
        }
        if (!cuValid) {
            if (hPrefetched) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            return;
        }

        const uint32_t seqLen = static_cast<uint32_t>(seq1 - seq0);

        // Fast empty-sequence state copy (out-of-line so hot non-empty path stays compact in L1 I-cache).
        if (seqLen == 0U) {
            if (hPrefetched) {
                if (!inplace && outFinal && batch < stateOutCap) {
                    StoreEmptySeqState(finalStateGm, h, t, batch, head, vBegin, rows, realK, alignK, pitch);
                } else {
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
            }
            return;
        }

        if (!hasIdx && (batch >= stateCap || (shouldStore && batch >= stateOutCap))) {
            if (hPrefetched) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            return;
        }

        // Compute kh = head / (NV / NK) without hardware division.
        uint32_t kh = head;
        if (NV != NK) {
            uint32_t ratio = 0U;
            uint32_t rem = NV;
            while (rem >= NK) {
                rem -= NK;
                ++ratio;
            }
            kh = 0U;
            uint32_t hRem = head;
            while (hRem >= ratio) {
                hRem -= ratio;
                ++kh;
            }
        }
        const uint64_t hv = static_cast<uint64_t>(seq0) * NV + head;

        // Issue Q, K, V, G, Beta loads BEFORE ResolveIndexedSlots so MTE2 overlaps with index validation!
        LoadTileRows(q, raw, queryGm, static_cast<uint64_t>(seq0) * t.queryTokenStride + kh * t.queryHeadStride,
                     static_cast<uint16_t>(seqLen), realK, qkDstPitch, t.queryTokenStride);
        LoadTileRows(k, raw[512], keyGm, static_cast<uint64_t>(seq0) * t.keyTokenStride + kh * t.keyHeadStride,
                     static_cast<uint16_t>(seqLen), realK, qkDstPitch, t.keyTokenStride);
        LoadTileRows(v, raw[1024], valueGm,
                     static_cast<uint64_t>(seq0) * t.valueTokenStride + head * t.valueHeadStride + vBegin,
                     static_cast<uint16_t>(seqLen), rows, pitch, t.valueTokenStride);
        CopyRowsPadIn(g, gateGm, hv * realK, static_cast<uint16_t>(seqLen), realK, gDstPitch,
                      static_cast<uint64_t>(NV) * realK);
        {
            DataCopyExtParams bp{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(sizeof(inType)),
                                 static_cast<uint32_t>((NV - 1U) * sizeof(inType)), 0U, 0U};
            DataCopyPadExtParams<inType> bpad{false, 0, 0, 0};
            if constexpr (std::is_same<inType, float>::value) {
                DataCopyPad(betaUb, betaGm[hv], bp, bpad);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            } else {
                DataCopyPad(raw[2304], betaGm[hv], bp, bpad);
            }
        }

        uint64_t initSlot = batch;
        uint64_t tokenSlots[SHORT_TOKEN_WINDOW];
        if (hasIdx) {
            if (!ResolveIndexedSlots(t, ssmStateIndices, numAcceptedTokens,
                                     batchIdx, batchAcc, metaI32, metaI64,
                                     idxUb32, idxUb64, accUb32, accUb64,
                                     batch, stateCap, stateOutCap,
                                     hasCu, hasAcc, tokenStateOut, needsPerTokenIdx,
                                     initSlot, tokenSlots)) {
                if constexpr (std::is_same<inType, float>::value) {
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                return;
            }
            const uint64_t initial = initSlot * t.stateInStride0 + static_cast<uint64_t>(head) * t.stateInStride1;
            if constexpr (!StateVFirst) {
                CopyRowsPadIn(h, initStateGm, initial + vBegin, static_cast<uint16_t>(realK), rows, pitch,
                              t.stateInStride2);
            } else {
                CopyRowsPadIn(h, initStateGm, initial + static_cast<uint64_t>(vBegin) * t.stateInStride2,
                              static_cast<uint16_t>(rows), realK, alignK, t.stateInStride2);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        constexpr uint32_t betaPitch = SHORT_DATA_BLOCK_BYTES / sizeof(inType);

        if constexpr (!StateVFirst) {
            // K-first direct column reduction for ANY realK <= 64 and rows <= 64: ZERO TransDataTo5HD transposes!
            if (realK < pow2K) {
                Duplicate(h[realK * pitch], 0.0f, (pow2K - realK) * pitch);
            }
            if constexpr (!std::is_same<inType, float>::value) {
                Cast(betaUb, raw[2304], RoundMode::CAST_NONE, seqLen * 16U);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                Cast(q, raw, RoundMode::CAST_NONE, seqLen * kPitch);
                Cast(k, raw[512], RoundMode::CAST_NONE, seqLen * kPitch);
                Cast(v, raw[1024], RoundMode::CAST_NONE, seqLen * pitch);
                PipeBarrier<PIPE_V>();
            }
            const uint32_t coveredK = ((realK + 7U) >> 3) << 3;
            if (coveredK < pow2K) {
                const uint32_t gapK = pow2K - coveredK;
                for (uint32_t ti = 0U; ti < seqLen; ++ti) {
                    Duplicate(q[ti * kPitch + coveredK], 0.0f, gapK);
                    Duplicate(k[ti * kPitch + coveredK], 0.0f, gapK);
                    Duplicate(g[ti * pow2K + coveredK], 0.0f, gapK);
                }
                PipeBarrier<PIPE_V>();
            }
            auto qb = ub[20480];
            auto kb = ub[24576];
            auto gb = ub[28672];
            const uint32_t blocksPerTok = pow2K >> 3;
            Exp(g, g, seqLen * pow2K);
            if (t.scale != 1.0f) {
                Muls(q, q, t.scale, seqLen * kPitch);
            }
            if (kPitch == pow2K) {
                Brcb(kb, k, seqLen * blocksPerTok, {1, SHORT_FP32_PER_BLOCK});
            } else {
                for (uint32_t ti = 0U; ti < seqLen; ++ti) {
                    Brcb(kb[ti * pow2K * SHORT_FP32_PER_BLOCK], k[ti * kPitch], blocksPerTok,
                         {1, SHORT_FP32_PER_BLOCK});
                }
            }
            PipeBarrier<PIPE_V>();
            Brcb(gb, g, seqLen * blocksPerTok, {1, SHORT_FP32_PER_BLOCK});
            if (kPitch == pow2K) {
                Brcb(qb, q, seqLen * blocksPerTok, {1, SHORT_FP32_PER_BLOCK});
            } else {
                for (uint32_t ti = 0U; ti < seqLen; ++ti) {
                    Brcb(qb[ti * pow2K * SHORT_FP32_PER_BLOCK], q[ti * kPitch], blocksPerTok,
                         {1, SHORT_FP32_PER_BLOCK});
                }
            }
            PipeBarrier<PIPE_V>();
            if constexpr (std::is_same<inType, float>::value) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            } else {
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }

            const uint32_t tileElems = pow2K * pitch;
            const uint32_t ringSlots = (tileElems <= 1024U) ? 4U : ((tileElems <= 2048U) ? 2U : 1U);
            auto stateRing = ub[32768];
            for (uint32_t ti = 0U; ti < seqLen; ++ti) {
                const uint32_t bOff = ti * pow2K * SHORT_FP32_PER_BLOCK;
                const uint32_t vo = ti * pitch;
                const float w = betaUb.GetValue(ti * betaPitch);
                ColumnStepDirect(h, tmp, v[vo], out[vo], delta, qb[bOff], kb[bOff], gb[bOff], w, pow2K, pitch);
                if (shouldStore && (hasIdx || ti + 1U == seqLen)) {
                    const uint64_t dstSlot = hasIdx ? tokenSlots[ti] : initSlot;
                    const uint64_t dstOff = dstSlot * t.stateOutStride0 + static_cast<uint64_t>(head) * t.stateOutStride1;
                    const bool lastTok = (ti + 1U == seqLen);
                    const bool useRing = (!lastTok && ringSlots >= 2U);
                    const uint32_t slotId = useRing ? (ti % ringSlots) : 0U;
                    auto srcBuf = useRing ? stateRing[slotId * tileElems] : h;
                    if (useRing) {
                        if (ti >= ringSlots) {
                            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slotId));
                        }
                        Adds(srcBuf, h, 0.0f, tileElems);
                    }
                    const event_t evM3 = useRing ? EVENT_ID1 : EVENT_ID0;
                    SetFlag<HardEvent::V_MTE3>(evM3);
                    WaitFlag<HardEvent::V_MTE3>(evM3);
                    StoreTileRows(finalStateGm, dstOff + vBegin, srcBuf, static_cast<uint16_t>(realK), rows, pitch, t.stateOutStride2);
                    if (useRing) {
                        if (ti + ringSlots + 1U < seqLen) {
                            SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slotId));
                        }
                    } else if (!lastTok) {
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    }
                }
                if (ti + 1U < seqLen) {
                    PipeBarrier<PIPE_V>();
                }
            }
            if constexpr (std::is_same<outType, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                StoreTileRows(attnOutGm, hv * realV + vBegin, out, static_cast<uint16_t>(seqLen), rows, pitch, static_cast<uint64_t>(NV) * realV);
            } else {
                PipeBarrier<PIPE_V>();
                constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast(result, out, mode, seqLen * pitch);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                StoreTileRows(attnOutGm, hv * realV + vBegin, result, static_cast<uint16_t>(seqLen), rows, pitch, static_cast<uint64_t>(NV) * realV);
            }
        } else {
            // V-first short tile (StateVFirst == true), zero TPipe, multi-slot ring buffer for indexed writes!
            if constexpr (!std::is_same<inType, float>::value) {
                Cast(betaUb, raw[2304], RoundMode::CAST_NONE, seqLen * 16U);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                Cast(q, raw, RoundMode::CAST_NONE, seqLen * alignK);
                Cast(k, raw[512], RoundMode::CAST_NONE, seqLen * alignK);
                Cast(v, raw[1024], RoundMode::CAST_NONE, seqLen * pitch);
                PipeBarrier<PIPE_V>();
            }
            Exp(g, g, seqLen * alignK);
            if (t.scale != 1.0f) {
                Muls(q, q, t.scale, seqLen * alignK);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (std::is_same<inType, float>::value) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            } else {
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }

            const uint32_t tileElems = rows * alignK;
            const uint32_t ringSlots = (tileElems <= 4096U) ? 4U : ((tileElems <= 8192U) ? 2U : 1U);
            auto stateRing = ub[20480];
            for (uint32_t ti = 0U; ti < seqLen; ++ti) {
                const uint32_t ko = ti * alignK;
                const uint32_t vo = ti * pitch;
                const float w = betaUb.GetValue(ti * betaPitch);
                VFirstTileStep(h, tmp, q[ko], k[ko], v[vo], g[ko], out[vo], delta, w, rows, realK, alignK);
                if (shouldStore && (hasIdx || ti + 1U == seqLen)) {
                    const uint64_t dstSlot = hasIdx ? tokenSlots[ti] : initSlot;
                    const uint64_t dstOff = dstSlot * t.stateOutStride0 + static_cast<uint64_t>(head) * t.stateOutStride1;
                    const bool lastTok = (ti + 1U == seqLen);
                    const bool useRing = (!lastTok && ringSlots >= 2U);
                    const uint32_t slotId = useRing ? (ti % ringSlots) : 0U;
                    auto srcBuf = useRing ? stateRing[slotId * tileElems] : h;
                    if (useRing) {
                        if (ti >= ringSlots) {
                            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slotId));
                        }
                        Adds(srcBuf, h, 0.0f, tileElems);
                    }
                    const event_t evM3 = useRing ? EVENT_ID1 : EVENT_ID0;
                    SetFlag<HardEvent::V_MTE3>(evM3);
                    WaitFlag<HardEvent::V_MTE3>(evM3);
                    StoreTileRows(finalStateGm, dstOff + static_cast<uint64_t>(vBegin) * t.stateOutStride2,
                                  srcBuf, static_cast<uint16_t>(rows), realK, alignK, t.stateOutStride2);
                    if (useRing) {
                        if (ti + ringSlots + 1U < seqLen) {
                            SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slotId));
                        }
                    } else if (!lastTok) {
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    }
                }
                if (ti + 1U < seqLen) {
                    PipeBarrier<PIPE_V>();
                }
            }
            if constexpr (std::is_same<outType, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                StoreTileRows(attnOutGm, hv * realV + vBegin, out, static_cast<uint16_t>(seqLen), rows, pitch, static_cast<uint64_t>(NV) * realV);
            } else {
                PipeBarrier<PIPE_V>();
                constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast(result, out, mode, seqLen * pitch);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                StoreTileRows(attnOutGm, hv * realV + vBegin, result, static_cast<uint16_t>(seqLen), rows, pitch, static_cast<uint64_t>(NV) * realV);
            }
        }
    }

private:
    __aicore__ __attribute__((noinline)) void StoreEmptySeqState(
        GlobalTensor<float> &finalStateGm, const LocalTensor<float> &h,
        const RecurrentKdaTilingData &t, uint32_t batch, uint32_t head,
        uint32_t vBegin, uint32_t rows, uint32_t realK, uint32_t alignK, uint32_t pitch)
    {
        const uint64_t outOff = static_cast<uint64_t>(batch) * t.stateOutStride0 +
                                static_cast<uint64_t>(head) * t.stateOutStride1;
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        if constexpr (StateVFirst) {
            StoreTileRows(finalStateGm, outOff + static_cast<uint64_t>(vBegin) * t.stateOutStride2,
                          h, static_cast<uint16_t>(rows), realK, alignK, t.stateOutStride2);
        } else {
            StoreTileRows(finalStateGm, outOff + vBegin,
                          h, static_cast<uint16_t>(realK), rows, pitch, t.stateOutStride2);
        }
    }

    __aicore__ inline uint64_t LoadIdxSlot(
        const RecurrentKdaTilingData &t, uint32_t stateCap, uint32_t stepMul, bool batchIdx1d,
        const LocalTensor<int32_t> &idxUb32, const LocalTensor<int64_t> &idxUb64,
        GlobalTensor<int32_t> &idxI32Gm, GlobalTensor<int64_t> &idxI64Gm,
        uint64_t bIdx, int64_t s0, int64_t tok)
    {
        uint64_t metaOff = 0;
        if (t.ssmStateStride > 0U) {
            if (tok < s0) {
                return SHORT_INVALID_SLOT;
            }
            const uint64_t st = static_cast<uint64_t>(tok - s0);
            if (st >= t.ssmStateStride) {
                return SHORT_INVALID_SLOT;
            }
            metaOff = bIdx * t.ssmStateStride + st;
        } else {
            if (tok < 0) {
                return SHORT_INVALID_SLOT;
            }
            metaOff = static_cast<uint64_t>(tok);
        }
        if (t.ssmStateLen > 0U && metaOff >= t.ssmStateLen) {
            return SHORT_INVALID_SLOT;
        }
        const uint64_t elemOff = metaOff * stepMul;
        int64_t val = 0;
        if (batchIdx1d) {
            val = (t.ssmStateIndicesDtype == 0U)
                      ? static_cast<int64_t>(idxUb32.GetValue(static_cast<uint32_t>(metaOff)))
                      : idxUb64.GetValue(static_cast<uint32_t>(metaOff));
        } else {
            val = (t.ssmStateIndicesDtype == 0U)
                      ? static_cast<int64_t>(idxI32Gm.GetValue(elemOff))
                      : idxI64Gm.GetValue(elemOff);
        }
        if (val < 0 || val >= static_cast<int64_t>(stateCap)) {
            return SHORT_INVALID_SLOT;
        }
        return static_cast<uint64_t>(val);
    }

    __aicore__ inline bool ResolveIndexedSlots(
        const RecurrentKdaTilingData &t, GM_ADDR ssmStateIndices, GM_ADDR numAcceptedTokens,
        bool batchIdx1d, bool batchAcc,
        const LocalTensor<int32_t> &metaI32, const LocalTensor<int64_t> &metaI64,
        const LocalTensor<int32_t> &idxUb32, const LocalTensor<int64_t> &idxUb64,
        const LocalTensor<int32_t> &accUb32, const LocalTensor<int64_t> &accUb64,
        uint32_t batch, uint32_t stateCap, uint32_t stateOutCap,
        bool hasCu, bool hasAcc, bool tokenStateOut, bool needsPerTokenIdx,
        uint64_t &initSlot, uint64_t *tokenSlots)
    {
        GlobalTensor<int32_t> idxI32Gm, accI32Gm;
        GlobalTensor<int64_t> idxI64Gm, accI64Gm;
        idxI32Gm.SetGlobalBuffer((__gm__ int32_t *)ssmStateIndices, 0);
        idxI64Gm.SetGlobalBuffer((__gm__ int64_t *)ssmStateIndices, 0);
        accI32Gm.SetGlobalBuffer((__gm__ int32_t *)numAcceptedTokens, 0);
        accI64Gm.SetGlobalBuffer((__gm__ int64_t *)numAcceptedTokens, 0);
        const uint32_t stepMul = t.ssmIndexStep > 1U ? t.ssmIndexStep : 1U;
        for (uint32_t bi = 0U; bi <= batch; ++bi) {
            const int64_t b0 = hasCu
                ? ((t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(metaI32.GetValue(bi)) : metaI64.GetValue(bi))
                : static_cast<int64_t>(bi) * static_cast<int64_t>(t.seqLen);
            const int64_t b1 = hasCu
                ? ((t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(metaI32.GetValue(bi + 1U)) : metaI64.GetValue(bi + 1U))
                : b0 + static_cast<int64_t>(t.seqLen);
            const int64_t blen = b1 - b0;
            if (blen == 0) {
                continue;
            }
            if (tokenStateOut && b0 + blen > static_cast<int64_t>(stateOutCap)) {
                return false;
            }
            uint64_t biInit = SHORT_INVALID_SLOT;
            if (hasAcc) {
                int64_t acc = 0;
                if (batchAcc) {
                    acc = (t.acceptedTokensDtype == 0U) ? static_cast<int64_t>(accUb32.GetValue(bi))
                                                        : accUb64.GetValue(bi);
                } else {
                    acc = (t.acceptedTokensDtype == 0U) ? static_cast<int64_t>(accI32Gm.GetValue(bi))
                                                        : accI64Gm.GetValue(bi);
                }
                const int64_t maxAcc = (t.ssmStateStride > 0U) ? static_cast<int64_t>(t.ssmStateStride) : blen;
                if (acc <= 0 || acc > maxAcc) {
                    return false;
                }
                biInit = LoadIdxSlot(t, stateCap, stepMul, batchIdx1d, idxUb32, idxUb64, idxI32Gm, idxI64Gm,
                                     bi, b0, b0 + acc - 1);
            } else {
                biInit = LoadIdxSlot(t, stateCap, stepMul, batchIdx1d, idxUb32, idxUb64, idxI32Gm, idxI64Gm,
                                     bi, b0, b0);
            }
            if (biInit == SHORT_INVALID_SLOT) {
                return false;
            }
            if (bi == batch) {
                initSlot = biInit;
            }
            if (needsPerTokenIdx) {
                if (t.ssmStateStride > 0U && blen > static_cast<int64_t>(t.ssmStateStride)) {
                    return false;
                }
                for (int64_t st = 0; st < blen; ++st) {
                    const uint64_t sl = LoadIdxSlot(t, stateCap, stepMul, batchIdx1d, idxUb32, idxUb64,
                                                    idxI32Gm, idxI64Gm, bi, b0, b0 + st);
                    if (sl == SHORT_INVALID_SLOT || sl >= stateOutCap) {
                        return false;
                    }
                    if (bi == batch) {
                        tokenSlots[st] = sl;
                    }
                }
            } else if (bi == batch && tokenStateOut) {
                for (int64_t st = 0; st < blen; ++st) {
                    tokenSlots[st] = static_cast<uint64_t>(b0 + st);
                }
            }
        }
        return true;
    }

    __aicore__ inline void CopyMetaBytes(const LocalTensor<int32_t> &dst, GM_ADDR srcAddr, uint32_t bytes)
    {
        GlobalTensor<int32_t> gm;
        gm.SetGlobalBuffer((__gm__ int32_t *)srcAddr, 0);
        if ((bytes & 31U) == 0U && (reinterpret_cast<uint64_t>(srcAddr) & 31U) == 0U) {
            DataCopy(dst, gm, DataCopyParams{1, static_cast<uint16_t>(bytes >> 5), 0, 0});
        } else {
            DataCopyExtParams p{1, bytes, 0, 0, 0};
            DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            DataCopyPad(dst, gm, p, pad);
        }
    }

    template <typename T>
    __aicore__ inline void CopyRowsPadIn(LocalTensor<T> dst, GlobalTensor<T> &src, uint64_t offset,
                                         uint16_t rows, uint32_t realLen, uint32_t alignLen,
                                         uint64_t srcRowStride)
    {
        constexpr uint32_t epb = SHORT_DATA_BLOCK_BYTES / sizeof(T);
        if (realLen == alignLen && ((realLen * sizeof(T)) & 31U) == 0U &&
            (rows == 1U || srcRowStride == realLen) &&
            (reinterpret_cast<uint64_t>(src.GetPhyAddr(offset)) & 31U) == 0U) {
            const uint16_t blocks = static_cast<uint16_t>((static_cast<uint32_t>(rows) * realLen) / epb);
            DataCopy(dst, src[offset], DataCopyParams{1, blocks, 0, 0});
            return;
        }
        const uint32_t rowBlocks = (realLen + epb - 1U) / epb;
        const uint32_t ubBlocks = alignLen / epb;
        const uint32_t gapBlocks = ubBlocks - rowBlocks;
        const uint8_t rightPad = static_cast<uint8_t>(rowBlocks * epb - realLen);
        DataCopyExtParams params{
            rows, static_cast<uint32_t>(realLen * sizeof(T)),
            static_cast<uint32_t>((srcRowStride - realLen) * sizeof(T)),
            gapBlocks, 0};
        DataCopyPadExtParams<T> padParams{rightPad > 0U, 0, rightPad, 0};
        DataCopyPad(dst, src[offset], params, padParams);
    }

    template <typename T>
    __aicore__ inline void LoadTileRows(LocalTensor<float> dst, LocalTensor<T> raw, GlobalTensor<T> &src,
                                        uint64_t offset, uint16_t rows, uint32_t width, uint32_t pitch,
                                        uint64_t stride)
    {
        if constexpr (std::is_same<T, float>::value) {
            CopyRowsPadIn(dst, src, offset, rows, width, pitch, stride);
        } else {
            CopyRowsPadIn(raw, src, offset, rows, width, pitch, stride);
        }
    }

    template <typename T>
    __aicore__ inline void StoreTileRows(GlobalTensor<T> &dst, uint64_t offset, LocalTensor<T> src,
                                         uint16_t rows, uint32_t width, uint32_t pitch, uint64_t stride)
    {
        constexpr uint32_t epb = SHORT_DATA_BLOCK_BYTES / sizeof(T);
        if (width == pitch && ((width * sizeof(T)) & 31U) == 0U &&
            (rows == 1U || stride == width) &&
            (reinterpret_cast<uint64_t>(dst.GetPhyAddr(offset)) & 31U) == 0U) {
            const uint16_t blocks = static_cast<uint16_t>((static_cast<uint32_t>(rows) * width) / epb);
            DataCopy(dst[offset], src, DataCopyParams{1, blocks, 0, 0});
            return;
        }
        const uint32_t rowBlocks = (width + epb - 1U) / epb;
        DataCopyExtParams params{
            rows, static_cast<uint32_t>(width * sizeof(T)),
            pitch / epb - rowBlocks,
            static_cast<uint32_t>((stride - width) * sizeof(T)), 0};
        DataCopyPad(dst[offset], src, params);
    }

    __aicore__ inline void ColumnDot(const LocalTensor<float> &tmp, const LocalTensor<float> &state,
                                     const LocalTensor<float> &coeff, const LocalTensor<float> &dst,
                                     uint32_t pow2K, uint32_t pitch)
    {
        const uint8_t stride = static_cast<uint8_t>(pitch >> 3);
        Mul(tmp, state, coeff, pitch, static_cast<uint8_t>(pow2K), {1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t halfRows = pow2K >> 1; halfRows > 1U; halfRows >>= 1) {
            Add(tmp, tmp, tmp[halfRows * pitch], halfRows * pitch);
            PipeBarrier<PIPE_V>();
        }
        Add(dst, tmp, tmp[pitch], pitch);
    }

    __aicore__ inline void ColumnStepDirect(const LocalTensor<float> &state, const LocalTensor<float> &tmp,
                                            const LocalTensor<float> &v, const LocalTensor<float> &out,
                                            const LocalTensor<float> &delta, const LocalTensor<float> &qb,
                                            const LocalTensor<float> &kb, const LocalTensor<float> &gb,
                                            float betaVal, uint32_t pow2K, uint32_t pitch)
    {
        const uint8_t stride = static_cast<uint8_t>(pitch >> 3);
        Mul(state, state, gb, pitch, static_cast<uint8_t>(pow2K), {1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
        ColumnDot(tmp, state, kb, delta, pow2K, pitch);
        PipeBarrier<PIPE_V>();
        Sub(delta, v, delta, pitch);
        PipeBarrier<PIPE_V>();
        Muls(delta, delta, betaVal, pitch);
        PipeBarrier<PIPE_V>();
        MulAddDst(state, kb, delta, pitch, static_cast<uint8_t>(pow2K), {1, 0, 1, stride, 1, 0});
        PipeBarrier<PIPE_V>();
        ColumnDot(tmp, state, qb, out, pow2K, pitch);
    }

    __aicore__ inline void VFirstTileStep(const LocalTensor<float> &state, const LocalTensor<float> &tmp,
                                          const LocalTensor<float> &q, const LocalTensor<float> &k,
                                          const LocalTensor<float> &v, const LocalTensor<float> &gate,
                                          const LocalTensor<float> &out, const LocalTensor<float> &delta,
                                          float betaVal, uint32_t rows, uint32_t realK, uint32_t alignK)
    {
        const uint8_t stride = static_cast<uint8_t>(alignK >> 3);
        const uint8_t repeat = static_cast<uint8_t>(rows);
        const uint64_t mask = realK;
        Mul(state, state, gate, mask, repeat, {1, 1, 1, stride, stride, 0});
        PipeBarrier<PIPE_V>();
        Mul(tmp, state, k, mask, repeat, {1, 1, 1, stride, stride, 0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(delta, tmp, mask, repeat, 1, 1, stride);
        PipeBarrier<PIPE_V>();
        Sub(delta, v, delta, rows);
        PipeBarrier<PIPE_V>();
        Muls(delta, delta, betaVal, rows);
        PipeBarrier<PIPE_V>();
        Brcb(tmp, delta, (rows + SHORT_FP32_PER_BLOCK - 1U) >> 3, {1, SHORT_FP32_PER_BLOCK});
        PipeBarrier<PIPE_V>();
        MulAddDst(state, tmp, k, mask, repeat, {1, 0, 1, stride, 1, 0});
        PipeBarrier<PIPE_V>();
        Mul(tmp, state, q, mask, repeat, {1, 1, 1, stride, stride, 0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(out, tmp, mask, repeat, 1, 1, stride);
    }
};

constexpr float DECODE_QK_L2NORM_EPS = 1e-6f;

template <typename inType, typename outType, bool RawGate, uint32_t D>
class DecodeEngine {
public:
    __aicore__ inline void Run(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR beta,
                               GM_ADDR initState, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
                               GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR attnOut, GM_ADDR finalState,
                               const RecurrentKdaTilingData &t)
    {
        const uint32_t blockDim = static_cast<uint32_t>(GetBlockNum());
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blockIdx >= blockDim) {
            return;
        }
        InitSocState();

        // Static UB ownership (192 KiB = 49152 floats, zero TPipe overhead).
        LocalTensor<float> ub(TPosition::VECCALC, 0, 49152);

        const uint32_t B = t.b;
        const uint32_t NV = t.nv;
        const uint32_t totalTasks = B * NV;
        const uint32_t baseTasks = totalTasks / blockDim;
        const uint32_t extraTasks = totalTasks % blockDim;
        const uint32_t taskBegin = blockIdx * baseTasks + (blockIdx < extraTasks ? blockIdx : extraTasks);
        const uint32_t n = baseTasks + (blockIdx < extraTasks ? 1U : 0U);
        if (n == 0U) {
            return;
        }

        if constexpr (D == 64U) {
            RunD64(query, key, value, gate, beta, initState, cuSeqlens, ssmStateIndices,
                   aLog, dtBias, attnOut, finalState, t, ub, taskBegin, n);
        } else {
            RunD128(query, key, value, gate, beta, initState, cuSeqlens, ssmStateIndices,
                    aLog, dtBias, attnOut, finalState, t, ub, taskBegin, n);
        }
    }

private:
    __aicore__ inline void CopyVecIn(LocalTensor<float> dst, GlobalTensor<float> &src, uint64_t offset, uint32_t count)
    {
        if (count >= 8U && (count & 7U) == 0U &&
            (reinterpret_cast<uint64_t>(src.GetPhyAddr(offset)) & 31U) == 0U) {
            DataCopy(dst, src[offset], DataCopyParams{1, static_cast<uint16_t>(count >> 3), 0, 0});
        } else {
            DataCopyExtParams p{1, count * 4U, 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(dst, src[offset], p, pad);
        }
    }

    __aicore__ inline void CopyInTypeVec(LocalTensor<inType> dst, GlobalTensor<inType> &src, uint64_t offset, uint32_t count)
    {
        constexpr uint32_t epb = 32U / sizeof(inType);
        if (count >= epb && (count % epb) == 0U &&
            (reinterpret_cast<uint64_t>(src.GetPhyAddr(offset)) & 31U) == 0U) {
            DataCopy(dst, src[offset], DataCopyParams{1, static_cast<uint16_t>(count / epb), 0, 0});
        } else {
            DataCopyExtParams p{1, static_cast<uint32_t>(count * sizeof(inType)), 0, 0, 0};
            DataCopyPadExtParams<inType> pad{false, 0, 0, 0};
            DataCopyPad(dst, src[offset], p, pad);
        }
    }

    // Always copy metadata as int32_t (never DataCopyPad<int64_t>) and use DataCopyParams (zero assert bloat).
    __aicore__ inline void CopyMetaBytes(const LocalTensor<int32_t> &dst, GM_ADDR srcAddr, uint32_t bytes)
    {
        GlobalTensor<int32_t> gm;
        gm.SetGlobalBuffer((__gm__ int32_t *)srcAddr, 0);
        if ((bytes & 31U) == 0U && (reinterpret_cast<uint64_t>(srcAddr) & 31U) == 0U) {
            DataCopy(dst, gm, DataCopyParams{1, static_cast<uint16_t>(bytes >> 5), 0, 0});
        } else {
            DataCopyExtParams p{1, bytes, 0, 0, 0};
            DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            DataCopyPad(dst, gm, p, pad);
        }
    }

    __aicore__ inline void LoadMeta(const LocalTensor<float> &metaBase, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
                                    const RecurrentKdaTilingData &t)
    {
        const uint32_t B = t.b;
        const uint32_t T = t.t;
        auto cuI32 = metaBase[0].template ReinterpretCast<int32_t>();
        auto idxI32 = metaBase[1040].template ReinterpretCast<int32_t>();
        CopyMetaBytes(cuI32, cuSeqlens, (B + 1U) * ((t.cuSeqlensDtype == 0U) ? 4U : 8U));
        CopyMetaBytes(idxI32, ssmStateIndices, T * ((t.ssmStateIndicesDtype == 0U) ? 4U : 8U));
    }

    // Returns 0 = invalid, 1 = allSingle valid, 2 = non-uniform valid cu_seqlens.
    __aicore__ inline uint32_t ValidateCu(const LocalTensor<float> &metaBase, const RecurrentKdaTilingData &t)
    {
        auto cuI32 = metaBase[0].template ReinterpretCast<int32_t>();
        auto cuI64 = metaBase[0].template ReinterpretCast<int64_t>();
        const uint32_t B = t.b;
        const uint32_t T = t.t;
        int64_t prev = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuI32.GetValue(0)) : cuI64.GetValue(0);
        if (prev != 0) {
            return 0U;
        }
        bool allSingle = true;
        for (uint32_t i = 0U; i < B; ++i) {
            const int64_t cur = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuI32.GetValue(i + 1U))
                                                         : cuI64.GetValue(i + 1U);
            if (cur < prev || cur > static_cast<int64_t>(T)) {
                return 0U;
            }
            if (cur - prev != 1) {
                allSingle = false;
            }
            prev = cur;
        }
        if (prev > static_cast<int64_t>(T)) {
            return 0U;
        }
        return allSingle ? 1U : 2U;
    }

    __aicore__ inline bool ValidateAllSingleSlots(const LocalTensor<float> &metaBase, const RecurrentKdaTilingData &t)
    {
        const uint32_t B = t.b;
        const uint32_t stateCap = t.sBlockNum;
        const uint32_t stateOutCap = t.stateOutCapacity > 0U ? t.stateOutCapacity : stateCap;
        const uint32_t limitCap = stateCap < stateOutCap ? stateCap : stateOutCap;
        if (t.ssmStateLen > 0U && B > t.ssmStateLen) {
            return false;
        }
        auto idxI32 = metaBase[1040].template ReinterpretCast<int32_t>();
        auto idxI64 = metaBase[1040].template ReinterpretCast<int64_t>();
        for (uint32_t i = 0U; i < B; ++i) {
            const int64_t sl = (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxI32.GetValue(i))
                                                              : idxI64.GetValue(i);
            if (sl < 0 || sl >= static_cast<int64_t>(limitCap)) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline void SoftplusVecInline(const LocalTensor<float> &xBuf, const LocalTensor<float> &scratch, uint32_t count)
    {
        LocalTensor<float> uBuf = scratch[0];
        LocalTensor<float> loBuf = scratch[count];
        LocalTensor<float> wBuf = scratch[2U * count];
        LocalTensor<float> polyBuf = scratch[3U * count];
        Abs(uBuf, xBuf, count);
        PipeBarrier<PIPE_V>();
        Muls(uBuf, uBuf, -1.0f, count);
        Maxs(xBuf, xBuf, 0.0f, count);
        PipeBarrier<PIPE_V>();
        Exp(uBuf, uBuf, count);
        PipeBarrier<PIPE_V>();
        Mins(loBuf, uBuf, 0.015625f, count);
        PipeBarrier<PIPE_V>();
        Sub(wBuf, uBuf, loBuf, count);
        Muls(polyBuf, loBuf, 1.0f / 3.0f, count);
        PipeBarrier<PIPE_V>();
        Muls(wBuf, wBuf, 64.0f / 65.0f, count);
        Adds(polyBuf, polyBuf, -0.5f, count);
        PipeBarrier<PIPE_V>();
        Adds(wBuf, wBuf, 1.0f, count);
        Mul(polyBuf, polyBuf, loBuf, count);
        PipeBarrier<PIPE_V>();
        Ln(wBuf, wBuf, count);
        Adds(polyBuf, polyBuf, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Mul(polyBuf, polyBuf, loBuf, count);
        Add(xBuf, xBuf, wBuf, count);
        PipeBarrier<PIPE_V>();
        Add(xBuf, xBuf, polyBuf, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DecodeColumnSum(const LocalTensor<float> &tmp, const LocalTensor<float> &h,
                                           const LocalTensor<float> &coeff, const LocalTensor<float> &dst)
    {
        Mul(tmp, h, coeff, 64, D, {1, 1, 0, 8, D / 8, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t halfRows = D / 2; halfRows > 1U; halfRows >>= 1) {
            Add(tmp, tmp, tmp[halfRows * 64], halfRows * 64);
            PipeBarrier<PIPE_V>();
        }
        Add(dst, tmp, tmp[64], 64);
    }

    __aicore__ inline void IssueStateRangeD64(
        const LocalTensor<float> &ub, GlobalTensor<float> &initStateGm,
        uint64_t inBaseA, uint64_t inBaseB, uint32_t n0, uint32_t startIdx, uint32_t count)
    {
        const uint32_t endIdx = startIdx + count;
        if (endIdx <= n0) {
            DataCopy(ub[startIdx * 4096U], initStateGm[inBaseA + static_cast<uint64_t>(startIdx) * 4096ULL],
                     DataCopyParams{1, static_cast<uint16_t>(count * 512U), 0, 0});
        } else if (startIdx >= n0) {
            DataCopy(ub[startIdx * 4096U], initStateGm[inBaseB + static_cast<uint64_t>(startIdx - n0) * 4096ULL],
                     DataCopyParams{1, static_cast<uint16_t>(count * 512U), 0, 0});
        } else {
            const uint32_t cA = n0 - startIdx;
            const uint32_t cB = endIdx - n0;
            DataCopy(ub[startIdx * 4096U], initStateGm[inBaseA + static_cast<uint64_t>(startIdx) * 4096ULL],
                     DataCopyParams{1, static_cast<uint16_t>(cA * 512U), 0, 0});
            DataCopy(ub[n0 * 4096U], initStateGm[inBaseB],
                     DataCopyParams{1, static_cast<uint16_t>(cB * 512U), 0, 0});
        }
    }

    __aicore__ inline void ComputeHeadSingleD64(
        const LocalTensor<float> &h, const LocalTensor<float> &tmp,
        const LocalTensor<float> &qb, const LocalTensor<float> &kb, const LocalTensor<float> &gb,
        const LocalTensor<float> &qRow, const LocalTensor<float> &kRow, const LocalTensor<float> &gRow,
        const LocalTensor<float> &delta, const LocalTensor<float> &outRow, float betaVal)
    {
        Brcb(qb, qRow, 8, {1, 8});
        Brcb(kb, kRow, 8, {1, 8});
        Brcb(gb, gRow, 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(h, h, gb, 64, 64, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        DecodeColumnSum(tmp, h, kb, tmp);
        PipeBarrier<PIPE_V>();
        Sub(delta, delta, tmp, 64);
        PipeBarrier<PIPE_V>();
        Muls(delta, delta, betaVal, 64);
        PipeBarrier<PIPE_V>();
        MulAddDst(h, kb, delta, 64, 64, {1, 0, 1, 8, 1, 0});
        PipeBarrier<PIPE_V>();
        DecodeColumnSum(tmp, h, qb, outRow);
        PipeBarrier<PIPE_V>();
    }

    // D == 64: ALL n <= 7 state heads live in ub[0..28672) simultaneously!
    // Compact single-head loop (~5 KB ELF -> ZERO ZerosLike L1 I-cache eviction!) +
    // 2-stage staggered MTE2 bursts + contiguous multi-head MTE3 burst (0.84 us) +
    // vectorized -exp(A_log) + early beta V_S + DataCopyParams/CopyMetaBytes.
    __aicore__ inline void RunD64(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR beta,
                                  GM_ADDR initState, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
                                  GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR attnOut, GM_ADDR finalState,
                                  const RecurrentKdaTilingData &t, const LocalTensor<float> &ub,
                                  uint32_t taskBegin, uint32_t n)
    {
        // UB layout (total 39232 floats = 153.25 KiB < 192 KiB):
        //   [0, 28672)     : state[0..6] (7 * 4096 floats = 112 KiB)
        //   [28672, 32768) : tmp (4096 floats; narrow q/k/v/g/beta + dtBias during init)
        //   [32768, 33280) : qb (512 floats)
        //   [33280, 33792) : kb (512 floats)
        //   [33792, 34304) : gb (512 floats)
        //   [34304, 34752) : q (448 floats)
        //   [34752, 35200) : k (448 floats)
        //   [35200, 35648) : g (448 floats)
        //   [35648, 36096) : v (448 floats)
        //   [36096, 36544) : out (448 floats)
        //   [36544, 36560) : betaUb (16 floats)
        //   [36560, 36576) : norm (16 floats)
        //   [36576, 36640) : aUb (64 floats)
        //   [36640, 37152) : aBrcb (512 floats = 64 * 8)
        //   [37152, 39232) : meta (cu[0..1040) + idx[1040..2080))
        auto tmp = ub[28672];
        auto narrow = tmp.template ReinterpretCast<inType>();
        auto qb = ub[32768];
        auto kb = ub[33280];
        auto gb = ub[33792];
        auto q = ub[34304];
        auto k = ub[34752];
        auto g = ub[35200];
        auto v = ub[35648];
        auto out = ub[36096];
        auto betaUb = ub[36544];
        auto norm = ub[36560];
        auto aUb = ub[36576];
        auto aBrcb = ub[36640];
        auto meta = ub[37152];

        GlobalTensor<inType> queryGm, keyGm, valueGm, betaGm;
        GlobalTensor<outType> attnOutGm;
        GlobalTensor<float> initStateGm, finalStateGm;
        queryGm.SetGlobalBuffer((__gm__ inType *)query, 0);
        keyGm.SetGlobalBuffer((__gm__ inType *)key, 0);
        valueGm.SetGlobalBuffer((__gm__ inType *)value, 0);
        betaGm.SetGlobalBuffer((__gm__ inType *)beta, 0);
        attnOutGm.SetGlobalBuffer((__gm__ outType *)attnOut, 0);
        initStateGm.SetGlobalBuffer((__gm__ float *)initState, 0);
        finalStateGm.SetGlobalBuffer((__gm__ float *)finalState, 0);

        const uint32_t NV = t.nv;
        const uint32_t b0 = taskBegin / NV;
        const uint32_t h0 = taskBegin % NV;
        const uint32_t n0 = (h0 + n <= NV) ? n : (NV - h0);
        const uint32_t n1 = n - n0;
        const uint32_t len = n * 64U;
        const uint64_t baseElem = static_cast<uint64_t>(taskBegin) * 64ULL;
        const DataCopyParams narrowParams{1, static_cast<uint16_t>(n * 4U), 0, 0};

        // Cycle-0 overlapped MTE2 wave: metadata + Q/K/V/beta/G (+ aLog/dtBias) in ONE wave!
        LoadMeta(meta, cuSeqlens, ssmStateIndices, t);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        DataCopy(narrow, queryGm[baseElem], narrowParams);
        DataCopy(narrow[448], keyGm[baseElem], narrowParams);
        DataCopy(narrow[896], valueGm[baseElem], narrowParams);
        CopyInTypeVec(narrow[1792], betaGm, taskBegin, n);
        if constexpr (RawGate) {
            GlobalTensor<inType> gateRawGm;
            GlobalTensor<float> aLogGm, dtBiasGm;
            gateRawGm.SetGlobalBuffer((__gm__ inType *)gate, 0);
            aLogGm.SetGlobalBuffer((__gm__ float *)aLog, 0);
            dtBiasGm.SetGlobalBuffer((__gm__ float *)dtBias, 0);
            DataCopy(narrow[1344], gateRawGm[baseElem], narrowParams);
            CopyVecIn(aUb, aLogGm, 0, NV);
            DataCopy(tmp[1024], dtBiasGm[h0 * 64U], DataCopyParams{1, static_cast<uint16_t>(n0 * 8U), 0, 0});
            if (n1 > 0U) {
                DataCopy(tmp[1024U + n0 * 64U], dtBiasGm[0], DataCopyParams{1, static_cast<uint16_t>(n1 * 8U), 0, 0});
            }
        } else {
            GlobalTensor<float> gateFloatGm;
            gateFloatGm.SetGlobalBuffer((__gm__ float *)gate, 0);
            DataCopy(g, gateFloatGm[baseElem], DataCopyParams{1, static_cast<uint16_t>(n * 8U), 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Validate cu_seqlens & slots in UB while Q/K/V/G/beta finish loading!
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const uint32_t cuState = ValidateCu(meta, t);
        if (cuState != 1U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (cuState == 2U) {
                RunNonUniformFallback(query, key, value, gate, beta, initState, cuSeqlens, ssmStateIndices,
                                      aLog, dtBias, attnOut, finalState, t, ub, meta, taskBegin, taskBegin + n);
            }
            return;
        }
        if (!ValidateAllSingleSlots(meta, t)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            return;
        }

        auto idxI32 = meta[1040].template ReinterpretCast<int32_t>();
        auto idxI64 = meta[1040].template ReinterpretCast<int64_t>();
        const uint64_t slotA = static_cast<uint64_t>(
            (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxI32.GetValue(b0)) : idxI64.GetValue(b0));
        const uint64_t slotB = (n1 > 0U) ? static_cast<uint64_t>(
            (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxI32.GetValue(b0 + 1U)) : idxI64.GetValue(b0 + 1U)) : 0ULL;

        // 2-stage staggered state load (head 0..1 -> EVENT_ID1, remaining -> EVENT_ID2) with compact DataCopyParams.
        const uint64_t inBaseA = slotA * t.stateInStride0 + static_cast<uint64_t>(h0) * 4096ULL;
        const uint64_t inBaseB = slotB * t.stateInStride0;
        const uint32_t c0 = (n >= 2U) ? 2U : n;
        IssueStateRangeD64(ub, initStateGm, inBaseA, inBaseB, n0, 0U, c0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (n > c0) {
            IssueStateRangeD64(ub, initStateGm, inBaseA, inBaseB, n0, c0, n - c0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

        // Vector prep runs in parallel with state bursts!
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(betaUb, narrow[1792], RoundMode::CAST_NONE, n);
        if (t.useQkL2norm == 0U) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
        }
        Cast(q, narrow, RoundMode::CAST_NONE, len);
        Cast(k, narrow[448], RoundMode::CAST_NONE, len);
        Cast(v, narrow[896], RoundMode::CAST_NONE, len);
        if constexpr (RawGate) {
            Cast(g, narrow[1344], RoundMode::CAST_NONE, len);
            Exp(aUb, aUb, NV);
            PipeBarrier<PIPE_V>();
            Add(g, g, tmp[1024], len);
            Muls(aUb, aUb, -1.0f, NV);
        }
        PipeBarrier<PIPE_V>();

        if (t.useQkL2norm == 1U) {
            Mul(tmp, q, q, len);
            Mul(tmp[512], k, k, len);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(norm, tmp, 64, n, 1, 1, 8);
            WholeReduceSum(norm[8], tmp[512], 64, n, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Adds(norm, norm, DECODE_QK_L2NORM_EPS, 16);
            PipeBarrier<PIPE_V>();
            Sqrt(norm, norm, 16);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
        }
        if constexpr (RawGate) {
            Brcb(aBrcb, aUb, (NV + 7U) >> 3, {1, 8});
            if (t.safeGate == 0U) {
                SoftplusVecInline(g, tmp, len);
            }
            PipeBarrier<PIPE_V>();
            Mul(g, g, aBrcb[h0 * 8U], 64, n0, {1, 1, 0, 8, 8, 1});
            if (n1 > 0U) {
                Mul(g[n0 * 64U], g[n0 * 64U], aBrcb, 64, n1, {1, 1, 0, 8, 8, 1});
            }
            PipeBarrier<PIPE_V>();
            if (t.safeGate == 1U) {
                Mins(g, g, 80.0f, len);
                PipeBarrier<PIPE_V>();
                Exp(g, g, len);
                PipeBarrier<PIPE_V>();
                Adds(g, g, 1.0f, len);
                Duplicate(tmp, 1.0f, len);
                PipeBarrier<PIPE_V>();
                Div(g, tmp, g, len);
                PipeBarrier<PIPE_V>();
                Muls(g, g, t.lowerBound, len);
                PipeBarrier<PIPE_V>();
            }
        }
        Exp(g, g, len);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        if (t.useQkL2norm == 1U) {
            for (uint32_t i = 0U; i < n; ++i) {
                Muls(q[i * 64U], q[i * 64U], 1.0f / norm.GetValue(i), 64U);
                Muls(k[i * 64U], k[i * 64U], 1.0f / norm.GetValue(8U + i), 64U);
            }
            PipeBarrier<PIPE_V>();
        }
        if (t.scale != 1.0f) {
            Muls(q, q, t.scale, len);
        }
        PipeBarrier<PIPE_V>();

        const uint64_t outBaseA = slotA * t.stateOutStride0 + static_cast<uint64_t>(h0) * 4096ULL;
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        for (uint32_t i = 0U; i < n; ++i) {
            if (i == c0) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            ComputeHeadSingleD64(ub[i * 4096U], tmp, qb, kb, gb,
                                 q[i * 64U], k[i * 64U], g[i * 64U], v[i * 64U], out[i * 64U], betaUb.GetValue(i));
            if (i + 1U == n0) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(finalStateGm[outBaseA], ub[0], DataCopyParams{1, static_cast<uint16_t>(n0 * 512U), 0, 0});
            }
        }
        if (n1 > 0U) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(finalStateGm[slotB * t.stateOutStride0], ub[n0 * 4096U],
                     DataCopyParams{1, static_cast<uint16_t>(n1 * 512U), 0, 0});
        }

        auto o = tmp.template ReinterpretCast<outType>();
        constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
        Cast(o, out, mode, len);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(attnOutGm[baseElem], o, narrowParams);
    }

    __aicore__ inline void DecodeHeadD128(const LocalTensor<float> &ub, const LocalTensor<float> &h,
                                          uint32_t i, float betaVal)
    {
        auto tmp = ub[32768];
        auto qb = ub[46080];
        auto kb = ub[47104];
        auto gb = ub[48128];
        const uint32_t offset = i * 128U;
        Brcb(qb, ub[40960 + offset], 16, {1, 8});
        Brcb(kb, ub[41984 + offset], 16, {1, 8});
        Brcb(gb, ub[43008 + offset], 16, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t vOff = 0U; vOff < 128U; vOff += 64U) {
            auto slice = h[vOff];
            auto delta = ub[44032 + offset + vOff];
            Mul(slice, slice, gb, 64, 128, {1, 1, 0, 16, 16, 1});
            PipeBarrier<PIPE_V>();
            DecodeColumnSum(tmp, slice, kb, tmp);
            PipeBarrier<PIPE_V>();
            Sub(delta, delta, tmp, 64);
            PipeBarrier<PIPE_V>();
            Muls(delta, delta, betaVal, 64);
            PipeBarrier<PIPE_V>();
            MulAddDst(slice, kb, delta, 64, 128, {1, 0, 1, 16, 1, 0});
            PipeBarrier<PIPE_V>();
            DecodeColumnSum(tmp, slice, qb, ub[45056 + offset + vOff]);
            PipeBarrier<PIPE_V>();
        }
    }

    // D == 128: 2-bank state pipelining (128 KiB) + Cycle-0 overlapped QKV/meta load!
    __aicore__ inline void RunD128(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR beta,
                                   GM_ADDR initState, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
                                   GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR attnOut, GM_ADDR finalState,
                                   const RecurrentKdaTilingData &t, const LocalTensor<float> &ub,
                                   uint32_t taskBegin, uint32_t n)
    {
        auto meta = ub[0];
        auto tmp = ub[32768];
        auto narrow = tmp.template ReinterpretCast<inType>();
        auto q = ub[40960];
        auto k = ub[41984];
        auto g = ub[43008];
        auto v = ub[44032];
        auto betaUb = ub[45952];
        auto norm = ub[45968];
        auto aUb = ub[45984];

        GlobalTensor<inType> queryGm, keyGm, valueGm, betaGm;
        GlobalTensor<outType> attnOutGm;
        GlobalTensor<float> initStateGm, finalStateGm;
        queryGm.SetGlobalBuffer((__gm__ inType *)query, 0);
        keyGm.SetGlobalBuffer((__gm__ inType *)key, 0);
        valueGm.SetGlobalBuffer((__gm__ inType *)value, 0);
        betaGm.SetGlobalBuffer((__gm__ inType *)beta, 0);
        attnOutGm.SetGlobalBuffer((__gm__ outType *)attnOut, 0);
        initStateGm.SetGlobalBuffer((__gm__ float *)initState, 0);
        finalStateGm.SetGlobalBuffer((__gm__ float *)finalState, 0);

        const uint32_t NV = t.nv;
        const uint32_t h0 = taskBegin % NV;
        const uint32_t n0 = (h0 + n <= NV) ? n : (NV - h0);
        const uint32_t len = n * 128U;
        const uint64_t baseElem = static_cast<uint64_t>(taskBegin) * 128ULL;

        const DataCopyParams narrow128Params{1, static_cast<uint16_t>(n * 8U), 0, 0};
        LoadMeta(meta, cuSeqlens, ssmStateIndices, t);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        DataCopy(narrow, queryGm[baseElem], narrow128Params);
        DataCopy(narrow[1024], keyGm[baseElem], narrow128Params);
        DataCopy(narrow[2048], valueGm[baseElem], narrow128Params);
        CopyInTypeVec(narrow[4096], betaGm, taskBegin, n);
        if constexpr (RawGate) {
            GlobalTensor<inType> gateRawGm;
            GlobalTensor<float> aLogGm, dtBiasGm;
            gateRawGm.SetGlobalBuffer((__gm__ inType *)gate, 0);
            aLogGm.SetGlobalBuffer((__gm__ float *)aLog, 0);
            dtBiasGm.SetGlobalBuffer((__gm__ float *)dtBias, 0);
            DataCopy(narrow[3072], gateRawGm[baseElem], narrow128Params);
            CopyVecIn(aUb, aLogGm, 0, NV);
            DataCopy(tmp[3072], dtBiasGm[h0 * 128U], DataCopyParams{1, static_cast<uint16_t>(n0 * 16U), 0, 0});
            if (n0 < n) {
                DataCopy(tmp[3072U + n0 * 128U], dtBiasGm[0], DataCopyParams{1, static_cast<uint16_t>((n - n0) * 16U), 0, 0});
            }
        } else {
            GlobalTensor<float> gateFloatGm;
            gateFloatGm.SetGlobalBuffer((__gm__ float *)gate, 0);
            DataCopy(g, gateFloatGm[baseElem], DataCopyParams{1, static_cast<uint16_t>(n * 16U), 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const uint32_t cuState = ValidateCu(meta, t);
        if (cuState != 1U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (cuState == 2U) {
                RunNonUniformFallback(query, key, value, gate, beta, initState, cuSeqlens, ssmStateIndices,
                                      aLog, dtBias, attnOut, finalState, t, ub, meta, taskBegin, taskBegin + n);
            }
            return;
        }
        if (!ValidateAllSingleSlots(meta, t)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            return;
        }

        uint64_t taskSlots[8];
        uint32_t taskHeads[8];
        auto idxI32 = meta[1040].template ReinterpretCast<int32_t>();
        auto idxI64 = meta[1040].template ReinterpretCast<int64_t>();
        uint32_t curBatch = taskBegin / NV;
        uint32_t curHead = h0;
        for (uint32_t i = 0U; i < n; ++i) {
            const int64_t sl = (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxI32.GetValue(curBatch))
                                                              : idxI64.GetValue(curBatch);
            taskSlots[i] = static_cast<uint64_t>(sl);
            taskHeads[i] = curHead;
            ++curHead;
            if (curHead == NV) {
                curHead = 0U;
                ++curBatch;
            }
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);

        const DataCopyParams state128Params{1, 2048, 0, 0};
        const uint64_t src0 = taskSlots[0] * t.stateInStride0 + static_cast<uint64_t>(taskHeads[0]) * 16384ULL;
        DataCopy(ub[0], initStateGm[src0], state128Params);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(q, narrow, RoundMode::CAST_NONE, len);
        Cast(k, narrow[1024], RoundMode::CAST_NONE, len);
        Cast(v, narrow[2048], RoundMode::CAST_NONE, len);
        Cast(betaUb, narrow[4096], RoundMode::CAST_NONE, n);
        if constexpr (RawGate) {
            Cast(g, narrow[3072], RoundMode::CAST_NONE, len);
            Exp(aUb, aUb, NV);
            PipeBarrier<PIPE_V>();
            Add(g, g, tmp[3072], len);
        }
        PipeBarrier<PIPE_V>();

        if (t.useQkL2norm == 1U) {
            Mul(tmp, q, q, len);
            Mul(tmp[1024], k, k, len);
            PipeBarrier<PIPE_V>();
            Add(tmp, tmp, tmp[64], 64, n, {1, 1, 1, 16, 16, 16});
            Add(tmp[1024], tmp[1024], tmp[1088], 64, n, {1, 1, 1, 16, 16, 16});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(norm, tmp, 64, n, 1, 1, 16);
            WholeReduceSum(norm[8], tmp[1024], 64, n, 1, 1, 16);
            PipeBarrier<PIPE_V>();
            Adds(norm, norm, DECODE_QK_L2NORM_EPS, 16);
            PipeBarrier<PIPE_V>();
            Sqrt(norm, norm, 16);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (RawGate) {
            if (t.safeGate == 0U) {
                SoftplusVecInline(g, tmp, len);
            }
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        if (t.useQkL2norm == 1U) {
            for (uint32_t i = 0U; i < n; ++i) {
                Muls(q[i * 128U], q[i * 128U], 1.0f / norm.GetValue(i), 128U);
                Muls(k[i * 128U], k[i * 128U], 1.0f / norm.GetValue(8U + i), 128U);
            }
            PipeBarrier<PIPE_V>();
        }
        Muls(q, q, t.scale, len);
        if constexpr (RawGate) {
            for (uint32_t i = 0U; i < n; ++i) {
                Muls(g[i * 128U], g[i * 128U], -aUb.GetValue(taskHeads[i]), 128U);
            }
            PipeBarrier<PIPE_V>();
            if (t.safeGate == 1U) {
                Mins(g, g, 80.0f, len);
                PipeBarrier<PIPE_V>();
                Exp(g, g, len);
                PipeBarrier<PIPE_V>();
                Adds(g, g, 1.0f, len);
                Duplicate(tmp, 1.0f, len);
                PipeBarrier<PIPE_V>();
                Div(g, tmp, g, len);
                PipeBarrier<PIPE_V>();
                Muls(g, g, t.lowerBound, len);
                PipeBarrier<PIPE_V>();
            }
        }
        Exp(g, g, len);
        PipeBarrier<PIPE_V>();

        for (uint32_t i = 0U; i < n; ++i) {
            const uint32_t curBank = i & 1U;
            const event_t curEvt = static_cast<event_t>(1U + curBank);
            WaitFlag<HardEvent::MTE2_V>(curEvt);
            if (i + 1U < n) {
                const uint32_t nextBank = (i + 1U) & 1U;
                const event_t nextEvt = static_cast<event_t>(1U + nextBank);
                if (i + 1U >= 2U) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nextBank));
                }
                const uint64_t nextSrc = taskSlots[i + 1U] * t.stateInStride0 +
                                         static_cast<uint64_t>(taskHeads[i + 1U]) * 16384ULL;
                DataCopy(ub[nextBank * 16384U], initStateGm[nextSrc], state128Params);
                SetFlag<HardEvent::MTE2_V>(nextEvt);
            }
            auto h = ub[curBank * 16384U];
            DecodeHeadD128(ub, h, i, betaUb.GetValue(i));
            SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(curBank));
            WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(curBank));
            const uint64_t dst = taskSlots[i] * t.stateOutStride0 +
                                 static_cast<uint64_t>(taskHeads[i]) * 16384ULL;
            DataCopy(finalStateGm[dst], h, state128Params);
            if (i + 2U < n) {
                SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(curBank));
            }
        }

        auto o = ub[32768].template ReinterpretCast<outType>();
        constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
        Cast(o, ub[45056], mode, len);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        DataCopy(attnOutGm[baseElem], o, narrow128Params);
    }

    __aicore__ __attribute__((noinline)) void RunNonUniformFallback(
        GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR beta,
        GM_ADDR initState, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
        GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR attnOut, GM_ADDR finalState,
        const RecurrentKdaTilingData &t, const LocalTensor<float> &ub,
        const LocalTensor<float> &metaBase, uint32_t taskBegin, uint32_t taskEnd)
    {
        const uint32_t B = t.b;
        const uint32_t NV = t.nv;
        const uint32_t stateCap = t.sBlockNum;
        const uint32_t stateOutCap = t.stateOutCapacity > 0U ? t.stateOutCapacity : stateCap;
        const uint32_t limitCap = stateCap < stateOutCap ? stateCap : stateOutCap;

        auto cuI32 = metaBase[0].template ReinterpretCast<int32_t>();
        auto cuI64 = metaBase[0].template ReinterpretCast<int64_t>();
        auto idxI32 = metaBase[1040].template ReinterpretCast<int32_t>();
        auto idxI64 = metaBase[1040].template ReinterpretCast<int64_t>();
        for (uint32_t bIdx = 0U; bIdx < B; ++bIdx) {
            const int64_t s0 = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuI32.GetValue(bIdx)) : cuI64.GetValue(bIdx);
            const int64_t s1 = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuI32.GetValue(bIdx + 1U)) : cuI64.GetValue(bIdx + 1U);
            for (int64_t tok = s0; tok < s1; ++tok) {
                if (t.ssmStateLen > 0U && static_cast<uint64_t>(tok) >= t.ssmStateLen) {
                    return;
                }
                const int64_t sl = (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxI32.GetValue(tok)) : idxI64.GetValue(tok);
                if (sl < 0 || sl >= static_cast<int64_t>(limitCap)) {
                    return;
                }
            }
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);

        GlobalTensor<int32_t> cuGm32, idxGm32;
        GlobalTensor<int64_t> cuGm64, idxGm64;
        cuGm32.SetGlobalBuffer((__gm__ int32_t *)cuSeqlens, 0);
        cuGm64.SetGlobalBuffer((__gm__ int64_t *)cuSeqlens, 0);
        idxGm32.SetGlobalBuffer((__gm__ int32_t *)ssmStateIndices, 0);
        idxGm64.SetGlobalBuffer((__gm__ int64_t *)ssmStateIndices, 0);
        GlobalTensor<inType> queryGm, keyGm, valueGm, betaGm;
        GlobalTensor<outType> attnOutGm;
        GlobalTensor<float> initStateGm, finalStateGm;
        queryGm.SetGlobalBuffer((__gm__ inType *)query, 0);
        keyGm.SetGlobalBuffer((__gm__ inType *)key, 0);
        valueGm.SetGlobalBuffer((__gm__ inType *)value, 0);
        betaGm.SetGlobalBuffer((__gm__ inType *)beta, 0);
        attnOutGm.SetGlobalBuffer((__gm__ outType *)attnOut, 0);
        initStateGm.SetGlobalBuffer((__gm__ float *)initState, 0);
        finalStateGm.SetGlobalBuffer((__gm__ float *)finalState, 0);

        auto tmp = ub[32768];
        auto narrow = tmp.template ReinterpretCast<inType>();
        auto q = ub[40960];
        auto k = ub[41984];
        auto g = ub[43008];
        auto v = ub[44032];
        auto betaUb = ub[45952];
        auto norm = ub[45968];
        auto aUb = ub[45984];

        if constexpr (RawGate) {
            GlobalTensor<float> aLogGm;
            aLogGm.SetGlobalBuffer((__gm__ float *)aLog, 0);
            CopyVecIn(aUb, aLogGm, 0, NV);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Exp(aUb, aUb, NV);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }

        for (uint32_t tk = taskBegin; tk < taskEnd; ++tk) {
            const uint32_t bIdx = tk / NV;
            const uint32_t hIdx = tk % NV;
            const int64_t s0 = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuGm32.GetValue(bIdx)) : cuGm64.GetValue(bIdx);
            const int64_t s1 = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuGm32.GetValue(bIdx + 1U)) : cuGm64.GetValue(bIdx + 1U);
            if (s0 >= s1) {
                continue;
            }
            const uint64_t initSl = static_cast<uint64_t>(
                (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxGm32.GetValue(s0)) : idxGm64.GetValue(s0));
            DataCopy(ub[0], initStateGm[initSl * t.stateInStride0 + static_cast<uint64_t>(hIdx) * (D * D)], D * D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

            for (int64_t tok = s0; tok < s1; ++tok) {
                const uint64_t hv = static_cast<uint64_t>(tok) * NV + hIdx;
                const uint64_t elem = hv * D;
                DataCopy(narrow, queryGm[elem], D);
                DataCopy(narrow[1024], keyGm[elem], D);
                DataCopy(narrow[2048], valueGm[elem], D);
                CopyInTypeVec(narrow[4096], betaGm, hv, 1U);
                if constexpr (RawGate) {
                    GlobalTensor<inType> gateRawGm;
                    GlobalTensor<float> dtBiasGm;
                    gateRawGm.SetGlobalBuffer((__gm__ inType *)gate, 0);
                    dtBiasGm.SetGlobalBuffer((__gm__ float *)dtBias, 0);
                    DataCopy(narrow[3072], gateRawGm[elem], D);
                    DataCopy(tmp[3072], dtBiasGm[hIdx * D], D);
                } else {
                    GlobalTensor<float> gateFloatGm;
                    gateFloatGm.SetGlobalBuffer((__gm__ float *)gate, 0);
                    DataCopy(g, gateFloatGm[elem], D);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(q, narrow, RoundMode::CAST_NONE, D);
                Cast(k, narrow[1024], RoundMode::CAST_NONE, D);
                Cast(v, narrow[2048], RoundMode::CAST_NONE, D);
                Cast(betaUb, narrow[4096], RoundMode::CAST_NONE, 1U);
                if constexpr (RawGate) {
                    Cast(g, narrow[3072], RoundMode::CAST_NONE, D);
                    PipeBarrier<PIPE_V>();
                    Add(g, g, tmp[3072], D);
                }
                PipeBarrier<PIPE_V>();
                if (t.useQkL2norm == 1U) {
                    Mul(tmp, q, q, D);
                    Mul(tmp[1024], k, k, D);
                    PipeBarrier<PIPE_V>();
                    if constexpr (D == 128U) {
                        Add(tmp, tmp, tmp[64], 64);
                        Add(tmp[1024], tmp[1024], tmp[1088], 64);
                        PipeBarrier<PIPE_V>();
                    }
                    WholeReduceSum(norm, tmp, 64, 1, 1, 1, D / 8);
                    WholeReduceSum(norm[8], tmp[1024], 64, 1, 1, 1, D / 8);
                    PipeBarrier<PIPE_V>();
                    Adds(norm, norm, DECODE_QK_L2NORM_EPS, 16);
                    PipeBarrier<PIPE_V>();
                    Sqrt(norm, norm, 16);
                    PipeBarrier<PIPE_V>();
                }
                if constexpr (RawGate) {
                    if (t.safeGate == 0U) {
                        SoftplusVecInline(g, tmp, D);
                    }
                }
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                if (t.useQkL2norm == 1U) {
                    Muls(q, q, 1.0f / norm.GetValue(0), D);
                    Muls(k, k, 1.0f / norm.GetValue(8), D);
                    PipeBarrier<PIPE_V>();
                }
                Muls(q, q, t.scale, D);
                if constexpr (RawGate) {
                    Muls(g, g, -aUb.GetValue(hIdx), D);
                    PipeBarrier<PIPE_V>();
                    if (t.safeGate == 1U) {
                        Mins(g, g, 80.0f, D);
                        PipeBarrier<PIPE_V>();
                        Exp(g, g, D);
                        PipeBarrier<PIPE_V>();
                        Adds(g, g, 1.0f, D);
                        Duplicate(tmp, 1.0f, D);
                        PipeBarrier<PIPE_V>();
                        Div(g, tmp, g, D);
                        PipeBarrier<PIPE_V>();
                        Muls(g, g, t.lowerBound, D);
                        PipeBarrier<PIPE_V>();
                    }
                }
                Exp(g, g, D);
                PipeBarrier<PIPE_V>();
                if constexpr (D == 64U) {
                    ComputeHeadSingleD64(ub[0], tmp, ub[46080], ub[47104], ub[48128],
                                         q, k, g, v, ub[45056], betaUb.GetValue(0));
                } else {
                    DecodeHeadD128(ub, ub[0], 0U, betaUb.GetValue(0));
                }
                auto o = ub[32768].template ReinterpretCast<outType>();
                constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast(o, ub[45056], mode, D);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                const uint64_t dstSl = static_cast<uint64_t>(
                    (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxGm32.GetValue(tok)) : idxGm64.GetValue(tok));
                DataCopy(finalStateGm[dstSl * t.stateOutStride0 + static_cast<uint64_t>(hIdx) * (D * D)], ub[0], D * D);
                DataCopy(attnOutGm[elem], o, D);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
};

} // namespace RecurrentKdaArch22
#endif
