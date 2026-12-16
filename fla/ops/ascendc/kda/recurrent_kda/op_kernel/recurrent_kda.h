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
        if (gateDtype_ == 0) {
            CopyPackedGate<float>(packed, gateOffset, seqLen);
        } else if (gateDtype_ == 1) {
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
        if (gateDtype_ == 0) {
            LocalTensor<float> gateLocal = packed[packedGateOffset_].template ReinterpretCast<float>();
            Adds(gateInUb, gateLocal, 0.0f, kElems);
            if (Ceil(realK_, FP32_NUM_PER_BLOCK) * FP32_NUM_PER_BLOCK < alignK_) {
                PipeBarrier<PIPE_V>();
                ZeroGapBlocksFloat<float>(gateInUb, rows, realK_, alignK_);
            }
        } else if (gateDtype_ == 1) {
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
        if (betaDtype_ == 0) {
            CopyInBetaTyped<float>(seq0, seq1);
        } else if (betaDtype_ == 1) {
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
        if (betaDtype_ == 0) {
            CopyRowsPadIn(slot, betaFloatGm_, offset, len, 1, FP32_NUM_PER_BLOCK, NV_);
        } else if (betaDtype_ == 1) {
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
        if (betaDtype_ == 0) {
            WholeReduceSum(deltaInUb, slot, 1, len, 1, 1, 1);
        } else {
            if (betaDtype_ == 1) {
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
#endif
