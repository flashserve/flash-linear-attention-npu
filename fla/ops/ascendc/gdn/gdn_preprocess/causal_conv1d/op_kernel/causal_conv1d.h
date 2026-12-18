/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d.h
 * \brief CausalConv1d kernel core class and shared device-side logic.
 */

#ifndef CAUSAL_CONV1D_H
#define CAUSAL_CONV1D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "causal_conv1d_tiling_data.h"
#include "causal_conv1d_tiling_key.h"
#include "causal_conv1d_common.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#include "arch92/causal_conv1d_regbase.h"
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/causal_conv1d_regbase.h"
#endif

namespace NsCausalConv1d {

using namespace AscendC;
using namespace NsCausalConv1dCommon;

#define CAUSAL_CONV1D_TEMPLATE_ARGS typename T, uint32_t runModeKey, uint32_t widthKey, uint32_t strideKey
#define CAUSAL_CONV1D_CLASS CausalConv1d<T, runModeKey, widthKey, strideKey>

enum SeqTaskWindowMode : int32_t {
    SEQ_TASK_WINDOW_MODE_VARLEN = 0,
    SEQ_TASK_WINDOW_MODE_BATCH = 1,
    SEQ_TASK_WINDOW_MODE_DECODE2D = 2,
};

inline constexpr int32_t INIT_STATE_SYNCALL_NEED_SIZE = 8;

struct SeqTaskWindow {
    bool valid = false;
    int32_t start = 0;
    int32_t len = 0;
};

__aicore__ inline int32_t GetSeqTaskWindowMode(int32_t inputMode)
{
    if (inputMode == 0) {
        return SEQ_TASK_WINDOW_MODE_VARLEN;
    }
    if (inputMode == 2) {
        return SEQ_TASK_WINDOW_MODE_DECODE2D;
    }
    return SEQ_TASK_WINDOW_MODE_BATCH;
}

__aicore__ inline SeqTaskWindow BuildSeqTaskWindowVarlen(int32_t startVal, int32_t endVal)
{
    SeqTaskWindow window;
    window.start = startVal;
    window.len = endVal - startVal;
    window.valid = (window.len > 0);
    return window;
}

__aicore__ inline int32_t RetreatRingSlot(int32_t slot, int32_t delta)
{
    int32_t prev = slot - delta;
    return (prev >= 0) ? prev : (prev + kRingSlotCnt);
}

__aicore__ inline SeqTaskWindow BuildSeqTaskWindowBatch(int32_t seq, int32_t seqLen)
{
    SeqTaskWindow window;
    window.start = seq * seqLen;
    window.len = seqLen;
    window.valid = (window.len > 0);
    return window;
}

__aicore__ inline SeqTaskWindow BuildSeqTaskWindowDecode2D(int32_t seq)
{
    SeqTaskWindow window;
    window.valid = true;
    window.start = seq;
    window.len = 1;
    return window;
}

__aicore__ inline constexpr int32_t DecodeWidthTplKey(uint32_t widthKey)
{
    switch (widthKey) {
        case CAUSAL_CONV1D_TPL_WIDTH_2:
            return 2;
        case CAUSAL_CONV1D_TPL_WIDTH_3:
            return 3;
        case CAUSAL_CONV1D_TPL_WIDTH_4:
            return 4;
        default:
            return 0;
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
class CausalConv1d {
public:
    __aicore__ inline CausalConv1d() = default;

protected:
    static constexpr bool kIsUpdateMode = (runModeKey == CAUSAL_CONV1D_TPL_RUN_MODE_UPDATE);
    static constexpr int32_t kTemplateWidth = DecodeWidthTplKey(widthKey);
    static constexpr int32_t kUpdateStride = kUpdateStrideTiers[strideKey];
    static constexpr bool kHasCompileTimeWidth =
        (runModeKey == CAUSAL_CONV1D_TPL_RUN_MODE_FN) && (kTemplateWidth >= 2) && (kTemplateWidth <= MAX_WIDTH);

    __aicore__ inline void ResetRuntimeState(const CausalConv1dTilingData *tilingData);
    __aicore__ inline int32_t ResolveTileStep(const CausalConv1dTilingData *tilingData) const;
    __aicore__ inline void InitSharedBuffersAndEvents();
    __aicore__ inline void LoadWeightAndBias(int32_t channelStart, int32_t baseDim);
    __aicore__ inline void InitRing(int32_t cacheIdx, bool hasInit, int32_t stateTokenOffset, int32_t start,
                                    int32_t len, int32_t channelStart, int32_t baseDim, int64_t xStride);
    __aicore__ inline void InitRingSeqSplit(int32_t seq, int32_t cacheIdx, bool hasInit, int32_t seqStart,
                                            int32_t tileStart, int32_t tileLen, int32_t channelStart, int32_t baseDim,
                                            int32_t dim);
    __aicore__ inline void PrefetchInitStatesToWorkspace(int32_t channelStart, int32_t baseDimSize,
                                                         int32_t ownerIndex, int32_t ownerCount);
    __aicore__ inline void RestoreFnLocalPartials(int32_t baseDim);
    __aicore__ inline void ComputeFnRollingOutput(int32_t slotCurr, int32_t baseDim);
    __aicore__ inline void AdvanceFnLocalPartials(int32_t slotCurr, int32_t baseDim);
    __aicore__ inline void CopyFnRollingInputBatch(int32_t start, int32_t firstToken, int32_t tokenCount,
                                                   int32_t dstSlot, int32_t channelStart, int32_t baseDim);
    __aicore__ inline void ProcessFnRollingToken(int32_t start, int32_t len, int32_t t, int32_t slotCurr,
                                                 int32_t channelStart, int32_t baseDim, int32_t dim);
    __aicore__ inline void ProcessFnRollingTokenOut(int32_t start, int32_t t, int32_t slotCurr,
                                                    int32_t outSlot, bool &outSlotDirty, int32_t channelStart,
                                                    int32_t baseDim, int32_t dim);
    __aicore__ inline void ProcessFnRollingTokenPair(int32_t start, int32_t t, int32_t slotA,
                                                     int32_t outSlot, bool &outSlotDirty, int32_t channelStart,
                                                     int32_t baseDim, int32_t dim);
    __aicore__ inline void RunSeqFnRolling(int32_t start, int32_t len, int32_t channelStart, int32_t baseDim,
                                           int32_t dim);
    __aicore__ inline void RunSeq(int32_t start, int32_t len, int32_t channelStart, int32_t baseDim, int32_t dim);
    __aicore__ inline void WriteFnOutput(LocalTensor<T> &outSlotT, int32_t token, int32_t channelStart,
                                         int32_t baseDim, int32_t dim);
    __aicore__ inline void WriteBackState(int32_t cacheIdx, int32_t len, int32_t channelStart, int32_t baseDim,
                                          int32_t dim);
    __aicore__ inline void WriteBackFnState(int32_t seq, int32_t cacheIdx, bool hasInit, int32_t seqStart,
                                            int32_t seqLen, int32_t chunkLen, int32_t channelStart, int32_t baseDim,
                                            int32_t dim);
    __aicore__ inline void WriteBackStateSpec(int32_t cacheIdx, bool hasInit, int32_t stateTokenOffset, int32_t start,
                                              int32_t len, int32_t channelStart, int32_t baseDim, int32_t dim);
    __aicore__ inline void DrainTaskMte3();
    __aicore__ inline void AllocEvents();
    __aicore__ inline void ReleaseEvents();
    __aicore__ inline int32_t FindVarlenSeqByToken(int32_t tokenIdx) const;
    __aicore__ inline bool ResolveExplicitTokenTileSeqRange(int32_t tokenTileId, int32_t &startSeq, int32_t &endSeq) const;
    __aicore__ inline bool ResolveSeqTaskWindow(int32_t seq, int32_t inputMode, int32_t seqLen, int32_t &start,
                                                int32_t &len) const;
    template <int32_t kWindowMode>
    __aicore__ inline bool ResolveSeqTaskWindowByMode(int32_t seq, int32_t seqLen, int32_t &start, int32_t &len) const;
    __aicore__ inline bool ResolveSeqCacheIndex(int32_t seq, bool hasCacheIndices, int32_t &cacheIdx) const;
    __aicore__ inline bool ResolveSeqHasInit(int32_t seq, bool hasInitialState) const;
    __aicore__ inline int64_t ReadQueryStartLoc(int32_t index) const;
    __aicore__ inline int64_t ReadCacheIndex(int32_t index) const;
    __aicore__ inline int64_t ReadHasInitialState(int32_t index) const;
    __aicore__ inline int64_t ReadNumAcceptedTokens(int32_t index) const;
    __aicore__ inline int64_t XRowOffset(int64_t token, int64_t xStride) const;
    __aicore__ inline void MaybeWriteBackSeqSplitTailChunk(int32_t chunkStart, int32_t chunkLen, int32_t seqStart,
                                                           int32_t seqLen, int32_t seq, int32_t cacheIdx,
                                                           bool hasInit, int32_t channelStart, int32_t baseDim,
                                                           int32_t dim);
    __aicore__ inline void ProcessDefault();
    template <int32_t kWindowMode>
    __aicore__ inline void ProcessDefaultByWindowMode();
    __aicore__ inline void ProcessVarlenTokenTiled();
    __aicore__ inline void ProcessFnChunk(int32_t seq, int32_t cacheIdx, bool hasInit, int32_t seqStart,
                                          int32_t seqLen, int32_t chunkStart, int32_t chunkLen, int32_t channelStart,
                                          int32_t baseDim, int32_t dim);
    __aicore__ inline const CausalConv1dTilingData *GetTilingData() const;
    __aicore__ inline bool HasActivation() const;
    __aicore__ inline bool HasBias() const;
    __aicore__ inline bool HasConvStates() const;
    __aicore__ inline bool IsFnRollingFastPathEnabled() const;
    __aicore__ inline bool HasExplicitFnTokenSeqRanges() const;
    __aicore__ inline bool IsUpdateSpecDecodingEnabled() const;

protected:
    TPipe pipe;
    TBuf<QuePosition::VECIN> inBuf;
    TBuf<QuePosition::VECOUT> outBuf;
    TBuf<QuePosition::VECCALC> calcBuf;

    TEventID weightBiasMte2ToVEvent_;
    TEventID stateMte2ToVEvent_;
    TEventID inputMte2ToVEvent_[kRingSlotCnt];
    TEventID inputVToMte2Event_;
    TEventID rollingPairVToMte2Event_[2];
    TEventID outMte3ToVEvent_[2];
    TEventID outVToMte3Event_[2];
    TEventID stateWritebackMte3ToVEvent_;
    TEventID stateWritebackMte3ToMte2Event_;
    TEventID stateShiftMte2ToMte3Event_;
    TEventID stateShiftVToMte3Event_;
    TEventID stateShiftMte3ToMte2Event_;
    TEventID initSnapshotMte2ToMte3Event_;
    TEventID initSnapshotMte3ToMte2Event_;
    TEventID initSyncVToMte3Event_;
    TEventID initSyncMte3ToVEvent_;
    TEventID specWritebackMte2ToMte3Event_[2];
    TEventID specWritebackMte3ToMte2Event_[2];

    GlobalTensor<T> xGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> biasGm;
    GlobalTensor<T> convStatesGm;
    GlobalTensor<int64_t> queryStartLocGm;
    GlobalTensor<int32_t> queryStartLocI32Gm;
    GlobalTensor<int64_t> cacheIndicesGm;
    GlobalTensor<int32_t> cacheIndicesI32Gm;
    GlobalTensor<int64_t> hasInitialStateGm;
    GlobalTensor<int32_t> hasInitialStateI32Gm;
    GlobalTensor<uint8_t> hasInitialStateBoolGm;
    GlobalTensor<int64_t> numAcceptedTokensGm;
    GlobalTensor<int32_t> numAcceptedTokensI32Gm;
    GlobalTensor<T> yGm;
    GlobalTensor<int32_t> initStateSyncGm_;
    GlobalTensor<T> initStateWorkspaceGm_;

    const CausalConv1dTilingData *tilingData_{nullptr};
    int32_t tileStep_{0};

    __aicore__ inline int32_t TileStep() const
    {
        if constexpr (kIsUpdateMode) {
            return kUpdateStride;
        }
        return tileStep_;
    }
};

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline int32_t CAUSAL_CONV1D_CLASS::ResolveTileStep(const CausalConv1dTilingData *tilingData) const
{
    int32_t step = (tilingData != nullptr) ? static_cast<int32_t>(tilingData->baseDim) : 0;
    if (step <= 0) {
        step = TILE_STEP_ALIGN;
    }
    // Update buffers are indexed with the compile-time stride; clamp to it so
    // an out-of-contract tiling degrades to the Process() guard instead of
    // writing past the UB buffers.
    if constexpr (kIsUpdateMode) {
        step = (step < kUpdateStride) ? step : kUpdateStride;
    }
    return step;
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::ResetRuntimeState(const CausalConv1dTilingData *tilingData)
{
    tilingData_ = tilingData;
    tileStep_ = ResolveTileStep(tilingData);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::InitSharedBuffersAndEvents()
{
    pipe.InitBuffer(inBuf, kRingSlotCnt * TileStep() * sizeof(T));
    pipe.InitBuffer(outBuf, kOutSlotCnt * TileStep() * sizeof(T));
    pipe.InitBuffer(calcBuf, kCalcSlotCnt * TileStep() * sizeof(float));
    AllocEvents();
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::AllocEvents()
{
    weightBiasMte2ToVEvent_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
    stateMte2ToVEvent_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
    for (int32_t i = 0; i < kRingSlotCnt; ++i) {
        inputMte2ToVEvent_[i] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
    }
    inputVToMte2Event_ = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();
    rollingPairVToMte2Event_[0] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();
    rollingPairVToMte2Event_[1] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();
    outMte3ToVEvent_[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    outMte3ToVEvent_[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    outVToMte3Event_[0] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
    outVToMte3Event_[1] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
    stateWritebackMte3ToVEvent_ = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    stateWritebackMte3ToMte2Event_ = GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>();
    stateShiftMte2ToMte3Event_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();
    stateShiftVToMte3Event_ = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
    stateShiftMte3ToMte2Event_ = GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>();
    initSnapshotMte2ToMte3Event_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();
    initSnapshotMte3ToMte2Event_ = GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>();
    initSyncVToMte3Event_ = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
    initSyncMte3ToVEvent_ = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    specWritebackMte2ToMte3Event_[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();
    specWritebackMte2ToMte3Event_[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();
    specWritebackMte3ToMte2Event_[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>();
    specWritebackMte3ToMte2Event_[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>();
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::ReleaseEvents()
{
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(weightBiasMte2ToVEvent_);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(stateMte2ToVEvent_);
    for (int32_t i = 0; i < kRingSlotCnt; ++i) {
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(inputMte2ToVEvent_[i]);
    }
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(inputVToMte2Event_);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(rollingPairVToMte2Event_[0]);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(rollingPairVToMte2Event_[1]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(outMte3ToVEvent_[0]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(outMte3ToVEvent_[1]);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(outVToMte3Event_[0]);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(outVToMte3Event_[1]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(stateWritebackMte3ToVEvent_);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(stateWritebackMte3ToMte2Event_);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(stateShiftMte2ToMte3Event_);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(stateShiftVToMte3Event_);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(stateShiftMte3ToMte2Event_);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(initSnapshotMte2ToMte3Event_);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(initSnapshotMte3ToMte2Event_);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(initSyncVToMte3Event_);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(initSyncMte3ToVEvent_);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(specWritebackMte2ToMte3Event_[0]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(specWritebackMte2ToMte3Event_[1]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(specWritebackMte3ToMte2Event_[0]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(specWritebackMte3ToMte2Event_[1]);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::LoadWeightAndBias(int32_t channelStart, int32_t baseDim)
{
    const int32_t dim = tilingData_->dim;
    const int32_t width = static_cast<int32_t>(tilingData_->width);
    const int32_t jStart = MAX_WIDTH - width;
    const bool hasBias = HasBias();
    auto cl = CalcBufLayout::FromCalcBuf(calcBuf, TileStep());
    LocalTensor<float> &weightF = cl.weightF;
    LocalTensor<float> &biasF = cl.biasF;
    LocalTensor<T> weightT;
    LocalTensor<T> biasT;

    if constexpr (!std::is_same<T, float>::value) {

        weightT = inBuf.Get<T>();
        biasT = weightT[MAX_WIDTH * TileStep()];
    }

    for (int32_t j = 0; j < width; ++j) {
        const int32_t jDst = jStart + j;
        const int64_t weightOffset = static_cast<int64_t>(j) * dim + channelStart;

        if constexpr (std::is_same<T, float>::value) {
            DataCopy(weightF[jDst * TileStep()], weightGm[weightOffset], baseDim);
        } else {
            DataCopy(weightT[jDst * TileStep()], weightGm[weightOffset], baseDim);
        }
    }

    if (hasBias) {
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(biasF, biasGm[channelStart], baseDim);
        } else {
            DataCopy(biasT, biasGm[channelStart], baseDim);
        }
    }

    SetFlag<HardEvent::MTE2_V>(weightBiasMte2ToVEvent_);
    WaitFlag<HardEvent::MTE2_V>(weightBiasMte2ToVEvent_);

    if constexpr (!std::is_same<T, float>::value) {
        for (int32_t j = 0; j < width; ++j) {
            const int32_t jDst = jStart + j;
            Cast(weightF[jDst * TileStep()], weightT[jDst * TileStep()], RoundMode::CAST_NONE, baseDim);
        }
        if (hasBias) {
            Cast(biasF, biasT, RoundMode::CAST_NONE, baseDim);
        }

        PipeBarrier<PIPE_V>();
    }

    if constexpr (!std::is_same<T, float>::value) {

        SetFlag<HardEvent::V_MTE2>(inputVToMte2Event_);
        WaitFlag<HardEvent::V_MTE2>(inputVToMte2Event_);
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::InitRing(int32_t cacheIdx, bool hasInit, int32_t stateTokenOffset,
                                                     int32_t start, int32_t len, int32_t channelStart,
                                                     int32_t baseDim, int64_t xStride)
{
    const int64_t convStateStride0 = tilingData_->convStateStride0;
    const int64_t convStateStride1 = tilingData_->convStateStride1;
    const int32_t width = static_cast<int32_t>(tilingData_->width);
    const int32_t ringStart = MAX_WIDTH - width;
    LocalTensor<T> ring = inBuf.Get<T>();

    if (hasInit) {
        for (int32_t i = 0; i < (width - 1); ++i) {
            const int32_t pos = stateTokenOffset + i;
            const int64_t stateOffset = static_cast<int64_t>(cacheIdx) * convStateStride0 +
                                        static_cast<int64_t>(pos) * convStateStride1 + channelStart;
            DataCopy(ring[(ringStart + i) * TileStep()], convStatesGm[stateOffset], baseDim);
        }

        SetFlag<HardEvent::MTE2_V>(stateMte2ToVEvent_);
        WaitFlag<HardEvent::MTE2_V>(stateMte2ToVEvent_);
    } else {
        for (int32_t i = 0; i < (width - 1); ++i) {
            Duplicate(ring[(ringStart + i) * TileStep()], static_cast<T>(0), baseDim);
        }

        PipeBarrier<PIPE_V>();
    }

    if (len > 0) {
        const int32_t slot0 = SlotCurr(0);
        const int64_t xOffset = static_cast<int64_t>(start) * xStride + channelStart;
        DataCopy(ring[slot0 * TileStep()], xGm[xOffset], baseDim);

        SetFlag<HardEvent::MTE2_V>(inputMte2ToVEvent_[slot0]);
    }

    if (len > 1) {
        SetFlag<HardEvent::V_MTE2>(inputVToMte2Event_);
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::WriteFnOutput(LocalTensor<T> &outSlotT, int32_t token,
                                                          int32_t channelStart, int32_t baseDim, int32_t dim)
{
    const int32_t headNum = static_cast<int32_t>(tilingData_->headNum);
    if (headNum <= 0) {
        const int64_t outOffset = static_cast<int64_t>(token) * dim + channelStart;
        DataCopy(yGm[outOffset], outSlotT, baseDim);
        return;
    }

    const int32_t headDim = static_cast<int32_t>(tilingData_->headDim);
    const int32_t inputMode = static_cast<int32_t>(tilingData_->inputMode);
    const int32_t cuSeqlen = static_cast<int32_t>(tilingData_->cuSeqlen);
    const int32_t seqLen = static_cast<int32_t>(tilingData_->seqLen);
    int32_t srcOffset = 0;
    int32_t channel = channelStart;
    int32_t remaining = baseDim;
    while (remaining > 0) {
        const int32_t headIdx = channel / headDim;
        const int32_t innerOffset = channel - headIdx * headDim;
        const int32_t headRemaining = headDim - innerOffset;
        const int32_t copySize = (remaining < headRemaining) ? remaining : headRemaining;
        int64_t outOffset = 0;
        if (inputMode == 0) {

            outOffset = (static_cast<int64_t>(headIdx) * cuSeqlen + token) * headDim + innerOffset;
        } else {

            const int32_t batchIdx = token / seqLen;
            const int32_t seqIdx = token - batchIdx * seqLen;
            outOffset = ((static_cast<int64_t>(batchIdx) * headNum + headIdx) * seqLen + seqIdx) * headDim +
                        innerOffset;
        }
        DataCopy(yGm[outOffset], outSlotT[srcOffset], copySize);
        srcOffset += copySize;
        channel += copySize;
        remaining -= copySize;
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::RunSeq(int32_t start, int32_t len, int32_t channelStart,
                                                   int32_t baseDim, int32_t dim)
{
    if (IsFnRollingFastPathEnabled()) {
        RunSeqFnRolling(start, len, channelStart, baseDim, dim);
        return;
    }

    const int32_t width = static_cast<int32_t>(tilingData_->width);
    const int32_t jStart = MAX_WIDTH - width;
    auto cl = CalcBufLayout::FromCalcBuf(calcBuf, TileStep());
    LocalTensor<float> &weightF = cl.weightF;
    LocalTensor<float> &biasF = cl.biasF;
    LocalTensor<float> &accF = cl.accF;
    LocalTensor<float> &tmpF = cl.tmpF;
    LocalTensor<T> ring = inBuf.Get<T>();
    LocalTensor<T> outT = outBuf.Get<T>();
    const bool hasBias = HasBias();
    const bool hasActivation = HasActivation();
    for (int32_t t = 0; t < len; ++t) {
        const int32_t slotCurr = SlotCurr(t);

        WaitFlag<HardEvent::MTE2_V>(inputMte2ToVEvent_[slotCurr]);

        if (t + 1 < len) {
            const int32_t slotNext = SlotPrefetch(t);
            const int64_t xOffsetNext =
                XRowOffset(static_cast<int64_t>(start + t + 1), tilingData_->xTokenStride) + channelStart;
            WaitFlag<HardEvent::V_MTE2>(inputVToMte2Event_);
            DataCopy(ring[slotNext * TileStep()], xGm[xOffsetNext], baseDim);
            SetFlag<HardEvent::MTE2_V>(inputMte2ToVEvent_[slotNext]);
        }

        bool accInitialized = false;
        if (hasBias) {

            Adds(accF, biasF, 0.0f, baseDim);
            PipeBarrier<PIPE_V>();
            accInitialized = true;
        }

        for (int32_t j = jStart; j < MAX_WIDTH; ++j) {
            const int32_t tap = (MAX_WIDTH - 1) - j;
            const int32_t slot = (tap == 0) ? slotCurr : SlotHist(t, tap);
            Cast(tmpF, ring[slot * TileStep()], RoundMode::CAST_NONE, baseDim);
            PipeBarrier<PIPE_V>();
            if (!accInitialized) {
                Mul(accF, tmpF, weightF[j * TileStep()], baseDim);
                accInitialized = true;
            } else {
                MulAddDst(accF, tmpF, weightF[j * TileStep()], baseDim);
            }
        }

        PipeBarrier<PIPE_V>();

        if (hasActivation) {
            Silu(tmpF, accF, baseDim);
        }

        const int32_t outSlot = t & 1;
        LocalTensor<T> outSlotT = outT[outSlot * TileStep()];
        if (t >= 2) {

            WaitFlag<HardEvent::MTE3_V>(outMte3ToVEvent_[outSlot]);
        }

        if constexpr (IsSameType<T, float>::value) {
            if (hasActivation) {
                DataCopy(outSlotT, tmpF, baseDim);
            } else {
                DataCopy(outSlotT, accF, baseDim);
            }
        } else {
            if (hasActivation) {
                Cast(outSlotT, tmpF, RoundMode::CAST_RINT, baseDim);
            } else {
                Cast(outSlotT, accF, RoundMode::CAST_RINT, baseDim);
            }
        }

        SetFlag<HardEvent::V_MTE3>(outVToMte3Event_[outSlot]);

        WaitFlag<HardEvent::V_MTE3>(outVToMte3Event_[outSlot]);
        WriteFnOutput(outSlotT, start + t, channelStart, baseDim, dim);
        if (t + 2 < len) {

            SetFlag<HardEvent::MTE3_V>(outMte3ToVEvent_[outSlot]);
        }

        if (t + 2 < len) {
            SetFlag<HardEvent::V_MTE2>(inputVToMte2Event_);
        }
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::RestoreFnLocalPartials(int32_t baseDim)
{
    if constexpr (!kHasCompileTimeWidth) {
        return;
    }

    auto cl = CalcBufLayout::FromCalcBuf(calcBuf, TileStep());
    LocalTensor<float> &weightF = cl.weightF;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    // 9201 hasBias: state2F lives in the dedicated currF slot (biasF keeps bias),
    // matching ProcessFnRollingTokenOut/Pair so the partial state round-trips.
    LocalTensor<float> &state2F = cl.currF;
#else
    LocalTensor<float> &state2F = cl.biasF;
#endif
    LocalTensor<float> &state1F = cl.accF;
    LocalTensor<float> &state0F = cl.tmpF;
    LocalTensor<float> &currF = cl.currF;
    LocalTensor<T> ring = inBuf.Get<T>();
    constexpr int32_t ringStart = MAX_WIDTH - kTemplateWidth;
    constexpr int32_t w0Idx = MAX_WIDTH - kTemplateWidth;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
    RestoreFnLocalPartialsRegbase<T, kTemplateWidth>(ring[ringStart * TileStep()],
                                                     weightF[w0Idx * TileStep()], state0F, state1F, state2F,
                                                     baseDim, TileStep());
#else
    if constexpr (kTemplateWidth == 2) {
        Duplicate(state2F, 0.0f, baseDim);
        Duplicate(state1F, 0.0f, baseDim);
        PipeBarrier<PIPE_V>();

        Cast(currF, ring[ringStart * TileStep()], RoundMode::CAST_NONE, baseDim);
        PipeBarrier<PIPE_V>();
        Mul(state0F, currF, weightF[w0Idx * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
    } else if constexpr (kTemplateWidth == 3) {
        Duplicate(state2F, 0.0f, baseDim);
        PipeBarrier<PIPE_V>();

        Cast(currF, ring[ringStart * TileStep()], RoundMode::CAST_NONE, baseDim);
        PipeBarrier<PIPE_V>();
        Mul(state0F, currF, weightF[w0Idx * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();

        Cast(currF, ring[(ringStart + 1) * TileStep()], RoundMode::CAST_NONE, baseDim);
        PipeBarrier<PIPE_V>();
        Mul(state1F, currF, weightF[w0Idx * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
        MulAddDst(state0F, currF, weightF[(w0Idx + 1) * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
    } else if constexpr (kTemplateWidth == 4) {
        Cast(currF, ring[ringStart * TileStep()], RoundMode::CAST_NONE, baseDim);
        PipeBarrier<PIPE_V>();
        Mul(state0F, currF, weightF[w0Idx * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();

        Cast(currF, ring[(ringStart + 1) * TileStep()], RoundMode::CAST_NONE, baseDim);
        PipeBarrier<PIPE_V>();
        Mul(state1F, currF, weightF[w0Idx * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
        MulAddDst(state0F, currF, weightF[(w0Idx + 1) * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();

        Cast(currF, ring[(ringStart + 2) * TileStep()], RoundMode::CAST_NONE, baseDim);
        PipeBarrier<PIPE_V>();
        Mul(state2F, currF, weightF[w0Idx * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
        MulAddDst(state1F, currF, weightF[(w0Idx + 1) * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
        MulAddDst(state0F, currF, weightF[(w0Idx + 2) * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
    }
#endif
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::ComputeFnRollingOutput(int32_t slotCurr, int32_t baseDim)
{
    if constexpr (!kHasCompileTimeWidth) {
        return;
    }

    auto cl = CalcBufLayout::FromCalcBuf(calcBuf, TileStep());
    LocalTensor<float> &weightF = cl.weightF;
    LocalTensor<float> &state0F = cl.tmpF;
    LocalTensor<float> &currF = cl.currF;
    LocalTensor<T> ring = inBuf.Get<T>();

    Cast(currF, ring[slotCurr * TileStep()], RoundMode::CAST_NONE, baseDim);
    PipeBarrier<PIPE_V>();
    MulAddDst(state0F, currF, weightF[3 * TileStep()], baseDim);
    PipeBarrier<PIPE_V>();

    const bool hasActivation = HasActivation();
    if (hasActivation) {

        PipeBarrier<PIPE_V>();
        Silu(currF, state0F, baseDim);
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::AdvanceFnLocalPartials(int32_t slotCurr, int32_t baseDim)
{
    if constexpr (!kHasCompileTimeWidth) {
        return;
    }

    auto cl = CalcBufLayout::FromCalcBuf(calcBuf, TileStep());
    LocalTensor<float> &weightF = cl.weightF;
    // Only the arch32 ProcessFnRollingToken path calls Advance; 9201 goes through
    // ProcessFnRollingTokenOut/Pair, so the legacy biasF binding stays valid here.
    LocalTensor<float> &state2F = cl.biasF;
    LocalTensor<float> &state1F = cl.accF;
    LocalTensor<float> &state0F = cl.tmpF;
    LocalTensor<float> &currF = cl.currF;
    LocalTensor<T> ring = inBuf.Get<T>();
    constexpr int32_t w0Idx = MAX_WIDTH - kTemplateWidth;

    Cast(currF, ring[slotCurr * TileStep()], RoundMode::CAST_NONE, baseDim);
    PipeBarrier<PIPE_V>();

    if constexpr (kTemplateWidth == 2) {
        Mul(state0F, currF, weightF[w0Idx * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
    } else if constexpr (kTemplateWidth == 3) {
        Mul(state0F, currF, weightF[(w0Idx + 1) * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
        Add(state0F, state0F, state1F, baseDim);
        PipeBarrier<PIPE_V>();

        Mul(state1F, currF, weightF[w0Idx * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
    } else if constexpr (kTemplateWidth == 4) {
        Mul(state0F, currF, weightF[(w0Idx + 2) * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
        Add(state0F, state0F, state1F, baseDim);
        PipeBarrier<PIPE_V>();

        Mul(state1F, currF, weightF[(w0Idx + 1) * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
        Add(state1F, state1F, state2F, baseDim);
        PipeBarrier<PIPE_V>();

        Mul(state2F, currF, weightF[w0Idx * TileStep()], baseDim);
        PipeBarrier<PIPE_V>();
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::CopyFnRollingInputBatch(int32_t start, int32_t firstToken,
                                                                   int32_t tokenCount, int32_t dstSlot,
                                                                   int32_t channelStart, int32_t baseDim)
{

    const int32_t pairBuffer = dstSlot / 2;
    WaitFlag<HardEvent::V_MTE2>(rollingPairVToMte2Event_[pairBuffer]);
    LocalTensor<T> ring = inBuf.Get<T>();
    const int64_t xOffset =
        XRowOffset(static_cast<int64_t>(start + firstToken), tilingData_->xTokenStride) + channelStart;
    const int32_t blockLen = baseDim * static_cast<int32_t>(sizeof(T)) / 32;
    const int64_t srcStride =
        (tilingData_->xTokenStride - static_cast<int64_t>(baseDim)) * static_cast<int64_t>(sizeof(T)) / 32;
    const int32_t dstStride = (TileStep() - baseDim) * static_cast<int32_t>(sizeof(T)) / 32;

    const bool canUseCompactBatch =
        tokenCount > 1 && blockLen <= 65535 && srcStride <= 65535 && dstStride <= 65535;
    if (canUseCompactBatch) {
        const DataCopyParams copyParams{static_cast<uint16_t>(tokenCount), static_cast<uint16_t>(blockLen),
                                        static_cast<uint16_t>(srcStride), static_cast<uint16_t>(dstStride)};
        DataCopy(ring[dstSlot * TileStep()], xGm[xOffset], copyParams);
    } else {
        for (int32_t i = 0; i < tokenCount; ++i) {
            const int64_t tokenOffset =
                XRowOffset(static_cast<int64_t>(start + firstToken + i), tilingData_->xTokenStride) + channelStart;
            DataCopy(ring[(dstSlot + i) * TileStep()], xGm[tokenOffset], baseDim);
        }
    }
    SetFlag<HardEvent::MTE2_V>(inputMte2ToVEvent_[dstSlot]);
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::ProcessFnRollingTokenOut(int32_t start, int32_t t,
                                                                     int32_t slotCurr, int32_t outSlot,
                                                                     bool &outSlotDirty, int32_t channelStart,
                                                                     int32_t baseDim, int32_t dim)
{
    auto cl = CalcBufLayout::FromCalcBuf(calcBuf, TileStep());
    LocalTensor<float> &weightF = cl.weightF;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    // 9201 hasBias: state2F moves to the dedicated currF slot so biasF keeps the
    // bias, letting the FnRolling path take bias-bearing Fwd cases.
    LocalTensor<float> &state2F = cl.currF;
#else
    LocalTensor<float> &state2F = cl.biasF;
#endif
    LocalTensor<float> &state1F = cl.accF;
    LocalTensor<float> &state0F = cl.tmpF;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    LocalTensor<float> &biasF = cl.biasF;
#endif
    LocalTensor<T> ring = inBuf.Get<T>();
    LocalTensor<T> outT = outBuf.Get<T>();
    const bool hasActivation = HasActivation();
    constexpr int32_t w0Idx = MAX_WIDTH - kTemplateWidth;
    LocalTensor<T> outSlotT = outT[2 * outSlot * TileStep()];
    if (outSlotDirty) {
        WaitFlag<HardEvent::MTE3_V>(outMte3ToVEvent_[outSlot]);
        outSlotDirty = false;
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    const bool hasBias = HasBias();
    if (hasBias) {
        if (hasActivation) {
            ComputeFnRollingTokenRegbase<T, kTemplateWidth, true, true>(
                ring[slotCurr * TileStep()], weightF[w0Idx * TileStep()], state0F, state1F, state2F, biasF, outSlotT,
                baseDim, TileStep());
        } else {
            ComputeFnRollingTokenRegbase<T, kTemplateWidth, false, true>(
                ring[slotCurr * TileStep()], weightF[w0Idx * TileStep()], state0F, state1F, state2F, biasF, outSlotT,
                baseDim, TileStep());
        }
    } else if (hasActivation) {
        ComputeFnRollingTokenRegbase<T, kTemplateWidth, true, false>(
            ring[slotCurr * TileStep()], weightF[w0Idx * TileStep()], state0F, state1F, state2F, biasF, outSlotT,
            baseDim, TileStep());
    } else {
        ComputeFnRollingTokenRegbase<T, kTemplateWidth, false, false>(
            ring[slotCurr * TileStep()], weightF[w0Idx * TileStep()], state0F, state1F, state2F, biasF, outSlotT,
            baseDim, TileStep());
    }
#else
    // 3510 keeps the upstream signature (no bias parameter, bias gate closed).
    if (hasActivation) {
        ComputeFnRollingTokenRegbase<T, kTemplateWidth, true>(
            ring[slotCurr * TileStep()], weightF[w0Idx * TileStep()], state0F, state1F, state2F, outSlotT, baseDim,
            TileStep());
    } else {
        ComputeFnRollingTokenRegbase<T, kTemplateWidth, false>(
            ring[slotCurr * TileStep()], weightF[w0Idx * TileStep()], state0F, state1F, state2F, outSlotT, baseDim,
            TileStep());
    }
#endif
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE3>(outVToMte3Event_[outSlot]);
    WaitFlag<HardEvent::V_MTE3>(outVToMte3Event_[outSlot]);
    WriteFnOutput(outSlotT, start + t, channelStart, baseDim, dim);
    SetFlag<HardEvent::MTE3_V>(outMte3ToVEvent_[outSlot]);
    outSlotDirty = true;
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::ProcessFnRollingTokenPair(int32_t start, int32_t t,
                                                                      int32_t slotA, int32_t outSlot,
                                                                      bool &outSlotDirty, int32_t channelStart,
                                                                      int32_t baseDim, int32_t dim)
{
    auto cl = CalcBufLayout::FromCalcBuf(calcBuf, TileStep());
    LocalTensor<float> &weightF = cl.weightF;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    LocalTensor<float> &state2F = cl.currF;
#else
    LocalTensor<float> &state2F = cl.biasF;
#endif
    LocalTensor<float> &state1F = cl.accF;
    LocalTensor<float> &state0F = cl.tmpF;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    LocalTensor<float> &biasF = cl.biasF;
#endif
    LocalTensor<T> ring = inBuf.Get<T>();
    LocalTensor<T> outT = outBuf.Get<T>();
    const bool hasActivation = HasActivation();
    constexpr int32_t w0Idx = MAX_WIDTH - kTemplateWidth;
    LocalTensor<T> outA = outT[2 * outSlot * TileStep()];
    LocalTensor<T> outB = outT[(2 * outSlot + 1) * TileStep()];
    if (outSlotDirty) {
        WaitFlag<HardEvent::MTE3_V>(outMte3ToVEvent_[outSlot]);
        outSlotDirty = false;
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    const bool hasBias = HasBias();
    if (hasBias) {
        if (hasActivation) {
            ComputeFnRollingTokenPairRegbase<T, kTemplateWidth, true, true>(
                ring[slotA * TileStep()], ring[(slotA + 1) * TileStep()], weightF[w0Idx * TileStep()], state0F,
                state1F, state2F, biasF, outA, outB, baseDim, TileStep());
        } else {
            ComputeFnRollingTokenPairRegbase<T, kTemplateWidth, false, true>(
                ring[slotA * TileStep()], ring[(slotA + 1) * TileStep()], weightF[w0Idx * TileStep()], state0F,
                state1F, state2F, biasF, outA, outB, baseDim, TileStep());
        }
    } else if (hasActivation) {
        ComputeFnRollingTokenPairRegbase<T, kTemplateWidth, true, false>(
            ring[slotA * TileStep()], ring[(slotA + 1) * TileStep()], weightF[w0Idx * TileStep()], state0F, state1F,
            state2F, biasF, outA, outB, baseDim, TileStep());
    } else {
        ComputeFnRollingTokenPairRegbase<T, kTemplateWidth, false, false>(
            ring[slotA * TileStep()], ring[(slotA + 1) * TileStep()], weightF[w0Idx * TileStep()], state0F, state1F,
            state2F, biasF, outA, outB, baseDim, TileStep());
    }
#else
    // 3510 keeps the upstream signature (no bias parameter, bias gate closed).
    if (hasActivation) {
        ComputeFnRollingTokenPairRegbase<T, kTemplateWidth, true>(
            ring[slotA * TileStep()], ring[(slotA + 1) * TileStep()], weightF[w0Idx * TileStep()], state0F, state1F,
            state2F, outA, outB, baseDim, TileStep());
    } else {
        ComputeFnRollingTokenPairRegbase<T, kTemplateWidth, false>(
            ring[slotA * TileStep()], ring[(slotA + 1) * TileStep()], weightF[w0Idx * TileStep()], state0F, state1F,
            state2F, outA, outB, baseDim, TileStep());
    }
#endif
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE3>(outVToMte3Event_[outSlot]);
    WaitFlag<HardEvent::V_MTE3>(outVToMte3Event_[outSlot]);
    if (tilingData_->headNum <= 0) {
        // Both pair rows are adjacent in UB, so a column-split y write is one
        // 2D copy instead of one 1D copy per token.
        const int32_t blockLen = baseDim * static_cast<int32_t>(sizeof(T)) / 32;
        const int32_t srcStride = (TileStep() - baseDim) * static_cast<int32_t>(sizeof(T)) / 32;
        const int64_t dstGap = (static_cast<int64_t>(dim) - baseDim) * static_cast<int64_t>(sizeof(T)) / 32;
        if (blockLen <= 65535 && srcStride <= 65535 && dstGap >= 0 && dstGap <= 65535) {
            const DataCopyParams copyParams{2, static_cast<uint16_t>(blockLen), static_cast<uint16_t>(srcStride),
                                            static_cast<uint16_t>(dstGap)};
            const int64_t outOffset = static_cast<int64_t>(start + t) * dim + channelStart;
            DataCopy(yGm[outOffset], outA, copyParams);
        } else {
            WriteFnOutput(outA, start + t, channelStart, baseDim, dim);
            WriteFnOutput(outB, start + t + 1, channelStart, baseDim, dim);
        }
    } else {
        WriteFnOutput(outA, start + t, channelStart, baseDim, dim);
        WriteFnOutput(outB, start + t + 1, channelStart, baseDim, dim);
    }
    SetFlag<HardEvent::MTE3_V>(outMte3ToVEvent_[outSlot]);
    outSlotDirty = true;
}
#endif

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::ProcessFnRollingToken(int32_t start, int32_t len, int32_t t,
                                                                  int32_t slotCurr, int32_t channelStart,
                                                                  int32_t baseDim, int32_t dim)
{
    auto cl = CalcBufLayout::FromCalcBuf(calcBuf, TileStep());
    LocalTensor<float> &weightF = cl.weightF;
    LocalTensor<float> &state2F = cl.biasF;
    LocalTensor<float> &state1F = cl.accF;
    LocalTensor<float> &state0F = cl.tmpF;
    LocalTensor<float> &currF = cl.currF;
    LocalTensor<T> ring = inBuf.Get<T>();
    LocalTensor<T> outT = outBuf.Get<T>();
    const bool hasActivation = HasActivation();

#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 3510 && __NPU_ARCH__ != 9201)
    ComputeFnRollingOutput(slotCurr, baseDim);
#endif

    const int32_t outSlot = t & 1;
    LocalTensor<T> outSlotT = outT[outSlot * TileStep()];
    if (t >= 2) {
        WaitFlag<HardEvent::MTE3_V>(outMte3ToVEvent_[outSlot]);
    }

    if constexpr (IsSameType<T, float>::value) {
        if (hasActivation) {
            DataCopy(outSlotT, currF, baseDim);
        } else {
            DataCopy(outSlotT, state0F, baseDim);
        }
    } else {
        if (hasActivation) {
            Cast(outSlotT, currF, RoundMode::CAST_RINT, baseDim);
        } else {
            Cast(outSlotT, state0F, RoundMode::CAST_RINT, baseDim);
        }
    }

    AdvanceFnLocalPartials(slotCurr, baseDim);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE3>(outVToMte3Event_[outSlot]);

    WaitFlag<HardEvent::V_MTE3>(outVToMte3Event_[outSlot]);
    WriteFnOutput(outSlotT, start + t, channelStart, baseDim, dim);
    if (t + 2 < len) {
        SetFlag<HardEvent::MTE3_V>(outMte3ToVEvent_[outSlot]);
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::RunSeqFnRolling(int32_t start, int32_t len, int32_t channelStart,
                                                            int32_t baseDim, int32_t dim)
{
    if constexpr (!kHasCompileTimeWidth) {
        return;
    }
    if (len <= 0) {
        return;
    }

    constexpr int32_t kTokensPerCopy = 2;
    constexpr int32_t kPairSlot0 = 0;
    constexpr int32_t kPairSlot1 = 2;

    RestoreFnLocalPartials(baseDim);
    const int32_t slot0 = SlotCurr(0);
    WaitFlag<HardEvent::MTE2_V>(inputMte2ToVEvent_[slot0]);

    int32_t nextToken = 1;
    int32_t currentPairSlot = kPairSlot0;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
    bool outSlotDirty[2] = {false, false};
#endif
    if (nextToken < len) {

        SetFlag<HardEvent::V_MTE2>(rollingPairVToMte2Event_[0]);
        const int32_t tokenCount = ((len - nextToken) < kTokensPerCopy) ? (len - nextToken) : kTokensPerCopy;
        CopyFnRollingInputBatch(start, nextToken, tokenCount, currentPairSlot, channelStart, baseDim);
        nextToken += tokenCount;
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
    ProcessFnRollingTokenOut(start, 0, slot0, 0, outSlotDirty[0], channelStart, baseDim, dim);
#else
    ProcessFnRollingToken(start, len, 0, slot0, channelStart, baseDim, dim);
#endif
    if (nextToken < len) {

        SetFlag<HardEvent::V_MTE2>(rollingPairVToMte2Event_[1]);
    }

    for (int32_t t = 1; t < len;) {
        WaitFlag<HardEvent::MTE2_V>(inputMte2ToVEvent_[currentPairSlot]);
        const int32_t tokenCount = ((len - t) < kTokensPerCopy) ? (len - t) : kTokensPerCopy;
        const int32_t nextPairSlot = (currentPairSlot == kPairSlot0) ? kPairSlot1 : kPairSlot0;

        if (nextToken < len) {
            const int32_t nextTokenCount =
                ((len - nextToken) < kTokensPerCopy) ? (len - nextToken) : kTokensPerCopy;
            CopyFnRollingInputBatch(start, nextToken, nextTokenCount, nextPairSlot, channelStart, baseDim);
            nextToken += nextTokenCount;
        }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
        const int32_t pairIdx = (t - 1) / 2;
        const int32_t outSlot = (pairIdx + 1) & 1;
        if (tokenCount == 2) {
            ProcessFnRollingTokenPair(start, t, currentPairSlot, outSlot, outSlotDirty[outSlot], channelStart,
                                      baseDim, dim);
        } else {
            ProcessFnRollingTokenOut(start, t, currentPairSlot, outSlot, outSlotDirty[outSlot], channelStart,
                                     baseDim, dim);
        }
#else
        for (int32_t i = 0; i < tokenCount; ++i) {
            ProcessFnRollingToken(start, len, t + i, currentPairSlot + i, channelStart, baseDim, dim);
        }
#endif

        if (nextToken < len) {

            const int32_t currentPairBuffer = currentPairSlot / 2;
            SetFlag<HardEvent::V_MTE2>(rollingPairVToMte2Event_[currentPairBuffer]);
        }

        t += tokenCount;
        currentPairSlot = nextPairSlot;
    }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
    for (int32_t s = 0; s < 2; ++s) {
        if (outSlotDirty[s]) {
            WaitFlag<HardEvent::MTE3_V>(outMte3ToVEvent_[s]);
        }
    }
#endif
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::DrainTaskMte3()
{

    SetFlag<HardEvent::MTE3_V>(stateWritebackMte3ToVEvent_);
    WaitFlag<HardEvent::MTE3_V>(stateWritebackMte3ToVEvent_);
    SetFlag<HardEvent::MTE3_MTE2>(stateWritebackMte3ToMte2Event_);
    WaitFlag<HardEvent::MTE3_MTE2>(stateWritebackMte3ToMte2Event_);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::WriteBackState(int32_t cacheIdx, int32_t len, int32_t channelStart,
                                                           int32_t baseDim, int32_t dim)
{
    if (!HasConvStates()) {
        return;
    }
    const int32_t width = static_cast<int32_t>(tilingData_->width);
    const int64_t convStateStride0 = tilingData_->convStateStride0;
    const int64_t convStateStride1 = tilingData_->convStateStride1;
    if (len <= 0) {
        return;
    }

    const int32_t lastT = len - 1;
    LocalTensor<T> ring = inBuf.Get<T>();
    const int32_t lastSlot = SlotCurr(lastT);
    const int64_t stateBaseOffset = static_cast<int64_t>(cacheIdx) * convStateStride0 + channelStart;

    for (int32_t pos = 0; pos < (width - 1); ++pos) {
        const int32_t tap = (width - 2) - pos;
        const int32_t slot = RetreatRingSlot(lastSlot, tap);
        const int64_t stateOffset = stateBaseOffset + static_cast<int64_t>(pos) * convStateStride1;
        DataCopy(convStatesGm[stateOffset], ring[slot * TileStep()], baseDim);
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::WriteBackFnState(int32_t seq, int32_t cacheIdx, bool hasInit,
                                                             int32_t seqStart, int32_t seqLen, int32_t chunkLen,
                                                             int32_t channelStart, int32_t baseDim, int32_t dim)
{
    if constexpr (!kHasCompileTimeWidth) {
        return;
    }
    if (!HasConvStates() || seqLen <= 0) {
        return;
    }

    constexpr int32_t historyCount = kTemplateWidth - 1;
    LocalTensor<T> stateT = inBuf.Get<T>();
    bool hasGmCopy = false;
    bool hasVectorInit = false;

    if (chunkLen >= historyCount) {
        // The last chunk's ring still holds the tail tokens (the pair-prefetch
        // path keeps the last two pairs in slots 0..3), so write the state rows
        // straight from UB instead of re-reading them from x.
        SetFlag<HardEvent::MTE2_MTE3>(stateShiftMte2ToMte3Event_);
        WaitFlag<HardEvent::MTE2_MTE3>(stateShiftMte2ToMte3Event_);
        const int64_t stateBaseOffset =
            static_cast<int64_t>(cacheIdx) * tilingData_->convStateStride0 + channelStart;
        for (int32_t pos = 0; pos < historyCount; ++pos) {
            const int32_t token = chunkLen - historyCount + pos;
            const int32_t slot = (token == 0) ? SlotCurr(0) : ((((token - 1) >> 1) & 1) << 1) + ((token - 1) & 1);
            const int64_t stateOffset = stateBaseOffset + static_cast<int64_t>(pos) * tilingData_->convStateStride1;
            DataCopy(convStatesGm[stateOffset], stateT[slot * TileStep()], baseDim);
        }
        return;
    }
    if (seqLen >= historyCount) {
        const int32_t firstToken = seqStart + seqLen - historyCount;
        const int64_t xOffset = XRowOffset(firstToken, tilingData_->xTokenStride) + channelStart;
        const int32_t blockLen = baseDim * static_cast<int32_t>(sizeof(T)) / 32;
        const int64_t srcStride =
            (tilingData_->xTokenStride - static_cast<int64_t>(baseDim)) * static_cast<int64_t>(sizeof(T)) / 32;
        const int32_t dstStride = (TileStep() - baseDim) * static_cast<int32_t>(sizeof(T)) / 32;
        if (historyCount > 1 && blockLen <= 65535 && srcStride <= 65535 && dstStride <= 65535) {
            const DataCopyParams copyParams{static_cast<uint16_t>(historyCount), static_cast<uint16_t>(blockLen),
                                            static_cast<uint16_t>(srcStride), static_cast<uint16_t>(dstStride)};
            DataCopy(stateT, xGm[xOffset], copyParams);
        } else {
            for (int32_t pos = 0; pos < historyCount; ++pos) {
                const int64_t tokenOffset =
                    XRowOffset(static_cast<int64_t>(firstToken + pos), tilingData_->xTokenStride) + channelStart;
                DataCopy(stateT[pos * TileStep()], xGm[tokenOffset], baseDim);
            }
        }
        hasGmCopy = true;
    } else {
        for (int32_t pos = 0; pos < historyCount; ++pos) {
            const int32_t relativeToken = seqLen - historyCount + pos;
            LocalTensor<T> stateSlot = stateT[pos * TileStep()];
            if (relativeToken >= 0) {
                const int64_t xOffset =
                    XRowOffset(static_cast<int64_t>(seqStart + relativeToken), tilingData_->xTokenStride) +
                    channelStart;
                DataCopy(stateSlot, xGm[xOffset], baseDim);
                hasGmCopy = true;
            } else if (hasInit) {
                const int32_t statePos = relativeToken + historyCount;
                if (tilingData_->hasInitStateWorkspace != 0) {
                    const int64_t snapshotOffset =
                        (static_cast<int64_t>(seq) * historyCount + statePos) * dim + channelStart;
                    DataCopy(stateSlot, initStateWorkspaceGm_[snapshotOffset], baseDim);
                } else {
                    const int64_t stateOffset = static_cast<int64_t>(cacheIdx) * tilingData_->convStateStride0 +
                                                static_cast<int64_t>(statePos) * tilingData_->convStateStride1 +
                                                channelStart;
                    DataCopy(stateSlot, convStatesGm[stateOffset], baseDim);
                }
                hasGmCopy = true;
            } else {
                Duplicate(stateSlot, static_cast<T>(0), baseDim);
                hasVectorInit = true;
            }
        }
    }

    if (hasGmCopy) {
        SetFlag<HardEvent::MTE2_MTE3>(stateShiftMte2ToMte3Event_);
        WaitFlag<HardEvent::MTE2_MTE3>(stateShiftMte2ToMte3Event_);
    }
    if (hasVectorInit) {
        SetFlag<HardEvent::V_MTE3>(stateShiftVToMte3Event_);
        WaitFlag<HardEvent::V_MTE3>(stateShiftVToMte3Event_);
    }

    const int64_t stateBaseOffset = static_cast<int64_t>(cacheIdx) * tilingData_->convStateStride0 + channelStart;
    const int64_t dstGap = tilingData_->convStateStride1 - baseDim;
    const int32_t blockLen = baseDim * static_cast<int32_t>(sizeof(T)) / 32;
    const int32_t srcStride = (TileStep() - baseDim) * static_cast<int32_t>(sizeof(T)) / 32;
    constexpr int64_t elementsPerBlock = 32 / static_cast<int64_t>(sizeof(T));
    const int64_t dstStride = dstGap / elementsPerBlock;
    const bool canBatchStateWrite = historyCount > 1 && blockLen <= 65535 && srcStride <= 65535 && dstGap >= 0 &&
                                    dstGap % elementsPerBlock == 0 && dstStride <= 65535;
    if (canBatchStateWrite) {
        const DataCopyParams copyParams{static_cast<uint16_t>(historyCount), static_cast<uint16_t>(blockLen),
                                        static_cast<uint16_t>(srcStride), static_cast<uint16_t>(dstStride)};
        DataCopy(convStatesGm[stateBaseOffset], stateT, copyParams);
    } else {
        for (int32_t pos = 0; pos < historyCount; ++pos) {
            const int64_t stateOffset = stateBaseOffset + static_cast<int64_t>(pos) * tilingData_->convStateStride1;
            DataCopy(convStatesGm[stateOffset], stateT[pos * TileStep()], baseDim);
        }
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::WriteBackStateSpec(int32_t cacheIdx, bool hasInit,
                                                               int32_t stateTokenOffset, int32_t start, int32_t len,
                                                               int32_t channelStart, int32_t baseDim, int32_t dim)
{
    const int32_t width = static_cast<int32_t>(tilingData_->width);

    const int32_t stateLen = tilingData_->stateLen;
    const int64_t convStateStride0 = tilingData_->convStateStride0;
    const int64_t convStateStride1 = tilingData_->convStateStride1;
    if (len <= 0) {
        return;
    }

    if (width != 4) {
        WriteBackState(cacheIdx, len, channelStart, baseDim, dim);
        return;
    }

    constexpr int32_t keep = MAX_WIDTH - 2;
    const int32_t reqStateLen = keep + len;
    if (reqStateLen > stateLen) {

        WriteBackState(cacheIdx, len, channelStart, baseDim, dim);
        return;
    }

    LocalTensor<T> ring = inBuf.Get<T>();
    LocalTensor<T> buf0 = ring[0 * TileStep()];
    LocalTensor<T> buf1 = ring[1 * TileStep()];

    if (hasInit) {
        const int32_t srcPos0 = stateTokenOffset + 1;
        const int32_t srcPos1 = stateTokenOffset + 2;
        const int64_t srcOffset0 = static_cast<int64_t>(cacheIdx) * convStateStride0 +
                                   static_cast<int64_t>(srcPos0) * convStateStride1 + channelStart;
        const int64_t srcOffset1 = static_cast<int64_t>(cacheIdx) * convStateStride0 +
                                   static_cast<int64_t>(srcPos1) * convStateStride1 + channelStart;
        DataCopy(buf0, convStatesGm[srcOffset0], baseDim);
        DataCopy(buf1, convStatesGm[srcOffset1], baseDim);
        SetFlag<HardEvent::MTE2_MTE3>(stateShiftMte2ToMte3Event_);
        WaitFlag<HardEvent::MTE2_MTE3>(stateShiftMte2ToMte3Event_);
        const int64_t dstOffset0 = static_cast<int64_t>(cacheIdx) * convStateStride0 + channelStart;
        const int64_t dstOffset1 = static_cast<int64_t>(cacheIdx) * convStateStride0 + convStateStride1 + channelStart;
        DataCopy(convStatesGm[dstOffset0], buf0, baseDim);
        DataCopy(convStatesGm[dstOffset1], buf1, baseDim);
        SetFlag<HardEvent::MTE3_MTE2>(stateShiftMte3ToMte2Event_);
        WaitFlag<HardEvent::MTE3_MTE2>(stateShiftMte3ToMte2Event_);
    } else {
        Duplicate(buf0, static_cast<T>(0), baseDim);
        SetFlag<HardEvent::V_MTE3>(stateShiftVToMte3Event_);
        WaitFlag<HardEvent::V_MTE3>(stateShiftVToMte3Event_);
        const int64_t dstOffset0 = static_cast<int64_t>(cacheIdx) * convStateStride0 + channelStart;
        const int64_t dstOffset1 = static_cast<int64_t>(cacheIdx) * convStateStride0 + convStateStride1 + channelStart;
        DataCopy(convStatesGm[dstOffset0], buf0, baseDim);
        DataCopy(convStatesGm[dstOffset1], buf0, baseDim);
        SetFlag<HardEvent::MTE3_MTE2>(stateShiftMte3ToMte2Event_);
        WaitFlag<HardEvent::MTE3_MTE2>(stateShiftMte3ToMte2Event_);
    }

    const int64_t xOffset0 = XRowOffset(start, tilingData_->xTokenStride) + channelStart;
    DataCopy(buf0, xGm[xOffset0], baseDim);
    SetFlag<HardEvent::MTE2_MTE3>(specWritebackMte2ToMte3Event_[0]);

    for (int32_t t = 0; t < len; ++t) {
        const int32_t curr = t & 1;
        const int32_t next = curr ^ 1;
        LocalTensor<T> currBuf = (curr == 0) ? buf0 : buf1;
        LocalTensor<T> nextBuf = (next == 0) ? buf0 : buf1;

        WaitFlag<HardEvent::MTE2_MTE3>(specWritebackMte2ToMte3Event_[curr]);

        if (t + 1 < len) {
            const int64_t xOffsetNext =
                XRowOffset(static_cast<int64_t>(start + t + 1), tilingData_->xTokenStride) + channelStart;
            if (t > 0) {
                WaitFlag<HardEvent::MTE3_MTE2>(specWritebackMte3ToMte2Event_[next]);
            }
            DataCopy(nextBuf, xGm[xOffsetNext], baseDim);
            SetFlag<HardEvent::MTE2_MTE3>(specWritebackMte2ToMte3Event_[next]);
        }

        const int64_t dstOffset = static_cast<int64_t>(cacheIdx) * convStateStride0 +
                                  static_cast<int64_t>(keep + t) * convStateStride1 + channelStart;
        DataCopy(convStatesGm[dstOffset], currBuf, baseDim);
        SetFlag<HardEvent::MTE3_MTE2>(specWritebackMte3ToMte2Event_[curr]);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(specWritebackMte3ToMte2Event_[0]);
    if (len > 1) {
        WaitFlag<HardEvent::MTE3_MTE2>(specWritebackMte3ToMte2Event_[1]);
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline bool CAUSAL_CONV1D_CLASS::ResolveSeqTaskWindow(int32_t seq, int32_t inputMode, int32_t seqLen,
                                                                 int32_t &start, int32_t &len) const
{
    switch (GetSeqTaskWindowMode(inputMode)) {
        case SEQ_TASK_WINDOW_MODE_VARLEN:
            return ResolveSeqTaskWindowByMode<SEQ_TASK_WINDOW_MODE_VARLEN>(seq, seqLen, start, len);
        case SEQ_TASK_WINDOW_MODE_DECODE2D:
            return ResolveSeqTaskWindowByMode<SEQ_TASK_WINDOW_MODE_DECODE2D>(seq, seqLen, start, len);
        default:
            return ResolveSeqTaskWindowByMode<SEQ_TASK_WINDOW_MODE_BATCH>(seq, seqLen, start, len);
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
template <int32_t kWindowMode>
__aicore__ inline bool CAUSAL_CONV1D_CLASS::ResolveSeqTaskWindowByMode(int32_t seq, int32_t seqLen, int32_t &start,
                                                                       int32_t &len) const
{
    SeqTaskWindow window;
    if constexpr (kWindowMode == SEQ_TASK_WINDOW_MODE_VARLEN) {
        const int32_t startVal = static_cast<int32_t>(ReadQueryStartLoc(seq));
        const int32_t endVal = static_cast<int32_t>(ReadQueryStartLoc(seq + 1));
        window = BuildSeqTaskWindowVarlen(startVal, endVal);
    } else if constexpr (kWindowMode == SEQ_TASK_WINDOW_MODE_DECODE2D) {
        window = BuildSeqTaskWindowDecode2D(seq);
    } else {
        window = BuildSeqTaskWindowBatch(seq, seqLen);
    }

    if (!window.valid) {
        return false;
    }
    start = window.start;
    len = window.len;
    return true;
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline bool CAUSAL_CONV1D_CLASS::ResolveSeqCacheIndex(int32_t seq, bool hasCacheIndices,
                                                                 int32_t &cacheIdx) const
{
    cacheIdx = seq;
    if (!hasCacheIndices) {
        return true;
    }

    const int64_t cacheIdx64 = ReadCacheIndex(seq);
    if (cacheIdx64 == tilingData_->padSlotId ||
        (tilingData_->hasNullBlock != 0 && cacheIdx64 == tilingData_->nullBlockId)) {
        return false;
    }
    if (!HasConvStates()) {

        cacheIdx = 0;
        return true;
    }
    cacheIdx = static_cast<int32_t>(cacheIdx64);
    return true;
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline int64_t CAUSAL_CONV1D_CLASS::ReadQueryStartLoc(int32_t index) const
{
    return (tilingData_->queryStartLocDtype == 1) ? static_cast<int64_t>(queryStartLocI32Gm.GetValue(index))
                                                  : queryStartLocGm.GetValue(index);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline int64_t CAUSAL_CONV1D_CLASS::ReadCacheIndex(int32_t index) const
{
    return (tilingData_->cacheIndicesDtype == 1) ? static_cast<int64_t>(cacheIndicesI32Gm.GetValue(index))
                                                 : cacheIndicesGm.GetValue(index);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline int64_t CAUSAL_CONV1D_CLASS::ReadHasInitialState(int32_t index) const
{
    if (tilingData_->hasInitialStateDtype == 2) {
        return static_cast<int64_t>(hasInitialStateBoolGm.GetValue(index));
    }
    return (tilingData_->hasInitialStateDtype == 1) ? static_cast<int64_t>(hasInitialStateI32Gm.GetValue(index))
                                                    : hasInitialStateGm.GetValue(index);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline int64_t CAUSAL_CONV1D_CLASS::ReadNumAcceptedTokens(int32_t index) const
{
    return (tilingData_->numAcceptedTokensDtype == 1)
               ? static_cast<int64_t>(numAcceptedTokensI32Gm.GetValue(index))
               : numAcceptedTokensGm.GetValue(index);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline bool CAUSAL_CONV1D_CLASS::ResolveSeqHasInit(int32_t seq, bool hasInitialState) const
{
    return HasConvStates() && hasInitialState && (ReadHasInitialState(seq) != 0);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::ProcessDefault()
{
    switch (GetSeqTaskWindowMode(tilingData_->inputMode)) {
        case SEQ_TASK_WINDOW_MODE_VARLEN:
            ProcessDefaultByWindowMode<SEQ_TASK_WINDOW_MODE_VARLEN>();
            return;
        case SEQ_TASK_WINDOW_MODE_DECODE2D:
            ProcessDefaultByWindowMode<SEQ_TASK_WINDOW_MODE_DECODE2D>();
            return;
        default:
            ProcessDefaultByWindowMode<SEQ_TASK_WINDOW_MODE_BATCH>();
            return;
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
template <int32_t kWindowMode>
__aicore__ inline void CAUSAL_CONV1D_CLASS::ProcessDefaultByWindowMode()
{
    const int32_t dim = tilingData_->dim;
    const int64_t xTokenStride = tilingData_->xTokenStride;
    const int32_t batch = tilingData_->batch;
    const int32_t seqLen = tilingData_->seqLen;
    const int32_t baseDim = static_cast<int32_t>(tilingData_->baseDim);
    const int32_t baseDimCnt = static_cast<int32_t>(tilingData_->baseDimCnt);
    const int32_t width = static_cast<int32_t>(tilingData_->width);
    const bool hasCacheIndices = (tilingData_->hasCacheIndices != 0);

    const bool hasInit = true;
    const bool isSpecDecodingGlobal = IsUpdateSpecDecodingEnabled();

    const uint32_t blockIdx = GetBlockIdx();
    const uint32_t blockNum = GetBlockNum();

    if (baseDim <= 0 || baseDimCnt <= 0 || baseDim > TileStep() || width < 2 || width > MAX_WIDTH) {
        ReleaseEvents();
        return;
    }

    const int64_t gridSize = static_cast<int64_t>(batch) * baseDimCnt;
    for (int64_t task = static_cast<int64_t>(blockIdx); task < gridSize; task += static_cast<int64_t>(blockNum)) {
        const int32_t seq = static_cast<int32_t>(task / baseDimCnt);
        const int32_t baseDimIdx = static_cast<int32_t>(task % baseDimCnt);
        const int32_t channelStart = baseDimIdx * baseDim;
        if (channelStart >= dim) {
            continue;
        }
        const int32_t curBaseDim = (channelStart + baseDim <= dim) ? baseDim : (dim - channelStart);

        int32_t start = 0;
        int32_t len = 0;
        if (!ResolveSeqTaskWindowByMode<kWindowMode>(seq, seqLen, start, len)) {
            continue;
        }

        int32_t cacheIdx = 0;
        if (!ResolveSeqCacheIndex(seq, hasCacheIndices, cacheIdx)) {
            continue;
        }

        int32_t stateTokenOffset = 0;
        if (isSpecDecodingGlobal) {
            int32_t accepted = static_cast<int32_t>(ReadNumAcceptedTokens(seq));
            stateTokenOffset = accepted - 1;
            const int32_t maxOffset = static_cast<int32_t>(tilingData_->stateLen - (width - 1));
            if (stateTokenOffset < 0) {
                stateTokenOffset = 0;
            } else if (stateTokenOffset > maxOffset) {
                stateTokenOffset = maxOffset;
            }
        }

        LoadWeightAndBias(channelStart, curBaseDim);

        InitRing(cacheIdx, hasInit, stateTokenOffset, start, len, channelStart, curBaseDim, xTokenStride);
        RunSeq(start, len, channelStart, curBaseDim, dim);

        if (isSpecDecodingGlobal) {

            DrainTaskMte3();
            WriteBackStateSpec(cacheIdx, hasInit, stateTokenOffset, start, len, channelStart, curBaseDim, dim);
        } else {
            WriteBackState(cacheIdx, len, channelStart, curBaseDim, dim);
        }

        DrainTaskMte3();
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline const CausalConv1dTilingData *CAUSAL_CONV1D_CLASS::GetTilingData() const
{
    return tilingData_;
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline int64_t CAUSAL_CONV1D_CLASS::XRowOffset(int64_t token, int64_t xStride) const
{
    return token * xStride;
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline bool CAUSAL_CONV1D_CLASS::HasActivation() const
{
    return (tilingData_ != nullptr) && (tilingData_->activationMode != 0);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline bool CAUSAL_CONV1D_CLASS::HasBias() const
{
    return (tilingData_ != nullptr) && (tilingData_->hasBias != 0);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline bool CAUSAL_CONV1D_CLASS::HasConvStates() const
{
    return (tilingData_ != nullptr) && (tilingData_->numCacheLines > 0);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline bool CAUSAL_CONV1D_CLASS::IsFnRollingFastPathEnabled() const
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    // 9201 keeps the bias in the RegBase FnRolling path (biasF slot, applied
    // before activation), so bias-bearing Fwd cases skip the generic slow path.
    return !kIsUpdateMode && (tilingData_ != nullptr) && (tilingData_->hasNumAcceptedTokens == 0);
#else
    return !kIsUpdateMode && (tilingData_ != nullptr) && (tilingData_->hasNumAcceptedTokens == 0) && !HasBias();
#endif
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline bool CAUSAL_CONV1D_CLASS::HasExplicitFnTokenSeqRanges() const
{
    return !kIsUpdateMode && (tilingData_ != nullptr) && (tilingData_->inputMode == 0) &&
           (tilingData_->hasExplicitTokenSeqRanges != 0) &&
           (tilingData_->explicitTokenSeqRangeCount >= tilingData_->tokenBlockCnt);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline bool CAUSAL_CONV1D_CLASS::IsUpdateSpecDecodingEnabled() const
{
    return kIsUpdateMode && (tilingData_->hasNumAcceptedTokens != 0) && (tilingData_->width == 4);
}

#include "causal_conv1d_fn_tasks.h"

#undef CAUSAL_CONV1D_CLASS
#undef CAUSAL_CONV1D_TEMPLATE_ARGS

}
#endif
