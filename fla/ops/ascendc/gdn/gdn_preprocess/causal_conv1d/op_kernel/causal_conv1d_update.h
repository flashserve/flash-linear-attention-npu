/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d_update.h
 * \brief CausalConv1d UPDATE (decode) kernel.
 */

#ifndef CAUSAL_CONV1D_UPDATE_H
#define CAUSAL_CONV1D_UPDATE_H

#include "causal_conv1d.h"

namespace NsCausalConv1d {

// UPDATE on RegBase archs keeps one row layout per task:
//   [weight kMaxWidth | bias | window (kMaxWidth-1 history + W tokens) | out W]
// all at the compile-time tier stride. Window rows stay contiguous so a window
// (with its history) is one 2D copy, and the last kMaxWidth-1 sequence rows end
// up at [lastWinLen, lastWinLen+kMaxWidth-1) for the state writeback.
template <typename T, uint32_t strideKey>
class CausalConv1dUpdate
    : public CausalConv1d<T, CAUSAL_CONV1D_TPL_RUN_MODE_UPDATE, CAUSAL_CONV1D_TPL_WIDTH_RUNTIME, strideKey> {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR convStates, GM_ADDR queryStartLoc,
                                GM_ADDR convStateIndices, GM_ADDR, GM_ADDR numAcceptedTokens, GM_ADDR y,
                                GM_ADDR workspace, const CausalConv1dTilingData *tilingData)
    {
        (void)workspace;
        this->ResetRuntimeState(tilingData);
        this->xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(x));
        this->weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(weight));
        this->biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(bias));
        this->convStatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(convStates));
        this->queryStartLocGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(queryStartLoc));
        this->queryStartLocI32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(queryStartLoc));
        this->cacheIndicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(convStateIndices));
        this->cacheIndicesI32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(convStateIndices));
        this->numAcceptedTokensGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(numAcceptedTokens));
        this->numAcceptedTokensI32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(numAcceptedTokens));
        this->yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
        this->pipe.InitBuffer(this->inBuf, kTotalRows * this->TileStep() * sizeof(T));
        AllocUpdateEvents();
#else
        this->InitSharedBuffersAndEvents();
#endif
    }

    __aicore__ inline void Process()
    {
        const CausalConv1dTilingData *tilingData = this->GetTilingData();
        const int32_t dim = tilingData->dim;
        const int32_t baseDimCnt = static_cast<int32_t>(tilingData->baseDimCnt);
        const int32_t width = static_cast<int32_t>(tilingData->width);
        const int32_t baseDim = static_cast<int32_t>(tilingData->baseDim);
        if (baseDim <= 0 || baseDimCnt <= 0 || baseDim > this->TileStep() || width < 2 || width > MAX_WIDTH || dim <= 0 ||
            tilingData->batch <= 0) {
            ReleaseTaskResources();
            return;
        }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
        ProcessUpdateRegbase();
#else
        this->ProcessDefault();
#endif
        ReleaseTaskResources();
    }

private:
    static constexpr int32_t kWinTokens = kUpdateWinTokenCnt[strideKey];
    static constexpr int32_t kHistRows = kMaxWidth - 1;
    static constexpr int32_t kWeightRow0 = 0;
    static constexpr int32_t kBiasRow = kMaxWidth;
    static constexpr int32_t kWindowRow0 = kMaxWidth + 1;
    static constexpr int32_t kOutRow0 = kWindowRow0 + kHistRows + kWinTokens;
    static constexpr int32_t kTotalRows = kOutRow0 + kWinTokens;
    static constexpr int32_t kSpecKeepRows = kMaxWidth - 2;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
    TEventID updateMte2ToVEvent_;
    TEventID updateVToMte2Event_;
    TEventID updateMte2ToMte3Event_;
    TEventID updateMte3ToMte2Event_;
    TEventID updateVToMte3Event_;
    TEventID updateMte3ToVEvent_;

    __aicore__ inline void AllocUpdateEvents()
    {
        updateMte2ToVEvent_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
        updateVToMte2Event_ = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();
        updateMte2ToMte3Event_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();
        updateMte3ToMte2Event_ = GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>();
        updateVToMte3Event_ = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
        updateMte3ToVEvent_ = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    }

    __aicore__ inline void ReleaseUpdateEvents()
    {
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(updateMte2ToVEvent_);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(updateVToMte2Event_);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(updateMte2ToMte3Event_);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(updateMte3ToMte2Event_);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(updateVToMte3Event_);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(updateMte3ToVEvent_);
    }
#endif

    __aicore__ inline void ReleaseTaskResources()
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
        ReleaseUpdateEvents();
#else
        this->ReleaseEvents();
#endif
    }

    __aicore__ inline LocalTensor<T> Row(int32_t row)
    {
        return this->inBuf.template Get<T>()[row * this->TileStep()];
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
    // 2D row copy with a per-row fallback when a row gap is not expressible in
    // 32B blocks (x row stride is a runtime view stride).
    __aicore__ inline void CopyRowsGmToUb(LocalTensor<T> dst, GlobalTensor<T> src, int64_t srcOffset, int32_t rows,
                                          int64_t srcRowStride, int32_t blockDim)
    {
        constexpr int64_t kBytesPerBlock = 32;
        const int32_t blockLen = blockDim * static_cast<int32_t>(sizeof(T)) / 32;
        const int64_t srcGapBytes = (srcRowStride - static_cast<int64_t>(blockDim)) * static_cast<int64_t>(sizeof(T));
        const int32_t dstGap = this->TileStep() - blockDim;
        if (rows > 1 && blockLen <= 65535 && srcGapBytes >= 0 && srcGapBytes % kBytesPerBlock == 0 &&
            srcGapBytes / kBytesPerBlock <= 65535 && dstGap * static_cast<int32_t>(sizeof(T)) / 32 <= 65535) {
            const DataCopyParams params{static_cast<uint16_t>(rows), static_cast<uint16_t>(blockLen),
                                        static_cast<uint16_t>(srcGapBytes / kBytesPerBlock),
                                        static_cast<uint16_t>(dstGap * static_cast<int32_t>(sizeof(T)) / 32)};
            DataCopy(dst, src[srcOffset], params);
            return;
        }
        for (int32_t r = 0; r < rows; ++r) {
            DataCopy(dst[r * this->TileStep()], src[srcOffset + static_cast<int64_t>(r) * srcRowStride], blockDim);
        }
    }

    __aicore__ inline void CopyRowsUbToGm(GlobalTensor<T> dst, int64_t dstOffset, LocalTensor<T> src, int32_t rows,
                                          int64_t dstRowStride, int32_t blockDim)
    {
        constexpr int64_t kBytesPerBlock = 32;
        const int32_t blockLen = blockDim * static_cast<int32_t>(sizeof(T)) / 32;
        const int64_t dstGapBytes = (dstRowStride - static_cast<int64_t>(blockDim)) * static_cast<int64_t>(sizeof(T));
        const int32_t srcGap = this->TileStep() - blockDim;
        if (rows > 1 && blockLen <= 65535 && dstGapBytes >= 0 && dstGapBytes % kBytesPerBlock == 0 &&
            dstGapBytes / kBytesPerBlock <= 65535 && srcGap * static_cast<int32_t>(sizeof(T)) / 32 <= 65535) {
            const DataCopyParams params{static_cast<uint16_t>(rows), static_cast<uint16_t>(blockLen),
                                        static_cast<uint16_t>(srcGap * static_cast<int32_t>(sizeof(T)) / 32),
                                        static_cast<uint16_t>(dstGapBytes / kBytesPerBlock)};
            DataCopy(dst[dstOffset], src, params);
            return;
        }
        for (int32_t r = 0; r < rows; ++r) {
            DataCopy(dst[dstOffset + static_cast<int64_t>(r) * dstRowStride], src[r * this->TileStep()], blockDim);
        }
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    // UB -> UB row copy (PIPE_V). copy_ubuf_to_ubuf counts bursts and gaps in
    // 32B blocks, so the burst length is rounded up: the extra elements only land
    // in each row's padding inside the aligned tile stride and are never read.
    __aicore__ inline void CopyRowsUbToUb(LocalTensor<T> dst, LocalTensor<T> src, int32_t rows, int32_t blockDim)
    {
        constexpr int32_t kBytesPerBlock = 32;
        const int32_t blockLen = (blockDim * static_cast<int32_t>(sizeof(T)) + kBytesPerBlock - 1) / kBytesPerBlock;
        const int32_t strideBlocks = this->TileStep() * static_cast<int32_t>(sizeof(T)) / kBytesPerBlock;
        const int32_t rowGap = strideBlocks - blockLen;
        if (blockLen <= 0 || rowGap < 0 || blockLen > 65535 || rowGap > 65535) {
            return;
        }
        const DataCopyParams params{static_cast<uint16_t>(rows), static_cast<uint16_t>(blockLen),
                                    static_cast<uint16_t>(rowGap), static_cast<uint16_t>(rowGap)};
        DataCopy(dst, src, params);
    }

    // A6 update writes y in place over x, so by the time a later window runs the
    // x GM rows covering its history already hold outputs. The previous window's
    // token block is still intact in UB (only `out` rows are overwritten), so the
    // history rows are shifted from there instead of re-reading x GM.
    __aicore__ inline void ShiftUpdateHistoryFromPreviousWindow(int32_t baseDim)
    {
        const int32_t histCount = static_cast<int32_t>(this->tilingData_->width) - 1;
        const int32_t histRow0 = kMaxWidth - static_cast<int32_t>(this->tilingData_->width);
        LocalTensor<T> region = Row(kWindowRow0);
        // Destination rows [histRow0, histRow0+histCount) hold tokens
        // [winStart-histCount, winStart); the previous window's token block sits
        // exactly kWinTokens rows lower.
        CopyRowsUbToUb(region[histRow0 * this->TileStep()], region[(histRow0 + kWinTokens) * this->TileStep()],
                       histCount, baseDim);
    }
#endif

    __aicore__ inline void LoadUpdateWeightsAndBias(int32_t channelStart, int32_t baseDim)
    {
        const int32_t dim = static_cast<int32_t>(this->tilingData_->dim);
        const int32_t width = static_cast<int32_t>(this->tilingData_->width);
        CopyRowsGmToUb(Row(kWeightRow0), this->weightGm, channelStart, width, dim, baseDim);
        if (this->HasBias()) {
            DataCopy(Row(kBiasRow), this->biasGm[channelStart], baseDim);
        }
    }

    __aicore__ inline void LoadUpdateWindow(int32_t winIndex, int32_t start, int32_t winStart, int32_t winLen,
                                            int32_t cacheIdx, int32_t stateTokenOffset, int32_t channelStart,
                                            int32_t baseDim)
    {
        const int32_t histCount = static_cast<int32_t>(this->tilingData_->width) - 1;
        LocalTensor<T> region = Row(kWindowRow0);
        // x[t] lives at region row kHistRows+t; history rows [width-1] sit just
        // before it, at [kMaxWidth-width, kMaxWidth-1).
        const int32_t histRow0 = kMaxWidth - static_cast<int32_t>(this->tilingData_->width);
        if (winIndex == 0) {
            const int64_t stateOffset = static_cast<int64_t>(cacheIdx) * this->tilingData_->convStateStride0 +
                                        static_cast<int64_t>(stateTokenOffset) * this->tilingData_->convStateStride1 +
                                        channelStart;
            CopyRowsGmToUb(region[histRow0 * this->TileStep()], this->convStatesGm, stateOffset, histCount,
                           this->tilingData_->convStateStride1, baseDim);
            const int64_t xOffset =
                this->XRowOffset(static_cast<int64_t>(start) + winStart, this->tilingData_->xTokenStride) + channelStart;
            CopyRowsGmToUb(region[kHistRows * this->TileStep()], this->xGm, xOffset, winLen,
                           this->tilingData_->xTokenStride, baseDim);
            return;
        }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
        // A6 update writes y in place over x, so the x GM rows that used to seed
        // this window's history are already outputs. Shift them from the previous
        // window's UB token block first, then load only the fresh token rows.
        ShiftUpdateHistoryFromPreviousWindow(baseDim);
        // The shift (PIPE_V) reads rows the MTE2 token load below overwrites.
        SetFlag<HardEvent::V_MTE2>(updateVToMte2Event_);
        WaitFlag<HardEvent::V_MTE2>(updateVToMte2Event_);
        const int64_t xOffset =
            this->XRowOffset(static_cast<int64_t>(start) + winStart, this->tilingData_->xTokenStride) + channelStart;
        CopyRowsGmToUb(region[kHistRows * this->TileStep()], this->xGm, xOffset, winLen,
                       this->tilingData_->xTokenStride, baseDim);
#else
        // Window k>0 re-reads its history rows from x so the region stays one
        // contiguous run: row histRow0+r holds token winStart-histCount+r.
        const int64_t xOffset = this->XRowOffset(static_cast<int64_t>(start) + winStart - histCount,
                                                 this->tilingData_->xTokenStride) +
                                channelStart;
        CopyRowsGmToUb(region[histRow0 * this->TileStep()], this->xGm, xOffset, winLen + histCount,
                       this->tilingData_->xTokenStride, baseDim);
#endif
    }

    template <int32_t kWidth>
    __aicore__ inline void RunUpdateWindow(int32_t winLen, int32_t baseDim)
    {
        LocalTensor<T> weight = Row(kWeightRow0);
        LocalTensor<T> bias = Row(kBiasRow);
        LocalTensor<T> region = Row(kWindowRow0);
        LocalTensor<T> out = Row(kOutRow0);
        if (this->HasBias()) {
            if (this->HasActivation()) {
                ComputeUpdateWindowRegbase<T, kWidth, true, true>(region, weight, bias, out, winLen, baseDim,
                                                                  this->TileStep());
            } else {
                ComputeUpdateWindowRegbase<T, kWidth, true, false>(region, weight, bias, out, winLen, baseDim,
                                                                   this->TileStep());
            }
        } else {
            if (this->HasActivation()) {
                ComputeUpdateWindowRegbase<T, kWidth, false, true>(region, weight, bias, out, winLen, baseDim,
                                                                   this->TileStep());
            } else {
                ComputeUpdateWindowRegbase<T, kWidth, false, false>(region, weight, bias, out, winLen, baseDim,
                                                                    this->TileStep());
            }
        }
    }

    __aicore__ inline void ComputeUpdateWindow(int32_t winLen, int32_t width, int32_t baseDim)
    {
        if (width == 2) {
            RunUpdateWindow<2>(winLen, baseDim);
        } else if (width == 3) {
            RunUpdateWindow<3>(winLen, baseDim);
        } else {
            RunUpdateWindow<4>(winLen, baseDim);
        }
    }

    __aicore__ inline void WriteUpdateY(int32_t tokenStart, int32_t winLen, int32_t channelStart, int32_t baseDim,
                                        int32_t dim)
    {
        if (static_cast<int32_t>(this->tilingData_->headNum) > 0) {
            LocalTensor<T> out = Row(kOutRow0);
            for (int32_t t = 0; t < winLen; ++t) {
                LocalTensor<T> row = out[t * this->TileStep()];
                this->WriteFnOutput(row, tokenStart + t, channelStart, baseDim, dim);
            }
            return;
        }
        CopyRowsUbToGm(this->yGm, static_cast<int64_t>(tokenStart) * dim + channelStart, Row(kOutRow0), winLen, dim,
                       baseDim);
    }

    // Spec writeback: state rows 0..kSpecKeepRows-1 shift from the history rows
    // already in UB (no GM re-read), then each window writes its x rows.
    __aicore__ inline void WriteUpdateSpecShift(int32_t cacheIdx, int32_t channelStart, int32_t baseDim)
    {
        const int64_t dstOffset = static_cast<int64_t>(cacheIdx) * this->tilingData_->convStateStride0 + channelStart;
        CopyRowsUbToGm(this->convStatesGm, dstOffset, Row(kWindowRow0 + 1), kSpecKeepRows,
                       this->tilingData_->convStateStride1, baseDim);
    }

    __aicore__ inline void WriteUpdateSpecWindow(int32_t winStart, int32_t winLen, int32_t cacheIdx,
                                                 int32_t channelStart, int32_t baseDim)
    {
        const int64_t dstOffset = static_cast<int64_t>(cacheIdx) * this->tilingData_->convStateStride0 +
                                  static_cast<int64_t>(kSpecKeepRows + winStart) *
                                      this->tilingData_->convStateStride1 +
                                  channelStart;
        CopyRowsUbToGm(this->convStatesGm, dstOffset, Row(kWindowRow0 + kHistRows), winLen,
                       this->tilingData_->convStateStride1, baseDim);
    }

    __aicore__ inline void WriteUpdateTailState(int32_t lastWinLen, int32_t cacheIdx, int32_t channelStart,
                                                int32_t baseDim)
    {
        const int32_t histCount = static_cast<int32_t>(this->tilingData_->width) - 1;
        const int64_t dstOffset = static_cast<int64_t>(cacheIdx) * this->tilingData_->convStateStride0 + channelStart;
        CopyRowsUbToGm(this->convStatesGm, dstOffset, Row(kWindowRow0 + kHistRows + lastWinLen - histCount), histCount,
                       this->tilingData_->convStateStride1, baseDim);
    }

    __aicore__ inline void ProcessUpdateRegbase()
    {
        const int32_t dim = static_cast<int32_t>(this->tilingData_->dim);
        const int32_t batch = static_cast<int32_t>(this->tilingData_->batch);
        const int32_t seqLen = static_cast<int32_t>(this->tilingData_->seqLen);
        const int32_t baseDim = static_cast<int32_t>(this->tilingData_->baseDim);
        const int32_t baseDimCnt = static_cast<int32_t>(this->tilingData_->baseDimCnt);
        const int32_t width = static_cast<int32_t>(this->tilingData_->width);
        const bool hasCacheIndices = (this->tilingData_->hasCacheIndices != 0);
        const bool isSpec = this->IsUpdateSpecDecodingEnabled();
        const bool sharedWeights = (baseDimCnt == 1);
        const int32_t stateLen = static_cast<int32_t>(this->tilingData_->stateLen);

        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        const int64_t gridSize = static_cast<int64_t>(batch) * baseDimCnt;

        bool pendingV = false;
        bool pendingStateMte3 = false;
        bool pendingOutMte3 = false;
        bool weightsLoaded = false;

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
            if (!this->ResolveSeqTaskWindow(seq, static_cast<int32_t>(this->tilingData_->inputMode), seqLen, start,
                                            len)) {
                continue;
            }
            int32_t cacheIdx = 0;
            if (!this->ResolveSeqCacheIndex(seq, hasCacheIndices, cacheIdx)) {
                continue;
            }
            int32_t stateTokenOffset = 0;
            if (isSpec) {
                int32_t accepted = static_cast<int32_t>(this->ReadNumAcceptedTokens(seq));
                stateTokenOffset = accepted - 1;
                const int32_t maxOffset = stateLen - (width - 1);
                stateTokenOffset = (stateTokenOffset < 0) ? 0 : ((stateTokenOffset > maxOffset) ? maxOffset
                                                                                              : stateTokenOffset);
            }

            if (pendingV) {
                WaitFlag<HardEvent::V_MTE2>(updateVToMte2Event_);
                pendingV = false;
            }
            if (pendingStateMte3) {
                WaitFlag<HardEvent::MTE3_MTE2>(updateMte3ToMte2Event_);
                pendingStateMte3 = false;
            }
            if (!sharedWeights || !weightsLoaded) {
                LoadUpdateWeightsAndBias(channelStart, curBaseDim);
                weightsLoaded = true;
            }

            // Width=4 spec decode needs 2+len state rows; otherwise (and for
            // every width 2/3 run) the writeback keeps the last width-1 tokens.
            const bool specLayout = isSpec && (kSpecKeepRows + len <= stateLen);
            int32_t winStart = 0;
            int32_t winIndex = 0;
            int32_t lastWinLen = 0;
            for (; winStart < len; winStart += kWinTokens, ++winIndex) {
                const int32_t winLen = ((len - winStart) < kWinTokens) ? (len - winStart) : kWinTokens;
                if (winIndex > 0) {
                    WaitFlag<HardEvent::V_MTE2>(updateVToMte2Event_);
                    pendingV = false;
                    if (pendingStateMte3) {
                        WaitFlag<HardEvent::MTE3_MTE2>(updateMte3ToMte2Event_);
                        pendingStateMte3 = false;
                    }
                }
                LoadUpdateWindow(winIndex, start, winStart, winLen, cacheIdx, stateTokenOffset, channelStart,
                                 curBaseDim);
                SetFlag<HardEvent::MTE2_V>(updateMte2ToVEvent_);
                WaitFlag<HardEvent::MTE2_V>(updateMte2ToVEvent_);
                if (pendingOutMte3) {
                    WaitFlag<HardEvent::MTE3_V>(updateMte3ToVEvent_);
                    pendingOutMte3 = false;
                }
                ComputeUpdateWindow(winLen, width, curBaseDim);
                SetFlag<HardEvent::V_MTE3>(updateVToMte3Event_);
                WaitFlag<HardEvent::V_MTE3>(updateVToMte3Event_);
                WriteUpdateY(start + winStart, winLen, channelStart, curBaseDim, dim);
                SetFlag<HardEvent::MTE3_V>(updateMte3ToVEvent_);
                pendingOutMte3 = true;
                SetFlag<HardEvent::V_MTE2>(updateVToMte2Event_);
                pendingV = true;

                if (specLayout) {
                    SetFlag<HardEvent::MTE2_MTE3>(updateMte2ToMte3Event_);
                    WaitFlag<HardEvent::MTE2_MTE3>(updateMte2ToMte3Event_);
                    if (winIndex == 0) {
                        WriteUpdateSpecShift(cacheIdx, channelStart, curBaseDim);
                    }
                    WriteUpdateSpecWindow(winStart, winLen, cacheIdx, channelStart, curBaseDim);
                    SetFlag<HardEvent::MTE3_MTE2>(updateMte3ToMte2Event_);
                    pendingStateMte3 = true;
                }
                lastWinLen = winLen;
            }

            if (!specLayout) {
                SetFlag<HardEvent::MTE2_MTE3>(updateMte2ToMte3Event_);
                WaitFlag<HardEvent::MTE2_MTE3>(updateMte2ToMte3Event_);
                WriteUpdateTailState(lastWinLen, cacheIdx, channelStart, curBaseDim);
                SetFlag<HardEvent::MTE3_MTE2>(updateMte3ToMte2Event_);
                pendingStateMte3 = true;
            }
        }

        if (pendingV) {
            WaitFlag<HardEvent::V_MTE2>(updateVToMte2Event_);
        }
        if (pendingStateMte3) {
            WaitFlag<HardEvent::MTE3_MTE2>(updateMte3ToMte2Event_);
        }
        if (pendingOutMte3) {
            WaitFlag<HardEvent::MTE3_V>(updateMte3ToVEvent_);
        }
    }
#endif
};

template <typename T, uint32_t strideKey>
__aicore__ inline void RunCausalConv1dUpdate(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR convStates,
                                             GM_ADDR queryStartLoc, GM_ADDR convStateIndices,
                                             GM_ADDR hasInitialState, GM_ADDR numAcceptedTokens, GM_ADDR y,
                                             GM_ADDR workspace,
                                             const CausalConv1dTilingData *tilingData)
{
    CausalConv1dUpdate<T, strideKey> op;
    op.Init(x, weight, bias, convStates, queryStartLoc, convStateIndices, hasInitialState, numAcceptedTokens, y,
            workspace, tilingData);
    op.Process();
}

}

#endif
