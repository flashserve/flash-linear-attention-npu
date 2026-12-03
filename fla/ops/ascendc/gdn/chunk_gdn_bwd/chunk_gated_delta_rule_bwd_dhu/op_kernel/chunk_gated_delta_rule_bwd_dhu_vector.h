/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_gated_delta_rule_bwd_dhu_vector.h
 * \brief A2/A3 vector path for chunk_gated_delta_rule_bwd_dhu.
 */

#ifndef CHUNK_GATED_DELTA_RULE_BWD_DHU_VECTOR_H
#define CHUNK_GATED_DELTA_RULE_BWD_DHU_VECTOR_H


#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "adv_api/utils/init_global_memory.h"
#include "chunk_gated_delta_rule_bwd_dhu_common.h"
#include "chunk_gated_delta_rule_bwd_dhu_struct.h"

namespace GDN {

template <typename DT, typename GT, int USE_GK>
class ChunkGatedDeltaRuleBwdDhuVector {
public:
    __aicore__ inline ChunkGatedDeltaRuleBwdDhuVector() = default;

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR gate, GM_ADDR dv, GM_ADDR dht,
                                GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR dh,
                                GM_ADDR dh0, GM_ADDR dv2, GM_ADDR workspace,
                                const ChunkGatedDeltaRuleBwdDhuTilingData *__restrict tilingData,
                                AscendC::TPipe *pipe)
    {
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(q));
        gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ GT *>(gate));
        dvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(dv));
        hasDht_ = dht != nullptr;
        if (hasDht_) {
            if (tilingData->dhtFp32) {
                dhtFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dht));
            } else {
                dhtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(dht));
            }
        }
        cuSeqlens_ = cuSeqlens;
        chunkIndices_ = chunkIndices;
        // q/g/dv 均为一次性流式读，禁 L2 防止写分配驱逐 dh/dv2 及 qg/termQ/termW
        // 等 ping-pong workspace 行（cube 侧 gmK/gmDO/gmWT 同理；dh/dv2 输出与
        // 全部 workspace 段保持默认 NORMAL——它们是对端即读的生产者-消费者数据）。
        // 变长模式下跨 task 的 L2 复用有收益（frag64 实测反噬），
        // 仅固定长度（cuSeqlens == nullptr）启用。须在 cuSeqlens_ 赋值后判断。
        if (cuSeqlens_ == nullptr) {
            qGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            gateGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            dvGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        dhGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(dh));
        if (tilingData->hasDh0 != 0 && dh0 != nullptr) {
            if (tilingData->dh0Fp32) {
                dh0Fp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dh0));
            } else {
                dh0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(dh0));
            }
            dh0Addr_ = dh0;
            hasDh0_ = true;
        }
        dv2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(dv2));
        workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(workspace));
        workspaceStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace));

        tiling_ = tilingData;
        pipe_ = pipe;
        B_ = tiling_->B;
        HK_ = tiling_->HK;
        HV_ = tiling_->HV;
        T_ = tiling_->T;
        K_ = tiling_->K;
        V_ = tiling_->V;
        HRatio_ = tiling_->HRatio;
        chunkSize_ = tiling_->chunkSize;
        totalChunkNum_ = tiling_->totalChunkNum;
        headsPerTask_ = tiling_->headsPerTask;
        headWindowNum_ = tiling_->headWindowNum;
        taskNum_ = tiling_->taskNum;
        isVariable_ = tiling_->isVariable;
        stateVFirst_ = tiling_->stateVFirst != 0;
        scale_ = tiling_->scale;
        qgWorkspaceOffset_ = tiling_->qgWorkspaceOffset;
        stateWorkspaceOffset_ = tiling_->stateWorkspaceOffset;
        dvStateWorkspaceOffset_ = tiling_->dvStateWorkspaceOffset;
        termQWorkspaceOffset_ = tiling_->termQWorkspaceOffset;
        termWWorkspaceOffset_ = tiling_->termWWorkspaceOffset;
        workspaceElemsPerSubBlock_ = tiling_->workspaceElemsPerSubBlock;
        dh0ClearCoreNum_ = tiling_->dh0ClearCoreNum;
        dh0ClearElemsPerCore_ = tiling_->dh0ClearElemsPerCore;
        dh0ClearTailElems_ = tiling_->dh0ClearTailElems;
        vecRow_ = tiling_->vecRow > 0 ? tiling_->vecRow : 8;
        gateElems_ = K_ > chunkSize_ ? K_ : chunkSize_;
        subBlockNum_ = static_cast<int64_t>(AscendC::GetSubBlockNum());
        if (subBlockNum_ <= 0) {
            subBlockNum_ = 1;
        }
        subBlockIdx_ = static_cast<int64_t>(AscendC::GetSubBlockIdx());
        if (subBlockIdx_ < 0 || subBlockIdx_ >= subBlockNum_) {
            subBlockIdx_ = 0;
        }

        const int64_t inputElems = vecRow_ * (K_ > V_ ? K_ : V_);
        const int64_t outputRows = vecRow_ > 16 ? vecRow_ : 16;
        const int64_t outputElems = outputRows * (K_ > V_ ? K_ : V_);
        const int64_t brcbElems = vecRow_ * BRCB_ROW_FLOAT_ELEMS;
        pipe_->InitBuffer(qInputPing_, inputElems * static_cast<int64_t>(sizeof(DT)));
        pipe_->InitBuffer(qInputPong_, inputElems * static_cast<int64_t>(sizeof(DT)));
        pipe_->InitBuffer(gInputPing_, gateElems_ * static_cast<int64_t>(sizeof(GT)));
        pipe_->InitBuffer(gInputPong_, gateElems_ * static_cast<int64_t>(sizeof(GT)));
        pipe_->InitBuffer(outputPing_, outputElems * static_cast<int64_t>(sizeof(DT)));
        pipe_->InitBuffer(outputPong_, outputElems * static_cast<int64_t>(sizeof(DT)));
        pipe_->InitBuffer(statePing_, vecRow_ * V_ * static_cast<int64_t>(sizeof(float)));
        pipe_->InitBuffer(statePong_, vecRow_ * V_ * static_cast<int64_t>(sizeof(float)));
        pipe_->InitBuffer(qFp32Buf_, inputElems * static_cast<int64_t>(sizeof(float)));
        pipe_->InitBuffer(gateFactorAllFp32_, HEADS_PER_TASK * gateElems_ * static_cast<int64_t>(sizeof(float)));
        if constexpr (USE_GK == 0) {
            pipe_->InitBuffer(gRawAllFp32_, HEADS_PER_TASK * gateElems_ * static_cast<int64_t>(sizeof(float)));
            pipe_->InitBuffer(dvGateFactorAllFp32_,
                              HEADS_PER_TASK * gateElems_ * static_cast<int64_t>(sizeof(float)));
        }
        pipe_->InitBuffer(gBrcbBuf_, brcbElems * static_cast<int64_t>(sizeof(float)));
        pipe_->InitBuffer(outFp32Buf_, inputElems * static_cast<int64_t>(sizeof(float)));

        qInputBuf_[0] = qInputPing_.template Get<DT>();
        qInputBuf_[1] = qInputPong_.template Get<DT>();
        gateInputBuf_[0] = gInputPing_.template Get<GT>();
        gateInputBuf_[1] = gInputPong_.template Get<GT>();
        outputBuf_[0] = outputPing_.template Get<DT>();
        outputBuf_[1] = outputPong_.template Get<DT>();
        stateBuf_[0] = statePing_.template Get<float>();
        stateBuf_[1] = statePong_.template Get<float>();

        InitVectorEvents();
    }

    __aicore__ inline void Process()
    {
        if (hasDh0_) {
            const int64_t vecBlockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
            if (vecBlockIdx >= 0 && vecBlockIdx < dh0ClearCoreNum_) {
                int64_t clearOffset = vecBlockIdx * dh0ClearElemsPerCore_;
                int64_t clearElems = dh0ClearElemsPerCore_;
                if (vecBlockIdx + 1 == dh0ClearCoreNum_) {
                    clearOffset = (dh0ClearCoreNum_ - 1) * dh0ClearElemsPerCore_;
                    clearElems = dh0ClearTailElems_;
                }
                if (clearElems > 0) {
                    if (!tiling_->dh0Fp32) {
                        AscendC::GlobalTensor<uint16_t> dh0ClearGm;
                        dh0ClearGm.SetGlobalBuffer(
                            reinterpret_cast<__gm__ uint16_t *>(dh0Addr_) + clearOffset);
                        AscendC::Fill(dh0ClearGm, static_cast<uint64_t>(clearElems),
                                      static_cast<uint16_t>(0));
                    } else {
                        AscendC::GlobalTensor<uint32_t> dh0ClearGm;
                        dh0ClearGm.SetGlobalBuffer(
                            reinterpret_cast<__gm__ uint32_t *>(dh0Addr_) + clearOffset);
                        AscendC::Fill(dh0ClearGm, static_cast<uint64_t>(clearElems),
                                      static_cast<uint32_t>(0));
                    }
                }
            }
            AscendC::SyncAll<true>();
        }

        const int64_t coreIdx = static_cast<int64_t>(AscendC::GetBlockIdx() / subBlockNum_);
        const int64_t blockNum = static_cast<int64_t>(AscendC::GetBlockNum());

        for (int64_t taskIdx = coreIdx; taskIdx < taskNum_; taskIdx += blockNum) {
            const int64_t seqIdx = taskIdx / headWindowNum_;
            const int64_t headWindowIdx = taskIdx - seqIdx * headWindowNum_;
            const int64_t hvBase = headWindowIdx * headsPerTask_;
            const int64_t headCnt = Min(headsPerTask_, HV_ - hvBase);
            const int64_t taskRound = (taskIdx - coreIdx) / blockNum;
            const int64_t windowStartSlot = (taskRound & 1) * HEADS_PER_TASK;
            if (headCnt <= 0) {
                continue;
            }

            SeqInfo seqInfo;
            // 变长前缀增量缓存（taskIdx 递增 → seqIdx 单调不减）
            GetSeqInfoCached(cuSeqlens_, *tiling_, seqIdx, seqInfoCache_, seqInfo);
            if (!seqInfo.valid) {
                if (isVariable_ != 0 && seqInfo.tokenStart == seqInfo.tokenEnd) {
                    CopyEmptySequenceDh0(seqIdx, hvBase, headCnt);
                }
                continue;
            }

            for (int64_t headOffset = 0; headOffset < headCnt; ++headOffset) {
                if (headOffset % subBlockNum_ != subBlockIdx_) {
                    continue;
                }
                const int64_t workspaceBase = WorkspaceBase(coreIdx, windowStartSlot + headOffset);
                for (int64_t rowOffset = 0; rowOffset < K_; rowOffset += vecRow_) {
                    const int64_t curRows = Min(vecRow_, K_ - rowOffset);
                    const uint32_t elems = static_cast<uint32_t>(curRows * V_);
                    const uint32_t stateIdx = curStatePingPong_;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[stateIdx]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[stateIdx]);
                    AscendC::LocalTensor<float> stateFp32 = stateBuf_[stateIdx];
                    if (hasDht_) {
                        LoadDhtRows(stateFp32, (seqIdx * HV_ + hvBase + headOffset) * K_ * V_,
                                    rowOffset, curRows, stateIdx);
                    } else {
                        AscendC::Duplicate(stateFp32, 0.0f, elems);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    CopyOutStateRows(stateIdx, stateFp32, StateWorkspaceFloatOffset(workspaceBase, rowOffset), elems);
                    curStatePingPong_ ^= 1U;
                }
            }

            for (int64_t chunkIdx = seqInfo.chunkCnt - 1; chunkIdx >= 0; --chunkIdx) {
                ChunkInfo chunkInfo;
                GetChunkInfoBySeqChunk(chunkIndices_, *tiling_, seqInfo, chunkIdx, chunkInfo);
                if (!chunkInfo.valid) {
                    continue;
                }

                for (int64_t headOffset = 0; headOffset < headCnt; ++headOffset) {
                    const int64_t workspaceSlot = windowStartSlot + headOffset;
                    const int64_t hv = hvBase + headOffset;
                    const int64_t hq = hv / HRatio_;
                    const int64_t workspaceBase = WorkspaceBase(coreIdx, workspaceSlot);
                    const int64_t dhBase = DhOffset(chunkInfo.bIdx, hv, chunkInfo.outputChunkIdx);
                    if (headOffset % subBlockNum_ != subBlockIdx_) {
                        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecToCubeFlag_);
                        // 配平：非归属 subblock 同点空转 set dhReady（cube 侧
                        // 两个 mode-2 wait 各需两个 AIV 的计数）。
                        // chunk 链浅时禁用拆分同步（见 SYNC_SPLIT_MIN_CHUNKS）
                        if (seqInfo.chunkCnt >= SYNC_SPLIT_MIN_CHUNKS) {
                            Catlass::Arch::CrossCoreFlag dhReadyFlag{DH_READY_FLAG};
                            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(dhReadyFlag);
                        }
                        continue;
                    }
                    AscendC::LocalTensor<float> gateFactor =
                        gateFactorAllFp32_.template Get<float>()[headOffset * gateElems_];
                    AscendC::LocalTensor<float> gBrcb = gBrcbBuf_.template Get<float>();
                    if constexpr (USE_GK == 0) {
                        AscendC::LocalTensor<float> gateRaw =
                            gRawAllFp32_.template Get<float>()[headOffset * gateElems_];
                        const uint32_t gateIdx = CopyInGateRows(
                            gateGm_, gateInputBuf_[curGateInputPingPong_],
                            GOffset(chunkInfo.bIdx, hv, chunkInfo.tokenStart),
                            static_cast<uint32_t>(chunkInfo.chunkLen));
                        CastGateInputRows(gateRaw, gateInputBuf_[gateIdx],
                                          static_cast<uint32_t>(chunkInfo.chunkLen), gateIdx);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (tiling_->useExp2 != 0) {
                            AscendC::Muls(gateFactor, gateRaw, LN2,
                                          static_cast<uint32_t>(chunkInfo.chunkLen));
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Exp(gateFactor, gateFactor,
                                         static_cast<uint32_t>(chunkInfo.chunkLen));
                        } else {
                            AscendC::Exp(gateFactor, gateRaw,
                                         static_cast<uint32_t>(chunkInfo.chunkLen));
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        const int64_t lastRow = chunkInfo.chunkLen - 1;
                        const int64_t lastRowBase = (lastRow / BRCB_GROUP_ROWS) * BRCB_GROUP_ROWS;
                        AscendC::Brcb(gBrcb, gateFactor[lastRowBase], 1, {1, 8});
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        const int64_t lastToken = chunkInfo.tokenStart + chunkInfo.chunkLen - 1;
                        const uint32_t gateIdx = CopyInGateRows(
                            gateGm_, gateInputBuf_[curGateInputPingPong_],
                            ((chunkInfo.bIdx * HV_ + hv) * T_ + lastToken) * K_,
                            static_cast<uint32_t>(K_));
                        CastGateInputRows(gateFactor, gateInputBuf_[gateIdx], static_cast<uint32_t>(K_), gateIdx);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(gateFactor, gateFactor, LN2, static_cast<uint32_t>(K_));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Exp(gateFactor, gateFactor, static_cast<uint32_t>(K_));
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    for (int64_t rowOffset = 0; rowOffset < K_; rowOffset += vecRow_) {
                        const int64_t curRows = Min(vecRow_, K_ - rowOffset);
                        const uint32_t elems = static_cast<uint32_t>(curRows * V_);
                        const uint32_t stateIdx = CopyInStateRows(
                            stateBuf_[curStatePingPong_], StateWorkspaceFloatOffset(workspaceBase, rowOffset), elems);
                        AscendC::LocalTensor<float> stateFp32 = stateBuf_[stateIdx];
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[stateIdx]);
                        CopyOutFp32Rows(dhGm_, stateFp32, dhBase + rowOffset * V_, elems);
                        if constexpr (USE_GK == 0) {
                            const int64_t lastRow = chunkInfo.chunkLen - 1;
                            const int64_t lastLane = lastRow - (lastRow / BRCB_GROUP_ROWS) * BRCB_GROUP_ROWS;
                            const uint8_t repeatStride = static_cast<uint8_t>(V_ * sizeof(float) / 32);
                            for (int64_t col = 0; col < V_; col += VECTOR_REPEAT_FLOAT_ELEMS) {
                                const uint64_t cur = static_cast<uint64_t>(
                                    V_ - col > VECTOR_REPEAT_FLOAT_ELEMS ? VECTOR_REPEAT_FLOAT_ELEMS : V_ - col);
                                AscendC::Mul(stateFp32[col], stateFp32[col],
                                             gBrcb[lastLane * BRCB_ROW_FLOAT_ELEMS], cur,
                                             static_cast<uint8_t>(curRows),
                                             {1, 1, 0, repeatStride, repeatStride, 0});
                            }
                        } else {
                            AscendC::Brcb(gBrcb, gateFactor[rowOffset],
                                          static_cast<uint8_t>(CeilDiv(curRows, BRCB_GROUP_ROWS)), {1, 8});
                            AscendC::PipeBarrier<PIPE_V>();
                            const uint8_t repeatStride = static_cast<uint8_t>(V_ * sizeof(float) / 32);
                            for (int64_t col = 0; col < V_; col += VECTOR_REPEAT_FLOAT_ELEMS) {
                                const uint64_t cur = static_cast<uint64_t>(
                                    V_ - col > VECTOR_REPEAT_FLOAT_ELEMS ? VECTOR_REPEAT_FLOAT_ELEMS : V_ - col);
                                AscendC::Mul(stateFp32[col], stateFp32[col], gBrcb, cur,
                                             static_cast<uint8_t>(curRows),
                                             {1, 1, 0, repeatStride, repeatStride, 1});
                            }
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        CopyOutStateRows(stateIdx, stateFp32, StateWorkspaceFloatOffset(workspaceBase, rowOffset),
                                         elems);
                    }

                    // dh 已全部写 GM（上面 state 行循环的 CopyOutFp32Rows 完成），
                    // GEMM0 唯一跨核输入就绪——先于 qg 生成发射 dhReady，让 cube 的
                    // GEMM0 与本 AIV 的 qg 生成重叠。PIPE_MTE3 与 dh 的 MTE3 写同
                    // pipe 保序。
                    // chunk 链浅时禁用拆分（每 head 多一次跨核往返不划算），
                    // cube 侧 GEMM0 前退回原 vecToCube 单次 wait。
                    if (seqInfo.chunkCnt >= SYNC_SPLIT_MIN_CHUNKS) {
                        Catlass::Arch::CrossCoreFlag dhReadyFlag{DH_READY_FLAG};
                        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(dhReadyFlag);
                    }

                    for (int64_t rowOffset = 0; rowOffset < chunkInfo.chunkLen; rowOffset += vecRow_) {
                        const int64_t curRows = Min(vecRow_, chunkInfo.chunkLen - rowOffset);
                        const int64_t token = chunkInfo.tokenStart + rowOffset;
                        const uint32_t qIdx = CopyInRows<DT>(
                            qGm_, qInputBuf_[curQInputPingPong_],
                            (tiling_->layout == GDN::DhuLayout::BSND)
                                ? ((chunkInfo.bIdx * T_ + token) * HK_ + hq) * K_
                                : ((chunkInfo.bIdx * HK_ + hq) * T_ + token) * K_,
                            static_cast<uint32_t>(curRows * K_),
                            (tiling_->layout == GDN::DhuLayout::BSND)
                                ? HK_ * K_ : K_);
                        AscendC::LocalTensor<float> qFp32 = qFp32Buf_.template Get<float>();
                        CastInputRows(qFp32, qInputBuf_[qIdx], static_cast<uint32_t>(curRows * K_), qIdx);
                        AscendC::PipeBarrier<PIPE_V>();
                        if constexpr (USE_GK == 0) {
                            AscendC::Brcb(gBrcb, gateFactor[rowOffset],
                                          static_cast<uint8_t>(CeilDiv(curRows, BRCB_GROUP_ROWS)), {1, 8});
                            AscendC::PipeBarrier<PIPE_V>();
                            const uint8_t repeatStride = static_cast<uint8_t>(K_ * sizeof(float) / 32);
                            for (int64_t col = 0; col < K_; col += VECTOR_REPEAT_FLOAT_ELEMS) {
                                const uint64_t cur = static_cast<uint64_t>(
                                    K_ - col > VECTOR_REPEAT_FLOAT_ELEMS ? VECTOR_REPEAT_FLOAT_ELEMS : K_ - col);
                                AscendC::Mul(qFp32[col], qFp32[col], gBrcb, cur,
                                             static_cast<uint8_t>(curRows),
                                             {1, 1, 0, repeatStride, repeatStride, 1});
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        CopyOutFp32Rows(workspaceGm_, qFp32, workspaceBase + qgWorkspaceOffset_ + rowOffset * K_,
                                        static_cast<uint32_t>(curRows * K_));
                    }
                    if constexpr (USE_GK == 0) {
                        const int64_t lastRow = chunkInfo.chunkLen - 1;
                        const int64_t lastRowBase = (lastRow / BRCB_GROUP_ROWS) * BRCB_GROUP_ROWS;
                        const int64_t lastLane = lastRow - lastRowBase;
                        AscendC::LocalTensor<float> gateRaw =
                            gRawAllFp32_.template Get<float>()[headOffset * gateElems_];
                        AscendC::LocalTensor<float> dvGateFactor =
                            dvGateFactorAllFp32_.template Get<float>()[headOffset * gateElems_];
                        AscendC::Brcb(gBrcb, gateRaw[lastRowBase], 1, {1, 8});
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(dvGateFactor, gateRaw, -1.0f,
                                      static_cast<uint32_t>(chunkInfo.chunkLen));
                        AscendC::PipeBarrier<PIPE_V>();
                        for (int64_t offset = 0; offset < chunkInfo.chunkLen;
                             offset += VECTOR_REPEAT_FLOAT_ELEMS) {
                            const uint64_t cur = static_cast<uint64_t>(
                                chunkInfo.chunkLen - offset > VECTOR_REPEAT_FLOAT_ELEMS ?
                                    VECTOR_REPEAT_FLOAT_ELEMS :
                                    chunkInfo.chunkLen - offset);
                            AscendC::Add(dvGateFactor[offset], dvGateFactor[offset],
                                         gBrcb[lastLane * BRCB_ROW_FLOAT_ELEMS], cur, 1, {1, 1, 0, 8, 8, 1});
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        if (tiling_->useExp2 != 0) {
                            AscendC::Muls(dvGateFactor, dvGateFactor, LN2,
                                          static_cast<uint32_t>(chunkInfo.chunkLen));
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        AscendC::Exp(dvGateFactor, dvGateFactor,
                                     static_cast<uint32_t>(chunkInfo.chunkLen));
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecToCubeFlag_);
                }

                for (int64_t headOffset = 0; headOffset < headCnt; ++headOffset) {
                    const int64_t workspaceSlot = windowStartSlot + headOffset;
                    Catlass::Arch::CrossCoreWaitFlag(cubeToVecFlag_);
                    if (headOffset % subBlockNum_ != subBlockIdx_) {
                        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecToCubeFlag_);
                        continue;
                    }
                    const int64_t hv = hvBase + headOffset;
                    const int64_t workspaceBase = WorkspaceBase(coreIdx, workspaceSlot);
                    AscendC::LocalTensor<float> gBrcb = gBrcbBuf_.template Get<float>();
                    for (int64_t rowOffset = 0; rowOffset < chunkInfo.chunkLen; rowOffset += vecRow_) {
                        const int64_t curRows = Min(vecRow_, chunkInfo.chunkLen - rowOffset);
                        const int64_t token = chunkInfo.tokenStart + rowOffset;
                        AscendC::LocalTensor<float> outFp32 = outFp32Buf_.template Get<float>();
                        const bool fp32DvState = USE_GK == 0 && std::is_same<DT, bfloat16_t>::value && chunkSize_ == 64;
                        const uint32_t elements = static_cast<uint32_t>(curRows * V_);
                        uint32_t stateIdx = 0;
                        if (fp32DvState) {
                            const int64_t base = (workspaceBase + dvStateWorkspaceOffset_) * sizeof(DT) / sizeof(float);
                            outFp32 = stateBuf_[curStatePingPong_];
                            stateIdx = CopyInStateRows(outFp32, base + rowOffset * V_, elements);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[stateIdx]);
                        } else {
                            const uint32_t dvStateIdx = CopyInRows(
                                workspaceGm_, qInputBuf_[curQInputPingPong_],
                                workspaceBase + dvStateWorkspaceOffset_ + rowOffset * V_,
                                static_cast<uint32_t>(curRows * V_));
                            CastInputRows(outFp32, qInputBuf_[dvStateIdx], static_cast<uint32_t>(curRows * V_),
                                          dvStateIdx);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        if constexpr (USE_GK == 0) {
                            AscendC::LocalTensor<float> dvGateFactor =
                                dvGateFactorAllFp32_.template Get<float>()[headOffset * gateElems_];
                            AscendC::Brcb(gBrcb, dvGateFactor[rowOffset],
                                          static_cast<uint8_t>(CeilDiv(curRows, BRCB_GROUP_ROWS)), {1, 8});
                            AscendC::PipeBarrier<PIPE_V>();
                            const uint8_t repeatStride = static_cast<uint8_t>(V_ * sizeof(float) / 32);
                            for (int64_t col = 0; col < V_; col += VECTOR_REPEAT_FLOAT_ELEMS) {
                                const uint64_t cur = static_cast<uint64_t>(
                                    V_ - col > VECTOR_REPEAT_FLOAT_ELEMS ? VECTOR_REPEAT_FLOAT_ELEMS : V_ - col);
                                AscendC::Mul(outFp32[col], outFp32[col], gBrcb, cur,
                                             static_cast<uint8_t>(curRows),
                                             {1, 1, 0, repeatStride, repeatStride, 1});
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        const uint32_t dvIdx = CopyInRows(dvGm_, qInputBuf_[curQInputPingPong_],
                                                          Dv2Offset(chunkInfo.bIdx, hv, token),
                                                          static_cast<uint32_t>(curRows * V_));
                        AscendC::LocalTensor<float> dvFp32 = qFp32Buf_.template Get<float>();
                        CastInputRows(dvFp32, qInputBuf_[dvIdx], static_cast<uint32_t>(curRows * V_), dvIdx);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(outFp32, outFp32, dvFp32, static_cast<uint32_t>(curRows * V_));
                        AscendC::PipeBarrier<PIPE_V>();
                        CopyOutFp32Rows(dv2Gm_, outFp32, Dv2Offset(chunkInfo.bIdx, hv, token), elements);
                        if (fp32DvState) {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[stateIdx]);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[stateIdx]);
                        }
                    }
                    Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecToCubeFlag_);
                }

                for (int64_t headOffset = 0; headOffset < headCnt; ++headOffset) {
                    const int64_t workspaceSlot = windowStartSlot + headOffset;
                    Catlass::Arch::CrossCoreWaitFlag(cubeToVecFlag_);
                    if (headOffset % subBlockNum_ != subBlockIdx_) {
                        continue;
                    }
                    const int64_t workspaceBase = WorkspaceBase(coreIdx, workspaceSlot);
                    AscendC::LocalTensor<float> termQFp32 = qFp32Buf_.template Get<float>();
                    AscendC::LocalTensor<float> outFp32 = outFp32Buf_.template Get<float>();

                    for (int64_t rowOffset = 0; rowOffset < K_; rowOffset += vecRow_) {
                        const int64_t curRows = Min(vecRow_, K_ - rowOffset);
                        const uint32_t elems = static_cast<uint32_t>(curRows * V_);
                        const uint32_t termQIdx = CopyInRows(
                            workspaceGm_, qInputBuf_[curQInputPingPong_],
                            workspaceBase + termQWorkspaceOffset_ + rowOffset * V_,
                            elems);
                        const uint32_t termWIdx = CopyInRows(
                            workspaceGm_, qInputBuf_[curQInputPingPong_],
                            workspaceBase + termWWorkspaceOffset_ + rowOffset * V_,
                            elems);
                        CastInputRows(termQFp32, qInputBuf_[termQIdx], elems, termQIdx);
                        CastInputRows(outFp32, qInputBuf_[termWIdx], elems, termWIdx);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(termQFp32, termQFp32, scale_, elems);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Sub(termQFp32, termQFp32, outFp32, elems);
                        AscendC::PipeBarrier<PIPE_V>();
                        const uint32_t stateIdx = CopyInStateRows(
                            stateBuf_[curStatePingPong_], StateWorkspaceFloatOffset(workspaceBase, rowOffset), elems);
                        AscendC::LocalTensor<float> stateFp32 = stateBuf_[stateIdx];
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[stateIdx]);
                        AscendC::Add(stateFp32, stateFp32, termQFp32, elems);
                        AscendC::PipeBarrier<PIPE_V>();
                        CopyOutStateRows(stateIdx, stateFp32, StateWorkspaceFloatOffset(workspaceBase, rowOffset),
                                         elems);
                    }
                }
            }

            if (hasDh0_) {
                for (int64_t headOffset = 0; headOffset < headCnt; ++headOffset) {
                    if (headOffset % subBlockNum_ != subBlockIdx_) {
                        continue;
                    }
                    const int64_t workspaceSlot = windowStartSlot + headOffset;
                    const int64_t workspaceBase = WorkspaceBase(coreIdx, workspaceSlot);
                    const int64_t hv = hvBase + headOffset;
                    const int64_t dh0Base = (seqIdx * HV_ + hv) * K_ * V_;
                    if (!stateVFirst_) {
                        for (int64_t rowOffset = 0; rowOffset < K_; rowOffset += vecRow_) {
                            const int64_t curRows = Min(vecRow_, K_ - rowOffset);
                            const uint32_t elems = static_cast<uint32_t>(curRows * V_);
                            const uint32_t stateIdx = CopyInStateRows(
                                stateBuf_[curStatePingPong_], StateWorkspaceFloatOffset(workspaceBase, rowOffset), elems);
                            AscendC::LocalTensor<float> stateFp32 = stateBuf_[stateIdx];
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[stateIdx]);
                            CopyOutDh0Rows(stateFp32, dh0Base + rowOffset * V_, elems, stateIdx);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[stateIdx]);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[stateIdx]);
                        }
                    } else {
                        CopyOutDh0VFirst(StateWorkspaceFloatOffset(workspaceBase, 0), dh0Base);
                    }
                }
            }

            Catlass::Arch::CrossCoreBarrier<0x1, PIPE_MTE3>();
        }

        ReleaseVectorEvents();
    }

private:
    static constexpr uint32_t BUFFER_COUNT = 2;
    static constexpr int64_t VECTOR_REPEAT_FLOAT_ELEMS = 64;
    static constexpr int64_t BRCB_GROUP_ROWS = 8;
    static constexpr int64_t BRCB_ROW_FLOAT_ELEMS = 8;
    static constexpr float LN2 = 0.69314718055994530942f;

    __aicore__ inline void InitVectorEvents()
    {
        if (hasDht_ && stateVFirst_) {
            dhtMte3ToMte2Event_ = pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        }
        for (uint32_t eventIdx = 0; eventIdx < BUFFER_COUNT; ++eventIdx) {
            qMte2ToVEvent_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
            qVToMte2Event_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
            gateMte2ToVEvent_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
            gateVToMte2Event_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
            vToMte3Event_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>();
            mte3ToVEvent_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>();
            stateMte2ToVEvent_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
            stateVToMte2Event_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
            stateVToMte3Event_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>();
            stateMte3ToMte2Event_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[eventIdx]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(gateVToMte2Event_[eventIdx]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[eventIdx]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[eventIdx]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[eventIdx]);
        }
    }

    __aicore__ inline void ReleaseVectorEvents()
    {
        if (hasDht_ && stateVFirst_) {
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(dhtMte3ToMte2Event_);
        }
        for (uint32_t eventIdx = 0; eventIdx < BUFFER_COUNT; ++eventIdx) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[eventIdx]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(gateVToMte2Event_[eventIdx]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[eventIdx]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[eventIdx]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(gateMte2ToVEvent_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(gateVToMte2Event_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(vToMte3Event_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(stateVToMte3Event_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[eventIdx]);
        }
    }

    template <typename CopyType>
    __aicore__ inline uint32_t CopyInRows(AscendC::GlobalTensor<CopyType> &inputTensor,
                                          AscendC::LocalTensor<CopyType> dstTensor, int64_t inputOffset,
                                          uint32_t elements, int64_t rowStride = 0)
    {
        const uint32_t inputIdx = curQInputPingPong_;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[inputIdx]);
        if (rowStride > K_) {
            const uint32_t rows = elements / static_cast<uint32_t>(K_);
            AscendC::DataCopyExtParams copy{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(K_ * sizeof(CopyType)),
                static_cast<uint32_t>((rowStride - K_) * sizeof(CopyType)), 0, 0};
            AscendC::DataCopyPadExtParams<CopyType> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(dstTensor, inputTensor[inputOffset], copy, pad);
        } else {
            AscendC::DataCopy(dstTensor, inputTensor[inputOffset], elements);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[inputIdx]);
        curQInputPingPong_ ^= 1U;
        return inputIdx;
    }

    __aicore__ inline void CastInputRows(AscendC::LocalTensor<float> dstTensor, AscendC::LocalTensor<DT> srcTensor,
                                         uint32_t elements, uint32_t inputIdx)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[inputIdx]);
        if constexpr (std::is_same_v<DT, float>) {
            AscendC::DataCopy(dstTensor, srcTensor, elements);
        } else {
            AscendC::Cast(dstTensor, srcTensor, AscendC::RoundMode::CAST_NONE, elements);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[inputIdx]);
    }

    template <typename CopyType>
    __aicore__ inline uint32_t CopyInGateRows(AscendC::GlobalTensor<CopyType> &inputTensor,
                                              AscendC::LocalTensor<CopyType> dstTensor, int64_t inputOffset,
                                              uint32_t elements)
    {
        const uint32_t inputIdx = curGateInputPingPong_;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(gateVToMte2Event_[inputIdx]);
        AscendC::DataCopyPad(dstTensor, inputTensor[inputOffset],
                             {1, elements * static_cast<uint32_t>(sizeof(CopyType)), 0, 0, 0},
                             {false, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(gateMte2ToVEvent_[inputIdx]);
        curGateInputPingPong_ ^= 1U;
        return inputIdx;
    }

    template <typename CopyType>
    __aicore__ inline void CastGateInputRows(AscendC::LocalTensor<float> dstTensor,
                                             AscendC::LocalTensor<CopyType> srcTensor, uint32_t elements,
                                             uint32_t inputIdx)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(gateMte2ToVEvent_[inputIdx]);
        if constexpr (std::is_same<CopyType, float>::value) {
            AscendC::Adds(dstTensor, srcTensor, 0.0f, elements);
        } else {
            AscendC::Cast(dstTensor, srcTensor, AscendC::RoundMode::CAST_NONE, elements);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(gateVToMte2Event_[inputIdx]);
    }

    __aicore__ inline void CopyOutFp32Rows(AscendC::GlobalTensor<DT> &outTensor,
                                           AscendC::LocalTensor<float> srcTensor, int64_t outOffset,
                                           uint32_t elements)
    {
        const uint32_t outputIdx = curOutputPingPong_;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx]);
        if constexpr (std::is_same_v<DT, float>) {
            AscendC::DataCopy(outputBuf_[outputIdx], srcTensor, elements);
        } else {
            AscendC::Cast(outputBuf_[outputIdx], srcTensor, AscendC::RoundMode::CAST_RINT, elements);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx]);
        AscendC::DataCopy(outTensor[outOffset], outputBuf_[outputIdx], elements);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx]);
        curOutputPingPong_ ^= 1U;
    }

    __aicore__ inline void CopyEmptySequenceDh0(int64_t seqIdx, int64_t hvBase, int64_t headCnt)
    {
        if (!hasDh0_ || !hasDht_) {
            return;
        }
        // Empty sequences have hT == h0. Copy in the shared public state
        // layout, reusing the existing q input and output buffer events.
        AscendC::LocalTensor<float> scratch = qFp32Buf_.template Get<float>();
        for (int64_t headOffset = 0; headOffset < headCnt; ++headOffset) {
            if (headOffset % subBlockNum_ != subBlockIdx_) {
                continue;
            }
            const int64_t stateBase = (seqIdx * HV_ + hvBase + headOffset) * K_ * V_;
            for (int64_t offset = 0; offset < K_ * V_; offset += vecRow_ * V_) {
                const uint32_t elems = static_cast<uint32_t>(Min(vecRow_ * V_, K_ * V_ - offset));
                if (tiling_->dhtFp32 || tiling_->dh0Fp32) {
                    const uint32_t stateIdx = curStatePingPong_;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[stateIdx]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[stateIdx]);
                    auto state = stateBuf_[stateIdx];
                    LoadDhtRows(state, stateBase, offset / V_, elems / V_, stateIdx);
                    CopyOutDh0Rows(state, stateBase + offset, elems, stateIdx);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[stateIdx]);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[stateIdx]);
                    curStatePingPong_ ^= 1U;
                    continue;
                }
                const uint32_t inputIdx = curQInputPingPong_;
                CopyInRows(dhtGm_, qInputBuf_[inputIdx], stateBase + offset, elems);
                CastInputRows(scratch, qInputBuf_[inputIdx], elems, inputIdx);
                AscendC::PipeBarrier<PIPE_V>();
                CopyOutFp32Rows(dh0Gm_, scratch, stateBase + offset, elems);
            }
        }
    }

    __aicore__ inline void CopyOutDh0Rows(AscendC::LocalTensor<float> state, int64_t offset,
                                          uint32_t elements, uint32_t stateIdx)
    {
        if (tiling_->dh0Fp32) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(stateVToMte3Event_[stateIdx]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(stateVToMte3Event_[stateIdx]);
            AscendC::DataCopy(dh0Fp32Gm_[offset], state, elements);
        } else {
            CopyOutFp32Rows(dh0Gm_, state, offset, elements);
        }
    }

    // The FP32 path reuses the state tile and its existing DMA events.
    __aicore__ inline void LoadDhtRows(AscendC::LocalTensor<float> dstTensor, int64_t stateBase,
                                       int64_t rowOffset, int64_t rowCount, uint32_t stateIdx)
    {
        if (tiling_->dhtFp32) {
            AscendC::DataCopy(dstTensor, dhtFp32Gm_[stateBase + rowOffset * V_],
                              static_cast<uint32_t>(rowCount * V_));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[stateIdx]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[stateIdx]);
            return;
        }
        if (!stateVFirst_) {
            const uint32_t inputIdx = curQInputPingPong_;
            const uint32_t elements = static_cast<uint32_t>(rowCount * V_);
            CopyInRows(dhtGm_, qInputBuf_[inputIdx], stateBase + rowOffset * V_, elements);
            CastInputRows(dstTensor, qInputBuf_[inputIdx], elements, inputIdx);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }

        // Reuse the two output tiles: [V, 16] -> [16, V]. No additional UB is needed.
        // q slot 0 protects scratch reuse after V; MTE3->MTE2 protects the previous task's output DMA.
        constexpr uint32_t SCRATCH_SLOT = 0;
        constexpr int64_t TILE_ROWS = 16;
        for (int64_t tileRow = 0; tileRow < rowCount; tileRow += TILE_ROWS) {
            const int64_t curRows = Min(TILE_ROWS, rowCount - tileRow);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[SCRATCH_SLOT]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(dhtMte3ToMte2Event_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(dhtMte3ToMte2Event_);
            AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(V_), static_cast<uint32_t>(curRows * sizeof(DT)),
                static_cast<uint32_t>((K_ - curRows) * sizeof(DT)), 0, 0};
            AscendC::DataCopyPadExtParams<DT> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(outputBuf_[0], dhtGm_[stateBase + rowOffset + tileRow], copyParams, padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[SCRATCH_SLOT]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[SCRATCH_SLOT]);
            TransposeStateTile(outputBuf_[1], outputBuf_[0], true);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (std::is_same_v<DT, float>) {
                AscendC::DataCopy(dstTensor[tileRow * V_], outputBuf_[1], static_cast<uint32_t>(curRows * V_));
            } else {
                AscendC::Cast(dstTensor[tileRow * V_], outputBuf_[1], AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(curRows * V_));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[SCRATCH_SLOT]);
        }
    }

    __aicore__ inline void TransposeStateTile(AscendC::LocalTensor<DT> dstTensor,
                                              AscendC::LocalTensor<DT> srcTensor,
                                              bool vFirstInput = false) const
    {
        constexpr uint32_t TRANSPOSE_ROWS = 16;
        constexpr uint32_t ELEMS_PER_BLOCK = 16;
        uint64_t dstList[TRANSPOSE_ROWS];
        uint64_t srcList[TRANSPOSE_ROWS];
        const uint64_t dstAddr = reinterpret_cast<uint64_t>(dstTensor.GetPhyAddr());
        const uint64_t srcAddr = reinterpret_cast<uint64_t>(srcTensor.GetPhyAddr());
        const uint16_t repeatTimes = static_cast<uint16_t>(V_ / ELEMS_PER_BLOCK);
        AscendC::TransDataTo5HDParams transposeParams{
            false, false, static_cast<uint8_t>(repeatTimes),
            static_cast<uint16_t>(repeatTimes > 1 ? (vFirstInput ? 1 : TRANSPOSE_ROWS) : 0),
            static_cast<uint16_t>(repeatTimes > 1 ? (vFirstInput ? TRANSPOSE_ROWS : 1) : 0)};
        for (uint32_t row = 0; row < TRANSPOSE_ROWS; ++row) {
            srcList[row] = srcAddr + row * (vFirstInput ? TRANSPOSE_ROWS : V_) * sizeof(uint16_t);
            dstList[row] = dstAddr + row * (vFirstInput ? V_ : TRANSPOSE_ROWS) * sizeof(uint16_t);
        }
        AscendC::TransDataTo5HD<uint16_t>(dstList, srcList, transposeParams);
    }

    __aicore__ inline void CopyOutFp32RowsVFirst(AscendC::GlobalTensor<DT> &outTensor,
                                                  AscendC::LocalTensor<float> srcTensor,
                                                  int64_t outBase, int64_t rowOffset,
                                                  int64_t rowCount)
    {
        constexpr int64_t TRANSPOSE_ROWS = 16;
        constexpr uint32_t SRC_OUTPUT_IDX = 0;
        constexpr uint32_t DST_OUTPUT_IDX = 1;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[SRC_OUTPUT_IDX]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[DST_OUTPUT_IDX]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[SRC_OUTPUT_IDX]);
        for (int64_t tileRow = 0; tileRow < rowCount; tileRow += TRANSPOSE_ROWS) {
            const int64_t curRows = Min(TRANSPOSE_ROWS, rowCount - tileRow);
            const uint32_t elems = static_cast<uint32_t>(curRows * V_);
            if constexpr (std::is_same_v<DT, float>) {
                AscendC::DataCopy(outputBuf_[SRC_OUTPUT_IDX], srcTensor[tileRow * V_], elems);
            } else {
                AscendC::Cast(outputBuf_[SRC_OUTPUT_IDX], srcTensor[tileRow * V_], AscendC::RoundMode::CAST_RINT, elems);
            }
            AscendC::PipeBarrier<PIPE_V>();
            TransposeStateTile(outputBuf_[DST_OUTPUT_IDX], outputBuf_[SRC_OUTPUT_IDX]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[DST_OUTPUT_IDX]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[DST_OUTPUT_IDX]);
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(V_), static_cast<uint32_t>(curRows * sizeof(DT)),
                static_cast<uint32_t>((TRANSPOSE_ROWS - curRows) * sizeof(DT)),
                static_cast<uint32_t>((K_ - curRows) * sizeof(DT)), 0};
            AscendC::DataCopyPad(outTensor[outBase + rowOffset + tileRow],
                                 outputBuf_[DST_OUTPUT_IDX], copyParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[DST_OUTPUT_IDX]);
            if (tileRow + TRANSPOSE_ROWS < rowCount) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[DST_OUTPUT_IDX]);
            }
        }
    }

    __aicore__ inline void CopyOutDh0VFirst(int64_t stateBase, int64_t dh0Base)
    {
        for (int64_t rowOffset = 0; rowOffset < K_; rowOffset += vecRow_) {
            const int64_t curRows = Min(vecRow_, K_ - rowOffset);
            const uint32_t elems = static_cast<uint32_t>(curRows * V_);
            const uint32_t stateIdx = CopyInStateRows(
                stateBuf_[curStatePingPong_], stateBase + rowOffset * V_, elems);
            AscendC::LocalTensor<float> stateFp32 = stateBuf_[stateIdx];
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[stateIdx]);
            CopyOutFp32RowsVFirst(dh0Gm_, stateFp32, dh0Base, rowOffset, curRows);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[stateIdx]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[stateIdx]);
        }
    }

    __aicore__ inline uint32_t CopyInStateRows(AscendC::LocalTensor<float> dstTensor, int64_t inputOffset,
                                               uint32_t elements)
    {
        const uint32_t inputIdx = curStatePingPong_;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[inputIdx]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[inputIdx]);
        AscendC::DataCopy(dstTensor, workspaceStateGm_[inputOffset], elements);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[inputIdx]);
        curStatePingPong_ ^= 1U;
        return inputIdx;
    }

    __aicore__ inline void CopyOutStateRows(uint32_t stateIdx, AscendC::LocalTensor<float> srcTensor,
                                            int64_t outOffset, uint32_t elements)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(stateVToMte3Event_[stateIdx]);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[stateIdx]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(stateVToMte3Event_[stateIdx]);
        AscendC::DataCopy(workspaceStateGm_[outOffset], srcTensor, elements);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[stateIdx]);
    }

    __aicore__ inline int64_t GOffset(int64_t b, int64_t hv, int64_t token) const
    {
        return (b * HV_ + hv) * T_ + token;
    }

    __aicore__ inline int64_t Dv2Offset(int64_t b, int64_t hv, int64_t token) const
    {
        return ((b * HV_ + hv) * T_ + token) * V_;
    }

    __aicore__ inline int64_t DhOffset(int64_t b, int64_t hv, int64_t chunkIdx) const
    {
        return ((b * totalChunkNum_ + chunkIdx) * HV_ + hv) * K_ * V_;
    }

    __aicore__ inline int64_t WorkspaceBase(int64_t coreIdx, int64_t workspaceSlot) const
    {
        return (coreIdx * WORKSPACE_BUFFER_COUNT + workspaceSlot) * workspaceElemsPerSubBlock_;
    }

    __aicore__ inline int64_t StateWorkspaceFloatOffset(int64_t workspaceBase, int64_t rowOffset) const
    {
        return ((workspaceBase + stateWorkspaceOffset_) * static_cast<int64_t>(sizeof(DT))) /
                   static_cast<int64_t>(sizeof(float)) +
               rowOffset * V_;
    }

    AscendC::GlobalTensor<DT> qGm_;
    AscendC::GlobalTensor<GT> gateGm_;
    AscendC::GlobalTensor<DT> dvGm_;
    AscendC::GlobalTensor<DT> dhtGm_;
    AscendC::GlobalTensor<float> dhtFp32Gm_;
    AscendC::GlobalTensor<DT> dhGm_;
    AscendC::GlobalTensor<DT> dh0Gm_;
    AscendC::GlobalTensor<float> dh0Fp32Gm_;
    AscendC::GlobalTensor<DT> dv2Gm_;
    AscendC::GlobalTensor<DT> workspaceGm_;
    AscendC::GlobalTensor<float> workspaceStateGm_;

    AscendC::TPipe *pipe_ = nullptr;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qInputPing_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qInputPong_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gInputPing_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gInputPong_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outputPing_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outputPong_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> statePing_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> statePong_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qFp32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gRawAllFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateFactorAllFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dvGateFactorAllFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gBrcbBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outFp32Buf_;

    AscendC::LocalTensor<DT> qInputBuf_[BUFFER_COUNT];
    AscendC::LocalTensor<GT> gateInputBuf_[BUFFER_COUNT];
    AscendC::LocalTensor<DT> outputBuf_[BUFFER_COUNT];
    AscendC::LocalTensor<float> stateBuf_[BUFFER_COUNT];
    Catlass::Arch::CrossCoreFlag vecToCubeFlag_{VEC_TO_CUBE_FLAG_READY};
    Catlass::Arch::CrossCoreFlag cubeToVecFlag_{CUBE_TO_VEC_FLAG_READY};

    AscendC::TEventID qMte2ToVEvent_[BUFFER_COUNT];
    AscendC::TEventID qVToMte2Event_[BUFFER_COUNT];
    AscendC::TEventID gateMte2ToVEvent_[BUFFER_COUNT];
    AscendC::TEventID gateVToMte2Event_[BUFFER_COUNT];
    AscendC::TEventID vToMte3Event_[BUFFER_COUNT];
    AscendC::TEventID mte3ToVEvent_[BUFFER_COUNT];
    AscendC::TEventID stateMte2ToVEvent_[BUFFER_COUNT];
    AscendC::TEventID stateVToMte2Event_[BUFFER_COUNT];
    AscendC::TEventID stateVToMte3Event_[BUFFER_COUNT];
    AscendC::TEventID stateMte3ToMte2Event_[BUFFER_COUNT];
    AscendC::TEventID dhtMte3ToMte2Event_;
    uint32_t curQInputPingPong_ = 0;
    uint32_t curGateInputPingPong_ = 0;
    uint32_t curOutputPingPong_ = 0;
    uint32_t curStatePingPong_ = 0;

    GM_ADDR cuSeqlens_ = nullptr;
    GM_ADDR chunkIndices_ = nullptr;
    GM_ADDR dh0Addr_ = nullptr;
    SeqInfoCache seqInfoCache_;
    const ChunkGatedDeltaRuleBwdDhuTilingData *tiling_ = nullptr;
    int64_t B_ = 0;
    int64_t HK_ = 0;
    int64_t HV_ = 0;
    int64_t T_ = 0;
    int64_t K_ = 0;
    int64_t V_ = 0;
    int64_t HRatio_ = 0;
    int64_t chunkSize_ = 0;
    int64_t vecRow_ = 8;
    int64_t gateElems_ = 0;
    int64_t totalChunkNum_ = 0;
    int64_t headsPerTask_ = 0;
    int64_t headWindowNum_ = 0;
    int64_t taskNum_ = 0;
    int64_t subBlockNum_ = 1;
    int64_t subBlockIdx_ = 0;
    int64_t isVariable_ = 0;
    float scale_ = 1.0f;
    bool hasDh0_ = false;
    bool hasDht_ = false;
    bool stateVFirst_ = false;
    int64_t dh0ClearCoreNum_ = 0;
    int64_t dh0ClearElemsPerCore_ = 0;
    int64_t dh0ClearTailElems_ = 0;
    int64_t workspaceElemsPerSubBlock_ = 0;
    int64_t qgWorkspaceOffset_ = 0;
    int64_t stateWorkspaceOffset_ = 0;
    int64_t dvStateWorkspaceOffset_ = 0;
    int64_t termQWorkspaceOffset_ = 0;
    int64_t termWWorkspaceOffset_ = 0;
};

} // namespace GDN

#endif // CHUNK_GATED_DELTA_RULE_BWD_DHU_VECTOR_H
