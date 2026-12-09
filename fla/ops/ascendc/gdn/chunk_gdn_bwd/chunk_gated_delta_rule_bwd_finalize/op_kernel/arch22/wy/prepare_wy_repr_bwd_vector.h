// Finalize A2 private implementation; arithmetic/scheduling source: 07d1b942.
// Kept local so --ops=chunk_gated_delta_rule_bwd_finalize builds independently.
/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file prepare_wy_repr_bwd_vector.h
 * \brief Vector side process for fused prepare_wy_repr_bwd A2/A3.
 */

#ifndef PREPARE_WY_REPR_BWD_VECTOR_H
#define PREPARE_WY_REPR_BWD_VECTOR_H

#include "../chunk_gated_delta_rule_bwd_finalize_struct.h"

#include <type_traits>

#include "prepare_wy_repr_bwd_common.h"
#include "../chunk_gated_delta_rule_bwd_finalize_qk_tail.h"
#include "catlass/arch/cross_core_sync.hpp"

using namespace AscendC;

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER = false, bool IS_BSND = false>
class PrepareWyReprBwdVectorProcess {
public:
    __aicore__ inline PrepareWyReprBwdVectorProcess(GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR g, GM_ADDR cuSeqlens,
                                                    GM_ADDR chunkIndices, GM_ADDR dk, GM_ADDR dv, GM_ADDR dbeta,
                                                    GM_ADDR dg, GM_ADDR workspace);
    __aicore__ inline void Init(const GDN::PrepareWyReprBwdTilingData &tiling, AscendC::TPipe *pipe,
                                uint64_t seqNum, int64_t chunkDkBytes = 0, uint32_t chunkDkSlots = 0);
    __aicore__ inline void Process(const GDN::A2FinalizeQkTailArgs &qkTailArgs);

private:
    using QkTailUbLayout = GDN::PrepareWyReprBwdQkTailUbLayout<kType, K_DIM>;

    __aicore__ inline bool CanUseKktFp32Resident(const PrepareWyReprBwdTaskInfo &task,
                                                uint64_t groupSize) const
    {
        if constexpr (CHUNK_SIZE == 64 && V_DIM == 128) {
            return task.curChunkSize == CHUNK_SIZE && groupSize > 1 &&
                   tiling_.kVecRow > 0 && tiling_.kVecRow <= 32 &&
                   tiling_.vVecRow > 0 && tiling_.vVecRow <= 32 &&
                   tiling_.mVecRow > 0 && tiling_.mVecRow <= 32 &&
                   tiling_.kktVecRow > 0 && tiling_.kktVecRow <= 32 &&
                   subBlockNum_ == 2 && subBlockIdx_ < 2;
        }
        return false;
    }

    __aicore__ inline bool CanUseOutputHeadOwnerGeometry(uint64_t groupSize) const
    {
        if constexpr (ENABLE_MHA_OWNER) {
            if constexpr (CHUNK_SIZE == 64 && V_DIM == 128 && std::is_same<kType, bfloat16_t>::value) {
                return tiling_.K == K_DIM &&
                       tiling_.kVecRow == 32 && tiling_.vVecRow == 32 &&
                       tiling_.mVecRow == 32 && tiling_.kktVecRow == 32 &&
                       groupSize == 1 && tiling_.HV > 0 && tiling_.HK > 0 &&
                       static_cast<uint64_t>(tiling_.HV) % groupSize == 0 &&
                       static_cast<uint64_t>(tiling_.HV) / groupSize == static_cast<uint64_t>(tiling_.HK) &&
                       AscendC::GetSubBlockNum() == 2 && AscendC::GetSubBlockIdx() < 2;
            }
            return false;
        } else {
            if constexpr (CHUNK_SIZE == 64 && V_DIM == 128 && std::is_same<kType, bfloat16_t>::value) {
                return tiling_.K == K_DIM &&
                       tiling_.kVecRow == 32 && tiling_.vVecRow == 32 &&
                       tiling_.mVecRow == 32 && tiling_.kktVecRow == 32 &&
                       groupSize >= 2 && groupSize % 2 == 0 && tiling_.HV > 0 && tiling_.HK > 0 &&
                       static_cast<uint64_t>(tiling_.HV) % groupSize == 0 &&
                       static_cast<uint64_t>(tiling_.HV) / groupSize == static_cast<uint64_t>(tiling_.HK) &&
                       AscendC::GetSubBlockNum() == 2 && AscendC::GetSubBlockIdx() < 2;
            }
            return false;
        }
    }

    struct OutputAddressSpan {
        uint64_t begin;
        uint64_t end;
    };

    __aicore__ inline bool MakeOutputAddressSpan(GM_ADDR address, uint64_t bytes,
                                                 OutputAddressSpan &span) const
    {
        if (address == nullptr || bytes == 0) {
            return false;
        }
        const uint64_t begin = reinterpret_cast<uint64_t>(address);
        if (begin > static_cast<uint64_t>(-1) - bytes) {
            return false;
        }
        span = {begin, begin + bytes};
        return true;
    }

    __aicore__ inline bool OutputSpansOverlap(const OutputAddressSpan &left,
                                              const OutputAddressSpan &right) const
    {
        return left.begin < right.end && right.begin < left.end;
    }

    __aicore__ inline bool CanUseOutputFullRows(uint64_t seqNum) const
    {
        if constexpr (CHUNK_SIZE == 64 && V_DIM == 128 && std::is_same<kType, bfloat16_t>::value &&
                      (sizeof(gType) == 2 || sizeof(gType) == 4)) {
            if (tiling_.B <= 0 || tiling_.B > UINT32_MAX || tiling_.T <= 0 || tiling_.T > UINT32_MAX ||
                tiling_.HK <= 0 || tiling_.HK > UINT32_MAX || tiling_.HV <= 0 || tiling_.HV > UINT32_MAX ||
                tiling_.chunkNum <= 0 || tiling_.chunkNum > UINT32_MAX) {
                return false;
            }
            if (!CanUseOutputHeadOwnerGeometry(PrepareWyReprBwdGetGroupSize(tiling_))) {
                return false;
            }
            // This is only fast-path admission; the original path accepts wider products.
            const uint64_t tokens = static_cast<uint64_t>(static_cast<uint32_t>(tiling_.B)) *
                static_cast<uint32_t>(tiling_.T);
            if (tokens > UINT32_MAX) {
                return false;
            }
            const uint64_t keyElements = static_cast<uint64_t>(static_cast<uint32_t>(tokens)) *
                static_cast<uint32_t>(tiling_.HK);
            const uint64_t valueElements = static_cast<uint64_t>(static_cast<uint32_t>(tokens)) *
                static_cast<uint32_t>(tiling_.HV);
            if (keyElements > (static_cast<uint64_t>(-1) >> 8) ||
                valueElements > (static_cast<uint64_t>(-1) >> 8)) {
                return false;
            }
            const uint64_t keyBytes = keyElements << 8; // K128, BF16.
            const uint64_t valueBytes = valueElements << 8; // V128, BF16.
            constexpr uint32_t scalarByteShift = sizeof(gType) == 4 ? 2U : 1U;
            const uint64_t scalarBytes = valueElements << scalarByteShift;
            const uint32_t blockNum = static_cast<uint32_t>(AscendC::GetBlockNum());
            if (tiling_.workspaceCoreSize <= 0 || tiling_.workspaceCoreSize > UINT32_MAX || blockNum == 0 ||
                static_cast<uint64_t>(AscendC::GetBlockNum()) != blockNum) {
                return false;
            }
            const uint64_t stageBytes = static_cast<uint64_t>(blockNum) *
                static_cast<uint32_t>(tiling_.workspaceCoreSize);
            const uint64_t dkBytes = chunkDkBytes_ != 0 ? chunkDkBytes_ : keyBytes;
            OutputAddressSpan outputs[4];
            OutputAddressSpan inputs[7];
            if (!MakeOutputAddressSpan(dk_, dkBytes, outputs[0]) ||
                !MakeOutputAddressSpan(dv_, valueBytes, outputs[1]) ||
                !MakeOutputAddressSpan(dbeta_, scalarBytes, outputs[2]) ||
                !MakeOutputAddressSpan(dg_, scalarBytes, outputs[3]) ||
                !MakeOutputAddressSpan(k_, keyBytes, inputs[0]) ||
                !MakeOutputAddressSpan(v_, valueBytes, inputs[1]) ||
                !MakeOutputAddressSpan(beta_, scalarBytes, inputs[2]) ||
                !MakeOutputAddressSpan(g_, scalarBytes, inputs[3]) ||
                !MakeOutputAddressSpan(workspace_, stageBytes, inputs[4])) {
                return false;
            }
            uint32_t inputCount = 5;
            if (tiling_.isVariable == 0) {
                if (cuSeqlens_ != nullptr || chunkIndices_ != nullptr) {
                    return false;
                }
            } else if (tiling_.isVariable == 1) {
                if (seqNum == 0 || seqNum > UINT32_MAX) {
                    return false;
                }
                const uint64_t cuBytes = (static_cast<uint64_t>(static_cast<uint32_t>(seqNum)) + 1U) << 3;
                const uint64_t indicesBytes = static_cast<uint64_t>(static_cast<uint32_t>(tiling_.chunkNum)) << 4;
                if (!MakeOutputAddressSpan(cuSeqlens_, cuBytes, inputs[5]) ||
                    !MakeOutputAddressSpan(chunkIndices_, indicesBytes, inputs[6])) {
                    return false;
                }
                inputCount = 7;
            } else {
                return false;
            }
            for (uint32_t out = 0; out < 4; ++out) {
                for (uint32_t other = out + 1; other < 4; ++other) {
                    if (OutputSpansOverlap(outputs[out], outputs[other])) {
                        return false;
                    }
                }
                for (uint32_t input = 0; input < inputCount; ++input) {
                    if (OutputSpansOverlap(outputs[out], inputs[input])) {
                        return false;
                    }
                }
            }
            return true;
        }
        return false;
    }

    __aicore__ inline bool CanUseOutputHeadOwner(const PrepareWyReprBwdTaskInfo &task,
                                              uint64_t groupSize) const
    {
        return useOutputFullRows_ && task.curChunkSize == CHUNK_SIZE &&
               CanUseOutputHeadOwnerGeometry(groupSize);
    }

    template <typename copyType>
    __aicore__ inline uint32_t CopyInRows(AscendC::GlobalTensor<copyType> &inputTensor,
                                          AscendC::LocalTensor<copyType> dstTensor, uint64_t inputOffset,
                                          uint32_t elements);
    __aicore__ inline uint32_t CopyPublicRowsIn(AscendC::GlobalTensor<kType> &inputTensor,
                                                AscendC::LocalTensor<kType> dstTensor, uint64_t base,
                                                uint64_t head, uint64_t heads, uint64_t dim, uint32_t rows);
    template <typename copyType>
    __aicore__ inline uint32_t CopyInBetaGRows(AscendC::GlobalTensor<copyType> &inputTensor,
                                               AscendC::LocalTensor<copyType> dstTensor, uint64_t inputOffset,
                                               uint32_t elements);
    __aicore__ inline void CastInputRows(AscendC::LocalTensor<float32_t> dstTensor,
                                         AscendC::LocalTensor<kType> srcTensor, uint32_t elements, uint32_t inputIdx);
    template <typename copyType>
    __aicore__ inline void CastBetaGInputRows(AscendC::LocalTensor<float32_t> dstTensor,
                                              AscendC::LocalTensor<copyType> srcTensor, uint32_t elements,
                                              uint32_t betaGInputIdx);
    __aicore__ inline void InitVectorEvents();
    __aicore__ inline void ReleaseVectorEvents();
    __aicore__ inline void SetBetaGResidentTensors(uint32_t slot);
    __aicore__ inline void SetVecToCube();
    __aicore__ inline void WaitCubeToVec();
    __aicore__ inline void CastOutputRows(AscendC::LocalTensor<float32_t> srcTensor, uint32_t elements);
    __aicore__ inline void CopyOutRows(AscendC::GlobalTensor<kType> &outTensor,
                                       AscendC::LocalTensor<kType> srcTensor, uint64_t outOffset, uint32_t elements);
    __aicore__ inline void CopyPublicRowsOut(AscendC::GlobalTensor<kType> &outTensor,
                                             AscendC::LocalTensor<kType> srcTensor, uint64_t base,
                                             uint64_t head, uint64_t heads, uint64_t dim, uint32_t rows);
    __aicore__ inline void CopyOutBetaGRows(AscendC::GlobalTensor<gType> &outTensor,
                                            AscendC::LocalTensor<float32_t> srcTensor, uint64_t outOffset,
                                            uint32_t elements);
    __aicore__ inline void ProcessVectorTask(const PrepareWyReprBwdTaskInfo &task, uint64_t hv, uint64_t hk,
                                             GM_ADDR slotBase);
    __aicore__ inline void ProcessDa4Task(const PrepareWyReprBwdTaskInfo &task, GM_ADDR slotBase);
    __aicore__ inline void ProcessDTask(const PrepareWyReprBwdTaskInfo &task, uint64_t hv, GM_ADDR slotBase);
    template <bool HEAD_OWNER = false>
    __aicore__ inline void ProcessOutputTask(const PrepareWyReprBwdTaskInfo &task, uint64_t hv, uint64_t hk,
                                             uint64_t groupSize, GM_ADDR slotBase);

    __aicore__ inline void ProcessChunkQkTail(const PrepareWyReprBwdTaskInfo &task, uint32_t coreIdx, uint32_t slot,
                                             const GDN::A2FinalizeQkTailArgs &args);

private:
    GDN::PrepareWyReprBwdTilingData tiling_{};
    bool useOutputFullRows_ = false;
    uint64_t chunkDkBytes_ = 0;
    uint32_t chunkDkSlots_ = 0;
    uint32_t curChunkDkSlot_ = 0;
    uint32_t curSlot_ = 0;
    uint32_t curInputPingPong_ = 0;
    uint32_t curBetaGInputPingPong_ = 0;
    uint32_t curOutputPingPong_ = 0;
    Arch::CrossCoreFlag vecToCubeFlag_{PREPARE_WY_REPR_BWD_VEC_TO_CUBE_FLAG_READY};
    Arch::CrossCoreFlag cubeToVecFlag_{PREPARE_WY_REPR_BWD_CUBE_TO_VEC_FLAG_READY};

    GM_ADDR k_ = nullptr;
    GM_ADDR v_ = nullptr;
    GM_ADDR beta_ = nullptr;
    GM_ADDR g_ = nullptr;
    GM_ADDR cuSeqlens_ = nullptr;
    GM_ADDR chunkIndices_ = nullptr;
    GM_ADDR dk_ = nullptr;
    GM_ADDR dv_ = nullptr;
    GM_ADDR dbeta_ = nullptr;
    GM_ADDR dg_ = nullptr;
    GM_ADDR workspace_ = nullptr;
    AscendC::TPipe *pipe_ = nullptr;

    AscendC::GlobalTensor<kType> kTensor_;
    AscendC::GlobalTensor<kType> vTensor_;
    AscendC::GlobalTensor<kType> dkTensor_;
    AscendC::GlobalTensor<kType> dvTensor_;
    AscendC::GlobalTensor<gType> betaTensor_;
    AscendC::GlobalTensor<gType> gTensor_;
    AscendC::GlobalTensor<gType> dbetaTensor_;
    AscendC::GlobalTensor<gType> dgTensor_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> inputPing_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inputPong_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaGInputPing_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaGInputPong_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outputPing_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outputPong_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaleFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> brcbFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> calcFp32A_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> calcFp32B_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> calcFp32C_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kktFp32Cache_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gRawAllFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gExpAllFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaAllFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dbetaAccFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dgAccFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lowerTriMask_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> upperTriMask_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> zeroFp32_;

    AscendC::LocalTensor<kType> outputBuf_[PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT];
    AscendC::LocalTensor<kType> matrixInputBuf_[PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT];
    AscendC::LocalTensor<gType> betaGInputBuf_[PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT];
    AscendC::LocalTensor<gType> betaGOutputBuf_[PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT];
    AscendC::LocalTensor<float32_t> betaFp32Tensor_;
    AscendC::LocalTensor<float32_t> gFp32Tensor_;
    AscendC::LocalTensor<float32_t> scaleFp32Tensor_;
    AscendC::LocalTensor<float32_t> brcbFp32Tensor_;
    AscendC::LocalTensor<float32_t> calcFp32ATensor_;
    AscendC::LocalTensor<float32_t> calcFp32BTensor_;
    AscendC::LocalTensor<float32_t> calcFp32CTensor_;
    AscendC::LocalTensor<float32_t> kktFp32CacheTensor_;
    AscendC::LocalTensor<float32_t> gRawAllFp32Tensor_;
    AscendC::LocalTensor<float32_t> gExpAllFp32Tensor_;
    AscendC::LocalTensor<float32_t> betaAllFp32Tensor_;
    AscendC::LocalTensor<float32_t> dbetaAccFp32Tensor_;
    AscendC::LocalTensor<float32_t> dgAccFp32Tensor_;
    AscendC::LocalTensor<uint8_t> lowerTriMaskTensor_;
    AscendC::LocalTensor<uint8_t> upperTriMaskTensor_;
    AscendC::LocalTensor<float32_t> zeroFp32Tensor_;

    AscendC::GlobalTensor<kType> gmKbg_;
    AscendC::GlobalTensor<kType> gmVb_;
    AscendC::GlobalTensor<kType> gmKbeta_;
    AscendC::GlobalTensor<kType> gmDkbg_;
    AscendC::GlobalTensor<kType> gmDvb_;
    AscendC::GlobalTensor<kType> gmKKT_;
    AscendC::GlobalTensor<kType> gmDA1_;
    AscendC::GlobalTensor<kType> gmDA2_;
    AscendC::GlobalTensor<kType> gmDA4_;
    AscendC::GlobalTensor<kType> gmDA6T_;
    AscendC::GlobalTensor<kType> gmD_;
    AscendC::GlobalTensor<kType> gmDkb_;
    AscendC::GlobalTensor<kType> gmDK_;

    event_t mte2ToVEvent_[PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT]{};
    event_t vToMte2Event_[PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT]{};
    event_t betaGMte2ToVEvent_[PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT]{};
    event_t betaGVToMte2Event_[PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT]{};
    event_t vToMte3Event_[PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT]{};
    event_t mte3ToVEvent_[PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT]{};
    uint32_t subBlockNum_ = 1;
    uint32_t subBlockIdx_ = 0;
    uint64_t keyBase_ = 0;
    uint64_t valueBase_ = 0;
    uint32_t curRow_ = 0;
    uint32_t rowTaskIdx_ = 0;
    uint32_t localRowTask_ = 0;
    uint32_t rowOffset_ = 0;
    uint32_t colOffset_ = 0;
    uint32_t inputIdx_ = 0;
    uint32_t inputIdxA_ = 0;
    uint32_t inputIdxB_ = 0;
    uint32_t inputIdxC_ = 0;
    uint32_t inputIdxD_ = 0;
    uint32_t betaGInputIdx_ = 0;
    uint32_t betaGInputIdxA_ = 0;
    uint32_t betaGInputIdxB_ = 0;
    uint32_t outputIdx_ = 0;
    uint32_t eventIdx_ = 0;
    uint8_t repeatStride_ = 0;
    uint32_t nextKktSlot_ = 0;
    uint32_t cachedKktSlot_ = 0;
    uint64_t cachedKktHk_ = static_cast<uint64_t>(-1);
    uint64_t cachedKktFp32Hk_ = static_cast<uint64_t>(-1);
    uint32_t kktSlotForSlot_[BUFFER_COUNT_4] = {0, 0, 0, 0};
};

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::PrepareWyReprBwdVectorProcess(
    GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR g, GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR dk, GM_ADDR dv,
    GM_ADDR dbeta, GM_ADDR dg, GM_ADDR workspace)
    : k_(k), v_(v), beta_(beta), g_(g), cuSeqlens_(cuSeqlens), chunkIndices_(chunkIndices), dk_(dk), dv_(dv),
      dbeta_(dbeta), dg_(dg), workspace_(workspace)
{
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void
PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::Init(const GDN::PrepareWyReprBwdTilingData &tiling,
                                                                     AscendC::TPipe *pipe, uint64_t seqNum, int64_t chunkDkBytes,
                                                                     uint32_t chunkDkSlots)
{
    tiling_ = tiling;
    chunkDkBytes_ = static_cast<uint64_t>(chunkDkBytes);
    chunkDkSlots_ = chunkDkSlots;
    pipe_ = pipe;
    kTensor_.SetGlobalBuffer((__gm__ kType *)k_);
    vTensor_.SetGlobalBuffer((__gm__ kType *)v_);
    dkTensor_.SetGlobalBuffer((__gm__ kType *)dk_);
    dvTensor_.SetGlobalBuffer((__gm__ kType *)dv_);
    betaTensor_.SetGlobalBuffer((__gm__ gType *)beta_);
    gTensor_.SetGlobalBuffer((__gm__ gType *)g_);
    dbetaTensor_.SetGlobalBuffer((__gm__ gType *)dbeta_);
    dgTensor_.SetGlobalBuffer((__gm__ gType *)dg_);

    useOutputFullRows_ = CanUseOutputFullRows(seqNum);
    uint32_t maxRow = static_cast<uint32_t>(tiling_.kVecRow > tiling_.vVecRow ? tiling_.kVecRow : tiling_.vVecRow);
    maxRow = maxRow > static_cast<uint32_t>(tiling_.mVecRow) ? maxRow : static_cast<uint32_t>(tiling_.mVecRow);
    maxRow = maxRow > static_cast<uint32_t>(tiling_.kktVecRow) ? maxRow : static_cast<uint32_t>(tiling_.kktVecRow);
    maxRow = useOutputFullRows_ && maxRow < CHUNK_SIZE ? CHUNK_SIZE : maxRow;
    pipe_->InitBuffer(inputPing_, QkTailUbLayout::INPUT_BUFFER_BYTES_16K);
    pipe_->InitBuffer(inputPong_, QkTailUbLayout::INPUT_BUFFER_BYTES_16K);
    pipe_->InitBuffer(betaGInputPing_, Align32(CHUNK_SIZE * sizeof(float32_t)));
    pipe_->InitBuffer(betaGInputPong_, Align32(CHUNK_SIZE * sizeof(float32_t)));
    pipe_->InitBuffer(outputPing_, UB_BYTES_16K);
    pipe_->InitBuffer(outputPong_, UB_BYTES_16K);
    pipe_->InitBuffer(betaFp32_, Align32(CHUNK_SIZE * sizeof(float32_t)));
    pipe_->InitBuffer(gFp32_, Align32(maxRow * sizeof(float32_t)));
    pipe_->InitBuffer(scaleFp32_, Align32(maxRow * sizeof(float32_t)));
    pipe_->InitBuffer(brcbFp32_, Align32(maxRow * PRONE_BLOCK_BYTES_32));
    pipe_->InitBuffer(calcFp32A_, QkTailUbLayout::CALC_BUFFER_BYTES_32K);
    pipe_->InitBuffer(calcFp32B_, QkTailUbLayout::CALC_BUFFER_BYTES_32K);
    pipe_->InitBuffer(calcFp32C_, QkTailUbLayout::CALC_BUFFER_BYTES_32K);
    if constexpr (CHUNK_SIZE == 64 && V_DIM == 128 && std::is_same<kType, bfloat16_t>::value) {
        if (useOutputFullRows_) {
            pipe_->InitBuffer(kktFp32Cache_, CHUNK_SIZE * CHUNK_SIZE * sizeof(float32_t));
        }
    }
    pipe_->InitBuffer(gRawAllFp32_,
                      BUFFER_COUNT_2 *
                          Align32(CHUNK_SIZE * sizeof(float32_t)));
    pipe_->InitBuffer(gExpAllFp32_,
                      BUFFER_COUNT_2 *
                          Align32(CHUNK_SIZE * sizeof(float32_t)));
    pipe_->InitBuffer(betaAllFp32_,
                      BUFFER_COUNT_2 *
                          Align32(CHUNK_SIZE * sizeof(float32_t)));
    pipe_->InitBuffer(dbetaAccFp32_, Align32(CHUNK_SIZE * sizeof(float32_t)));
    pipe_->InitBuffer(dgAccFp32_, Align32(CHUNK_SIZE * sizeof(float32_t)));
    pipe_->InitBuffer(lowerTriMask_, CHUNK_SIZE * CHUNK_SIZE / PREPARE_WY_REPR_BWD_MASK_BITS_PER_BYTE);
    pipe_->InitBuffer(upperTriMask_, CHUNK_SIZE * CHUNK_SIZE / PREPARE_WY_REPR_BWD_MASK_BITS_PER_BYTE);
    pipe_->InitBuffer(zeroFp32_, PRONE_BLOCK_BYTES_32);

    matrixInputBuf_[0] = inputPing_.Get<kType>();
    matrixInputBuf_[1] = inputPong_.Get<kType>();
    betaGInputBuf_[0] = betaGInputPing_.Get<gType>();
    betaGInputBuf_[1] = betaGInputPong_.Get<gType>();
    outputBuf_[0] = outputPing_.Get<kType>();
    outputBuf_[1] = outputPong_.Get<kType>();
    betaGOutputBuf_[0] = outputPing_.Get<gType>();
    betaGOutputBuf_[1] = outputPong_.Get<gType>();
    betaFp32Tensor_ = betaFp32_.Get<float32_t>();
    gFp32Tensor_ = gFp32_.Get<float32_t>();
    scaleFp32Tensor_ = scaleFp32_.Get<float32_t>();
    brcbFp32Tensor_ = brcbFp32_.Get<float32_t>();
    calcFp32ATensor_ = calcFp32A_.Get<float32_t>();
    calcFp32BTensor_ = calcFp32B_.Get<float32_t>();
    calcFp32CTensor_ = calcFp32C_.Get<float32_t>();
    if constexpr (CHUNK_SIZE == 64) {
        kktFp32CacheTensor_ = calcFp32CTensor_[CHUNK_SIZE * CHUNK_SIZE];
        if constexpr (V_DIM == 128 && std::is_same<kType, bfloat16_t>::value) {
            if (useOutputFullRows_) {
                kktFp32CacheTensor_ = kktFp32Cache_.Get<float32_t>();
            }
        }
    }
    dbetaAccFp32Tensor_ = dbetaAccFp32_.Get<float32_t>();
    dgAccFp32Tensor_ = dgAccFp32_.Get<float32_t>();
    lowerTriMaskTensor_ = lowerTriMask_.Get<uint8_t>();
    upperTriMaskTensor_ = upperTriMask_.Get<uint8_t>();
    zeroFp32Tensor_ = zeroFp32_.Get<float32_t>();
    uint32_t maskBlocksPerRow = CHUNK_SIZE / PREPARE_WY_REPR_BWD_MASK_BITS_PER_BYTE;
    for (uint32_t row = 0; row < CHUNK_SIZE; ++row) {
        for (uint32_t block = 0; block < maskBlocksPerRow; ++block) {
            uint32_t colStart = block * PREPARE_WY_REPR_BWD_MASK_BITS_PER_BYTE;
            uint8_t lowerMaskVal = 0;
            uint8_t upperMaskVal = 0;
            for (uint32_t bit = 0; bit < PREPARE_WY_REPR_BWD_MASK_BITS_PER_BYTE; ++bit) {
                uint32_t col = colStart + bit;
                if (col >= row) {
                    lowerMaskVal |= static_cast<uint8_t>(1U << bit);
                }
                if (col <= row) {
                    upperMaskVal |= static_cast<uint8_t>(1U << bit);
                }
            }
            lowerTriMaskTensor_.SetValue(row * maskBlocksPerRow + block, lowerMaskVal);
            upperTriMaskTensor_.SetValue(row * maskBlocksPerRow + block, upperMaskVal);
        }
    }
    Duplicate(zeroFp32Tensor_, 0.0f, PRONE_BLOCK_BYTES_32 / sizeof(float32_t));
    PipeBarrier<PIPE_V>();
    InitVectorEvents();
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::InitVectorEvents()
{
    for (eventIdx_ = 0; eventIdx_ < PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT; ++eventIdx_) {
        mte2ToVEvent_[eventIdx_] = static_cast<event_t>(pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>());
        vToMte2Event_[eventIdx_] = static_cast<event_t>(pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>());
        betaGMte2ToVEvent_[eventIdx_] = static_cast<event_t>(pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>());
        betaGVToMte2Event_[eventIdx_] = static_cast<event_t>(pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>());
        vToMte3Event_[eventIdx_] = static_cast<event_t>(pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>());
        mte3ToVEvent_[eventIdx_] = static_cast<event_t>(pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>());
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event_[eventIdx_]);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(betaGVToMte2Event_[eventIdx_]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[eventIdx_]);
    }
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::ReleaseVectorEvents()
{
    for (eventIdx_ = 0; eventIdx_ < PREPARE_WY_REPR_BWD_UB_PING_PONG_COUNT; ++eventIdx_) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event_[eventIdx_]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(betaGVToMte2Event_[eventIdx_]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[eventIdx_]);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(mte2ToVEvent_[eventIdx_]);
        pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(vToMte2Event_[eventIdx_]);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(betaGMte2ToVEvent_[eventIdx_]);
        pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(betaGVToMte2Event_[eventIdx_]);
        pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(vToMte3Event_[eventIdx_]);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[eventIdx_]);
    }
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
template <typename copyType>
__aicore__ inline uint32_t
PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::CopyInRows(AscendC::GlobalTensor<copyType> &inputTensor,
                                                                           AscendC::LocalTensor<copyType> dstTensor,
                                                                           uint64_t inputOffset, uint32_t elements)
{
    inputIdx_ = curInputPingPong_;
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event_[inputIdx_]);
    DataCopy(dstTensor, inputTensor[inputOffset], elements);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(mte2ToVEvent_[inputIdx_]);
    curInputPingPong_ ^= 1U;
    return inputIdx_;
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline uint32_t
PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::CopyPublicRowsIn(
    AscendC::GlobalTensor<kType> &inputTensor, AscendC::LocalTensor<kType> dstTensor,
    uint64_t base, uint64_t head, uint64_t heads, uint64_t dim, uint32_t rows)
{
    inputIdx_ = curInputPingPong_;
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event_[inputIdx_]);
    if constexpr (!IS_BSND) {
        DataCopy(dstTensor, inputTensor[(head * tiling_.T + base) * dim], rows * dim);
    } else {
        const uint64_t headTokens = heads * tiling_.T;
        const uint64_t batch = (cuSeqlens_ == nullptr) ? base / headTokens : 0;
        const uint64_t token = (cuSeqlens_ == nullptr) ? base % headTokens : base;
        const uint64_t offset = ((batch * tiling_.T + token) * heads + head) * dim;
        DataCopyExtParams cp{static_cast<uint16_t>(rows), static_cast<uint32_t>(dim * sizeof(kType)),
                             static_cast<uint32_t>((heads - 1) * dim * sizeof(kType)), 0, 0};
        DataCopyPadExtParams<kType> pad{false, 0, 0, 0};
        DataCopyPad(dstTensor, inputTensor[offset], cp, pad);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(mte2ToVEvent_[inputIdx_]);
    curInputPingPong_ ^= 1U;
    return inputIdx_;
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::CastInputRows(
    AscendC::LocalTensor<float32_t> dstTensor, AscendC::LocalTensor<kType> srcTensor, uint32_t elements,
    uint32_t inputIdx)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2ToVEvent_[inputIdx]);
    Cast(dstTensor, srcTensor, RoundMode::CAST_NONE, elements);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event_[inputIdx]);
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
template <typename copyType>
__aicore__ inline uint32_t PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::CopyInBetaGRows(
    AscendC::GlobalTensor<copyType> &inputTensor, AscendC::LocalTensor<copyType> dstTensor, uint64_t inputOffset,
    uint32_t elements)
{
    betaGInputIdx_ = curBetaGInputPingPong_;
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(betaGVToMte2Event_[betaGInputIdx_]);
    DataCopyPad(dstTensor, inputTensor[inputOffset],
                {1, elements * static_cast<uint32_t>(sizeof(copyType)), 0, 0, 0}, {false, 0, 0, 0});
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(betaGMte2ToVEvent_[betaGInputIdx_]);
    curBetaGInputPingPong_ ^= 1U;
    return betaGInputIdx_;
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
template <typename copyType>
__aicore__ inline void
PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::CastBetaGInputRows(
    AscendC::LocalTensor<float32_t> dstTensor, AscendC::LocalTensor<copyType> srcTensor, uint32_t elements,
    uint32_t betaGInputIdx)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(betaGMte2ToVEvent_[betaGInputIdx]);
    if constexpr (std::is_same<copyType, float32_t>::value) {
        Adds(dstTensor, srcTensor, 0.0f, elements);
    } else {
        Cast(dstTensor, srcTensor, RoundMode::CAST_NONE, elements);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(betaGVToMte2Event_[betaGInputIdx]);
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void
PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::SetBetaGResidentTensors(uint32_t slot)
{
    uint32_t residentOffset = slot * CHUNK_SIZE;
    betaAllFp32Tensor_ = betaAllFp32_.Get<float32_t>()[residentOffset];
    gRawAllFp32Tensor_ = gRawAllFp32_.Get<float32_t>()[residentOffset];
    gExpAllFp32Tensor_ = gExpAllFp32_.Get<float32_t>()[residentOffset];
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::SetVecToCube()
{
    Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecToCubeFlag_);
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::WaitCubeToVec()
{
    Arch::CrossCoreWaitFlag(cubeToVecFlag_);
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void
PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::CastOutputRows(
    AscendC::LocalTensor<float32_t> srcTensor, uint32_t elements)
{
    outputIdx_ = curOutputPingPong_;
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx_]);
    Cast(outputBuf_[outputIdx_], srcTensor, RoundMode::CAST_RINT, elements);
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void
PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::CopyOutRows(AscendC::GlobalTensor<kType> &outTensor,
                                                                            AscendC::LocalTensor<kType> srcTensor,
                                                                            uint64_t outOffset, uint32_t elements)
{
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx_]);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx_]);
    DataCopy(outTensor[outOffset], srcTensor, elements);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx_]);
    curOutputPingPong_ ^= 1U;
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void
PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::CopyPublicRowsOut(
    AscendC::GlobalTensor<kType> &outTensor, AscendC::LocalTensor<kType> srcTensor,
    uint64_t base, uint64_t head, uint64_t heads, uint64_t dim, uint32_t rows)
{
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx_]);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx_]);
    if constexpr (!IS_BSND) {
        DataCopy(outTensor[(head * tiling_.T + base) * dim], srcTensor, rows * dim);
    } else {
        const uint64_t headTokens = heads * tiling_.T;
        const uint64_t batch = (cuSeqlens_ == nullptr) ? base / headTokens : 0;
        const uint64_t token = (cuSeqlens_ == nullptr) ? base % headTokens : base;
        const uint64_t offset = ((batch * tiling_.T + token) * heads + head) * dim;
        DataCopyExtParams cp{static_cast<uint16_t>(rows), static_cast<uint32_t>(dim * sizeof(kType)),
                             0, static_cast<uint32_t>((heads - 1) * dim * sizeof(kType)), 0};
        DataCopyPad(outTensor[offset], srcTensor, cp);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx_]);
    curOutputPingPong_ ^= 1U;
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::CopyOutBetaGRows(
    AscendC::GlobalTensor<gType> &outTensor, AscendC::LocalTensor<float32_t> srcTensor, uint64_t outOffset,
    uint32_t elements)
{
    outputIdx_ = curOutputPingPong_;
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx_]);
    if constexpr (std::is_same<gType, float32_t>::value) {
        Adds(betaGOutputBuf_[outputIdx_], srcTensor, 0.0f, elements);
    } else {
        Cast(betaGOutputBuf_[outputIdx_], srcTensor, RoundMode::CAST_RINT, elements);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx_]);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx_]);
    DataCopyPad(outTensor[outOffset], betaGOutputBuf_[outputIdx_],
                {1, elements * static_cast<uint32_t>(sizeof(gType)), 0, 0, 0});
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx_]);
    curOutputPingPong_ ^= 1U;
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::ProcessVectorTask(
    const PrepareWyReprBwdTaskInfo &task, uint64_t hv, uint64_t hk, GM_ADDR slotBase)
{
    SetBetaGResidentTensors(curSlot_ & 1U);

    gmKbg_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.kbgOffset));
    gmVb_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.vbOffset));
    gmKbeta_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.kbetaOffset));

    subBlockNum_ = AscendC::GetSubBlockNum();
    subBlockIdx_ = AscendC::GetSubBlockIdx();
    keyBase_ = hk * tiling_.T + task.keyBos;
    valueBase_ = hv * tiling_.T + task.valueBos;

    betaGInputIdxA_ =
        CopyInBetaGRows<gType>(betaTensor_, betaGInputBuf_[curBetaGInputPingPong_], valueBase_,
                               task.curChunkSize);
    betaGInputIdxB_ =
        CopyInBetaGRows<gType>(gTensor_, betaGInputBuf_[curBetaGInputPingPong_], valueBase_, task.curChunkSize);
    CastBetaGInputRows<gType>(betaAllFp32Tensor_, betaGInputBuf_[betaGInputIdxA_], task.curChunkSize,
                              betaGInputIdxA_);
    CastBetaGInputRows<gType>(gRawAllFp32Tensor_, betaGInputBuf_[betaGInputIdxB_], task.curChunkSize,
                              betaGInputIdxB_);
    PipeBarrier<PIPE_V>();
    Exp(gExpAllFp32Tensor_, gRawAllFp32Tensor_, task.curChunkSize);
    PipeBarrier<PIPE_V>();

    rowTaskIdx_ = 0;

    for (rowOffset_ = subBlockIdx_ * static_cast<uint32_t>(tiling_.kVecRow);
         rowOffset_ < task.curChunkSize;
         rowOffset_ += subBlockNum_ * static_cast<uint32_t>(tiling_.kVecRow)) {
        curRow_ = rowOffset_ + static_cast<uint32_t>(tiling_.kVecRow) > task.curChunkSize ?
                      task.curChunkSize - rowOffset_ :
                      static_cast<uint32_t>(tiling_.kVecRow);

        if constexpr (!IS_BSND) {
            inputIdx_ = CopyInRows<kType>(kTensor_, matrixInputBuf_[curInputPingPong_],
                                         (keyBase_ + rowOffset_) * K_DIM, curRow_ * K_DIM);
        } else {
            inputIdx_ = CopyPublicRowsIn(kTensor_, matrixInputBuf_[curInputPingPong_],
                                         task.keyBos + rowOffset_, hk, tiling_.HK, K_DIM, curRow_);
        }
        CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdx_], curRow_ * K_DIM, inputIdx_);
        PipeBarrier<PIPE_V>();
        Mul(scaleFp32Tensor_, betaAllFp32Tensor_[rowOffset_], gExpAllFp32Tensor_[rowOffset_], curRow_);
        PipeBarrier<PIPE_V>();
        Brcb(brcbFp32Tensor_, scaleFp32Tensor_, static_cast<uint8_t>(PrepareWyReprBwdCeilDiv(curRow_, 8)), {1, 8});
        PipeBarrier<PIPE_V>();
        repeatStride_ = K_DIM * sizeof(float32_t) / PRONE_BLOCK_BYTES_32;
        for (colOffset_ = 0; colOffset_ < K_DIM; colOffset_ += PREPARE_WY_REPR_BWD_FP32_PER_REPEAT) {
            Mul(calcFp32BTensor_[colOffset_], calcFp32ATensor_[colOffset_], brcbFp32Tensor_,
                PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, {1, 1, 0, repeatStride_, repeatStride_, 1});
        }
        PipeBarrier<PIPE_V>();
        CastOutputRows(calcFp32BTensor_, curRow_ * K_DIM);
        CopyOutRows(gmKbg_, outputBuf_[outputIdx_], rowOffset_ * K_DIM, curRow_ * K_DIM);

        Brcb(brcbFp32Tensor_, betaAllFp32Tensor_[rowOffset_],
             static_cast<uint8_t>(PrepareWyReprBwdCeilDiv(curRow_, 8)), {1, 8});
        PipeBarrier<PIPE_V>();
        repeatStride_ = K_DIM * sizeof(float32_t) / PRONE_BLOCK_BYTES_32;
        for (colOffset_ = 0; colOffset_ < K_DIM; colOffset_ += PREPARE_WY_REPR_BWD_FP32_PER_REPEAT) {
            Mul(calcFp32BTensor_[colOffset_], calcFp32ATensor_[colOffset_], brcbFp32Tensor_,
                PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, {1, 1, 0, repeatStride_, repeatStride_, 1});
        }
        PipeBarrier<PIPE_V>();
        CastOutputRows(calcFp32BTensor_, curRow_ * K_DIM);
        CopyOutRows(gmKbeta_, outputBuf_[outputIdx_], rowOffset_ * K_DIM, curRow_ * K_DIM);
    }

    rowTaskIdx_ = 0;
    for (rowOffset_ = subBlockIdx_ * static_cast<uint32_t>(tiling_.vVecRow);
         rowOffset_ < task.curChunkSize;
         rowOffset_ += subBlockNum_ * static_cast<uint32_t>(tiling_.vVecRow)) {
        curRow_ = rowOffset_ + static_cast<uint32_t>(tiling_.vVecRow) > task.curChunkSize ?
                      task.curChunkSize - rowOffset_ :
                      static_cast<uint32_t>(tiling_.vVecRow);

        if constexpr (!IS_BSND) {
            inputIdx_ = CopyInRows<kType>(vTensor_, matrixInputBuf_[curInputPingPong_],
                                         (valueBase_ + rowOffset_) * V_DIM, curRow_ * V_DIM);
        } else {
            inputIdx_ = CopyPublicRowsIn(vTensor_, matrixInputBuf_[curInputPingPong_],
                                         task.valueBos + rowOffset_, hv, tiling_.HV, V_DIM, curRow_);
        }
        CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdx_], curRow_ * V_DIM, inputIdx_);
        PipeBarrier<PIPE_V>();
        Brcb(brcbFp32Tensor_, betaAllFp32Tensor_[rowOffset_],
             static_cast<uint8_t>(PrepareWyReprBwdCeilDiv(curRow_, 8)), {1, 8});
        PipeBarrier<PIPE_V>();
        repeatStride_ = V_DIM * sizeof(float32_t) / PRONE_BLOCK_BYTES_32;
        for (colOffset_ = 0; colOffset_ < V_DIM; colOffset_ += PREPARE_WY_REPR_BWD_FP32_PER_REPEAT) {
            Mul(calcFp32BTensor_[colOffset_], calcFp32ATensor_[colOffset_], brcbFp32Tensor_,
                PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, {1, 1, 0, repeatStride_, repeatStride_, 1});
        }
        PipeBarrier<PIPE_V>();
        CastOutputRows(calcFp32BTensor_, curRow_ * V_DIM);
        CopyOutRows(gmVb_, outputBuf_[outputIdx_], rowOffset_ * V_DIM, curRow_ * V_DIM);
    }

    SetVecToCube();
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::ProcessDa4Task(
    const PrepareWyReprBwdTaskInfo &task, GM_ADDR slotBase)
{
    gmDA1_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.da1Offset));
    gmDA2_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.da2Offset));
    gmDA4_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.da4Offset));

    subBlockNum_ = AscendC::GetSubBlockNum();
    subBlockIdx_ = AscendC::GetSubBlockIdx();
    rowTaskIdx_ = 0;
    WaitCubeToVec();
    for (rowOffset_ = subBlockIdx_ * static_cast<uint32_t>(tiling_.mVecRow);
         rowOffset_ < task.curChunkSize;
         rowOffset_ += subBlockNum_ * static_cast<uint32_t>(tiling_.mVecRow)) {
        curRow_ = rowOffset_ + static_cast<uint32_t>(tiling_.mVecRow) > task.curChunkSize ?
                      task.curChunkSize - rowOffset_ :
                      static_cast<uint32_t>(tiling_.mVecRow);

        inputIdxA_ = CopyInRows<kType>(gmDA1_, matrixInputBuf_[curInputPingPong_],
                                              rowOffset_ * CHUNK_SIZE, curRow_ * CHUNK_SIZE);
        inputIdxB_ = CopyInRows<kType>(gmDA2_, matrixInputBuf_[curInputPingPong_],
                                              rowOffset_ * CHUNK_SIZE, curRow_ * CHUNK_SIZE);
        CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdxA_], curRow_ * CHUNK_SIZE, inputIdxA_);
        CastInputRows(calcFp32BTensor_, matrixInputBuf_[inputIdxB_], curRow_ * CHUNK_SIZE, inputIdxB_);
        PipeBarrier<PIPE_V>();
        Add(calcFp32BTensor_, calcFp32ATensor_, calcFp32BTensor_, curRow_ * CHUNK_SIZE);
        PipeBarrier<PIPE_V>();
        AscendC::BinaryRepeatParams repeatParams = {1, 0, 1, 8, 0, 8};
        Select(calcFp32BTensor_,
               lowerTriMaskTensor_[rowOffset_ * CHUNK_SIZE / PREPARE_WY_REPR_BWD_MASK_BITS_PER_BYTE],
               zeroFp32Tensor_, calcFp32BTensor_, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
               PREPARE_WY_REPR_BWD_FP32_PER_REPEAT,
               curRow_ * CHUNK_SIZE / PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, repeatParams);
        PipeBarrier<PIPE_V>();
        CastOutputRows(calcFp32BTensor_, curRow_ * CHUNK_SIZE);
        CopyOutRows(gmDA4_, outputBuf_[outputIdx_], rowOffset_ * CHUNK_SIZE, curRow_ * CHUNK_SIZE);
    }

    SetVecToCube();
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::ProcessDTask(
    const PrepareWyReprBwdTaskInfo &task, uint64_t hv, GM_ADDR slotBase)
{
    SetBetaGResidentTensors(curSlot_ & 1U);

    gmDA6T_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.da6Offset));
    gmD_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.dOffset));
    valueBase_ = hv * tiling_.T + task.valueBos;

    subBlockNum_ = AscendC::GetSubBlockNum();
    subBlockIdx_ = AscendC::GetSubBlockIdx();
    rowTaskIdx_ = 0;
    WaitCubeToVec();
    for (rowOffset_ = subBlockIdx_ * static_cast<uint32_t>(tiling_.mVecRow);
         rowOffset_ < task.curChunkSize;
         rowOffset_ += subBlockNum_ * static_cast<uint32_t>(tiling_.mVecRow)) {
        curRow_ = rowOffset_ + static_cast<uint32_t>(tiling_.mVecRow) > task.curChunkSize ?
                      task.curChunkSize - rowOffset_ :
                      static_cast<uint32_t>(tiling_.mVecRow);

        inputIdx_ = CopyInRows<kType>(gmDA6T_, matrixInputBuf_[curInputPingPong_],
                                             rowOffset_ * CHUNK_SIZE, curRow_ * CHUNK_SIZE);
        CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdx_], curRow_ * CHUNK_SIZE, inputIdx_);
        PipeBarrier<PIPE_V>();

        repeatStride_ = CHUNK_SIZE * sizeof(float32_t) / PRONE_BLOCK_BYTES_32;
        for (colOffset_ = 0; colOffset_ < CHUNK_SIZE; colOffset_ += PREPARE_WY_REPR_BWD_FP32_PER_REPEAT) {
            Copy(calcFp32BTensor_[colOffset_], gRawAllFp32Tensor_[colOffset_], PREPARE_WY_REPR_BWD_FP32_PER_REPEAT,
                 curRow_, {1, 1, repeatStride_, 0});
        }
        PipeBarrier<PIPE_V>();
        Brcb(brcbFp32Tensor_, gRawAllFp32Tensor_[rowOffset_],
             static_cast<uint8_t>(PrepareWyReprBwdCeilDiv(curRow_, 8)), {1, 8});
        PipeBarrier<PIPE_V>();

        for (colOffset_ = 0; colOffset_ < CHUNK_SIZE; colOffset_ += PREPARE_WY_REPR_BWD_FP32_PER_REPEAT) {
            Sub(calcFp32BTensor_[colOffset_], calcFp32BTensor_[colOffset_], brcbFp32Tensor_,
                PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, {1, 1, 0, repeatStride_, repeatStride_, 1});
        }
        PipeBarrier<PIPE_V>();
        // Preserve positive causal differences; use the same invalid-region
        // mask as the result below to suppress unused exponents before Exp.
        AscendC::BinaryRepeatParams exponentMaskParams = {1, 0, 1, 8, 0, 8};
        Select(calcFp32BTensor_,
               upperTriMaskTensor_[rowOffset_ * CHUNK_SIZE / PREPARE_WY_REPR_BWD_MASK_BITS_PER_BYTE],
               zeroFp32Tensor_, calcFp32BTensor_, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
               PREPARE_WY_REPR_BWD_FP32_PER_REPEAT,
               curRow_ * CHUNK_SIZE / PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, exponentMaskParams);
        PipeBarrier<PIPE_V>();
        Exp(calcFp32BTensor_, calcFp32BTensor_, curRow_ * CHUNK_SIZE);
        PipeBarrier<PIPE_V>();
        Muls(calcFp32ATensor_, calcFp32ATensor_, -1.0f, curRow_ * CHUNK_SIZE);
        PipeBarrier<PIPE_V>();
        Mul(calcFp32BTensor_, calcFp32ATensor_, calcFp32BTensor_, curRow_ * CHUNK_SIZE);
        PipeBarrier<PIPE_V>();
        AscendC::BinaryRepeatParams repeatParams = {1, 0, 1, 8, 0, 8};
        Select(calcFp32BTensor_,
               upperTriMaskTensor_[rowOffset_ * CHUNK_SIZE / PREPARE_WY_REPR_BWD_MASK_BITS_PER_BYTE],
               zeroFp32Tensor_, calcFp32BTensor_, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
               PREPARE_WY_REPR_BWD_FP32_PER_REPEAT,
               curRow_ * CHUNK_SIZE / PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, repeatParams);
        PipeBarrier<PIPE_V>();
        CastOutputRows(calcFp32BTensor_, curRow_ * CHUNK_SIZE);
        CopyOutRows(gmD_, outputBuf_[outputIdx_], rowOffset_ * CHUNK_SIZE, curRow_ * CHUNK_SIZE);
    }

    SetVecToCube();
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
template <bool HEAD_OWNER>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::ProcessOutputTask(
    const PrepareWyReprBwdTaskInfo &task, uint64_t hv, uint64_t hk, uint64_t groupSize, GM_ADDR slotBase)
{
    SetBetaGResidentTensors(curSlot_ & 1U);

    gmDkbg_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.dkbgOffset));
    gmDvb_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.dvbOffset));
    gmD_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.dOffset));
    gmDkb_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.dkbOffset));
    gmDK_.SetGlobalBuffer((__gm__ kType *)(slotBase + tiling_.dkOffset));
    GM_ADDR kktBase = PrepareWyReprBwdGetKktBase(workspace_, AscendC::GetBlockIdx() / AscendC::GetSubBlockNum(),
                                                 kktSlotForSlot_[curSlot_], tiling_);
    gmKKT_.SetGlobalBuffer((__gm__ kType *)kktBase);

    keyBase_ = hk * tiling_.T + task.keyBos;
    const uint64_t dkBase = chunkDkBytes_ != 0 ?
        ((static_cast<uint64_t>(AscendC::GetBlockIdx() / AscendC::GetSubBlockNum()) * chunkDkSlots_ +
          curChunkDkSlot_) * tiling_.HK + hk) * CHUNK_SIZE :
        keyBase_;
    valueBase_ = hv * tiling_.T + task.valueBos;
    bool isFirstValueHeadInGroup = (hv % groupSize) == 0;
    uint32_t rowOwned = static_cast<uint32_t>(tiling_.kVecRow < tiling_.vVecRow ? tiling_.kVecRow : tiling_.vVecRow);
    rowOwned =
        rowOwned < static_cast<uint32_t>(tiling_.kktVecRow) ? rowOwned : static_cast<uint32_t>(tiling_.kktVecRow);
    rowOwned = HEAD_OWNER ? CHUNK_SIZE : rowOwned;
    uint32_t wholeReduceKCnt =
        static_cast<uint32_t>(PrepareWyReprBwdCeilDiv(K_DIM, PREPARE_WY_REPR_BWD_FP32_PER_REPEAT));
    uint32_t wholeReduceVCnt =
        static_cast<uint32_t>(PrepareWyReprBwdCeilDiv(V_DIM, PREPARE_WY_REPR_BWD_FP32_PER_REPEAT));
    uint32_t wholeReduceChunkCnt =
        static_cast<uint32_t>(PrepareWyReprBwdCeilDiv(task.curChunkSize, PREPARE_WY_REPR_BWD_FP32_PER_REPEAT));
    constexpr uint32_t fp32PerBlock = PRONE_BLOCK_BYTES_32 / sizeof(float32_t);

    subBlockNum_ = AscendC::GetSubBlockNum();
    subBlockIdx_ = AscendC::GetSubBlockIdx();
    // Keep the physical sub-block identity for every other Stage.
    const uint32_t outputFirstRow = HEAD_OWNER ? 0 : subBlockIdx_ * rowOwned;
    const uint32_t outputRowStep = rowOwned * (HEAD_OWNER ? 1U : subBlockNum_);

    WaitCubeToVec();
    bool waitedDK = false;
    for (rowOffset_ = outputFirstRow; rowOffset_ < task.curChunkSize; rowOffset_ += outputRowStep) {
        curRow_ = rowOffset_ + rowOwned > task.curChunkSize ? task.curChunkSize - rowOffset_ : rowOwned;
        repeatStride_ = K_DIM * sizeof(float32_t) / PRONE_BLOCK_BYTES_32;

        if constexpr (!IS_BSND) {
            inputIdxA_ = CopyInRows<kType>(kTensor_, matrixInputBuf_[curInputPingPong_],
                                          (keyBase_ + rowOffset_) * K_DIM, curRow_ * K_DIM);
        } else {
            inputIdxA_ = CopyPublicRowsIn(kTensor_, matrixInputBuf_[curInputPingPong_],
                                          task.keyBos + rowOffset_, hk, tiling_.HK, K_DIM, curRow_);
        }
        inputIdxB_ =
            CopyInRows<kType>(gmDkb_, matrixInputBuf_[curInputPingPong_], rowOffset_ * K_DIM, curRow_ * K_DIM);
        CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdxA_], curRow_ * K_DIM, inputIdxA_);
        CastInputRows(calcFp32BTensor_, matrixInputBuf_[inputIdxB_], curRow_ * K_DIM, inputIdxB_);
        PipeBarrier<PIPE_V>();
        Mul(calcFp32CTensor_, calcFp32BTensor_, calcFp32ATensor_, curRow_ * K_DIM);
        PipeBarrier<PIPE_V>();
        if constexpr (CHUNK_SIZE == 64 && V_DIM == 128) {
            // A2 reduces 64 FP32 values per repeat. Batch the two halves of
            // every 128-wide row, then add them in the original order.
            WholeReduceSum(dbetaAccFp32Tensor_[rowOffset_], calcFp32CTensor_,
                           PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, 1, 1, K_DIM / fp32PerBlock);
            WholeReduceSum(scaleFp32Tensor_, calcFp32CTensor_[PREPARE_WY_REPR_BWD_FP32_PER_REPEAT],
                           PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, 1, 1, K_DIM / fp32PerBlock);
            PipeBarrier<PIPE_V>();
            Add(dbetaAccFp32Tensor_[rowOffset_], dbetaAccFp32Tensor_[rowOffset_], scaleFp32Tensor_, curRow_);
        } else {
            for (uint32_t row = 0; row < curRow_; ++row) {
                WholeReduceSum(brcbFp32Tensor_[row * fp32PerBlock], calcFp32CTensor_[row * K_DIM],
                               PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, wholeReduceKCnt, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dbetaAccFp32Tensor_[rowOffset_], brcbFp32Tensor_, wholeReduceKCnt, curRow_, 1, 1, 1);
        }
        PipeBarrier<PIPE_V>();
        inputIdxC_ =
            CopyInRows<kType>(gmDkbg_, matrixInputBuf_[curInputPingPong_], rowOffset_ * K_DIM, curRow_ * K_DIM);
        Brcb(brcbFp32Tensor_, betaAllFp32Tensor_[rowOffset_], static_cast<uint8_t>(PrepareWyReprBwdCeilDiv(curRow_, 8)),
             {1, 8});
        PipeBarrier<PIPE_V>();
        for (colOffset_ = 0; colOffset_ < K_DIM; colOffset_ += PREPARE_WY_REPR_BWD_FP32_PER_REPEAT) {
            Mul(calcFp32BTensor_[colOffset_], calcFp32BTensor_[colOffset_], brcbFp32Tensor_,
                PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, {1, 1, 0, repeatStride_, repeatStride_, 1});
        }
        PipeBarrier<PIPE_V>();

        CastInputRows(calcFp32CTensor_, matrixInputBuf_[inputIdxC_], curRow_ * K_DIM, inputIdxC_);
        PipeBarrier<PIPE_V>();
        Brcb(brcbFp32Tensor_, gExpAllFp32Tensor_[rowOffset_],
             static_cast<uint8_t>(PrepareWyReprBwdCeilDiv(curRow_, 8)),
             {1, 8});
        PipeBarrier<PIPE_V>();
        for (colOffset_ = 0; colOffset_ < K_DIM; colOffset_ += PREPARE_WY_REPR_BWD_FP32_PER_REPEAT) {
            Mul(calcFp32CTensor_[colOffset_], calcFp32CTensor_[colOffset_], brcbFp32Tensor_,
                PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, {1, 1, 0, repeatStride_, repeatStride_, 1});
        }
        PipeBarrier<PIPE_V>();
        Mul(calcFp32ATensor_, calcFp32CTensor_, calcFp32ATensor_, curRow_ * K_DIM);
        PipeBarrier<PIPE_V>();
        if (!waitedDK) {
            WaitCubeToVec();
            waitedDK = true;
        }
        inputIdxC_ =
            CopyInRows<kType>(gmDK_, matrixInputBuf_[curInputPingPong_], rowOffset_ * K_DIM, curRow_ * K_DIM);
        if constexpr (HEAD_OWNER) {
            if (subBlockIdx_ == 1 && rowOffset_ == 0) {
                // Wait before issuing the peer carry read, not after CopyIn.
                Arch::CrossCoreBarrier<0x1, PIPE_MTE3>();
            }
        }
        if (!isFirstValueHeadInGroup) {
            inputIdxD_ = CopyInRows<kType>(dkTensor_, matrixInputBuf_[curInputPingPong_],
                                          (dkBase + rowOffset_) * K_DIM, curRow_ * K_DIM);
        }
        if constexpr (CHUNK_SIZE == 64 && V_DIM == 128) {
            WholeReduceSum(scaleFp32Tensor_, calcFp32ATensor_,
                           PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, 1, 1, K_DIM / fp32PerBlock);
            WholeReduceSum(gFp32Tensor_, calcFp32ATensor_[PREPARE_WY_REPR_BWD_FP32_PER_REPEAT],
                           PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, 1, 1, K_DIM / fp32PerBlock);
            PipeBarrier<PIPE_V>();
            Add(scaleFp32Tensor_, scaleFp32Tensor_, gFp32Tensor_, curRow_);
        } else {
            for (uint32_t row = 0; row < curRow_; ++row) {
                WholeReduceSum(brcbFp32Tensor_[row * fp32PerBlock], calcFp32ATensor_[row * K_DIM],
                               PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, wholeReduceKCnt, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(scaleFp32Tensor_, brcbFp32Tensor_, wholeReduceKCnt, curRow_, 1, 1, 1);
        }
        PipeBarrier<PIPE_V>();
        Add(dbetaAccFp32Tensor_[rowOffset_], dbetaAccFp32Tensor_[rowOffset_], scaleFp32Tensor_, curRow_);
        Mul(dgAccFp32Tensor_[rowOffset_], scaleFp32Tensor_, betaAllFp32Tensor_[rowOffset_], curRow_);
        PipeBarrier<PIPE_V>();

        CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdxC_], curRow_ * K_DIM, inputIdxC_);
        PipeBarrier<PIPE_V>();
        Brcb(brcbFp32Tensor_, betaAllFp32Tensor_[rowOffset_], static_cast<uint8_t>(PrepareWyReprBwdCeilDiv(curRow_, 8)),
             {1, 8});
        PipeBarrier<PIPE_V>();
        for (colOffset_ = 0; colOffset_ < K_DIM; colOffset_ += PREPARE_WY_REPR_BWD_FP32_PER_REPEAT) {
            Mul(calcFp32CTensor_[colOffset_], calcFp32CTensor_[colOffset_], brcbFp32Tensor_,
                PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, {1, 1, 0, repeatStride_, repeatStride_, 1});
        }
        PipeBarrier<PIPE_V>();
        Add(calcFp32ATensor_, calcFp32ATensor_, calcFp32BTensor_, curRow_ * K_DIM);
        PipeBarrier<PIPE_V>();
        Add(calcFp32ATensor_, calcFp32ATensor_, calcFp32CTensor_, curRow_ * K_DIM);
        PipeBarrier<PIPE_V>();
        if (!isFirstValueHeadInGroup) {
            CastInputRows(calcFp32BTensor_, matrixInputBuf_[inputIdxD_], curRow_ * K_DIM, inputIdxD_);
            PipeBarrier<PIPE_V>();
            Add(calcFp32ATensor_, calcFp32ATensor_, calcFp32BTensor_, curRow_ * K_DIM);
            PipeBarrier<PIPE_V>();
        }
        CastOutputRows(calcFp32ATensor_, curRow_ * K_DIM);
        CopyOutRows(dkTensor_, outputBuf_[outputIdx_], (dkBase + rowOffset_) * K_DIM, curRow_ * K_DIM);
    }
    if constexpr (HEAD_OWNER) {
        if (subBlockIdx_ == 0) {
            // Publish the complete DK panel; independent DV/dbeta/dg need no peer wait.
            AscendC::CrossCoreSetFlag<0x1, PIPE_MTE3>(Arch::AIV_INTER_SUBBLOCK_BARRIER);
        }
    }
    if (!waitedDK) {
        // Tail chunks can leave one AIV sub-block without owned rows.
        WaitCubeToVec();
    }

    for (rowOffset_ = outputFirstRow; rowOffset_ < task.curChunkSize; rowOffset_ += outputRowStep) {
        curRow_ = rowOffset_ + rowOwned > task.curChunkSize ? task.curChunkSize - rowOffset_ : rowOwned;
        repeatStride_ = V_DIM * sizeof(float32_t) / PRONE_BLOCK_BYTES_32;

        inputIdxA_ =
            CopyInRows<kType>(gmDvb_, matrixInputBuf_[curInputPingPong_], rowOffset_ * V_DIM, curRow_ * V_DIM);
        if constexpr (!IS_BSND) {
            inputIdxB_ = CopyInRows<kType>(vTensor_, matrixInputBuf_[curInputPingPong_],
                                          (valueBase_ + rowOffset_) * V_DIM, curRow_ * V_DIM);
        } else {
            inputIdxB_ = CopyPublicRowsIn(vTensor_, matrixInputBuf_[curInputPingPong_],
                                          task.valueBos + rowOffset_, hv, tiling_.HV, V_DIM, curRow_);
        }
        CastInputRows(calcFp32BTensor_, matrixInputBuf_[inputIdxA_], curRow_ * V_DIM, inputIdxA_);
        CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdxB_], curRow_ * V_DIM, inputIdxB_);
        PipeBarrier<PIPE_V>();
        Mul(calcFp32ATensor_, calcFp32BTensor_, calcFp32ATensor_, curRow_ * V_DIM);
        PipeBarrier<PIPE_V>();
        if constexpr (CHUNK_SIZE == 64 && V_DIM == 128) {
            WholeReduceSum(scaleFp32Tensor_, calcFp32ATensor_,
                           PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, 1, 1, V_DIM / fp32PerBlock);
            WholeReduceSum(gFp32Tensor_, calcFp32ATensor_[PREPARE_WY_REPR_BWD_FP32_PER_REPEAT],
                           PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, 1, 1, V_DIM / fp32PerBlock);
            PipeBarrier<PIPE_V>();
            Add(scaleFp32Tensor_, scaleFp32Tensor_, gFp32Tensor_, curRow_);
        } else {
            for (uint32_t row = 0; row < curRow_; ++row) {
                WholeReduceSum(brcbFp32Tensor_[row * fp32PerBlock], calcFp32ATensor_[row * V_DIM],
                               PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, wholeReduceVCnt, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(scaleFp32Tensor_, brcbFp32Tensor_, wholeReduceVCnt, curRow_, 1, 1, 1);
        }
        PipeBarrier<PIPE_V>();
        Add(dbetaAccFp32Tensor_[rowOffset_], dbetaAccFp32Tensor_[rowOffset_], scaleFp32Tensor_, curRow_);

        Brcb(brcbFp32Tensor_, betaAllFp32Tensor_[rowOffset_], static_cast<uint8_t>(PrepareWyReprBwdCeilDiv(curRow_, 8)),
             {1, 8});
        PipeBarrier<PIPE_V>();
        for (colOffset_ = 0; colOffset_ < V_DIM; colOffset_ += PREPARE_WY_REPR_BWD_FP32_PER_REPEAT) {
            Mul(calcFp32BTensor_[colOffset_], calcFp32BTensor_[colOffset_], brcbFp32Tensor_,
                PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, {1, 1, 0, repeatStride_, repeatStride_, 1});
        }
        PipeBarrier<PIPE_V>();
        CastOutputRows(calcFp32BTensor_, curRow_ * V_DIM);
        if constexpr (!IS_BSND) {
            CopyOutRows(dvTensor_, outputBuf_[outputIdx_], (valueBase_ + rowOffset_) * V_DIM, curRow_ * V_DIM);
        } else {
            CopyPublicRowsOut(dvTensor_, outputBuf_[outputIdx_], task.valueBos + rowOffset_, hv,
                              tiling_.HV, V_DIM, curRow_);
        }
    }

    if constexpr (CHUNK_SIZE == 64) {
        // Keep the BF16 KKT rounding point: contraction through rounded
        // DK/Dkb panels changes dg accuracy against the frozen reference.
        // Reuse the full 64x64 FP32 D*KKT product from UB for both reductions.
        // calc C is 32 KiB; this panel needs at most 16 KiB.
        const bool useKktFp32Resident = CanUseKktFp32Resident(task, groupSize);
        if (useKktFp32Resident && cachedKktFp32Hk_ != hk) {
            // This UB tag is independent of the GM tag advanced by Stage0.
            inputIdxB_ = CopyInRows<kType>(gmKKT_, matrixInputBuf_[curInputPingPong_],
                                          0, CHUNK_SIZE * CHUNK_SIZE);
            CastInputRows(kktFp32CacheTensor_, matrixInputBuf_[inputIdxB_],
                          CHUNK_SIZE * CHUNK_SIZE, inputIdxB_);
            PipeBarrier<PIPE_V>();
            cachedKktFp32Hk_ = hk;
        }
        if (useKktFp32Resident) {
            // The complete D tile fits the existing input and FP32 scratch slots.
            inputIdxA_ = CopyInRows<kType>(gmD_, matrixInputBuf_[curInputPingPong_],
                                          0, CHUNK_SIZE * CHUNK_SIZE);
            CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdxA_],
                          CHUNK_SIZE * CHUNK_SIZE, inputIdxA_);
            PipeBarrier<PIPE_V>();
            Mul(calcFp32CTensor_, calcFp32ATensor_, kktFp32CacheTensor_,
                CHUNK_SIZE * CHUNK_SIZE);
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t srcOffset = 0; srcOffset < task.curChunkSize; srcOffset += rowOwned) {
                uint32_t srcRows = srcOffset + rowOwned > task.curChunkSize ? task.curChunkSize - srcOffset : rowOwned;
                inputIdxA_ = CopyInRows<kType>(gmD_, matrixInputBuf_[curInputPingPong_],
                                              srcOffset * CHUNK_SIZE, srcRows * CHUNK_SIZE);
                inputIdxB_ = CopyInRows<kType>(gmKKT_, matrixInputBuf_[curInputPingPong_],
                                              srcOffset * CHUNK_SIZE, srcRows * CHUNK_SIZE);
                CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdxA_], srcRows * CHUNK_SIZE, inputIdxA_);
                CastInputRows(calcFp32BTensor_, matrixInputBuf_[inputIdxB_], srcRows * CHUNK_SIZE, inputIdxB_);
                PipeBarrier<PIPE_V>();
                Mul(calcFp32CTensor_[srcOffset * CHUNK_SIZE], calcFp32ATensor_, calcFp32BTensor_,
                    srcRows * CHUNK_SIZE);
                PipeBarrier<PIPE_V>();
            }
        }
        for (rowOffset_ = outputFirstRow; rowOffset_ < task.curChunkSize;
             rowOffset_ += outputRowStep) {
            curRow_ = rowOffset_ + rowOwned > task.curChunkSize ? task.curChunkSize - rowOffset_ : rowOwned;
            repeatStride_ = CHUNK_SIZE * sizeof(float32_t) / PRONE_BLOCK_BYTES_32;
            for (colOffset_ = 0; colOffset_ < task.curChunkSize;
                 colOffset_ += PREPARE_WY_REPR_BWD_FP32_PER_REPEAT) {
                Mul(calcFp32ATensor_[colOffset_],
                    calcFp32CTensor_[rowOffset_ * CHUNK_SIZE + colOffset_], betaAllFp32Tensor_[colOffset_],
                    PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_,
                    {1, 1, 1, repeatStride_, repeatStride_, 0});
            }
            PipeBarrier<PIPE_V>();
            uint32_t remainCnt = task.curChunkSize % PREPARE_WY_REPR_BWD_FP32_PER_REPEAT;
            if (remainCnt > 0) {
                uint64_t mask[2] = {0xffffffffffffffff, 0};
                mask[0] <<= remainCnt;
                for (uint32_t row = 0; row < curRow_; ++row) {
                    Duplicate(calcFp32ATensor_[row * CHUNK_SIZE], 0.0f, mask, 1, 1, 8);
                }
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(scaleFp32Tensor_, calcFp32ATensor_,
                           PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, 1, 1, CHUNK_SIZE / fp32PerBlock);
            PipeBarrier<PIPE_V>();
            Muls(scaleFp32Tensor_, scaleFp32Tensor_, -1.0f, curRow_);
            PipeBarrier<PIPE_V>();
            Add(dgAccFp32Tensor_[rowOffset_], dgAccFp32Tensor_[rowOffset_], scaleFp32Tensor_, curRow_);
            PipeBarrier<PIPE_V>();
        }
        uint32_t remainRow = task.curChunkSize;
        while (remainRow > 1) {
            uint32_t calcCnt = (remainRow / 2) * CHUNK_SIZE;
            remainRow = static_cast<uint32_t>(PrepareWyReprBwdCeilDiv(remainRow, 2));
            Add(calcFp32CTensor_, calcFp32CTensor_, calcFp32CTensor_[remainRow * CHUNK_SIZE], calcCnt);
            PipeBarrier<PIPE_V>();
        }
        for (rowOffset_ = outputFirstRow; rowOffset_ < task.curChunkSize;
             rowOffset_ += outputRowStep) {
            curRow_ = rowOffset_ + rowOwned > task.curChunkSize ? task.curChunkSize - rowOffset_ : rowOwned;
            Mul(scaleFp32Tensor_, calcFp32CTensor_[rowOffset_], betaAllFp32Tensor_[rowOffset_], curRow_);
            PipeBarrier<PIPE_V>();
            Add(dgAccFp32Tensor_[rowOffset_], dgAccFp32Tensor_[rowOffset_], scaleFp32Tensor_, curRow_);
            PipeBarrier<PIPE_V>();
        }
    } else {
    for (rowOffset_ = outputFirstRow; rowOffset_ < task.curChunkSize; rowOffset_ += outputRowStep) {
        curRow_ = rowOffset_ + rowOwned > task.curChunkSize ? task.curChunkSize - rowOffset_ : rowOwned;
        repeatStride_ = CHUNK_SIZE * sizeof(float32_t) / PRONE_BLOCK_BYTES_32;

        inputIdxA_ = CopyInRows<kType>(gmD_, matrixInputBuf_[curInputPingPong_], rowOffset_ * CHUNK_SIZE,
                                              curRow_ * CHUNK_SIZE);
        inputIdxB_ = CopyInRows<kType>(gmKKT_, matrixInputBuf_[curInputPingPong_], rowOffset_ * CHUNK_SIZE,
                                              curRow_ * CHUNK_SIZE);
        CastInputRows(calcFp32BTensor_, matrixInputBuf_[inputIdxA_], curRow_ * CHUNK_SIZE, inputIdxA_);
        CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdxB_], curRow_ * CHUNK_SIZE, inputIdxB_);
        PipeBarrier<PIPE_V>();
        Mul(calcFp32ATensor_, calcFp32BTensor_, calcFp32ATensor_, curRow_ * CHUNK_SIZE);
        PipeBarrier<PIPE_V>();
        for (colOffset_ = 0; colOffset_ < task.curChunkSize; colOffset_ += PREPARE_WY_REPR_BWD_FP32_PER_REPEAT) {
            Mul(calcFp32ATensor_[colOffset_], calcFp32ATensor_[colOffset_], betaAllFp32Tensor_[colOffset_],
                PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, curRow_, {1, 1, 1, repeatStride_, repeatStride_, 0});
        }
        PipeBarrier<PIPE_V>();
        uint32_t remainCnt = task.curChunkSize % PREPARE_WY_REPR_BWD_FP32_PER_REPEAT;
        if (remainCnt > 0) {
            uint32_t duplicateOffset =
                wholeReduceChunkCnt * PREPARE_WY_REPR_BWD_FP32_PER_REPEAT - PREPARE_WY_REPR_BWD_FP32_PER_REPEAT;
            uint64_t mask[2] = {0xffffffffffffffff, 0};
            mask[0] <<= remainCnt;
            for (uint32_t row = 0; row < curRow_; ++row) {
                Duplicate(calcFp32ATensor_[row * CHUNK_SIZE + duplicateOffset], 0.0f, mask, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t row = 0; row < curRow_; ++row) {
            WholeReduceSum(brcbFp32Tensor_[row * fp32PerBlock], calcFp32ATensor_[row * CHUNK_SIZE],
                           PREPARE_WY_REPR_BWD_FP32_PER_REPEAT, wholeReduceChunkCnt, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scaleFp32Tensor_, brcbFp32Tensor_, wholeReduceChunkCnt, curRow_, 1, 1, 1);
        PipeBarrier<PIPE_V>();
        Muls(scaleFp32Tensor_, scaleFp32Tensor_, -1.0f, curRow_);
        PipeBarrier<PIPE_V>();
        Add(dgAccFp32Tensor_[rowOffset_], dgAccFp32Tensor_[rowOffset_], scaleFp32Tensor_, curRow_);
        PipeBarrier<PIPE_V>();

        uint32_t curSrcRow = rowOwned > task.curChunkSize ? task.curChunkSize : rowOwned;
        inputIdxA_ = CopyInRows<kType>(gmD_, matrixInputBuf_[curInputPingPong_], 0, curSrcRow * CHUNK_SIZE);
        inputIdxB_ = CopyInRows<kType>(gmKKT_, matrixInputBuf_[curInputPingPong_], 0, curSrcRow * CHUNK_SIZE);
        CastInputRows(calcFp32BTensor_, matrixInputBuf_[inputIdxA_], curSrcRow * CHUNK_SIZE, inputIdxA_);
        CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdxB_], curSrcRow * CHUNK_SIZE, inputIdxB_);
        PipeBarrier<PIPE_V>();
        Mul(calcFp32ATensor_, calcFp32BTensor_, calcFp32ATensor_, curSrcRow * CHUNK_SIZE);
        PipeBarrier<PIPE_V>();
        uint32_t remainRow = curSrcRow;
        while (remainRow > 1) {
            uint32_t calcCnt = (remainRow / 2) * CHUNK_SIZE;
            remainRow = static_cast<uint32_t>(PrepareWyReprBwdCeilDiv(remainRow, 2));
            uint32_t offset = remainRow * CHUNK_SIZE;
            Add(calcFp32ATensor_, calcFp32ATensor_, calcFp32ATensor_[offset], calcCnt);
            PipeBarrier<PIPE_V>();
        }
        Mul(scaleFp32Tensor_, calcFp32ATensor_[rowOffset_], betaAllFp32Tensor_[rowOffset_], curRow_);
        PipeBarrier<PIPE_V>();

        for (uint32_t srcOffset = rowOwned; srcOffset < task.curChunkSize; srcOffset += rowOwned) {
            uint32_t curSrcRow = srcOffset + rowOwned > task.curChunkSize ? task.curChunkSize - srcOffset : rowOwned;
            inputIdxA_ = CopyInRows<kType>(gmD_, matrixInputBuf_[curInputPingPong_], srcOffset * CHUNK_SIZE,
                                                  curSrcRow * CHUNK_SIZE);
            inputIdxB_ = CopyInRows<kType>(gmKKT_, matrixInputBuf_[curInputPingPong_], srcOffset * CHUNK_SIZE,
                                                  curSrcRow * CHUNK_SIZE);
            CastInputRows(calcFp32BTensor_, matrixInputBuf_[inputIdxA_], curSrcRow * CHUNK_SIZE, inputIdxA_);
            CastInputRows(calcFp32ATensor_, matrixInputBuf_[inputIdxB_], curSrcRow * CHUNK_SIZE, inputIdxB_);
            PipeBarrier<PIPE_V>();
            Mul(calcFp32ATensor_, calcFp32BTensor_, calcFp32ATensor_, curSrcRow * CHUNK_SIZE);
            PipeBarrier<PIPE_V>();
            uint32_t remainRow = curSrcRow;
            while (remainRow > 1) {
                uint32_t calcCnt = (remainRow / 2) * CHUNK_SIZE;
                remainRow = static_cast<uint32_t>(PrepareWyReprBwdCeilDiv(remainRow, 2));
                uint32_t offset = remainRow * CHUNK_SIZE;
                Add(calcFp32ATensor_, calcFp32ATensor_, calcFp32ATensor_[offset], calcCnt);
                PipeBarrier<PIPE_V>();
            }
            Mul(gFp32Tensor_, calcFp32ATensor_[rowOffset_], betaAllFp32Tensor_[rowOffset_], curRow_);
            PipeBarrier<PIPE_V>();
            Add(scaleFp32Tensor_, scaleFp32Tensor_, gFp32Tensor_, curRow_);
            PipeBarrier<PIPE_V>();
        }
        Add(dgAccFp32Tensor_[rowOffset_], dgAccFp32Tensor_[rowOffset_], scaleFp32Tensor_, curRow_);
        PipeBarrier<PIPE_V>();
    }
    }

    for (rowOffset_ = outputFirstRow; rowOffset_ < task.curChunkSize; rowOffset_ += outputRowStep) {
        curRow_ = rowOffset_ + rowOwned > task.curChunkSize ? task.curChunkSize - rowOffset_ : rowOwned;
        CopyOutBetaGRows(dbetaTensor_, dbetaAccFp32Tensor_[rowOffset_], valueBase_ + rowOffset_, curRow_);
        CopyOutBetaGRows(dgTensor_, dgAccFp32Tensor_[rowOffset_], valueBase_ + rowOffset_, curRow_);
    }
    if constexpr (HEAD_OWNER) {
        if (subBlockIdx_ == 0) {
            // Consume this generation before leaving the head/window.
            AscendC::CrossCoreWaitFlag(Arch::AIV_INTER_SUBBLOCK_BARRIER);
        }
    }
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::ProcessChunkQkTail(
    const PrepareWyReprBwdTaskInfo &task, uint32_t coreIdx, uint32_t slot, const GDN::A2FinalizeQkTailArgs &args)
{
    using Layout = QkTailUbLayout;
    GDN::A2FinalizeQkTailViews<kType> views{
        inputPing_.GetWithOffset<kType>(Layout::TILE_ELEMENTS, Layout::Q_INPUT_OFFSET_BYTES),
        inputPing_.GetWithOffset<kType>(Layout::TILE_ELEMENTS, Layout::DQ_INPUT_OFFSET_BYTES),
        calcFp32C_.GetWithOffset<kType>(Layout::TILE_ELEMENTS, Layout::DK_INPUT_OFFSET_BYTES),
        calcFp32C_.GetWithOffset<kType>(Layout::TILE_ELEMENTS, Layout::DK_WY_INPUT_OFFSET_BYTES),
        calcFp32C_.GetWithOffset<kType>(Layout::TILE_ELEMENTS, Layout::K_INPUT_OFFSET_BYTES),
        calcFp32A_.GetWithOffset<float>(Layout::NORM_ELEMENTS, Layout::GRAD_Q_OFFSET_BYTES),
        calcFp32A_.GetWithOffset<float>(Layout::TILE_ELEMENTS, Layout::GRAD_K_OFFSET_BYTES),
        calcFp32B_.GetWithOffset<float>(Layout::NORM_ELEMENTS, Layout::X_OFFSET_BYTES),
        calcFp32C_.GetWithOffset<float>(Layout::NORM_ELEMENTS, Layout::PRODUCT_OFFSET_BYTES),
        inputPong_.GetWithOffset<float>(Layout::NORM_ROWS, Layout::SUM_OFFSET_BYTES),
        inputPong_.GetWithOffset<float>(Layout::REDUCE_ELEMENTS, Layout::REDUCE_WORK_OFFSET_BYTES),
        inputPong_.GetWithOffset<float>(Layout::REDUCE_ELEMENTS, Layout::BROADCAST_OFFSET_BYTES)};
    views.qRstdInput = inputPong_.GetWithOffset<float>(Layout::ROWS_32, Layout::Q_RSTD_OFFSET_BYTES);
    views.kRstdInput = inputPong_.GetWithOffset<float>(Layout::ROWS_32, Layout::K_RSTD_OFFSET_BYTES);
    GDN::A2FinalizeQkTailGm<kType> gm;
    gm.Init(args, dk_);
    for (uint64_t hk = AscendC::GetSubBlockIdx(); hk < static_cast<uint64_t>(tiling_.HK);
         hk += AscendC::GetSubBlockNum()) {
        for (uint32_t row = 0; row < task.curChunkSize; row += Layout::ROWS_32) {
            const uint32_t rows = task.curChunkSize - row < Layout::ROWS_32 ?
                                      task.curChunkSize - row : Layout::ROWS_32;
            const int64_t scalarOffset = static_cast<int64_t>(hk) * tiling_.T + task.keyBos + row;
            const int64_t dkWyOffset = (((static_cast<int64_t>(coreIdx) * chunkDkSlots_ + slot) *
                                        tiling_.HK + hk) * CHUNK_SIZE + row) * K_DIM;
            if (args.useQkL2norm) {
                GDN::A2FinalizeQkTailRows<kType, true, true, true, IS_BSND>(gm, views, scalarOffset, dkWyOffset, rows);
            } else {
                GDN::A2FinalizeQkTailRows<kType, false, false, false, IS_BSND>(gm, views, scalarOffset, dkWyOffset, rows);
            }
        }
    }
}

template <typename kType, typename gType, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool ENABLE_MHA_OWNER, bool IS_BSND>
__aicore__ inline void PrepareWyReprBwdVectorProcess<kType, gType, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND>::Process(const GDN::A2FinalizeQkTailArgs &qkTailArgs)
{
    uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    uint32_t coreNum = AscendC::GetBlockNum();
    uint64_t groupSize = PrepareWyReprBwdGetGroupSize(tiling_);
    uint64_t windowIdx = 0;
    // P3: seq 元数据缓存 + core 级 slot 基址外提（回退逻辑就地展开一次）。
    PrepareWyReprBwdSeqCache seqCache{0, 0, 0, false};
    uint64_t workspaceCoreSize = tiling_.workspaceCoreSize;
    if (workspaceCoreSize == 0) {
        workspaceCoreSize = tiling_.workspaceBufferCount * tiling_.workspaceSlotSize +
                            tiling_.workspaceBufferCount * tiling_.mBytes;
    }
    GM_ADDR coreSlotBase = workspace_ + static_cast<uint64_t>(coreIdx) * workspaceCoreSize;

    for (uint64_t taskIdx = coreIdx, ownedOrdinal = 0; taskIdx < static_cast<uint32_t>(tiling_.chunkNum);
         taskIdx += coreNum, ++ownedOrdinal) {
        curChunkDkSlot_ = chunkDkSlots_ == 2 ? static_cast<uint32_t>(ownedOrdinal & 1U) : 0;
        PrepareWyReprBwdTaskInfo task;
        PrepareWyReprBwdGetTaskInfo(cuSeqlens_, chunkIndices_, tiling_, static_cast<uint32_t>(taskIdx),
                                    task, &seqCache);
        // Invalidate this chunk's tag, but retain the cursor for prior readers.
        cachedKktHk_ = static_cast<uint64_t>(-1);
        cachedKktFp32Hk_ = static_cast<uint64_t>(-1);
        for (uint32_t slot = 0; slot < BUFFER_COUNT_4; ++slot) {
            kktSlotForSlot_[slot] = 0;
        }
        uint64_t hvTotal = static_cast<uint64_t>(tiling_.HV);
        uint32_t headWindow = BUFFER_COUNT_2;
        for (uint64_t hvBase = 0; hvBase < hvTotal; hvBase += headWindow) {
            uint32_t headCnt = hvBase + headWindow <= hvTotal ?
                                   headWindow :
                                   static_cast<uint32_t>(hvTotal - hvBase);
            uint32_t windowStartSlot = static_cast<uint32_t>((windowIdx & 1U) * BUFFER_COUNT_2);
            // P3: 窗口内两 slot 基址预计算，头循环内仅按奇偶选择。
            GM_ADDR windowSlotBaseA = coreSlotBase + windowStartSlot * tiling_.workspaceSlotSize;
            GM_ADDR windowSlotBaseB = windowSlotBaseA + tiling_.workspaceSlotSize;

            // Stage0 fills both workspace slots before later stages consume the first head.
            curSlot_ = windowStartSlot;
            for (uint32_t headIdx = 0; headIdx < headCnt; ++headIdx) {
                uint64_t hv = hvBase + headIdx;
                uint64_t hk = hv / groupSize;
                GM_ADDR slotBase = (curSlot_ & 1U) ? windowSlotBaseB : windowSlotBaseA;
                if (cachedKktHk_ != hk) {
                    cachedKktHk_ = hk;
                    cachedKktSlot_ = nextKktSlot_;
                    nextKktSlot_ = (nextKktSlot_ + 1U) % BUFFER_COUNT_4;
                }
                kktSlotForSlot_[curSlot_] = cachedKktSlot_;
                ProcessVectorTask(task, hv, hk, slotBase);

                curSlot_ ^= 1U;
            }

            curSlot_ = windowStartSlot;
            for (uint32_t headIdx = 0; headIdx < headCnt; ++headIdx) {
                GM_ADDR slotBase = (curSlot_ & 1U) ? windowSlotBaseB : windowSlotBaseA;
                ProcessDa4Task(task, slotBase);
                curSlot_ ^= 1U;
            }

            curSlot_ = windowStartSlot;
            for (uint32_t headIdx = 0; headIdx < headCnt; ++headIdx) {
                uint64_t hv = hvBase + headIdx;
                GM_ADDR slotBase = (curSlot_ & 1U) ? windowSlotBaseB : windowSlotBaseA;
                ProcessDTask(task, hv, slotBase);
                curSlot_ ^= 1U;
            }

            curSlot_ = windowStartSlot;
            for (uint32_t headIdx = 0; headIdx < headCnt; ++headIdx) {
                uint64_t hv = hvBase + headIdx;
                uint64_t hk = hv / groupSize;
                GM_ADDR slotBase = (curSlot_ & 1U) ? windowSlotBaseB : windowSlotBaseA;
                if (CanUseOutputHeadOwner(task, groupSize) && headCnt == BUFFER_COUNT_2) {
                    if (headIdx == AscendC::GetSubBlockIdx()) {
                        ProcessOutputTask<true>(task, hv, hk, groupSize, slotBase);
                    } else {
                        // Non-owner consumes Dkb-ready then DK-ready in order.
                        WaitCubeToVec();
                        WaitCubeToVec();
                    }
                } else {
                    ProcessOutputTask(task, hv, hk, groupSize, slotBase);
                }
                curSlot_ ^= 1U;
            }
            if constexpr (CHUNK_SIZE == 64) {
                if (task.curChunkSize <= CHUNK_SIZE / 2) {
                    PipeBarrier<PIPE_ALL>();
                }
            }
            ++windowIdx;
        }
        if (chunkDkBytes_ != 0 &&
            (curChunkDkSlot_ + 1U == chunkDkSlots_ || taskIdx + coreNum >= static_cast<uint32_t>(tiling_.chunkNum))) {
            // RAW publish：整批完整 HV/DG 输出完成，双方均进入新 flag10 代次。
            PipeBarrier<PIPE_ALL>();
            Arch::CrossCoreBarrier<0x1, PIPE_MTE3>();
            const uint64_t firstTaskIdx = taskIdx - static_cast<uint64_t>(curChunkDkSlot_) * coreNum;
            for (uint32_t slot = 0; slot <= curChunkDkSlot_; ++slot) {
                PrepareWyReprBwdTaskInfo tailTask = task;
                if (slot != curChunkDkSlot_) {
                    const uint64_t tailTaskIdx = firstTaskIdx + static_cast<uint64_t>(slot) * coreNum;
                    PrepareWyReprBwdGetTaskInfo(cuSeqlens_, chunkIndices_, tiling_,
                                              static_cast<uint32_t>(tailTaskIdx), tailTask);
                }
                ProcessChunkQkTail(tailTask, coreIdx, slot, qkTailArgs);
            }
            // WAR release：无 HK/owned rows 的一方也必须等 peer，之后才能覆盖下一批任一槽。
            PipeBarrier<PIPE_ALL>();
            Arch::CrossCoreBarrier<0x1, PIPE_MTE3>();
        }
    }
    ReleaseVectorEvents();
}

#endif // PREPARE_WY_REPR_BWD_VECTOR_H
