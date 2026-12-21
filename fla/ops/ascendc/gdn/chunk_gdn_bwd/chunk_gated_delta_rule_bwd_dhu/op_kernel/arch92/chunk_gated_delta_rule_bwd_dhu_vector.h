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
 * \brief A5 vector path for chunk_gated_delta_rule_bwd_dhu.
 */

#ifndef CHUNK_GATED_DELTA_RULE_BWD_DHU_ARCH92_VECTOR_H
#define CHUNK_GATED_DELTA_RULE_BWD_DHU_ARCH92_VECTOR_H

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "adv_api/utils/init_global_memory.h"
#include "kernel_utils/vector/regbase.hpp"
#include "chunk_gated_delta_rule_bwd_dhu_common.h"

namespace GDN {

using namespace AscendC::MicroAPI;

template <typename CopyType>
__simd_vf__ inline void CastLocalToFloatRegbase(__ubuf__ float *dst, __ubuf__ CopyType *src, uint16_t elements)
{
    const uint32_t eleNumPerVf = AscendC::VECTOR_REG_WIDTH / sizeof(CopyType);
    const uint16_t loopCnt = static_cast<uint16_t>((elements + eleNumPerVf - 1) / eleNumPerVf);
    const uint16_t pairLoopCnt = loopCnt / 2;
    const uint16_t hasSingleLoop = loopCnt % 2;

    MaskReg maskFull32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskFull16 = CreateMask<half, MaskPattern::ALL>();

    if constexpr (std::is_same<CopyType, float>::value) {
        RegTensor<float> srcReg;
        for (uint16_t loopIdx = 0; loopIdx < loopCnt; ++loopIdx) {
            const uint32_t elemOffset = loopIdx * eleNumPerVf;
            LoadAlign(srcReg, src + elemOffset);
            StoreAlign(dst + elemOffset, srcReg, maskFull32);
        }
    } else {
        RegTensor<CopyType> srcReg0;
        RegTensor<CopyType> srcReg1;
        RegTensor<float> srcZeroReg0;
        RegTensor<float> srcOneReg0;
        RegTensor<float> srcZeroReg1;
        RegTensor<float> srcOneReg1;
        for (uint16_t pairIdx = 0; pairIdx < pairLoopCnt; ++pairIdx) {
            const uint32_t elemOffset0 = pairIdx * 2 * eleNumPerVf;
            const uint32_t elemOffset1 = elemOffset0 + eleNumPerVf;
            LoadIn<CopyType, false>(srcReg0, src + elemOffset0);
            LoadIn<CopyType, false>(srcReg1, src + elemOffset1);
            CastHalf2Float<CopyType>(srcZeroReg0, srcOneReg0, srcReg0, maskFull16);
            CastHalf2Float<CopyType>(srcZeroReg1, srcOneReg1, srcReg1, maskFull16);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + elemOffset0, srcZeroReg0, srcOneReg0, maskFull32);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + elemOffset1, srcZeroReg1, srcOneReg1, maskFull32);
        }
        for (uint16_t singleIdx = 0; singleIdx < hasSingleLoop; ++singleIdx) {
            const uint32_t elemOffset = pairLoopCnt * 2 * eleNumPerVf;
            LoadIn<CopyType, false>(srcReg0, src + elemOffset);
            CastHalf2Float<CopyType>(srcZeroReg0, srcOneReg0, srcReg0, maskFull16);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + elemOffset, srcZeroReg0, srcOneReg0, maskFull32);
        }
    }
}

__simd_vf__ inline void FillFloatRegbase(__ubuf__ float *dst, float value, uint16_t elements)
{
    constexpr uint32_t ELEMS_PER_VF = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    const uint16_t loopCnt = static_cast<uint16_t>((elements + ELEMS_PER_VF - 1) / ELEMS_PER_VF);

    RegTensor<float> dstReg;
    MaskReg maskFull = CreateMask<float, MaskPattern::ALL>();
    Duplicate(dstReg, value, maskFull);
    for (uint16_t loopIdx = 0; loopIdx < loopCnt; ++loopIdx) {
        const uint32_t elemOffset = loopIdx * ELEMS_PER_VF;
        StoreAlign(dst + elemOffset, dstReg, maskFull);
    }
}

__simd_vf__ inline void GateDualFactorFuseRegbase(__ubuf__ float *gateFactor, __ubuf__ float *dvGateFactor,
                                                  __ubuf__ float *gateRaw, uint16_t elements,
                                                  __ubuf__ float *gateLast, bool useExp2)
{
    constexpr uint32_t ELEMS_PER_VF = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    const uint16_t loopCnt = static_cast<uint16_t>((elements + ELEMS_PER_VF - 1) / ELEMS_PER_VF);
    const float ln2 = 0.69314718055994530942f;

    RegTensor<float> srcReg;
    RegTensor<float> lastReg;
    RegTensor<float> factorReg;
    RegTensor<float> dvReg;
    MaskReg maskLoop;
    LoadIn<float, true>(lastReg, gateLast);
    for (uint16_t loopIdx = 0; loopIdx < loopCnt; ++loopIdx) {
        const uint32_t elemOffset = loopIdx * ELEMS_PER_VF;
        uint32_t curElems = elements - elemOffset > ELEMS_PER_VF ? ELEMS_PER_VF : elements - elemOffset;
        maskLoop = UpdateMask<float>(curElems);
        LoadAlign(srcReg, gateRaw + elemOffset);
        Sub(dvReg, lastReg, srcReg, maskLoop);
        if (useExp2) {
            Muls(dvReg, dvReg, ln2, maskLoop);
            Muls(factorReg, srcReg, ln2, maskLoop);
        } else {
            factorReg = srcReg;  // useExp2=false：gateFactor = exp(g)，srcReg 即操作数
        }
        Exp(factorReg, factorReg, maskLoop);
        Exp(dvReg, dvReg, maskLoop);
        StoreAlign(gateFactor + elemOffset, factorReg, maskLoop);
        StoreAlign(dvGateFactor + elemOffset, dvReg, maskLoop);
    }
}

__simd_vf__ inline void AddFloatTwoRegbase(__ubuf__ float *dst, __ubuf__ float *src1,
                                           __ubuf__ float *src2, uint16_t elements)
{
    constexpr uint32_t ELEMS_PER_VF = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    const uint16_t loopCnt = static_cast<uint16_t>((elements + ELEMS_PER_VF - 1) / ELEMS_PER_VF);

    RegTensor<float> dstReg;
    RegTensor<float> srcReg;
    MaskReg maskFull = CreateMask<float, MaskPattern::ALL>();
    #pragma unroll 2
    for (uint16_t loopIdx = 0; loopIdx < loopCnt; ++loopIdx) {
        const uint32_t elemOffset = loopIdx * ELEMS_PER_VF;
        LoadAlign(dstReg, dst + elemOffset);
        LoadAlign(srcReg, src2 + elemOffset);
        Add(dstReg, dstReg, srcReg, maskFull);
        StoreAlign(dst + elemOffset, dstReg, maskFull);
    }
}

__simd_vf__ inline void MulScalarPtrRegbase(__ubuf__ float *dst, __ubuf__ float *src, __ubuf__ float *factor,
                                            uint16_t elements)
{
    constexpr uint32_t ELEMS_PER_VF = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    const uint16_t loopCnt = static_cast<uint16_t>((elements + ELEMS_PER_VF - 1) / ELEMS_PER_VF);

    RegTensor<float> srcReg;
    RegTensor<float> factorReg;
    RegTensor<float> dstReg;
    MaskReg maskFull = CreateMask<float, MaskPattern::ALL>();
    LoadIn<float, true>(factorReg, factor);
    #pragma unroll 2
    for (uint16_t loopIdx = 0; loopIdx < loopCnt; ++loopIdx) {
        const uint32_t elemOffset = loopIdx * ELEMS_PER_VF;
        LoadAlign(srcReg, src + elemOffset);
        Mul(dstReg, srcReg, factorReg, maskFull);
        StoreAlign(dst + elemOffset, dstReg, maskFull);
    }
}

__simd_vf__ inline void MulRowsByFactorsRegbase(__ubuf__ float *dst, __ubuf__ float *src, __ubuf__ float *factors,
                                                uint16_t rowCount, uint16_t colCount)
{
    constexpr uint32_t ELEMS_PER_VF = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    const uint16_t colLoop = static_cast<uint16_t>((colCount + ELEMS_PER_VF - 1) / ELEMS_PER_VF);

    RegTensor<float> srcReg;
    RegTensor<float> factorReg;
    RegTensor<float> dstReg;
    MaskReg maskFull = CreateMask<float, MaskPattern::ALL>();
    #pragma unroll 2
    for (uint16_t row = 0; row < rowCount; ++row) {
        LoadIn<float, true>(factorReg, factors + row);
        for (uint16_t colIdx = 0; colIdx < colLoop; ++colIdx) {
            const uint32_t colOffset = colIdx * ELEMS_PER_VF;
            const uint32_t elemOffset = row * colCount + colOffset;
            LoadAlign(srcReg, src + elemOffset);
            Mul(dstReg, srcReg, factorReg, maskFull);
            StoreAlign(dst + elemOffset, dstReg, maskFull);
        }
    }
}

__simd_vf__ inline void StateUpdateFuseRegbase(__ubuf__ float *state, __ubuf__ float *termQ,
                                               __ubuf__ float *termW, float scale, uint16_t elements)
{
    // 单 pass 完成 state += termQ * scale - termW（替换 Muls/Sub/Add 三个标量 API
    // 与其间的 4 个 PipeBarrier：state/termQ/termW 只经寄存器一趟）
    constexpr uint32_t ELEMS_PER_VF = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    const uint16_t loopCnt = static_cast<uint16_t>((elements + ELEMS_PER_VF - 1) / ELEMS_PER_VF);

    RegTensor<float> stateReg;
    RegTensor<float> termQReg;
    RegTensor<float> termWReg;
    RegTensor<float> tmpReg;
    MaskReg maskFull = CreateMask<float, MaskPattern::ALL>();
    #pragma unroll 2
    for (uint16_t loopIdx = 0; loopIdx < loopCnt; ++loopIdx) {
        const uint32_t elemOffset = loopIdx * ELEMS_PER_VF;
        LoadAlign(stateReg, state + elemOffset);
        LoadAlign(termQReg, termQ + elemOffset);
        LoadAlign(termWReg, termW + elemOffset);
        Muls(tmpReg, termQReg, scale, maskFull);
        Sub(tmpReg, tmpReg, termWReg, maskFull);
        Add(stateReg, stateReg, tmpReg, maskFull);
        StoreAlign(state + elemOffset, stateReg, maskFull);
    }
}

// fp32 → DT 输出 cast 的 CastTrait：与原 AscendC::Cast(CAST_RINT) 舍入语义一致
template <typename DT>
constexpr CastTrait BWD_DHU_FP32_TO_DT_PACK = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename DT>
__simd_vf__ inline void CastFp32ToOutputRegbase(__ubuf__ DT *dst, __ubuf__ float *src, uint16_t elements)
{
    // fp32 → DT 寄存器内 cast 直写输出缓冲（替换 CopyOutFp32Rows 的标量
    // AscendC::Cast；fp32 读一趟、DT 写一趟，无中间 API 边界）
    constexpr uint32_t ELEMS_PER_VF = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    const uint16_t loopCnt = static_cast<uint16_t>((elements + ELEMS_PER_VF - 1) / ELEMS_PER_VF);

    RegTensor<float> srcReg;
    RegTensor<DT> dstReg;
    MaskReg maskFull = CreateMask<float, MaskPattern::ALL>();
    #pragma unroll 2
    for (uint16_t loopIdx = 0; loopIdx < loopCnt; ++loopIdx) {
        const uint32_t elemOffset = loopIdx * ELEMS_PER_VF;
        LoadAlign(srcReg, src + elemOffset);
        Cast<DT, float, BWD_DHU_FP32_TO_DT_PACK<DT>>(dstReg, srcReg, maskFull);
        StoreAlign<DT, StoreDist::DIST_PACK_B32>(dst + elemOffset, dstReg, maskFull);
    }
}

template <typename DT>
__simd_vf__ inline void MulRowsByFactorsAddCastOutRegbase(__ubuf__ DT *dst, __ubuf__ float *src,
                                                          __ubuf__ float *factors, __ubuf__ float *add,
                                                          uint16_t rowCount, uint16_t colCount)
{
    // dv2 尾部融合单 pass：×gate 因子 + 加 dv + fp32→DT cast 直写 outputBuf。
    // 替换 MulRowsByFactorsAddRegbase（fp32 落 UB）+ PipeBarrier +
    // CopyOutFp32Rows 的 cast 段——fp32 中间量只经寄存器不落 UB。
    // RINT 舍入与原 AscendC::Cast(CAST_RINT) 一致（trait 同 opt2）。
    constexpr uint32_t ELEMS_PER_VF = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    const uint16_t colLoop = static_cast<uint16_t>((colCount + ELEMS_PER_VF - 1) / ELEMS_PER_VF);

    RegTensor<float> srcReg;
    RegTensor<float> factorReg;
    RegTensor<float> addReg;
    RegTensor<float> tmpReg;
    RegTensor<DT> dstReg;
    MaskReg maskFull32 = CreateMask<float, MaskPattern::ALL>();
    #pragma unroll 2
    for (uint16_t row = 0; row < rowCount; ++row) {
        LoadIn<float, true>(factorReg, factors + row);
        for (uint16_t colIdx = 0; colIdx < colLoop; ++colIdx) {
            const uint32_t colOffset = colIdx * ELEMS_PER_VF;
            const uint32_t elemOffset = row * colCount + colOffset;
            LoadAlign(srcReg, src + elemOffset);
            LoadAlign(addReg, add + elemOffset);
            Mul(tmpReg, srcReg, factorReg, maskFull32);
            Add(tmpReg, tmpReg, addReg, maskFull32);
            Cast<DT, float, BWD_DHU_FP32_TO_DT_PACK<DT>>(dstReg, tmpReg, maskFull32);
            StoreAlign<DT, StoreDist::DIST_PACK_B32>(dst + elemOffset, dstReg, maskFull32);
        }
    }
}

// A full split tile has one FP32 register per V row and two per Q row.
template <typename DT>
__simd_callee__ inline void LoadSplitRow(RegTensor<float> &dst, __ubuf__ DT *src, MaskReg &mask)
{
    RegTensor<DT> packed;
    LoadAlign<DT, LoadDist::DIST_UNPACK_B16>(packed, src);
    Cast<float, DT, ctHalf2Fp32Zero>(dst, packed, mask);
}

template <typename DT>
__simd_callee__ inline void StoreSplitRow(__ubuf__ DT *dst, RegTensor<float> &src, MaskReg &mask)
{
    RegTensor<DT> packed;
    Cast<DT, float, BWD_DHU_FP32_TO_DT_PACK<DT>>(packed, src, mask);
    StoreAlign<DT, StoreDist::DIST_PACK_B32>(dst, packed, mask);
}

template <typename GT>
__simd_vf__ inline void SplitGateRegbase(__ubuf__ float *gateFactor, __ubuf__ float *dvGateFactor,
                                        __ubuf__ GT *gate, bool useExp2)
{
    constexpr float ln2 = 0.69314718055994530942f;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> g;
    if constexpr (std::is_same<GT, float>::value) {
        LoadAlign(g, gate);
    } else {
        LoadSplitRow(g, gate, mask);
    }
    RegTensor<uint32_t> index;
    RegTensor<float> last;
    RegTensor<float> diff;
    Duplicate(index, CV_TILE_ROWS - 1, mask);
    Gather(last, g, index);
    Sub(diff, last, g, mask);
    if (useExp2) {
        Muls(diff, diff, ln2, mask);
        Muls(g, g, ln2, mask);
    }
    Exp(g, g, mask);
    Exp(diff, diff, mask);
    StoreAlign(gateFactor, g, mask);
    StoreAlign(dvGateFactor, diff, mask);
}

template <typename DT>
__simd_vf__ inline void SplitQgRegbase(__ubuf__ DT *dst, __ubuf__ DT *q, __ubuf__ float *gateFactor)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> factor;
    RegTensor<float> lo;
    RegTensor<float> hi;
    for (uint16_t row = 0; row < CV_TILE_ROWS; ++row) {
        const uint32_t offset = row * DhuArch92::VALUE_DIM;
        LoadIn<float, true>(factor, gateFactor + row);
        LoadSplitRow(lo, q + offset, mask);
        LoadSplitRow(hi, q + offset + CV_TILE_ROWS, mask);
        Mul(lo, lo, factor, mask);
        Mul(hi, hi, factor, mask);
        StoreSplitRow(dst + offset, lo, mask);
        StoreSplitRow(dst + offset + CV_TILE_ROWS, hi, mask);
    }
}

template <typename DT>
__simd_vf__ inline void SplitDv2Regbase(__ubuf__ DT *dst, __ubuf__ DT *dvState, __ubuf__ DT *dv,
                                       __ubuf__ float *dvGateFactor)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> factor;
    RegTensor<float> value;
    RegTensor<float> add;
    for (uint16_t row = 0; row < CV_TILE_ROWS; ++row) {
        const uint32_t offset = row * CV_TILE_ROWS;
        LoadIn<float, true>(factor, dvGateFactor + row);
        LoadSplitRow(value, dvState + offset, mask);
        LoadSplitRow(add, dv + offset, mask);
        Mul(value, value, factor, mask);
        Add(value, value, add, mask);
        StoreSplitRow(dst + offset, value, mask);
    }
}

template <typename DT>
__simd_vf__ inline void SplitStateUpdateRegbase(__ubuf__ float *state, __ubuf__ DT *termQ,
                                               __ubuf__ DT *termW, __ubuf__ float *decay, float scale)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> factor;
    RegTensor<float> current;
    RegTensor<float> q;
    RegTensor<float> w;
    LoadIn<float, true>(factor, decay);
    #pragma unroll 2
    for (uint16_t row = 0; row < CV_TILE_ROWS; ++row) {
        const uint32_t offset = row * CV_TILE_ROWS;
        LoadAlign(current, state + offset);
        LoadSplitRow(q, termQ + offset, mask);
        LoadSplitRow(w, termW + offset, mask);
        // Preserve the original FP32 order: (state * decay) + (termQ * scale - termW).
        Mul(current, current, factor, mask);
        Muls(q, q, scale, mask);
        Sub(q, q, w, mask);
        Add(current, current, q, mask);
        StoreAlign(state + offset, current, mask);
    }
}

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
            dhtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(dht));
        }
        cuSeqlens_ = cuSeqlens;
        chunkIndices_ = chunkIndices;
        dhGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(dh));
        if (tilingData->hasDh0 != 0 && dh0 != nullptr) {
            dh0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(dh0));
            dh0Addr_ = dh0;
            hasDh0_ = true;
        }
        dv2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(dv2));
        workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(workspace));
        workspaceStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace));

        tiling_ = tilingData;
        pipe_ = pipe;
        HK_ = tiling_->HK;
        HV_ = tiling_->HV;
        T_ = tiling_->T;
        K_ = tiling_->K;
        V_ = tiling_->V;
        HRatio_ = tiling_->HRatio;
        chunkSize_ = tiling_->chunkSize;
        vecRow_ = tiling_->vecRow > 0 ? static_cast<uint32_t>(tiling_->vecRow) : 8U;
        totalChunkNum_ = tiling_->totalChunkNum;
        headsPerTask_ = tiling_->headsPerTask;
        vCols_ = DhuValueCols(*tiling_);
        localTermQ_ = std::is_same<DT, bfloat16_t>::value && DhuUseLocalTermQ(*tiling_);
        taskNum_ = tiling_->taskNum;
        stateVFirst_ = tiling_->stateVFirst != 0;
        scale_ = tiling_->scale;
        stateWorkspaceOffset_ = tiling_->stateWorkspaceOffset;
        dvStateWorkspaceOffset_ = tiling_->dvStateWorkspaceOffset;
        termQWorkspaceOffset_ = tiling_->termQWorkspaceOffset;
        termWWorkspaceOffset_ = tiling_->termWWorkspaceOffset;
        workspaceElemsPerSubBlock_ = tiling_->workspaceElemsPerSubBlock;
        stateResident_ = tiling_->stateResident != 0;

        InitArch92Ub();

        InitVectorEvents();
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t matrixTileBytes = QG_L1_PADDED_ROWS * 128 * sizeof(DT);
        constexpr uint32_t qgL1ScratchOffset = 4 * matrixTileBytes;
        AscendC::LocalTensor<uint8_t> l1Buffer(AscendC::TPosition::A1, 0, 512 * 1024);
        AscendC::LocalTensor<DT> qgL1Scratch[WORKSPACE_HEAD_STRIDE] = {
            l1Buffer[qgL1ScratchOffset].template ReinterpretCast<DT>(),
            l1Buffer[qgL1ScratchOffset + matrixTileBytes].template ReinterpretCast<DT>(),
            l1Buffer[qgL1ScratchOffset + 2 * matrixTileBytes].template ReinterpretCast<DT>(),
            l1Buffer[qgL1ScratchOffset + 3 * matrixTileBytes].template ReinterpretCast<DT>()};


        const int64_t coreIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        const int64_t blockNum = static_cast<int64_t>(AscendC::GetBlockNum());

        for (int64_t taskIdx = coreIdx; taskIdx < taskNum_; taskIdx += blockNum) {
            const DhuTask task = DhuDecodeTask(*tiling_, taskIdx, vCols_);
            const int64_t seqIdx = task.seqIdx;
            const int64_t hvBase = task.hvBase;
            const int64_t headCnt = Min(headsPerTask_, HV_ - hvBase);
            const int64_t taskRound = (taskIdx - coreIdx) / blockNum;
            const int64_t windowStartSlot = (taskRound & 1) * WORKSPACE_HEAD_STRIDE;
            if (headCnt <= 0) {
                continue;
            }

            SeqInfo seqInfo;
            GetSeqInfo(cuSeqlens_, *tiling_, seqIdx, seqInfo);
            if (!seqInfo.valid) {
                if (hasDh0_ && seqInfo.empty && task.vOffset == 0) {
                    AscendC::GlobalTensor<uint16_t> emptyDh0;
                    const int64_t offset = (seqIdx * HV_ + hvBase) * K_ * V_;
                    emptyDh0.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(dh0Addr_) + offset);
                    AscendC::Fill(emptyDh0, static_cast<uint64_t>(headCnt * K_ * V_), uint16_t{0});
                }
                continue;
            }

            for (int64_t headOffset = 0; headOffset < headCnt; ++headOffset) {
                if (stateResident_) {
                    // Initialize the resident state without touching the GM workspace.
                    AscendC::LocalTensor<float> stateFp32 = stateBuf_[headOffset];
                    if (hasDht_) {
                        const int64_t dhtBase = (seqIdx * HV_ + hvBase + headOffset) * K_ * V_ +
                            (stateVFirst_ ? task.vOffset * K_ : task.vOffset);
                        for (int64_t rowOffset = 0; rowOffset < K_; rowOffset += vecRow_) {
                            LoadDhtRows(stateFp32[rowOffset * vCols_], dhtBase, rowOffset,
                                        Min(vecRow_, K_ - rowOffset));
                        }
                    } else {
                        AscendC::VF_CALL<FillFloatRegbase>((__ubuf__ float *)reinterpret_cast<uint64_t>(stateFp32.GetPhyAddr()),
                                         0.0f, static_cast<uint16_t>(K_ * vCols_));
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    continue;
                }
                const int64_t workspaceBase = WorkspaceBase(coreIdx, windowStartSlot + headOffset);
                const int64_t stateBase = StateWorkspaceFloatOffset(workspaceBase, 0);
                for (int64_t rowOffset = 0; rowOffset < K_; rowOffset += vecRow_) {
                    const int64_t curRows = Min(vecRow_, K_ - rowOffset);
                    const uint32_t elems = static_cast<uint32_t>(curRows * vCols_);
                    const uint32_t stateIdx = curStatePingPong_;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[stateIdx]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[stateIdx]);
                    AscendC::LocalTensor<float> stateFp32 = stateBuf_[stateIdx];
                    if (hasDht_) {
                        LoadDhtRows(stateFp32, (seqIdx * HV_ + hvBase + headOffset) * K_ * V_,
                                    rowOffset, curRows);
                    } else {
                        AscendC::VF_CALL<FillFloatRegbase>((__ubuf__ float *)reinterpret_cast<uint64_t>(stateFp32.GetPhyAddr()),
                                         0.0f, static_cast<uint16_t>(elems));
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    CopyOutStateRows(stateIdx, stateFp32, stateBase + rowOffset * V_, elems);
                    curStatePingPong_ = DhuNextSlot(curStatePingPong_);
                }
            }

            for (int64_t chunkIdx = seqInfo.chunkCnt - 1; chunkIdx >= 0; --chunkIdx) {
                ChunkInfo chunkInfo;
                GetChunkInfoBySeqChunk(chunkIndices_, *tiling_, seqInfo, chunkIdx, chunkInfo);
                if (!chunkInfo.valid) {
                    continue;
                }
                if constexpr (std::is_same<DT, bfloat16_t>::value && USE_GK == 0 &&
                              AscendC::VECTOR_REG_WIDTH == CV_TILE_ROWS * sizeof(float)) {
                    if (localTermQ_ && vCols_ == CV_TILE_ROWS && chunkSize_ == CV_TILE_ROWS &&
                        chunkInfo.chunkLen == CV_TILE_ROWS) {
                        ProcessSplitChunks(task, seqInfo, chunkInfo, qgL1Scratch[0]);
                        break;
                    }
                }

                for (int64_t headOffset = 0; headOffset < headCnt; ++headOffset) {
                    const int64_t workspaceSlot = windowStartSlot + headOffset;
                    const int64_t hv = hvBase + headOffset;
                    const int64_t hq = hv / HRatio_;
                    const int64_t workspaceBase = WorkspaceBase(coreIdx, workspaceSlot);
                    const int64_t stateBase = StateWorkspaceFloatOffset(workspaceBase, 0);
                    const int64_t qRowStride =
                        (tiling_->layout == GDN::DhuLayout::BSND) ? HK_ * K_ : K_;
                    const int64_t qBase = (tiling_->layout == GDN::DhuLayout::BSND)
                        ? ((chunkInfo.bIdx * T_ + chunkInfo.tokenStart) * HK_ + hq) * K_
                        : ((chunkInfo.bIdx * HK_ + hq) * T_ + chunkInfo.tokenStart) * K_;
                    const int64_t dhBase = DhOffset(chunkInfo.bIdx, hv, chunkInfo.outputChunkIdx) + task.vOffset;
                    AscendC::LocalTensor<float> gateFactor =
                        gateFactorAllFp32_.template Get<float>()[headOffset * DhuArch92::GATE_ELEMENTS];
                    if constexpr (USE_GK == 0) {
                        AscendC::LocalTensor<float> gateRaw =
                            gRawAllFp32_.template Get<float>()[headOffset * DhuArch92::GATE_ELEMENTS];
                        AscendC::LocalTensor<float> dvGateFactor =
                            dvGateFactorAllFp32_.template Get<float>()[headOffset * DhuArch92::GATE_ELEMENTS];
                        const int64_t gateBase = (chunkInfo.bIdx * HV_ + hv) * T_ + chunkInfo.tokenStart;
                        const uint32_t gateIdx = CopyInGateRows(
                            gateGm_, gateInputBuf_[curGateInputPingPong_], gateBase,
                            static_cast<uint32_t>(chunkInfo.chunkLen));
                        CastGateInputRows(gateRaw, gateInputBuf_[gateIdx],
                                          static_cast<uint32_t>(chunkInfo.chunkLen), gateIdx);
                        AscendC::PipeBarrier<PIPE_V>();
                        const int64_t lastRow = chunkInfo.chunkLen - 1;
                        AscendC::VF_CALL<GateDualFactorFuseRegbase>(
                            (__ubuf__ float *)reinterpret_cast<uint64_t>(gateFactor.GetPhyAddr()),
                            (__ubuf__ float *)reinterpret_cast<uint64_t>(dvGateFactor.GetPhyAddr()),
                            (__ubuf__ float *)reinterpret_cast<uint64_t>(gateRaw.GetPhyAddr()),
                            static_cast<uint16_t>(chunkInfo.chunkLen),
                            ((__ubuf__ float *)reinterpret_cast<uint64_t>(gateRaw.GetPhyAddr())) + lastRow,
                            tiling_->useExp2 != 0);
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        const int64_t lastToken = chunkInfo.tokenStart + chunkInfo.chunkLen - 1;
                        const int64_t gateBase = ((chunkInfo.bIdx * HV_ + hv) * T_ + lastToken) * K_;
                        const uint32_t gateIdx = CopyInGateRows(
                            gateGm_, gateInputBuf_[curGateInputPingPong_], gateBase,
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
                        const uint32_t elems = static_cast<uint32_t>(curRows * vCols_);
                        if (stateResident_) {
                            // 驻留态：state 常驻 UB 槽位，行 tile 原位读改（无 GM 往返）。
                            // dh 输出 decay 前状态、随后原位 decay，均由 V pipe 顺序保证
                            AscendC::LocalTensor<float> stateFp32 =
                                stateBuf_[headOffset][rowOffset * vCols_];
                            CopyOutFp32Rows(dhGm_, stateFp32, dhBase + rowOffset * V_, elems);
                            if constexpr (USE_GK == 0) {
                                const int64_t lastRow = chunkInfo.chunkLen - 1;
                                AscendC::VF_CALL<MulScalarPtrRegbase>(
                                    (__ubuf__ float *)reinterpret_cast<uint64_t>(stateFp32.GetPhyAddr()),
                                    (__ubuf__ float *)reinterpret_cast<uint64_t>(stateFp32.GetPhyAddr()),
                                    ((__ubuf__ float *)reinterpret_cast<uint64_t>(gateFactor.GetPhyAddr())) + lastRow,
                                    static_cast<uint16_t>(elems));
                            } else {
                                AscendC::VF_CALL<MulRowsByFactorsRegbase>(
                                    (__ubuf__ float *)reinterpret_cast<uint64_t>(stateFp32.GetPhyAddr()),
                                    (__ubuf__ float *)reinterpret_cast<uint64_t>(stateFp32.GetPhyAddr()),
                                    ((__ubuf__ float *)reinterpret_cast<uint64_t>(gateFactor.GetPhyAddr())) + rowOffset,
                                    static_cast<uint16_t>(curRows), static_cast<uint16_t>(vCols_));
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                            continue;
                        }
                        const uint32_t stateIdx = CopyInStateRows(
                            stateBuf_[curStatePingPong_], stateBase + rowOffset * V_, elems);
                        AscendC::LocalTensor<float> stateFp32 = stateBuf_[stateIdx];
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[stateIdx]);
                        CopyOutFp32Rows(dhGm_, stateFp32, dhBase + rowOffset * V_, elems);
                        if constexpr (USE_GK == 0) {
                            const int64_t lastRow = chunkInfo.chunkLen - 1;
                            AscendC::VF_CALL<MulScalarPtrRegbase>(
                                (__ubuf__ float *)reinterpret_cast<uint64_t>(stateFp32.GetPhyAddr()),
                                (__ubuf__ float *)reinterpret_cast<uint64_t>(stateFp32.GetPhyAddr()),
                                ((__ubuf__ float *)reinterpret_cast<uint64_t>(gateFactor.GetPhyAddr())) + lastRow,
                                static_cast<uint16_t>(elems));
                        } else {
                            AscendC::VF_CALL<MulRowsByFactorsRegbase>(
                                (__ubuf__ float *)reinterpret_cast<uint64_t>(stateFp32.GetPhyAddr()),
                                (__ubuf__ float *)reinterpret_cast<uint64_t>(stateFp32.GetPhyAddr()),
                                ((__ubuf__ float *)reinterpret_cast<uint64_t>(gateFactor.GetPhyAddr())) + rowOffset,
                                static_cast<uint16_t>(curRows), static_cast<uint16_t>(vCols_));
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        CopyOutStateRows(stateIdx, stateFp32, stateBase + rowOffset * V_, elems);
                    }

                    // C3：dh 已全部写 GM（上面 state 行循环的 CopyOutFp32Rows 完成），
                    // GEMM0 唯一跨核输入就绪——先于 qg 生成/dvGateFactor 发射 dhReady，
                    // 让 cube 的 GEMM0 与本 AIV 的 qg 生成重叠。PIPE_MTE3 与 dh 的
                    // MTE3 写同 pipe 保序。
                    DhuSetReady<DhuReadyFlag::Dh, PIPE_MTE3>();

                    uint32_t qgScratchSlot = static_cast<uint32_t>(headOffset);
                    bool produceQG = true;
                    if constexpr (USE_GK != 0) {
                        const int64_t groupStartHv = hq * HRatio_;
                        qgScratchSlot = static_cast<uint32_t>(groupStartHv > hvBase ? groupStartHv - hvBase : 0);
                        produceQG = headOffset == 0 || hq != (hv - 1) / HRatio_;
                    }
                    if (produceQG) {
                        const int64_t reductionTokens = DhuAlignCubeK(static_cast<uint32_t>(chunkInfo.chunkLen));
                        AscendC::LocalTensor<DT> qgL1 = qgL1Scratch[qgScratchSlot];
                        for (int64_t rowOffset = 0; rowOffset < chunkInfo.chunkLen; rowOffset += vecRow_) {
                            const int64_t curRows = Min(vecRow_, chunkInfo.chunkLen - rowOffset);
                            const uint32_t qIdx = CopyInRows(
                                qGm_, qInputBuf_[curQInputPingPong_], qBase + rowOffset * qRowStride,
                                static_cast<uint32_t>(curRows * K_), qRowStride, static_cast<uint32_t>(K_));
                            AscendC::LocalTensor<float> qFp32 = qFp32Buf_.template Get<float>();
                            CastInputRows(qFp32, qInputBuf_[qIdx], static_cast<uint32_t>(curRows * K_), qIdx);
                            AscendC::PipeBarrier<PIPE_V>();
                            if constexpr (USE_GK == 0) {
                                AscendC::VF_CALL<MulRowsByFactorsRegbase>(
                                    (__ubuf__ float *)reinterpret_cast<uint64_t>(qFp32.GetPhyAddr()),
                                    (__ubuf__ float *)reinterpret_cast<uint64_t>(qFp32.GetPhyAddr()),
                                    ((__ubuf__ float *)reinterpret_cast<uint64_t>(gateFactor.GetPhyAddr())) + rowOffset,
                                    static_cast<uint16_t>(curRows), static_cast<uint16_t>(K_));
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                            const uint32_t outputIdx = curOutputPingPong_;
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx]);
                            const uint32_t validElements = static_cast<uint32_t>(curRows * K_);
                            AscendC::Cast(outputBuf_[outputIdx], qFp32, AscendC::RoundMode::CAST_RINT, validElements);
                            const int64_t copyRows = rowOffset + curRows == chunkInfo.chunkLen
                                ? reductionTokens - rowOffset : curRows;
                            if (copyRows > curRows) {
                                AscendC::Duplicate(outputBuf_[outputIdx][validElements], static_cast<DT>(0),
                                                   static_cast<uint32_t>((copyRows - curRows) * K_));
                            }
                            CopyQgToL1(qgL1, rowOffset, copyRows);
                        }
                    }
                    // dvGateFactor 已在 stage1 头部与 gateFactor 一次 Load 合并产出
                    // （GateDualFactorFuseRegbase），此处无需再算
                    DhuSetReady<DhuReadyFlag::Qg, PIPE_MTE3>();
                }
                for (int64_t headOffset = 0; headOffset < headCnt; ++headOffset) {
                    DhuWaitReady<DhuReadyFlag::DvState, PIPE_MTE2>();
                    const int64_t hv = hvBase + headOffset;
                    const int64_t dvBase =
                        ((chunkInfo.bIdx * HV_ + hv) * T_ + chunkInfo.tokenStart) * V_ + task.vOffset;
                    const int64_t workspaceBase = WorkspaceBase(coreIdx, windowStartSlot + headOffset);
                    const int64_t dvStateBase = workspaceBase + dvStateWorkspaceOffset_;
                    uint32_t cvListId = 0;
                    for (int64_t rowOffset = 0; rowOffset < chunkInfo.chunkLen; rowOffset += vecRow_) {
                        const int64_t curRows = Min(vecRow_, chunkInfo.chunkLen - rowOffset);
                        const int64_t rowElems = rowOffset * vCols_;
                        const uint32_t elems = static_cast<uint32_t>(curRows * vCols_);
                        AscendC::LocalTensor<float> outFp32 = outFp32Buf_.template Get<float>();
                        ReadCubeRows(outFp32, dvStateBase + rowElems, elems, cvListId);
                        if constexpr (!std::is_same<DT, bfloat16_t>::value) {
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        const uint32_t dvIdx = CopyInRows(
                            dvGm_, qInputBuf_[curQInputPingPong_], dvBase + rowOffset * V_, elems, V_, vCols_);
                        AscendC::LocalTensor<float> dvFp32 = qFp32Buf_.template Get<float>();
                        CastInputRows(dvFp32, qInputBuf_[dvIdx], elems, dvIdx);
                        AscendC::PipeBarrier<PIPE_V>();
                        if constexpr (USE_GK == 0) {
                            // dv2 尾部融合：×gate + 加 dv + cast 直写 outputBuf 单 pass
                            // （消 MulRowsByFactorsAdd 的 fp32 落 UB、barrier 与
                            // CopyOutFp32Rows 的独立 cast 段）；MTE3_V 等待时序与原
                            // CopyOutFp32Rows 一致（写 outputBuf 前等上次 DataCopy 完成）
                            AscendC::LocalTensor<float> dvGateFactor =
                                dvGateFactorAllFp32_.template Get<float>()[headOffset * DhuArch92::GATE_ELEMENTS];
                            const uint32_t outputIdx = curOutputPingPong_;
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx]);
                            AscendC::VF_CALL<MulRowsByFactorsAddCastOutRegbase<DT>>(
                                (__ubuf__ DT *)reinterpret_cast<uint64_t>(outputBuf_[outputIdx].GetPhyAddr()),
                                (__ubuf__ float *)reinterpret_cast<uint64_t>(outFp32.GetPhyAddr()),
                                ((__ubuf__ float *)reinterpret_cast<uint64_t>(dvGateFactor.GetPhyAddr())) + rowOffset,
                                (__ubuf__ float *)reinterpret_cast<uint64_t>(dvFp32.GetPhyAddr()),
                                static_cast<uint16_t>(curRows), static_cast<uint16_t>(vCols_));
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx]);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx]);
                            CopyOutValueRows(dv2Gm_, dvBase + rowOffset * V_, outputBuf_[outputIdx], elems);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx]);
                            curOutputPingPong_ = DhuNextSlot(curOutputPingPong_);
                        } else {
                            // USE_GK=1 dv2 合成 VF 化：标量 Add → 单 pass 寄存器加
                            AscendC::VF_CALL<AddFloatTwoRegbase>(
                                (__ubuf__ float *)reinterpret_cast<uint64_t>(outFp32.GetPhyAddr()),
                                (__ubuf__ float *)reinterpret_cast<uint64_t>(outFp32.GetPhyAddr()),
                                (__ubuf__ float *)reinterpret_cast<uint64_t>(dvFp32.GetPhyAddr()),
                                static_cast<uint16_t>(elems));
                            AscendC::PipeBarrier<PIPE_V>();
                            CopyOutFp32Rows(dv2Gm_, outFp32, dvBase + rowOffset * V_, elems);
                        }
                    }
                    DhuSetReady<DhuReadyFlag::Dv2, PIPE_MTE3>();
                }

                for (int64_t headOffset = 0; headOffset < headCnt; ++headOffset) {
                    const int64_t workspaceSlot = windowStartSlot + headOffset;
                    DhuWaitReady<DhuReadyFlag::TermW, PIPE_MTE2>();
                    const int64_t workspaceBase = WorkspaceBase(coreIdx, workspaceSlot);
                    const int64_t stateBase = StateWorkspaceFloatOffset(workspaceBase, 0);
                    const int64_t termQBase = workspaceBase + termQWorkspaceOffset_;
                    AscendC::LocalTensor<float> termQFp32 = qFp32Buf_.template Get<float>();
                    AscendC::LocalTensor<float> outFp32 = outFp32Buf_.template Get<float>();
                    uint32_t cvListId = 0;
                    if (localTermQ_) {
                        AscendC::CrossCoreWaitFlag<0x4, PIPE_V>(TERM_Q_SLOT);
                    }
                    for (int64_t rowOffset = 0; rowOffset < K_; rowOffset += vecRow_) {
                        const int64_t curRows = Min(vecRow_, K_ - rowOffset);
                        const uint32_t elems = static_cast<uint32_t>(curRows * vCols_);
                        const int64_t rowElems = rowOffset * vCols_;
                        if (localTermQ_) {
                            CastCvRows(termQFp32, matrixCvBuf_[TERM_Q_SLOT][rowElems], elems);
                        } else {
                            const uint32_t termQIdx = CopyInRows(
                                workspaceGm_, qInputBuf_[curQInputPingPong_], termQBase + rowElems, elems);
                            CastInputRows(termQFp32, qInputBuf_[termQIdx], elems, termQIdx);
                        }
                        // termW 填充（CV 握手 / GM 读）所有路径必须执行：
                        // 驻留态跳过它会导致 AIV 不消费 CV tile、mode-4 握手失衡
                        uint32_t stateIdx = 0;
                        if (!stateResident_) {
                            stateIdx = CopyInStateRows(
                                stateBuf_[curStatePingPong_], stateBase + rowElems, elems);
                        }
                        ReadCubeRows(outFp32, workspaceBase + termWWorkspaceOffset_ + rowElems, elems, cvListId);
                        if (!stateResident_) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[stateIdx]);
                        }
                        AscendC::LocalTensor<float> stateFp32 =
                            stateResident_ ? stateBuf_[headOffset][rowElems] : stateBuf_[stateIdx];
                        AscendC::PipeBarrier<PIPE_V>();
                        const float scaleLocal = scale_;
                        AscendC::VF_CALL<StateUpdateFuseRegbase>(
                            (__ubuf__ float *)reinterpret_cast<uint64_t>(stateFp32.GetPhyAddr()),
                            (__ubuf__ float *)reinterpret_cast<uint64_t>(termQFp32.GetPhyAddr()),
                            (__ubuf__ float *)reinterpret_cast<uint64_t>(outFp32.GetPhyAddr()),
                            scaleLocal, static_cast<uint16_t>(elems));
                        AscendC::PipeBarrier<PIPE_V>();
                        if (!stateResident_) {
                            CopyOutStateRows(stateIdx, stateFp32, stateBase + rowElems, elems);
                        }
                    }
                    if (localTermQ_) {
                        AscendC::CrossCoreSetFlag<0x4, PIPE_V>(TERM_Q_SLOT);
                    }
                }
            }

            if (hasDh0_) {
                for (int64_t headOffset = 0; headOffset < headCnt; ++headOffset) {
                    const int64_t workspaceSlot = windowStartSlot + headOffset;
                    const int64_t workspaceBase = WorkspaceBase(coreIdx, workspaceSlot);
                    const int64_t hv = hvBase + headOffset;
                    // dh0 偏移按 main 侧 cd357a66 融合接口约定简化（不再按变长
                    // outputChunkIdx 查找）
                    const int64_t dh0Base = (seqIdx * HV_ + hv) * K_ * V_ +
                        (stateVFirst_ ? task.vOffset * K_ : task.vOffset);
                    if (stateResident_) {
                        // 驻留态：state 常驻 UB 槽位，直接行 tile 输出（无 GM 读回）
                        for (int64_t rowOffset = 0; rowOffset < K_; rowOffset += vecRow_) {
                            const int64_t curRows = Min(vecRow_, K_ - rowOffset);
                            const uint32_t elems = static_cast<uint32_t>(curRows * vCols_);
                            AscendC::LocalTensor<float> stateFp32 =
                                stateBuf_[headOffset][rowOffset * vCols_];
                            if (stateVFirst_) {
                                CopyOutFp32RowsVFirst(dh0Gm_, stateFp32, dh0Base, rowOffset, curRows);
                            } else {
                                CopyOutFp32Rows(dh0Gm_, stateFp32, dh0Base + rowOffset * V_, elems);
                            }
                        }
                        continue;
                    }
                    const int64_t stateBase = StateWorkspaceFloatOffset(workspaceBase, 0);
                    if (!stateVFirst_) {
                        for (int64_t rowOffset = 0; rowOffset < K_; rowOffset += vecRow_) {
                            const int64_t curRows = Min(vecRow_, K_ - rowOffset);
                            const uint32_t elems = static_cast<uint32_t>(curRows * vCols_);
                            const uint32_t stateIdx = CopyInStateRows(
                                stateBuf_[curStatePingPong_], stateBase + rowOffset * V_, elems);
                            AscendC::LocalTensor<float> stateFp32 = stateBuf_[stateIdx];
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[stateIdx]);
                            CopyOutFp32Rows(dh0Gm_, stateFp32, dh0Base + rowOffset * V_, elems);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[stateIdx]);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[stateIdx]);
                        }
                    } else {
                        CopyOutDh0VFirst(stateBase, dh0Base);
                    }
                }
            }

        }

        ReleaseVectorEvents();
    }

private:
    static constexpr uint32_t BUFFER_COUNT = DhuArch92::SLOT_COUNT;
    static constexpr uint32_t QG_L1_PADDED_ROWS = 128;

    __aicore__ inline void CopyQgToL1(AscendC::LocalTensor<DT> qgL1, int64_t rowOffset, int64_t copyRows)
    {
        const uint32_t outputIdx = curOutputPingPong_;
        constexpr uint32_t c0Elems = 32 / sizeof(DT);
        AscendC::DataCopyEnhancedParams qgCopyEnhanced;
        qgCopyEnhanced.blockMode = AscendC::BlockMode::BLOCK_MODE_VECTOR;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx]);
        const AscendC::DataCopyParams qgCopyParams{
            static_cast<uint16_t>(copyRows), 1,
            static_cast<uint16_t>(K_ / c0Elems - 1), 0};
        for (int64_t colOffset = 0; colOffset < K_; colOffset += c0Elems) {
            const int64_t l1Offset =
                (colOffset / c0Elems) * QG_L1_PADDED_ROWS * c0Elems + rowOffset * c0Elems;
            AscendC::DataCopy(qgL1[l1Offset], outputBuf_[outputIdx][colOffset],
                              qgCopyParams, qgCopyEnhanced);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx]);
        curOutputPingPong_ = DhuNextSlot(curOutputPingPong_);
    }

    struct SplitInputs {
        uint32_t gateIdx;
        uint32_t qIdx;
        int64_t dvBase;
    };

    template <typename T>
    __aicore__ inline __ubuf__ T *UbPtr(AscendC::LocalTensor<T> tensor)
    {
        return reinterpret_cast<__ubuf__ T *>(tensor.GetPhyAddr());
    }

    __aicore__ inline SplitInputs PrefetchSplitInputs(const DhuTask &task, const ChunkInfo &chunk)
    {
        const int64_t gateBase = (chunk.bIdx * HV_ + task.hvBase) * T_ + chunk.tokenStart;
        const int64_t hq = task.hvBase / HRatio_;
        const bool tokenMajor = tiling_->layout == GDN::DhuLayout::BSND;
        const int64_t qBase = tokenMajor ? ((chunk.bIdx * T_ + chunk.tokenStart) * HK_ + hq) * K_
                                         : ((chunk.bIdx * HK_ + hq) * T_ + chunk.tokenStart) * K_;
        const uint32_t gateIdx = CopyInGateRows(gateGm_, gateInputBuf_[curGateInputPingPong_],
                                                gateBase, CV_TILE_ROWS);
        const uint32_t qIdx = CopyInRows(qGm_, qInputBuf_[curQInputPingPong_], qBase,
                                         CV_TILE_ROWS * K_, tokenMajor ? HK_ * K_ : K_, K_);
        return {gateIdx, qIdx, gateBase * V_ + task.vOffset};
    }

    __aicore__ inline void ProduceSplitQg(const SplitInputs &inputs, AscendC::LocalTensor<DT> qgL1)
    {
        AscendC::LocalTensor<float> gateFactor = gateFactorAllFp32_.template Get<float>();
        AscendC::LocalTensor<float> dvGateFactor = dvGateFactorAllFp32_.template Get<float>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(gateMte2ToVEvent_);
        AscendC::VF_CALL<SplitGateRegbase<GT>>(UbPtr(gateFactor), UbPtr(dvGateFactor),
                                              UbPtr(gateInputBuf_[inputs.gateIdx]), tiling_->useExp2 != 0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(gateVToMte2Event_);
        AscendC::PipeBarrier<PIPE_V>();

        const uint32_t outputIdx = curOutputPingPong_;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[inputs.qIdx]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx]);
        AscendC::VF_CALL<SplitQgRegbase<DT>>(UbPtr(outputBuf_[outputIdx]), UbPtr(qInputBuf_[inputs.qIdx]),
                                            UbPtr(gateFactor));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[inputs.qIdx]);
        CopyQgToL1(qgL1, 0, CV_TILE_ROWS);
        DhuSetReady<DhuReadyFlag::Qg, PIPE_MTE3>();
    }

    __aicore__ inline void ProduceSplitDv2(int64_t dvBase, uint32_t dvIdx)
    {
        constexpr uint32_t dvStateSlot = 0;
        const uint32_t outputIdx = curOutputPingPong_;
        DhuWaitReady<DhuReadyFlag::DvState, PIPE_MTE2>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[dvIdx]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx]);
        AscendC::CrossCoreWaitFlag<0x4, PIPE_V>(dvStateSlot);
        AscendC::VF_CALL<SplitDv2Regbase<DT>>(
            UbPtr(outputBuf_[outputIdx]), UbPtr(matrixCvBuf_[dvStateSlot]), UbPtr(qInputBuf_[dvIdx]),
            UbPtr(dvGateFactorAllFp32_.template Get<float>()));
        AscendC::CrossCoreSetFlag<0x4, PIPE_V>(dvStateSlot);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[dvIdx]);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx]);
        CopyOutValueRows(dv2Gm_, dvBase, outputBuf_[outputIdx], CV_TILE_ROWS * vCols_);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx]);
        curOutputPingPong_ = DhuNextSlot(outputIdx);
        DhuSetReady<DhuReadyFlag::Dv2, PIPE_MTE3>();
    }

    __aicore__ inline void UpdateSplitState()
    {
        AscendC::LocalTensor<float> gateFactor = gateFactorAllFp32_.template Get<float>();
        DhuWaitReady<DhuReadyFlag::TermW, PIPE_MTE2>();
        // Slot 2 covers all K rows. Return each termW slot after its last VF read.
        AscendC::CrossCoreWaitFlag<0x4, PIPE_V>(TERM_Q_SLOT);
        constexpr uint32_t stateTiles = DhuArch92::VALUE_DIM / CV_TILE_ROWS;
        static_assert(stateTiles == TERM_Q_SLOT, "termW slots must precede termQ");
        const float scaleLocal = scale_;
        for (uint32_t slot = 0; slot < stateTiles; ++slot) {
            const uint32_t offset = slot * CV_TILE_ROWS * vCols_;
            AscendC::CrossCoreWaitFlag<0x4, PIPE_V>(slot);
            AscendC::VF_CALL<SplitStateUpdateRegbase<DT>>(
                UbPtr(stateBuf_[0][offset]), UbPtr(matrixCvBuf_[TERM_Q_SLOT][offset]),
                UbPtr(matrixCvBuf_[slot]), UbPtr(gateFactor) + CV_TILE_ROWS - 1, scaleLocal);
            AscendC::CrossCoreSetFlag<0x4, PIPE_V>(slot);
        }
        AscendC::CrossCoreSetFlag<0x4, PIPE_V>(TERM_Q_SLOT);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // In reverse order only the first chunk can be short. The caller handles that tail separately.
    __aicore__ inline void ProcessSplitChunks(const DhuTask &task, const SeqInfo &seqInfo, ChunkInfo &chunk,
                                             AscendC::LocalTensor<DT> qgL1)
    {
        SplitInputs inputs = PrefetchSplitInputs(task, chunk);
        int64_t idx = chunk.chunkIdx;
        while (chunk.valid) {
            // The full 128 x 64 pre-decay state fits in one 64 x 128 BF16 output slot.
            const int64_t dhBase = DhOffset(chunk.bIdx, task.hvBase, chunk.outputChunkIdx) + task.vOffset;
            CopyOutFp32Rows(dhGm_, stateBuf_[0], dhBase, K_ * vCols_);
            DhuSetReady<DhuReadyFlag::Dh, PIPE_MTE3>();

            const uint32_t dvIdx = CopyInRows(dvGm_, qInputBuf_[curQInputPingPong_], inputs.dvBase,
                                              CV_TILE_ROWS * vCols_, V_, vCols_);
            ProduceSplitQg(inputs, qgL1);
            ProduceSplitDv2(inputs.dvBase, dvIdx);

            // Only raw inputs advance. The current gate factors remain live until the state update.
            chunk.valid = false;
            while (--idx >= 0) {
                GetChunkInfoBySeqChunk(chunkIndices_, *tiling_, seqInfo, idx, chunk);
                if (chunk.valid) {
                    inputs = PrefetchSplitInputs(task, chunk);
                    break;
                }
            }
            UpdateSplitState();
        }
    }

    __aicore__ inline void InitArch92Ub()
    {
        const uint32_t tileElements = vecRow_ * DhuArch92::VALUE_DIM;
        const uint32_t inputBytes = tileElements * sizeof(DT);
        const uint32_t outputRows = vecRow_ < 16U ? 16U : vecRow_;
        const uint32_t outputBytes = outputRows * DhuArch92::VALUE_DIM * sizeof(DT);
        const uint32_t stateElements = stateResident_ ? DhuArch92::VALUE_DIM * vCols_ : tileElements;
        const uint32_t scratchBytes = tileElements * sizeof(float);
        constexpr uint32_t gateBytes = DhuArch92::GATE_ELEMENTS * sizeof(GT);
        constexpr uint32_t gateCacheBytes = DhuArch92::HEADS_PER_TASK * DhuArch92::GATE_ELEMENTS * sizeof(float);
        // CV is first in UB. Cube uses the same slot stride starting from byte 0.
        if constexpr (std::is_same<DT, bfloat16_t>::value) {
            for (uint32_t slot = 0; slot < CV_BUFFER_COUNT; ++slot) {
                const uint32_t cvBytes = localTermQ_ && slot == TERM_Q_SLOT
                    ? DhuArch92::VALUE_DIM * vCols_ * sizeof(DT) : inputBytes;
                pipe_->InitBuffer(matrixCvStorage_[slot], cvBytes);
                matrixCvBuf_[slot] = matrixCvStorage_[slot].template Get<DT>();
            }
        }
        for (uint32_t slot = 0; slot < BUFFER_COUNT; ++slot) {
            pipe_->InitBuffer(qInputStorage_[slot], inputBytes);
            qInputBuf_[slot] = qInputStorage_[slot].template Get<DT>();
        }
        for (uint32_t slot = 0; slot < BUFFER_COUNT; ++slot) {
            pipe_->InitBuffer(gateInputStorage_[slot], gateBytes);
            gateInputBuf_[slot] = gateInputStorage_[slot].template Get<GT>();
        }
        for (uint32_t slot = 0; slot < BUFFER_COUNT; ++slot) {
            pipe_->InitBuffer(outputStorage_[slot], outputBytes);
            outputBuf_[slot] = outputStorage_[slot].template Get<DT>();
        }
        const uint32_t stateSlots = stateResident_ ? static_cast<uint32_t>(headsPerTask_) : BUFFER_COUNT;
        for (uint32_t slot = 0; slot < stateSlots; ++slot) {
            pipe_->InitBuffer(stateStorage_[slot], stateElements * sizeof(float));
            stateBuf_[slot] = stateStorage_[slot].template Get<float>();
        }
        pipe_->InitBuffer(qFp32Buf_, scratchBytes);
        pipe_->InitBuffer(gateFactorAllFp32_, gateCacheBytes);
        if constexpr (USE_GK == 0) {
            pipe_->InitBuffer(gRawAllFp32_, gateCacheBytes);
            pipe_->InitBuffer(dvGateFactorAllFp32_, gateCacheBytes);
        }
        pipe_->InitBuffer(outFp32Buf_, scratchBytes);
    }

    static constexpr float LN2 = 0.69314718055994530942f;

    __aicore__ inline void InitVectorEvents()
    {
        // Each gate load is consumed before the next. Share an event pair across the three slots.
        gateMte2ToVEvent_ = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
        gateVToMte2Event_ = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(gateVToMte2Event_);
        if (hasDht_ && stateVFirst_) {
            dhtMte3ToMte2Event_ = pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        }
        for (uint32_t eventIdx = 0; eventIdx < BUFFER_COUNT; ++eventIdx) {
            qMte2ToVEvent_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
            qVToMte2Event_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
            vToMte3Event_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>();
            mte3ToVEvent_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>();
            if (!stateResident_) {
                stateMte2ToVEvent_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
                stateVToMte2Event_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
                stateVToMte3Event_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>();
                stateMte3ToMte2Event_[eventIdx] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[eventIdx]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[eventIdx]);
            if (!stateResident_) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[eventIdx]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[eventIdx]);
            }
        }
        if constexpr (std::is_same<DT, bfloat16_t>::value) {
            for (uint32_t cvIdx = 0; cvIdx < CV_BUFFER_COUNT; ++cvIdx) {
                AscendC::CrossCoreSetFlag<0x4, PIPE_V>(cvIdx);
            }
        }
    }

    __aicore__ inline void ReleaseVectorEvents()
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(gateVToMte2Event_);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(gateMte2ToVEvent_);
        pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(gateVToMte2Event_);
        if (hasDht_ && stateVFirst_) {
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(dhtMte3ToMte2Event_);
        }
        for (uint32_t eventIdx = 0; eventIdx < BUFFER_COUNT; ++eventIdx) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[eventIdx]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[eventIdx]);
            if (!stateResident_) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[eventIdx]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[eventIdx]);
            }
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(vToMte3Event_[eventIdx]);
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[eventIdx]);
            if (!stateResident_) {
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(stateMte2ToVEvent_[eventIdx]);
                pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(stateVToMte2Event_[eventIdx]);
                pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(stateVToMte3Event_[eventIdx]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(stateMte3ToMte2Event_[eventIdx]);
            }
        }
    }

    __aicore__ inline void CastCvRows(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<DT> src,
                                      uint32_t elements)
    {
        AscendC::VF_CALL<CastLocalToFloatRegbase<DT>>(
            (__ubuf__ float *)reinterpret_cast<uint64_t>(dst.GetPhyAddr()),
            (__ubuf__ DT *)reinterpret_cast<uint64_t>(src.GetPhyAddr()),
            static_cast<uint16_t>(elements));
    }

    __aicore__ inline void ReadCubeRows(AscendC::LocalTensor<float> dst, int64_t offset,
                                          uint32_t elements, uint32_t &slot)
    {
        if constexpr (std::is_same<DT, bfloat16_t>::value) {
            AscendC::CrossCoreWaitFlag<0x4, PIPE_V>(slot);
            CastCvRows(dst, matrixCvBuf_[slot], elements);
            AscendC::CrossCoreSetFlag<0x4, PIPE_V>(slot);
            slot = DhuNextSlot(slot);
        } else {
            const uint32_t inputIdx = CopyInRows(workspaceGm_, qInputBuf_[curQInputPingPong_], offset, elements);
            CastInputRows(dst, qInputBuf_[inputIdx], elements, inputIdx);
        }
    }

    template <typename CopyType>
    __aicore__ inline uint32_t CopyInRows(AscendC::GlobalTensor<CopyType> &inputTensor,
                                          AscendC::LocalTensor<CopyType> dstTensor, int64_t inputOffset,
                                          uint32_t elements, int64_t rowStride = 0,
                                          uint32_t cols = DhuArch92::VALUE_DIM)
    {
        const uint32_t inputIdx = curQInputPingPong_;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[inputIdx]);
        if (rowStride > cols) {
            const uint32_t rows = elements / cols;
            const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(cols * sizeof(CopyType)),
                static_cast<uint32_t>((rowStride - cols) * sizeof(CopyType)), 0, 0};
            const AscendC::DataCopyPadExtParams<CopyType> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(dstTensor, inputTensor[inputOffset], copy, pad);
        } else {
            AscendC::DataCopy(dstTensor, inputTensor[inputOffset], elements);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[inputIdx]);
        curQInputPingPong_ = DhuNextSlot(curQInputPingPong_);
        return inputIdx;
    }

    __aicore__ inline void CastInputRows(AscendC::LocalTensor<float> dstTensor, AscendC::LocalTensor<DT> srcTensor,
                                         uint32_t elements, uint32_t inputIdx)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[inputIdx]);
        AscendC::VF_CALL<CastLocalToFloatRegbase<DT>>((__ubuf__ float *)reinterpret_cast<uint64_t>(dstTensor.GetPhyAddr()),
                                    (__ubuf__ DT *)reinterpret_cast<uint64_t>(srcTensor.GetPhyAddr()),
                                    static_cast<uint16_t>(elements));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[inputIdx]);
    }

    template <typename CopyType>
    __aicore__ inline uint32_t CopyInGateRows(AscendC::GlobalTensor<CopyType> &inputTensor,
                                              AscendC::LocalTensor<CopyType> dstTensor, int64_t inputOffset,
                                              uint32_t elements)
    {
        const uint32_t inputIdx = curGateInputPingPong_;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(gateVToMte2Event_);
        AscendC::DataCopyPad(dstTensor, inputTensor[inputOffset],
                             {1, elements * static_cast<uint32_t>(sizeof(CopyType)), 0, 0, 0},
                             {false, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(gateMte2ToVEvent_);
        curGateInputPingPong_ = DhuNextSlot(curGateInputPingPong_);
        return inputIdx;
    }

    template <typename CopyType>
    __aicore__ inline void CastGateInputRows(AscendC::LocalTensor<float> dstTensor,
                                             AscendC::LocalTensor<CopyType> srcTensor, uint32_t elements,
                                             uint32_t inputIdx)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(gateMte2ToVEvent_);
        AscendC::VF_CALL<CastLocalToFloatRegbase<CopyType>>((__ubuf__ float *)reinterpret_cast<uint64_t>(dstTensor.GetPhyAddr()),
                                          (__ubuf__ CopyType *)reinterpret_cast<uint64_t>(srcTensor.GetPhyAddr()),
                                          static_cast<uint16_t>(elements));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(gateVToMte2Event_);
    }

    __aicore__ inline void CopyOutValueRows(AscendC::GlobalTensor<DT> &dst, int64_t offset,
                                            AscendC::LocalTensor<DT> src, uint32_t elements)
    {
        if (vCols_ == V_) {
            AscendC::DataCopy(dst[offset], src, elements);
            return;
        }
        const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(elements / vCols_),
            static_cast<uint32_t>(vCols_ * sizeof(DT)), 0, static_cast<uint32_t>((V_ - vCols_) * sizeof(DT)), 0};
        AscendC::DataCopyPad(dst[offset], src, copy);
    }

    __aicore__ inline void CopyOutFp32Rows(AscendC::GlobalTensor<DT> &outTensor,
                                           AscendC::LocalTensor<float> srcTensor, int64_t outOffset,
                                           uint32_t elements)
    {
        const uint32_t outputIdx = curOutputPingPong_;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx]);
        AscendC::VF_CALL<CastFp32ToOutputRegbase<DT>>(
            (__ubuf__ DT *)reinterpret_cast<uint64_t>(outputBuf_[outputIdx].GetPhyAddr()),
            (__ubuf__ float *)reinterpret_cast<uint64_t>(srcTensor.GetPhyAddr()),
            static_cast<uint16_t>(elements));
        // Set/Wait 配对不可拆：DataCopy 在 MTE3 流水发射前必须等 V 写完 outputBuf
        // （删除该 Wait 会导致 MTE3 先于 VF cast 读缓冲的数据竞争）
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[outputIdx]);
        CopyOutValueRows(outTensor, outOffset, outputBuf_[outputIdx], elements);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent_[outputIdx]);
        curOutputPingPong_ = DhuNextSlot(curOutputPingPong_);
    }

    // Load the terminal gradient into the internal fp32 [K, V] state.
    __aicore__ inline void LoadDhtRows(AscendC::LocalTensor<float> dstTensor, int64_t stateBase,
                                       int64_t rowOffset, int64_t rowCount)
    {
        if (!stateVFirst_) {
            const uint32_t inputIdx = curQInputPingPong_;
            const uint32_t elements = static_cast<uint32_t>(rowCount * vCols_);
            CopyInRows(dhtGm_, qInputBuf_[inputIdx], stateBase + rowOffset * V_, elements, V_, vCols_);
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
                static_cast<uint16_t>(vCols_), static_cast<uint32_t>(curRows * sizeof(DT)),
                static_cast<uint32_t>((K_ - curRows) * sizeof(DT)), 0, 0};
            AscendC::DataCopyPadExtParams<DT> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(outputBuf_[0], dhtGm_[stateBase + rowOffset + tileRow], copyParams, padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[SCRATCH_SLOT]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(qMte2ToVEvent_[SCRATCH_SLOT]);
            TransposeStateTile(outputBuf_[1], outputBuf_[0], true);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::VF_CALL<CastLocalToFloatRegbase<DT>>(
                (__ubuf__ float *)reinterpret_cast<uint64_t>(dstTensor[tileRow * vCols_].GetPhyAddr()),
                (__ubuf__ DT *)reinterpret_cast<uint64_t>(outputBuf_[1].GetPhyAddr()),
                static_cast<uint16_t>(curRows * vCols_));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(qVToMte2Event_[SCRATCH_SLOT]);
        }
    }

    __aicore__ inline void TransposeStateTile(AscendC::LocalTensor<DT> dstTensor,
                                              AscendC::LocalTensor<DT> srcTensor,
                                              bool vFirstInput = false) const
    {
        constexpr uint32_t TRANSPOSE_ROWS = 16;
        constexpr uint32_t DATA_BLOCK_BYTES = 32;
        constexpr uint32_t ELEMS_PER_BLOCK = DATA_BLOCK_BYTES / sizeof(uint16_t);
        uint64_t dstList[TRANSPOSE_ROWS];
        uint64_t srcList[TRANSPOSE_ROWS];
        const uint64_t dstAddr = reinterpret_cast<uint64_t>(dstTensor.GetPhyAddr());
        const uint64_t srcAddr = reinterpret_cast<uint64_t>(srcTensor.GetPhyAddr());
        const uint16_t repeatTimes = static_cast<uint16_t>(vCols_ / ELEMS_PER_BLOCK);
        AscendC::TransDataTo5HDParams transposeParams{
            false, false, static_cast<uint8_t>(repeatTimes),
            static_cast<uint16_t>(repeatTimes > 1 ? (vFirstInput ? 1 : TRANSPOSE_ROWS) : 0),
            static_cast<uint16_t>(repeatTimes > 1 ? (vFirstInput ? TRANSPOSE_ROWS : 1) : 0)};
        for (uint32_t row = 0; row < TRANSPOSE_ROWS; ++row) {
            srcList[row] = srcAddr + row * (vFirstInput ? TRANSPOSE_ROWS : vCols_) * sizeof(uint16_t);
            dstList[row] = dstAddr + row * (vFirstInput ? vCols_ : TRANSPOSE_ROWS) * sizeof(uint16_t);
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
            const uint32_t elems = static_cast<uint32_t>(curRows * vCols_);
            AscendC::Cast(outputBuf_[SRC_OUTPUT_IDX], srcTensor[tileRow * vCols_],
                          AscendC::RoundMode::CAST_RINT, elems);
            AscendC::PipeBarrier<PIPE_V>();
            TransposeStateTile(outputBuf_[DST_OUTPUT_IDX], outputBuf_[SRC_OUTPUT_IDX]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[DST_OUTPUT_IDX]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event_[DST_OUTPUT_IDX]);
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(vCols_), static_cast<uint32_t>(curRows * sizeof(DT)),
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
            const uint32_t elems = static_cast<uint32_t>(curRows * vCols_);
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
        curStatePingPong_ = DhuNextSlot(curStatePingPong_);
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
    AscendC::GlobalTensor<DT> dhGm_;
    AscendC::GlobalTensor<DT> dh0Gm_;
    AscendC::GlobalTensor<DT> dv2Gm_;
    AscendC::GlobalTensor<DT> workspaceGm_;
    AscendC::GlobalTensor<float> workspaceStateGm_;

    AscendC::TPipe *pipe_ = nullptr;
    AscendC::TBuf<AscendC::TPosition::VECCALC> matrixCvStorage_[CV_BUFFER_COUNT];
    AscendC::TBuf<AscendC::TPosition::VECCALC> qInputStorage_[BUFFER_COUNT];
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateInputStorage_[BUFFER_COUNT];
    AscendC::TBuf<AscendC::TPosition::VECCALC> outputStorage_[BUFFER_COUNT];
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateStorage_[BUFFER_COUNT];
    AscendC::TBuf<AscendC::TPosition::VECCALC> qFp32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gRawAllFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateFactorAllFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dvGateFactorAllFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outFp32Buf_;

    AscendC::LocalTensor<DT> matrixCvBuf_[CV_BUFFER_COUNT];
    AscendC::LocalTensor<DT> qInputBuf_[BUFFER_COUNT];
    AscendC::LocalTensor<GT> gateInputBuf_[BUFFER_COUNT];
    AscendC::LocalTensor<DT> outputBuf_[BUFFER_COUNT];
    AscendC::LocalTensor<float> stateBuf_[BUFFER_COUNT];

    AscendC::TEventID qMte2ToVEvent_[BUFFER_COUNT];
    AscendC::TEventID qVToMte2Event_[BUFFER_COUNT];
    AscendC::TEventID gateMte2ToVEvent_;
    AscendC::TEventID gateVToMte2Event_;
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
    const ChunkGatedDeltaRuleBwdDhuTilingData *tiling_ = nullptr;
    int64_t HK_ = 0;
    int64_t HV_ = 0;
    int64_t T_ = 0;
    int64_t K_ = 0;
    int64_t V_ = 0;
    int64_t HRatio_ = 0;
    int64_t chunkSize_ = 0;
    uint32_t vecRow_ = 8;
    int64_t totalChunkNum_ = 0;
    int64_t headsPerTask_ = 0;
    uint32_t vCols_ = 0;
    bool localTermQ_ = false;
    int64_t taskNum_ = 0;
    float scale_ = 1.0f;
    bool hasDh0_ = false;
    bool hasDht_ = false;
    bool stateVFirst_ = false;
    bool stateResident_ = false;
    int64_t workspaceElemsPerSubBlock_ = 0;
    int64_t stateWorkspaceOffset_ = 0;
    int64_t dvStateWorkspaceOffset_ = 0;
    int64_t termQWorkspaceOffset_ = 0;
    int64_t termWWorkspaceOffset_ = 0;
};

} // namespace GDN

#endif // CHUNK_GATED_DELTA_RULE_BWD_DHU_ARCH92_VECTOR_H
