/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

#ifndef CHUNK_FWD_O_ARCH92_VECTOR_H
#define CHUNK_FWD_O_ARCH92_VECTOR_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_utils/vector/regbase.hpp"
#include "../chunk_fwd_o_struct.h"
#include "chunk_fwd_o_common.h"

namespace GDN {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr float CHUNK_FWD_O_LN2 = 0.69314718055994530941723212145818f;
constexpr CastTrait CHUNK_FWD_O_FP32_TO_B16_PACK = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr CastTrait CHUNK_FWD_O_B16_TO_FP32 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_NONE,
};

template <typename GT, bool UseExp2>
__simd_vf__ inline void Stage1Gate64VF(__ubuf__ float *gateAAddr, __ubuf__ float *gateOAddr,
                                      __ubuf__ GT *gAddr, __ubuf__ float *gCleanAddr,
                                      uint16_t validRows)
{
    constexpr uint16_t kBt = static_cast<uint16_t>(CHUNK_FWD_O_A6_BT);
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    uint32_t validCount = validRows;
    MaskReg validMask = UpdateMask<float>(validCount);
    RegTensor<float> gReg, zeroReg, gateOReg, gRowReg0, gRowReg1, rowGateReg0, rowGateReg1;
    Duplicate(zeroReg, 0.0f, fullMask);
    if constexpr (std::is_same<GT, float>::value) {
        LoadAlign(gReg, gAddr);
    } else {
        RegTensor<GT> raw;
        LoadAlign<GT, LoadDist::DIST_UNPACK_B16>(raw, gAddr);
        Cast<float, GT, CHUNK_FWD_O_B16_TO_FP32>(gReg, raw, validMask);
    }
    Select(gReg, gReg, zeroReg, validMask);
    StoreAlign(gCleanAddr, gReg, fullMask);
    if constexpr (UseExp2) {
        Muls(gateOReg, gReg, CHUNK_FWD_O_LN2, fullMask);
    } else {
        Adds(gateOReg, gReg, 0.0f, fullMask);
    }
    Exp(gateOReg, gateOReg, fullMask);
    Select(gateOReg, gateOReg, zeroReg, validMask);
    StoreAlign(gateOAddr, gateOReg, fullMask);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // Two-row unrolled broadcast via DIST_BRC_B32 avoids Duplicate+Gather and
    // overlaps long-pipe Exp across two independent rows.
    const uint16_t pairCount = validRows / 2U;
    for (uint16_t p = 0; p < pairCount; ++p) {
        const uint16_t row0 = static_cast<uint16_t>(p * 2U);
        const uint16_t row1 = static_cast<uint16_t>(row0 + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(gRowReg0, gCleanAddr + row0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(gRowReg1, gCleanAddr + row1);
        Sub(rowGateReg0, gRowReg0, gReg, fullMask);
        Sub(rowGateReg1, gRowReg1, gReg, fullMask);
        uint32_t causalCount0 = static_cast<uint32_t>(row0) + 1U;
        uint32_t causalCount1 = static_cast<uint32_t>(row1) + 1U;
        MaskReg causalMask0 = UpdateMask<float>(causalCount0);
        MaskReg causalMask1 = UpdateMask<float>(causalCount1);
        Select(rowGateReg0, rowGateReg0, zeroReg, causalMask0);
        Select(rowGateReg1, rowGateReg1, zeroReg, causalMask1);
        if constexpr (UseExp2) {
            Muls(rowGateReg0, rowGateReg0, CHUNK_FWD_O_LN2, fullMask);
            Muls(rowGateReg1, rowGateReg1, CHUNK_FWD_O_LN2, fullMask);
        }
        Exp(rowGateReg0, rowGateReg0, fullMask);
        Exp(rowGateReg1, rowGateReg1, fullMask);
        Select(rowGateReg0, rowGateReg0, zeroReg, causalMask0);
        Select(rowGateReg1, rowGateReg1, zeroReg, causalMask1);
        StoreAlign(gateAAddr + static_cast<uint32_t>(row0) * kBt, rowGateReg0, fullMask);
        StoreAlign(gateAAddr + static_cast<uint32_t>(row1) * kBt, rowGateReg1, fullMask);
    }
    if ((validRows & 1U) != 0U) {
        const uint16_t row = static_cast<uint16_t>(validRows - 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(gRowReg0, gCleanAddr + row);
        Sub(rowGateReg0, gRowReg0, gReg, fullMask);
        uint32_t causalCount = static_cast<uint32_t>(row) + 1U;
        MaskReg causalMask = UpdateMask<float>(causalCount);
        Select(rowGateReg0, rowGateReg0, zeroReg, causalMask);
        if constexpr (UseExp2) {
            Muls(rowGateReg0, rowGateReg0, CHUNK_FWD_O_LN2, fullMask);
        }
        Exp(rowGateReg0, rowGateReg0, fullMask);
        Select(rowGateReg0, rowGateReg0, zeroReg, causalMask);
        StoreAlign(gateAAddr + static_cast<uint32_t>(row) * kBt, rowGateReg0, fullMask);
    }
    for (uint16_t row = validRows; row < kBt; ++row) {
        StoreAlign(gateAAddr + static_cast<uint32_t>(row) * kBt, zeroReg, fullMask);
    }
}

template <bool FullChunk>
__simd_vf__ inline void Stage3APrime64VF(__ubuf__ bfloat16_t *aPrimeAddr,
                                        __ubuf__ float *aRawAddr, __ubuf__ float *gateAAddr,
                                        uint16_t validRows)
{
    constexpr uint16_t kBt = static_cast<uint16_t>(CHUNK_FWD_O_A6_BT);
    const uint16_t activeRows = FullChunk ? kBt : validRows;
    RegTensor<float> zeroReg;
    MaskReg floatMask = CreateMask<float, MaskPattern::ALL>();
    Duplicate(zeroReg, 0.0f, floatMask);

    // Keep A5's four-row register schedule; QH gating runs in a separate VF.
    {
        MaskReg lowerMask0;
        MaskReg lowerMask1;
        MaskReg lowerMask2;
        MaskReg lowerMask3;
        RegTensor<float> aRawReg0;
        RegTensor<float> aRawReg1;
        RegTensor<float> aRawReg2;
        RegTensor<float> aRawReg3;
        RegTensor<float> gateAReg0;
        RegTensor<float> gateAReg1;
        RegTensor<float> gateAReg2;
        RegTensor<float> gateAReg3;
        RegTensor<float> aPrimeReg0;
        RegTensor<float> aPrimeReg1;
        RegTensor<float> aPrimeReg2;
        RegTensor<float> aPrimeReg3;
        RegTensor<bfloat16_t> aPrimeBf16Reg0;
        RegTensor<bfloat16_t> aPrimeBf16Reg1;
        RegTensor<bfloat16_t> aPrimeBf16Reg2;
        RegTensor<bfloat16_t> aPrimeBf16Reg3;
        uint16_t rowLoop = 0;
        const uint16_t rowLoopCount = activeRows / 4U;
        const uint16_t tailLoopCount = activeRows % 4U;
        const uint16_t tailRowBase = rowLoopCount * 4U;
        uint16_t rowBase = 0;
        uint32_t rowOffset0 = 0;
        uint32_t rowOffset1 = 0;
        uint32_t rowOffset2 = 0;
        uint32_t rowOffset3 = 0;
        uint32_t lowerCount0 = 0;
        uint32_t lowerCount1 = 0;
        uint32_t lowerCount2 = 0;
        uint32_t lowerCount3 = 0;

        // Four independent rows expose parallel load/compute/store chains.
        for (rowLoop = 0; rowLoop < rowLoopCount; ++rowLoop) {
            rowBase = static_cast<uint16_t>(rowLoop * 4U);
            rowOffset0 = static_cast<uint32_t>(rowBase) * kBt;
            rowOffset1 = static_cast<uint32_t>(rowBase + 1U) * kBt;
            rowOffset2 = static_cast<uint32_t>(rowBase + 2U) * kBt;
            rowOffset3 = static_cast<uint32_t>(rowBase + 3U) * kBt;
            lowerCount0 = static_cast<uint32_t>(rowBase + 1U);
            lowerCount1 = static_cast<uint32_t>(rowBase + 2U);
            lowerCount2 = static_cast<uint32_t>(rowBase + 3U);
            lowerCount3 = static_cast<uint32_t>(rowBase + 4U);
            lowerMask0 = UpdateMask<float>(lowerCount0);
            lowerMask1 = UpdateMask<float>(lowerCount1);
            lowerMask2 = UpdateMask<float>(lowerCount2);
            lowerMask3 = UpdateMask<float>(lowerCount3);

            LoadAlign(aRawReg0, aRawAddr + rowOffset0);
            LoadAlign(aRawReg1, aRawAddr + rowOffset1);
            LoadAlign(aRawReg2, aRawAddr + rowOffset2);
            LoadAlign(aRawReg3, aRawAddr + rowOffset3);
            LoadAlign(gateAReg0, gateAAddr + rowOffset0);
            LoadAlign(gateAReg1, gateAAddr + rowOffset1);
            LoadAlign(gateAReg2, gateAAddr + rowOffset2);
            LoadAlign(gateAReg3, gateAAddr + rowOffset3);
            Select(aRawReg0, aRawReg0, zeroReg, lowerMask0);
            Mul(aPrimeReg0, aRawReg0, gateAReg0, floatMask);
            Select(aRawReg1, aRawReg1, zeroReg, lowerMask1);
            Mul(aPrimeReg1, aRawReg1, gateAReg1, floatMask);
            Select(aRawReg2, aRawReg2, zeroReg, lowerMask2);
            Mul(aPrimeReg2, aRawReg2, gateAReg2, floatMask);
            Select(aRawReg3, aRawReg3, zeroReg, lowerMask3);
            Mul(aPrimeReg3, aRawReg3, gateAReg3, floatMask);
            Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(aPrimeBf16Reg0, aPrimeReg0, floatMask);
            Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(aPrimeBf16Reg1, aPrimeReg1, floatMask);
            Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(aPrimeBf16Reg2, aPrimeReg2, floatMask);
            Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(aPrimeBf16Reg3, aPrimeReg3, floatMask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aPrimeAddr + rowOffset0, aPrimeBf16Reg0, floatMask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aPrimeAddr + rowOffset1, aPrimeBf16Reg1, floatMask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aPrimeAddr + rowOffset2, aPrimeBf16Reg2, floatMask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aPrimeAddr + rowOffset3, aPrimeBf16Reg3, floatMask);
        }

        for (rowLoop = 0; rowLoop < tailLoopCount; ++rowLoop) {
            rowBase = static_cast<uint16_t>(tailRowBase + rowLoop);
            rowOffset0 = static_cast<uint32_t>(rowBase) * kBt;
            lowerCount0 = static_cast<uint32_t>(rowBase + 1U);
            lowerMask0 = UpdateMask<float>(lowerCount0);
            LoadAlign(aRawReg0, aRawAddr + rowOffset0);
            LoadAlign(gateAReg0, gateAAddr + rowOffset0);
            Select(aRawReg0, aRawReg0, zeroReg, lowerMask0);
            Mul(aPrimeReg0, aRawReg0, gateAReg0, floatMask);
            Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(aPrimeBf16Reg0, aPrimeReg0, floatMask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aPrimeAddr + rowOffset0, aPrimeBf16Reg0, floatMask);
        }

        Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(aPrimeBf16Reg0, zeroReg, floatMask);
        const uint16_t invalidRowCount = static_cast<uint16_t>(kBt - activeRows);
        for (rowLoop = 0; rowLoop < invalidRowCount; ++rowLoop) {
            rowBase = static_cast<uint16_t>(activeRows + rowLoop);
            rowOffset0 = static_cast<uint32_t>(rowBase) * kBt;
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aPrimeAddr + rowOffset0, aPrimeBf16Reg0, floatMask);
        }
    }

}

template <bool FullChunk>
__simd_vf__ inline void Stage3OSPrime64VF(__ubuf__ float *oSAddr, __ubuf__ float *gateOAddr,
                                         uint16_t validRows)
{
    constexpr uint16_t kBt = static_cast<uint16_t>(CHUNK_FWD_O_A6_BT);
    const uint16_t activeRows = FullChunk ? kBt : validRows;
    MaskReg floatMask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zeroReg;
    Duplicate(zeroReg, 0.0f, floatMask);

    // Two-row unrolled scaling via DIST_BRC_B32 overlaps 4 independent load/mul/store chains.
    RegTensor<float> oS0, oS1, oS2, oS3;
    RegTensor<float> gate0, gate1;
    const uint16_t pairCount = activeRows / 2U;
    for (uint16_t p = 0; p < pairCount; ++p) {
        const uint16_t row0 = static_cast<uint16_t>(p * 2U);
        const uint16_t row1 = static_cast<uint16_t>(row0 + 1U);
        const uint32_t off0 = static_cast<uint32_t>(row0) * CHUNK_FWD_O_A6_V;
        const uint32_t off1 = static_cast<uint32_t>(row1) * CHUNK_FWD_O_A6_V;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(gate0, gateOAddr + row0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(gate1, gateOAddr + row1);
        LoadAlign(oS0, oSAddr + off0);
        LoadAlign(oS1, oSAddr + off0 + kBt);
        LoadAlign(oS2, oSAddr + off1);
        LoadAlign(oS3, oSAddr + off1 + kBt);
        Mul(oS0, oS0, gate0, floatMask);
        Mul(oS1, oS1, gate0, floatMask);
        Mul(oS2, oS2, gate1, floatMask);
        Mul(oS3, oS3, gate1, floatMask);
        StoreAlign(oSAddr + off0, oS0, floatMask);
        StoreAlign(oSAddr + off0 + kBt, oS1, floatMask);
        StoreAlign(oSAddr + off1, oS2, floatMask);
        StoreAlign(oSAddr + off1 + kBt, oS3, floatMask);
    }
    if ((activeRows & 1U) != 0U) {
        const uint16_t row = static_cast<uint16_t>(activeRows - 1U);
        const uint32_t off = static_cast<uint32_t>(row) * CHUNK_FWD_O_A6_V;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(gate0, gateOAddr + row);
        LoadAlign(oS0, oSAddr + off);
        LoadAlign(oS1, oSAddr + off + kBt);
        Mul(oS0, oS0, gate0, floatMask);
        Mul(oS1, oS1, gate0, floatMask);
        StoreAlign(oSAddr + off, oS0, floatMask);
        StoreAlign(oSAddr + off + kBt, oS1, floatMask);
    }

    for (uint16_t row = activeRows; row < kBt; ++row) {
        const uint32_t offset0 = static_cast<uint32_t>(row) * CHUNK_FWD_O_A6_V;
        StoreAlign(oSAddr + offset0, zeroReg, floatMask);
        StoreAlign(oSAddr + offset0 + kBt, zeroReg, floatMask);
    }
}

__simd_vf__ inline void Stage5Fuse64VF(__ubuf__ bfloat16_t *oOutAddr, __ubuf__ float *oSPrimeAddr,
                                      __ubuf__ float *oLAddr, float scale, uint16_t validRows)
{
    constexpr uint16_t kV = static_cast<uint16_t>(CHUNK_FWD_O_A6_V);
    constexpr uint16_t kBt = static_cast<uint16_t>(CHUNK_FWD_O_A6_BT);
    RegTensor<float> s0, s1, s2, s3;
    RegTensor<float> l0, l1, l2, l3;
    RegTensor<bfloat16_t> b0, b1, b2, b3;
    MaskReg floatMask = CreateMask<float, MaskPattern::ALL>();

    const uint16_t pairCount = validRows / 2U;
    for (uint16_t p = 0; p < pairCount; ++p) {
        const uint32_t off0 = static_cast<uint32_t>(p * 2U) * kV;
        const uint32_t off1 = off0 + kV;
        LoadAlign(s0, oSPrimeAddr + off0);
        LoadAlign(l0, oLAddr + off0);
        LoadAlign(s1, oSPrimeAddr + off0 + kBt);
        LoadAlign(l1, oLAddr + off0 + kBt);
        LoadAlign(s2, oSPrimeAddr + off1);
        LoadAlign(l2, oLAddr + off1);
        LoadAlign(s3, oSPrimeAddr + off1 + kBt);
        LoadAlign(l3, oLAddr + off1 + kBt);
        Add(s0, s0, l0, floatMask);
        Add(s1, s1, l1, floatMask);
        Add(s2, s2, l2, floatMask);
        Add(s3, s3, l3, floatMask);
        Muls(s0, s0, scale, floatMask);
        Muls(s1, s1, scale, floatMask);
        Muls(s2, s2, scale, floatMask);
        Muls(s3, s3, scale, floatMask);
        Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(b0, s0, floatMask);
        Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(b1, s1, floatMask);
        Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(b2, s2, floatMask);
        Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(b3, s3, floatMask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(oOutAddr + off0, b0, floatMask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(oOutAddr + off0 + kBt, b1, floatMask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(oOutAddr + off1, b2, floatMask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(oOutAddr + off1 + kBt, b3, floatMask);
    }
    if ((validRows & 1U) != 0U) {
        const uint32_t off = static_cast<uint32_t>(validRows - 1U) * kV;
        LoadAlign(s0, oSPrimeAddr + off);
        LoadAlign(l0, oLAddr + off);
        LoadAlign(s1, oSPrimeAddr + off + kBt);
        LoadAlign(l1, oLAddr + off + kBt);
        Add(s0, s0, l0, floatMask);
        Add(s1, s1, l1, floatMask);
        Muls(s0, s0, scale, floatMask);
        Muls(s1, s1, scale, floatMask);
        Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(b0, s0, floatMask);
        Cast<bfloat16_t, float, CHUNK_FWD_O_FP32_TO_B16_PACK>(b1, s1, floatMask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(oOutAddr + off, b0, floatMask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(oOutAddr + off + kBt, b1, floatMask);
    }
}

template <typename GT, bool UseExp2>
class ChunkFwdOA6VectorProcess {
public:
    static constexpr uint32_t kHeads = CHUNK_FWD_O_A6_HEAD_COUNT;
    static constexpr uint32_t bt = CHUNK_FWD_O_A6_BT;
    static constexpr uint32_t vDim = CHUNK_FWD_O_A6_V;

    __aicore__ inline ChunkFwdOA6VectorProcess(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR h, GM_ADDR g,
                                               GM_ADDR cuSeqlens, GM_ADDR chunkOffsets, GM_ADDR o, GM_ADDR workspace)
        : g_(g), cuSeqlens_(cuSeqlens), chunkOffsets_(chunkOffsets), o_(o)
    {
        (void)q;
        (void)k;
        (void)v;
        (void)h;
        (void)workspace;
    }

    __aicore__ inline void Init(const ChunkFwdOTilingData &tiling, TPipe *pipe)
    {
        tiling_ = tiling;
        gGm_.SetGlobalBuffer((__gm__ GT *)g_);
        gGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        oGm_.SetGlobalBuffer((__gm__ bfloat16_t *)o_);
        pipe->InitBuffer(ubBuf_, CHUNK_FWD_O_UB_TOTAL_BYTES);
        // Use the same absolute L1 offsets as the AIC for A-prime.
        pipe->InitBuffer(l1Buf_, CHUNK_FWD_O_L1_TOTAL_BYTES);
        for (uint32_t slot = 0; slot < kHeads; ++slot) {
            gReady_[slot] = pipe->AllocEventID<HardEvent::MTE2_V>();
            gFree_[slot] = pipe->AllocEventID<HardEvent::V_MTE2>();
            SetFlag<HardEvent::V_MTE2>(gFree_[slot]);
        }
        for (uint32_t buf = 0; buf < CHUNK_FWD_O_UB_APRIME_PINGPONG; ++buf) {
            aPrimeFree_[buf] = pipe->AllocEventID<HardEvent::MTE3_V>();
            SetFlag<HardEvent::MTE3_V>(aPrimeFree_[buf]);
        }
        aPrimeReady_ = pipe->AllocEventID<HardEvent::V_MTE3>();
        oReady_ = pipe->AllocEventID<HardEvent::V_MTE3>();
    }

    __aicore__ inline void Process(uint32_t coreIdx, uint32_t coreNum)
    {
        const uint32_t headGroupNum = ChunkFwdOHeadGroupNum(tiling_);
        const uint32_t groupTaskNum = static_cast<uint32_t>(tiling_.chunkNum) * headGroupNum;
        for (uint32_t task = coreIdx; task < groupTaskNum; task += coreNum) {
            ChunkFwdOChunkLoc loc;
            ChunkFwdOResolveChunkLoc(cuSeqlens_, chunkOffsets_, tiling_, task / headGroupNum, loc);
            if (loc.chunkLen == 0U) {
                continue;
            }
            const int64_t hvBase = static_cast<int64_t>(task % headGroupNum) * tiling_.taskGroupSize;
            const int64_t remaining = tiling_.vNumHead - hvBase;
            const uint32_t count = static_cast<uint32_t>(remaining < tiling_.taskGroupSize ?
                                                         remaining : tiling_.taskGroupSize);
            // Prefetch all g vectors upfront so MTE2 runs ahead of Stage 1+3.
            for (uint32_t slot = 0; slot < count; ++slot) {
                WaitFlag<HardEvent::V_MTE2>(gFree_[slot]);
                LoadStage1G(loc, hvBase + slot, slot);
                SetFlag<HardEvent::MTE2_V>(gReady_[slot]);
            }
            // Interleave Stage 1 and Stage 3 per head: reuses a single 16 KiB gateA
            // slot and publishes APRIME_READY[0] up to 4x earlier for AIC Stage 4.
            for (uint32_t slot = 0; slot < count; ++slot) {
                WaitFlag<HardEvent::MTE2_V>(gReady_[slot]);
                auto gateO = ubBuf_.GetWithOffset<float>(bt, ChunkFwdOGateOOffset(slot));
                auto gateA = ubBuf_.GetWithOffset<float>(bt * bt, ChunkFwdOGateAOffset(slot));
                auto g = ubBuf_.GetWithOffset<GT>(bt, ChunkFwdOGScratchOffset(slot));
                auto gClean = ubBuf_.GetWithOffset<float>(bt, ChunkFwdOGCleanOffset());
                AscendC::VF_CALL<Stage1Gate64VF<GT, UseExp2>>(
                    reinterpret_cast<__ubuf__ float *>(gateA.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(gateO.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ GT *>(g.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(gClean.GetPhyAddr()),
                    static_cast<uint16_t>(loc.chunkLen));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(gFree_[slot]);
                if (loc.chunkLen == bt) {
                    ProcessStage3<true>(loc, hvBase, slot);
                } else {
                    ProcessStage3<false>(loc, hvBase, slot);
                }
            }
            for (uint32_t slot = 0; slot < count; ++slot) {
                auto os = ubBuf_.GetWithOffset<float>(bt * vDim, ChunkFwdOOsPrimeOffset(slot));
                auto ol = ubBuf_.GetWithOffset<float>(bt * vDim, ChunkFwdOOlOffset(slot));
                auto out = ubBuf_.GetWithOffset<bfloat16_t>(bt * vDim, ChunkFwdOOlOffset(slot));
                AscendC::CrossCoreWaitFlag<0x4, PIPE_V>(CHUNK_FWD_O_OL_READY + slot);
                PipeBarrier<PIPE_V>();
                AscendC::VF_CALL<Stage5Fuse64VF>(
                    reinterpret_cast<__ubuf__ bfloat16_t *>(out.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(os.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(ol.GetPhyAddr()), tiling_.scale,
                    static_cast<uint16_t>(loc.chunkLen));
                SetFlag<HardEvent::V_MTE3>(oReady_);
                WaitFlag<HardEvent::V_MTE3>(oReady_);
                DataCopyExtParams params{static_cast<uint16_t>(loc.chunkLen), vDim * sizeof(bfloat16_t), 0,
                    static_cast<uint32_t>((tiling_.vNumHead - 1) * vDim * sizeof(bfloat16_t)), 0};
                DataCopyPad(oGm_[ChunkFwdOOOffset(tiling_, loc, hvBase + slot)], out, params);
            }
            AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(CHUNK_FWD_O_ROUND_DONE);
        }
        for (uint32_t slot = 0; slot < kHeads; ++slot) {
            WaitFlag<HardEvent::V_MTE2>(gFree_[slot]);
        }
        for (uint32_t buf = 0; buf < CHUNK_FWD_O_UB_APRIME_PINGPONG; ++buf) {
            WaitFlag<HardEvent::MTE3_V>(aPrimeFree_[buf]);
        }
    }

private:
    template <bool FullChunk>
    __aicore__ inline void ProcessStage3(const ChunkFwdOChunkLoc &loc, int64_t hvBase, uint32_t slot)
    {
        const int64_t hv = hvBase + static_cast<int64_t>(slot);
        const int64_t hk = hv / tiling_.hvPerHk;
        const int64_t firstHvForHk = hk * tiling_.hvPerHk;
        const int64_t firstHvInGroup = firstHvForHk < hvBase ? hvBase : firstHvForHk;
        const uint32_t qkSlot = static_cast<uint32_t>(firstHvInGroup - hvBase);
        const bool isFirstInHk = hv == firstHvInGroup;
        const uint32_t aPrimeBufIdx = slot & 1U;

        auto gateO = ubBuf_.GetWithOffset<float>(bt, ChunkFwdOGateOOffset(slot));
        auto gateA = ubBuf_.GetWithOffset<float>(bt * bt, ChunkFwdOGateAOffset(slot));
        auto raw = ubBuf_.GetWithOffset<float>(bt * bt, ChunkFwdOARawOffset(qkSlot));
        auto os = ubBuf_.GetWithOffset<float>(bt * vDim, ChunkFwdOOsPrimeOffset(slot));
        auto aPrime = ubBuf_.GetWithOffset<bfloat16_t>(bt * bt, ChunkFwdOAPrimeBf16Offset(aPrimeBufIdx));
        if (isFirstInHk) {
            AscendC::CrossCoreWaitFlag<0x4, PIPE_V>(CHUNK_FWD_O_ARAW_READY + qkSlot);
        }
        WaitFlag<HardEvent::MTE3_V>(aPrimeFree_[aPrimeBufIdx]);
        AscendC::VF_CALL<Stage3APrime64VF<FullChunk>>(
            reinterpret_cast<__ubuf__ bfloat16_t *>(aPrime.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(raw.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(gateA.GetPhyAddr()), static_cast<uint16_t>(loc.chunkLen));
        // Drain PIPE_V reads of single-slot gateA before the next head's Stage1Gate64VF
        // overwrites gateA/gClean under --cce-auto-sync=off.
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(aPrimeReady_);
        WaitFlag<HardEvent::V_MTE3>(aPrimeReady_);
        auto l1 = l1Buf_.GetWithOffset<bfloat16_t>(bt * bt, ChunkFwdOL1APrimeOffset(slot));
        DataCopyParams params{bt, 1, bt / 16U - 1U, 0};
        for (uint32_t col = 0; col < bt / 16U; ++col) {
            DataCopy(l1[col * bt * 16U], aPrime[col * 16U], params);
        }
        SetFlag<HardEvent::MTE3_V>(aPrimeFree_[aPrimeBufIdx]);
        AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(CHUNK_FWD_O_APRIME_READY + slot);
        AscendC::CrossCoreWaitFlag<0x4, PIPE_V>(CHUNK_FWD_O_OSRAW_READY + slot);
        AscendC::VF_CALL<Stage3OSPrime64VF<FullChunk>>(
            reinterpret_cast<__ubuf__ float *>(os.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(gateO.GetPhyAddr()), static_cast<uint16_t>(loc.chunkLen));
    }

    __aicore__ inline void LoadStage1G(const ChunkFwdOChunkLoc &loc, int64_t hv, uint32_t streamSlot)
    {
        const int64_t gOffset = ChunkFwdOGOffset(tiling_, loc, hv);
        const uint32_t bt = static_cast<uint32_t>(CHUNK_FWD_O_A6_BT);
        const uint32_t gScratchOff = ChunkFwdOGScratchOffset(streamSlot);

        if constexpr (std::is_same<GT, float>::value) {
            LocalTensor<float> gFp32 = ubBuf_.GetWithOffset<float>(bt, gScratchOff);
            DataCopyPad(gFp32, gGm_[gOffset],
                        {1, static_cast<uint32_t>(loc.chunkLen * sizeof(GT)), 0, 0, 0},
                        {false, 0, 0, 0});
        } else {
            LocalTensor<GT> gLocal = ubBuf_.GetWithOffset<GT>(bt, gScratchOff);
            DataCopyPad(gLocal, gGm_[gOffset],
                        {1, static_cast<uint32_t>(loc.chunkLen * sizeof(GT)), 0, 0, 0},
                        {false, 0, 0, 0});
        }
    }


    GM_ADDR g_;
    GM_ADDR cuSeqlens_;
    GM_ADDR chunkOffsets_;
    GM_ADDR o_;
    ChunkFwdOTilingData tiling_{};
    TBuf<TPosition::VECCALC> ubBuf_;
    TBuf<TPosition::A1> l1Buf_;
    GlobalTensor<GT> gGm_;
    GlobalTensor<bfloat16_t> oGm_;
    TEventID gReady_[kHeads];
    TEventID gFree_[kHeads];
    TEventID aPrimeFree_[CHUNK_FWD_O_UB_APRIME_PINGPONG];
    TEventID aPrimeReady_;
    TEventID oReady_;
};

} // namespace GDN

#endif // CHUNK_FWD_O_ARCH92_VECTOR_H
