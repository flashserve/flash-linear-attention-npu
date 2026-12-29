/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * AIV (Vector) stages for Chunk-32 FlashKdaFwd (Atlas A2/A3, DAV_2201):
 *   Each AIV owns one full value-head stream (AIV0=Stream 0, AIV1=Stream 1 in dual mode),
 *   keeping the full [128, 128] FP32 recurrent state (64 KiB) resident in UB:
 *     - Zero q_norm/k_norm GM round-trip and zero NormDone/NormGo cross-core sync
 *     - 2-level 8x4 blocked prefix scan for 32-row gate cumsum
 *     - GateKey=0: single-anchor 2-Exp factor reuse (6 factors, 16-row double-buffered Q/K)
 *     - GateKey=1: 2-block 16x16 safe factorization for unbounded softplus/precomputed gates
 *     - S2: Full FP32 exact 32x32 unit-lower-triangular inversion in UB (SolveScore32Fast)
 *     - S6: Double-buffered FP32 state update H = exp(g_last)*H + deltaH -> H_bf16
 */
#pragma once
#include "../flash_kda_fwd_struct.h"

#if defined(__DAV_C220_VEC__)
#include "kernel_operator.h"

namespace FlashKdaFwdArch22 {

template <AscendC::HardEvent Ev>
__aicore__ inline void SyncVecPipe()
{
    AscendC::SetFlag<Ev>(EVENT_ID7);
    AscendC::WaitFlag<Ev>(EVENT_ID7);
}

// Direct DAV_2201 CCE vector intrinsics: eliminate per-call MOVEMASK spam & MOV CTRL counter-mode flushes!
__aicore__ inline void SetMask64()
{
    set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
}
__aicore__ inline void SetMask32()
{
    set_vector_mask(0x0ULL, 0x00000000FFFFFFFFULL);
}
__aicore__ inline void SetMask16()
{
    set_vector_mask(0x0ULL, 0x000000000000FFFFULL);
}

__aicore__ inline __ubuf__ float *UbF32(AscendC::LocalTensor<float> t)
{
    return reinterpret_cast<__ubuf__ float *>(t.GetPhyAddr());
}
__aicore__ inline __ubuf__ bfloat16_t *UbBf16(AscendC::LocalTensor<bfloat16_t> t)
{
    return reinterpret_cast<__ubuf__ bfloat16_t *>(t.GetPhyAddr());
}
__aicore__ inline __ubuf__ uint32_t *UbU32(AscendC::LocalTensor<float> t)
{
    return reinterpret_cast<__ubuf__ uint32_t *>(t.GetPhyAddr());
}

__aicore__ inline void VAdd(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, AscendC::LocalTensor<float> b,
                            uint8_t rep, uint16_t db = 1, uint16_t s0b = 1, uint16_t s1b = 1, uint8_t dr = 8,
                            uint8_t s0r = 8, uint8_t s1r = 8)
{
    vadd(UbF32(d), UbF32(a), UbF32(b), rep, db, s0b, s1b, dr, s0r, s1r);
}
__aicore__ inline void VSub(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, AscendC::LocalTensor<float> b,
                            uint8_t rep, uint16_t db = 1, uint16_t s0b = 1, uint16_t s1b = 1, uint8_t dr = 8,
                            uint8_t s0r = 8, uint8_t s1r = 8)
{
    vsub(UbF32(d), UbF32(a), UbF32(b), rep, db, s0b, s1b, dr, s0r, s1r);
}
__aicore__ inline void VAbs(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, uint8_t rep, uint16_t db = 1,
                            uint16_t sb = 1, uint8_t dr = 8, uint8_t sr = 8)
{
    vabs(UbF32(d), UbF32(a), rep, db, sb, dr, sr);
}
__aicore__ inline void VMax(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, AscendC::LocalTensor<float> b,
                            uint8_t rep, uint16_t db = 1, uint16_t s0b = 1, uint16_t s1b = 1, uint8_t dr = 8,
                            uint8_t s0r = 8, uint8_t s1r = 8)
{
    vmax(UbF32(d), UbF32(a), UbF32(b), rep, db, s0b, s1b, dr, s0r, s1r);
}
__aicore__ inline void VMul(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, AscendC::LocalTensor<float> b,
                            uint8_t rep, uint16_t db = 1, uint16_t s0b = 1, uint16_t s1b = 1, uint8_t dr = 8,
                            uint8_t s0r = 8, uint8_t s1r = 8)
{
    vmul(UbF32(d), UbF32(a), UbF32(b), rep, db, s0b, s1b, dr, s0r, s1r);
}
__aicore__ inline void VDiv(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, AscendC::LocalTensor<float> b,
                            uint8_t rep, uint16_t db = 1, uint16_t s0b = 1, uint16_t s1b = 1, uint8_t dr = 8,
                            uint8_t s0r = 8, uint8_t s1r = 8)
{
    vdiv(UbF32(d), UbF32(a), UbF32(b), rep, db, s0b, s1b, dr, s0r, s1r);
}
__aicore__ inline void VAdds(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, float s, uint8_t rep,
                             uint16_t db = 1, uint16_t sb = 1, uint8_t dr = 8, uint8_t sr = 8)
{
    vadds(UbF32(d), UbF32(a), s, rep, db, sb, dr, sr);
}
__aicore__ inline void VMuls(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, float s, uint8_t rep,
                             uint16_t db = 1, uint16_t sb = 1, uint8_t dr = 8, uint8_t sr = 8)
{
    vmuls(UbF32(d), UbF32(a), s, rep, db, sb, dr, sr);
}
__aicore__ inline void VExp(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, uint8_t rep, uint16_t db = 1,
                            uint16_t sb = 1, uint8_t dr = 8, uint8_t sr = 8)
{
    vexp(UbF32(d), UbF32(a), rep, db, sb, dr, sr);
}
__aicore__ inline void VRec(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, uint8_t rep, uint16_t db = 1,
                            uint16_t sb = 1, uint8_t dr = 8, uint8_t sr = 8)
{
    vrec(UbF32(d), UbF32(a), rep, db, sb, dr, sr);
}
__aicore__ inline void VSqrt(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, uint8_t rep, uint16_t db = 1,
                             uint16_t sb = 1, uint8_t dr = 8, uint8_t sr = 8)
{
    vsqrt(UbF32(d), UbF32(a), rep, db, sb, dr, sr);
}
__aicore__ inline void VCastBf2F32(AscendC::LocalTensor<float> d, AscendC::LocalTensor<bfloat16_t> a, uint8_t rep)
{
    vconv_bf162f32(UbF32(d), UbBf16(a), rep, 1, 1, 8, 4);
}
__aicore__ inline void VCastF32ToBf(AscendC::LocalTensor<bfloat16_t> d, AscendC::LocalTensor<float> a, uint8_t rep)
{
    vconv_f322bf16r(UbBf16(d), UbF32(a), rep, 1, 1, 4, 8);
}
__aicore__ inline void VBrcb(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, uint8_t rep)
{
    vbrcb(UbU32(d), UbU32(a), 1, 8, rep);
}
__aicore__ inline void VCadd(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, uint8_t rep,
                             uint16_t sr = 16)
{
    vcadd(UbF32(d), UbF32(a), rep, 1, 1, sr, 0);
}
__aicore__ inline void VCopyU32(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, uint8_t rep,
                                uint8_t dr = 8, uint8_t sr = 8)
{
    vcopy(UbU32(d), UbU32(a), rep, 1, 1, dr, sr);
}
__aicore__ inline void SetCmpMaskDirect(AscendC::LocalTensor<float> scalar8Ub)
{
    set_cmpmask(UbF32(scalar8Ub));
}
__aicore__ inline void VSelScalar(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a,
                                  AscendC::LocalTensor<uint8_t> selMask, uint8_t rep)
{
    vsel(UbF32(d), UbF32(a), reinterpret_cast<__ubuf__ void *>(selMask.GetPhyAddr()), rep, 1, 1, 1, 8, 8, 8, 1);
}
__aicore__ inline void VMla(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> a, AscendC::LocalTensor<float> b,
                            uint8_t rep, uint16_t db = 1, uint16_t s0b = 1, uint16_t s1b = 1, uint8_t dr = 8,
                            uint8_t s0r = 8, uint8_t s1r = 8)
{
    vmla(UbF32(d), UbF32(a), UbF32(b), rep, db, s0b, s1b, dr, s0r, s1r);
}
__aicore__ inline void VDupF32(AscendC::LocalTensor<float> d, float s, uint8_t rep, uint16_t db = 1, uint8_t dr = 8)
{
    vector_dup(UbF32(d), s, rep, db, 1, dr, 0);
}
__aicore__ inline void VGatherU32(AscendC::LocalTensor<float> d, AscendC::LocalTensor<float> s,
                                  AscendC::LocalTensor<uint32_t> idx, uint8_t rep, uint16_t dr = 8)
{
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s.GetPhyAddr()));
    vgather(UbU32(d), reinterpret_cast<__ubuf__ uint32_t *>(idx.GetPhyAddr()), baseAddr, dr, rep);
}

struct FlashKdaFwdPtrs {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR g;
    GM_ADDR beta;
    GM_ADDR initialState;
    GM_ADDR aLog;
    GM_ADDR dtBias;
    GM_ADDR attnOut;
    GM_ADDR finalState;
    GM_ADDR chunkStates;
    GM_ADDR aqk;
    GM_ADDR akk;
    GM_ADDR w;
    GM_ADDR u;
    GM_ADDR qg;
    GM_ADDR kg;
    GM_ADDR vNew;
    GM_ADDR gCumsum;
    GM_ADDR qNorm;
    GM_ADDR qRstd;
    GM_ADDR kNorm;
    GM_ADDR kRstd;
    GM_ADDR betaAct;
};

__aicore__ inline float ReadGmF32(__gm__ float *ptr)
{
    uint32_t bits = AscendC::ReadGmByPassDCache<uint32_t>(reinterpret_cast<__gm__ uint32_t *>(ptr));
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = bits;
    return cvt.f;
}

template <typename T>
__aicore__ inline void CopyGmToUb32B(AscendC::LocalTensor<T> dst, __gm__ T *src, uint16_t bursts, uint16_t blocks,
                                     uint16_t srcGap = 0, uint16_t dstGap = 0)
{
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(dst.GetPhyAddr()), reinterpret_cast<__gm__ void *>(src), 0,
                    bursts, blocks, srcGap, dstGap);
}

template <typename T>
__aicore__ inline void CopyUbToGm32B(__gm__ T *dst, AscendC::LocalTensor<T> src, uint16_t bursts, uint16_t blocks,
                                     uint16_t srcGap = 0, uint16_t dstGap = 0)
{
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst), reinterpret_cast<__ubuf__ void *>(src.GetPhyAddr()), 0,
                    bursts, blocks, srcGap, dstGap);
}

template <typename T>
__aicore__ inline void StridedLoad2D(AscendC::LocalTensor<T> dstUb, __gm__ T *srcBase, uint32_t rows, uint32_t cols,
                                     uint64_t rowStrideElems)
{
    if (__builtin_expect(rows == 0, false)) {
        return;
    }
    const uint32_t rowBytes = cols * sizeof(T);
    const uint64_t gapBytes = (rowStrideElems - cols) * sizeof(T);
    const uint16_t blocks = static_cast<uint16_t>(rowBytes / 32U);
    if (gapBytes == 0) {
        CopyGmToUb32B(dstUb, srcBase, 1, static_cast<uint16_t>(blocks * rows));
    } else if (__builtin_expect((gapBytes & 31ULL) == 0 && (gapBytes >> 5) <= 65535ULL, true)) {
        const uint16_t gap = static_cast<uint16_t>(gapBytes >> 5);
        CopyGmToUb32B(dstUb, srcBase, static_cast<uint16_t>(rows), blocks, gap, 0);
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            CopyGmToUb32B(dstUb[r * cols], srcBase + r * rowStrideElems, 1, blocks);
        }
    }
}

template <typename T>
__aicore__ inline void StridedStore2D(__gm__ T *dstBase, AscendC::LocalTensor<T> srcUb, uint32_t rows, uint32_t cols,
                                      uint64_t rowStrideElems)
{
    if (__builtin_expect(rows == 0, false)) {
        return;
    }
    const uint32_t rowBytes = cols * sizeof(T);
    const uint64_t gapBytes = (rowStrideElems - cols) * sizeof(T);
    const uint16_t blocks = static_cast<uint16_t>(rowBytes / 32U);
    if (gapBytes == 0) {
        CopyUbToGm32B(dstBase, srcUb, 1, static_cast<uint16_t>(blocks * rows));
    } else if (__builtin_expect((gapBytes & 31ULL) == 0 && (gapBytes >> 5) <= 65535ULL, true)) {
        const uint16_t gap = static_cast<uint16_t>(gapBytes >> 5);
        CopyUbToGm32B(dstBase, srcUb, static_cast<uint16_t>(rows), blocks, 0, gap);
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            CopyUbToGm32B(dstBase + r * rowStrideElems, srcUb[r * cols], 1, blocks);
        }
    }
}

class FlashKdaFwdVec {
public:
    template <uint32_t SaveKey>
    __aicore__ inline void Init(AscendC::TPipe &pipe, uint32_t subIdx, const FlashKdaFwdTiling &t,
                                GM_ADDR coreBase = nullptr)
    {
        subIdx_ = subIdx;
        // Precompute fast strided load gaps once per kernel (avoids per-task 64-bit arithmetic on C3!)
        qGapOk_ =
            (((t.qStrideT - kHeadDim) * 2ULL) & 31ULL) == 0ULL && (((t.qStrideT - kHeadDim) * 2ULL) >> 5) <= 65535ULL;
        kGapOk_ =
            (((t.kStrideT - kHeadDim) * 2ULL) & 31ULL) == 0ULL && (((t.kStrideT - kHeadDim) * 2ULL) >> 5) <= 65535ULL;
        vGapOk_ =
            (((t.vStrideT - kHeadDim) * 2ULL) & 31ULL) == 0ULL && (((t.vStrideT - kHeadDim) * 2ULL) >> 5) <= 65535ULL;
        qGap_ = static_cast<uint16_t>(((t.qStrideT - kHeadDim) * 2ULL) >> 5);
        kGap_ = static_cast<uint16_t>(((t.kStrideT - kHeadDim) * 2ULL) >> 5);
        vGap_ = static_cast<uint16_t>(((t.vStrideT - kHeadDim) * 2ULL) >> 5);
        const uint64_t gStrideT = (t.layout == kLayoutNTD) ? uint64_t(kHeadDim) : uint64_t(t.HV) * kHeadDim;
        gStrideT_ = gStrideT;
        gStrideB_ = uint64_t(t.S) * gStrideT;
        betaStrideB_ = uint64_t(t.S) * t.HV;
        gGapOk_ = (((gStrideT - kHeadDim) * 4ULL) & 31ULL) == 0ULL && (((gStrideT - kHeadDim) * 4ULL) >> 5) <= 65535ULL;
        gGap_ = static_cast<uint16_t>(((gStrideT - kHeadDim) * 4ULL) >> 5);
        // 192 KiB total UB:
        //   [0, 64) KiB     : H_fp32 [128, 128] FP32 (resident full state for this AIV's stream)
        //   [64, 74) KiB    : Resident metadata (4-slot GLast & BetaEff, bitmasks, gather tables, Brcb32)
        //   [74, 192) KiB   : 118 KiB stage scratch (S0 / S2 / S4 / S6)
        pipe.InitBuffer(ubBuf_, 192 * kKiB);
        ubF32_ = ubBuf_.Get<float>();
        ubBf16_ = ubBuf_.Get<bfloat16_t>();
        ubU32_ = ubBuf_.Get<uint32_t>();

        auto gBeta32 = GatherBeta32Ub();
        auto lowerTri = LowerTriU32Ub();
        auto strictLowerRow = StrictLowerRowU32Ub();
        auto nonDiag32 = NonDiag32U32Ub();

        for (uint32_t i = 0; i < kChunk; ++i) {
            gBeta32.SetValue(i, i * 32U);
            lowerTri.SetValue(i, (i + 1U == kChunk) ? 0xFFFFFFFFU : ((1U << (i + 1U)) - 1U));
            strictLowerRow.SetValue(i, (i == 0U) ? 0U : ((1U << i) - 1U));
            nonDiag32.SetValue(i, ~(1U << i));
        }
        if (__builtin_expect(t.betaIsFp32 == 0U || t.layout == kLayoutNTD, false)) {
            auto gBeta64 = GatherBeta64Ub();
            for (uint32_t i = 0; i < kChunk; ++i) {
                gBeta64.SetValue(i, i * 64U);
            }
        }
        if (__builtin_expect(
                t.stateVFirst != 0U && ((t.outputMask & kOutBitFinalState) != 0U || t.hasInitialState != 0U), false)) {
            auto stateCols = StateCol512Ub();
            for (uint32_t i = 0; i < 64U; ++i) {
                stateCols.SetValue(i, i * 512U);
            }
        }
        exactTablesReady_ = false;
        hSpecMte3Pending_ = false;
        if (t.betaIsFp32 != 0U && t.layout != kLayoutNTD && t.HV <= 64U) {
            auto gStride = GatherBetaStrideUb();
            for (uint32_t i = 0; i < kChunk; ++i) {
                gStride.SetValue(i, i * t.HV * 4U);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

        AscendC::Duplicate<float>(Zeros8Ub(), 0.0F, 8U);
        AscendC::Duplicate<float>(Ones8Ub(), 1.0F, 8U);
        AscendC::Duplicate<float>(BetaWork64Ub(), 0.0F, 64U);
        AscendC::Duplicate<float>(OnesScaleQK64Ub()[0], t.scale, 32U);
        AscendC::Duplicate<float>(OnesScaleQK64Ub()[32], 1.0F, 32U);
        if constexpr (SaveKey == 0) {
            if (coreBase != nullptr && subIdx == 0U) {
                // Vector-zero 512B + write only 16 diagonal BF16 1.0 entries (replaces 256 scalar UB writes!)
                SetMask64();
                VDupF32(ubF32_[74 * kKiB / 4], 0.0F, 2U);
                SyncVecPipe<AscendC::HardEvent::V_S>();
                auto eyeU16 = ubBuf_.Get<uint16_t>()[74 * kKiB / 2];
                for (uint32_t r = 0; r < 16U; ++r) {
                    eyeU16.SetValue(r * 17U, 0x3F80U);
                }
                SyncVecPipe<AscendC::HardEvent::S_MTE3>();
                CopyUbToGm32B(reinterpret_cast<__gm__ uint16_t *>(coreBase + kWsEye16Off), eyeU16, 1, 16);
                SyncVecPipe<AscendC::HardEvent::MTE3_S>();
            }
        }
        s0Mte3Pending_ = false;
        s2Mte3Pending_ = false;
        s6Mte3Pending_ = false;
        s6MidMte3Pending_ = false;
        s6HighMte3Pending_ = false;
        gateBetaPrefetched_ = false;
        betaPrefetched_ = false;
        lastHv_ = kInvalidHead;
        cachedSeqId_ = kInvalidHead;
        cachedHk_ = kInvalidHead;
        cachedHv_ = kInvalidHead;
        smallHeadCacheReady_ = false;
        betaHvBase_ = 0U;
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Lazy-init NonDiag40U32Ub + PackedLowerIdxUb (616 scalar UB writes) ONLY when exact FP32 32x32 solve is invoked!
    __aicore__ __attribute__((noinline)) void EnsureExactSolveTables()
    {
        if (__builtin_expect(exactTablesReady_, true)) {
            return;
        }
        auto nonDiag40 = NonDiag40U32Ub();
        for (uint32_t w = 0; w < 40U; ++w) {
            nonDiag40.SetValue(w, 0xFFFFFFFFU);
        }
        for (uint32_t r = 0; r < kChunk; ++r) {
            const uint32_t bit = r * 40U + r;
            nonDiag40.SetValue(bit >> 5, nonDiag40.GetValue(bit >> 5) & ~(1U << (bit & 31U)));
        }
        auto packIdx = PackedLowerIdxUb();
        uint32_t pos = 0U;
        for (uint32_t k = 0U; k + 1U < kChunk; ++k) {
            for (uint32_t i = k + 1U; i < kChunk; ++i) {
                packIdx.SetValue(pos++, (i * kChunk + k) * static_cast<uint32_t>(sizeof(float)));
            }
        }
        while (pos < 512U) {
            packIdx.SetValue(pos++, 0U);
        }
        SyncVecPipe<AscendC::HardEvent::S_V>();
        exactTablesReady_ = true;
    }

    // Resident UB views [0, 74) KiB (bank-group staggered!)
    __aicore__ inline AscendC::LocalTensor<float> StateUb()
    {
        return ubF32_[0];
    } // 64 KiB (BG0)
    __aicore__ inline AscendC::LocalTensor<float> DtBiasUb()
    {
        return ubF32_[(64 * kKiB + 256) / 4];
    }                                                                    // 512 B (BG1)
    __aicore__ inline AscendC::LocalTensor<float> GLastUb(uint32_t slot) // 512 B x 5 (slot 4 @ 72.25 KiB)
    {
        return (slot < 4U) ? ubF32_[(64 * kKiB + 768 + slot * 512) / 4] : ubF32_[(72 * kKiB + 256) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<float> BetaEffUb(uint32_t slot) // 128 B x 5 (slot 4 @ 72.75 KiB)
    {
        return (slot < 4U) ? ubF32_[(66 * kKiB + 768 + slot * 128) / 4] : ubF32_[(72 * kKiB + 768) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<uint32_t> GatherBeta32Ub()
    {
        return ubU32_[(67 * kKiB + 256) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<uint32_t> GatherBeta64Ub()
    {
        return ubU32_[(67 * kKiB + 384) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<uint32_t> GatherBetaStrideUb()
    {
        return ubU32_[(67 * kKiB + 512) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<uint32_t> LowerTriU32Ub()
    {
        return ubU32_[(67 * kKiB + 640) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<uint32_t> StrictLowerRowU32Ub()
    {
        return ubU32_[(67 * kKiB + 768) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<uint8_t> LowerTriU8Ub()
    {
        return ubBuf_.Get<uint8_t>()[67 * kKiB + 640];
    }
    __aicore__ inline AscendC::LocalTensor<uint8_t> StrictLowerRowU8Ub()
    {
        return ubBuf_.Get<uint8_t>()[67 * kKiB + 768];
    }
    __aicore__ inline AscendC::LocalTensor<uint32_t> NonDiag32U32Ub()
    {
        return ubU32_[(67 * kKiB + 896) / 4];
    } // 128 B (bit r of row r = 0, others = 1)
    __aicore__ inline AscendC::LocalTensor<uint8_t> NonDiag32U8Ub()
    {
        return ubBuf_.Get<uint8_t>()[67 * kKiB + 896];
    }
    __aicore__ inline AscendC::LocalTensor<float> Zeros8Ub()
    {
        return ubF32_[(68 * kKiB + 128) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<float> Ones8Ub()
    {
        return ubF32_[(68 * kKiB + 160) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<float> ALogTmpUb()
    {
        return ubF32_[(68 * kKiB + 192) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<float> OnesScaleQK64Ub()
    {
        return ubF32_[(68 * kKiB + 256) / 4];
    } // 64 FP32 (32 Q + 32 K)
    __aicore__ inline AscendC::LocalTensor<float> OnesScaleQK32Ub()
    {
        return ubF32_[(68 * kKiB + 320) / 4];
    } // 32 FP32 (16 Q + 16 K, overlaps [16..47]!)
    __aicore__ inline AscendC::LocalTensor<float> OnesScaleQUb()
    {
        return ubF32_[(68 * kKiB + 256) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<float> OnesScaleKUb()
    {
        return ubF32_[(68 * kKiB + 384) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<uint32_t> StateCol512Ub()
    {
        return ubU32_[(68 * kKiB + 512) / 4];
    }
    __aicore__ inline AscendC::LocalTensor<float> Brcb32Ub()
    {
        return ubF32_[(68 * kKiB + 768) / 4];
    } // 1 KiB (BG3)
    __aicore__ inline AscendC::LocalTensor<uint32_t> PackedLowerIdxUb()
    {
        return ubU32_[70 * kKiB / 4];
    } // 2 KiB (512 uint32)
    __aicore__ inline AscendC::LocalTensor<uint32_t> NonDiag40U32Ub()
    {
        return ubU32_[72 * kKiB / 4];
    } // 160 B (40 uint32)
    __aicore__ inline AscendC::LocalTensor<uint8_t> NonDiag40U8Ub()
    {
        return ubBuf_.Get<uint8_t>()[72 * kKiB];
    }
    __aicore__ inline AscendC::LocalTensor<float> BetaWork64Ub()
    {
        return ubF32_[(73 * kKiB + 512) / 4];
    } // 256 B (upper 32 zeroed once!)

    __aicore__ inline void DrainPendingMte3()
    {
        if (s0Mte3Pending_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            s0Mte3Pending_ = false;
        }
        if (s2Mte3Pending_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            s2Mte3Pending_ = false;
        }
        if (s6Mte3Pending_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            s6Mte3Pending_ = false;
        }
        if (s6MidMte3Pending_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            s6MidMte3Pending_ = false;
        }
        if (s6HighMte3Pending_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            s6HighMte3Pending_ = false;
        }
        if (hSpecMte3Pending_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            hSpecMte3Pending_ = false;
        }
        if (gateBetaPrefetched_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
            gateBetaPrefetched_ = false;
            betaPrefetched_ = false;
        }
    }

    __aicore__ inline void FlushS0Mte3ForPublish()
    {
        SyncVecPipe<AscendC::HardEvent::MTE3_S>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        if (s0Mte3Pending_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            s0Mte3Pending_ = false;
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void EnsureStreamBase(uint32_t seqId, uint32_t hk, uint32_t hv, const FlashKdaFwdTiling &t,
                                            const FlashKdaFwdPtrs &ptrs)
    {
        if (__builtin_expect(seqId == cachedSeqId_ && hk == cachedHk_ && hv == cachedHv_, true)) {
            return;
        }
        cachedSeqId_ = seqId;
        cachedHk_ = hk;
        cachedHv_ = hv;
        const bool isBshd = (t.layout < kLayoutTND);
        qHeadBase_ = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.q) + (isBshd ? uint64_t(seqId) * t.qStrideB : 0ULL) +
                     uint64_t(hk) * t.qStrideH;
        kHeadBase_ = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.k) + (isBshd ? uint64_t(seqId) * t.kStrideB : 0ULL) +
                     uint64_t(hk) * t.kStrideH;
        vHeadBase_ = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.v) + (isBshd ? uint64_t(seqId) * t.vStrideB : 0ULL) +
                     uint64_t(hv) * t.vStrideH;
        const uint64_t gHeadOff = (t.layout == kLayoutNTD) ?
                                      (uint64_t(hv) * t.T * kHeadDim) :
                                      ((isBshd ? uint64_t(seqId) * gStrideB_ : 0ULL) + uint64_t(hv) * kHeadDim);
        gHeadBase_ = reinterpret_cast<__gm__ float *>(ptrs.g) + gHeadOff;
        betaHeadBase_ = reinterpret_cast<__gm__ float *>(ptrs.beta) + (isBshd ? uint64_t(seqId) * betaStrideB_ : 0ULL);
    }

    // Path B Producer AIV multi-head UB cache ([50, 62) KiB, <= 24 heads): eliminates per-chunk GM aLog/dtBias
    // reload + S_V/V_S/MTE2_V stalls when Producer AIV alternates across heads on every chunk!
    static constexpr uint32_t kSmallMaxCachedHeads = 24U;
    __aicore__ inline void PreloadSmallBhHeadParams(const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        if (t.HV == 0U || t.HV > kSmallMaxCachedHeads) {
            return;
        }
        auto cacheUb = ubF32_[50 * kKiB / 4]; // [HV, 128] FP32 <= 12 KiB -> [50, 62) KiB (disjoint from S2 [0,48)!)
        if (t.useGate && t.hasDtBias) {
            CopyGmToUb32B(cacheUb, reinterpret_cast<__gm__ float *>(ptrs.dtBias), 1, static_cast<uint16_t>(t.HV * 16U));
            SyncVecPipe<AscendC::HardEvent::MTE2_V>();
        } else {
            AscendC::Duplicate<float>(cacheUb, 0.0F, t.HV * kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (t.useGate) {
            auto tmp = ubF32_[62 * kKiB / 4]; // 2 KiB scratch -> [62, 64) KiB
            for (uint32_t h = 0; h < t.HV; ++h) {
                tmp.SetValue(h, ReadGmF32(reinterpret_cast<__gm__ float *>(ptrs.aLog) + h));
            }
            SyncVecPipe<AscendC::HardEvent::S_V>();
            AscendC::Exp(tmp, tmp, ((t.HV + 7U) & ~7U));
            SyncVecPipe<AscendC::HardEvent::V_S>();
            for (uint32_t h = 0; h < t.HV; ++h) {
                expALogCache_[h] = tmp.GetValue(h);
            }
        } else {
            for (uint32_t h = 0; h < t.HV; ++h) {
                expALogCache_[h] = 1.0F;
            }
        }
        betaMode_ = 0U;
        betaGap_ = 0U;
        if (t.betaIsFp32 != 0U && t.layout != kLayoutNTD) {
            if (t.HV <= 64U) {
                betaMode_ = 1U;
            } else if ((t.HV & 7U) == 0U && ((t.HV >> 3) - 1U) <= 65535U) {
                betaMode_ = 2U;
                betaGap_ = static_cast<uint16_t>((t.HV >> 3) - 1U);
            } else {
                betaMode_ = 3U;
            }
        }
        smallHeadCacheReady_ = true;
    }

    __aicore__ inline void SelectSmallBhHeadParams(uint32_t hv, const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        if (__builtin_expect(hv == lastHv_, true)) {
            return;
        }
        if (__builtin_expect(smallHeadCacheReady_ && hv < kSmallMaxCachedHeads, true)) {
            expALog_ = expALogCache_[hv];
            betaHvAlign_ = hv & ~7U;
            betaGatherBase_ = (hv & 7U) * 4U;
            betaHvBase_ = hv * 4U;
            lastHv_ = hv;
            SetMask64();
            VCopyU32(DtBiasUb(), ubF32_[50 * kKiB / 4 + hv * kHeadDim], 2U);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        LoadHeadParams(hv, t, ptrs);
        lastHv_ = hv;
    }

    __aicore__ inline void LoadHeadParamsCached(uint32_t hv, const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        if (__builtin_expect(hv == lastHv_, true)) {
            return;
        }
        LoadHeadParams(hv, t, ptrs);
        lastHv_ = hv;
    }

    __aicore__ inline void LoadHeadParams(uint32_t hv, const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        auto biasUb = DtBiasUb();
        if (t.useGate && t.hasDtBias) {
            auto bGm = reinterpret_cast<__gm__ float *>(ptrs.dtBias);
            CopyGmToUb32B(biasUb, bGm + uint64_t(hv) * kHeadDim, 1, 16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        } else {
            AscendC::Duplicate<float>(biasUb, 0.0F, kHeadDim);
        }
        expALog_ = 1.0F;
        if (t.useGate) {
            auto tmp = ALogTmpUb();
            float aVal = ReadGmF32(reinterpret_cast<__gm__ float *>(ptrs.aLog) + hv);
            tmp.SetValue(0, aVal);
            SyncVecPipe<AscendC::HardEvent::S_V>();
            AscendC::Exp(tmp, tmp, 8U);
            SyncVecPipe<AscendC::HardEvent::V_S>();
            expALog_ = tmp.GetValue(0);
        }
        if (t.useGate && t.hasDtBias) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        }
        // Hybrid beta MTE2 mode: HV <= 64 uses 1 contiguous burst (<= 8 KiB, zero L2 bank thrash on C1/C2/S1-S3);
        // HV > 64 && HV%8==0 uses hardware 32x32B strided burst (1 KiB, prefetched alongside gCum on C3 HV=96!).
        betaMode_ = 0U;
        betaGap_ = 0U;
        betaHvAlign_ = hv & ~7U;
        betaGatherBase_ = (hv & 7U) * 4U;
        betaHvBase_ = hv * 4U;
        if (t.betaIsFp32 != 0U && t.layout != kLayoutNTD) {
            if (t.HV <= 64U) {
                betaMode_ = 1U;
            } else if ((t.HV & 7U) == 0U && ((t.HV >> 3) - 1U) <= 65535U) {
                betaMode_ = 2U;
                betaGap_ = static_cast<uint16_t>((t.HV >> 3) - 1U);
            } else {
                betaMode_ = 3U;
            }
        }
    }

    // Initialize full [128, 128] FP32 state in UB (and emit initial H_bf16 only when needed!)
    template <uint32_t SaveKey>
    __aicore__ inline void InitState(uint32_t seqId, uint32_t hv, GM_ADDR slot0Base, const FlashKdaFwdTiling &t,
                                     const FlashKdaFwdPtrs &ptrs)
    {
        auto hUb = StateUb();
        if (!t.hasInitialState) {
            AscendC::Duplicate<float>(hUb[0], 0.0F, 8192U);
            AscendC::Duplicate<float>(hUb[8192], 0.0F, 8192U);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (SaveKey == 0) {
                return; // AIC zeroH fast-path skips reading H for c==0!
            }
            auto hBf0 = ubBf16_[136 * kKiB / 2];
            auto hBf1 = ubBf16_[152 * kKiB / 2];
            AscendC::Cast(hBf0, hUb[0], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
            AscendC::Cast(hBf1, hUb[8192], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            auto hWsGm = reinterpret_cast<__gm__ bfloat16_t *>(slot0Base + kWsHBf16Off);
            CopyUbToGm32B(hWsGm, hBf0, 1, 512);
            CopyUbToGm32B(hWsGm + 8192U, hBf1, 1, 512);
            SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
            return;
        }
        auto hBf0 = ubBf16_[136 * kKiB / 2]; // [64, 128] BF16 = 16 KiB
        auto hBf1 = ubBf16_[152 * kKiB / 2]; // [64, 128] BF16 = 16 KiB
        const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
        bool reuseBf16 = false;
        {
            auto fp = reinterpret_cast<__gm__ float *>(ptrs.initialState) + off;
            auto bf = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.initialState) + off;
            if (!t.stateVFirst) {
                if (t.initStateIsFp32) {
                    CopyGmToUb32B(hUb[0], fp, 1, 1024);
                    CopyGmToUb32B(hUb[8192], fp + 8192U, 1, 1024);
                    SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                } else {
                    CopyGmToUb32B(hBf0, bf, 1, 512);
                    CopyGmToUb32B(hBf1, bf + 8192U, 1, 512);
                    SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                    AscendC::Cast(hUb[0], hBf0, AscendC::RoundMode::CAST_NONE, 64U, 128, {1, 1, 8, 4});
                    AscendC::Cast(hUb[8192], hBf1, AscendC::RoundMode::CAST_NONE, 64U, 128, {1, 1, 8, 4});
                    AscendC::PipeBarrier<PIPE_V>();
                    reuseBf16 = true;
                }
            } else {
                // Input is [V=128, K=128] -> transpose into internal [K=128, V=128] in 4 [64, 64] tiles
                auto tmp = ubF32_[74 * kKiB / 4]; // [64, 128] pitch (only cols 0..63 filled per load)
                auto offsets = StateCol512Ub();
                for (uint32_t kHalf = 0; kHalf < 2U; ++kHalf) {
                    for (uint32_t vHalf = 0; vHalf < 2U; ++vHalf) {
                        const uint32_t srcStart = vHalf * 8192U + kHalf * 64U;
                        if (t.initStateIsFp32) {
                            CopyGmToUb32B(tmp, fp + srcStart, 64, 8, 8, 8);
                            SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                        } else {
                            StridedLoad2D<bfloat16_t>(hBf0, bf + srcStart, 64U, 64U, 128U);
                            SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                            AscendC::Cast(tmp, hBf0, AscendC::RoundMode::CAST_NONE, 64U, 64, {1, 1, 16, 4});
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t row = 0; row < 64U; ++row) {
                            AscendC::Gather(hUb[(kHalf * 64U + row) * 128U + vHalf * 64U], tmp, offsets, row * 4U, 64U);
                        }
                        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
            }
        }
        if (!reuseBf16) {
            AscendC::Cast(hBf0, hUb[0], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
            AscendC::Cast(hBf1, hUb[8192], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        auto hWsGm = reinterpret_cast<__gm__ bfloat16_t *>(slot0Base + kWsHBf16Off);
        CopyUbToGm32B(hWsGm, hBf0, 1, 512);
        CopyUbToGm32B(hWsGm + 8192U, hBf1, 1, 512);
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // 2-AIV single-stream split: each AIV owns 64 rows of H_fp32 [64, 128] (32 KiB in StateUb()[0..8191]).
    __aicore__ inline void InitStateHalf(uint32_t seqId, uint32_t hv, GM_ADDR slot0Base, const FlashKdaFwdTiling &t,
                                         const FlashKdaFwdPtrs &ptrs)
    {
        auto hUb = StateUb(); // [64, 128] FP32 = 32 KiB
        if (!t.hasInitialState) {
            AscendC::Duplicate<float>(hUb[0], 0.0F, 8192U);
            AscendC::PipeBarrier<PIPE_V>();
            return; // AIC zeroH fast-path skips reading H for c==0!
        }
        auto hBf0 = ubBf16_[136 * kKiB / 2]; // [64, 128] BF16 = 16 KiB
        const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
        const uint32_t kHalf = subIdx_;
        bool reuseBf16 = false;
        auto fp = reinterpret_cast<__gm__ float *>(ptrs.initialState) + off;
        auto bf = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.initialState) + off;
        if (!t.stateVFirst) {
            if (t.initStateIsFp32) {
                CopyGmToUb32B(hUb[0], fp + kHalf * 8192U, 1, 1024);
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
            } else {
                CopyGmToUb32B(hBf0, bf + kHalf * 8192U, 1, 512);
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(hUb[0], hBf0, AscendC::RoundMode::CAST_NONE, 64U, 128, {1, 1, 8, 4});
                AscendC::PipeBarrier<PIPE_V>();
                reuseBf16 = true;
            }
        } else {
            auto tmp = ubF32_[74 * kKiB / 4];
            auto offsets = StateCol512Ub();
            for (uint32_t vHalf = 0; vHalf < 2U; ++vHalf) {
                const uint32_t srcStart = vHalf * 8192U + kHalf * 64U;
                if (t.initStateIsFp32) {
                    CopyGmToUb32B(tmp, fp + srcStart, 64, 8, 8, 8);
                    SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                } else {
                    StridedLoad2D<bfloat16_t>(hBf0, bf + srcStart, 64U, 64U, 128U);
                    SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                    AscendC::Cast(tmp, hBf0, AscendC::RoundMode::CAST_NONE, 64U, 64, {1, 1, 16, 4});
                    AscendC::PipeBarrier<PIPE_V>();
                }
                for (uint32_t row = 0; row < 64U; ++row) {
                    AscendC::Gather(hUb[row * 128U + vHalf * 64U], tmp, offsets, row * 4U, 64U);
                }
                SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        if (!reuseBf16) {
            AscendC::Cast(hBf0, hUb[0], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        auto hWsGm = reinterpret_cast<__gm__ bfloat16_t *>(slot0Base + kWsHBf16Off) + kHalf * 8192U;
        CopyUbToGm32B(hWsGm, hBf0, 1, 512);
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void StoreFinalStateHalf(uint32_t seqId, uint32_t hv, const FlashKdaFwdTiling &t,
                                               const FlashKdaFwdPtrs &ptrs)
    {
        if ((t.outputMask & kOutBitFinalState) == 0U) {
            return;
        }
        auto hUb = StateUb();
        const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
        const uint32_t kHalf = subIdx_;
        auto fp = reinterpret_cast<__gm__ float *>(ptrs.finalState) + off;
        auto bf = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.finalState) + off;
        auto hBf0 = ubBf16_[136 * kKiB / 2];
        if (!t.stateVFirst) {
            if (t.finalStateIsFp32) {
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(fp + kHalf * 8192U, hUb[0], 1, 1024);
            } else {
                AscendC::Cast(hBf0, hUb[0], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(bf + kHalf * 8192U, hBf0, 1, 512);
            }
        } else {
            auto tmpF32 = ubF32_[74 * kKiB / 4];
            auto gCol = StateCol512Ub();
            for (uint32_t vHalf = 0; vHalf < 2U; ++vHalf) {
                for (uint32_t vRow = 0; vRow < 64U; ++vRow) {
                    AscendC::Gather(tmpF32[vRow * 64U], hUb[0], gCol, (vHalf * 64U + vRow) * 4U, 64U);
                }
                if (t.finalStateIsFp32) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StridedStore2D<float>(fp + vHalf * 8192ULL + kHalf * 64ULL, tmpF32, 64U, 64U, 128ULL);
                } else {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(hBf0, tmpF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StridedStore2D<bfloat16_t>(bf + vHalf * 8192ULL + kHalf * 64ULL, hBf0, 64U, 64U, 128ULL);
                }
                SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            }
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // Path B Consumer AIV: banded FP32 state [128, vCols] for vCols in {16, 32, 64, 128} (<= 64 KiB in UB!)
    __aicore__ inline void InitStateBand(uint32_t seqId, uint32_t hv, uint32_t vCols, uint32_t vColOff,
                                         bool loadInitialState, GM_ADDR consBase, const FlashKdaFwdTiling &t,
                                         const FlashKdaFwdPtrs &ptrs)
    {
        auto hUb = StateUb(); // [128, vCols] FP32 <= 64 KiB (BG0)
        const uint32_t halfElems = 64U * vCols;
        if (!loadInitialState) {
            AscendC::Duplicate<float>(hUb[0], 0.0F, halfElems);
            AscendC::Duplicate<float>(hUb[halfElems], 0.0F, halfElems);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        auto hBf = ubBf16_[(140 * kKiB + 512) / 2]; // [128, vCols] BF16 <= 32 KiB (BG2) -> [140.5, 172.5)
        const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
        auto fp = reinterpret_cast<__gm__ float *>(ptrs.initialState) + off;
        auto bf = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.initialState) + off;
        bool reuseBf16 = false;
        if (!t.stateVFirst) {
            if (t.initStateIsFp32) {
                if (vCols == kHeadDim) {
                    CopyGmToUb32B(hUb[0], fp, 1, 1024);
                    CopyGmToUb32B(hUb[8192], fp + 8192U, 1, 1024);
                } else {
                    StridedLoad2D<float>(hUb, fp + vColOff, kHeadDim, vCols, kHeadDim);
                }
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
            } else {
                if (vCols == kHeadDim) {
                    CopyGmToUb32B(hBf[0], bf, 1, 512);
                    CopyGmToUb32B(hBf[8192], bf + 8192U, 1, 512);
                } else {
                    StridedLoad2D<bfloat16_t>(hBf, bf + vColOff, kHeadDim, vCols, kHeadDim);
                }
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(hUb[0], hBf[0], AscendC::RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(halfElems / 64U),
                              {1, 1, 8, 4});
                AscendC::Cast(hUb[halfElems], hBf[halfElems], AscendC::RoundMode::CAST_NONE, 64U,
                              static_cast<uint8_t>(halfElems / 64U), {1, 1, 8, 4});
                AscendC::PipeBarrier<PIPE_V>();
                reuseBf16 = true;
            }
        } else {
            auto tmpF32 = ubF32_[74 * kKiB / 4]; // [vCols, 128] FP32 <= 64 KiB -> [74, 138)
            auto gOff = ubU32_[69 * kKiB / 4];   // [vCols] byte offsets
            for (uint32_t v = 0; v < vCols; ++v) {
                gOff.SetValue(v, v * kHeadDim * 4U);
            }
            SyncVecPipe<AscendC::HardEvent::S_V>();
            if (t.initStateIsFp32) {
                CopyGmToUb32B(tmpF32[0], fp + uint64_t(vColOff) * kHeadDim, 1, static_cast<uint16_t>(halfElems / 8U));
                CopyGmToUb32B(tmpF32[halfElems], fp + uint64_t(vColOff) * kHeadDim + halfElems, 1,
                              static_cast<uint16_t>(halfElems / 8U));
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
            } else {
                CopyGmToUb32B(hBf[0], bf + uint64_t(vColOff) * kHeadDim, 1, static_cast<uint16_t>(halfElems / 16U));
                CopyGmToUb32B(hBf[halfElems], bf + uint64_t(vColOff) * kHeadDim + halfElems, 1,
                              static_cast<uint16_t>(halfElems / 16U));
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(tmpF32[0], hBf[0], AscendC::RoundMode::CAST_NONE, 64U,
                              static_cast<uint8_t>(halfElems / 64U), {1, 1, 8, 4});
                AscendC::Cast(tmpF32[halfElems], hBf[halfElems], AscendC::RoundMode::CAST_NONE, 64U,
                              static_cast<uint8_t>(halfElems / 64U), {1, 1, 8, 4});
                AscendC::PipeBarrier<PIPE_V>();
            }
            for (uint32_t k = 0; k < kHeadDim; ++k) {
                AscendC::Gather(hUb[k * vCols], tmpF32, gOff, k * 4U, vCols);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (!reuseBf16) {
            AscendC::Cast(hBf[0], hUb[0], AscendC::RoundMode::CAST_RINT, 64U, static_cast<uint8_t>(halfElems / 64U),
                          {1, 1, 4, 8});
            AscendC::Cast(hBf[halfElems], hUb[halfElems], AscendC::RoundMode::CAST_RINT, 64U,
                          static_cast<uint8_t>(halfElems / 64U), {1, 1, 4, 8});
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        auto *hBfGm = reinterpret_cast<__gm__ bfloat16_t *>(consBase + kSmallConsHBf16Off);
        CopyUbToGm32B(hBfGm, hBf[0], 1, static_cast<uint16_t>(halfElems / 16U));
        CopyUbToGm32B(hBfGm + halfElems, hBf[halfElems], 1, static_cast<uint16_t>(halfElems / 16U));
        SyncVecPipe<AscendC::HardEvent::MTE3_S>();
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // Path B Consumer AIV pre-decay: loads gLast & decays H_fp32 *= exp(g_last) BEFORE waiting on deltaH!
    // 100% hidden behind Consumer AIC Phase B (saves ~300 ns/chunk on critical recurrence path!).
    __aicore__ inline void PreDecayStateBand(uint32_t vCols, GM_ADDR slotBase)
    {
        auto hUb = StateUb();                       // [128, vCols] FP32 <= 64 KiB (BG0)
        auto brcb0 = ubF32_[(90 * kKiB + 768) / 4]; // [64, 8] FP32      = 2 KiB   (BG3)
        auto brcb1 = ubF32_[(92 * kKiB + 768) / 4]; // [64, 8] FP32      = 2 KiB   (BG3)
        auto gLast = ubF32_[(95 * kKiB + 256) / 4]; // [128] FP32        = 512 B   (BG1)

        CopyGmToUb32B(gLast, reinterpret_cast<__gm__ float *>(slotBase + kWsQTopOff), 1, 16);
        SyncVecPipe<AscendC::HardEvent::MTE2_V>();
        SetMask64();
        VBrcb(brcb0, gLast[0], 8U);
        VBrcb(brcb1, gLast[64], 8U);
        AscendC::PipeBarrier<PIPE_V>();

        if (vCols == kHeadDim) {
            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 16, 16, 1);
            VMul(hUb[64], hUb[64], brcb0, 64U, 1, 1, 0, 16, 16, 1);
            VMul(hUb[8192], hUb[8192], brcb1, 64U, 1, 1, 0, 16, 16, 1);
            VMul(hUb[8192 + 64], hUb[8192 + 64], brcb1, 64U, 1, 1, 0, 16, 16, 1);
        } else if (vCols == 64U) {
            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 8, 8, 1);
            VMul(hUb[64U * 64U], hUb[64U * 64U], brcb1, 64U, 1, 1, 0, 8, 8, 1);
        } else if (vCols == 32U) {
            SetMask32();
            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 4, 4, 1);
            VMul(hUb[64U * 32U], hUb[64U * 32U], brcb1, 64U, 1, 1, 0, 4, 4, 1);
            SetMask64();
        } else {
            SetMask16();
            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 2, 2, 1);
            VMul(hUb[64U * 16U], hUb[64U * 16U], brcb1, 64U, 1, 1, 0, 2, 2, 1);
            SetMask64();
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Path B Consumer AIV finish update AFTER PreDecayStateBand: ONLY deltaH MTE2 + VAdd + VCast + hBf MTE3!
    // For vCols==128, supports half-split deltaH (top 64 rows arrive first -> overlapped with bot 64 rows Fixpipe!).
    __aicore__ inline void FinishUpdateStateBandTop128(bool writeNextH, GM_ADDR consBase, __gm__ int32_t *freeEpochPtr,
                                                       int32_t freeEpochVal)
    {
        auto hUb = StateUb();
        auto dhA = ubF32_[(108 * kKiB + 256) / 4];   // [32, 128] FP32 = 16 KiB (BG1)
        auto hBfA = ubBf16_[(124 * kKiB + 512) / 2]; // [32, 128] BF16 =  8 KiB (BG2)
        auto hBfB = ubBf16_[(132 * kKiB + 512) / 2]; // [32, 128] BF16 =  8 KiB (BG2)
        auto dhB = ubF32_[(141 * kKiB + 256) / 4];   // [32, 128] FP32 = 16 KiB (BG1)
        auto *dhGm = reinterpret_cast<__gm__ float *>(consBase + kSmallConsDeltaHOff);
        auto *hBfGm = reinterpret_cast<__gm__ bfloat16_t *>(consBase + kSmallConsHBf16Off);

        CopyGmToUb32B(dhA, dhGm, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        CopyGmToUb32B(dhB, dhGm + 4096U, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        if (freeEpochPtr != nullptr) {
            AscendC::WriteGmBypassDCache<int32_t>(freeEpochPtr, freeEpochVal);
        }
        SetMask64();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        VAdd(hUb[0], hUb[0], dhA, 64U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        VAdd(hUb[4096], hUb[4096], dhB, 64U);
        if (__builtin_expect(writeNextH, true)) {
            AscendC::PipeBarrier<PIPE_V>();
            VCastF32ToBf(hBfA, hUb[0], 64U);
            VCastF32ToBf(hBfB, hUb[4096], 64U);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            CopyUbToGm32B(hBfGm, hBfA, 1, 512); // Top 16 KiB async!
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
    }

    __aicore__ inline void FinishUpdateStateBandBot128(bool writeNextH, GM_ADDR consBase)
    {
        auto hUb = StateUb();
        auto dhA = ubF32_[(108 * kKiB + 256) / 4];     // [32, 128] FP32 = 16 KiB (BG1)
        auto dhB = ubF32_[(141 * kKiB + 256) / 4];     // [32, 128] FP32 = 16 KiB (BG1)
        auto hBfBot = ubBf16_[(141 * kKiB + 256) / 2]; // Reuses dead dhB (disjoint from hBfA/hBfB -> 0 MTE3_V wait!)
        auto *dhGm = reinterpret_cast<__gm__ float *>(consBase + kSmallConsDeltaHOff);
        auto *hBfGm = reinterpret_cast<__gm__ bfloat16_t *>(consBase + kSmallConsHBf16Off);

        CopyGmToUb32B(dhA, dhGm + 8192U, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        CopyGmToUb32B(dhB, dhGm + 12288U, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

        SetMask64();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        VAdd(hUb[8192], hUb[8192], dhA, 64U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        VAdd(hUb[12288], hUb[12288], dhB, 64U);
        if (__builtin_expect(writeNextH, true)) {
            AscendC::PipeBarrier<PIPE_V>();
            VCastF32ToBf(hBfBot, hUb[8192], 64U);
            VCastF32ToBf(hBfBot[4096], hUb[12288], 64U);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            CopyUbToGm32B(hBfGm + 8192U, hBfBot, 1, 512);
            SyncVecPipe<AscendC::HardEvent::MTE3_S>();
            SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
    }

    __aicore__ inline void FinishUpdateStateBandSub(uint32_t vCols, bool writeNextH, GM_ADDR consBase,
                                                    __gm__ int32_t *freeEpochPtr, int32_t freeEpochVal)
    {
        auto hUb = StateUb();
        auto dhTop = ubF32_[(108 * kKiB + 256) / 4];   // [64, vCols] FP32 <= 16 KiB (BG1)
        auto dhBot = ubF32_[(124 * kKiB + 256) / 4];   // [64, vCols] FP32 <= 16 KiB (BG1)
        auto hBfTop = ubBf16_[(140 * kKiB + 512) / 2]; // [64, vCols] BF16 <=  8 KiB (BG2)
        auto hBfBot = ubBf16_[(148 * kKiB + 512) / 2]; // [64, vCols] BF16 <=  8 KiB (BG2)
        const uint32_t halfElems = 64U * vCols;
        const uint8_t repHalf = static_cast<uint8_t>(halfElems / 64U);
        auto *dhGm = reinterpret_cast<__gm__ float *>(consBase + kSmallConsDeltaHOff);
        auto *hBfGm = reinterpret_cast<__gm__ bfloat16_t *>(consBase + kSmallConsHBf16Off);

        CopyGmToUb32B(dhTop, dhGm, 1, static_cast<uint16_t>(halfElems / 8U));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        CopyGmToUb32B(dhBot, dhGm + halfElems, 1, static_cast<uint16_t>(halfElems / 8U));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        if (freeEpochPtr != nullptr) {
            AscendC::WriteGmBypassDCache<int32_t>(freeEpochPtr, freeEpochVal);
        }

        SetMask64();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        VAdd(hUb[0], hUb[0], dhTop, repHalf);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        VAdd(hUb[halfElems], hUb[halfElems], dhBot, repHalf);
        if (__builtin_expect(writeNextH, true)) {
            AscendC::PipeBarrier<PIPE_V>();
            VCastF32ToBf(hBfTop, hUb[0], repHalf);
            VCastF32ToBf(hBfBot, hUb[halfElems], repHalf);
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            CopyUbToGm32B(hBfGm, hBfTop, 1, static_cast<uint16_t>(halfElems / 8U)); // Single contiguous burst!
            SyncVecPipe<AscendC::HardEvent::MTE3_S>();
            SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
    }

    __aicore__ inline void RunS6_UpdateStateBand(uint32_t vCols, bool writeNextH, GM_ADDR slotBase, GM_ADDR consBase,
                                                 __gm__ int32_t *freeEpochPtr, int32_t freeEpochVal)
    {
        auto hUb = StateUb();                       // [128, vCols] FP32 <= 64 KiB (BG0)
        auto brcb0 = ubF32_[(90 * kKiB + 768) / 4]; // [64, 8] FP32      = 2 KiB   (BG3)
        auto brcb1 = ubF32_[(92 * kKiB + 768) / 4]; // [64, 8] FP32      = 2 KiB   (BG3)
        auto gLast = ubF32_[(95 * kKiB + 256) / 4]; // [128] FP32        = 512 B   (BG1)
        auto *dhGm = reinterpret_cast<__gm__ float *>(consBase + kSmallConsDeltaHOff);
        auto *hBfGm = reinterpret_cast<__gm__ bfloat16_t *>(consBase + kSmallConsHBf16Off);

        if (vCols == kHeadDim) {
            // Full [128, 128] band (vBands == 1): 4x16 KiB bank-group-staggered ping-pong!
            auto dhA = ubF32_[(108 * kKiB + 256) / 4];   // [32, 128] FP32 = 16 KiB (BG1)
            auto hBfA = ubBf16_[(124 * kKiB + 512) / 2]; // [32, 128] BF16 =  8 KiB (BG2)
            auto hBfB = ubBf16_[(132 * kKiB + 512) / 2]; // [32, 128] BF16 =  8 KiB (BG2)
            auto dhB = ubF32_[(141 * kKiB + 256) / 4];   // [32, 128] FP32 = 16 KiB (BG1)

            CopyGmToUb32B(gLast, reinterpret_cast<__gm__ float *>(slotBase + kWsQTopOff), 1, 16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            CopyGmToUb32B(dhA, dhGm, 1, 512);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
            CopyGmToUb32B(dhB, dhGm + 4096U, 1, 512);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            if (freeEpochPtr != nullptr) {
                AscendC::WriteGmBypassDCache<int32_t>(freeEpochPtr, freeEpochVal);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            SetMask64();
            VBrcb(brcb0, gLast[0], 8U);
            VBrcb(brcb1, gLast[64], 8U);
            AscendC::PipeBarrier<PIPE_V>();

            // Decay Tiles 0, 1, 2 upfront (hides dhA(0) & dhB(1)), defer Tile 3 to hide dhA(2) & dhB(3)
            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 16, 16, 1);
            VMul(hUb[64], hUb[64], brcb0, 64U, 1, 1, 0, 16, 16, 1);
            VMul(hUb[8192], hUb[8192], brcb1, 32U, 1, 1, 0, 16, 16, 1);
            VMul(hUb[8192 + 64], hUb[8192 + 64], brcb1, 32U, 1, 1, 0, 16, 16, 1);

            // Tile 0 + Tile 1 fused (rows 0..63): single PipeBarrier + single 16 KiB MTE3 burst!
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
            AscendC::PipeBarrier<PIPE_V>();
            VAdd(hUb[0], hUb[0], dhA, 64U);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            CopyGmToUb32B(dhA, dhGm + 8192U, 1, 512);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
            VAdd(hUb[4096], hUb[4096], dhB, 64U);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
            CopyGmToUb32B(dhB, dhGm + 12288U, 1, 512);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
            VMul(hUb[12288], hUb[12288], brcb1[32 * 8], 32U, 1, 1, 0, 16, 16, 1);
            VMul(hUb[12288 + 64], hUb[12288 + 64], brcb1[32 * 8], 32U, 1, 1, 0, 16, 16, 1);
            if (__builtin_expect(writeNextH, true)) {
                AscendC::PipeBarrier<PIPE_V>();
                VCastF32ToBf(hBfA, hUb[0], 64U);
                VCastF32ToBf(hBfB, hUb[4096], 64U);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                CopyUbToGm32B(hBfGm, hBfA, 1, 512);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            }

            // Tile 2 + Tile 3 fused (rows 64..127): single PipeBarrier + single 16 KiB MTE3 burst!
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
            VAdd(hUb[8192], hUb[8192], dhA, 64U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
            VAdd(hUb[12288], hUb[12288], dhB, 64U);
            if (__builtin_expect(writeNextH, true)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::PipeBarrier<PIPE_V>();
                VCastF32ToBf(hBfA, hUb[8192], 64U);
                VCastF32ToBf(hBfB, hUb[12288], 64U);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                CopyUbToGm32B(hBfGm + 8192U, hBfA, 1, 512);
                SyncVecPipe<AscendC::HardEvent::MTE3_S>();
                SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            }
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
            return;
        }

        // Sub-band (vCols in {16, 32, 64}): 2-half pipelined MTE2/MTE3 overlap with direct CCE intrinsics
        auto dhTop = ubF32_[(108 * kKiB + 256) / 4];   // [64, vCols] FP32 <= 16 KiB (BG1)
        auto dhBot = ubF32_[(124 * kKiB + 256) / 4];   // [64, vCols] FP32 <= 16 KiB (BG1)
        auto hBfTop = ubBf16_[(140 * kKiB + 512) / 2]; // [64, vCols] BF16 <=  8 KiB (BG2)
        auto hBfBot = ubBf16_[(148 * kKiB + 512) / 2]; // [64, vCols] BF16 <=  8 KiB (BG2)
        const uint32_t halfElems = 64U * vCols;
        const uint8_t repHalf = static_cast<uint8_t>(halfElems / 64U);

        CopyGmToUb32B(gLast, reinterpret_cast<__gm__ float *>(slotBase + kWsQTopOff), 1, 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        CopyGmToUb32B(dhTop, dhGm, 1, static_cast<uint16_t>(halfElems / 8U));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        CopyGmToUb32B(dhBot, dhGm + halfElems, 1, static_cast<uint16_t>(halfElems / 8U));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
        if (freeEpochPtr != nullptr) {
            AscendC::WriteGmBypassDCache<int32_t>(freeEpochPtr, freeEpochVal);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        SetMask64();
        VBrcb(brcb0, gLast[0], 8U);
        VBrcb(brcb1, gLast[64], 8U);
        AscendC::PipeBarrier<PIPE_V>();

        // Top 64 rows
        if (vCols == 64U) {
            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 8, 8, 1);
        } else if (vCols == 32U) {
            SetMask32();
            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 4, 4, 1);
            SetMask64();
        } else {
            SetMask16();
            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 2, 2, 1);
            SetMask64();
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::PipeBarrier<PIPE_V>();
        VAdd(hUb[0], hUb[0], dhTop, repHalf);
        if (__builtin_expect(writeNextH, true)) {
            AscendC::PipeBarrier<PIPE_V>();
            VCastF32ToBf(hBfTop, hUb[0], repHalf);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            CopyUbToGm32B(hBfGm, hBfTop, 1, static_cast<uint16_t>(halfElems / 16U));
        }

        // Bottom 64 rows
        if (vCols == 64U) {
            VMul(hUb[halfElems], hUb[halfElems], brcb1, 64U, 1, 1, 0, 8, 8, 1);
        } else if (vCols == 32U) {
            SetMask32();
            VMul(hUb[halfElems], hUb[halfElems], brcb1, 64U, 1, 1, 0, 4, 4, 1);
            SetMask64();
        } else {
            SetMask16();
            VMul(hUb[halfElems], hUb[halfElems], brcb1, 64U, 1, 1, 0, 2, 2, 1);
            SetMask64();
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        AscendC::PipeBarrier<PIPE_V>();
        VAdd(hUb[halfElems], hUb[halfElems], dhBot, repHalf);
        if (__builtin_expect(writeNextH, true)) {
            AscendC::PipeBarrier<PIPE_V>();
            VCastF32ToBf(hBfBot, hUb[halfElems], repHalf);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            CopyUbToGm32B(hBfGm + halfElems, hBfBot, 1, static_cast<uint16_t>(halfElems / 16U));
            SyncVecPipe<AscendC::HardEvent::MTE3_S>();
            SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
    }

    __aicore__ inline void SaveStateBandToGm(uint32_t vCols, GM_ADDR dstGm)
    {
        auto hUb = StateUb();
        const uint32_t halfElems = 64U * vCols;
        auto *fp = reinterpret_cast<__gm__ float *>(dstGm);
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(fp, hUb[0], 1, static_cast<uint16_t>(halfElems / 8U));
        CopyUbToGm32B(fp + halfElems, hUb[halfElems], 1, static_cast<uint16_t>(halfElems / 8U));
        SyncVecPipe<AscendC::HardEvent::MTE3_S>();
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // Phase 2 exact boundary verification: compares H_true (predecessor H_end) vs H_spec.
    // Returns false if max_abs <= tol (fast path: StateUb untouched, 0 repair needed!);
    // returns true and loads H_true into StateUb + casts BF16 -> hBf16Gm if exact repair is needed!
    __aicore__ inline bool VerifyAndLoadRepairStateBand(uint32_t vCols, GM_ADDR trueHGm, GM_ADDR specHGm,
                                                        GM_ADDR hBf16Gm, float tol)
    {
        auto bufA = ubF32_[74 * kKiB / 4];  // [64, vCols] FP32 <= 32 KiB -> [74, 106)
        auto bufB = ubF32_[106 * kKiB / 4]; // [64, vCols] FP32 <= 32 KiB -> [106, 138)
        auto redTmp = ubF32_[138 * kKiB / 4];
        const uint32_t halfElems = 64U * vCols;
        auto *trueFp = reinterpret_cast<__gm__ float *>(trueHGm);
        auto *specFp = reinterpret_cast<__gm__ float *>(specHGm);
        float maxDiff = 0.0F;
        for (uint32_t half = 0; half < 2U; ++half) {
            CopyGmToUb32B(bufA, trueFp + half * halfElems, 1, static_cast<uint16_t>(halfElems / 8U));
            CopyGmToUb32B(bufB, specFp + half * halfElems, 1, static_cast<uint16_t>(halfElems / 8U));
            SyncVecPipe<AscendC::HardEvent::MTE2_V>();
            AscendC::Sub(bufA, bufA, bufB, 64U, static_cast<uint8_t>(halfElems / 64U), {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Abs(bufA, bufA, 64U, static_cast<uint8_t>(halfElems / 64U), {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(redTmp, bufA, bufB, halfElems, false);
            SyncVecPipe<AscendC::HardEvent::V_S>();
            const float d = redTmp.GetValue(0);
            if (d > maxDiff) {
                maxDiff = d;
            }
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }
        if (__builtin_expect(maxDiff <= tol, true)) {
            return false;
        }
        // Slow-decay exact repair required: load H_true into StateUb and cast BF16 -> hBf16Gm!
        auto hUb = StateUb();
        auto hBf = ubBf16_[(140 * kKiB + 512) / 2];
        CopyGmToUb32B(hUb[0], trueFp, 1, static_cast<uint16_t>(halfElems / 8U));
        CopyGmToUb32B(hUb[halfElems], trueFp + halfElems, 1, static_cast<uint16_t>(halfElems / 8U));
        SyncVecPipe<AscendC::HardEvent::MTE2_V>();
        AscendC::Cast(hBf[0], hUb[0], AscendC::RoundMode::CAST_RINT, 64U, static_cast<uint8_t>(halfElems / 64U),
                      {1, 1, 4, 8});
        AscendC::Cast(hBf[halfElems], hUb[halfElems], AscendC::RoundMode::CAST_RINT, 64U,
                      static_cast<uint8_t>(halfElems / 64U), {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        auto *dstBf = reinterpret_cast<__gm__ bfloat16_t *>(hBf16Gm);
        CopyUbToGm32B(dstBf, hBf[0], 1, static_cast<uint16_t>(halfElems / 16U));
        CopyUbToGm32B(dstBf + halfElems, hBf[halfElems], 1, static_cast<uint16_t>(halfElems / 16U));
        SyncVecPipe<AscendC::HardEvent::MTE3_S>();
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
        return true;
    }

    // Path A Time-Split helpers: zero-state init, half-state GM save, pure boundary check, and repair state load!
    __aicore__ inline void ZeroStateFull()
    {
        auto hUb = StateUb();
        AscendC::Duplicate<float>(hUb[0], 0.0F, 8192U);
        AscendC::Duplicate<float>(hUb[8192], 0.0F, 8192U);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ZeroStateHalf()
    {
        auto hUb = StateUb();
        AscendC::Duplicate<float>(hUb[0], 0.0F, 8192U);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SaveStateHalfToGm(GM_ADDR dstGm)
    {
        auto hUb = StateUb();
        auto *fp = reinterpret_cast<__gm__ float *>(dstGm) + subIdx_ * 8192U;
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(fp, hUb[0], 1, 1024);
        SyncVecPipe<AscendC::HardEvent::MTE3_S>();
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // Async non-blocking H_spec FP32 save (StateUb [0, 64) KiB is untouched during S0+S2 -> 0 ns wait before next S6!)
    __aicore__ inline void SaveStateFullToGmAsync(GM_ADDR dstGm)
    {
        auto hUb = StateUb();
        auto *fp = reinterpret_cast<__gm__ float *>(dstGm);
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(fp, hUb[0], 1, 1024);
        CopyUbToGm32B(fp + 8192U, hUb[8192], 1, 1024);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        hSpecMte3Pending_ = true;
    }

    __aicore__ inline bool CheckBoundaryDiffFp32(GM_ADDR trueHGm, GM_ADDR specHGm, float tol)
    {
        // Double-buffered 4 x 16 KiB MTE2 + direct CCE VSub/VAbs/VMax -> 1 single ReduceMax & 1 V_S!
        auto a0 = ubF32_[74 * kKiB / 4];   // [74, 90)
        auto b0 = ubF32_[90 * kKiB / 4];   // [90, 106)
        auto a1 = ubF32_[106 * kKiB / 4];  // [106, 122)
        auto b1 = ubF32_[122 * kKiB / 4];  // [122, 138)
        auto acc = ubF32_[138 * kKiB / 4]; // [138, 154)
        auto redTmp = ubF32_[154 * kKiB / 4];
        auto *trueFp = reinterpret_cast<__gm__ float *>(trueHGm);
        auto *specFp = reinterpret_cast<__gm__ float *>(specHGm);

        CopyGmToUb32B(a0, trueFp + 0U, 1, 512);
        CopyGmToUb32B(b0, specFp + 0U, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        CopyGmToUb32B(a1, trueFp + 4096U, 1, 512);
        CopyGmToUb32B(b1, specFp + 4096U, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

        SetMask64();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        VSub(a0, a0, b0, 64U);
        AscendC::PipeBarrier<PIPE_V>();
        VAbs(acc, a0, 64U);
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        CopyGmToUb32B(a0, trueFp + 8192U, 1, 512);
        CopyGmToUb32B(b0, specFp + 8192U, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        VSub(a1, a1, b1, 64U);
        AscendC::PipeBarrier<PIPE_V>();
        VAbs(a1, a1, 64U);
        AscendC::PipeBarrier<PIPE_V>();
        VMax(acc, acc, a1, 64U);
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        CopyGmToUb32B(a1, trueFp + 12288U, 1, 512);
        CopyGmToUb32B(b1, specFp + 12288U, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        VSub(a0, a0, b0, 64U);
        AscendC::PipeBarrier<PIPE_V>();
        VAbs(a0, a0, 64U);
        AscendC::PipeBarrier<PIPE_V>();
        VMax(acc, acc, a0, 64U);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        VSub(a1, a1, b1, 64U);
        AscendC::PipeBarrier<PIPE_V>();
        VAbs(a1, a1, 64U);
        AscendC::PipeBarrier<PIPE_V>();
        VMax(acc, acc, a1, 64U);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::ReduceMax<float>(redTmp, acc, a0, 4096U, false);
        SyncVecPipe<AscendC::HardEvent::V_S>();
        const float maxDiff = redTmp.GetValue(0);
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        return maxDiff > tol;
    }

    __aicore__ inline void LoadRepairStateFromGm(GM_ADDR trueHGm, GM_ADDR slot0Base)
    {
        auto hUb = StateUb();
        auto hBf0 = ubBf16_[136 * kKiB / 2]; // [64, 128] BF16 = 16 KiB
        auto hBf1 = ubBf16_[152 * kKiB / 2]; // [64, 128] BF16 = 16 KiB
        auto *trueFp = reinterpret_cast<__gm__ float *>(trueHGm);
        CopyGmToUb32B(hUb[0], trueFp, 1, 1024);
        CopyGmToUb32B(hUb[8192], trueFp + 8192U, 1, 1024);
        SyncVecPipe<AscendC::HardEvent::MTE2_V>();
        AscendC::Cast(hBf0, hUb[0], AscendC::RoundMode::CAST_RINT, 64U, 128U, {1, 1, 4, 8});
        AscendC::Cast(hBf1, hUb[8192], AscendC::RoundMode::CAST_RINT, 64U, 128U, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        auto *dstBf = reinterpret_cast<__gm__ bfloat16_t *>(slot0Base + kWsHBf16Off);
        CopyUbToGm32B(dstBf, hBf0, 1, 512);
        CopyUbToGm32B(dstBf + 8192U, hBf1, 1, 512);
        SyncVecPipe<AscendC::HardEvent::MTE3_S>();
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void StoreFinalStateBand(uint32_t seqId, uint32_t hv, uint32_t vCols, uint32_t vColOff,
                                               const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        if ((t.outputMask & kOutBitFinalState) == 0U) {
            return;
        }
        auto hUb = StateUb();
        const uint32_t halfElems = 64U * vCols;
        const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
        auto fp = reinterpret_cast<__gm__ float *>(ptrs.finalState) + off;
        auto bf = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.finalState) + off;
        auto hBf = ubBf16_[(140 * kKiB + 512) / 2]; // <= 32 KiB
        if (!t.stateVFirst) {
            if (t.finalStateIsFp32) {
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                if (vCols == kHeadDim) {
                    CopyUbToGm32B(fp, hUb[0], 1, 1024);
                    CopyUbToGm32B(fp + 8192U, hUb[8192], 1, 1024);
                } else {
                    StridedStore2D<float>(fp + vColOff, hUb, kHeadDim, vCols, kHeadDim);
                }
            } else {
                AscendC::Cast(hBf[0], hUb[0], AscendC::RoundMode::CAST_RINT, 64U, static_cast<uint8_t>(halfElems / 64U),
                              {1, 1, 4, 8});
                AscendC::Cast(hBf[halfElems], hUb[halfElems], AscendC::RoundMode::CAST_RINT, 64U,
                              static_cast<uint8_t>(halfElems / 64U), {1, 1, 4, 8});
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                if (vCols == kHeadDim) {
                    CopyUbToGm32B(bf, hBf[0], 1, 512);
                    CopyUbToGm32B(bf + 8192U, hBf[8192], 1, 512);
                } else {
                    StridedStore2D<bfloat16_t>(bf + vColOff, hBf, kHeadDim, vCols, kHeadDim);
                }
            }
        } else {
            auto tmpF32 = ubF32_[74 * kKiB / 4]; // <= 64 KiB
            auto gOffK = ubU32_[69 * kKiB / 4];
            for (uint32_t k = 0; k < kHeadDim; ++k) {
                gOffK.SetValue(k, k * vCols * 4U);
            }
            SyncVecPipe<AscendC::HardEvent::S_V>();
            for (uint32_t v = 0; v < vCols; ++v) {
                AscendC::Gather(tmpF32[v * kHeadDim], hUb, gOffK, v * 4U, kHeadDim);
            }
            if (t.finalStateIsFp32) {
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(fp + uint64_t(vColOff) * kHeadDim, tmpF32[0], 1, static_cast<uint16_t>(halfElems / 8U));
                CopyUbToGm32B(fp + uint64_t(vColOff) * kHeadDim + halfElems, tmpF32[halfElems], 1,
                              static_cast<uint16_t>(halfElems / 8U));
            } else {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(hBf[0], tmpF32[0], AscendC::RoundMode::CAST_RINT, 64U,
                              static_cast<uint8_t>(halfElems / 64U), {1, 1, 4, 8});
                AscendC::Cast(hBf[halfElems], tmpF32[halfElems], AscendC::RoundMode::CAST_RINT, 64U,
                              static_cast<uint8_t>(halfElems / 64U), {1, 1, 4, 8});
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(bf + uint64_t(vColOff) * kHeadDim, hBf[0], 1, static_cast<uint16_t>(halfElems / 16U));
                CopyUbToGm32B(bf + uint64_t(vColOff) * kHeadDim + halfElems, hBf[halfElems], 1,
                              static_cast<uint16_t>(halfElems / 16U));
            }
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // Path B 2-AIV Consumer Half-Band helpers: each AIV (kHalf = subIdx_) owns [64, vCols] FP32 (<= 32 KiB in StateUb)!
    __aicore__ inline void InitStateBandHalf(uint32_t seqId, uint32_t hv, uint32_t vCols, uint32_t vColOff,
                                             bool loadInitialState, GM_ADDR consBase, const FlashKdaFwdTiling &t,
                                             const FlashKdaFwdPtrs &ptrs)
    {
        auto hUb = StateUb(); // [64, vCols] FP32 <= 32 KiB (BG0)
        const uint32_t halfElems = 64U * vCols;
        if (!loadInitialState) {
            AscendC::Duplicate<float>(hUb[0], 0.0F, halfElems);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        auto hBf = ubBf16_[(140 * kKiB + 512) / 2]; // [64, vCols] BF16 <= 16 KiB (BG2)
        const uint32_t kHalf = subIdx_;
        const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
        auto fp = reinterpret_cast<__gm__ float *>(ptrs.initialState) + off;
        auto bf = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.initialState) + off;
        bool reuseBf16 = false;
        if (!t.stateVFirst) {
            if (t.initStateIsFp32) {
                if (vCols == kHeadDim) {
                    CopyGmToUb32B(hUb[0], fp + kHalf * 8192U, 1, 1024);
                } else {
                    StridedLoad2D<float>(hUb, fp + kHalf * 8192U + vColOff, 64U, vCols, kHeadDim);
                }
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
            } else {
                if (vCols == kHeadDim) {
                    CopyGmToUb32B(hBf[0], bf + kHalf * 8192U, 1, 512);
                } else {
                    StridedLoad2D<bfloat16_t>(hBf, bf + kHalf * 8192U + vColOff, 64U, vCols, kHeadDim);
                }
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(hUb[0], hBf[0], AscendC::RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(halfElems / 64U),
                              {1, 1, 8, 4});
                AscendC::PipeBarrier<PIPE_V>();
                reuseBf16 = true;
            }
        } else {
            // Input is [V=128, K=128] -> load [vCols, 64] at (vColOff, kHalf*64) and transpose to [64, vCols]!
            auto tmpF32 = ubF32_[74 * kKiB / 4]; // [vCols, 64] FP32 <= 32 KiB
            auto gOff = ubU32_[69 * kKiB / 4];
            for (uint32_t v = 0; v < vCols; ++v) {
                gOff.SetValue(v, v * 64U * 4U);
            }
            SyncVecPipe<AscendC::HardEvent::S_V>();
            const uint64_t srcBase = uint64_t(vColOff) * kHeadDim + kHalf * 64U;
            if (t.initStateIsFp32) {
                StridedLoad2D<float>(tmpF32, fp + srcBase, vCols, 64U, kHeadDim);
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
            } else {
                StridedLoad2D<bfloat16_t>(hBf, bf + srcBase, vCols, 64U, kHeadDim);
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(tmpF32, hBf, AscendC::RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(halfElems / 64U),
                              {1, 1, 8, 4});
                AscendC::PipeBarrier<PIPE_V>();
            }
            for (uint32_t k = 0; k < 64U; ++k) {
                AscendC::Gather(hUb[k * vCols], tmpF32, gOff, k * 4U, vCols);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (!reuseBf16) {
            AscendC::Cast(hBf[0], hUb[0], AscendC::RoundMode::CAST_RINT, 64U, static_cast<uint8_t>(halfElems / 64U),
                          {1, 1, 4, 8});
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        auto *hBfGm = reinterpret_cast<__gm__ bfloat16_t *>(consBase + kSmallConsHBf16Off) + kHalf * halfElems;
        CopyUbToGm32B(hBfGm, hBf[0], 1, static_cast<uint16_t>(halfElems / 16U));
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // Ultra-fast 2-AIV Consumer S6: updates [64, vCols] FP32 -> async BF16 MTE3 (synchronized via hardware
    // CrossCoreSetFlag<2>!)
    __aicore__ inline void RunS6_UpdateStateBandHalf(uint32_t vCols, bool writeNextH, GM_ADDR slotBase,
                                                     GM_ADDR consBase)
    {
        auto hUb = StateUb();                       // [64, vCols] FP32 <= 32 KiB (BG0)
        auto brcb0 = ubF32_[(90 * kKiB + 768) / 4]; // [64, 8] FP32      = 2 KiB   (BG3)
        auto gLast = ubF32_[(95 * kKiB + 256) / 4]; // [64] FP32         = 256 B   (BG1)
        const uint32_t kHalf = subIdx_;
        const uint32_t halfElems = 64U * vCols;
        auto *dhGm = reinterpret_cast<__gm__ float *>(consBase + kSmallConsDeltaHOff) + kHalf * halfElems;
        auto *hBfGm = reinterpret_cast<__gm__ bfloat16_t *>(consBase + kSmallConsHBf16Off) + kHalf * halfElems;
        auto *gLastGm = reinterpret_cast<__gm__ float *>(slotBase + kWsQTopOff) + kHalf * 64U;

        if (vCols == kHeadDim) {
            // [64, 128] FP32 (32 KiB): 2x16 KiB ping-pong with async MTE3!
            auto dhA = ubF32_[(108 * kKiB + 256) / 4];   // [32, 128] FP32 = 16 KiB (BG1)
            auto hBfA = ubBf16_[(124 * kKiB + 512) / 2]; // [32, 128] BF16 =  8 KiB (BG2)
            auto hBfB = ubBf16_[(132 * kKiB + 512) / 2]; // [32, 128] BF16 =  8 KiB (BG2)
            auto dhB = ubF32_[(141 * kKiB + 256) / 4];   // [32, 128] FP32 = 16 KiB (BG1)

            CopyGmToUb32B(gLast, gLastGm, 1, 8);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            CopyGmToUb32B(dhA, dhGm, 1, 512);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
            CopyGmToUb32B(dhB, dhGm + 4096U, 1, 512);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            SetMask64();
            VBrcb(brcb0, gLast, 8U);
            AscendC::PipeBarrier<PIPE_V>();

            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 16, 16, 1);
            VMul(hUb[64], hUb[64], brcb0, 64U, 1, 1, 0, 16, 16, 1);

            if (__builtin_expect(s6Mte3Pending_, true)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                s6Mte3Pending_ = false;
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
            AscendC::PipeBarrier<PIPE_V>();
            VAdd(hUb[0], hUb[0], dhA, 64U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
            VAdd(hUb[4096], hUb[4096], dhB, 64U);
            if (__builtin_expect(writeNextH, true)) {
                AscendC::PipeBarrier<PIPE_V>();
                VCastF32ToBf(hBfA, hUb[0], 64U);
                VCastF32ToBf(hBfB, hUb[4096], 64U);
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(hBfGm, hBfA, 1, 512); // Single contiguous 16 KiB burst!
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                s6Mte3Pending_ = true;
            }
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
            return;
        }

        // Sub-band half ([64, vCols] FP32 <= 16 KiB): 1 single contiguous MTE2 + 1 single async MTE3!
        auto dhHalf = ubF32_[(108 * kKiB + 256) / 4];   // [64, vCols] FP32 <= 16 KiB (BG1)
        auto hBfHalf = ubBf16_[(140 * kKiB + 512) / 2]; // [64, vCols] BF16 <=  8 KiB (BG2)

        CopyGmToUb32B(gLast, gLastGm, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        CopyGmToUb32B(dhHalf, dhGm, 1, static_cast<uint16_t>(halfElems / 8U));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        SetMask64();
        VBrcb(brcb0, gLast, 8U);
        AscendC::PipeBarrier<PIPE_V>();

        if (vCols == 64U) {
            SetMask64();
            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 8, 8, 1);
        } else if (vCols == 32U) {
            SetMask32();
            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 4, 4, 1);
            SetMask64();
        } else {
            SetMask16();
            VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 2, 2, 1);
            SetMask64();
        }
        if (__builtin_expect(s6Mte3Pending_, true)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            s6Mte3Pending_ = false;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::PipeBarrier<PIPE_V>();
        const uint8_t repHalf = static_cast<uint8_t>(halfElems / 64U);
        VAdd(hUb[0], hUb[0], dhHalf, repHalf);
        if (__builtin_expect(writeNextH, true)) {
            AscendC::PipeBarrier<PIPE_V>();
            VCastF32ToBf(hBfHalf, hUb[0], repHalf);
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            CopyUbToGm32B(hBfGm, hBfHalf, 1, static_cast<uint16_t>(halfElems / 16U));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            s6Mte3Pending_ = true;
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
    }

    __aicore__ inline void SaveStateBandHalfToGm(uint32_t vCols, GM_ADDR dstGm)
    {
        auto hUb = StateUb();
        const uint32_t halfElems = 64U * vCols;
        auto *fp = reinterpret_cast<__gm__ float *>(dstGm) + subIdx_ * halfElems;
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(fp, hUb[0], 1, static_cast<uint16_t>(halfElems / 8U));
        SyncVecPipe<AscendC::HardEvent::MTE3_S>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline bool CheckNeedRepairBandHalf(uint32_t vCols, GM_ADDR trueHGm, GM_ADDR specHGm, float tol)
    {
        auto bufA = ubF32_[74 * kKiB / 4];  // [64, vCols] FP32 <= 32 KiB
        auto bufB = ubF32_[106 * kKiB / 4]; // [64, vCols] FP32 <= 32 KiB
        auto redTmp = ubF32_[138 * kKiB / 4];
        const uint32_t halfElems = 64U * vCols;
        const uint32_t off = subIdx_ * halfElems;
        CopyGmToUb32B(bufA, reinterpret_cast<__gm__ float *>(trueHGm) + off, 1, static_cast<uint16_t>(halfElems / 8U));
        CopyGmToUb32B(bufB, reinterpret_cast<__gm__ float *>(specHGm) + off, 1, static_cast<uint16_t>(halfElems / 8U));
        SyncVecPipe<AscendC::HardEvent::MTE2_V>();
        AscendC::Sub(bufA, bufA, bufB, 64U, static_cast<uint8_t>(halfElems / 64U), {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(bufA, bufA, 64U, static_cast<uint8_t>(halfElems / 64U), {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(redTmp, bufA, bufB, halfElems, false);
        SyncVecPipe<AscendC::HardEvent::V_S>();
        const float d = redTmp.GetValue(0);
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        return d > tol;
    }

    __aicore__ inline void LoadRepairStateBandHalf(uint32_t vCols, GM_ADDR trueHGm, GM_ADDR hBf16Gm)
    {
        auto hUb = StateUb();
        auto hBf = ubBf16_[(140 * kKiB + 512) / 2];
        const uint32_t halfElems = 64U * vCols;
        const uint32_t off = subIdx_ * halfElems;
        CopyGmToUb32B(hUb[0], reinterpret_cast<__gm__ float *>(trueHGm) + off, 1,
                      static_cast<uint16_t>(halfElems / 8U));
        SyncVecPipe<AscendC::HardEvent::MTE2_V>();
        AscendC::Cast(hBf[0], hUb[0], AscendC::RoundMode::CAST_RINT, 64U, static_cast<uint8_t>(halfElems / 64U),
                      {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(hBf16Gm) + off, hBf[0], 1,
                      static_cast<uint16_t>(halfElems / 16U));
        SyncVecPipe<AscendC::HardEvent::MTE3_S>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void StoreFinalStateBandHalf(uint32_t seqId, uint32_t hv, uint32_t vCols, uint32_t vColOff,
                                                   const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        if ((t.outputMask & kOutBitFinalState) == 0U) {
            return;
        }
        auto hUb = StateUb(); // [64, vCols] FP32
        const uint32_t kHalf = subIdx_;
        const uint32_t halfElems = 64U * vCols;
        const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
        auto fp = reinterpret_cast<__gm__ float *>(ptrs.finalState) + off;
        auto bf = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.finalState) + off;
        auto hBf = ubBf16_[(140 * kKiB + 512) / 2]; // <= 16 KiB
        if (!t.stateVFirst) {
            if (t.finalStateIsFp32) {
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                if (vCols == kHeadDim) {
                    CopyUbToGm32B(fp + kHalf * 8192U, hUb[0], 1, 1024);
                } else {
                    StridedStore2D<float>(fp + kHalf * 8192U + vColOff, hUb, 64U, vCols, kHeadDim);
                }
            } else {
                AscendC::Cast(hBf[0], hUb[0], AscendC::RoundMode::CAST_RINT, 64U, static_cast<uint8_t>(halfElems / 64U),
                              {1, 1, 4, 8});
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                if (vCols == kHeadDim) {
                    CopyUbToGm32B(bf + kHalf * 8192U, hBf[0], 1, 512);
                } else {
                    StridedStore2D<bfloat16_t>(bf + kHalf * 8192U + vColOff, hBf, 64U, vCols, kHeadDim);
                }
            }
        } else {
            // Output is [V=128, K=128] -> transpose [64, vCols] -> [vCols, 64] and store at (vColOff, kHalf*64)!
            auto tmpF32 = ubF32_[74 * kKiB / 4]; // <= 32 KiB
            auto gOffK = ubU32_[69 * kKiB / 4];
            for (uint32_t k = 0; k < 64U; ++k) {
                gOffK.SetValue(k, k * vCols * 4U);
            }
            SyncVecPipe<AscendC::HardEvent::S_V>();
            for (uint32_t v = 0; v < vCols; ++v) {
                AscendC::Gather(tmpF32[v * 64U], hUb, gOffK, v * 4U, 64U);
            }
            const uint64_t dstBase = uint64_t(vColOff) * kHeadDim + kHalf * 64U;
            if (t.finalStateIsFp32) {
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                StridedStore2D<float>(fp + dstBase, tmpF32, vCols, 64U, kHeadDim);
            } else {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(hBf[0], tmpF32[0], AscendC::RoundMode::CAST_RINT, 64U,
                              static_cast<uint8_t>(halfElems / 64U), {1, 1, 4, 8});
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                StridedStore2D<bfloat16_t>(bf + dstBase, hBf, vCols, 64U, kHeadDim);
            }
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }
    // Ultra-fast direct-CCE exact FP32 32x32 unit-lower-triangular inversion core:
    //   - Padded-stride inverse [32, 40] FP32 (5 KiB, 160B/row = 5 blocks coprime to 4 BGs -> minimal BG conflict!)
    //   - Packed 496-element VGatherU32 (8 reps) + 62-rep VBrcb (15.5 KiB vs 31 KiB -> 2x faster, zero StrictLowerCol!)
    //   - Unpacks stride-40 inverse -> contiguous [32, 32] BF16 for free inside vconv_f322bf16r!
    //   Caller must have already prepared brcbNegBeta (Brcb32Ub), inverse = I_32 (stride 40), and loaded score[64,32].
    template <bool ScaleAqk = false>
    __aicore__ inline void Solve32Exact_Body(AscendC::LocalTensor<float> score, AscendC::LocalTensor<float> brcbNegBeta,
                                             AscendC::LocalTensor<float> inverse, AscendC::LocalTensor<float> mF32,
                                             AscendC::LocalTensor<float> tmpA, AscendC::LocalTensor<float> gathered,
                                             AscendC::LocalTensor<float> coefficients,
                                             AscendC::LocalTensor<bfloat16_t> aqkOut, uint32_t validM,
                                             float scale = 1.0F)
    {
        SetCmpMaskDirect(Zeros8Ub());
        SetMask64();
        VSelScalar(tmpA, score[0], LowerTriU8Ub(), 16U);
        VSelScalar(mF32, score[kChunk * kChunk], StrictLowerRowU8Ub(), 16U);
        AscendC::PipeBarrier<PIPE_V>();

        if constexpr (ScaleAqk) {
            VMuls(tmpA, tmpA, scale, 16U);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (__builtin_expect(validM < kChunk, false)) {
            AscendC::Duplicate<float>(tmpA[validM * kChunk], 0.0F, (kChunk - validM) * kChunk);
            AscendC::PipeBarrier<PIPE_V>();
        }
        // Row-wise M = -beta[i] * strict_lower(AkkRaw) overlapped with Aqk BF16 cast!
        SetMask32();
        VMul(mF32, mF32, brcbNegBeta, kChunk, 1, 1, 0, 4, 4, 1);
        SetMask64();
        VCastF32ToBf(aqkOut, tmpA, 16U);
        AscendC::PipeBarrier<PIPE_V>();

        // Direct CCE vgather of ONLY the 496 strict-lower entries (8 reps vs 16!) + 62-rep VBrcb (15.5 KiB vs 31 KiB!)
        VGatherU32(gathered, mF32, PackedLowerIdxUb(), 8U, 8U);
        AscendC::PipeBarrier<PIPE_V>();
        VBrcb(coefficients, gathered, 62U);
        AscendC::PipeBarrier<PIPE_V>();

        // Exact FP32 32x32 forward substitution with stride-40 (5-block coprime) inverse: zero MOVEMASK!
        SetMask32();
        uint32_t coeffOff = 0U;
#pragma unroll
        for (uint32_t k = 0U; k + 1U < kChunk; ++k) {
            const uint32_t first = k + 1U;
            const uint32_t remaining = kChunk - first;
            VMla(inverse[first * 40U], inverse[k * 40U], coefficients[coeffOff], static_cast<uint8_t>(remaining), 1, 1,
                 0, 5, 0, 1);
            coeffOff += remaining * 8U;
            AscendC::PipeBarrier<PIPE_V>();
        }
        // Unpack stride-40 FP32 -> contiguous [32, 32] BF16 directly in one vconv_f322bf16r!
        vconv_f322bf16r(UbBf16(aqkOut[kChunk * kChunk]), UbF32(inverse), kChunk, 1, 1, 2, 5);
    }

    // Ultra-fast ||M||_inf-gated S2 body (SaveKey==0):
    //   Computes exact l_inf operator norm ||M||_inf = max_i sum_{j<i} |M_{ij}| in 1 single vcadd + vcmax (1 barrier!):
    //   - Fast path (||M||_inf <= 0.50F, >99.9% chunks): writes Aqk(2K) + M(2K) + P1=I+M(2K) + invMode=1U (AIC 4-stage
    //   C_Inv).
    //     Mathematically guarantees ||(I-M)^{-1} - P_8||_inf <= 0.50^16 / 0.50 = 3.05e-5 << BF16 ULP (3.9e-3)!
    //   - Exact FP32 fallback (||M||_inf > 0.50F): runs full FP32 forward-sub into Akk_inv(2K) + invMode=0U!
    __aicore__ inline uint32_t Solve32Gated_Body(AscendC::LocalTensor<float> score,
                                                 AscendC::LocalTensor<float> brcbNegBeta,
                                                 AscendC::LocalTensor<float> inverse, AscendC::LocalTensor<float> mF32,
                                                 AscendC::LocalTensor<float> tmpA, AscendC::LocalTensor<float> gathered,
                                                 AscendC::LocalTensor<float> coefficients,
                                                 AscendC::LocalTensor<bfloat16_t> aqkOut, uint32_t validM)
    {
        SetCmpMaskDirect(Zeros8Ub());
        SetMask64();
        VSelScalar(tmpA, score[0], LowerTriU8Ub(), 16U);
        VSelScalar(mF32, score[kChunk * kChunk], StrictLowerRowU8Ub(), 16U);
        AscendC::PipeBarrier<PIPE_V>();

        if (__builtin_expect(validM < kChunk, false)) {
            AscendC::Duplicate<float>(tmpA[validM * kChunk], 0.0F, (kChunk - validM) * kChunk);
            AscendC::PipeBarrier<PIPE_V>();
        }
        SetMask32();
        VMul(mF32, mF32, brcbNegBeta, kChunk, 1, 1, 0, 4, 4, 1);
        SetMask64();
        VCastF32ToBf(aqkOut, tmpA, 16U);
        AscendC::PipeBarrier<PIPE_V>();

        // Overlap |M| (16), M->BF16 (16), and P1 = I + M (16) in ONE barrier!
        vabs(UbF32(tmpA), UbF32(mF32), 16U, 1, 1, 8, 8);
        VCastF32ToBf(aqkOut[kChunk * kChunk], mF32, 16U);
        SetCmpMaskDirect(Ones8Ub());
        VSelScalar(inverse, mF32, NonDiag32U8Ub(), 16U);
        AscendC::PipeBarrier<PIPE_V>();

        // Overlap P1->BF16 (16) with 1-instruction row-sum ||M||_inf (vcadd) in ONE barrier!
        VCastF32ToBf(aqkOut[2U * kChunk * kChunk], inverse, 16U);
        SetMask32();
        VCadd(gathered, tmpA, kChunk, 4U);
        AscendC::PipeBarrier<PIPE_V>();
        vcmax(UbF32(gathered[64]), UbF32(gathered), 1, 1, 1, 4, Order_t::VALUE_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
        const float infNorm = gathered.GetValue(64);
        auto invModeUb = aqkOut.template ReinterpretCast<uint32_t>()[3U * kChunk * kChunk / 2U];

        if (__builtin_expect(infNorm <= 0.50F, true)) {
            invModeUb.SetValue(0, 1U);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID5);
            return 1U;
        }

        // Exact FP32 32x32 forward substitution fallback -> overwrite aqkOut[1024..2048) & set invMode=0U!
        EnsureExactSolveTables();
        SetMask64();
        VDupF32(coefficients, 0.0F, 20U);
        SetCmpMaskDirect(Ones8Ub());
        AscendC::PipeBarrier<PIPE_V>();
        VSelScalar(inverse, coefficients, NonDiag40U8Ub(), 20U);
        VGatherU32(gathered, mF32, PackedLowerIdxUb(), 8U, 8U);
        AscendC::PipeBarrier<PIPE_V>();
        VBrcb(coefficients, gathered, 62U);
        AscendC::PipeBarrier<PIPE_V>();

        SetMask32();
        uint32_t coeffOff = 0U;
#pragma unroll
        for (uint32_t k = 0U; k + 1U < kChunk; ++k) {
            const uint32_t first = k + 1U;
            const uint32_t remaining = kChunk - first;
            VMla(inverse[first * 40U], inverse[k * 40U], coefficients[coeffOff], static_cast<uint8_t>(remaining), 1, 1,
                 0, 5, 0, 1);
            coeffOff += remaining * 8U;
            AscendC::PipeBarrier<PIPE_V>();
        }
        vconv_f322bf16r(UbBf16(aqkOut[kChunk * kChunk]), UbF32(inverse), kChunk, 1, 1, 2, 5);
        invModeUb.SetValue(0, 0U);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID5);
        return 0U;
    }

    // Path B ||M||_inf-gated S2 on Producer AIV: uses UB [0, 48.03) KiB (disjoint from gCum [74, 90), betaRawPad
    // [99, 100), and pending S0 v_b [100.25, 108.25)!).
    // Returns invMode (1 = AIC C_Inv, 0 = exact FP32 Akk_inv) so caller packs it directly into SmallSolveEpochPtr!
    template <bool FlushMte3 = true>
    __aicore__ __attribute__((noinline)) uint32_t RunS2_SolveGated32_SmallBh(uint32_t slot, uint32_t validM,
                                                                             GM_ADDR slotBase)
    {
        auto inverse = ubF32_[0 * kKiB / 4];               // [32, 40] FP32 =  5 KiB (BG0) -> [0, 5)
        auto mF32 = ubF32_[(5 * kKiB + 256) / 4];          // [32, 32] FP32 =  4 KiB (BG1) -> [5.25, 9.25)
        auto tmpA = ubF32_[(9 * kKiB + 512) / 4];          // [32, 32] FP32 =  4 KiB (BG2) -> [9.5, 13.5)
        auto gathered = ubF32_[(13 * kKiB + 768) / 4];     // [512]    FP32 =  2 KiB (BG3) -> [13.75, 15.75)
        auto coefficients = ubF32_[(16 * kKiB + 256) / 4]; // [496*8]  FP32 = 15.5 KiB (BG1) -> [16.25, 31.75)
        auto score = ubF32_[32 * kKiB / 4];                // [64, 32] FP32 =  8 KiB (BG0) -> [32, 40)
        auto negBeta = ubF32_[40 * kKiB / 4];              // [32]     FP32 = 128 B
        auto aqkOut = ubBf16_[42 * kKiB / 2];              // Aqk(2K)+M/Akk(2K)+P1(2K)+InvMode(32B) -> [42, 48.03)
        auto brcb = Brcb32Ub();                            // [32, 8]  FP32 =  1 KiB (BG3)

        CopyGmToUb32B(score, reinterpret_cast<__gm__ float *>(slotBase + kWsScoreF32Off), 1, 256);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

        SetMask32();
        VMuls(negBeta, BetaEffUb(slot), -1.0F, 1U);
        SetMask64();
        AscendC::PipeBarrier<PIPE_V>();
        VBrcb(brcb, negBeta, 4U);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t invMode =
            Solve32Gated_Body(score, brcb, inverse, mF32, tmpA, gathered, coefficients, aqkOut, validM);

        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAqkBf16Off), aqkOut, 1, 192);
        if constexpr (FlushMte3) {
            SyncVecPipe<AscendC::HardEvent::MTE3_S>();
            SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        return invMode;
    }

    // BaseKiB=74 on Consumer AIV Phase 2 repair (disjoint from StateUb [0,64)!).
    template <uint32_t BaseKiB = 0U>
    __aicore__ inline void RunS2_SolveExact32(uint32_t slot, uint32_t validM, GM_ADDR slotBase)
    {
        EnsureExactSolveTables();
        auto inverse = ubF32_[(BaseKiB + 0) * kKiB / 4];
        auto mF32 = ubF32_[((BaseKiB + 5) * kKiB + 256) / 4];
        auto tmpA = ubF32_[((BaseKiB + 9) * kKiB + 512) / 4];
        auto gathered = ubF32_[((BaseKiB + 13) * kKiB + 768) / 4];
        auto coefficients = ubF32_[((BaseKiB + 16) * kKiB + 256) / 4];
        auto score = ubF32_[(BaseKiB + 32) * kKiB / 4];
        auto negBeta = ubF32_[(BaseKiB + 40) * kKiB / 4];
        auto aqkOut = ubBf16_[(BaseKiB + 42) * kKiB / 2];
        auto brcb = Brcb32Ub();

        CopyGmToUb32B(score, reinterpret_cast<__gm__ float *>(slotBase + kWsScoreF32Off), 1, 256);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

        SetMask32();
        VMuls(negBeta, BetaEffUb(slot), -1.0F, 1U);
        SetMask64();
        VDupF32(coefficients, 0.0F, 20U);
        SetCmpMaskDirect(Ones8Ub());
        AscendC::PipeBarrier<PIPE_V>();
        VBrcb(brcb, negBeta, 4U);
        VSelScalar(inverse, coefficients, NonDiag40U8Ub(), 20U);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        AscendC::PipeBarrier<PIPE_V>();
        Solve32Exact_Body<false>(score, brcb, inverse, mF32, tmpA, gathered, coefficients, aqkOut, validM);

        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAqkBf16Off), aqkOut, 1, 128);
        SyncVecPipe<AscendC::HardEvent::MTE3_S>();
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
    }

    __aicore__ inline void StoreChunkState(uint32_t chunkSlotIdx, uint32_t hv, const FlashKdaFwdTiling &t,
                                           const FlashKdaFwdPtrs &ptrs)
    {
        if ((t.outputMask & kOutBitChunkStates) == 0U) {
            return;
        }
        DrainPendingMte3();
        auto hUb = StateUb();
        auto hBf0 = ubBf16_[136 * kKiB / 2];
        auto hBf1 = ubBf16_[152 * kKiB / 2];
        __gm__ bfloat16_t *dstBase =
            reinterpret_cast<__gm__ bfloat16_t *>(ptrs.chunkStates) + (uint64_t(chunkSlotIdx) * t.HV + hv) * 16384ULL;
        if (!t.stateVFirst) {
            AscendC::Cast(hBf0, hUb[0], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
            AscendC::Cast(hBf1, hUb[8192], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            CopyUbToGm32B(dstBase, hBf0, 1, 512);
            CopyUbToGm32B(dstBase + 8192U, hBf1, 1, 512);
            SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
        } else {
            auto tmpF32 = ubF32_[74 * kKiB / 4];
            auto tmpBf16 = ubBf16_[106 * kKiB / 2];
            auto gCol = StateCol512Ub();
            for (uint32_t kHalf = 0; kHalf < 2U; ++kHalf) {
                for (uint32_t vHalf = 0; vHalf < 2U; ++vHalf) {
                    for (uint32_t vRow = 0; vRow < 64U; ++vRow) {
                        AscendC::Gather(tmpF32[vRow * 64U], hUb[kHalf * 8192U], gCol, (vHalf * 64U + vRow) * 4U, 64U);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(tmpBf16, tmpF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StridedStore2D<bfloat16_t>(dstBase + vHalf * 8192ULL + kHalf * 64ULL, tmpBf16, 64U, 64U, 128ULL);
                    SyncVecPipe<AscendC::HardEvent::MTE3_V>();
                }
            }
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
            SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
        }
    }

    __aicore__ inline void StoreFinalState(uint32_t seqId, uint32_t hv, const FlashKdaFwdTiling &t,
                                           const FlashKdaFwdPtrs &ptrs)
    {
        if ((t.outputMask & kOutBitFinalState) == 0U) {
            return;
        }
        auto hUb = StateUb();
        const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
        auto fp = reinterpret_cast<__gm__ float *>(ptrs.finalState) + off;
        auto bf = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.finalState) + off;
        auto hBf0 = ubBf16_[136 * kKiB / 2];
        auto hBf1 = ubBf16_[152 * kKiB / 2];
        if (!t.stateVFirst) {
            if (t.finalStateIsFp32) {
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(fp, hUb[0], 1, 1024);
                CopyUbToGm32B(fp + 8192U, hUb[8192], 1, 1024);
            } else {
                AscendC::Cast(hBf0, hUb[0], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
                AscendC::Cast(hBf1, hUb[8192], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(bf, hBf0, 1, 512);
                CopyUbToGm32B(bf + 8192U, hBf1, 1, 512);
            }
        } else {
            auto tmpF32 = ubF32_[74 * kKiB / 4];
            auto gCol = StateCol512Ub();
            for (uint32_t kHalf = 0; kHalf < 2U; ++kHalf) {
                for (uint32_t vHalf = 0; vHalf < 2U; ++vHalf) {
                    for (uint32_t vRow = 0; vRow < 64U; ++vRow) {
                        AscendC::Gather(tmpF32[vRow * 64U], hUb[kHalf * 8192U], gCol, (vHalf * 64U + vRow) * 4U, 64U);
                    }
                    if (t.finalStateIsFp32) {
                        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                        StridedStore2D<float>(fp + vHalf * 8192ULL + kHalf * 64ULL, tmpF32, 64U, 64U, 128ULL);
                    } else {
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(hBf0, tmpF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
                        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                        StridedStore2D<bfloat16_t>(bf + vHalf * 8192ULL + kHalf * 64ULL, hBf0, 64U, 64U, 128ULL);
                    }
                    SyncVecPipe<AscendC::HardEvent::MTE3_V>();
                }
            }
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // Inter-Task Linked boundary (FP32 KV final_state or no final_state, hasInitialState==0):
    //   Stores StateUb [0, 64) KiB and zeroes it for next task WITHOUT touching [74, 192) KiB or draining
    //   pending S0/S2 MTE3 / gCum prefetch EVENT_ID6!
    __aicore__ inline void StoreFinalStateAndZeroLinked(uint32_t seqId, uint32_t hv, const FlashKdaFwdTiling &t,
                                                        const FlashKdaFwdPtrs &ptrs)
    {
        auto hUb = StateUb();
        if ((t.outputMask & kOutBitFinalState) != 0U) {
            const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
            auto fp = reinterpret_cast<__gm__ float *>(ptrs.finalState) + off;
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            CopyUbToGm32B(fp, hUb[0], 1, 1024);
            CopyUbToGm32B(fp + 8192U, hUb[8192], 1, 1024);
            SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        } else {
            AscendC::PipeBarrier<PIPE_V>();
        }
        SetMask64();
        VDupF32(hUb[0], 0.0F, 128U);
        VDupF32(hUb[8192], 0.0F, 128U);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SaveSegEndAndZeroLinked(GM_ADDR dstGm, bool storeFinal, uint32_t seqId, uint32_t hv,
                                                   const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        auto hUb = StateUb();
        auto *dst = reinterpret_cast<__gm__ float *>(dstGm);
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(dst, hUb[0], 1, 1024);
        CopyUbToGm32B(dst + 8192U, hUb[8192], 1, 1024);
        if (storeFinal && ((t.outputMask & kOutBitFinalState) != 0U)) {
            const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
            auto fp = reinterpret_cast<__gm__ float *>(ptrs.finalState) + off;
            CopyUbToGm32B(fp, hUb[0], 1, 1024);
            CopyUbToGm32B(fp + 8192U, hUb[8192], 1, 1024);
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SetMask64();
        VDupF32(hUb[0], 0.0F, 128U);
        VDupF32(hUb[8192], 0.0F, 128U);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // S0: Fused Norm + Gate + 8x4 Cumsum + Factors + V_b for one full [32, 128] chunk in UB!
    template <uint32_t SaveKey, uint32_t GateKey>
    __aicore__ inline void
    RunS0_Chunk32(uint32_t slot, uint32_t seqId, uint32_t tok0, uint32_t validM, uint32_t hk, uint32_t hv, bool emitPub,
                  GM_ADDR slotBase, const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs,
                  bool hasNextPrefetch = false, uint32_t nextTok0 = 0U, uint32_t nextValidM = 0U, bool fuseS2 = false,
                  uint32_t s2Slot = 0U, uint32_t s2ValidM = kChunk, GM_ADDR s2SlotBase = nullptr,
                  bool emitGLastGm = false, uint32_t nextSeqId = kInvalidHead, uint32_t nextHv = kInvalidHead,
                  bool signalP1S0aEarly = false, bool p1S1ReadyEarly = false, GM_ADDR midS6CurSlot = nullptr,
                  GM_ADDR midS6NxtSlot = nullptr, bool midS6WriteNext = false)
    {
        if constexpr (GateKey == 0) {
            const uint32_t pSeq = (nextSeqId == kInvalidHead) ? seqId : nextSeqId;
            const uint32_t pHv = (nextHv == kInvalidHead) ? hv : nextHv;
            RunS0_SafeGate32<SaveKey>(slot, seqId, tok0, validM, hk, hv, emitPub, slotBase, t, ptrs, hasNextPrefetch,
                                      nextTok0, nextValidM, fuseS2, s2Slot, s2ValidM, s2SlotBase, emitGLastGm, pSeq,
                                      pHv, signalP1S0aEarly, p1S1ReadyEarly, midS6CurSlot, midS6NxtSlot,
                                      midS6WriteNext);
        } else {
            RunS0_GeneralGate32<SaveKey>(slot, seqId, tok0, validM, hk, hv, emitPub, slotBase, t, ptrs);
            if (signalP1S0aEarly) {
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
            }
        }
    }

    // S2: SaveKey==0 offloads 32x32 inversion to Cube (only masks Aqk, M=-beta*L, P1=I+M in ~0.08us!);
    //     Uses [159, 181) + [186, 192) KiB -> 100% disjoint from prefetched gCum([74,90)), betaRawPad([99,100)), S6
    //     MTE3!
    template <uint32_t SaveKey, uint32_t GateKey>
    __aicore__ __attribute__((noinline)) void RunS2_Solve32(uint32_t slot, uint32_t seqId, uint32_t tok0,
                                                            uint32_t validM, uint32_t hv, GM_ADDR slotBase,
                                                            const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        if constexpr (SaveKey == 0) {
            auto inverse = ubF32_[125 * kKiB / 4];              // [32, 40] FP32 =  5 KiB (BG0) -> [125.0, 130.0)
            auto mF32 = ubF32_[(130 * kKiB + 256) / 4];         // [32, 32] FP32 =  4 KiB (BG1) -> [130.25, 134.25)
            auto tmpA = ubF32_[(134 * kKiB + 512) / 4];         // [32, 32] FP32 =  4 KiB (BG2) -> [134.5, 138.5)
            auto gathered = ubF32_[(138 * kKiB + 768) / 4];     // [512]    FP32 =  2 KiB (BG3) -> [138.75, 140.75)
            auto coefficients = ubF32_[(141 * kKiB + 256) / 4]; // [496*8]  FP32 = 15.5 KiB (BG1) -> [141.25, 156.75)
            auto negBeta = ubF32_[157 * kKiB / 4];              // [32]     FP32 = 128 B
            auto score = ubF32_[159 * kKiB / 4];                // [64, 32] FP32 =  8 KiB (BG0) -> [159.0, 167.0)
            auto aqkOut = ubBf16_[(185 * kKiB + 512) / 2]; // Aqk(2K)+M/Akk(2K)+P1(2K)+InvMode(32B) -> [185.5, 191.53)
            auto brcb = Brcb32Ub();

            if (__builtin_expect(s0Mte3Pending_, true)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                s0Mte3Pending_ = false;
            }
            if (__builtin_expect(s6Mte3Pending_, false)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                s6Mte3Pending_ = false;
            }
            if (__builtin_expect(hSpecMte3Pending_, false)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                hSpecMte3Pending_ = false;
            }

            auto scoreGm = reinterpret_cast<__gm__ float *>(slotBase + kWsScoreF32Off);
            CopyGmToUb32B(score, scoreGm, 1, 256); // 8 KiB
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

            // Overlap -beta and brcb with 8 KiB score MTE2 load
            SetMask32();
            VMuls(negBeta, BetaEffUb(slot), -1.0F, 1U);
            SetMask64();
            AscendC::PipeBarrier<PIPE_V>();
            VBrcb(brcb, negBeta, 4U);

            if (__builtin_expect(s2Mte3Pending_, true)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                s2Mte3Pending_ = false;
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
            AscendC::PipeBarrier<PIPE_V>();
            Solve32Gated_Body(score, brcb, inverse, mF32, tmpA, gathered, coefficients, aqkOut, validM);

            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAqkBf16Off), aqkOut, 1, 193);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            s2Mte3Pending_ = true;
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
            return;
        }

        // SaveKey == 1: exact FP32 32x32 solve + optional public Aqk/Akk exports
        EnsureExactSolveTables();
        auto inverse = ubF32_[74 * kKiB / 4];
        auto mF32 = ubF32_[(79 * kKiB + 256) / 4];
        auto tmpA = ubF32_[(83 * kKiB + 512) / 4];
        auto gathered = ubF32_[(87 * kKiB + 768) / 4];
        auto coefficients = ubF32_[(90 * kKiB + 256) / 4];
        auto score = ubF32_[106 * kKiB / 4];
        auto negBeta = ubF32_[114 * kKiB / 4];
        auto aqkOut = ubBf16_[116 * kKiB / 2];
        auto akkOut = aqkOut[kChunk * kChunk];
        auto brcb = Brcb32Ub();

        auto scoreGm = reinterpret_cast<__gm__ float *>(slotBase + kWsScoreF32Off);
        CopyGmToUb32B(score, scoreGm, 1, 256);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);

        SetMask32();
        VMuls(negBeta, BetaEffUb(slot), -1.0F, 1U);
        SetMask64();
        VDupF32(coefficients, 0.0F, 20U);
        SetCmpMaskDirect(Ones8Ub());
        AscendC::PipeBarrier<PIPE_V>();
        VBrcb(brcb, negBeta, 4U);
        VSelScalar(inverse, coefficients, NonDiag40U8Ub(), 20U);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
        AscendC::PipeBarrier<PIPE_V>();
        Solve32Exact_Body<true>(score, brcb, inverse, mF32, tmpA, gathered, coefficients, aqkOut, validM, t.scale);
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();

        auto aqkWsGm = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAqkBf16Off);
        CopyUbToGm32B(aqkWsGm, aqkOut, 1, 128);
        if constexpr (SaveKey == 1) {
            if (t.outputMask & kOutBitAqk) {
                StoreMatrix32Public(ptrs.aqk, aqkOut, seqId, tok0, validM, hv, t);
            }
            if (t.outputMask & kOutBitAkk) {
                StoreMatrix32Public(ptrs.akk, akkOut, seqId, tok0, validM, hv, t);
            }
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // S4 (SaveKey == 1 only): v_new = u - wH + optional public exports (w, u, v_new)
    __aicore__ inline void RunS4_Save(uint32_t seqId, uint32_t tok0, uint32_t validM, uint32_t hv, GM_ADDR slotBase,
                                      const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        auto uUb = ubF32_[74 * kKiB / 4];      // [32, 128] = 16 KiB
        auto whUb = ubF32_[90 * kKiB / 4];     // [32, 128] = 16 KiB
        auto vnBf16 = ubBf16_[106 * kKiB / 2]; // [32, 128] =  8 KiB
        auto uBf16 = ubBf16_[114 * kKiB / 2];  // [32, 128] =  8 KiB
        auto wBf16 = ubBf16_[122 * kKiB / 2];  // [32, 128] =  8 KiB

        auto uGm = reinterpret_cast<__gm__ float *>(slotBase + kWsUF32Off);
        auto whGm = reinterpret_cast<__gm__ float *>(slotBase + kWsWhF32Off);
        CopyGmToUb32B(uUb, uGm, 1, 512);
        CopyGmToUb32B(whUb, whGm, 1, 512);
        if (t.outputMask & kOutBitW) {
            auto wWsGm = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsWBf16Off);
            CopyGmToUb32B(wBf16, wWsGm, 1, 256);
        }
        SyncVecPipe<AscendC::HardEvent::MTE2_V>();

        if (t.outputMask & kOutBitU) {
            AscendC::Cast(uBf16, uUb, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            StoreHeadMajorBf16(ptrs.u, uBf16, seqId, tok0, validM, hv, t);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (t.outputMask & kOutBitW) {
            SyncVecPipe<AscendC::HardEvent::MTE2_MTE3>();
            StoreHeadMajorBf16(ptrs.w, wBf16, seqId, tok0, validM, hv, t);
        }

        AscendC::Sub(uUb, uUb, whUb, 64U, 64, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        if (__builtin_expect(validM < kChunk, false)) {
            AscendC::Duplicate<float>(uUb[validM * kHeadDim], 0.0F, (kChunk - validM) * kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Cast(vnBf16, uUb, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();

        auto vnWsGm = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsVNewBf16Off);
        CopyUbToGm32B(vnWsGm, vnBf16, 1, 256);
        if (t.outputMask & kOutBitVNew) {
            StoreHeadMajorBf16(ptrs.vNew, vnBf16, seqId, tok0, validM, hv, t);
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // Pre-decay Half-0 of H_fp32 (rows 0..63) + broadcast gLast[0..127] BEFORE CrossCoreWaitFlag(DeltaReady):
    //   Runs ~144 vector repeats (~260 ns) while AIC finishes FwdH -> hides DeltaReady wait & shrinks RecMII!
    __aicore__ inline void RunS6_PreDecayHalf0(uint32_t slot)
    {
        auto hUb = StateUb();
        auto gLast = GLastUb(slot);
        auto brcb0 = ubF32_[(90 * kKiB + 768) / 4];
        auto brcb1 = ubF32_[(92 * kKiB + 768) / 4];
        if (__builtin_expect(hSpecMte3Pending_, false)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            hSpecMte3Pending_ = false;
        }
        SetMask64();
        VBrcb(brcb0, gLast[0], 8U);
        VBrcb(brcb1, gLast[64], 8U);
        AscendC::PipeBarrier<PIPE_V>();
        VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 16, 16, 1);
        VMul(hUb[64], hUb[64], brcb0, 64U, 1, 1, 0, 16, 16, 1);
    }

    // S6: Double-buffered FP32 UB state update H = exp(g_last)*H + deltaH -> H_bf16 (into nextHSlotBase)
    // SaveKey==0 uses 4x16 KiB bank-group-staggered ping-pong with async MTE3 (zero MTE3 drain!).
    template <uint32_t SaveKey>
    __aicore__ __attribute__((noinline)) void
    RunS6_UpdateState(uint32_t slot, uint32_t seqId, uint32_t tok0, uint32_t validM, uint32_t hv, bool writeNextH,
                      GM_ADDR curSlotBase, GM_ADDR nextSlotBase, const FlashKdaFwdTiling &t,
                      const FlashKdaFwdPtrs &ptrs, bool preDecayed = false)
    {
        auto hUb = StateUb(); // [128, 128] FP32 = 64 KiB (BG0)
        auto gLast = GLastUb(slot);
        auto dhGm = reinterpret_cast<__gm__ float *>(curSlotBase + kWsDeltaHF32Off);
        auto hWsGm = reinterpret_cast<__gm__ bfloat16_t *>(nextSlotBase + kWsHBf16Off);

        if constexpr (SaveKey == 0) {
            // 2-Tile Full-Bandwidth double-buffered S6 (64 rows = 32 KiB per burst, antipodal BG2 dh0/dh1 vs BG0 hUb):
            //   dh0  [108.5,  140.5)  BG2 -> disjoint from gCum([74,90)), betaRawPad([99,100)), v_b([100.25,108.25))
            //   hBf0 [140.75, 156.75) BG3 -> disjoint from dh0, v_b, dh1
            //   dh1  [157.5,  189.5)  BG2 -> disjoint from v_b (0 wait on s0Mte3Pending_!), overlaps all of half-0!
            //   hBf1 [124.75, 140.75) BG3 -> reuses dead upper half of dh0, disjoint from hBf0 & next S0
            //   [100.25,124.5)!
            auto brcb0 = ubF32_[(90 * kKiB + 768) / 4];  // [64, 8] FP32   =  2 KiB (BG3) -> [90.75, 92.75)
            auto brcb1 = ubF32_[(92 * kKiB + 768) / 4];  // [64, 8] FP32   =  2 KiB (BG3) -> [92.75, 94.75)
            auto dh0 = ubF32_[(108 * kKiB + 512) / 4];   // [64, 128] FP32 = 32 KiB (BG2) -> [108.5, 140.5)
            auto hBf0 = ubBf16_[(140 * kKiB + 768) / 2]; // [64, 128] BF16 = 16 KiB (BG3) -> [140.75, 156.75)
            auto dh1 = ubF32_[(157 * kKiB + 512) / 4];   // [64, 128] FP32 = 32 KiB (BG2) -> [157.5, 189.5)
            auto hBf1 = ubBf16_[(124 * kKiB + 768) / 2]; // [64, 128] BF16 = 16 KiB (BG3) -> [124.75, 140.75)

            if (__builtin_expect(s6Mte3Pending_, false)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                s6Mte3Pending_ = false;
            }
            if (__builtin_expect(hSpecMte3Pending_, false)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                hSpecMte3Pending_ = false;
            }
            // Issue half-0 32 KiB deltaH immediately (disjoint from S0 v_b & S2!)
            CopyGmToUb32B(dh0, dhGm, 1, 1024);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);

            SetMask64();
            if (__builtin_expect(!preDecayed, false)) {
                VBrcb(brcb0, gLast[0], 8U);
                VBrcb(brcb1, gLast[64], 8U);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // Drain S2 MTE3 (if any) then launch half-1 32 KiB deltaH right behind dh0!
            // Note: S0 Qg/Kg/Kbg [158, 184.25) was already drained during v_b (EVENT_ID7); pending S0 v_b lives in
            // [100.25, 108.25) which is 100% disjoint from dh0/dh1/hBf0/hBf1 -> ZERO wait on s0Mte3Pending_!
            if (__builtin_expect(s2Mte3Pending_, true)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                s2Mte3Pending_ = false;
            }
            CopyGmToUb32B(dh1, dhGm + 8192U, 1, 1024);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

            if (__builtin_expect(preDecayed, true)) {
                // Half-0 already decayed BEFORE DeltaReady -> decay half-1 NOW to hide dh0 MTE2 (~230 ns)!
                VMul(hUb[8192], hUb[8192], brcb1, 64U, 1, 1, 0, 16, 16, 1);
                VMul(hUb[8192 + 64], hUb[8192 + 64], brcb1, 64U, 1, 1, 0, 16, 16, 1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
                AscendC::PipeBarrier<PIPE_V>();
                VAdd(hUb[0], hUb[0], dh0, 128U);
            } else {
                // Decay half-0 (rows 0..63, 128 reps) -> hides dh0 MTE2!
                VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 16, 16, 1);
                VMul(hUb[64], hUb[64], brcb0, 64U, 1, 1, 0, 16, 16, 1);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
                AscendC::PipeBarrier<PIPE_V>();
                VAdd(hUb[0], hUb[0], dh0, 128U);
                // Decay half-1 (rows 64..127, 128 reps) while waiting for dh1!
                VMul(hUb[8192], hUb[8192], brcb1, 64U, 1, 1, 0, 16, 16, 1);
                VMul(hUb[8192 + 64], hUb[8192 + 64], brcb1, 64U, 1, 1, 0, 16, 16, 1);
            }
            if (__builtin_expect(writeNextH, true)) {
                AscendC::PipeBarrier<PIPE_V>();
                VCastF32ToBf(hBf0, hUb[0], 128U);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                CopyUbToGm32B(hWsGm, hBf0, 1, 512);
            } else {
                AscendC::PipeBarrier<PIPE_V>();
            }

            // Update half-1 (rows 64..127, 128 reps), hoist V_MTE2 immediately so next S0 overlaps VCast+MTE3!
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
            VAdd(hUb[8192], hUb[8192], dh1, 128U);
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
            if (__builtin_expect(writeNextH, true)) {
                AscendC::PipeBarrier<PIPE_V>();
                VCastF32ToBf(hBf1, hUb[8192], 128U);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                CopyUbToGm32B(hWsGm + 8192U, hBf1, 1, 512);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                s6Mte3Pending_ = true;
            }
            return;
        }

        auto dh0 = ubF32_[74 * kKiB / 4];    // [64, 128] FP32 = 32 KiB
        auto dh1 = ubF32_[106 * kKiB / 4];   // [64, 128] FP32 = 32 KiB
        auto hBf0 = ubBf16_[138 * kKiB / 2]; // [64, 128] BF16 = 16 KiB
        auto hBf1 = ubBf16_[154 * kKiB / 2]; // [64, 128] BF16 = 16 KiB
        auto brcb0 = ubF32_[170 * kKiB / 4]; // [64, 8] FP32 = 2 KiB
        auto brcb1 = ubF32_[172 * kKiB / 4]; // [64, 8] FP32 = 2 KiB

        // Issue half-0 deltaH MTE2 load first
        CopyGmToUb32B(dh0, dhGm, 1, 1024);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
        // Issue half-1 deltaH MTE2 load right after so it overlaps with half-0 decay + add + cast!
        CopyGmToUb32B(dh1, dhGm + 8192U, 1, 1024);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);

        // Compute exp(g_last[0..127]) and broadcast while deltaH loads!
        AscendC::Maxs(gLast, gLast, -85.0F, 64U, 2, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(gLast, gLast, 85.0F, 64U, 2, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(gLast, gLast, 64U, 2, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(brcb0, gLast[0], 8U, {1, 8});
        AscendC::Brcb(brcb1, gLast[64], 8U, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();

        // Decay half 0 of H_fp32 (rows 0..63)
        AscendC::Mul(hUb[0], hUb[0], brcb0, 64U, 64U, {1, 1, 0, 16, 16, 1});
        AscendC::Mul(hUb[64], hUb[64], brcb0, 64U, 64U, {1, 1, 0, 16, 16, 1});
        // Decay half 1 of H_fp32 (rows 64..127) while waiting for dh0
        AscendC::Mul(hUb[8192], hUb[8192], brcb1, 64U, 64U, {1, 1, 0, 16, 16, 1});
        AscendC::Mul(hUb[8192 + 64], hUb[8192 + 64], brcb1, 64U, 64U, {1, 1, 0, 16, 16, 1});
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
        AscendC::PipeBarrier<PIPE_V>();

        // Update half 0 + cast + emit MTE3 while half 1 loads/finishes
        AscendC::Add(hUb[0], hUb[0], dh0, 64U, 128, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        if (__builtin_expect(writeNextH, true)) {
            AscendC::Cast(hBf0, hUb[0], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            CopyUbToGm32B(hWsGm, hBf0, 1, 512);
        }

        // Update half 1 + cast + emit MTE3
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        AscendC::Add(hUb[8192], hUb[8192], dh1, 64U, 128, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        if (__builtin_expect(writeNextH, true)) {
            AscendC::Cast(hBf1, hUb[8192], AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            CopyUbToGm32B(hWsGm + 8192U, hBf1, 1, 512);
        }

        if constexpr (SaveKey == 1) {
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
            auto qgH = ubF32_[74 * kKiB / 4];     // [32, 128] = 16 KiB
            auto oIntra = ubF32_[90 * kKiB / 4];  // [32, 128] = 16 KiB
            auto oBf16 = ubBf16_[106 * kKiB / 2]; // [32, 128] =  8 KiB
            auto qghGm = reinterpret_cast<__gm__ float *>(curSlotBase + kWsQgHF32Off);
            auto oiGm = reinterpret_cast<__gm__ float *>(curSlotBase + kWsOIntraF32Off);
            CopyGmToUb32B(qgH, qghGm, 1, static_cast<uint16_t>(validM * (kHeadDim / 8U)));
            CopyGmToUb32B(oIntra, oiGm, 1, static_cast<uint16_t>(validM * (kHeadDim / 8U)));
            SyncVecPipe<AscendC::HardEvent::MTE2_V>();
            AscendC::Muls(qgH, qgH, t.scale, 64U, static_cast<uint8_t>(validM * 2U), {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(qgH, qgH, oIntra, 64U, static_cast<uint8_t>(validM * 2U), {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(oBf16, qgH, AscendC::RoundMode::CAST_RINT, 64U, static_cast<uint8_t>(validM * 2U),
                          {1, 1, 4, 8});
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            const uint64_t outRowStride = uint64_t(t.HV) * kHeadDim;
            const uint64_t outOff = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.S * outRowStride : 0ULL) +
                                    uint64_t(tok0) * outRowStride + uint64_t(hv) * kHeadDim;
            StridedStore2D<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t *>(ptrs.attnOut) + outOff, oBf16, validM,
                                       kHeadDim, outRowStride);
        }

        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
    }

    // 2-AIV Single-Stream S6 Mid-S0 (called at balanced midpoint of fast32 S0 after VExp+Norm, or before Slow path!):
    //   Preserves gCum/betaRawPad (EVENT_ID6), vBf16 (EVENT_ID3), expPlus/qF32_32/kF32_32, S2 MTE3 [185.5,191.5).
    //   Uses [32,48) hBf (EVENT_ID3), [48,64) dhB (EVENT_ID0), [133.75,149.75) dhA (BG3), [183.25,185.5) gLast+brcb0!
    __aicore__ __attribute__((noinline)) void RunS6_UpdateStateHalf_Mid(bool writeNextH, GM_ADDR curSlotBase,
                                                                        GM_ADDR nextSlotBase)
    {
        auto hUb = StateUb();                            // [0, 32) KiB (BG0)
        auto hBfA = ubBf16_[32 * kKiB / 2];              // [32, 40) KiB (BG0) - disjoint from S0 & c1's [48, 64)!
        auto hBfB = ubBf16_[40 * kKiB / 2];              // [40, 48) KiB (BG0)
        auto dhB = ubF32_[48 * kKiB / 4];                // [48, 64) KiB (BG0) - reuses c1's finished highBank!
        auto dhA = ubF32_[(117 * kKiB + 256) / 4];       // [117.25, 133.25) (BG1) - dead expPlus after VExp!
        auto gLastHalf = ubF32_[(183 * kKiB + 256) / 4]; // [183.25, 183.5) (BG1) - disjoint from S0 & S2!
        auto brcb0 = ubF32_[(183 * kKiB + 512) / 4];     // [183.5, 185.5) (BG2) - ends exactly at 185.5!

        const uint32_t kHalf = subIdx_;
        auto gLastGm = reinterpret_cast<__gm__ float *>(curSlotBase + kWsQTopOff) + kHalf * 64U;
        auto dhGm = reinterpret_cast<__gm__ float *>(curSlotBase + kWsDeltaHF32Off) + kHalf * 8192U;
        auto hWsGm = reinterpret_cast<__gm__ bfloat16_t *>(nextSlotBase + kWsHBf16Off) + kHalf * 8192U;

        // Wait previous c0's [32, 48) and c1's [48, 64) MTE3 if any (already >1.5us old -> 0 ns wait!)
        if (__builtin_expect(s6MidMte3Pending_, false)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            s6MidMte3Pending_ = false;
        }
        if (__builtin_expect(s6HighMte3Pending_, false)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            s6HighMte3Pending_ = false;
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        CopyGmToUb32B(gLastHalf, gLastGm, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        CopyGmToUb32B(dhA, dhGm, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        CopyGmToUb32B(dhB, dhGm + 4096U, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        SetMask64();
        VBrcb(brcb0, gLastHalf, 8U);
        AscendC::PipeBarrier<PIPE_V>();

        VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 16, 16, 1);
        VMul(hUb[64], hUb[64], brcb0, 64U, 1, 1, 0, 16, 16, 1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::PipeBarrier<PIPE_V>();
        VAdd(hUb[0], hUb[0], dhA, 64U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        VAdd(hUb[4096], hUb[4096], dhB, 64U);
        if (__builtin_expect(writeNextH, true)) {
            AscendC::PipeBarrier<PIPE_V>();
            VCastF32ToBf(hBfA, hUb[0], 64U);
            VCastF32ToBf(hBfB, hUb[4096], 64U);
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            CopyUbToGm32B(hWsGm, hBfA, 1, 512);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            s6MidMte3Pending_ = true;
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    // 2-AIV single-stream split S6: each AIV updates its 64 rows [64, 128] FP32 (single 16 KiB burst!)
    //   useHighBank=true writes hBf to [48, 64) KiB (disjoint from S0 [74,192) & Mid [32,48) -> ZERO MTE3 wait in S0!)
    __aicore__ __attribute__((noinline)) void RunS6_UpdateStateHalf(bool writeNextH, GM_ADDR curSlotBase,
                                                                    GM_ADDR nextSlotBase, bool useHighBank = false)
    {
        auto hUb = StateUb();                           // [64, 128] FP32 = 32 KiB (BG0)
        auto gLastHalf = ubF32_[(90 * kKiB + 256) / 4]; // [64] FP32      = 256 B  (BG1)
        auto brcb0 = ubF32_[(90 * kKiB + 768) / 4];     // [64, 8] FP32   = 2 KiB  (BG3)
        auto dhA = ubF32_[(108 * kKiB + 256) / 4];      // [32, 128] FP32 = 16 KiB (BG1)
        auto hBfA = useHighBank ? ubBf16_[48 * kKiB / 2] : ubBf16_[(124 * kKiB + 512) / 2];
        auto hBfB = useHighBank ? ubBf16_[56 * kKiB / 2] : ubBf16_[(132 * kKiB + 512) / 2];
        auto dhB = ubF32_[(141 * kKiB + 256) / 4]; // [32, 128] FP32 = 16 KiB (BG1)

        const uint32_t kHalf = subIdx_;
        auto gLastGm = reinterpret_cast<__gm__ float *>(curSlotBase + kWsQTopOff) + kHalf * 64U;
        auto dhGm = reinterpret_cast<__gm__ float *>(curSlotBase + kWsDeltaHF32Off) + kHalf * 8192U;
        auto hWsGm = reinterpret_cast<__gm__ bfloat16_t *>(nextSlotBase + kWsHBf16Off) + kHalf * 8192U;

        CopyGmToUb32B(gLastHalf, gLastGm, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        CopyGmToUb32B(dhA, dhGm, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        CopyGmToUb32B(dhB, dhGm + 4096U, 1, 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        SetMask64();
        VBrcb(brcb0, gLastHalf, 8U);
        AscendC::PipeBarrier<PIPE_V>();

        VMul(hUb[0], hUb[0], brcb0, 64U, 1, 1, 0, 16, 16, 1);
        VMul(hUb[64], hUb[64], brcb0, 64U, 1, 1, 0, 16, 16, 1);

        if (__builtin_expect(s6Mte3Pending_, false)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            s6Mte3Pending_ = false;
        }
        if (__builtin_expect(useHighBank && s6HighMte3Pending_, false)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            s6HighMte3Pending_ = false;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::PipeBarrier<PIPE_V>();
        VAdd(hUb[0], hUb[0], dhA, 64U);
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        VAdd(hUb[4096], hUb[4096], dhB, 64U);
        if (__builtin_expect(writeNextH, true)) {
            AscendC::PipeBarrier<PIPE_V>();
            VCastF32ToBf(hBfA, hUb[0], 64U);
            VCastF32ToBf(hBfB, hUb[4096], 64U);
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            CopyUbToGm32B(hWsGm, hBfA, 1, 512); // Single contiguous 16 KiB async burst!
            if (useHighBank) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                s6HighMte3Pending_ = true;
            } else {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                s6Mte3Pending_ = true;
            }
        }
    }

private:
    // 2-level 8x4 blocked prefix scan on [32, 128] FP32 (used when only 8 KiB scratch t0/t1 is available)
    __aicore__ inline void Cumsum32x128(AscendC::LocalTensor<float> gate, AscendC::LocalTensor<float> t0,
                                        AscendC::LocalTensor<float> t1)
    {
        // Level 1: 8 groups of 4 rows in parallel
        AscendC::Add(gate[1 * 128], gate[1 * 128], gate[0 * 128], 64U, 8U, {1, 1, 1, 64, 64, 64});
        AscendC::Add(gate[1 * 128 + 64], gate[1 * 128 + 64], gate[0 * 128 + 64], 64U, 8U, {1, 1, 1, 64, 64, 64});
        AscendC::Add(gate[3 * 128], gate[3 * 128], gate[2 * 128], 64U, 8U, {1, 1, 1, 64, 64, 64});
        AscendC::Add(gate[3 * 128 + 64], gate[3 * 128 + 64], gate[2 * 128 + 64], 64U, 8U, {1, 1, 1, 64, 64, 64});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(gate[2 * 128], gate[2 * 128], gate[1 * 128], 64U, 8U, {1, 1, 1, 64, 64, 64});
        AscendC::Add(gate[2 * 128 + 64], gate[2 * 128 + 64], gate[1 * 128 + 64], 64U, 8U, {1, 1, 1, 64, 64, 64});
        AscendC::Add(gate[3 * 128], gate[3 * 128], gate[1 * 128], 64U, 8U, {1, 1, 1, 64, 64, 64});
        AscendC::Add(gate[3 * 128 + 64], gate[3 * 128 + 64], gate[1 * 128 + 64], 64U, 8U, {1, 1, 1, 64, 64, 64});
        AscendC::PipeBarrier<PIPE_V>();

        // Level 2: Kogge-Stone scan over the 8 group totals (rows 3, 7, 11, 15, 19, 23, 27, 31)
        AscendC::Copy(t0.template ReinterpretCast<uint32_t>(), gate[3 * 128].template ReinterpretCast<uint32_t>(), 64U,
                      2U, {1, 1, 8, 8});
        AscendC::Add(t0[1 * 128], gate[7 * 128], gate[3 * 128], 64U, 7U, {1, 1, 1, 16, 64, 64});
        AscendC::Add(t0[1 * 128 + 64], gate[7 * 128 + 64], gate[3 * 128 + 64], 64U, 7U, {1, 1, 1, 16, 64, 64});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Copy(t1.template ReinterpretCast<uint32_t>(), t0.template ReinterpretCast<uint32_t>(), 64U, 4U,
                      {1, 1, 8, 8});
        AscendC::Add(t1[2 * 128], t0[2 * 128], t0, 64U, 12U, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(t1[4 * 128], t1[4 * 128], t1, 64U, 8U, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();

        // Add group prefixes back to groups 1..7
        AscendC::Add(gate[4 * 128], gate[4 * 128], t1, 64U, 7U, {1, 1, 1, 64, 64, 16});
        AscendC::Add(gate[4 * 128 + 64], gate[4 * 128 + 64], t1[64], 64U, 7U, {1, 1, 1, 64, 64, 16});
        AscendC::Add(gate[5 * 128], gate[5 * 128], t1, 64U, 7U, {1, 1, 1, 64, 64, 16});
        AscendC::Add(gate[5 * 128 + 64], gate[5 * 128 + 64], t1[64], 64U, 7U, {1, 1, 1, 64, 64, 16});
        AscendC::Add(gate[6 * 128], gate[6 * 128], t1, 64U, 7U, {1, 1, 1, 64, 64, 16});
        AscendC::Add(gate[6 * 128 + 64], gate[6 * 128 + 64], t1[64], 64U, 7U, {1, 1, 1, 64, 64, 16});
        AscendC::Copy(gate[7 * 128].template ReinterpretCast<uint32_t>(),
                      t1[1 * 128].template ReinterpretCast<uint32_t>(), 64U, 7U, {1, 1, 64, 16});
        AscendC::Copy(gate[7 * 128 + 64].template ReinterpretCast<uint32_t>(),
                      t1[1 * 128 + 64].template ReinterpretCast<uint32_t>(), 64U, 7U, {1, 1, 64, 16});
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Fused Q+K half-16 normalization: runs Q and K together in half as many PipeBarriers!
    template <uint32_t SaveKey>
    __aicore__ inline void NormalizeHalf16Pair(AscendC::LocalTensor<float> qF32, AscendC::LocalTensor<float> kF32,
                                               AscendC::LocalTensor<bfloat16_t> rawQ,
                                               AscendC::LocalTensor<bfloat16_t> rawK, AscendC::LocalTensor<float> sqQ,
                                               AscendC::LocalTensor<float> sqK, AscendC::LocalTensor<float> rstdQK,
                                               AscendC::LocalTensor<float> brcb, uint32_t rows,
                                               const FlashKdaFwdTiling &t)
    {
        if (__builtin_expect(rows == 0U, false)) {
            AscendC::Duplicate<float>(qF32, 0.0F, 16U * kHeadDim);
            AscendC::Duplicate<float>(kF32, 0.0F, 16U * kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        if (__builtin_expect(rows < 16U, false)) {
            AscendC::Duplicate<float>(qF32[rows * kHeadDim], 0.0F, (16U - rows) * kHeadDim);
            AscendC::Duplicate<float>(kF32[rows * kHeadDim], 0.0F, (16U - rows) * kHeadDim);
        }
        const uint8_t rep2 = static_cast<uint8_t>(rows * 2U);
        const uint8_t r8 = static_cast<uint8_t>(rows);
        AscendC::Cast(qF32, rawQ, AscendC::RoundMode::CAST_NONE, 64U, rep2, {1, 1, 8, 4});
        AscendC::Cast(kF32, rawK, AscendC::RoundMode::CAST_NONE, 64U, rep2, {1, 1, 8, 4});
        AscendC::PipeBarrier<PIPE_V>();
        if (__builtin_expect(t.useQkL2norm != 0U, true)) {
            AscendC::Mul(sqQ, qF32, qF32, 64U, rep2, {1, 1, 1, 8, 8, 8});
            AscendC::Mul(sqK, kF32, kF32, 64U, rep2, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(sqQ, sqQ, sqQ[64], 64U, r8, {1, 1, 1, 16, 16, 16});
            AscendC::Add(sqK, sqK, sqK[64], 64U, r8, {1, 1, 1, 16, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum<float>(rstdQK[0], sqQ, 64, static_cast<int32_t>(rows), 1, 1, 16);
            AscendC::WholeReduceSum<float>(rstdQK[16], sqK, 64, static_cast<int32_t>(rows), 1, 1, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(rstdQK, rstdQK, t.epsilon, 32U);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sqrt(rstdQK, rstdQK, 32U);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (SaveKey == 0) {
                AscendC::Div(rstdQK, OnesScaleQK32Ub(), rstdQK, 32U);
            } else {
                AscendC::Reciprocal(rstdQK, rstdQK, 32U);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(brcb, rstdQK, 4U, {1, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(qF32, qF32, brcb[0], 64U, r8, {1, 1, 0, 16, 16, 1});
            AscendC::Mul(qF32[64], qF32[64], brcb[0], 64U, r8, {1, 1, 0, 16, 16, 1});
            AscendC::Mul(kF32, kF32, brcb[128], 64U, r8, {1, 1, 0, 16, 16, 1});
            AscendC::Mul(kF32[64], kF32[64], brcb[128], 64U, r8, {1, 1, 0, 16, 16, 1});
            AscendC::PipeBarrier<PIPE_V>();
        } else if constexpr (SaveKey == 0) {
            AscendC::Muls(qF32, qF32, t.scale, 64U, rep2, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    template <bool Reverse>
    __aicore__ inline void RowVecSub16x128(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> mat,
                                           AscendC::LocalTensor<float> vec)
    {
        AscendC::BinaryRepeatParams p{
            1, 1, 1, 16, static_cast<uint8_t>(Reverse ? 0 : 16), static_cast<uint8_t>(Reverse ? 16 : 0)};
        if constexpr (Reverse) {
            AscendC::Sub(dst, vec, mat, 64U, 16U, p);
            AscendC::Sub(dst[64], vec[64], mat[64], 64U, 16U, p);
        } else {
            AscendC::Sub(dst, mat, vec, 64U, 16U, p);
            AscendC::Sub(dst[64], mat[64], vec[64], 64U, 16U, p);
        }
    }

    template <bool Reverse>
    __aicore__ inline void RowVecSub32x128(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> mat,
                                           AscendC::LocalTensor<float> vec)
    {
        if constexpr (Reverse) {
            VSub(dst, vec, mat, 32U, 1, 1, 1, 16, 0, 16);
            VSub(dst[64], vec[64], mat[64], 32U, 1, 1, 1, 16, 0, 16);
        } else {
            VSub(dst, mat, vec, 32U, 1, 1, 1, 16, 16, 0);
            VSub(dst[64], mat[64], vec[64], 32U, 1, 1, 1, 16, 16, 0);
        }
    }

    // GateKey == 0 (safe_gate): marked noinline to eliminate 6x code bloat (100 KiB -> ~15 KiB) and [X30] stack spills!
    // Uses direct DAV_2201 CCE vector intrinsics (zero MOVEMASK spam, zero MOV CTRL counter-mode flushes!).
    template <uint32_t SaveKey>
    __aicore__ __attribute__((noinline)) void
    RunS0_SafeGate32(uint32_t slot, uint32_t seqId, uint32_t tok0, uint32_t validM, uint32_t hk, uint32_t hv,
                     bool emitPub, GM_ADDR slotBase, const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs,
                     bool hasNextPrefetch = false, uint32_t nextTok0 = 0U, uint32_t nextValidM = 0U,
                     bool fuseS2 = false, uint32_t s2Slot = 0U, uint32_t s2ValidM = kChunk,
                     GM_ADDR s2SlotBase = nullptr, bool emitGLastGm = false, uint32_t nextSeqId = 0U,
                     uint32_t nextHv = 0U, bool signalP1S0aEarly = false, bool p1S1ReadyEarly = false,
                     GM_ADDR midS6CurSlot = nullptr, GM_ADDR midS6NxtSlot = nullptr, bool midS6WriteNext = false)
    {
        EnsureStreamBase(seqId, hk, hv, t, ptrs);
        auto gCum = ubF32_[74 * kKiB / 4];            // [32, 128] = 16 KiB (BG0) -> [74, 90) EXCLUSIVE to S0!
        auto betaRawPad = ubF32_[99 * kKiB / 4];      // [32, 8]   =  1 KiB (BG0) -> [99, 100) EXCLUSIVE to betaMode==2!
        auto rawQ0 = ubBf16_[(100 * kKiB + 256) / 2]; // [16, 128] =  4 KiB (BG1) -> [100.25, 104.25)
        auto rawK0 = ubBf16_[(104 * kKiB + 256) / 2]; // [16, 128] =  4 KiB (BG1) -> [104.25, 108.25)
        auto rawQ1 = ubBf16_[(108 * kKiB + 256) / 2]; // [16, 128] =  4 KiB (BG1) -> [108.25, 112.25)
        auto rawK1 = ubBf16_[(112 * kKiB + 256) / 2]; // [16, 128] =  4 KiB (BG1) -> [112.25, 116.25)
        auto prod2 = ubF32_[(150 * kKiB + 768) / 4];  // [16, 128] =  8 KiB (BG3) -> [150.75, 158.75)
        auto betaRaw = ubF32_[(116 * kKiB + 512) /
                              4]; // [32, <=64] <= 8 KiB -> [116.5, 124.5) (disjoint from rawK32 & hBfTop/Bot!)
        auto fQScore = ubBf16_[159 * kKiB / 2];       // [16, 128] =  4 KiB (BG0) -> [159, 163)
        auto vBf16 = ubBf16_[(100 * kKiB + 256) / 2]; // [32, 128] =  8 KiB (BG1) reuses rawQ0/rawK0!

        auto betaUb = BetaEffUb(slot);
        auto brcb = Brcb32Ub();

        if (__builtin_expect(s0Mte3Pending_, true)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            s0Mte3Pending_ = false;
        }

        // Score MTE2 for fused S2(c+1) deferred until right after VAdd(gCum) so S0 starts without waiting on P1S1!

        // 1. Load gCum if not already prefetched ~2.85us earlier!
        const bool wasPrefetched = gateBetaPrefetched_;
        const bool wasBetaPrefetched = betaPrefetched_;
        gateBetaPrefetched_ = false;
        betaPrefetched_ = false;
        if (__builtin_expect(!wasPrefetched, false)) {
            if (__builtin_expect(t.gIsFp32 != 0U && gGapOk_, true)) {
                auto *gPtr = gHeadBase_ + uint64_t(tok0) * gStrideT_;
                if (gGap_ == 0U) {
                    CopyGmToUb32B(gCum, gPtr, 1, static_cast<uint16_t>(validM * 16U));
                } else {
                    CopyGmToUb32B(gCum, gPtr, static_cast<uint16_t>(validM), 16, gGap_, 0);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
            } else {
                LoadGFull32(gCum, fQScore, seqId, tok0, validM, hv, t, ptrs);
                if (__builtin_expect(!t.gIsFp32, false)) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                }
            }
        }

        // Issue hybrid beta MTE2 if not already prefetched -> hidden behind gCum Add+Muls+Exp (+ S2)!
        uint32_t betaAsyncMode = 0U; // 1 = contig gather, 2 = 32B+rem gather, 3 = pad gather, 4 = prefetched pad gather
        if (__builtin_expect(wasBetaPrefetched, false)) {
            betaAsyncMode = 4U;
        } else if (__builtin_expect(betaMode_ != 0U && validM == kChunk, true)) {
            auto *betaRowPtr = betaHeadBase_ + uint64_t(tok0) * t.HV;
            if (__builtin_expect(betaMode_ == 1U && ((reinterpret_cast<uint64_t>(betaRowPtr) & 31ULL) == 0ULL), true)) {
                CopyGmToUb32B(betaRaw, betaRowPtr, 1, static_cast<uint16_t>(4U * t.HV));
                betaAsyncMode = 1U;
            } else if (betaMode_ == 2U) {
                CopyGmToUb32B(betaRawPad, betaRowPtr + betaHvAlign_, kChunk, 1, betaGap_, 0);
                betaAsyncMode = 2U;
            } else {
                AscendC::GlobalTensor<float> gm;
                gm.SetGlobalBuffer(betaRowPtr + hv);
                AscendC::DataCopyExtParams ext{static_cast<uint16_t>(kChunk), 4U,
                                               static_cast<uint32_t>((uint64_t(t.HV) - 1ULL) * 4ULL), 0U, 0U};
                AscendC::DataCopyPad(betaRawPad, gm, ext, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0F});
                betaAsyncMode = 3U;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        } else {
            LoadBeta32(betaUb, prod2, rawQ0, seqId, tok0, validM, hv, t, ptrs);
            if (__builtin_expect(!t.betaIsFp32, false)) {
                SyncVecPipe<AscendC::HardEvent::V_MTE2>();
            }
        }

        const uint32_t rows0 = (validM > 16U) ? 16U : validM;
        const uint32_t rows1 = (validM > 16U) ? (validM - 16U) : 0U;
        const bool fast32 = (SaveKey == 0U) && (validM == kChunk) && (t.useQkL2norm != 0U);
        auto *qPtr = qHeadBase_ + uint64_t(tok0) * t.qStrideT;
        auto *kPtr = kHeadBase_ + uint64_t(tok0) * t.kStrideT;

        // When !p1S1ReadyEarly, queue Q/K before VAdd; when p1S1ReadyEarly (5-slot!), launch VAdd(gCum) FIRST,
        // then queue 8 KiB contiguous scoreGm AHEAD of 64 strided Q/K bursts so S2 score arrives in ~80ns!
        if (__builtin_expect(!p1S1ReadyEarly, true)) {
            if (__builtin_expect(fast32, true)) {
                auto rawQ32 = ubBf16_[(100 * kKiB + 256) / 2];
                auto rawK32 = ubBf16_[(108 * kKiB + 256) / 2];
                if (__builtin_expect(qGapOk_ && kGapOk_, true)) {
                    CopyGmToUb32B(rawQ32, qPtr, static_cast<uint16_t>(kChunk), 8, qGap_, 0);
                    CopyGmToUb32B(rawK32, kPtr, static_cast<uint16_t>(kChunk), 8, kGap_, 0);
                } else {
                    StridedLoad2D<bfloat16_t>(rawQ32, qPtr, kChunk, kHeadDim, t.qStrideT);
                    StridedLoad2D<bfloat16_t>(rawK32, kPtr, kChunk, kHeadDim, t.kStrideT);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            } else if (__builtin_expect(qGapOk_ && kGapOk_, true)) {
                CopyGmToUb32B(rawQ0, qPtr, static_cast<uint16_t>(rows0), 8, qGap_, 0);
                CopyGmToUb32B(rawK0, kPtr, static_cast<uint16_t>(rows0), 8, kGap_, 0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                if (__builtin_expect(rows1 > 0U, true)) {
                    CopyGmToUb32B(rawQ1, qPtr + 16ULL * t.qStrideT, static_cast<uint16_t>(rows1), 8, qGap_, 0);
                    CopyGmToUb32B(rawK1, kPtr + 16ULL * t.kStrideT, static_cast<uint16_t>(rows1), 8, kGap_, 0);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            } else {
                StridedLoad2D<bfloat16_t>(rawQ0, qPtr, rows0, kHeadDim, t.qStrideT);
                StridedLoad2D<bfloat16_t>(rawK0, kPtr, rows0, kHeadDim, t.kStrideT);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                if (__builtin_expect(rows1 > 0U, true)) {
                    StridedLoad2D<bfloat16_t>(rawQ1, qPtr + 16ULL * t.qStrideT, rows1, kHeadDim, t.qStrideT);
                    StridedLoad2D<bfloat16_t>(rawK1, kPtr + 16ULL * t.kStrideT, rows1, kHeadDim, t.kStrideT);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            }
        }

        // Wait ONLY for gCum first (already in UB when prefetched -> 0 cycles wait!)
        if (__builtin_expect(wasPrefetched || (t.gIsFp32 != 0U), true)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
        }

        // Start 100% out-of-place (BG0 <-> BG2) safe_gate IMMEDIATELY (hides BOTH fused S2 score load AND Q/K MTE2!)
        {
            const float negEig = -expALog_;
            auto biasUb = DtBiasUb();
            auto sgTmp = ubF32_[(167 * kKiB + 512) /
                                4];         // [32, 128] = 16 KiB (BG2) -> [167.5, 183.5), disjoint from S2/S6/score!
            auto betaWork = BetaWork64Ub(); // [64] FP32 (upper 32 zeroed once in Init -> zero SetMask switches!)
            const uint8_t vr = static_cast<uint8_t>(validM);
            const uint8_t rep2 = static_cast<uint8_t>(validM * 2U);

            SetMask64();
            VAdd(sgTmp, gCum, biasUb, vr, 1, 1, 1, 16, 16, 0);
            VAdd(sgTmp[64], gCum[64], biasUb[64], vr, 1, 1, 1, 16, 16, 0);
            if constexpr (SaveKey == 0) {
                if (__builtin_expect(fuseS2, true)) {
                    SetMask32();
                    VMuls(ubF32_[157 * kKiB / 4], BetaEffUb(s2Slot), -1.0F, 1U);
                }
            }
            if (__builtin_expect(betaAsyncMode == 4U, false)) {
                AscendC::Gather(betaUb, betaRawPad, GatherBeta32Ub(), betaGatherBase_, kChunk);
            }
            AscendC::PipeBarrier<PIPE_V>();

            if constexpr (SaveKey == 0) {
                if (__builtin_expect(fuseS2, true)) {
                    AscendC::CrossCoreWaitFlag(kFlagP1S1);
                    auto scoreGm = reinterpret_cast<__gm__ float *>(s2SlotBase + kWsScoreF32Off);
                    CopyGmToUb32B(ubF32_[159 * kKiB / 4], scoreGm, 1, 256);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
                }
            }
            if (__builtin_expect(p1S1ReadyEarly, false)) {
                if (__builtin_expect(fast32, true)) {
                    auto rawQ32 = ubBf16_[(100 * kKiB + 256) / 2];
                    auto rawK32 = ubBf16_[(108 * kKiB + 256) / 2];
                    if (__builtin_expect(qGapOk_ && kGapOk_, true)) {
                        CopyGmToUb32B(rawQ32, qPtr, static_cast<uint16_t>(kChunk), 8, qGap_, 0);
                        CopyGmToUb32B(rawK32, kPtr, static_cast<uint16_t>(kChunk), 8, kGap_, 0);
                    } else {
                        StridedLoad2D<bfloat16_t>(rawQ32, qPtr, kChunk, kHeadDim, t.qStrideT);
                        StridedLoad2D<bfloat16_t>(rawK32, kPtr, kChunk, kHeadDim, t.kStrideT);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                } else if (__builtin_expect(qGapOk_ && kGapOk_, true)) {
                    CopyGmToUb32B(rawQ0, qPtr, static_cast<uint16_t>(rows0), 8, qGap_, 0);
                    CopyGmToUb32B(rawK0, kPtr, static_cast<uint16_t>(rows0), 8, kGap_, 0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    if (__builtin_expect(rows1 > 0U, true)) {
                        CopyGmToUb32B(rawQ1, qPtr + 16ULL * t.qStrideT, static_cast<uint16_t>(rows1), 8, qGap_, 0);
                        CopyGmToUb32B(rawK1, kPtr + 16ULL * t.kStrideT, static_cast<uint16_t>(rows1), 8, kGap_, 0);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                } else {
                    StridedLoad2D<bfloat16_t>(rawQ0, qPtr, rows0, kHeadDim, t.qStrideT);
                    StridedLoad2D<bfloat16_t>(rawK0, kPtr, rows0, kHeadDim, t.kStrideT);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    if (__builtin_expect(rows1 > 0U, true)) {
                        StridedLoad2D<bfloat16_t>(rawQ1, qPtr + 16ULL * t.qStrideT, rows1, kHeadDim, t.qStrideT);
                        StridedLoad2D<bfloat16_t>(rawK1, kPtr + 16ULL * t.kStrideT, rows1, kHeadDim, t.kStrideT);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                }
            }

            SetMask64();
            VMuls(gCum, sgTmp, negEig, rep2);
            if constexpr (SaveKey == 0) {
                if (__builtin_expect(fuseS2, true)) {
                    VBrcb(brcb, ubF32_[157 * kKiB / 4], 4U);
                }
            }
            if (__builtin_expect(betaAsyncMode >= 1U && betaAsyncMode <= 3U && !fuseS2, false)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
                if (__builtin_expect(betaAsyncMode == 1U, true)) {
                    AscendC::Gather(betaUb, betaRaw, GatherBetaStrideUb(), betaHvBase_, kChunk);
                } else if (betaAsyncMode == 2U) {
                    AscendC::Gather(betaUb, betaRawPad, GatherBeta32Ub(), betaGatherBase_, kChunk);
                } else {
                    AscendC::Gather(betaUb, betaRawPad, GatherBeta32Ub(), 0U, kChunk);
                }
                SetMask64();
            }
            AscendC::PipeBarrier<PIPE_V>();

            // Out-of-place VExp + VAdds + VRec + VMuls (BG0 <-> BG2, 256 reps = ~450 ns):
            //   Hoisted AHEAD of Solve32Gated_Body so s6Mte3 (hBf1), s2Score (8K), and betaRaw (<=8K) ALL arrive
            //   with ZERO MTE2_V / MTE3_V stall!
            const bool betaReadyEarly = (!fuseS2) || (betaAsyncMode == 4U) || (betaAsyncMode == 0U);
            VExp(sgTmp, gCum, rep2);
            if (__builtin_expect(t.useBetaSigmoid != 0U && betaReadyEarly, false)) {
                SetMask32();
                VMuls(betaWork, betaUb, -1.0F, 1U);
            }
            AscendC::PipeBarrier<PIPE_V>();

            SetMask64();
            VAdds(gCum, sgTmp, 1.0F, rep2);
            if (__builtin_expect(t.useBetaSigmoid != 0U && betaReadyEarly, false)) {
                VExp(betaWork, betaWork, 1U);
            }
            AscendC::PipeBarrier<PIPE_V>();

            VRec(sgTmp, gCum, rep2);
            if (__builtin_expect(t.useBetaSigmoid != 0U && betaReadyEarly, false)) {
                VAdds(betaWork, betaWork, 1.0F, 1U);
            }
            AscendC::PipeBarrier<PIPE_V>();

            VMuls(gCum, sgTmp, t.lowerBound, rep2);
            if (__builtin_expect(t.useBetaSigmoid != 0U && betaReadyEarly, false)) {
                SetMask32();
                VRec(betaUb, betaWork, 1U);
            }
            AscendC::PipeBarrier<PIPE_V>();

            // Fused S2(c+2): s6Mte3, s2Score, and betaRaw now have +450 ns extra overlap -> ZERO wait!
            if constexpr (SaveKey == 0) {
                if (__builtin_expect(fuseS2, true)) {
                    auto inverse = ubF32_[125 * kKiB / 4];
                    auto mF32 = ubF32_[(130 * kKiB + 256) / 4];
                    auto tmpA = ubF32_[(134 * kKiB + 512) / 4];
                    auto gathered = ubF32_[(138 * kKiB + 768) / 4];
                    auto coefficients = ubF32_[(141 * kKiB + 256) / 4];
                    auto score = ubF32_[159 * kKiB / 4];
                    auto aqkOut = ubBf16_[(185 * kKiB + 512) / 2];

                    if (__builtin_expect(s6Mte3Pending_, true)) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        s6Mte3Pending_ = false;
                    }
                    if (__builtin_expect(s2Mte3Pending_, true)) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        s2Mte3Pending_ = false;
                    }

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
                    Solve32Gated_Body(score, brcb, inverse, mF32, tmpA, gathered, coefficients, aqkOut, s2ValidM);

                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(s2SlotBase + kWsAqkBf16Off), aqkOut, 1, 193);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    s2Mte3Pending_ = true;
                    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);

                    if (__builtin_expect(betaAsyncMode >= 1U && betaAsyncMode <= 3U, true)) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
                        if (__builtin_expect(betaAsyncMode == 1U, true)) {
                            AscendC::Gather(betaUb, betaRaw, GatherBetaStrideUb(), betaHvBase_, kChunk);
                        } else if (betaAsyncMode == 2U) {
                            AscendC::Gather(betaUb, betaRawPad, GatherBeta32Ub(), betaGatherBase_, kChunk);
                        } else {
                            AscendC::Gather(betaUb, betaRawPad, GatherBeta32Ub(), 0U, kChunk);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        if (__builtin_expect(t.useBetaSigmoid != 0U, true)) {
                            SetMask32();
                            VMuls(betaWork, betaUb, -1.0F, 1U);
                            AscendC::PipeBarrier<PIPE_V>();
                            VExp(betaWork, betaWork, 1U);
                            AscendC::PipeBarrier<PIPE_V>();
                            VAdds(betaWork, betaWork, 1.0F, 1U);
                            AscendC::PipeBarrier<PIPE_V>();
                            VRec(betaUb, betaWork, 1U);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    }
                }
            }

            if (__builtin_expect(t.useBetaSigmoid != 0U && t.allowNegEigval != 0U, false)) {
                SetMask32();
                VMuls(betaUb, betaUb, 2.0F, 1U);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if constexpr (SaveKey == 1) {
                if (t.useBetaSigmoid != 0U && (t.outputMask & kOutBitBetaAct)) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StoreBetaActPublic(ptrs.betaAct, betaUb, seqId, tok0, validM, hv, t);
                    SyncVecPipe<AscendC::HardEvent::MTE3_V>();
                }
            }
        }
        if (__builtin_expect(validM < kChunk, false)) {
            AscendC::Duplicate<float>(gCum[validM * kHeadDim], 0.0F, (kChunk - validM) * kHeadDim);
            SyncVecPipe<AscendC::HardEvent::V_S>();
            for (uint32_t r = validM; r < kChunk; ++r) {
                betaUb.SetValue(r, 0.0F);
            }
            SyncVecPipe<AscendC::HardEvent::S_V>();
            AscendC::PipeBarrier<PIPE_V>();
        }

        // For !fast32 tail path, fire Mid-S0 S6_Half(c0) before Slow path; for fast32, defer to balanced midpoint!
        if constexpr (SaveKey == 0) {
            if (__builtin_expect(!fast32 && midS6CurSlot != nullptr, false)) {
                AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady);
                RunS6_UpdateStateHalf_Mid(midS6WriteNext, midS6CurSlot, midS6NxtSlot);
                if (midS6WriteNext) {
                    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady);
                }
            }
        }

        // 2. 32-row cumsum + Full 32-row single-pass Norm & Factor Build (SaveKey==0 fast path!)
        auto gLastUb = GLastUb(slot);
        auto anchor = ubF32_[(90 * kKiB + 512) / 4];     // 128 FP32 = 512 B (BG2) -> [90.5, 91.0)
        auto expAnchor = ubF32_[(91 * kKiB + 256) / 4];  // 128 FP32 = 512 B (BG1) -> [91.25, 91.75)
        auto rstdQK = ubF32_[92 * kKiB / 4];             // 64 FP32  = 256 B (BG0) -> [92.0, 92.25)
        auto kbgBeta = ubF32_[(92 * kKiB + 256) / 4];    // 32 FP32  = 128 B (BG1) -> [92.25, 92.375)
        auto expAnchorB = ubF32_[(92 * kKiB + 512) / 4]; // 128 FP32 = 512 B (BG2) -> [92.5, 93.0)
        auto kbgBrcb = ubF32_[(93 * kKiB + 512) / 4];    // [32, 8] FP32 = 1 KiB (BG2) -> [93.5, 94.5)
        auto posBrcb = ubF32_[(94 * kKiB + 768) / 4];    // [32, 8] FP32 = 1 KiB (BG3) -> [94.75, 95.75)

        if constexpr (SaveKey == 0) {
            if (__builtin_expect(fast32, true)) {
                // Ensure S6's async hBf MTE3 ([124.5, 140.5)) finished (~1.0us old -> 0 wait!)
                if (__builtin_expect(s6Mte3Pending_, true)) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    s6Mte3Pending_ = false;
                }
                auto expPlus = ubF32_[(117 * kKiB + 256) / 4];  // [32, 128] FP32 = 16 KiB (BG1) -> [117.25, 133.25)
                auto expMinus = ubF32_[(133 * kKiB + 768) / 4]; // [32, 128] FP32 = 16 KiB (BG3) -> [133.75, 149.75)
                auto qF32_32 = ubF32_[150 * kKiB / 4];          // [32, 128] FP32 = 16 KiB (BG0) -> [150.0, 166.0)
                auto kF32_32 = ubF32_[(166 * kKiB + 512) / 4];  // [32, 128] FP32 = 16 KiB (BG2) -> [166.5, 182.5)
                auto rawQ32 = ubBf16_[(100 * kKiB + 256) / 2];  // [32, 128] BF16 =  8 KiB (BG1) -> [100.25, 108.25)
                auto rawK32 = ubBf16_[(108 * kKiB + 256) / 2];  // [32, 128] BF16 =  8 KiB (BG1) -> [108.25, 116.25)
                auto brcbQK = ubF32_[(96 * kKiB + 768) / 4];    // [64, 8] FP32   =  2 KiB (BG3) -> [96.75, 98.75)

                // Lockstep 8x4 blocked Cumsum + Q/K Norm (eliminates 6 PipeBarriers & fills L2a/L2b/L2c bubbles!)
                auto csT0 = ubF32_[(90 * kKiB + 256) / 4];     // [8, 128] = 4 KiB (BG1) -> [90.25, 94.25)
                auto csT1 = ubF32_[(94 * kKiB + 768) / 4];     // [8, 128] = 4 KiB (BG3) -> [94.75, 98.75)
                auto rstdTmp = ubF32_[(116 * kKiB + 256) / 4]; // 64 FP32  = 256 B (BG1) -> [116.25, 116.5)

                SetMask64();
                // Stage 1: Cumsum L1a + Cast Q & K
                VAdd(gCum[1 * 128], gCum[1 * 128], gCum[0 * 128], 8U, 1, 1, 1, 64, 64, 64);
                VAdd(gCum[1 * 128 + 64], gCum[1 * 128 + 64], gCum[0 * 128 + 64], 8U, 1, 1, 1, 64, 64, 64);
                VAdd(gCum[3 * 128], gCum[3 * 128], gCum[2 * 128], 8U, 1, 1, 1, 64, 64, 64);
                VAdd(gCum[3 * 128 + 64], gCum[3 * 128 + 64], gCum[2 * 128 + 64], 8U, 1, 1, 1, 64, 64, 64);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                VCastBf2F32(qF32_32, rawQ32, 64U);
                VCastBf2F32(kF32_32, rawK32, 64U);
                AscendC::PipeBarrier<PIPE_V>();

                // rawQ32 is DEAD -> launch V[32,128] MTE2 ~150ns EARLIER!
                SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                auto *vPtr = vHeadBase_ + uint64_t(tok0) * t.vStrideT;
                if (__builtin_expect(vGapOk_, true)) {
                    CopyGmToUb32B(vBf16, vPtr, static_cast<uint16_t>(kChunk), 8, vGap_, 0);
                } else {
                    StridedLoad2D<bfloat16_t>(vBf16, vPtr, kChunk, kHeadDim, t.vStrideT);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);

                // Stage 2: Cumsum L1b + Q^2 & K^2
                VAdd(gCum[2 * 128], gCum[2 * 128], gCum[1 * 128], 8U, 1, 1, 1, 64, 64, 64);
                VAdd(gCum[2 * 128 + 64], gCum[2 * 128 + 64], gCum[1 * 128 + 64], 8U, 1, 1, 1, 64, 64, 64);
                VAdd(csT0[0], gCum[3 * 128], gCum[1 * 128], 8U, 1, 1, 1, 16, 64, 64);
                VAdd(csT0[64], gCum[3 * 128 + 64], gCum[1 * 128 + 64], 8U, 1, 1, 1, 16, 64, 64);
                VMul(expPlus, qF32_32, qF32_32, 64U);
                VMul(expMinus, kF32_32, kF32_32, 64U);
                AscendC::PipeBarrier<PIPE_V>();

                // Stage 3: Cumsum L2a (16 reps) + Q^2/K^2 half-add (64 reps!)
                VCopyU32(csT1[0], csT0[0], 2U);
                VAdd(csT1[1 * 128], csT0[1 * 128], csT0[0 * 128], 14U);
                VAdd(expPlus, expPlus, expPlus[64], 32U, 1, 1, 1, 16, 16, 16);
                VAdd(expMinus, expMinus, expMinus[64], 32U, 1, 1, 1, 16, 16, 16);
                AscendC::PipeBarrier<PIPE_V>();

                // Stage 4: Cumsum L2b (14 reps) + Q/K VCadd (64 reps!)
                VCopyU32(csT0[1 * 128], csT1[1 * 128], 2U);
                VAdd(csT0[2 * 128], csT1[2 * 128], csT1[0 * 128], 12U);
                VCadd(rstdTmp[0], expPlus, 32U, 16U);
                VCadd(rstdTmp[32], expMinus, 32U, 16U);
                AscendC::PipeBarrier<PIPE_V>();

                // Stage 5: Cumsum L2c (16 reps) + rstd + eps
                VCopyU32(csT1[0], csT0[0], 8U);
                VAdd(csT1[4 * 128], csT0[4 * 128], csT0[0 * 128], 8U);
                VAdds(rstdTmp, rstdTmp, t.epsilon, 1U);
                AscendC::PipeBarrier<PIPE_V>();

                // Stage 6: Cumsum L3 (58 reps) + rstd Sqrt (1 rep!)
                VAdd(gCum[4 * 128], gCum[4 * 128], csT1[0], 7U, 1, 1, 1, 64, 64, 16);
                VAdd(gCum[4 * 128 + 64], gCum[4 * 128 + 64], csT1[64], 7U, 1, 1, 1, 64, 64, 16);
                VAdd(gCum[5 * 128], gCum[5 * 128], csT1[0], 7U, 1, 1, 1, 64, 64, 16);
                VAdd(gCum[5 * 128 + 64], gCum[5 * 128 + 64], csT1[64], 7U, 1, 1, 1, 64, 64, 16);
                VAdd(gCum[6 * 128], gCum[6 * 128], csT1[0], 7U, 1, 1, 1, 64, 64, 16);
                VAdd(gCum[6 * 128 + 64], gCum[6 * 128 + 64], csT1[64], 7U, 1, 1, 1, 64, 64, 16);
                VCopyU32(gCum[3 * 128], csT1[0], 8U, 64, 16);
                VCopyU32(gCum[3 * 128 + 64], csT1[64], 8U, 64, 16);
                VSqrt(rstdTmp, rstdTmp, 1U);
                AscendC::PipeBarrier<PIPE_V>();

                // csT0/csT1 [90.25, 98.75) are now DEAD -> compute anchor, beta broadcasts, and rstd Div!
                VMuls(anchor, gCum[31U * kHeadDim], 0.5F, 2U);
                VBrcb(posBrcb, betaUb, 4U);
                VDiv(rstdQK, OnesScaleQK64Ub(), rstdTmp, 1U);
                SetMask32();
                VMuls(kbgBeta, betaUb, -1.0F, 1U);
                SetMask64();
                AscendC::PipeBarrier<PIPE_V>();

                // Overlap expAnchor + kbgBrcb + brcbQK + single RowVecSub(expPlus); expMinus = VRec(expPlus) saves 64
                // VSub + 64 VExp!
                VExp(expAnchor, anchor, 2U);
                VBrcb(kbgBrcb, kbgBeta, 4U);
                VBrcb(brcbQK, rstdQK, 8U);
                RowVecSub32x128<false>(expPlus, gCum, anchor); // BG1 = BG0 - BG2
                AscendC::PipeBarrier<PIPE_V>();

                // gCum [74, 90) is now DEAD -> fire next-chunk gCum (+ betaMode==2) prefetch ~3us early!
                if (hasNextPrefetch && nextValidM == kChunk && t.gIsFp32 != 0U && gGapOk_) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                    __gm__ float *nextGPtr = nullptr;
                    if (__builtin_expect(nextSeqId == seqId && nextHv == hv, true)) {
                        nextGPtr = gHeadBase_ + uint64_t(nextTok0) * gStrideT_;
                    } else {
                        const uint64_t nextGOff =
                            (t.layout == kLayoutNTD) ?
                                ((uint64_t(nextHv) * t.T + nextTok0) * kHeadDim) :
                                (((t.layout < kLayoutTND) ? uint64_t(nextSeqId) * gStrideB_ : 0ULL) +
                                 uint64_t(nextTok0) * gStrideT_ + uint64_t(nextHv) * kHeadDim);
                        nextGPtr = reinterpret_cast<__gm__ float *>(ptrs.g) + nextGOff;
                    }
                    if (gGap_ == 0U) {
                        CopyGmToUb32B(gCum, nextGPtr, 1, static_cast<uint16_t>(kChunk * 16U));
                    } else {
                        CopyGmToUb32B(gCum, nextGPtr, static_cast<uint16_t>(kChunk), 16, gGap_, 0);
                    }
                    if (__builtin_expect(betaMode_ == 2U && nextHv == hv, false)) {
                        __gm__ float *nextBetaPtr =
                            (__builtin_expect(nextSeqId == seqId, true)) ?
                                (betaHeadBase_ + uint64_t(nextTok0) * t.HV + betaHvAlign_) :
                                (reinterpret_cast<__gm__ float *>(ptrs.beta) +
                                 ((t.layout < kLayoutTND) ? uint64_t(nextSeqId) * betaStrideB_ : 0ULL) +
                                 uint64_t(nextTok0) * t.HV + betaHvAlign_);
                        CopyGmToUb32B(betaRawPad, nextBetaPtr, kChunk, 1, betaGap_, 0);
                        betaPrefetched_ = true;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
                    gateBetaPrefetched_ = true;
                }

                // Compute gLast, expAnchorB, out-of-place VExp(BG3 <- BG1, 0 BG clash!), AND Normalize Q/K!
                VMul(gLastUb, expAnchor, expAnchor, 2U);
                VCopyU32(expAnchorB, expAnchor, 2U);
                VExp(expMinus, expPlus, 64U);

                VMul(qF32_32, qF32_32, brcbQK[0], 32U, 1, 1, 0, 16, 16, 1);
                VMul(qF32_32[64], qF32_32[64], brcbQK[0], 32U, 1, 1, 0, 16, 16, 1);
                VMul(kF32_32, kF32_32, brcbQK[256], 32U, 1, 1, 0, 16, 16, 1);
                VMul(kF32_32[64], kF32_32[64], brcbQK[256], 32U, 1, 1, 0, 16, 16, 1);
                AscendC::PipeBarrier<PIPE_V>();

                // Balanced Mid-S0 S6_Half(c0) hook: Part 1 (~1.55us) matched FwdH(c0), Part 2 (~1.15us) matches
                // FwdH(c1)!
                if (__builtin_expect(midS6CurSlot != nullptr, false)) {
                    AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady);
                    RunS6_UpdateStateHalf_Mid(midS6WriteNext, midS6CurSlot, midS6NxtSlot);
                    if (midS6WriteNext) {
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady);
                    }
                }

                // Full 32-row 6-factor build (64-repeat ops, 6 contiguous 8 KiB MTE3 bursts, zero BG clash!)
                auto bfA = ubBf16_[(108 * kKiB + 256) / 2]; // [108.25, 116.25) BG1 (reuses dead rawK32)
                auto bfB =
                    ubBf16_[(166 * kKiB + 512) / 2]; // [166.5, 174.5)   BG2 (reuses dead kF32_32, disjoint from S6!)
                auto bfC =
                    ubBf16_[(174 * kKiB + 512) / 2]; // [174.5, 182.5)   BG2 (reuses dead kF32_32, disjoint from S6!)
                auto bfD = ubBf16_[158 * kKiB / 2];  // [158.0, 166.0)   BG0 (reuses dead qF32_32, disjoint from S6!)

                // Sub-batch 1: expPlus = 1 / expMinus (BG1 <- BG3, e-!), qScore -> qF32_32(BG0) = q * expMinus(e+)
                VRec(expPlus, expMinus, 64U);
                VMul(qF32_32, qF32_32, expMinus, 64U);
                AscendC::PipeBarrier<PIPE_V>();

                // Sub-batch 2: Cast(fQScore -> bfA), kScoreMinus -> expPlus(BG1), kScorePlus -> expMinus(BG3) -> kF32
                // DEAD!
                VCastF32ToBf(bfA, qF32_32, 64U);
                VMul(expPlus, kF32_32, expPlus, 64U);
                VMul(expMinus, kF32_32, expMinus, 64U);
                AscendC::PipeBarrier<PIPE_V>();

                // Sub-batch 3: Emit qScore (8K) + Cast(fKScoreM -> bfB, fKScoreP -> bfC)
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQScoreOff), bfA, 1, 256);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
                VCastF32ToBf(bfB, expPlus, 64U);
                VCastF32ToBf(bfC, expMinus, 64U);
                AscendC::PipeBarrier<PIPE_V>();

                // Sub-batch 4: Emit kScoreMinus & kScorePlus (16K) -> FIRE P1S0a ~1.2us EARLY so AIC runs S1(c+2) now!
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKScoreMinusOff), bfB, 1, 256);
                CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKScorePlusOff), bfC, 1, 256);
                if (__builtin_expect(signalP1S0aEarly, false)) {
                    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
                VMul(qF32_32, qF32_32, expAnchor, 32U, 1, 1, 1, 16, 16, 0);
                VMul(qF32_32[64], qF32_32[64], expAnchor[64], 32U, 1, 1, 1, 16, 16, 0);
                VMul(expPlus, expPlus, expAnchorB, 32U, 1, 1, 1, 16, 16, 0);
                VMul(expPlus[64], expPlus[64], expAnchorB[64], 32U, 1, 1, 1, 16, 16, 0);
                VMul(expMinus, expMinus, expAnchorB, 32U, 1, 1, 1, 16, 16, 0);
                VMul(expMinus[64], expMinus[64], expAnchorB[64], 32U, 1, 1, 1, 16, 16, 0);
                AscendC::PipeBarrier<PIPE_V>();

                // Sub-batch 5: Hoist kBg VMul + Cast(bfD) BEFORE WaitFlag(EVENT_ID6) -> +200 ns extra overlap for
                // kScoreM/P MTE3 (bfB/bfC)!
                VMul(expMinus, expMinus, kbgBrcb, 32U, 1, 1, 0, 16, 16, 1);
                VMul(expMinus[64], expMinus[64], kbgBrcb, 32U, 1, 1, 0, 16, 16, 1);
                AscendC::PipeBarrier<PIPE_V>();
                VCastF32ToBf(bfD, expMinus, 64U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
                VCastF32ToBf(bfB, qF32_32, 64U);
                VCastF32ToBf(bfC, expPlus, 64U);
                AscendC::PipeBarrier<PIPE_V>();

                // Sub-batch 6: Emit Qg/Kg/Kbg [158,182.5) and overlap v_b (192 reps -> 0ns wait!)
                auto vF32 = ubF32_[(124 * kKiB + 512) / 4];
                auto vOutF32 = ubF32_[141 * kKiB / 4]; // [32, 128] = 16 KiB (BG0 -> disjoint from dh0 & dh1!)
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQgOff), bfB, 1, 256);
                CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKgOff), bfC, 1, 256);
                CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKbgOff), bfD, 1, 256);
                if (__builtin_expect(emitGLastGm, false)) {
                    CopyUbToGm32B(reinterpret_cast<__gm__ float *>(slotBase + kWsQTopOff), gLastUb, 1, 16);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID7);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                VCastBf2F32(vF32, vBf16, 64U);
                AscendC::PipeBarrier<PIPE_V>();
                VMul(vOutF32, vF32, posBrcb, kChunk, 1, 1, 0, 16, 16, 1);
                VMul(vOutF32[64], vF32[64], posBrcb, kChunk, 1, 1, 0, 16, 16, 1);
                SyncVecPipe<AscendC::HardEvent::V_MTE2>(); // vF32 [124.5,140.5) dead -> safe for S6 dh0 [108.5,140.5)!
                AscendC::PipeBarrier<PIPE_V>();
                VCastF32ToBf(vBf16, vOutF32, 64U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID7); // Qg/Kg/Kbg [158,182.5) done!
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsVbOff), vBf16, 1, 256);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                s0Mte3Pending_ = true;
                return;
            }
        }

        // Tail chunk / SaveKey==1 / useQkL2norm==0 fallback (separate noinline function -> zero register spills in
        // fast32!)
        RunS0_SafeGate32_Slow<SaveKey>(slot, seqId, tok0, validM, hk, hv, emitPub, slotBase, t, ptrs, hasNextPrefetch,
                                       nextTok0, nextValidM, emitGLastGm, nextSeqId, nextHv);
        if (__builtin_expect(signalP1S0aEarly, false)) {
            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
        }
    }

    template <uint32_t SaveKey>
    __aicore__ __attribute__((noinline)) void
    RunS0_SafeGate32_Slow(uint32_t slot, uint32_t seqId, uint32_t tok0, uint32_t validM, uint32_t hk, uint32_t hv,
                          bool emitPub, GM_ADDR slotBase, const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs,
                          bool hasNextPrefetch, uint32_t nextTok0, uint32_t nextValidM, bool emitGLastGm,
                          uint32_t nextSeqId, uint32_t nextHv)
    {
        auto gCum = ubF32_[74 * kKiB / 4];
        auto t0 = ubF32_[(90 * kKiB + 256) / 4];
        auto t1 = ubF32_[(94 * kKiB + 768) / 4];
        auto betaRawPad = ubF32_[99 * kKiB / 4];
        auto rawQ0 = ubBf16_[(100 * kKiB + 256) / 2];
        auto rawK0 = ubBf16_[(104 * kKiB + 256) / 2];
        auto rawQ1 = ubBf16_[(108 * kKiB + 256) / 2];
        auto rawK1 = ubBf16_[(112 * kKiB + 256) / 2];
        auto qF32 = ubF32_[117 * kKiB / 4];
        auto kF32 = ubF32_[(125 * kKiB + 512) / 4];
        auto expF32 = ubF32_[(134 * kKiB + 256) / 4];
        auto prod1 = ubF32_[(142 * kKiB + 768) / 4];
        auto prod2 = ubF32_[(150 * kKiB + 768) / 4];
        auto fQScore = ubBf16_[159 * kKiB / 2];
        auto fKScoreP = ubBf16_[163 * kKiB / 2];
        auto fKScoreM = ubBf16_[(167 * kKiB + 512) / 2];
        auto fQg = ubBf16_[(172 * kKiB + 256) / 2];
        auto fKbg = ubBf16_[(176 * kKiB + 256) / 2];
        auto fKg = ubBf16_[(180 * kKiB + 768) / 2];
        auto vBf16 = ubBf16_[(100 * kKiB + 256) / 2];
        auto betaUb = BetaEffUb(slot);
        auto brcb = Brcb32Ub();
        auto gLastUb = GLastUb(slot);
        auto anchor = ubF32_[(90 * kKiB + 512) / 4];
        auto expAnchor = ubF32_[(91 * kKiB + 256) / 4];
        auto rstdQK = ubF32_[92 * kKiB / 4];
        auto kbgBeta = ubF32_[(92 * kKiB + 256) / 4];
        auto expAnchorB = ubF32_[(92 * kKiB + 512) / 4];
        auto kbgBrcb = ubF32_[(93 * kKiB + 512) / 4];
        auto posBrcb = ubF32_[(94 * kKiB + 768) / 4];
        const uint32_t rows0 = (validM > 16U) ? 16U : validM;
        const uint32_t rows1 = (validM > 16U) ? (validM - 16U) : 0U;

        // Tail chunk / SaveKey==1 / useQkL2norm==0 fallback: 8x4 blocked cumsum + 2x16-row path
        Cumsum32x128(gCum, t0, t1);

        if constexpr (SaveKey == 1) {
            AscendC::DataCopy(gLastUb, (validM == kChunk) ? t1[7U * kHeadDim] : gCum[(validM - 1U) * kHeadDim],
                              kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
            if (t.outputMask & kOutBitGCumsum) {
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                StoreHeadMajorF32(ptrs.gCumsum, gCum, seqId, tok0, validM, hv, t);
                SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            }
        }

        // Compute anchor directly from t1[7*128] (or gCum[validM-1]) and overlap beta broadcasts!
        auto gLastSrc = (validM == kChunk) ? t1[7U * kHeadDim] : gCum[(validM - 1U) * kHeadDim];
        AscendC::Muls(anchor, gLastSrc, 0.5F, kHeadDim);
        AscendC::Brcb(posBrcb, betaUb, 4U, {1, 8});
        if constexpr (SaveKey == 0) {
            AscendC::Muls(kbgBeta, betaUb, -1.0F, kChunk);
        }

        // Ensure S6's async hBf MTE3 ([124.5, 140.5)) finished before writing kF32/expF32 (~1.5us old -> 0 wait!)
        if (__builtin_expect(s6Mte3Pending_, true)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            s6Mte3Pending_ = false;
        }

        // 3. Process half 0 (rows 0..15) and half 1 (rows 16..31) with barrier-fused Norm + exp(gamma-anchor)!
        const AscendC::BinaryRepeatParams bcastRow{1, 1, 1, 16, 16, 0};
        for (uint32_t half = 0; half < 2U; ++half) {
            const uint32_t hRows = (half == 0U) ? rows0 : rows1;
            const uint32_t rowOff = half * 16U;
            auto rQ = (half == 0U) ? rawQ0 : rawQ1;
            auto rK = (half == 0U) ? rawK0 : rawK1;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(half == 0U ? EVENT_ID1 : EVENT_ID2);

            if constexpr (SaveKey == 0) {
                // Ultra-low-barrier fused Norm + BOTH exp(g-anchor) & exp(anchor-g) + 4-stage factor build!
                if (__builtin_expect(hRows == 16U && t.useQkL2norm != 0U, true)) {
                    AscendC::Cast(qF32, rQ, AscendC::RoundMode::CAST_NONE, 64U, 32, {1, 1, 8, 4});
                    AscendC::Cast(kF32, rK, AscendC::RoundMode::CAST_NONE, 64U, 32, {1, 1, 8, 4});
                    AscendC::PipeBarrier<PIPE_V>();

                    if (half == 0U) {
                        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                        if (__builtin_expect(validM < kChunk, false)) {
                            AscendC::Duplicate<uint16_t>(vBf16.template ReinterpretCast<uint16_t>(), 0,
                                                         kChunk * kHeadDim);
                            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                        }
                        const uint64_t vOff = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.vStrideB : 0ULL) +
                                              uint64_t(tok0) * t.vStrideT + uint64_t(hv) * t.vStrideH;
                        auto *vPtr = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.v) + vOff;
                        if (__builtin_expect(vGapOk_, true)) {
                            CopyGmToUb32B(vBf16, vPtr, static_cast<uint16_t>(validM), 8, vGap_, 0);
                        } else {
                            StridedLoad2D<bfloat16_t>(vBf16, vPtr, validM, kHeadDim, t.vStrideT);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                        AscendC::Exp(expAnchor, anchor, kHeadDim);
                        AscendC::Brcb(kbgBrcb, kbgBeta, 4U, {1, 8});
                    }
                    AscendC::Mul(prod1, qF32, qF32, 64U, 32, {1, 1, 1, 8, 8, 8});
                    AscendC::Mul(prod2, kF32, kF32, 64U, 32, {1, 1, 1, 8, 8, 8});
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Add(prod1, prod1, prod1[64], 64U, 16, {1, 1, 1, 16, 16, 16});
                    AscendC::Add(prod2, prod2, prod2[64], 64U, 16, {1, 1, 1, 16, 16, 16});
                    if (half == 0U) {
                        AscendC::Mul(gLastUb, expAnchor, expAnchor, kHeadDim);
                        AscendC::Copy(expAnchorB.template ReinterpretCast<uint32_t>(),
                                      expAnchor.template ReinterpretCast<uint32_t>(), 64U, 2U, {1, 1, 8, 8});
                    }
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::WholeReduceSum<float>(rstdQK[0], prod1, 64, 16, 1, 1, 16);
                    AscendC::WholeReduceSum<float>(rstdQK[16], prod2, 64, 16, 1, 1, 16);
                    RowVecSub16x128<false>(expF32, gCum[rowOff * kHeadDim], anchor);
                    AscendC::PipeBarrier<PIPE_V>();

                    // Hide Adds behind Exp(g-anchor), Sqrt behind Sub(anchor-g), Div behind Exp(anchor-g)!
                    AscendC::Adds(rstdQK, rstdQK, t.epsilon, 32U);
                    AscendC::Exp(expF32, expF32, 16U * kHeadDim);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Sqrt(rstdQK, rstdQK, 32U);
                    RowVecSub16x128<true>(prod2, gCum[rowOff * kHeadDim], anchor); // BG3 <- BG2 - BG0 (zero clash!)
                    AscendC::PipeBarrier<PIPE_V>();

                    // gCum is now DEAD on half==1 -> fire early gCum (+ 1KiB beta for HV>64) prefetch ~2.85us early!!
                    if (half == 1U && hasNextPrefetch && nextValidM == kChunk && t.gIsFp32 != 0U && gGapOk_) {
                        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                        const uint64_t gStrideT =
                            (t.layout == kLayoutNTD) ? uint64_t(kHeadDim) : uint64_t(t.HV) * kHeadDim;
                        const uint64_t nextGOff =
                            (t.layout == kLayoutNTD) ?
                                ((uint64_t(hv) * t.T + nextTok0) * kHeadDim) :
                                (((t.layout < kLayoutTND) ? uint64_t(seqId) * t.S * gStrideT : 0ULL) +
                                 uint64_t(nextTok0) * gStrideT + uint64_t(hv) * kHeadDim);
                        if (gGap_ == 0U) {
                            CopyGmToUb32B(gCum, reinterpret_cast<__gm__ float *>(ptrs.g) + nextGOff, 1,
                                          static_cast<uint16_t>(kChunk * 16U));
                        } else {
                            CopyGmToUb32B(gCum, reinterpret_cast<__gm__ float *>(ptrs.g) + nextGOff,
                                          static_cast<uint16_t>(kChunk), 16, gGap_, 0);
                        }
                        if (__builtin_expect(betaMode_ == 2U, false)) {
                            const uint64_t nextRow0 = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.S * t.HV : 0ULL) +
                                                      uint64_t(nextTok0) * t.HV;
                            CopyGmToUb32B(betaRawPad,
                                          reinterpret_cast<__gm__ float *>(ptrs.beta) + nextRow0 + betaHvAlign_, kChunk,
                                          1, betaGap_, 0);
                            betaPrefetched_ = true;
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
                        gateBetaPrefetched_ = true;
                    }

                    AscendC::Div(rstdQK, OnesScaleQK32Ub(), rstdQK, 32U);
                    AscendC::Exp(prod2, prod2, 16U * kHeadDim); // prod2 = exp(anchor - gamma)
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Brcb(brcb, rstdQK, 4U, {1, 8});
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Mul(qF32, qF32, brcb[0], 64U, 16, {1, 1, 0, 16, 16, 1});
                    AscendC::Mul(qF32[64], qF32[64], brcb[0], 64U, 16, {1, 1, 0, 16, 16, 1});
                    AscendC::Mul(kF32, kF32, brcb[128], 64U, 16, {1, 1, 0, 16, 16, 1});
                    AscendC::Mul(kF32[64], kF32[64], brcb[128], 64U, 16, {1, 1, 0, 16, 16, 1});
                    AscendC::PipeBarrier<PIPE_V>();

                    // 4-stage ZERO-bank-group-conflict factor build (all operands in distinct BGs!):
                    // Stage 1: qScore -> prod1(BG3), kScoreMinus -> prod2(BG3)
                    AscendC::Mul(prod1, qF32, expF32, 16U * kHeadDim); // BG3 = BG0 * BG1
                    AscendC::Mul(prod2, kF32, prod2, 16U * kHeadDim);  // BG3 = BG2 * BG3
                    AscendC::PipeBarrier<PIPE_V>();

                    // Stage 2: Cast(qScore, kScoreMinus), qg -> qF32(BG0), kScorePlus -> kF32(BG2)
                    if (half == 1U) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
                    }
                    AscendC::Cast(fQScore, prod1, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim);  // BG0 <- BG3
                    AscendC::Cast(fKScoreM, prod2, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim); // BG2 <- BG3
                    AscendC::Mul(qF32, prod1, expAnchor, 64U, 16U, bcastRow);                      // BG0 = BG3 * BG1
                    AscendC::Mul(qF32[64], prod1[64], expAnchor[64], 64U, 16U, bcastRow);
                    AscendC::Mul(kF32, kF32, expF32, 16U * kHeadDim); // BG2 = BG2 * BG1
                    AscendC::PipeBarrier<PIPE_V>();

                    // Stage 3: Cast(qg, kScorePlus), kg -> expF32(BG1), k_g -> prod1(BG3)
                    AscendC::Cast(fQg, qF32, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim);      // BG1 <- BG0
                    AscendC::Cast(fKScoreP, kF32, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim); // BG0 <- BG2
                    AscendC::Mul(expF32, prod2, expAnchorB, 64U, 16U, bcastRow);                  // BG1 = BG3 * BG2!
                    AscendC::Mul(expF32[64], prod2[64], expAnchorB[64], 64U, 16U, bcastRow);
                    AscendC::Mul(prod1, kF32, expAnchor, 64U, 16U, bcastRow); // BG3 = BG2 * BG1!
                    AscendC::Mul(prod1[64], kF32[64], expAnchor[64], 64U, 16U, bcastRow);
                    AscendC::PipeBarrier<PIPE_V>();

                    // Stage 4: Cast(kg), kBg -> qF32(BG0) -> Cast(kBg)
                    auto halfBetaBrcb = kbgBrcb[rowOff * 8U];
                    AscendC::Cast(fKg, expF32, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim); // BG3 <- BG1!
                    AscendC::Mul(qF32, prod1, halfBetaBrcb, 64U, 16U, {1, 1, 0, 16, 16, 1});   // BG0 = BG3 * BG2!
                    AscendC::Mul(qF32[64], prod1[64], halfBetaBrcb[0], 64U, 16U, {1, 1, 0, 16, 16, 1});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(fKbg, qF32, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim); // BG1 <- BG0!

                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    const uint32_t halfElems = 16U * kHeadDim;
                    CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQScoreOff) + half * halfElems,
                                  fQScore, 1, 128);
                    CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKScorePlusOff) + half * halfElems,
                                  fKScoreP, 1, 128);
                    CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKScoreMinusOff) +
                                      half * halfElems,
                                  fKScoreM, 1, 128);
                    CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQgOff) + half * halfElems, fQg, 1,
                                  128);
                    CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKbgOff) + half * halfElems, fKbg,
                                  1, 128);
                    CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKgOff) + half * halfElems, fKg, 1,
                                  128);
                    if (__builtin_expect(emitGLastGm && half == 0U, false)) {
                        CopyUbToGm32B(reinterpret_cast<__gm__ float *>(slotBase + kWsQTopOff), gLastUb, 1, 16);
                    }
                    if (half == 0U) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
                    }
                    continue;
                }
                if (half == 0U) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(kbgBrcb, kbgBeta, 4U, {1, 8});
                    AscendC::Exp(expAnchor, anchor, kHeadDim);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(gLastUb, expAnchor, expAnchor, kHeadDim);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                NormalizeHalf16Pair<SaveKey>(qF32, kF32, rQ, rK, prod1, prod2, rstdQK, brcb, hRows, t);
                if (half == 0U) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                    if (__builtin_expect(validM < kChunk, false)) {
                        AscendC::Duplicate<uint16_t>(vBf16.template ReinterpretCast<uint16_t>(), 0, kChunk * kHeadDim);
                        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                    }
                    const uint64_t vOff = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.vStrideB : 0ULL) +
                                          uint64_t(tok0) * t.vStrideT + uint64_t(hv) * t.vStrideH;
                    auto *vPtr = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.v) + vOff;
                    if (__builtin_expect(vGapOk_, true)) {
                        CopyGmToUb32B(vBf16, vPtr, static_cast<uint16_t>(validM), 8, vGap_, 0);
                    } else {
                        StridedLoad2D<bfloat16_t>(vBf16, vPtr, validM, kHeadDim, t.vStrideT);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                }
                RowVecSub16x128<false>(expF32, gCum[rowOff * kHeadDim], anchor);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(expF32, expF32, 16U * kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                if (half == 0U) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(kbgBrcb, betaUb, 4U, {1, 8});
                    AscendC::Exp(expAnchor, anchor, kHeadDim);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                NormalizeHalf16Pair<SaveKey>(qF32, kF32, rQ, rK, prod1, prod2, rstdQK, brcb, hRows, t);
                if (emitPub && hRows > 0U && t.useQkL2norm != 0U) {
                    if (t.outputMask & kOutBitQNorm) {
                        AscendC::Cast(rQ, qF32, AscendC::RoundMode::CAST_RINT, 64U, static_cast<uint8_t>(hRows * 2U),
                                      {1, 1, 4, 8});
                        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                        StoreQkNormPublic(ptrs.qNorm, rQ, seqId, tok0 + rowOff, hRows, hk, t);
                    }
                    if (t.outputMask & kOutBitQRstd) {
                        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                        StoreRstdPublic(ptrs.qRstd, rstdQK[0], seqId, tok0 + rowOff, hRows, hk, t);
                    }
                    if (t.outputMask & kOutBitKNorm) {
                        AscendC::Cast(rK, kF32, AscendC::RoundMode::CAST_RINT, 64U, static_cast<uint8_t>(hRows * 2U),
                                      {1, 1, 4, 8});
                        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                        StoreQkNormPublic(ptrs.kNorm, rK, seqId, tok0 + rowOff, hRows, hk, t);
                    }
                    if (t.outputMask & kOutBitKRstd) {
                        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                        StoreRstdPublic(ptrs.kRstd, rstdQK[16], seqId, tok0 + rowOff, hRows, hk, t);
                    }
                    SyncVecPipe<AscendC::HardEvent::MTE3_V>();
                }
                if (half == 0U) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                    SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
                    if (__builtin_expect(validM < kChunk, false)) {
                        AscendC::Duplicate<uint16_t>(vBf16.template ReinterpretCast<uint16_t>(), 0, kChunk * kHeadDim);
                        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                    }
                    const uint64_t vOff = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.vStrideB : 0ULL) +
                                          uint64_t(tok0) * t.vStrideT + uint64_t(hv) * t.vStrideH;
                    StridedLoad2D<bfloat16_t>(vBf16, reinterpret_cast<__gm__ bfloat16_t *>(ptrs.v) + vOff, validM,
                                              kHeadDim, t.vStrideT);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                }
                RowVecSub16x128<false>(expF32, gCum[rowOff * kHeadDim], anchor);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(expF32, expF32, 16U * kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // prod1(BG3) = qF32(BG0) * expF32(BG1); prod2(BG0) = kF32(BG2) * expF32(BG1)
            AscendC::Mul(prod1, qF32, expF32, 16U * kHeadDim);
            AscendC::Mul(prod2, kF32, expF32, 16U * kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
            if (half == 1U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
            }
            AscendC::Cast(fQScore, prod1, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim);  // BG0 <- BG3
            AscendC::Cast(fKScoreP, prod2, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim); // BG2 <- BG0

            // qg: qF32(BG0) = prod1(BG3) * expAnchor(BG1)
            AscendC::Mul(qF32, prod1, expAnchor, 64U, 16U, bcastRow);
            AscendC::Mul(qF32[64], prod1[64], expAnchor[64], 64U, 16U, bcastRow);
            // exp(anchor - gamma): expF32(BG1) = anchor(BG2) - gCum(BG0)
            RowVecSub16x128<true>(expF32, gCum[rowOff * kHeadDim], anchor);
            AscendC::PipeBarrier<PIPE_V>();

            // EARLY PREFETCH of NEXT chunk's gCum ONLY (16 KiB into [74, 90) KiB -> 2.15us hiding window, zero beta
            // contention!)
            if constexpr (SaveKey == 0) {
                if (half == 1U && hasNextPrefetch && nextValidM == kChunk && t.gIsFp32 != 0U && gGapOk_) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                    const uint64_t gStrideT = (t.layout == kLayoutNTD) ? uint64_t(kHeadDim) : uint64_t(t.HV) * kHeadDim;
                    const uint64_t nextGOff =
                        (t.layout == kLayoutNTD) ?
                            ((uint64_t(nextHv) * t.T + nextTok0) * kHeadDim) :
                            (((t.layout < kLayoutTND) ? uint64_t(nextSeqId) * t.S * gStrideT : 0ULL) +
                             uint64_t(nextTok0) * gStrideT + uint64_t(nextHv) * kHeadDim);
                    if (gGap_ == 0U) {
                        CopyGmToUb32B(gCum, reinterpret_cast<__gm__ float *>(ptrs.g) + nextGOff, 1,
                                      static_cast<uint16_t>(kChunk * 16U));
                    } else {
                        CopyGmToUb32B(gCum, reinterpret_cast<__gm__ float *>(ptrs.g) + nextGOff,
                                      static_cast<uint16_t>(kChunk), 16, gGap_, 0);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
                    gateBetaPrefetched_ = true;
                }
            }

            // k_g: prod1(BG3) = prod2(BG0) * expAnchor(BG1); Exp(expF32); Cast(fQg)
            AscendC::Mul(prod1, prod2, expAnchor, 64U, 16U, bcastRow);
            AscendC::Mul(prod1[64], prod2[64], expAnchor[64], 64U, 16U, bcastRow);
            AscendC::Exp(expF32, expF32, 16U * kHeadDim);
            AscendC::Cast(fQg, qF32, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim); // BG1 <- BG0
            AscendC::PipeBarrier<PIPE_V>();

            // kBg: prod2(BG0) = prod1(BG3) * kbgBrcb(BG2) AND kScoreMinus: qF32(BG0) = kF32(BG2) * expF32(BG1) in
            // parallel!
            auto halfBetaBrcb = kbgBrcb[rowOff * 8U];
            AscendC::Mul(prod2, prod1, halfBetaBrcb, 64U, 16U, {1, 1, 0, 16, 16, 1});
            AscendC::Mul(prod2[64], prod1[64], halfBetaBrcb[0], 64U, 16U, {1, 1, 0, 16, 16, 1});
            AscendC::Mul(qF32, kF32, expF32, 16U * kHeadDim); // kScoreMinus into dead qF32 -> saves 1 PipeBarrier!
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(fKbg, prod2, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim);    // BG1 <- BG0
            AscendC::Cast(fKScoreM, qF32, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim); // BG2 <- BG0
            // kg: prod1(BG3) = qF32(BG0) * expAnchor(BG1)
            AscendC::Mul(prod1, qF32, expAnchor, 64U, 16U, bcastRow);
            AscendC::Mul(prod1[64], qF32[64], expAnchor[64], 64U, 16U, bcastRow);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(fKg, prod1, AscendC::RoundMode::CAST_RINT, 16U * kHeadDim); // BG1 <- BG3

            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            const uint32_t halfElems = 16U * kHeadDim;
            CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQScoreOff) + half * halfElems, fQScore, 1,
                          128);
            CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKScorePlusOff) + half * halfElems,
                          fKScoreP, 1, 128);
            CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKScoreMinusOff) + half * halfElems,
                          fKScoreM, 1, 128);
            CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQgOff) + half * halfElems, fQg, 1, 128);
            CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKbgOff) + half * halfElems, fKbg, 1, 128);
            CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKgOff) + half * halfElems, fKg, 1, 128);
            if constexpr (SaveKey == 0) {
                if (__builtin_expect(emitGLastGm && half == 0U, false)) {
                    CopyUbToGm32B(reinterpret_cast<__gm__ float *>(slotBase + kWsQTopOff), gLastUb, 1, 16);
                }
            }
            if constexpr (SaveKey == 1) {
                if (hRows > 0U && (t.outputMask & kOutBitQg)) {
                    StoreHeadMajorBf16(ptrs.qg, fQg, seqId, tok0 + rowOff, hRows, hv, t);
                }
                if (hRows > 0U && (t.outputMask & kOutBitKg)) {
                    StoreHeadMajorBf16(ptrs.kg, fKg, seqId, tok0 + rowOff, hRows, hv, t);
                }
            }
            if (half == 0U) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
            } else if constexpr (SaveKey == 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID7);
            }
        }

        // 4. v_b = v * beta: vF32(BG0, [117, 133)) <- vBf16(BG1, [100.25, 108.25)) * posBrcb(BG3)
        auto vF32 = ubF32_[117 * kKiB / 4]; // [32, 128] FP32 = 16 KiB (BG0)
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        AscendC::Cast(vF32, vBf16, AscendC::RoundMode::CAST_NONE, 64U, 64, {1, 1, 8, 4});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(vF32, vF32, posBrcb, 64U, kChunk, {1, 1, 0, 16, 16, 1});
        AscendC::Mul(vF32[64], vF32[64], posBrcb, 64U, kChunk, {1, 1, 0, 16, 16, 1});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(vBf16, vF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        if constexpr (SaveKey == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID7);
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsVbOff), vBf16, 1, 256);

        if constexpr (SaveKey == 0) {
            // Async MTE3: S6 never touches [100.25, 108.25) or [159, 184.25) -> ZERO MTE3 drain stall!
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            s0Mte3Pending_ = true;
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        } else {
            SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }
    }

    // GateKey == 1 (unbounded softplus / precomputed gate): 2-block 16x16 overflow-safe factorization
    template <uint32_t SaveKey>
    __aicore__ inline void RunS0_GeneralGate32(uint32_t slot, uint32_t seqId, uint32_t tok0, uint32_t validM,
                                               uint32_t hk, uint32_t hv, bool emitPub, GM_ADDR slotBase,
                                               const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        DrainPendingMte3();
        auto gCum = ubF32_[74 * kKiB / 4];             // [32, 128] = 16 KiB
        auto eTop = ubF32_[90 * kKiB / 4];             // [32, 128] = 16 KiB
        auto eBot = ubF32_[106 * kKiB / 4];            // [32, 128] = 16 KiB
        auto vecScr = ubF32_[122 * kKiB / 4];          // [7,  128] = 3.5 KiB (contiguous with eTop/eBot!)
        auto qBf16 = ubBf16_[126 * kKiB / 2];          // [32, 128] =  8 KiB
        auto kBf16 = ubBf16_[134 * kKiB / 2];          // [32, 128] =  8 KiB
        auto qkF32 = ubF32_[142 * kKiB / 4];           // [32, 128] = 16 KiB
        auto prodF32 = ubF32_[158 * kKiB / 4];         // [32, 128] = 16 KiB
        auto bfOutA = ubBf16_[174 * kKiB / 2];         // [32, 128] =  8 KiB
        auto bfOutB = ubBf16_[182 * kKiB / 2];         // [32, 128] =  8 KiB
        auto brcb2 = ubF32_[190 * kKiB / 4];           // [32, 8]   =  1 KiB
        auto rstdUb = ubF32_[191 * kKiB / 4];          // [32] FP32
        auto kbgBeta = ubF32_[(191 * kKiB + 256) / 4]; // [32] FP32

        auto betaUb = BetaEffUb(slot);
        auto brcb = Brcb32Ub();

        // 1. Load beta & g
        LoadBeta32(betaUb, prodF32, bfOutA, seqId, tok0, validM, hv, t, ptrs);
        if (__builtin_expect(!t.betaIsFp32, false)) {
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }
        LoadGFull32(gCum, bfOutA, seqId, tok0, validM, hv, t, ptrs);
        if (__builtin_expect(!t.gIsFp32, false)) {
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }

        // Load raw Q/K [32, 128]
        if (__builtin_expect(validM < kChunk, false)) {
            AscendC::Duplicate<uint16_t>(qBf16.template ReinterpretCast<uint16_t>(), 0, kChunk * kHeadDim);
            AscendC::Duplicate<uint16_t>(kBf16.template ReinterpretCast<uint16_t>(), 0, kChunk * kHeadDim);
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }
        const uint64_t qBase = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.qStrideB : 0ULL) +
                               uint64_t(tok0) * t.qStrideT + uint64_t(hk) * t.qStrideH;
        const uint64_t kBase = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.kStrideB : 0ULL) +
                               uint64_t(tok0) * t.kStrideT + uint64_t(hk) * t.kStrideH;
        StridedLoad2D<bfloat16_t>(qBf16, reinterpret_cast<__gm__ bfloat16_t *>(ptrs.q) + qBase, validM, kHeadDim,
                                  t.qStrideT);
        StridedLoad2D<bfloat16_t>(kBf16, reinterpret_cast<__gm__ bfloat16_t *>(ptrs.k) + kBase, validM, kHeadDim,
                                  t.kStrideT);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        // Beta activation
        if (t.useBetaSigmoid != 0U) {
            AscendC::Muls(betaUb, betaUb, -1.0F, kChunk);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(betaUb, betaUb, -80.0F, kChunk);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(betaUb, betaUb, 80.0F, kChunk);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(betaUb, betaUb, kChunk);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(betaUb, betaUb, 1.0F, kChunk);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(betaUb, betaUb, kChunk);
            AscendC::PipeBarrier<PIPE_V>();
            if (t.allowNegEigval != 0U) {
                AscendC::Muls(betaUb, betaUb, 2.0F, kChunk);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if constexpr (SaveKey == 1) {
                if (t.outputMask & kOutBitBetaAct) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StoreBetaActPublic(ptrs.betaAct, betaUb, seqId, tok0, validM, hv, t);
                    SyncVecPipe<AscendC::HardEvent::MTE3_V>();
                }
            }
        }
        if (__builtin_expect(validM < kChunk, false)) {
            SyncVecPipe<AscendC::HardEvent::V_S>();
            for (uint32_t r = validM; r < kChunk; ++r) {
                betaUb.SetValue(r, 0.0F);
            }
            SyncVecPipe<AscendC::HardEvent::S_V>();
        }
        AscendC::Brcb(brcb, betaUb, 4U, {1, 8});
        if constexpr (SaveKey == 0) {
            AscendC::Muls(kbgBeta, betaUb, -1.0F, kChunk);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(brcb2, kbgBeta, 4U, {1, 8});
        } else {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(brcb2, betaUb, 4U, {1, 8});
        }

        // Gate activation (softplus or precomputed)
        if (__builtin_expect(t.gIsFp32 != 0U, true)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
        }
        if (t.useGate) {
            const float negEig = -expALog_;
            auto biasUb = DtBiasUb();
            const uint8_t vr = static_cast<uint8_t>(validM);
            const uint8_t rep2 = static_cast<uint8_t>(validM * 2U);
            AscendC::Add(gCum, gCum, biasUb, 64U, vr, {1, 1, 1, 16, 16, 0});
            AscendC::Add(gCum[64], gCum[64], biasUb[64], 64U, vr, {1, 1, 1, 16, 16, 0});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(eTop, gCum, 0.0F, 64U, rep2, {1, 1, 8, 8});
            AscendC::Abs(eBot, gCum, 64U, rep2, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(eBot, eBot, -1.0F, 64U, rep2, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(eBot, eBot, 64U, rep2, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(eBot, eBot, 1.0F, 64U, rep2, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Ln(eBot, eBot, 64U, rep2, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(gCum, eTop, eBot, 64U, rep2, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(gCum, gCum, negEig, 64U, rep2, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (__builtin_expect(validM < kChunk, false)) {
            AscendC::Duplicate<float>(gCum[validM * kHeadDim], 0.0F, (kChunk - validM) * kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // 2. 32-row cumsum
        Cumsum32x128(gCum, eTop[0], eTop[8 * 128]);
        auto gLastUb = GLastUb(slot);
        AscendC::DataCopy(gLastUb, gCum[(validM - 1U) * kHeadDim], kHeadDim);
        AscendC::PipeBarrier<PIPE_V>();

        if constexpr (SaveKey == 1) {
            if (t.outputMask & kOutBitGCumsum) {
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                StoreHeadMajorF32(ptrs.gCumsum, gCum, seqId, tok0, validM, hv, t);
                SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            }
        }

        // 3. 2-block 16x16 factorization:
        //    vecScr[0..1]: midpoint shifts, [2]: bridge(1,0), [3..4]: lead0/1, [5..6]: trail0/1
        for (uint32_t b = 0; b < 2U; ++b) {
            const uint32_t bOff = b * 16U * kHeadDim;
            RowVecSub16x128<false>(eTop[bOff], gCum[bOff], gCum[bOff]);
            RowVecSub16x128<true>(eBot[bOff], gCum[bOff], gCum[(b * 16U + 15U) * kHeadDim]);
            AscendC::Sub(vecScr[b * kHeadDim], gCum[bOff], gCum[(b * 16U + 15U) * kHeadDim], kHeadDim);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(vecScr, vecScr, 0.5F, 2U * kHeadDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(vecScr, vecScr, -40.0F, 2U * kHeadDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(vecScr, vecScr, 40.0F, 2U * kHeadDim);
        AscendC::Sub(vecScr[2U * kHeadDim], gCum[16U * kHeadDim], gCum[15U * kHeadDim], kHeadDim);
        for (uint32_t b = 0; b < 2U; ++b) {
            AscendC::DataCopy(vecScr[(3U + b) * kHeadDim], gCum[b * 16U * kHeadDim], kHeadDim);
            AscendC::Sub(vecScr[(5U + b) * kHeadDim], gLastUb, gCum[(b * 16U + 15U) * kHeadDim], kHeadDim);
        }
        AscendC::PipeBarrier<PIPE_V>();
        // Combined clamp + Exp over [eTop(32) + eBot(32) + vecScr(7)] = 71 rows = 142 repeats of 64!
        AscendC::Maxs(eTop, eTop, -85.0F, 64U, 142, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(eTop, eTop, 85.0F, 64U, 142, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(eTop, eTop, 64U, 142, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();

        // Form full decay factor = exp(gCum) in gCum (reusing its 16 KiB)
        auto factor = gCum;
        const AscendC::BinaryRepeatParams bcastRow{1, 1, 1, 16, 16, 0};
        for (uint32_t b = 0; b < 2U; ++b) {
            const uint32_t bOff = b * 16U * kHeadDim;
            AscendC::Mul(factor[bOff], eTop[bOff], vecScr[(3U + b) * kHeadDim], 64U, 16U, bcastRow);
            AscendC::Mul(factor[bOff + 64], eTop[bOff + 64], vecScr[(3U + b) * kHeadDim + 64], 64U, 16U, bcastRow);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // 4. Normalize Q[32,128] into qkF32, produce qTop16, qDiag, qg
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        NormalizeFull32<SaveKey>(qkF32, qBf16, prodF32, rstdUb, OnesScaleQUb(), brcb2, validM, true, t);
        if constexpr (SaveKey == 1) {
            if (emitPub && t.useQkL2norm != 0U) {
                if (t.outputMask & kOutBitQNorm) {
                    AscendC::Cast(qBf16, qkF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StoreQkNormPublic(ptrs.qNorm, qBf16, seqId, tok0, validM, hk, t);
                }
                if (t.outputMask & kOutBitQRstd) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StoreRstdPublic(ptrs.qRstd, rstdUb, seqId, tok0, validM, hk, t);
                }
                SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            }
        }
        // Recompute brcb2 for kbgBeta if overwritten by NormalizeFull32
        if constexpr (SaveKey == 0) {
            AscendC::Brcb(brcb2, kbgBeta, 4U, {1, 8});
        } else {
            AscendC::Brcb(brcb2, betaUb, 4U, {1, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();

        // qTop = q[16..31] * eTop[16..31]; qDiag = q * eTop * mid; qg = q * factor
        AscendC::Mul(prodF32, qkF32, eTop, 64U, 64, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfOutA, prodF32[16U * kHeadDim], AscendC::RoundMode::CAST_RINT, 64U, 32, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQTopOff), bfOutA, 1, 128);
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();

        for (uint32_t b = 0; b < 2U; ++b) {
            const uint32_t bOff = b * 16U * kHeadDim;
            AscendC::Mul(prodF32[bOff], prodF32[bOff], vecScr[b * kHeadDim], 64U, 16U, bcastRow);
            AscendC::Mul(prodF32[bOff + 64], prodF32[bOff + 64], vecScr[b * kHeadDim + 64], 64U, 16U, bcastRow);
        }
        AscendC::Mul(qkF32, qkF32, factor, 64U, 64, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfOutA, prodF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        AscendC::Cast(bfOutB, qkF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQScoreOff), bfOutA, 1, 256);
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQgOff), bfOutB, 1, 256);
        if constexpr (SaveKey == 1) {
            if (t.outputMask & kOutBitQg) {
                StoreHeadMajorBf16(ptrs.qg, bfOutB, seqId, tok0, validM, hv, t);
            }
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();

        // 5. Normalize K[32,128] into qkF32, produce kTop16, kDiagL, kBg, kDiagR, kOff16, kg
        NormalizeFull32<SaveKey>(qkF32, kBf16, prodF32, rstdUb, OnesScaleKUb(), brcb2, validM, false, t);
        if constexpr (SaveKey == 1) {
            if (emitPub && t.useQkL2norm != 0U) {
                if (t.outputMask & kOutBitKNorm) {
                    AscendC::Cast(kBf16, qkF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StoreQkNormPublic(ptrs.kNorm, kBf16, seqId, tok0, validM, hk, t);
                }
                if (t.outputMask & kOutBitKRstd) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StoreRstdPublic(ptrs.kRstd, rstdUb, seqId, tok0, validM, hk, t);
                }
                SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            }
        }
        if constexpr (SaveKey == 0) {
            AscendC::Brcb(brcb2, kbgBeta, 4U, {1, 8});
        } else {
            AscendC::Brcb(brcb2, betaUb, 4U, {1, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Prefetch V into qBf16 (8 KiB) while K factors compute (must wait for Q Cast to finish reading qBf16!)
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        if (__builtin_expect(validM < kChunk, false)) {
            AscendC::Duplicate<uint16_t>(qBf16.template ReinterpretCast<uint16_t>(), 0, kChunk * kHeadDim);
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }
        {
            const uint64_t vOff = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.vStrideB : 0ULL) +
                                  uint64_t(tok0) * t.vStrideT + uint64_t(hv) * t.vStrideH;
            StridedLoad2D<bfloat16_t>(qBf16, reinterpret_cast<__gm__ bfloat16_t *>(ptrs.v) + vOff, validM, kHeadDim,
                                      t.vStrideT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        }

        // kTop16, kDiagL, kBg
        AscendC::Mul(prodF32, qkF32, eTop, 64U, 64, {1, 1, 1, 8, 8, 8});
        AscendC::Mul(factor, qkF32, factor, 64U, 64, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfOutA, prodF32[16U * kHeadDim], AscendC::RoundMode::CAST_RINT, 64U, 32, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKTopOff), bfOutA, 1, 128);
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();

        for (uint32_t b = 0; b < 2U; ++b) {
            const uint32_t bOff = b * 16U * kHeadDim;
            AscendC::Mul(prodF32[bOff], prodF32[bOff], vecScr[b * kHeadDim], 64U, 16U, bcastRow);
            AscendC::Mul(prodF32[bOff + 64], prodF32[bOff + 64], vecScr[b * kHeadDim + 64], 64U, 16U, bcastRow);
        }
        AscendC::Mul(factor, factor, brcb2, 64U, kChunk, {1, 1, 0, 16, 16, 1});
        AscendC::Mul(factor[64], factor[64], brcb2, 64U, kChunk, {1, 1, 0, 16, 16, 1});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfOutA, prodF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        AscendC::Cast(bfOutB, factor, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKScorePlusOff), bfOutA, 1, 256);
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKbgOff), bfOutB, 1, 256);
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();

        // kDiagR, kOff16, kg
        AscendC::Mul(prodF32, qkF32, eBot, 64U, 64, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t b = 0; b < 2U; ++b) {
            const uint32_t bOff = b * 16U * kHeadDim;
            AscendC::Mul(eBot[bOff], eBot[bOff], vecScr[(5U + b) * kHeadDim], 64U, 16U, bcastRow);
            AscendC::Mul(eBot[bOff + 64], eBot[bOff + 64], vecScr[(5U + b) * kHeadDim + 64], 64U, 16U, bcastRow);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(factor, qkF32, eBot, 64U, 64, {1, 1, 1, 8, 8, 8}); // kg
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t b = 0; b < 2U; ++b) {
            const uint32_t bOff = b * 16U * kHeadDim;
            AscendC::Mul(qkF32[bOff], prodF32[bOff], vecScr[b * kHeadDim], 64U, 16U, bcastRow);
            AscendC::Mul(qkF32[bOff + 64], prodF32[bOff + 64], vecScr[b * kHeadDim + 64], 64U, 16U, bcastRow);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfOutA, qkF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        AscendC::Cast(bfOutB, factor, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKScoreMinusOff), bfOutA, 1, 256);
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKgOff), bfOutB, 1, 256);
        if constexpr (SaveKey == 1) {
            if (t.outputMask & kOutBitKg) {
                StoreHeadMajorBf16(ptrs.kg, bfOutB, seqId, tok0, validM, hv, t);
            }
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();

        // kOff16 = prodF32[0..15] * bridge(1,0)
        AscendC::Mul(qkF32, prodF32, vecScr[2U * kHeadDim], 64U, 16U, bcastRow);
        AscendC::Mul(qkF32[64], prodF32[64], vecScr[2U * kHeadDim + 64], 64U, 16U, bcastRow);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfOutA, qkF32, AscendC::RoundMode::CAST_RINT, 64U, 32, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKOffOff), bfOutA, 1, 128);
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();

        // 6. v_b = v * beta (and for SaveKey==0, pre-exponentiate gLastUb for S6!)
        if constexpr (SaveKey == 0) {
            AscendC::Maxs(gLastUb, gLastUb, -85.0F, kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(gLastUb, gLastUb, 85.0F, kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(gLastUb, gLastUb, kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        AscendC::Cast(qkF32, qBf16, AscendC::RoundMode::CAST_NONE, 64U, 64, {1, 1, 8, 4});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(qkF32, qkF32, brcb, 64U, kChunk, {1, 1, 0, 16, 16, 1});
        AscendC::Mul(qkF32[64], qkF32[64], brcb, 64U, kChunk, {1, 1, 0, 16, 16, 1});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfOutA, qkF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        CopyUbToGm32B(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsVbOff), bfOutA, 1, 256);

        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
    }

    template <uint32_t SaveKey>
    __aicore__ inline void NormalizeFull32(AscendC::LocalTensor<float> dstF32, AscendC::LocalTensor<bfloat16_t> rawBf16,
                                           AscendC::LocalTensor<float> sqF32, AscendC::LocalTensor<float> rstdUb,
                                           AscendC::LocalTensor<float> onesScale, AscendC::LocalTensor<float> brcbTmp,
                                           uint32_t rows, bool isQuery, const FlashKdaFwdTiling &t)
    {
        if (__builtin_expect(rows < kChunk, false)) {
            AscendC::Duplicate<float>(dstF32[rows * kHeadDim], 0.0F, (kChunk - rows) * kHeadDim);
        }
        AscendC::Cast(dstF32, rawBf16, AscendC::RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(rows * 2U),
                      {1, 1, 8, 4});
        AscendC::PipeBarrier<PIPE_V>();
        if (t.useQkL2norm != 0U) {
            AscendC::Mul(sqF32, dstF32, dstF32, 64U, static_cast<uint8_t>(rows * 2U), {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(sqF32, sqF32, sqF32[64], 64U, static_cast<uint8_t>(rows), {1, 1, 1, 16, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum<float>(rstdUb, sqF32, 64, static_cast<int32_t>(rows), 1, 1, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(rstdUb, rstdUb, t.epsilon, rows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sqrt(rstdUb, rstdUb, rows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(rstdUb, rstdUb, rows);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (SaveKey == 0) {
                if (isQuery) {
                    AscendC::Muls(rstdUb, rstdUb, t.scale, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            AscendC::Brcb(brcbTmp, rstdUb, 4U, {1, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(dstF32, dstF32, brcbTmp, 64U, static_cast<uint8_t>(rows), {1, 1, 0, 16, 16, 1});
            AscendC::Mul(dstF32[64], dstF32[64], brcbTmp, 64U, static_cast<uint8_t>(rows), {1, 1, 0, 16, 16, 1});
            AscendC::PipeBarrier<PIPE_V>();
        } else if constexpr (SaveKey == 0) {
            if (isQuery) {
                AscendC::Muls(dstF32, dstF32, t.scale, 64U, static_cast<uint8_t>(rows * 2U), {1, 1, 8, 8});
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ __attribute__((noinline)) void LoadGFull32(AscendC::LocalTensor<float> dstF32,
                                                          AscendC::LocalTensor<bfloat16_t> bfTmp, uint32_t seqId,
                                                          uint32_t tok0, uint32_t rows, uint32_t hv,
                                                          const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        uint64_t gStrideT = 0;
        uint64_t gOff = 0;
        if (t.layout == kLayoutNTD) {
            gStrideT = kHeadDim;
            gOff = (uint64_t(hv) * t.T + tok0) * kHeadDim;
        } else {
            gStrideT = uint64_t(t.HV) * kHeadDim;
            gOff = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.S * gStrideT : 0ULL) + uint64_t(tok0) * gStrideT +
                   uint64_t(hv) * kHeadDim;
        }
        if (__builtin_expect(t.gIsFp32 != 0U, true)) {
            StridedLoad2D<float>(dstF32, reinterpret_cast<__gm__ float *>(ptrs.g) + gOff, rows, kHeadDim, gStrideT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
        } else {
            StridedLoad2D<bfloat16_t>(bfTmp, reinterpret_cast<__gm__ bfloat16_t *>(ptrs.g) + gOff, rows, kHeadDim,
                                      gStrideT);
            SyncVecPipe<AscendC::HardEvent::MTE2_V>();
            AscendC::Cast(dstF32, bfTmp, AscendC::RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(rows * 2U),
                          {1, 1, 8, 4});
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    // Vectorized LoadBeta for both FP32 and BF16 (zero scalar loops!)
    __aicore__ __attribute__((noinline)) void LoadBeta32(AscendC::LocalTensor<float> dstF32,
                                                         AscendC::LocalTensor<float> f32Tmp,
                                                         AscendC::LocalTensor<bfloat16_t> bfTmp, uint32_t seqId,
                                                         uint32_t tok0, uint32_t rows, uint32_t hv,
                                                         const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        if (__builtin_expect(rows < kChunk, false)) {
            AscendC::Duplicate<float>(dstF32, 0.0F, kChunk);
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }
        if (__builtin_expect(rows == 0U, false)) {
            return;
        }
        if (t.layout == kLayoutNTD) {
            const uint64_t off = uint64_t(hv) * t.T + tok0;
            if (__builtin_expect(t.betaIsFp32 != 0U, true)) {
                AscendC::GlobalTensor<float> gm;
                gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ptrs.beta) + off);
                AscendC::DataCopyPad(dstF32, gm,
                                     AscendC::DataCopyExtParams{1, static_cast<uint32_t>(rows * 4U), 0, 0, 0},
                                     AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0F});
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
            } else {
                AscendC::GlobalTensor<bfloat16_t> gm;
                gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ptrs.beta) + off);
                AscendC::DataCopyPad(
                    bfTmp, gm, AscendC::DataCopyExtParams{1, static_cast<uint32_t>(rows * 2U), 0, 0, 0},
                    AscendC::DataCopyPadExtParams<bfloat16_t>{false, 0, 0, static_cast<bfloat16_t>(0)});
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(dstF32, bfTmp, AscendC::RoundMode::CAST_NONE, rows);
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            const uint64_t strideT = t.HV;
            const uint64_t baseOff =
                ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.S * strideT : 0ULL) + uint64_t(tok0) * strideT + hv;
            if (__builtin_expect(t.betaIsFp32 != 0U, true)) {
                AscendC::GlobalTensor<float> gm;
                gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ptrs.beta) + baseOff);
                AscendC::DataCopyExtParams ext{static_cast<uint16_t>(rows), 4U,
                                               static_cast<uint32_t>((strideT - 1ULL) * 4ULL), 0U, 0U};
                AscendC::DataCopyPad(f32Tmp, gm, ext, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0F});
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                AscendC::Gather(dstF32, f32Tmp, GatherBeta32Ub(), 0U, rows);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::GlobalTensor<bfloat16_t> gm;
                gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ptrs.beta) + baseOff);
                AscendC::DataCopyExtParams ext{static_cast<uint16_t>(rows), 2U,
                                               static_cast<uint32_t>((strideT - 1ULL) * 2ULL), 0U, 0U};
                AscendC::DataCopyPad(
                    bfTmp, gm, ext, AscendC::DataCopyPadExtParams<bfloat16_t>{false, 0, 0, static_cast<bfloat16_t>(0)});
                SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(f32Tmp, bfTmp, AscendC::RoundMode::CAST_NONE, rows * 16U);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(dstF32, f32Tmp, GatherBeta64Ub(), 0U, rows);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void StoreQkNormPublic(GM_ADDR dst, AscendC::LocalTensor<bfloat16_t> src, uint32_t seqId,
                                             uint32_t tok, uint32_t rows, uint32_t hk, const FlashKdaFwdTiling &t)
    {
        if (__builtin_expect(rows == 0, false))
            return;
        uint64_t off = 0, strideT = kHeadDim;
        if (t.layout == kLayoutBSND) {
            strideT = uint64_t(t.HK) * kHeadDim;
            off = (uint64_t(seqId) * t.S + tok) * strideT + uint64_t(hk) * kHeadDim;
        } else if (t.layout == kLayoutBNSD) {
            off = ((uint64_t(seqId) * t.HK + hk) * t.S + tok) * kHeadDim;
        } else if (t.layout == kLayoutTND) {
            strideT = uint64_t(t.HK) * kHeadDim;
            off = uint64_t(tok) * strideT + uint64_t(hk) * kHeadDim;
        } else {
            off = (uint64_t(hk) * t.T + tok) * kHeadDim;
        }
        StridedStore2D<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t *>(dst) + off, src, rows, kHeadDim, strideT);
    }

    __aicore__ inline void StoreRstdPublic(GM_ADDR dst, AscendC::LocalTensor<float> src, uint32_t seqId, uint32_t tok,
                                           uint32_t rows, uint32_t hk, const FlashKdaFwdTiling &t)
    {
        if (__builtin_expect(rows == 0, false))
            return;
        const uint64_t lenS = (t.layout < kLayoutTND) ? t.S : t.T;
        const uint64_t off =
            ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.HK * lenS : 0ULL) + uint64_t(hk) * lenS + tok;
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst) + off);
        AscendC::DataCopyPad(gm, src, AscendC::DataCopyExtParams{1, static_cast<uint32_t>(rows * 4U), 0, 0, 0});
    }

    __aicore__ inline void StoreBetaActPublic(GM_ADDR dst, AscendC::LocalTensor<float> src, uint32_t seqId,
                                              uint32_t tok, uint32_t rows, uint32_t hv, const FlashKdaFwdTiling &t)
    {
        if (__builtin_expect(rows == 0, false))
            return;
        const uint64_t lenS = (t.layout < kLayoutTND) ? t.S : t.T;
        const uint64_t off =
            ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.HV * lenS : 0ULL) + uint64_t(hv) * lenS + tok;
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst) + off);
        AscendC::DataCopyPad(gm, src, AscendC::DataCopyExtParams{1, static_cast<uint32_t>(rows * 4U), 0, 0, 0});
    }

    __aicore__ inline void StoreHeadMajorF32(GM_ADDR dst, AscendC::LocalTensor<float> src, uint32_t seqId, uint32_t tok,
                                             uint32_t rows, uint32_t hv, const FlashKdaFwdTiling &t)
    {
        if (__builtin_expect(rows == 0, false))
            return;
        const uint64_t lenS = (t.layout < kLayoutTND) ? t.S : t.T;
        const uint64_t off =
            (((t.layout < kLayoutTND) ? uint64_t(seqId) * t.HV * lenS : 0ULL) + uint64_t(hv) * lenS + tok) * kHeadDim;
        StridedStore2D<float>(reinterpret_cast<__gm__ float *>(dst) + off, src, rows, kHeadDim, kHeadDim);
    }

    __aicore__ inline void StoreHeadMajorBf16(GM_ADDR dst, AscendC::LocalTensor<bfloat16_t> src, uint32_t seqId,
                                              uint32_t tok, uint32_t rows, uint32_t hv, const FlashKdaFwdTiling &t)
    {
        if (__builtin_expect(rows == 0, false))
            return;
        const uint64_t lenS = (t.layout < kLayoutTND) ? t.S : t.T;
        const uint64_t off =
            (((t.layout < kLayoutTND) ? uint64_t(seqId) * t.HV * lenS : 0ULL) + uint64_t(hv) * lenS + tok) * kHeadDim;
        StridedStore2D<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t *>(dst) + off, src, rows, kHeadDim, kHeadDim);
    }

    __aicore__ inline void StoreMatrix32Public(GM_ADDR dst, AscendC::LocalTensor<bfloat16_t> src, uint32_t seqId,
                                               uint32_t tok, uint32_t rows, uint32_t hv, const FlashKdaFwdTiling &t)
    {
        if (__builtin_expect(rows == 0, false))
            return;
        const uint64_t lenS = (t.layout < kLayoutTND) ? t.S : t.T;
        const uint64_t off =
            (((t.layout < kLayoutTND) ? uint64_t(seqId) * t.HV * lenS : 0ULL) + uint64_t(hv) * lenS + tok) * kChunk;
        StridedStore2D<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t *>(dst) + off, src, rows, kChunk, kChunk);
    }

    uint32_t subIdx_ = 0;
    uint32_t lastHv_ = kInvalidHead;
    uint32_t cachedSeqId_ = kInvalidHead;
    uint32_t cachedHk_ = kInvalidHead;
    uint32_t cachedHv_ = kInvalidHead;
    float expALog_ = 1.0F;
    uint64_t gStrideT_ = 0ULL;
    uint64_t gStrideB_ = 0ULL;
    uint64_t betaStrideB_ = 0ULL;
    __gm__ bfloat16_t *qHeadBase_ = nullptr;
    __gm__ bfloat16_t *kHeadBase_ = nullptr;
    __gm__ bfloat16_t *vHeadBase_ = nullptr;
    __gm__ float *gHeadBase_ = nullptr;
    __gm__ float *betaHeadBase_ = nullptr;
    bool s0Mte3Pending_ = false;
    bool s2Mte3Pending_ = false;
    bool s6Mte3Pending_ = false;
    bool s6MidMte3Pending_ = false;
    bool s6HighMte3Pending_ = false;
    bool hSpecMte3Pending_ = false;
    bool exactTablesReady_ = false;
    bool gateBetaPrefetched_ = false;
    bool betaPrefetched_ = false;
    uint32_t betaMode_ = 0;
    uint32_t betaHvAlign_ = 0;
    uint32_t betaGatherBase_ = 0;
    uint32_t betaHvBase_ = 0;
    bool smallHeadCacheReady_ = false;
    float expALogCache_[kSmallMaxCachedHeads]{};
    uint16_t betaGap_ = 0;
    bool qGapOk_ = false;
    bool kGapOk_ = false;
    bool vGapOk_ = false;
    bool gGapOk_ = false;
    uint16_t qGap_ = 0;
    uint16_t kGap_ = 0;
    uint16_t vGap_ = 0;
    uint16_t gGap_ = 0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf_;
    AscendC::LocalTensor<float> ubF32_;
    AscendC::LocalTensor<bfloat16_t> ubBf16_;
    AscendC::LocalTensor<uint32_t> ubU32_;
};

} // namespace FlashKdaFwdArch22
#endif
