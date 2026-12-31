/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * AIC (Cube) stages for Chunk-32 FlashKdaFwd (Atlas A2/A3, DAV_2201):
 *   S1 (GateKey=0): Single fused 64x32x128 GEMM ([QScore; KScorePlus] @ KScoreMinus^T)
 *   S1 (GateKey=1): 2-block 16x16 safe factorization (2 diag + 1 off-diag)
 *   FwdH (SaveKey=0):
 *     1. w = Akk @ kBg_neg   (L0C -> L1 NZ, zero GM; Akk is exact FP32-solved by AIV)
 *     2. v_new = Akk @ vB + w @ H  (L0C fused -> L1 NZ, zero GM, eliminates S4)
 *     3. o_inter = qg_scaled @ H   (reuses H in L0B)
 *     4. deltaH = kg^T @ v_new     (FP32 -> GM, signals AIV immediately)
 *     5. attn = o_inter + Aqk @ v_new (deferred strided BF16 GM store after PreFwdH)
 *   FwdH (SaveKey=1): Unfused WY + Inter + S5 for full training cache export
 */
#pragma once
#include "../flash_kda_fwd_struct.h"

#if defined(__DAV_C220_CUBE__)
#include "kernel_operator.h"

namespace FlashKdaFwdArch22 {

template <AscendC::HardEvent Ev>
__aicore__ inline void SyncCube()
{
    AscendC::SetFlag<Ev>(EVENT_ID7);
    AscendC::WaitFlag<Ev>(EVENT_ID7);
}

__aicore__ inline void IssueMad(AscendC::LocalTensor<float> out, AscendC::LocalTensor<bfloat16_t> a,
                                AscendC::LocalTensor<bfloat16_t> b, const AscendC::MmadParams &p)
{
    mad(reinterpret_cast<__cc__ float *>(out.GetPhyAddr()), reinterpret_cast<__ca__ bfloat16_t *>(a.GetPhyAddr()),
        reinterpret_cast<__cb__ bfloat16_t *>(b.GetPhyAddr()), p.m, p.k, p.n, 0, false, false, p.cmatrixInitVal);
}

__aicore__ inline void StoreNz(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<float> src,
                               const AscendC::FixpipeParamsV220 &p)
{
    copy_matrix_cc_to_cbuf(reinterpret_cast<__cbuf__ bfloat16_t *>(dst.GetPhyAddr()),
                           reinterpret_cast<__cc__ float *>(src.GetPhyAddr()), 0, p.nSize, p.mSize, p.dstStride,
                           p.srcStride, 0, QuantMode_t::F322BF16, false, false, false);
}

template <typename T>
__aicore__ inline void StoreNd(AscendC::GlobalTensor<T> dst, AscendC::LocalTensor<float> src,
                               const AscendC::FixpipeParamsV220 &p)
{
    if constexpr (sizeof(T) == 2) {
        copy_matrix_cc_to_gm(dst.GetPhyAddr(0), reinterpret_cast<__cc__ float *>(src.GetPhyAddr()), 0, p.nSize, p.mSize,
                             p.dstStride, p.srcStride, 0, QuantMode_t::F322BF16, false, false, true);
    } else {
        copy_matrix_cc_to_gm(dst.GetPhyAddr(0), reinterpret_cast<__cc__ float *>(src.GetPhyAddr()), 0, p.nSize, p.mSize,
                             p.dstStride, p.srcStride, 0, QuantMode_t::NoQuant, false, false, true);
    }
}

template <uint32_t Rows, uint32_t K, uint32_t SrcRows = Rows>
__aicore__ inline void LoadL0A_NoTrans(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<bfloat16_t> src)
{
    static_assert(Rows % 16 == 0 && K % 16 == 0 && SrcRows % 16 == 0, "16-aligned");
    AscendC::LoadData2DParams p{};
    p.repeatTimes = K / 16;
    p.srcStride = SrcRows / 16;
    p.dstGap = 0;
    p.ifTranspose = false;
    for (uint32_t r = 0; r < Rows / 16; ++r) {
        AscendC::LoadData(dst[r * K * 16], src[r * 256], p);
    }
}

// For A[K, M]^T @ B[K, N]: src is NZ of [K, M] (dstNzC0Stride = K)
template <uint32_t K, uint32_t M>
__aicore__ inline void LoadL0A_Trans(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<bfloat16_t> src)
{
    static_assert(K % 16 == 0 && M % 16 == 0, "16-aligned");
    AscendC::LoadData2DParams p{};
    p.repeatTimes = (M / 16) * (K / 16);
    p.srcStride = 1;
    p.dstGap = 0;
    p.ifTranspose = true;
    AscendC::LoadData(dst, src, p);
}

// For A[M, K] @ B[K, N]: src is NZ of [SrcRows, N] (dstNzC0Stride = SrcRows)
template <uint32_t K, uint32_t N, uint32_t SrcRows = K>
__aicore__ inline void LoadL0B_NoTrans(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<bfloat16_t> src)
{
    static_assert(K % 16 == 0 && N % 16 == 0 && SrcRows % 16 == 0, "16-aligned");
    AscendC::LoadData2DParams p{};
    p.repeatTimes = N / 16;
    p.srcStride = SrcRows / 16;
    p.dstGap = 0;
    p.ifTranspose = true;
    for (uint32_t k = 0; k < K / 16; ++k) {
        AscendC::LoadData(dst[k * N * 16], src[k * 256], p);
    }
}

// For A[M, K] @ B[N, K]^T: src is NZ of [SrcRows, K] (dstNzC0Stride = SrcRows)
template <uint32_t N, uint32_t K, uint32_t SrcRows = N>
__aicore__ inline void LoadL0B_Trans(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<bfloat16_t> src)
{
    static_assert(N % 16 == 0 && K % 16 == 0 && SrcRows % 16 == 0, "16-aligned");
    if constexpr (SrcRows == N) {
        AscendC::LoadData2DParams p{};
        p.repeatTimes = (K / 16) * (N / 16);
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        AscendC::LoadData(dst, src, p);
    } else if constexpr (N == 16) {
        AscendC::LoadData2DParams p{};
        p.repeatTimes = K / 16;
        p.srcStride = SrcRows / 16;
        p.dstGap = 0;
        p.ifTranspose = false;
        AscendC::LoadData(dst, src, p);
    } else {
        AscendC::LoadData2DParams p{};
        p.repeatTimes = N / 16;
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        for (uint32_t k = 0; k < K / 16; ++k) {
            AscendC::LoadData(dst[k * (N / 16) * 256U], src[k * (SrcRows / 16) * 256U], p);
        }
    }
}

template <uint32_t Rows, uint32_t Cols>
__aicore__ inline void CopyGmToL1Nz(AscendC::LocalTensor<bfloat16_t> dstL1, AscendC::GlobalTensor<bfloat16_t> srcGm,
                                    uint32_t srcStride)
{
    copy_gm_to_cbuf_multi_nd2nz_b16(reinterpret_cast<__cbuf__ bfloat16_t *>(dstL1.GetPhyAddr()), srcGm.GetPhyAddr(0), 0,
                                    1, Rows, Cols, 0, srcStride, Rows, 1, 0);
}

class FlashKdaFwdCube {
public:
    __aicore__ inline void Init(AscendC::TPipe &pipe)
    {
        // L1: 448 KiB double-buffered (out of 512 KiB)
        //   Bank 0 [0, 168) KiB    : Stream 0/1 FwdH (84 KiB each: H:32, Akk:2, Aqk:2, Kbg:8, Vb:8, Kg:8, Qg:8, W:8,
        //   Vn:8) Shared [168, 216) KiB  : S1 Score buffers (24 KiB x 2 streams for GateKey=0, or 36 KiB for GateKey=1)
        //   Bank 1 [256, 424) KiB  : Stream 0/1 FwdH second L1 bank for MTE2 preloading
        // L0C: 128 KiB (32768 floats, full DAV_2201 L0C)
        //   [0, 16384)     : deltaH [128, 128] FP32 (64 KiB) / w [32, 128] FP32 / S1 preloaded [8192..12288)
        //   [16384, 24576) : u / v_new [32, 128] FP32 (16 KiB x 2 streams)
        //   [24576, 32768) : attn [32, 128] FP32 (16 KiB x 2 streams) / S1 prologue [28672..32768)
        set_nd_para(1ULL);
        pipe.InitBuffer(l1Buf_, 448 * kKiB);
        pipe.InitBuffer(l0aBuf_, 32 * kKiB);
        pipe.InitBuffer(l0bBuf_, 32 * kKiB);
        pipe.InitBuffer(l0cBuf_, 128 * kKiB);

        l1_ = l1Buf_.Get<bfloat16_t>();
        l0a_ = l0aBuf_.Get<bfloat16_t>();
        l0b_ = l0bBuf_.Get<bfloat16_t>();
        l0c_ = l0cBuf_.Get<float>();
        eyeLoaded_ = false;
        preInvMask_ = 0U;
    }

    __aicore__ inline void EnsureEye16Loaded(GM_ADDR coreBase)
    {
        if (__builtin_expect(!eyeLoaded_, false)) {
            auto l1Eye = l1_[240 * kKiB / 2]; // 512 B (I_16 NZ == ND)
            AscendC::GlobalTensor<bfloat16_t> gEye;
            gEye.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(coreBase + kWsEye16Off));
            CopyGmToL1Nz<16, 16>(l1Eye, gEye, 16U);
            SyncCube<AscendC::HardEvent::MTE2_MTE1>();
            eyeLoaded_ = true;
        }
    }

    // S1 (GateKey == 0): Fused 64x32x128 Score GEMM for 1 or 2 streams with 2-deep MTE2 overlap.
    // Produces [Aqk_raw[32,32]; Akk_raw[32,32]] contiguously at kWsScoreF32Off.
    __aicore__ inline void RunS1_Fused32(GM_ADDR slot0, GM_ADDR slot1, bool isDual)
    {
        auto l1A0 = l1_[168 * kKiB / 2]; // [64, 128] = 16 KiB
        auto l1B0 = l1_[184 * kKiB / 2]; // [32, 128] =  8 KiB
        auto l1A1 = l1_[192 * kKiB / 2]; // [64, 128] = 16 KiB
        auto l1B1 = l1_[208 * kKiB / 2]; // [32, 128] =  8 KiB

        AscendC::GlobalTensor<bfloat16_t> qk0, km0;
        AscendC::GlobalTensor<float> out0;
        qk0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slot0 + kWsQScoreOff));
        km0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slot0 + kWsKScoreMinusOff));
        out0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slot0 + kWsScoreF32Off));

        SyncCube<AscendC::HardEvent::MTE1_MTE2>();
        CopyGmToL1Nz<64, 128>(l1A0, qk0, kHeadDim);
        CopyGmToL1Nz<32, 128>(l1B0, km0, kHeadDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);

        if (isDual) {
            AscendC::GlobalTensor<bfloat16_t> qk1, km1;
            qk1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slot1 + kWsQScoreOff));
            km1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slot1 + kWsKScoreMinusOff));
            CopyGmToL1Nz<64, 128>(l1A1, qk1, kHeadDim);
            CopyGmToL1Nz<32, 128>(l1B1, km1, kHeadDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
        }

        AscendC::MmadParams mm{};
        mm.m = 64;
        mm.n = 32;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        auto fix = AscendC::FixpipeParamsV220(32, 64, 64, 32, false);
        fix.quantPre = QuantMode_t::NoQuant;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0A_NoTrans<64, 128>(l0a_, l1A0);
        LoadL0B_Trans<32, 128>(l0b_, l1B0);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        IssueMad(l0c_[28672], l0a_, l0b_, mm);
        SyncCube<AscendC::HardEvent::M_FIX>();
        StoreNd<float>(out0, l0c_[28672], fix);

        if (isDual) {
            AscendC::GlobalTensor<float> out1;
            out1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slot1 + kWsScoreF32Off));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0A_NoTrans<64, 128>(l0a_, l1A1);
            LoadL0B_Trans<32, 128>(l0b_, l1B1);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            IssueMad(l0c_[30720], l0a_, l0b_, mm);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNd<float>(out1, l0c_[30720], fix);
        }
    }

    // S1 (GateKey == 0) fast path: consumes MTE2-preloaded l1_[168..216) (EVENT_ID4/5) and uses free l0c_[8192..12288)
    // (100% disjoint from FwdH_Core's gDh1_bot [0..8192) and gAttn0/1 [24576..32768) -> ZERO FIX_M stall!).
    __aicore__ inline void RunS1_Fused32_Preloaded(GM_ADDR slot0, GM_ADDR slot1, bool isDual, uint32_t l0cBase = 8192U)
    {
        auto l1A0 = l1_[168 * kKiB / 2];
        auto l1B0 = l1_[184 * kKiB / 2];
        auto l1A1 = l1_[192 * kKiB / 2];
        auto l1B1 = l1_[208 * kKiB / 2];

        AscendC::GlobalTensor<float> out0;
        out0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slot0 + kWsScoreF32Off));

        AscendC::MmadParams mm{};
        mm.m = 64;
        mm.n = 32;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        auto fix = AscendC::FixpipeParamsV220(32, 64, 64, 32, false);
        fix.quantPre = QuantMode_t::NoQuant;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0A_NoTrans<64, 128>(l0a_, l1A0);
        LoadL0B_Trans<32, 128>(l0b_, l1B0);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        IssueMad(l0c_[l0cBase], l0a_, l0b_, mm);
        SyncCube<AscendC::HardEvent::M_FIX>();
        StoreNd<float>(out0, l0c_[l0cBase], fix);

        if (isDual) {
            AscendC::GlobalTensor<float> out1;
            out1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slot1 + kWsScoreF32Off));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0A_NoTrans<64, 128>(l0a_, l1A1);
            LoadL0B_Trans<32, 128>(l0b_, l1B1);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            IssueMad(l0c_[l0cBase + 2048U], l0a_, l0b_, mm);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNd<float>(out1, l0c_[l0cBase + 2048U], fix);
        }
    }

    // S1 (GateKey == 1): 2-block 16x16 safe factorization (2 diag + 1 off-diag) for unbounded gates.
    __aicore__ inline void RunS1_Block16(GM_ADDR slotBase)
    {
        AscendC::GlobalTensor<bfloat16_t> qDiag, kDiagL, kDiagR, qTop, kTop, kOff;
        AscendC::GlobalTensor<float> scoreOut;
        qDiag.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQScoreOff));
        kDiagL.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKScorePlusOff));
        kDiagR.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKScoreMinusOff));
        qTop.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQTopOff));
        kTop.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKTopOff));
        kOff.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKOffOff));
        scoreOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase + kWsScoreF32Off));

        auto l1QDiag = l1_[168 * kKiB / 2];  // [32, 128] = 8 KiB
        auto l1KDiagL = l1_[176 * kKiB / 2]; // [32, 128] = 8 KiB
        auto l1KDiagR = l1_[184 * kKiB / 2]; // [32, 128] = 8 KiB
        auto l1QTop = l1_[192 * kKiB / 2];   // [16, 128] = 4 KiB
        auto l1KTop = l1_[196 * kKiB / 2];   // [16, 128] = 4 KiB
        auto l1KOff = l1_[200 * kKiB / 2];   // [16, 128] = 4 KiB

        SyncCube<AscendC::HardEvent::MTE1_MTE2>();
        CopyGmToL1Nz<32, 128>(l1QDiag, qDiag, kHeadDim);
        CopyGmToL1Nz<32, 128>(l1KDiagL, kDiagL, kHeadDim);
        CopyGmToL1Nz<32, 128>(l1KDiagR, kDiagR, kHeadDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
        CopyGmToL1Nz<16, 128>(l1QTop, qTop, kHeadDim);
        CopyGmToL1Nz<16, 128>(l1KTop, kTop, kHeadDim);
        CopyGmToL1Nz<16, 128>(l1KOff, kOff, kHeadDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);

        AscendC::MmadParams mm16{};
        mm16.m = 16;
        mm16.n = 16;
        mm16.k = 128;
        mm16.cmatrixInitVal = true;
        auto fix16 = AscendC::FixpipeParamsV220(16, 16, 16, 32, false);
        fix16.quantPre = QuantMode_t::NoQuant;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
        SyncCube<AscendC::HardEvent::FIX_M>();
        for (uint32_t b = 0; b < 2U; ++b) {
            const uint32_t cBase = 28672U + b * 512U;
            const uint32_t dstOff = b * (16U * 32U + 16U);
            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0B_Trans<16, 128, 32>(l0b_, l1KDiagR[b * 256U]);
            LoadL0A_NoTrans<16, 128, 32>(l0a_[0], l1QDiag[b * 256U]);
            LoadL0A_NoTrans<16, 128, 32>(l0a_[2048], l1KDiagL[b * 256U]);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            IssueMad(l0c_[cBase], l0a_[0], l0b_, mm16);
            IssueMad(l0c_[cBase + 256U], l0a_[2048], l0b_, mm16);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNd<float>(scoreOut[dstOff], l0c_[cBase], fix16);
            StoreNd<float>(scoreOut[1024U + dstOff], l0c_[cBase + 256U], fix16);
        }

        // Single off-diagonal 16x16 block (1, 0) -> rows 16..31, cols 0..15
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0B_Trans<16, 128>(l0b_, l1KOff);
        LoadL0A_NoTrans<16, 128>(l0a_[0], l1QTop);
        LoadL0A_NoTrans<16, 128>(l0a_[2048], l1KTop);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        IssueMad(l0c_[29696U], l0a_[0], l0b_, mm16);
        IssueMad(l0c_[29952U], l0a_[2048], l0b_, mm16);
        SyncCube<AscendC::HardEvent::M_FIX>();
        StoreNd<float>(scoreOut[16U * 32U], l0c_[29696U], fix16);
        StoreNd<float>(scoreOut[1024U + 16U * 32U], l0c_[29952U], fix16);
    }

    // Adaptive L1-closed 4-stage 32x32 Euler inversion: P8 = (I+M)(I+M^2)(I+M^4)(I+M^8)
    // Triggered ONLY for streams with ||M||_inf <= 0.50F (mathematically guarantees ||(I-M)^{-1} - P8||_inf <= 3.05e-5
    // << BF16 ULP 3.9e-3!). Streams with invMask bit == 0 already hold exact FP32 Akk_inv in l1Akk.
    __aicore__ __attribute__((noinline)) void InvertAkk32InPlace(uint32_t numS, uint32_t bank, uint32_t invMask,
                                                                 bool skipFixM = false, bool singleDisjoint = false)
    {
        if (__builtin_expect(invMask == 0U, false)) {
            return;
        }
        const uint32_t bankOff = bank * (256U * kKiB / 2U);
        const uint32_t kCStage1 = singleDisjoint ? 20480U : 12288U;
        const uint32_t kCPing = singleDisjoint ? 22528U : 0U;
        const uint32_t kCPong = singleDisjoint ? 20480U : 4096U;

        auto l1Eye = l1_[240 * kKiB / 2];
        auto l1P1Base = l1_[(240 * kKiB + 512U) / 2];
        auto l1M2 = l1_[216 * kKiB / 2];
        auto l1P2 = l1_[220 * kKiB / 2];
        auto l1M4 = l1_[224 * kKiB / 2];
        auto l1P4 = l1_[228 * kKiB / 2];
        auto l1M8 = l1_[232 * kKiB / 2];
        auto l1Zero = l1_[bankOff + (32 * kKiB / 2) + 512U];

        AscendC::LoadData2DParams ldA1{};
        ldA1.repeatTimes = 1;
        ldA1.srcStride = 1;
        ldA1.dstGap = 0;
        ldA1.ifTranspose = false;

        AscendC::LoadData2DParams ldA2{};
        ldA2.repeatTimes = 2;
        ldA2.srcStride = 2;
        ldA2.dstGap = 0;
        ldA2.ifTranspose = false;

        AscendC::MmadParams mm32{};
        mm32.m = 32;
        mm32.n = 32;
        mm32.k = 32;
        mm32.cmatrixInitVal = true;

        AscendC::MmadParams mm32k64{};
        mm32k64.m = 32;
        mm32k64.n = 32;
        mm32k64.k = 64;
        mm32k64.cmatrixInitVal = true;

        auto fixNz32 = AscendC::FixpipeParamsV220(32, 32, 32, 32, false);
        fixNz32.quantPre = QuantMode_t::F322BF16;

        // Stage 1: M2 = M @ M (disjoint l0c_[12288..14336) -> zero FIX_M stall!)
        SyncCube<AscendC::HardEvent::M_MTE1>();
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            auto l1Ms = l1_[bankOff + s * (84 * kKiB / 2) + (32 * kKiB / 2)];
            LoadL0A_NoTrans<32, 32>(l0a_[s * 1024U], l1Ms);
            LoadL0B_NoTrans<32, 32>(l0b_[s * 1024U], l1Ms);
        }
        SyncCube<AscendC::HardEvent::MTE1_M>();
        if (!skipFixM) {
            SyncCube<AscendC::HardEvent::FIX_M>();
        }
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            IssueMad(l0c_[kCStage1 + s * 1024U], l0a_[s * 1024U], l0b_[s * 1024U], mm32);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            StoreNz(l1M2[s * 1024U], l0c_[kCStage1 + s * 1024U], fixNz32);
        }

        // Stage 2: P2 = [I32, M2] @ [P1; P1] AND M4 = M2 @ M2 (l0c_[0..4096))
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            auto l1P1s = l1P1Base[s * 1024U];
            auto l1M2s = l1M2[s * 1024U];
            const uint32_t aOff = s * 3072U;
            AscendC::LoadData(l0a_[aOff + 0U], l1Eye, ldA1);
            AscendC::LoadData(l0a_[aOff + 256U], l1Zero, ldA1);
            AscendC::LoadData(l0a_[aOff + 512U], l1M2s[0U], ldA2);
            AscendC::LoadData(l0a_[aOff + 1024U], l1Zero, ldA1);
            AscendC::LoadData(l0a_[aOff + 1280U], l1Eye, ldA1);
            AscendC::LoadData(l0a_[aOff + 1536U], l1M2s[256U], ldA2);
            LoadL0B_NoTrans<32, 32>(l0b_[aOff + 0U], l1P1s);
            LoadL0B_NoTrans<32, 32>(l0b_[aOff + 1024U], l1P1s);
            LoadL0A_NoTrans<32, 32>(l0a_[aOff + 2048U], l1M2s);
            LoadL0B_NoTrans<32, 32>(l0b_[aOff + 2048U], l1M2s);
        }
        SyncCube<AscendC::HardEvent::MTE1_M>();
        if (skipFixM && !singleDisjoint) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
        }
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            const uint32_t aOff = s * 3072U;
            IssueMad(l0c_[kCPing + s * 2048U], l0a_[aOff], l0b_[aOff], mm32k64);
            IssueMad(l0c_[kCPing + s * 2048U + 1024U], l0a_[aOff + 2048U], l0b_[aOff + 2048U], mm32);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            StoreNz(l1P2[s * 1024U], l0c_[kCPing + s * 2048U], fixNz32);
            StoreNz(l1M4[s * 1024U], l0c_[kCPing + s * 2048U + 1024U], fixNz32);
        }

        // Stage 3: P4 = [I32, M4] @ [P2; P2] AND M8 = M4 @ M4 (l0c_[4096..8192))
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            auto l1P2s = l1P2[s * 1024U];
            auto l1M4s = l1M4[s * 1024U];
            const uint32_t aOff = s * 3072U;
            AscendC::LoadData(l0a_[aOff + 0U], l1Eye, ldA1);
            AscendC::LoadData(l0a_[aOff + 256U], l1Zero, ldA1);
            AscendC::LoadData(l0a_[aOff + 512U], l1M4s[0U], ldA2);
            AscendC::LoadData(l0a_[aOff + 1024U], l1Zero, ldA1);
            AscendC::LoadData(l0a_[aOff + 1280U], l1Eye, ldA1);
            AscendC::LoadData(l0a_[aOff + 1536U], l1M4s[256U], ldA2);
            LoadL0B_NoTrans<32, 32>(l0b_[aOff + 0U], l1P2s);
            LoadL0B_NoTrans<32, 32>(l0b_[aOff + 1024U], l1P2s);
            LoadL0A_NoTrans<32, 32>(l0a_[aOff + 2048U], l1M4s);
            LoadL0B_NoTrans<32, 32>(l0b_[aOff + 2048U], l1M4s);
        }
        SyncCube<AscendC::HardEvent::MTE1_M>();
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            const uint32_t aOff = s * 3072U;
            IssueMad(l0c_[kCPong + s * 2048U], l0a_[aOff], l0b_[aOff], mm32k64);
            IssueMad(l0c_[kCPong + s * 2048U + 1024U], l0a_[aOff + 2048U], l0b_[aOff + 2048U], mm32);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            StoreNz(l1P4[s * 1024U], l0c_[kCPong + s * 2048U], fixNz32);
            StoreNz(l1M8[s * 1024U], l0c_[kCPong + s * 2048U + 1024U], fixNz32);
        }

        // Stage 4 (FINAL): P8 = [I32, M8] @ [P4; P4] -> l1Akk[s]! (M^16 <= 1.5e-5 << BF16 ULP!)
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            auto l1P4s = l1P4[s * 1024U];
            auto l1M8s = l1M8[s * 1024U];
            const uint32_t aOff = s * 2048U;
            AscendC::LoadData(l0a_[aOff + 0U], l1Eye, ldA1);
            AscendC::LoadData(l0a_[aOff + 256U], l1Zero, ldA1);
            AscendC::LoadData(l0a_[aOff + 512U], l1M8s[0U], ldA2);
            AscendC::LoadData(l0a_[aOff + 1024U], l1Zero, ldA1);
            AscendC::LoadData(l0a_[aOff + 1280U], l1Eye, ldA1);
            AscendC::LoadData(l0a_[aOff + 1536U], l1M8s[256U], ldA2);
            LoadL0B_NoTrans<32, 32>(l0b_[aOff + 0U], l1P4s);
            LoadL0B_NoTrans<32, 32>(l0b_[aOff + 1024U], l1P4s);
        }
        SyncCube<AscendC::HardEvent::MTE1_M>();
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            const uint32_t aOff = s * 2048U;
            IssueMad(l0c_[kCPing + s * 1024U], l0a_[aOff], l0b_[aOff], mm32k64);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t s = 0; s < numS; ++s) {
            if ((invMask & (1U << s)) == 0U) {
                continue;
            }
            auto l1AkkS = l1_[bankOff + s * (84 * kKiB / 2) + (32 * kKiB / 2)];
            StoreNz(l1AkkS, l0c_[kCPing + s * 1024U], fixNz32);
        }
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
    }

    // RunPreFwdH_Preloaded: consumes MTE2-preloaded bank (EVENT_ID0=Akk/P1, EVENT_ID2=Kbg/Vb, EVENT_ID6=Qg/Kg/Aqk).
    // When singleDisjoint==true (!isDual), runs C_Inv & w in free l0c_[20480..24576) -> ZERO FIX_M wait on gDh0!
    __aicore__ inline void RunPreFwdH_Preloaded(uint32_t bank, bool isDual, bool singleDisjoint = false)
    {
        const uint32_t numS = isDual ? 2U : 1U;
        const uint32_t bankOff = bank * (256U * kKiB / 2U);

        AscendC::MmadParams mm32x128x32{};
        mm32x128x32.m = 32;
        mm32x128x32.n = 128;
        mm32x128x32.k = 32;
        mm32x128x32.cmatrixInitVal = true;

        auto fixNz32x128 = AscendC::FixpipeParamsV220(128, 32, 32, 32, false);
        fixNz32x128.quantPre = QuantMode_t::F322BF16;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (__builtin_expect(preInvMask_ != 0U, true)) {
            InvertAkk32InPlace(numS, bank, preInvMask_, true, singleDisjoint);
        } else if (!singleDisjoint) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
        const uint32_t wL0cBase = singleDisjoint ? 20480U : 0U;
        for (uint32_t s = 0; s < numS; ++s) {
            const uint32_t l1Base = bankOff + s * (84 * kKiB / 2);
            auto l1Akk = l1_[l1Base + 32 * kKiB / 2];
            auto l1Kbg = l1_[l1Base + 36 * kKiB / 2];
            auto l1Vb = l1_[l1Base + 44 * kKiB / 2];
            auto l1W = l1_[l1Base + 68 * kKiB / 2];

            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0A_NoTrans<32, 32>(l0a_, l1Akk);
            LoadL0B_NoTrans<32, 128>(l0b_[0], l1Kbg);
            LoadL0B_NoTrans<32, 128>(l0b_[4096], l1Vb);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            IssueMad(l0c_[wL0cBase + s * 4096U], l0a_, l0b_[0], mm32x128x32);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNz(l1W, l0c_[wL0cBase + s * 4096U], fixNz32x128);
            IssueMad(l0c_[16384U + s * 4096U], l0a_, l0b_[4096], mm32x128x32);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID6);
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
    }

    // SaveKey == 0 Phase A (H-independent! Runs BEFORE WaitFlag(HReady)):
    //   1. Loads Akk/M (+ P1 if invMode==1), Kbg, Vb, Qg, Kg, Aqk for both streams into L1 [0, 168) KiB
    //   2. Runs adaptive L1-closed C_Inv (if invMode==1) + computes w[0,1] -> L1 NZ and u[0,1] -> L0C!
    __aicore__ __attribute__((noinline)) void RunPreFwdH(GM_ADDR coreBase, GM_ADDR slot0, GM_ADDR slot1, bool isDual)
    {
        EnsureEye16Loaded(coreBase);
        const uint32_t numS = isDual ? 2U : 1U;
        GM_ADDR slots[2] = {slot0, slot1};
        uint32_t invMask = 0U;
        for (uint32_t s = 0; s < numS; ++s) {
            if (AscendC::ReadGmByPassDCache<uint32_t>(reinterpret_cast<__gm__ uint32_t *>(slots[s] + kWsInvModeOff)) !=
                0U) {
                invMask |= (1U << s);
            }
        }

        SyncCube<AscendC::HardEvent::MTE1_MTE2>();
        auto l1P1Base = l1_[(240 * kKiB + 512U) / 2];
        for (uint32_t s = 0; s < numS; ++s) {
            const uint32_t l1Base = s * (84 * kKiB / 2);
            auto l1Akk = l1_[l1Base + 32 * kKiB / 2];
            AscendC::GlobalTensor<bfloat16_t> gAkk;
            gAkk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsAkkBf16Off));
            CopyGmToL1Nz<32, 32>(l1Akk, gAkk, kChunk);
            if ((invMask & (1U << s)) != 0U) {
                AscendC::GlobalTensor<bfloat16_t> gP1;
                gP1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsP1Bf16Off));
                CopyGmToL1Nz<32, 32>(l1P1Base[s * 1024U], gP1, kChunk);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

        for (uint32_t s = 0; s < numS; ++s) {
            const uint32_t l1Base = s * (84 * kKiB / 2);
            auto l1Kbg = l1_[l1Base + 36 * kKiB / 2];
            auto l1Vb = l1_[l1Base + 44 * kKiB / 2];
            AscendC::GlobalTensor<bfloat16_t> gKbg, gVb;
            gKbg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsKbgOff));
            gVb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsVbOff));
            CopyGmToL1Nz<32, 128>(l1Kbg, gKbg, kHeadDim);
            CopyGmToL1Nz<32, 128>(l1Vb, gVb, kHeadDim);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);

        for (uint32_t s = 0; s < numS; ++s) {
            const uint32_t l1Base = s * (84 * kKiB / 2);
            auto l1Aqk = l1_[l1Base + 34 * kKiB / 2];
            auto l1Kg = l1_[l1Base + 52 * kKiB / 2];
            auto l1Qg = l1_[l1Base + 60 * kKiB / 2];

            AscendC::GlobalTensor<bfloat16_t> gAqk, gKg, gQg;
            gAqk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsAqkBf16Off));
            gKg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsKgOff));
            gQg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsQgOff));

            CopyGmToL1Nz<32, 128>(l1Qg, gQg, kHeadDim);
            CopyGmToL1Nz<32, 128>(l1Kg, gKg, kHeadDim);
            CopyGmToL1Nz<32, 32>(l1Aqk, gAqk, kChunk);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);

        AscendC::MmadParams mm32x128x32{};
        mm32x128x32.m = 32;
        mm32x128x32.n = 128;
        mm32x128x32.k = 32;
        mm32x128x32.cmatrixInitVal = true;

        auto fixNz32x128 = AscendC::FixpipeParamsV220(128, 32, 32, 32, false);
        fixNz32x128.quantPre = QuantMode_t::F322BF16;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (invMask != 0U) {
            InvertAkk32InPlace(numS, 0U, invMask, false);
        } else {
            SyncCube<AscendC::HardEvent::FIX_M>();
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
        for (uint32_t s = 0; s < numS; ++s) {
            const uint32_t l1Base = s * (84 * kKiB / 2);
            auto l1Akk = l1_[l1Base + 32 * kKiB / 2];
            auto l1Kbg = l1_[l1Base + 36 * kKiB / 2];
            auto l1Vb = l1_[l1Base + 44 * kKiB / 2];
            auto l1W = l1_[l1Base + 68 * kKiB / 2];

            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0A_NoTrans<32, 32>(l0a_, l1Akk);
            LoadL0B_NoTrans<32, 128>(l0b_[0], l1Kbg);
            LoadL0B_NoTrans<32, 128>(l0b_[4096], l1Vb);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            IssueMad(l0c_[4096U + s * 4096U], l0a_, l0b_[0], mm32x128x32);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNz(l1W, l0c_[4096U + s * 4096U], fixNz32x128);
            IssueMad(l0c_[16384U + s * 4096U], l0a_, l0b_[4096], mm32x128x32);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
    }

    // SaveKey == 0 Phase B (Minimal H-dependent recurrence core, interleaved across Stream 0 & Stream 1!):
    //   Assumes RunPreFwdH already populated l1W, l1Qg, l1Kg, l1Aqk and u[0,1] in l0c_[16384/20480]!
    //   When zeroH is true (c==0 && !hasInitialState), skips H load + w@H + qg@H completely!
    //   Splits deltaH[1] into two 64x128 halves so top half overlaps StoreNd(gDh0) in l0c_[16384..24576)!
    //   Fires deltaReadyFlag IMMEDIATELY after deltaH[0,1] Fixpipe (before attn[0,1] GM stores!).
    __aicore__ inline void QueueS1AndPreFwdH_Mte2(uint32_t nxtBank, bool s1Dual, bool preDual, bool hasS1,
                                                  GM_ADDR s1Slot0, GM_ADDR s1Slot1, bool hasPre, GM_ADDR preSlot0,
                                                  GM_ADDR preSlot1, bool waitPreFlag = true)
    {
        // All destination regions (S1 [168..216), l1P1 [240.5..244.5), nxtBank [0..168) or [256..424)) are 100%
        // disjoint from current bank! One MTE1_MTE2 guard guarantees zero hazard with previous iter's MTE1 reads.
        SyncCube<AscendC::HardEvent::MTE1_MTE2>();
        if (hasS1) {
            AscendC::CrossCoreWaitFlag(kFlagP1S0a);
            auto l1A0 = l1_[168 * kKiB / 2];
            auto l1B0 = l1_[184 * kKiB / 2];
            AscendC::GlobalTensor<bfloat16_t> qk0, km0;
            qk0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(s1Slot0 + kWsQScoreOff));
            km0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(s1Slot0 + kWsKScoreMinusOff));
            CopyGmToL1Nz<64, 128>(l1A0, qk0, kHeadDim);
            CopyGmToL1Nz<32, 128>(l1B0, km0, kHeadDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
            if (s1Dual) {
                auto l1A1 = l1_[192 * kKiB / 2];
                auto l1B1 = l1_[208 * kKiB / 2];
                AscendC::GlobalTensor<bfloat16_t> qk1, km1;
                qk1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(s1Slot1 + kWsQScoreOff));
                km1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(s1Slot1 + kWsKScoreMinusOff));
                CopyGmToL1Nz<64, 128>(l1A1, qk1, kHeadDim);
                CopyGmToL1Nz<32, 128>(l1B1, km1, kHeadDim);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
            }
        }
        if (hasPre) {
            if (waitPreFlag) {
                AscendC::CrossCoreWaitFlag(kFlagP1S2);
            }
            const uint32_t numS = preDual ? 2U : 1U;
            const uint32_t bankOff = nxtBank * (256U * kKiB / 2U);
            GM_ADDR slots[2] = {preSlot0, preSlot1};
            uint32_t invMask = 0U;
            auto l1P1Base = l1_[(240 * kKiB + 512U) / 2];
            for (uint32_t s = 0; s < numS; ++s) {
                if (AscendC::ReadGmByPassDCache<uint32_t>(
                        reinterpret_cast<__gm__ uint32_t *>(slots[s] + kWsInvModeOff)) != 0U) {
                    invMask |= (1U << s);
                }
                const uint32_t l1Base = bankOff + s * (84 * kKiB / 2);
                auto l1Akk = l1_[l1Base + 32 * kKiB / 2];
                AscendC::GlobalTensor<bfloat16_t> gAkk;
                gAkk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsAkkBf16Off));
                CopyGmToL1Nz<32, 32>(l1Akk, gAkk, kChunk);
                if ((invMask & (1U << s)) != 0U) {
                    AscendC::GlobalTensor<bfloat16_t> gP1;
                    gP1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsP1Bf16Off));
                    CopyGmToL1Nz<32, 32>(l1P1Base[s * 1024U], gP1, kChunk);
                }
            }
            preInvMask_ = invMask;
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            for (uint32_t s = 0; s < numS; ++s) {
                const uint32_t l1Base = bankOff + s * (84 * kKiB / 2);
                auto l1Kbg = l1_[l1Base + 36 * kKiB / 2];
                auto l1Vb = l1_[l1Base + 44 * kKiB / 2];
                AscendC::GlobalTensor<bfloat16_t> gKbg, gVb;
                gKbg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsKbgOff));
                gVb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsVbOff));
                CopyGmToL1Nz<32, 128>(l1Kbg, gKbg, kHeadDim);
                CopyGmToL1Nz<32, 128>(l1Vb, gVb, kHeadDim);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
            for (uint32_t s = 0; s < numS; ++s) {
                const uint32_t l1Base = bankOff + s * (84 * kKiB / 2);
                auto l1Aqk = l1_[l1Base + 34 * kKiB / 2];
                auto l1Kg = l1_[l1Base + 52 * kKiB / 2];
                auto l1Qg = l1_[l1Base + 60 * kKiB / 2];
                AscendC::GlobalTensor<bfloat16_t> gAqk, gKg, gQg;
                gAqk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsAqkBf16Off));
                gKg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsKgOff));
                gQg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsQgOff));
                CopyGmToL1Nz<32, 128>(l1Qg, gQg, kHeadDim);
                CopyGmToL1Nz<32, 128>(l1Kg, gKg, kHeadDim);
                CopyGmToL1Nz<32, 32>(l1Aqk, gAqk, kChunk);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID6);
        }
    }

    __aicore__ inline void EmitDeferredAttn(GM_ADDR attnOutBase, uint64_t attnOff0, uint64_t attnOff1, uint32_t validM,
                                            uint32_t hvStrideElems, bool isDual, bool markFixM = true)
    {
        if (__builtin_expect(validM > 0U, true)) {
            auto fixAttn = AscendC::FixpipeParamsV220(128, static_cast<uint16_t>(validM), 32, hvStrideElems, false);
            fixAttn.quantPre = QuantMode_t::F322BF16;
            AscendC::GlobalTensor<bfloat16_t> gAttn0;
            gAttn0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(attnOutBase) + attnOff0);
            StoreNd<bfloat16_t>(gAttn0, l0c_[24576], fixAttn);
            if (isDual) {
                AscendC::GlobalTensor<bfloat16_t> gAttn1;
                gAttn1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(attnOutBase) + attnOff1);
                StoreNd<bfloat16_t>(gAttn1, l0c_[28672], fixAttn);
            }
        }
        if (markFixM) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID4);
        }
    }

    __aicore__ inline void RunFwdH_Core(GM_ADDR slot0, GM_ADDR slot1, GM_ADDR attnOutBase, uint64_t attnOff0,
                                        uint64_t attnOff1, uint32_t validM, uint32_t hvStrideElems, bool isDual,
                                        uint16_t deltaReadyFlag, bool zeroH = false, uint32_t bank = 0U,
                                        bool prefetchNext = false, bool hasS1 = false, GM_ADDR s1Slot0 = nullptr,
                                        GM_ADDR s1Slot1 = nullptr, bool hasPre = false, GM_ADDR preSlot0 = nullptr,
                                        GM_ADDR preSlot1 = nullptr, bool waitPreFlag = true,
                                        int32_t s1DualOverride = -1, bool splitDual = false, bool waitH1Flag = false,
                                        uint16_t delta1ReadyFlag = kFlagP2Delta1Ready, bool deferAttn = false,
                                        bool waitDeferredAttn = false, bool singleDisjoint = false)
    {
        const uint32_t bankOff = bank * (256U * kKiB / 2U);
        auto l1H0 = l1_[bankOff + 0 * kKiB / 2];
        auto l1Aqk0 = l1_[bankOff + 34 * kKiB / 2];
        auto l1Kg0 = l1_[bankOff + 52 * kKiB / 2];
        auto l1Qg0 = l1_[bankOff + 60 * kKiB / 2];
        auto l1W0 = l1_[bankOff + 68 * kKiB / 2];
        auto l1Vn0 = l1_[bankOff + 76 * kKiB / 2];

        auto l1H1 = l1_[bankOff + (84 + 0) * kKiB / 2];
        auto l1Aqk1 = l1_[bankOff + (84 + 34) * kKiB / 2];
        auto l1Kg1 = l1_[bankOff + (84 + 52) * kKiB / 2];
        auto l1Qg1 = l1_[bankOff + (84 + 60) * kKiB / 2];
        auto l1W1 = l1_[bankOff + (84 + 68) * kKiB / 2];
        auto l1Vn1 = l1_[bankOff + (84 + 76) * kKiB / 2];

        AscendC::MmadParams mm32x128x128{};
        mm32x128x128.m = 32;
        mm32x128x128.n = 128;
        mm32x128x128.k = 128;

        AscendC::MmadParams mm128x128x32{};
        mm128x128x32.m = 128;
        mm128x128x32.n = 128;
        mm128x128x32.k = 32;
        mm128x128x32.cmatrixInitVal = true;

        AscendC::MmadParams mm64x128x32{};
        mm64x128x32.m = 64;
        mm64x128x32.n = 128;
        mm64x128x32.k = 32;
        mm64x128x32.cmatrixInitVal = true;

        AscendC::MmadParams mm32x128x32{};
        mm32x128x32.m = 32;
        mm32x128x32.n = 128;
        mm32x128x32.k = 32;
        mm32x128x32.cmatrixInitVal = zeroH;

        auto fixNz32x128 = AscendC::FixpipeParamsV220(128, 32, 32, 32, false);
        fixNz32x128.quantPre = QuantMode_t::F322BF16;

        auto fixDh = AscendC::FixpipeParamsV220(128, 128, 128, kHeadDim, false);
        fixDh.quantPre = QuantMode_t::NoQuant;

        auto fixDh64 = AscendC::FixpipeParamsV220(128, 64, 64, kHeadDim, false);
        fixDh64.quantPre = QuantMode_t::NoQuant;

        auto fixAttn = AscendC::FixpipeParamsV220(128, static_cast<uint16_t>(validM), 32, hvStrideElems, false);
        fixAttn.quantPre = QuantMode_t::F322BF16;

        if (isDual && splitDual && __builtin_expect(!zeroH, true)) {
            // Split-stream staggered Dual-Stream: Stream 0 signals Delta0 early while Stream 1 computes.
            AscendC::GlobalTensor<bfloat16_t> gH0, gH1;
            gH0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slot0 + kWsHBf16Off));
            CopyGmToL1Nz<128, 128>(l1H0, gH0, kHeadDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0B_NoTrans<128, 128>(l0b_, l1H0);
            LoadL0A_NoTrans<32, 128>(l0a_[0], l1W0);
            LoadL0A_NoTrans<32, 128>(l0a_[4096], l1Qg0);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            mm32x128x128.cmatrixInitVal = false;
            IssueMad(l0c_[16384], l0a_[0], l0b_, mm32x128x128);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNz(l1Vn0, l0c_[16384], fixNz32x128);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
            if (waitDeferredAttn) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID4);
            }
            mm32x128x128.cmatrixInitVal = true;
            IssueMad(l0c_[24576], l0a_[4096], l0b_, mm32x128x128);

            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0B_NoTrans<32, 128>(l0b_, l1Vn0);
            LoadL0A_Trans<32, 128>(l0a_[0], l1Kg0);
            LoadL0A_NoTrans<32, 32>(l0a_[4096], l1Aqk0);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            IssueMad(l0c_[0], l0a_[0], l0b_, mm128x128x32);
            SyncCube<AscendC::HardEvent::M_FIX>();
            AscendC::GlobalTensor<float> gDh0;
            gDh0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slot0 + kWsDeltaHF32Off));
            StoreNd<float>(gDh0, l0c_[0], fixDh);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(deltaReadyFlag);
            IssueMad(l0c_[24576], l0a_[4096], l0b_, mm32x128x32);

            if (waitH1Flag) {
                AscendC::CrossCoreWaitFlag(kFlagP2H1Ready);
            }
            gH1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slot1 + kWsHBf16Off));
            CopyGmToL1Nz<128, 128>(l1H1, gH1, kHeadDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
            if (prefetchNext) {
                QueueS1AndPreFwdH_Mte2(bank ^ 1U, (s1DualOverride >= 0) ? (s1DualOverride != 0) : isDual, isDual, hasS1,
                                       s1Slot0, s1Slot1, hasPre, preSlot0, preSlot1, waitPreFlag);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0B_NoTrans<128, 128>(l0b_, l1H1);
            LoadL0A_NoTrans<32, 128>(l0a_[0], l1W1);
            LoadL0A_NoTrans<32, 128>(l0a_[4096], l1Qg1);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            mm32x128x128.cmatrixInitVal = false;
            IssueMad(l0c_[20480], l0a_[0], l0b_, mm32x128x128);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNz(l1Vn1, l0c_[20480], fixNz32x128);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
            mm32x128x128.cmatrixInitVal = true;
            IssueMad(l0c_[28672], l0a_[4096], l0b_, mm32x128x128);

            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0B_NoTrans<32, 128>(l0b_, l1Vn1);
            LoadL0A_Trans<32, 128>(l0a_[0], l1Kg1);
            LoadL0A_NoTrans<32, 32>(l0a_[4096], l1Aqk1);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            IssueMad(l0c_[16384], l0a_[0], l0b_, mm64x128x32);
            SyncCube<AscendC::HardEvent::M_FIX>();
            AscendC::GlobalTensor<float> gDh1;
            gDh1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slot1 + kWsDeltaHF32Off));
            StoreNd<float>(gDh1, l0c_[16384], fixDh64);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            IssueMad(l0c_[0], l0a_[2048], l0b_, mm64x128x32);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNd<float>(gDh1[8192], l0c_[0], fixDh64);
            if (prefetchNext && hasPre) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
            }
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(delta1ReadyFlag);
            IssueMad(l0c_[28672], l0a_[4096], l0b_, mm32x128x32);
        } else {
            if (__builtin_expect(zeroH, false)) {
                if (prefetchNext) {
                    QueueS1AndPreFwdH_Mte2(bank ^ 1U, (s1DualOverride >= 0) ? (s1DualOverride != 0) : isDual, isDual,
                                           hasS1, s1Slot0, s1Slot1, hasPre, preSlot0, preSlot1, waitPreFlag);
                }
                SyncCube<AscendC::HardEvent::M_FIX>();
                StoreNz(l1Vn0, l0c_[16384], fixNz32x128);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
                if (isDual) {
                    StoreNz(l1Vn1, l0c_[20480], fixNz32x128);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
                }
                SyncCube<AscendC::HardEvent::FIX_M>();
            } else {
                AscendC::GlobalTensor<bfloat16_t> gH0, gH1;
                gH0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slot0 + kWsHBf16Off));
                CopyGmToL1Nz<128, 128>(l1H0, gH0, kHeadDim);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
                if (isDual) {
                    gH1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slot1 + kWsHBf16Off));
                    CopyGmToL1Nz<128, 128>(l1H1, gH1, kHeadDim);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
                if (prefetchNext) {
                    QueueS1AndPreFwdH_Mte2(bank ^ 1U, (s1DualOverride >= 0) ? (s1DualOverride != 0) : isDual, isDual,
                                           hasS1, s1Slot0, s1Slot1, hasPre, preSlot0, preSlot1, waitPreFlag);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
                SyncCube<AscendC::HardEvent::M_MTE1>();
                LoadL0B_NoTrans<128, 128>(l0b_, l1H0);
                LoadL0A_NoTrans<32, 128>(l0a_[0], l1W0);
                LoadL0A_NoTrans<32, 128>(l0a_[4096], l1Qg0);
                SyncCube<AscendC::HardEvent::MTE1_M>();
                if (!singleDisjoint) {
                    SyncCube<AscendC::HardEvent::FIX_M>();
                }
                mm32x128x128.cmatrixInitVal = false;
                IssueMad(l0c_[16384], l0a_[0], l0b_, mm32x128x128);
                SyncCube<AscendC::HardEvent::M_FIX>();
                StoreNz(l1Vn0, l0c_[16384], fixNz32x128);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
                if (waitDeferredAttn) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID4);
                }
                mm32x128x128.cmatrixInitVal = true;
                IssueMad(l0c_[24576], l0a_[4096], l0b_, mm32x128x128);

                if (isDual) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
                    SyncCube<AscendC::HardEvent::M_MTE1>();
                    LoadL0B_NoTrans<128, 128>(l0b_, l1H1);
                    LoadL0A_NoTrans<32, 128>(l0a_[0], l1W1);
                    LoadL0A_NoTrans<32, 128>(l0a_[4096], l1Qg1);
                    SyncCube<AscendC::HardEvent::MTE1_M>();
                    mm32x128x128.cmatrixInitVal = false;
                    IssueMad(l0c_[20480], l0a_[0], l0b_, mm32x128x128);
                    SyncCube<AscendC::HardEvent::M_FIX>();
                    StoreNz(l1Vn1, l0c_[20480], fixNz32x128);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
                    mm32x128x128.cmatrixInitVal = true;
                    IssueMad(l0c_[28672], l0a_[4096], l0b_, mm32x128x128);
                }
            }

            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0B_NoTrans<32, 128>(l0b_, l1Vn0);
            LoadL0A_Trans<32, 128>(l0a_[0], l1Kg0);
            LoadL0A_NoTrans<32, 32>(l0a_[4096], l1Aqk0);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            if (singleDisjoint && waitDeferredAttn) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            }
            IssueMad(l0c_[0], l0a_[0], l0b_, mm128x128x32);
            SyncCube<AscendC::HardEvent::M_FIX>();
            AscendC::GlobalTensor<float> gDh0;
            gDh0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slot0 + kWsDeltaHF32Off));
            StoreNd<float>(gDh0, l0c_[0], fixDh);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            if (!isDual || splitDual) {
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(deltaReadyFlag);
            }
            IssueMad(l0c_[24576], l0a_[4096], l0b_, mm32x128x32);

            if (isDual) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
                SyncCube<AscendC::HardEvent::M_MTE1>();
                LoadL0B_NoTrans<32, 128>(l0b_, l1Vn1);
                LoadL0A_Trans<32, 128>(l0a_[0], l1Kg1);
                LoadL0A_NoTrans<32, 32>(l0a_[4096], l1Aqk1);
                SyncCube<AscendC::HardEvent::MTE1_M>();
                IssueMad(l0c_[16384], l0a_[0], l0b_, mm64x128x32);
                SyncCube<AscendC::HardEvent::M_FIX>();
                AscendC::GlobalTensor<float> gDh1;
                gDh1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slot1 + kWsDeltaHF32Off));
                StoreNd<float>(gDh1, l0c_[16384], fixDh64);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                IssueMad(l0c_[0], l0a_[2048], l0b_, mm64x128x32);
                SyncCube<AscendC::HardEvent::M_FIX>();
                StoreNd<float>(gDh1[8192], l0c_[0], fixDh64);
                if (prefetchNext && hasPre) {
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                }
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(splitDual ? delta1ReadyFlag : deltaReadyFlag);
                IssueMad(l0c_[28672], l0a_[4096], l0b_, mm32x128x32);
            } else {
                if (prefetchNext && hasPre && !singleDisjoint) {
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                }
                if (!singleDisjoint || !deferAttn) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                }
            }
        }

        // 5. Emit attn[0] & attn[1] direct BF16 GM stores AFTER deltaReadyFlag (or defer past S1+PreFwdH!)
        if (!deferAttn) {
            SyncCube<AscendC::HardEvent::M_FIX>();
            if (__builtin_expect(validM > 0U, true)) {
                AscendC::GlobalTensor<bfloat16_t> gAttn0;
                gAttn0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(attnOutBase) + attnOff0);
                StoreNd<bfloat16_t>(gAttn0, l0c_[24576], fixAttn);
                if (isDual) {
                    AscendC::GlobalTensor<bfloat16_t> gAttn1;
                    gAttn1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(attnOutBase) + attnOff1);
                    StoreNd<bfloat16_t>(gAttn1, l0c_[28672], fixAttn);
                }
            }
        } else {
            SyncCube<AscendC::HardEvent::M_FIX>();
        }
    }

    // SaveKey == 1: Unfused S3 (w, u, wH, qgH -> GM) for full backward cache export
    __aicore__ inline void RunS3_Save(GM_ADDR slot0, GM_ADDR slot1, bool isDual, uint16_t s3ReadyFlag)
    {
        const uint32_t numS = isDual ? 2U : 1U;
        GM_ADDR slots[2] = {slot0, slot1};
        SyncCube<AscendC::HardEvent::MTE1_MTE2>();
        for (uint32_t s = 0; s < numS; ++s) {
            const uint32_t l1Base = s * (84 * kKiB / 2);
            auto l1H = l1_[l1Base + 0 * kKiB / 2];
            auto l1Akk = l1_[l1Base + 32 * kKiB / 2];
            auto l1Kbg = l1_[l1Base + 36 * kKiB / 2];
            auto l1Vb = l1_[l1Base + 44 * kKiB / 2];
            auto l1Qg = l1_[l1Base + 60 * kKiB / 2];
            auto l1W = l1_[l1Base + 68 * kKiB / 2];

            AscendC::GlobalTensor<bfloat16_t> gH, gAkk, gKbg, gVb, gQg, gWOut;
            AscendC::GlobalTensor<float> gUOut, gWhOut, gQgHOut;
            gH.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsHBf16Off));
            gAkk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsAkkBf16Off));
            gKbg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsKbgOff));
            gVb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsVbOff));
            gQg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsQgOff));
            gWOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsWBf16Off));
            gUOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slots[s] + kWsUF32Off));
            gWhOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slots[s] + kWsWhF32Off));
            gQgHOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slots[s] + kWsQgHF32Off));

            CopyGmToL1Nz<32, 32>(l1Akk, gAkk, kChunk);
            CopyGmToL1Nz<32, 128>(l1Kbg, gKbg, kHeadDim);
            CopyGmToL1Nz<32, 128>(l1Vb, gVb, kHeadDim);
            CopyGmToL1Nz<128, 128>(l1H, gH, kHeadDim);
            CopyGmToL1Nz<32, 128>(l1Qg, gQg, kHeadDim);
            SyncCube<AscendC::HardEvent::MTE2_MTE1>();

            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0A_NoTrans<32, 32>(l0a_, l1Akk);
            LoadL0B_NoTrans<32, 128>(l0b_[0], l1Kbg);
            LoadL0B_NoTrans<32, 128>(l0b_[4096], l1Vb);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            SyncCube<AscendC::HardEvent::FIX_M>();
            AscendC::MmadParams mm32{};
            mm32.m = 32;
            mm32.n = 128;
            mm32.k = 32;
            mm32.cmatrixInitVal = true;
            IssueMad(l0c_[16384], l0a_, l0b_[0], mm32);
            IssueMad(l0c_[20480], l0a_, l0b_[4096], mm32);
            SyncCube<AscendC::HardEvent::M_FIX>();
            auto fixNz = AscendC::FixpipeParamsV220(128, 32, 32, 32, false);
            fixNz.quantPre = QuantMode_t::F322BF16;
            StoreNz(l1W, l0c_[16384], fixNz);
            auto fixW = AscendC::FixpipeParamsV220(128, 32, 32, kHeadDim, false);
            fixW.quantPre = QuantMode_t::F322BF16;
            StoreNd<bfloat16_t>(gWOut, l0c_[16384], fixW);
            auto fixF32 = AscendC::FixpipeParamsV220(128, 32, 32, kHeadDim, false);
            fixF32.quantPre = QuantMode_t::NoQuant;
            StoreNd<float>(gUOut, l0c_[20480], fixF32);

            SyncCube<AscendC::HardEvent::FIX_MTE1>();
            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0B_NoTrans<128, 128>(l0b_, l1H);
            LoadL0A_NoTrans<32, 128>(l0a_[0], l1W);
            LoadL0A_NoTrans<32, 128>(l0a_[4096], l1Qg);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            SyncCube<AscendC::HardEvent::FIX_M>();
            AscendC::MmadParams mm128{};
            mm128.m = 32;
            mm128.n = 128;
            mm128.k = 128;
            mm128.cmatrixInitVal = true;
            IssueMad(l0c_[16384], l0a_[0], l0b_, mm128);
            IssueMad(l0c_[24576], l0a_[4096], l0b_, mm128);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNd<float>(gWhOut, l0c_[16384], fixF32);
            StoreNd<float>(gQgHOut, l0c_[24576], fixF32);
        }
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(s3ReadyFlag);
    }

    // SaveKey == 1: Unfused S5 (deltaH, oIntra -> GM)
    __aicore__ inline void RunS5_Save(GM_ADDR slot0, GM_ADDR slot1, bool isDual, uint16_t deltaReadyFlag)
    {
        const uint32_t numS = isDual ? 2U : 1U;
        GM_ADDR slots[2] = {slot0, slot1};
        SyncCube<AscendC::HardEvent::MTE1_MTE2>();
        for (uint32_t s = 0; s < numS; ++s) {
            const uint32_t l1Base = s * (84 * kKiB / 2);
            auto l1Aqk = l1_[l1Base + 34 * kKiB / 2];
            auto l1Kg = l1_[l1Base + 52 * kKiB / 2];
            auto l1Vn = l1_[l1Base + 76 * kKiB / 2];

            AscendC::GlobalTensor<bfloat16_t> gAqk, gKg, gVn;
            AscendC::GlobalTensor<float> gDh, gOi;
            gAqk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsAqkBf16Off));
            gKg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsKgOff));
            gVn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slots[s] + kWsVNewBf16Off));
            gDh.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slots[s] + kWsDeltaHF32Off));
            gOi.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slots[s] + kWsOIntraF32Off));

            CopyGmToL1Nz<32, 128>(l1Vn, gVn, kHeadDim);
            CopyGmToL1Nz<32, 128>(l1Kg, gKg, kHeadDim);
            CopyGmToL1Nz<32, 32>(l1Aqk, gAqk, kChunk);
            SyncCube<AscendC::HardEvent::MTE2_MTE1>();

            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0B_NoTrans<32, 128>(l0b_, l1Vn);
            LoadL0A_Trans<32, 128>(l0a_[0], l1Kg);
            LoadL0A_NoTrans<32, 32>(l0a_[4096], l1Aqk);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            SyncCube<AscendC::HardEvent::FIX_M>();
            AscendC::MmadParams mmDh{};
            mmDh.m = 128;
            mmDh.n = 128;
            mmDh.k = 32;
            mmDh.cmatrixInitVal = true;
            IssueMad(l0c_[0], l0a_[0], l0b_, mmDh);
            AscendC::MmadParams mmOi{};
            mmOi.m = 32;
            mmOi.n = 128;
            mmOi.k = 32;
            mmOi.cmatrixInitVal = true;
            IssueMad(l0c_[24576], l0a_[4096], l0b_, mmOi);
            SyncCube<AscendC::HardEvent::M_FIX>();
            auto fixDh = AscendC::FixpipeParamsV220(128, 128, 128, kHeadDim, false);
            fixDh.quantPre = QuantMode_t::NoQuant;
            StoreNd<float>(gDh, l0c_[0], fixDh);
            auto fixOi = AscendC::FixpipeParamsV220(128, 32, 32, kHeadDim, false);
            fixOi.quantPre = QuantMode_t::NoQuant;
            StoreNd<float>(gOi, l0c_[24576], fixOi);
        }
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(deltaReadyFlag);
    }

private:
    AscendC::TBuf<AscendC::TPosition::A1> l1Buf_;
    AscendC::TBuf<AscendC::TPosition::A2> l0aBuf_;
    AscendC::TBuf<AscendC::TPosition::B2> l0bBuf_;
    AscendC::TBuf<AscendC::TPosition::CO1> l0cBuf_;
    AscendC::LocalTensor<bfloat16_t> l1_, l0a_, l0b_;
    AscendC::LocalTensor<float> l0c_;
    bool eyeLoaded_ = false;
    uint32_t preInvMask_ = 0U;
};

} // namespace FlashKdaFwdArch22
#endif
