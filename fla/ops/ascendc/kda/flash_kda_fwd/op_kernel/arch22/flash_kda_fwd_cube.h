/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * AIC (Cube) stages for FlashKdaFwd (Atlas A2/A3, DAV_2201):
 *   S1: Intra-chunk lower-triangular Aqk & Akk_raw (4 diag 16x16 + 3 off-diag 16x{16,32,48})
 *   S3: L1-resident batched 4-block Neumann 16x16 + Block-Schur 64x64 + WY + Inter-chunk
 *   S5: State delta (kg^T @ v_new) + intra-chunk output (Aqk @ v_new)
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

// DAV_2201 only. All call sites use one batch, BF16 inputs and FP32
// accumulation. NZ stores convert to BF16 in L1. ND stores use contiguous
// GM rows, no activation and the destination type's conversion mode.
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

__aicore__ inline uint32_t Nz64Off(uint32_t row0, uint32_t col0)
{
    return ((col0 / 16U) * 64U + row0) * 16U;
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

template <uint32_t Rows>
__aicore__ inline void CopyGmSplitDToL1Nz(AscendC::LocalTensor<bfloat16_t> dstL1,
                                          AscendC::GlobalTensor<bfloat16_t> srcGmBase, uint32_t rowOffset,
                                          uint32_t totalRows)
{
    CopyGmToL1Nz<Rows, 64>(dstL1[0], srcGmBase[rowOffset * 64U], 64);
    CopyGmToL1Nz<Rows, 64>(dstL1[Rows * 64U], srcGmBase[(totalRows + rowOffset) * 64U], 64);
}

class FlashKdaFwdCube {
public:
    __aicore__ inline void Init(AscendC::TPipe &pipe)
    {
        // L1: 320 KiB total (out of 512 KiB)
        //   [0, 32) KiB    : l1H        [128, 128] BF16 NZ
        //   [32, 48) KiB   : l1A0       (16 KiB: qg / kg / S1-q)
        //   [48, 64) KiB   : l1A1       (16 KiB: aqk / S1-k)
        //   [64, 80) KiB   : l1B0       (16 KiB: kBg / vNew / S1-kOff)
        //   [80, 96) KiB   : l1B1       (16 KiB: vB)
        //   [128, 136) KiB : l1AkkStage [64, 64] BF16 NZ
        //   [136, 144) KiB : l1AkkFull  [64, 64] BF16 NZ
        //   [144, 160) KiB : l1W        [64, 128] BF16 NZ
        //   [160, 176) KiB : l1Scratch  (16 KiB: 32 x 512B batched Neumann / Schur tmp)
        //   [176, 177) KiB : l1Eye      [16, 16] BF16 NZ (loaded once per core)
        // One ND matrix per copy for both contiguous and split-D loads.
        set_nd_para(1ULL);
        // Stream 1 H, qg and W occupy [256,288), [288,304), [304,320) KiB.
        // H and qg remain disjoint from S1 until the second qgH completes.
        pipe.InitBuffer(l1Buf_, 320 * kKiB);
        pipe.InitBuffer(l0aBuf_, 32 * kKiB);
        pipe.InitBuffer(l0bBuf_, 32 * kKiB);
        pipe.InitBuffer(l0cBuf_, 64 * kKiB);

        l1_ = l1Buf_.Get<bfloat16_t>();
        l0a_ = l0aBuf_.Get<bfloat16_t>();
        l0b_ = l0bBuf_.Get<bfloat16_t>();
        l0c_ = l0cBuf_.Get<float>();
        eyeLoaded_ = false;
    }

    // S1: Intra-chunk lower-triangular Aqk & Akk_raw (FP32)
    // V17: Coalesced 64/48-row L1 loads + diag/off-diag MTE2 overlap + ZERO FIX_M stalls via disjoint L0C
    __aicore__ inline void RunS1_IntraScores(GM_ADDR slotBase)
    {
        AscendC::GlobalTensor<bfloat16_t> qDiag, kDiagL, kDiagR, qTop, kTop, kOff;
        AscendC::GlobalTensor<float> aqkOut, akkOut;
        qDiag.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQDiagOff));
        kDiagL.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKDiagLOff));
        kDiagR.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKDiagROff));
        qTop.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQTopOff));
        kTop.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKTopOff));
        kOff.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKOffOff));
        aqkOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase + kWsAqkF32Off));
        akkOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase + kWsAkkRawF32Off));

        // Disjoint L1 regions: diag [32..80) KiB (48 KiB), off-diag [180..228) KiB (48 KiB)
        auto l1QDiag = l1_[32 * kKiB / 2];   // [64, 128] = 16 KiB
        auto l1KDiagL = l1_[48 * kKiB / 2];  // [64, 128] = 16 KiB
        auto l1KDiagR = l1_[64 * kKiB / 2];  // [64, 128] = 16 KiB
        auto l1QTop = l1_[180 * kKiB / 2];   // [48, 128] = 12 KiB
        auto l1KTop = l1_[192 * kKiB / 2];   // [48, 128] = 12 KiB
        auto l1KOff16 = l1_[204 * kKiB / 2]; // [16, 128] =  4 KiB
        auto l1KOff32 = l1_[208 * kKiB / 2]; // [32, 128] =  8 KiB
        auto l1KOff48 = l1_[216 * kKiB / 2]; // [48, 128] = 12 KiB

        static constexpr uint32_t kDiagPackedOff[4] = {0U * 256U, 2U * 256U, 5U * 256U, 9U * 256U};
        SyncCube<AscendC::HardEvent::MTE1_MTE2>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        SyncCube<AscendC::HardEvent::FIX_M>();

        // Load the four diagonal tiles in six Nd2Nz transfers.
        CopyGmSplitDToL1Nz<64>(l1KDiagR, kDiagR, 0U, kChunk);
        CopyGmSplitDToL1Nz<64>(l1QDiag, qDiag, 0U, kChunk);
        CopyGmSplitDToL1Nz<64>(l1KDiagL, kDiagL, 0U, kChunk);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID6);

        // Batch 2: Prefetch ALL 3 off-diag strips IN PARALLEL with diag MTE1+M+FIX
        CopyGmSplitDToL1Nz<48>(l1QTop, qTop, 16U, kChunk);
        CopyGmSplitDToL1Nz<48>(l1KTop, kTop, 16U, kChunk);
        CopyGmSplitDToL1Nz<16>(l1KOff16, kOff, 0U, 96U);
        CopyGmSplitDToL1Nz<32>(l1KOff32, kOff, 16U, 96U);
        CopyGmSplitDToL1Nz<48>(l1KOff48, kOff, 48U, 96U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID6);
        AscendC::MmadParams mmDiag{};
        mmDiag.m = 16;
        mmDiag.n = 16;
        mmDiag.k = 128;
        mmDiag.cmatrixInitVal = true;
        auto fixDiag = AscendC::FixpipeParamsV220(16, 16, 16, 16, false);
        fixDiag.quantPre = QuantMode_t::NoQuant;

        // 4 diagonal blocks -> disjoint L0C [0..2048 floats), ZERO FIX_M stalls
        for (uint32_t b = 0; b < 4U; ++b) {
            const uint32_t dstOff = kDiagPackedOff[b];
            const uint32_t cBase = b * 512U;
            LoadL0B_Trans<16, 128, 64>(l0b_, l1KDiagR[b * 256U]);
            LoadL0A_NoTrans<16, 128, 64>(l0a_[0], l1QDiag[b * 256U]);
            LoadL0A_NoTrans<16, 128, 64>(l0a_[2048], l1KDiagL[b * 256U]);
            SyncCube<AscendC::HardEvent::MTE1_M>();
            IssueMad(l0c_[cBase], l0a_[0], l0b_, mmDiag);
            IssueMad(l0c_[cBase + 256U], l0a_[2048], l0b_, mmDiag);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNd<float>(aqkOut[dstOff], l0c_[cBase], fixDiag);
            StoreNd<float>(akkOut[dstOff], l0c_[cBase + 256U], fixDiag);
            SyncCube<AscendC::HardEvent::M_MTE1>();
        }

        // Use the prefetched strips in a disjoint L0C region [2048, 5120).
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
        RunOffDiagStripL1<16>(aqkOut[1U * 256U], akkOut[1U * 256U], l1QTop[0U * 256U], l1KTop[0U * 256U], l1KOff16,
                              2048U);
        RunOffDiagStripL1<32>(aqkOut[3U * 256U], akkOut[3U * 256U], l1QTop[1U * 256U], l1KTop[1U * 256U], l1KOff32,
                              2560U);
        RunOffDiagStripL1<48>(aqkOut[6U * 256U], akkOut[6U * 256U], l1QTop[2U * 256U], l1KTop[2U * 256U], l1KOff48,
                              3584U);
    }

    // Pass 1 S3_WY: H-independent Neumann 16x16 + Block-Schur 64x64 + w = Akk@k_bg + u = Akk@v_b
    template <uint32_t SaveKey>
    __aicore__ inline void RunS3_WyOnly(GM_ADDR slotBase, GM_ADDR eyeBase)
    {
        AscendC::GlobalTensor<bfloat16_t> akkStage, akkFull, kBg, vB, wOut;
        AscendC::GlobalTensor<float> uOut;
        akkStage.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAkkStageBf16Off));
        akkFull.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAkkBf16Off));
        kBg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKbgOff));
        vB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsVbOff));
        wOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsWBf16Off));
        uOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase + kWsUF32Off));

        auto l1Kbg = l1_[64 * kKiB / 2];
        auto l1Vb = l1_[80 * kKiB / 2];
        auto l1AkkStage = l1_[128 * kKiB / 2];
        auto l1AkkFull = l1_[136 * kKiB / 2];
        auto l1Scratch = l1_[160 * kKiB / 2];
        auto l1Eye = l1_[176 * kKiB / 2];

        SyncCube<AscendC::HardEvent::MTE1_MTE2>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        if (!eyeLoaded_) {
            AscendC::GlobalTensor<bfloat16_t> eye16Gm;
            eye16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(eyeBase + kWsEye16Off));
            CopyGmToL1Nz<16, 16>(l1Eye, eye16Gm, 16);
            eyeLoaded_ = true;
        }
        // Load akkStage[64,64] FIRST so Neumann can start immediately, then prefetch kBg & vB
        CopyGmToL1Nz<64, 64>(l1AkkStage, akkStage, kChunk);
        CopyGmToL1Nz<64, 64>(l1AkkFull, akkStage, kChunk);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID6);
        CopyGmSplitDToL1Nz<64>(l1Kbg, kBg, 0U, kChunk);
        CopyGmSplitDToL1Nz<64>(l1Vb, vB, 0U, kChunk);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);

        // Wait ONLY for akkStage (EVENT_ID6) to start Neumann
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID6);

        // --- 1a. Batched 4-Block Exact 16x16 Diagonal Inversion in L1 (Neumann Doubling) ---
        //     l1Scratch layout (32 x 512B = 16 KiB):
        //       [0..3]: tImL, [4..7]: tL2, [8..11]: tP2, [12..15]: tL4,
        //       [16..19]: tP4, [20..23]: tP8, [24..27]: tT1, [28..31]: tT2
        AscendC::MmadParams mm16{};
        mm16.m = 16;
        mm16.n = 16;
        mm16.k = 16;
        auto fix16L1 = AscendC::FixpipeParamsV220(16, 16, 16, 16, false);
        fix16L1.quantPre = QuantMode_t::F322BF16;
        auto fix16Full = AscendC::FixpipeParamsV220(16, 16, 16, 64, false);
        fix16Full.quantPre = QuantMode_t::F322BF16;

        // Step 1: tImL[b] = I + M[b], keep l1Eye in l0a_[0] & l0b_[0], M[b] in l0b_[(1+b)*256] & l0a_[(1+b)*256]
        LoadL0A_NoTrans<16, 16, 16>(l0a_[0], l1Eye);
        LoadL0B_NoTrans<16, 16, 16>(l0b_[0], l1Eye);
        for (uint32_t b = 0; b < 4U; ++b) {
            auto mBlk = l1AkkStage[Nz64Off(b * 16U, b * 16U)];
            LoadL0A_NoTrans<16, 16, 64>(l0a_[(1U + b) * 256U], mBlk);
            LoadL0B_NoTrans<16, 16, 64>(l0b_[(1U + b) * 256U], mBlk);
        }
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        mm16.cmatrixInitVal = true;
        for (uint32_t b = 0; b < 4U; ++b) {
            IssueMad(l0c_[b * 256U], l0a_[0], l0b_[0], mm16);
        }
        AscendC::PipeBarrier<PIPE_M>();
        mm16.cmatrixInitVal = false;
        for (uint32_t b = 0; b < 4U; ++b) {
            IssueMad(l0c_[b * 256U], l0a_[0], l0b_[(1U + b) * 256U], mm16);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t b = 0; b < 4U; ++b) {
            StoreNz(l1Scratch[(0U + b) * 256U], l0c_[b * 256U], fix16L1);
        }

        // Step 2: tL2[b] = M[b]^2, tP2[b] = I + M[b]^2 (M[b] is in l0a_ and l0b_)
        SyncCube<AscendC::HardEvent::FIX_M>();
        mm16.cmatrixInitVal = true;
        for (uint32_t b = 0; b < 4U; ++b) {
            IssueMad(l0c_[b * 256U], l0a_[(1U + b) * 256U], l0b_[(1U + b) * 256U], mm16);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t b = 0; b < 4U; ++b) {
            StoreNz(l1Scratch[(4U + b) * 256U], l0c_[b * 256U], fix16L1);
        }
        SyncCube<AscendC::HardEvent::FIX_M>();
        mm16.cmatrixInitVal = false;
        for (uint32_t b = 0; b < 4U; ++b) {
            IssueMad(l0c_[b * 256U], l0a_[0], l0b_[0], mm16);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t b = 0; b < 4U; ++b) {
            StoreNz(l1Scratch[(8U + b) * 256U], l0c_[b * 256U], fix16L1);
        }

        // Step 3: tL4[b] = tL2[b]^2, tP4[b] = I + tL2[b]^2
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        for (uint32_t b = 0; b < 4U; ++b) {
            LoadL0A_NoTrans<16, 16, 16>(l0a_[(1U + b) * 256U], l1Scratch[(4U + b) * 256U]);
            LoadL0B_NoTrans<16, 16, 16>(l0b_[(1U + b) * 256U], l1Scratch[(4U + b) * 256U]);
        }
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        mm16.cmatrixInitVal = true;
        for (uint32_t b = 0; b < 4U; ++b) {
            IssueMad(l0c_[b * 256U], l0a_[(1U + b) * 256U], l0b_[(1U + b) * 256U], mm16);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t b = 0; b < 4U; ++b) {
            StoreNz(l1Scratch[(12U + b) * 256U], l0c_[b * 256U], fix16L1);
        }
        SyncCube<AscendC::HardEvent::FIX_M>();
        mm16.cmatrixInitVal = false;
        for (uint32_t b = 0; b < 4U; ++b) {
            IssueMad(l0c_[b * 256U], l0a_[0], l0b_[0], mm16);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t b = 0; b < 4U; ++b) {
            StoreNz(l1Scratch[(16U + b) * 256U], l0c_[b * 256U], fix16L1);
        }

        // Step 4: tP8[b] = I + tL4[b]^2
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        for (uint32_t b = 0; b < 4U; ++b) {
            LoadL0A_NoTrans<16, 16, 16>(l0a_[(1U + b) * 256U], l1Scratch[(12U + b) * 256U]);
            LoadL0B_NoTrans<16, 16, 16>(l0b_[(1U + b) * 256U], l1Scratch[(12U + b) * 256U]);
        }
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        mm16.cmatrixInitVal = true;
        for (uint32_t b = 0; b < 4U; ++b) {
            IssueMad(l0c_[b * 256U], l0a_[0], l0b_[0], mm16);
        }
        AscendC::PipeBarrier<PIPE_M>();
        mm16.cmatrixInitVal = false;
        for (uint32_t b = 0; b < 4U; ++b) {
            IssueMad(l0c_[b * 256U], l0a_[(1U + b) * 256U], l0b_[(1U + b) * 256U], mm16);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t b = 0; b < 4U; ++b) {
            StoreNz(l1Scratch[(20U + b) * 256U], l0c_[b * 256U], fix16L1);
        }

        // Step 5: ALL 8 products in ONE batch: tT1[0..3] = tImL @ tP2, tT2[0..3] = tP4 @ tP8
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        for (uint32_t b = 0; b < 4U; ++b) {
            LoadL0A_NoTrans<16, 16, 16>(l0a_[b * 256U], l1Scratch[(0U + b) * 256U]);
            LoadL0B_NoTrans<16, 16, 16>(l0b_[b * 256U], l1Scratch[(8U + b) * 256U]);
            LoadL0A_NoTrans<16, 16, 16>(l0a_[(4U + b) * 256U], l1Scratch[(16U + b) * 256U]);
            LoadL0B_NoTrans<16, 16, 16>(l0b_[(4U + b) * 256U], l1Scratch[(20U + b) * 256U]);
        }
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        mm16.cmatrixInitVal = true;
        for (uint32_t i = 0; i < 8U; ++i) {
            IssueMad(l0c_[i * 256U], l0a_[i * 256U], l0b_[i * 256U], mm16);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t b = 0; b < 4U; ++b) {
            StoreNz(l1Scratch[(24U + b) * 256U], l0c_[b * 256U], fix16L1);
            StoreNz(l1Scratch[(28U + b) * 256U], l0c_[(4U + b) * 256U], fix16L1);
        }

        // Step 6: A_diag[b] = tT1[b] @ tT2[b] -> directly into l1AkkFull[b, b]
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        for (uint32_t b = 0; b < 4U; ++b) {
            LoadL0A_NoTrans<16, 16, 16>(l0a_[b * 256U], l1Scratch[(24U + b) * 256U]);
            LoadL0B_NoTrans<16, 16, 16>(l0b_[b * 256U], l1Scratch[(28U + b) * 256U]);
        }
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        for (uint32_t b = 0; b < 4U; ++b) {
            IssueMad(l0c_[b * 256U], l0a_[b * 256U], l0b_[b * 256U], mm16);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        for (uint32_t b = 0; b < 4U; ++b) {
            StoreNz(l1AkkFull[Nz64Off(b * 16U, b * 16U)], l0c_[b * 256U], fix16Full);
        }
        if constexpr (SaveKey == 1) {
            // Four L0C tiles form one [64,16] NZ column. Save the diagonal
            // contiguously. S4 scatters it into the public row-major matrix.
            auto fixDiag = AscendC::FixpipeParamsV220(16, 64, 64, 16, false);
            fixDiag.quantPre = QuantMode_t::F322BF16;
            StoreNd<bfloat16_t>(akkFull, l0c_, fixDiag);
        }

        // --- 1b. Batched 2-Level Block-Schur 64x64 Inversion in L1 ---
        // Batch A11 @ (-L10) and A33 @ (-L32) together
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0A_NoTrans<16, 16, 64>(l0a_[0], l1AkkFull[Nz64Off(16, 16)]);
        LoadL0B_NoTrans<16, 16, 64>(l0b_[0], l1AkkStage[Nz64Off(16, 0)]);
        LoadL0A_NoTrans<16, 16, 64>(l0a_[256], l1AkkFull[Nz64Off(48, 48)]);
        LoadL0B_NoTrans<16, 16, 64>(l0b_[256], l1AkkStage[Nz64Off(48, 32)]);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        IssueMad(l0c_[0], l0a_[0], l0b_[0], mm16);
        IssueMad(l0c_[256], l0a_[256], l0b_[256], mm16);
        SyncCube<AscendC::HardEvent::M_FIX>();
        StoreNz(l1Scratch[0], l0c_[0], fix16L1);
        StoreNz(l1Scratch[256], l0c_[256], fix16L1);

        // Batch A10 = tmp0 @ A00 and A32 = tmp1 @ A22 together
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0A_NoTrans<16, 16, 16>(l0a_[0], l1Scratch[0]);
        LoadL0B_NoTrans<16, 16, 64>(l0b_[0], l1AkkFull[Nz64Off(0, 0)]);
        LoadL0A_NoTrans<16, 16, 16>(l0a_[256], l1Scratch[256]);
        LoadL0B_NoTrans<16, 16, 64>(l0b_[256], l1AkkFull[Nz64Off(32, 32)]);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        IssueMad(l0c_[0], l0a_[0], l0b_[0], mm16);
        IssueMad(l0c_[256], l0a_[256], l0b_[256], mm16);
        SyncCube<AscendC::HardEvent::M_FIX>();
        StoreNz(l1AkkFull[Nz64Off(16, 0)], l0c_[0], fix16Full);
        StoreNz(l1AkkFull[Nz64Off(48, 32)], l0c_[256], fix16Full);
        if constexpr (SaveKey == 1) {
            auto fixPair = AscendC::FixpipeParamsV220(16, 32, 32, 16, false);
            fixPair.quantPre = QuantMode_t::F322BF16;
            StoreNd<bfloat16_t>(akkFull[1024], l0c_, fixPair);
        }

        // A_bot_top[32, 32] = A_bot[32, 32] @ (-L_bot_top[32, 32]) @ A_top[32, 32]
        AscendC::MmadParams mm32{};
        mm32.m = 32;
        mm32.n = 32;
        mm32.k = 32;
        mm32.cmatrixInitVal = true;
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0A_NoTrans<32, 32, 64>(l0a_, l1AkkFull[Nz64Off(32, 32)]);
        LoadL0B_NoTrans<32, 32, 64>(l0b_, l1AkkStage[Nz64Off(32, 0)]);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        IssueMad(l0c_, l0a_, l0b_, mm32);
        SyncCube<AscendC::HardEvent::M_FIX>();
        auto fix32Tmp = AscendC::FixpipeParamsV220(32, 32, 32, 32, false);
        fix32Tmp.quantPre = QuantMode_t::F322BF16;
        StoreNz(l1Scratch, l0c_, fix32Tmp);

        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0A_NoTrans<32, 32, 32>(l0a_, l1Scratch);
        LoadL0B_NoTrans<32, 32, 64>(l0b_, l1AkkFull[Nz64Off(0, 0)]);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        IssueMad(l0c_, l0a_, l0b_, mm32);
        SyncCube<AscendC::HardEvent::M_FIX>();
        auto fix32Full = AscendC::FixpipeParamsV220(32, 32, 32, 64, false);
        fix32Full.quantPre = QuantMode_t::F322BF16;
        StoreNz(l1AkkFull[Nz64Off(32, 0)], l0c_, fix32Full);
        if constexpr (SaveKey == 1) {
            auto fixNd = AscendC::FixpipeParamsV220(32, 32, 32, 32, false);
            fixNd.quantPre = QuantMode_t::F322BF16;
            StoreNd<bfloat16_t>(akkFull[1536], l0c_, fixNd);
        }

        // --- 2. WY construction: w = Akk @ k_bg (BF16 to GM), u = Akk @ v_b (FP32 to GM) ---
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
        SyncCube<AscendC::HardEvent::FIX_MTE1>();
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0A_NoTrans<64, 64>(l0a_, l1AkkFull);
        LoadL0B_NoTrans<64, 128>(l0b_, l1Kbg);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        AscendC::MmadParams mm64{};
        mm64.m = 64;
        mm64.n = 128;
        mm64.k = 64;
        mm64.cmatrixInitVal = true;
        IssueMad(l0c_, l0a_, l0b_, mm64);
        SyncCube<AscendC::HardEvent::M_FIX>();
        auto fixW = AscendC::FixpipeParamsV220(128, 64, 64, kHeadDim, false);
        fixW.quantPre = QuantMode_t::F322BF16;
        StoreNd<bfloat16_t>(wOut, l0c_, fixW);

        // Reuse l0a_ (Akk) for u = Akk @ v_b (FP32) into l0c_[8192] while Fixpipe stores w.
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0B_NoTrans<64, 128>(l0b_, l1Vb);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        IssueMad(l0c_[8192], l0a_, l0b_, mm64);
        SyncCube<AscendC::HardEvent::M_FIX>();
        auto fixU = AscendC::FixpipeParamsV220(128, 64, 64, kHeadDim, false);
        fixU.quantPre = QuantMode_t::NoQuant;
        StoreNd<float>(uOut, l0c_[8192], fixU);
    }

    // Publish both wH products before consuming the staged qg inputs.
    // The FIX stream orders the qgH stores before the later S5Ready signal.
    __aicore__ inline void RunS3_WhOnly(GM_ADDR slotBase, GM_ADDR hSlotBase, uint32_t s, uint16_t s3ReadyFlag)
    {
        AscendC::GlobalTensor<bfloat16_t> wIn, qgIn, hBf16;
        AscendC::GlobalTensor<float> wHOut;
        wIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsWBf16Off));
        qgIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQgOff));
        hBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(hSlotBase + kWsHBf16Off));
        wHOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase + kWsWhF32Off));

        auto l1H = l1_[s * 256U * kKiB / 2];
        auto l1Qg = l1_[(32U + s * 256U) * kKiB / 2];
        auto l1W = l1_[(144U + s * 160U) * kKiB / 2];
        if (s == 0U) {
            SyncCube<AscendC::HardEvent::MTE1_MTE2>();
        }
        CopyGmToL1Nz<128, 128>(l1H, hBf16, kHeadDim);
        if (s == 0U) {
            // All WY stores (both streams) precede this fence on FIX.
            SyncCube<AscendC::HardEvent::FIX_MTE2>();
        }
        CopyGmToL1Nz<64, 128>(l1W, wIn, kHeadDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID6);
        CopyGmSplitDToL1Nz<64>(l1Qg, qgIn, 0U, kChunk);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID6);
        if (s == 0U) {
            SyncCube<AscendC::HardEvent::FIX_M>();
        }
        Gemm64x128x128_FromL1H_NoFixWait(wHOut, l1W, l1H, s * 8192U);
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(s3ReadyFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
    }

    __aicore__ inline void RunS3_QgHOnly(GM_ADDR slotBase, uint32_t s, bool isDual)
    {
        AscendC::GlobalTensor<float> qgHOut;
        qgHOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase + kWsQgHF32Off));
        auto l1H = l1_[s * 256U * kKiB / 2];
        auto l1Qg = l1_[(32U + s * 256U) * kKiB / 2];
        // In dual mode both L0C halves were used by wH, and S1 may intervene.
        if (isDual) {
            SyncCube<AscendC::HardEvent::FIX_M>();
        }
        Gemm64x128x128_FromL1H_NoFixWait(qgHOut, l1Qg, l1H, 8192U);
    }

    // S5: State delta (kg^T @ v_new) + Intra-chunk output (Aqk @ v_new)
    __aicore__ inline void RunS5_DeltaHIntraOut(GM_ADDR slotBase)
    {
        AscendC::GlobalTensor<bfloat16_t> kg, aqkBf16, vNew;
        AscendC::GlobalTensor<float> deltaHOut, oIntraOut;
        kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKgOff));
        aqkBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAqkBf16Off));
        vNew.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsVNewBf16Off));
        deltaHOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase + kWsDeltaHF32Off));
        oIntraOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase + kWsOIntraF32Off));

        // Load vNew & kg FIRST so deltaH starts immediately while l1Aqk loads in parallel
        SyncCube<AscendC::HardEvent::MTE1_MTE2>();
        auto l1Kg = l1_[32 * kKiB / 2];  // 16 KiB
        auto l1Aqk = l1_[48 * kKiB / 2]; //  8 KiB
        auto l1Vn = l1_[64 * kKiB / 2];  // 16 KiB
        CopyGmToL1Nz<64, 128>(l1Vn, vNew, kHeadDim);
        CopyGmSplitDToL1Nz<64>(l1Kg, kg, 0U, kChunk);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID6);
        CopyGmToL1Nz<64, 64>(l1Aqk, aqkBf16, kChunk);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID6);
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0B_NoTrans<64, 128>(l0b_, l1Vn);
        LoadL0A_Trans<64, 128>(l0a_, l1Kg);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        AscendC::MmadParams mmDh{};
        mmDh.m = 128;
        mmDh.n = 128;
        mmDh.k = 64;
        mmDh.cmatrixInitVal = true;
        IssueMad(l0c_, l0a_, l0b_, mmDh);
        SyncCube<AscendC::HardEvent::M_FIX>();
        auto fixDh = AscendC::FixpipeParamsV220(128, 128, 128, kHeadDim, false);
        fixDh.quantPre = QuantMode_t::NoQuant;
        StoreNd<float>(deltaHOut, l0c_, fixDh);

        // Reuse l0b_ (v_new) for o_intra = Aqk[64,64] @ v_new[64,128]
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0A_NoTrans<64, 64>(l0a_, l1Aqk);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        SyncCube<AscendC::HardEvent::FIX_M>();
        AscendC::MmadParams mmOut{};
        mmOut.m = 64;
        mmOut.n = 128;
        mmOut.k = 64;
        mmOut.cmatrixInitVal = true;
        IssueMad(l0c_, l0a_, l0b_, mmOut);
        SyncCube<AscendC::HardEvent::M_FIX>();
        auto fixOut = AscendC::FixpipeParamsV220(128, 64, 64, kHeadDim, false);
        fixOut.quantPre = QuantMode_t::NoQuant;
        StoreNd<float>(oIntraOut, l0c_, fixOut);
    }

private:
    template <uint32_t N>
    __aicore__ inline void RunOffDiagStripL1(AscendC::GlobalTensor<float> aqkDst, AscendC::GlobalTensor<float> akkDst,
                                             AscendC::LocalTensor<bfloat16_t> l1QRow,
                                             AscendC::LocalTensor<bfloat16_t> l1KRow,
                                             AscendC::LocalTensor<bfloat16_t> l1KOffBlk, uint32_t l0cBase)
    {
        LoadL0B_Trans<N, 128>(l0b_, l1KOffBlk);
        LoadL0A_NoTrans<16, 128, 48>(l0a_[0], l1QRow);
        LoadL0A_NoTrans<16, 128, 48>(l0a_[2048], l1KRow);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        AscendC::MmadParams mm{};
        mm.m = 16;
        mm.n = N;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        IssueMad(l0c_[l0cBase], l0a_[0], l0b_, mm);
        IssueMad(l0c_[l0cBase + 16U * N], l0a_[2048], l0b_, mm);
        SyncCube<AscendC::HardEvent::M_FIX>();
        auto fix = AscendC::FixpipeParamsV220(N, 16, 16, N, false);
        fix.quantPre = QuantMode_t::NoQuant;
        StoreNd<float>(aqkDst, l0c_[l0cBase], fix);
        StoreNd<float>(akkDst, l0c_[l0cBase + 16U * N], fix);
        SyncCube<AscendC::HardEvent::M_MTE1>();
    }

    // C[64, 128] = A_L1[64, 128] @ H_L1[128, 128] into l0c_[l0cOff] (caller manages FIX_M)
    __aicore__ inline void Gemm64x128x128_FromL1H_NoFixWait(AscendC::GlobalTensor<float> dstGm,
                                                            AscendC::LocalTensor<bfloat16_t> l1A,
                                                            AscendC::LocalTensor<bfloat16_t> l1H, uint32_t l0cOff)
    {
        for (uint32_t kPart = 0; kPart < 2U; ++kPart) {
            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0A_NoTrans<64, 64>(l0a_, l1A[kPart * 4U * 64U * 16U]);
            AscendC::LoadData2DParams p{};
            p.repeatTimes = 128 / 16;
            p.srcStride = 128 / 16;
            p.dstGap = 0;
            p.ifTranspose = true;
            for (uint32_t kr = 0; kr < 4U; ++kr) {
                AscendC::LoadData(l0b_[kr * 128U * 16U], l1H[(kPart * 4U + kr) * 256U], p);
            }
            SyncCube<AscendC::HardEvent::MTE1_M>();
            AscendC::MmadParams mm{};
            mm.m = 64;
            mm.n = 128;
            mm.k = 64;
            mm.cmatrixInitVal = (kPart == 0U);
            IssueMad(l0c_[l0cOff], l0a_, l0b_, mm);
        }
        SyncCube<AscendC::HardEvent::M_FIX>();
        auto fix = AscendC::FixpipeParamsV220(128, 64, 64, kHeadDim, false);
        fix.quantPre = QuantMode_t::NoQuant;
        StoreNd<float>(dstGm, l0c_[l0cOff], fix);
    }

    AscendC::TBuf<AscendC::TPosition::A1> l1Buf_;
    AscendC::TBuf<AscendC::TPosition::A2> l0aBuf_;
    AscendC::TBuf<AscendC::TPosition::B2> l0bBuf_;
    AscendC::TBuf<AscendC::TPosition::CO1> l0cBuf_;
    AscendC::LocalTensor<bfloat16_t> l1_, l0a_, l0b_;
    AscendC::LocalTensor<float> l0c_;
    bool eyeLoaded_ = false;
};

} // namespace FlashKdaFwdArch22
#endif
