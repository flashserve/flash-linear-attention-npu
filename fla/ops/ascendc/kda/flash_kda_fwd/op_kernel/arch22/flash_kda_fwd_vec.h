/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * AIV (Vector) stages for FlashKdaFwd (Atlas A2/A3, DAV_2201):
 *   S0-Norm : 2D strided Q/K load + optional FP32 L2Norm (amortized across GQA group)
 *   S0a     : Gate activation (safe_gate / softplus / precomputed) + 64-row Cumsum
 *             + 2-Exp Block-16 safe factorization (q/k_diag, q/k_top, k_off)
 *             + beta activation and shared FP32 gate factors for qg and k_bg
 *   S0b     : export the retained kg product and compute v_b from prefetched V
 *   S2      : Causal mask, scale (Aqk) and signed triangular factors for Cube S3
 *   S4      : v_new = u - wH
 *   S6      : FP32 UB-resident State update H = exp(g_last)*H + delta_H, H_bf16 and attn_out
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

// DAV_2201 block DMA. Length and both gaps are in units of 32 bytes.
// Call sites provide the same MTE2/V and V/MTE3 ordering as the tensor path.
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

// Prefer full tiles and aligned DMA when laying out the inlined vector
// stages. Tail rows, unusual strides and alternate input types remain valid.
// Load [rows, cols] elements into contiguous UB. Row size is 32B aligned.
template <typename T>
__aicore__ inline void StridedLoad2D(AscendC::LocalTensor<T> dstUb, __gm__ T *srcBase, uint32_t rows, uint32_t cols,
                                     uint64_t rowStrideElems)
{
    if (__builtin_expect(rows == 0, false)) {
        return;
    }
    const uint32_t rowBytes = cols * sizeof(T);
    const uint64_t gapBytes = (rowStrideElems - cols) * sizeof(T);
    // Callers transfer at most 64 rows of 128 elements, in whole 32 B blocks.
    const uint16_t blocks = static_cast<uint16_t>(rowBytes / 32U);
    if (gapBytes == 0) {
        CopyGmToUb32B(dstUb, srcBase, 1, static_cast<uint16_t>(blocks * rows));
    } else if (__builtin_expect((gapBytes & 31ULL) == 0 && (gapBytes >> 5) <= 65535ULL, true)) {
        const uint16_t gap = static_cast<uint16_t>(gapBytes >> 5);
        CopyGmToUb32B(dstUb, srcBase, static_cast<uint16_t>(rows), blocks, gap, 0);
    } else {
        // Preserve the full 64-bit row pitch for gapped views.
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
    // Callers transfer at most 64 rows of 128 elements, in whole 32 B blocks.
    const uint16_t blocks = static_cast<uint16_t>(rowBytes / 32U);
    if (gapBytes == 0) {
        CopyUbToGm32B(dstBase, srcUb, 1, static_cast<uint16_t>(blocks * rows));
    } else if (__builtin_expect((gapBytes & 31ULL) == 0 && (gapBytes >> 5) <= 65535ULL, true)) {
        const uint16_t gap = static_cast<uint16_t>(gapBytes >> 5);
        CopyUbToGm32B(dstBase, srcUb, static_cast<uint16_t>(rows), blocks, 0, gap);
    } else {
        // Preserve the full 64-bit row pitch for gapped views.
        for (uint32_t r = 0; r < rows; ++r) {
            CopyUbToGm32B(dstBase + r * rowStrideElems, srcUb[r * cols], 1, blocks);
        }
    }
}

class FlashKdaFwdVec {
public:
    __aicore__ inline void Init(AscendC::TPipe &pipe, uint32_t subIdx)
    {
        subIdx_ = subIdx; // 0 or 1
        // Reserve 192 KiB total UB:
        //   [0, 32) KiB   : H_fp32[0] (64x128 FP32)
        //   [32, 64) KiB  : H_fp32[1] (64x128 FP32)
        //   [64, 66) KiB  : A_log staging, beta_eff, dt_bias and gather indices
        //   [66, 68) KiB  : brcbTmp (64x8 FP32 = 2 KiB, for vectorized row broadcast)
        //   [68, 76) KiB  : precomputed causalMask[32, 64] FP32 (8 KiB)
        //   [76, 84) KiB  : precomputed akkMask[32, 64] FP32 (8 KiB: +1 diag-lower, -1 off-lower, 0 diag/upper)
        //   [84, 188) KiB : 104 KiB scratch reused across S0 / S2 / S4 / S6
        //   [188,190) KiB : GLast rows for eight independent wave slots
        //   [190,192) KiB : indices for a group of 8 transposed FP32 rows
        pipe.InitBuffer(ubBuf_, 192 * kKiB);
        ubF32_ = ubBuf_.Get<float>();
        ubBf16_ = ubBuf_.Get<bfloat16_t>();

        // All chunks on this vector core share the same causal masks.
        auto cMask = CausalMaskUb();
        auto aMask = AkkMaskUb();
        AscendC::Duplicate<float>(cMask, 0.0F, 32U * kChunk);
        AscendC::Duplicate<float>(aMask, 0.0F, 32U * kChunk);
        AscendC::PipeBarrier<PIPE_ALL>();
        const uint32_t rowBase = subIdx_ * 32U;
        for (uint32_t lr = 0; lr < 32U; ++lr) {
            const uint32_t gr = rowBase + lr;
            for (uint32_t c = 0; c <= gr; ++c) {
                cMask.SetValue(lr * kChunk + c, 1.0F);
                if (c < gr) {
                    aMask.SetValue(lr * kChunk + c, -1.0F);
                }
            }
        }
        auto gBeta = GatherBeta32Ub();
        auto gCol512 = GatherCol512Ub();
        for (uint32_t i = 0; i < 64U; ++i) {
            gBeta.SetValue(i, i * 32U);
            gCol512.SetValue(i, i * 512U);
        }
        auto stateCols = ubBuf_.Get<uint32_t>()[190 * kKiB / 4];
        for (uint32_t i = 0; i < 512U; ++i) {
            stateCols.SetValue(i, (i & 63U) * 512U + (i >> 6U) * 4U);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline AscendC::LocalTensor<float> StateUb(uint32_t slot)
    {
        return ubF32_[slot * (32 * kKiB / 4)];
    }

    // Keyed by physical wave-buffer slot, not by the two-entry beta ping-pong.
    // The row stays private to this AIV until the corresponding (possibly delayed) S6.
    __aicore__ inline AscendC::LocalTensor<float> GLastUb(uint32_t slot)
    {
        return ubF32_[(188 * kKiB + slot * 256) / 4]; // 64 FP32 = 256 B
    }

    __aicore__ inline AscendC::LocalTensor<float> BetaEffUb(uint32_t slot)
    {
        return ubF32_[(64 * kKiB + 512 + slot * 256) / 4]; // 64 FP32 = 256 B
    }

    __aicore__ inline AscendC::LocalTensor<float> DtBiasUb(uint32_t slot)
    {
        return ubF32_[(65 * kKiB + slot * 256) / 4]; // 64 FP32 = 256 B
    }

    __aicore__ inline AscendC::LocalTensor<uint32_t> GatherBeta32Ub()
    {
        return ubBuf_.Get<uint32_t>()[(65 * kKiB + 512) / 4]; // 64 u32 = 256 B
    }

    __aicore__ inline AscendC::LocalTensor<uint32_t> GatherCol512Ub()
    {
        return ubBuf_.Get<uint32_t>()[(65 * kKiB + 768) / 4]; // 64 u32 = 256 B
    }

    __aicore__ inline AscendC::LocalTensor<float> BrcbTmpUb()
    {
        return ubF32_[(66 * kKiB) / 4]; // 512 FP32 = 2 KiB
    }

    __aicore__ inline AscendC::LocalTensor<float> CausalMaskUb()
    {
        return ubF32_[(68 * kKiB) / 4]; // 32x64 FP32 = 8 KiB
    }

    __aicore__ inline AscendC::LocalTensor<float> AkkMaskUb()
    {
        return ubF32_[(76 * kKiB) / 4]; // 32x64 FP32 = 8 KiB
    }

    __aicore__ inline void WriteEye16Once(GM_ADDR slot0, GM_ADDR slot1)
    {
        if (subIdx_ != 0U)
            return;
        auto eyeF32 = ubF32_[84 * kKiB / 4];
        auto eyeBf16 = ubBf16_[88 * kKiB / 2];
        AscendC::Duplicate<float>(eyeF32, 0.0F, 256U);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < 16U; ++i) {
            eyeF32.SetValue(i * 16U + i, 1.0F);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(eyeBf16, eyeF32, AscendC::RoundMode::CAST_RINT, 64U, 4, {1, 1, 4, 8});
        AscendC::PipeBarrier<PIPE_ALL>();
        auto g0 = reinterpret_cast<__gm__ bfloat16_t *>(slot0 + kWsEye16Off);
        auto g1 = reinterpret_cast<__gm__ bfloat16_t *>(slot1 + kWsEye16Off);
        CopyUbToGm32B(g0, eyeBf16, 1, 16);
        CopyUbToGm32B(g1, eyeBf16, 1, 16);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Load A_log scalar and dt_bias half-vector for stream slot
    __aicore__ inline void LoadHeadParams(uint32_t slot, uint32_t hv, const FlashKdaFwdTiling &t,
                                          const FlashKdaFwdPtrs &ptrs)
    {
        expALog_[slot] = 1.0F;
        if (t.useGate) {
            // This scalar write may issue ahead of vector reads from deltaH.
            auto tmp = ubF32_[64 * kKiB / 4];
            float aVal = ReadGmF32(reinterpret_cast<__gm__ float *>(ptrs.aLog) + hv);
            tmp.SetValue(0, aVal);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Exp(tmp, tmp, 8U);
            AscendC::PipeBarrier<PIPE_ALL>();
            expALog_[slot] = tmp.GetValue(0);
        }
        auto biasUb = DtBiasUb(slot);
        if (t.useGate && t.hasDtBias) {
            auto bGm = reinterpret_cast<__gm__ float *>(ptrs.dtBias);
            CopyGmToUb32B(biasUb, bGm + hv * kHeadDim + subIdx_ * 64U, 1, 8);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            AscendC::Duplicate<float>(biasUb, 0.0F, 64U);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    // Initialize H_fp32[slot] in UB and write initial H_bf16 to workspace for chunk 0
    __aicore__ inline void InitState(uint32_t slot, uint32_t seqId, uint32_t hv, GM_ADDR slotBase,
                                     const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        auto hUb = StateUb(slot);
        auto hBf16 = ubBf16_[116 * kKiB / 2]; // 64x128 BF16 = 16 KiB
        const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
        bool reuseBf16 = false;
        if (t.hasInitialState) {
            auto fp = reinterpret_cast<__gm__ float *>(ptrs.initialState) + off;
            auto bf = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.initialState) + off;
            if (!t.stateVFirst) {
                if (t.initStateIsFp32) {
                    auto src = fp + subIdx_ * 8192U;
                    CopyGmToUb32B(hUb, src, 1, 1024);
                    SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                } else {
                    auto src = bf + subIdx_ * 8192U;
                    CopyGmToUb32B(hBf16, src, 1, 512);
                    SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                    AscendC::Cast(hUb, hBf16, AscendC::RoundMode::CAST_NONE, 64U, 128, {1, 1, 8, 4});
                    reuseBf16 = true;
                }
            } else {
                // Stage 64 V rows at 512 B pitch to reuse the column index
                // vector. Only the first 64 elements of each row are read.
                auto tmp = ubF32_[84 * kKiB / 4];
                auto offsets = GatherCol512Ub();
                for (uint32_t half = 0; half < 2U; ++half) {
                    const uint32_t start = half * 8192U + subIdx_ * 64U;
                    if (t.initStateIsFp32) {
                        auto src = fp + start;
                        CopyGmToUb32B(tmp, src, 64, 8, 8, 8);
                        SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                    } else {
                        StridedLoad2D<bfloat16_t>(hBf16, bf + start, 64U, 64U, 128U);
                        SyncVecPipe<AscendC::HardEvent::MTE2_V>();
                        AscendC::Cast(tmp, hBf16, AscendC::RoundMode::CAST_NONE, 64U, 64, {1, 1, 16, 4});
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t row = 0; row < 64U; ++row) {
                        AscendC::Gather(hUb[row * 128U + half * 64U], tmp, offsets, row * 4U, 64U);
                    }
                    SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
        } else {
            AscendC::Duplicate<float>(hUb, 0.0F, 8192U);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (!reuseBf16) {
            AscendC::Cast(hBf16, hUb, AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        auto hWsGm = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsHBf16Off) + subIdx_ * 8192ULL;
        CopyUbToGm32B(hWsGm, hBf16, 1, 512);
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // Store chunk entry state (BF16) when outputMask.chunk_states is enabled
    __aicore__ inline void StoreChunkState(uint32_t slot, uint32_t chunkSlotIdx, uint32_t hv,
                                           const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        if ((t.outputMask & kOutBitChunkStates) == 0U) {
            return;
        }
        auto hUb = StateUb(slot);
        auto hBf16 = ubBf16_[116 * kKiB / 2];
        __gm__ bfloat16_t *dstBase =
            reinterpret_cast<__gm__ bfloat16_t *>(ptrs.chunkStates) + (uint64_t(chunkSlotIdx) * t.HV + hv) * 16384ULL;
        if (!t.stateVFirst) {
            AscendC::Cast(hBf16, hUb, AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
            AscendC::PipeBarrier<PIPE_ALL>();
            auto dstGm = dstBase + subIdx_ * 8192ULL;
            CopyUbToGm32B(dstGm, hBf16, 1, 512);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            // Transpose [K, V] -> [V, K] with Gather.
            auto tmpF32 = ubF32_[84 * kKiB / 4];    // 64x64 FP32 = 16 KiB
            auto tmpBf16 = ubBf16_[100 * kKiB / 2]; // 64x64 BF16 = 8 KiB
            auto gCol = GatherCol512Ub();
            for (uint32_t vHalf = 0; vHalf < 2; ++vHalf) {
                for (uint32_t vRow = 0; vRow < 64U; ++vRow) {
                    AscendC::Gather(tmpF32[vRow * 64U], hUb, gCol, (vHalf * 64U + vRow) * 4U, 64U);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(tmpBf16, tmpF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                StridedStore2D<bfloat16_t>(dstBase + vHalf * 64ULL * 128ULL + subIdx_ * 64ULL, tmpBf16, 64U, 64U,
                                           128ULL);
                SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            }
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
            SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
        }
    }

    // Keep both transpose tiles live until their stores have completed.
    __aicore__ inline void StoreFinalState(uint32_t slot, uint32_t seqId, uint32_t hv, const FlashKdaFwdTiling &t,
                                           const FlashKdaFwdPtrs &ptrs)
    {
        if ((t.outputMask & kOutBitFinalState) == 0U) {
            return;
        }
        auto hUb = StateUb(slot);
        const uint64_t off = (uint64_t(seqId) * t.HV + hv) * 16384ULL;
        auto fp = reinterpret_cast<__gm__ float *>(ptrs.finalState) + off;
        auto bf = reinterpret_cast<__gm__ bfloat16_t *>(ptrs.finalState) + off;
        auto bfTile = ubBf16_[116 * kKiB / 2];
        if (!t.stateVFirst) {
            if (t.finalStateIsFp32) {
                auto dst = fp + subIdx_ * 8192U;
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(dst, hUb, 1, 1024);
            } else {
                auto dst = bf + subIdx_ * 8192U;
                AscendC::Cast(bfTile, hUb, AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                CopyUbToGm32B(dst, bfTile, 1, 512);
            }
        } else {
            auto offsets = ubBuf_.Get<uint32_t>()[190 * kKiB / 4];
            for (uint32_t half = 0; half < 2U; ++half) {
                // FP32 tiles occupy [84,116) KiB, BF16 tiles [116,132) KiB.
                auto tmp = ubF32_[84 * kKiB / 4 + half * 4096U];
                const uint32_t start = half * 8192U + subIdx_ * 64U;
                for (uint32_t row = 0; row < 64U; row += 8U) {
                    AscendC::Gather(tmp[row * 64U], hUb, offsets, (half * 64U + row) * 4U, 512U);
                }
                if (t.finalStateIsFp32) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StridedStore2D<float>(fp + start, tmp, 64U, 64U, 128U);
                } else {
                    AscendC::PipeBarrier<PIPE_V>();
                    auto dst = bfTile[half * 4096U];
                    AscendC::Cast(dst, tmp, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StridedStore2D<bfloat16_t>(bf + start, dst, 64U, 64U, 128U);
                }
            }
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
    }

    // The input DMA and tail zero-fill can both overwrite a BF16 slot.
    __aicore__ inline void WaitNormSlot(uint32_t index)
    {
        const auto event = (index & 1U) ? EVENT_ID5 : EVENT_ID4;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(event);
    }

    // S0-Norm: Load Q/K (strided 2D) + optional FP32 L2Norm -> WS q_norm / k_norm
    // AIV0 processes rows [0, 32), AIV1 processes rows [32, 64)
    template <uint32_t SaveKey>
    __aicore__ inline void RunS0_Norm(uint32_t seqId, uint32_t tok0, uint32_t validM, uint32_t hk, bool emitPublic,
                                      uint32_t index, GM_ADDR qkWsBase, const FlashKdaFwdTiling &t,
                                      const FlashKdaFwdPtrs &ptrs)
    {
        const uint32_t rowBase = subIdx_ * 32U;
        const uint32_t rows = (validM > rowBase) ? ((validM - rowBase > 32U) ? 32U : (validM - rowBase)) : 0U;

        // Alternate [84,100) and [140,156) KiB. FP32 scratch remains shared.
        const uint32_t tile = (index & 1U) ? 140U : 84U;
        if (index >= 2U) {
            WaitNormSlot(index);
        }
        auto qBf16 = ubBf16_[tile * kKiB / 2];
        auto kBf16 = ubBf16_[(tile + 8U) * kKiB / 2];
        auto f32A = ubF32_[100 * kKiB / 4]; // [32, 128] = 16 KiB
        auto f32B = ubF32_[116 * kKiB / 4]; // [32, 128] = 16 KiB
        // Rstd follows the BF16 slot through its final public store.
        const uint32_t rstdBase = (132U * kKiB + (SaveKey == 1 ? (index & 1U) * 256U : 0U)) / 4U;
        auto qRstdUb = ubF32_[rstdBase];
        auto kRstdUb = ubF32_[rstdBase + (SaveKey == 1 ? 32U : 0U)];

        if (__builtin_expect(rows < 32U, false)) {
            AscendC::Duplicate<uint16_t>(qBf16.template ReinterpretCast<uint16_t>(), 0, 32U * 128U);
            AscendC::Duplicate<uint16_t>(kBf16.template ReinterpretCast<uint16_t>(), 0, 32U * 128U);
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }

        // Split-D contiguous workspace layout for q_norm & k_norm:
        //   half0 (d=0..63): [0, 4096), half1 (d=64..127): [4096, 8192) for contiguous loads in S0a.
        auto qWs0 = reinterpret_cast<__gm__ bfloat16_t *>(qkWsBase + kWsQNormOff) + rowBase * 64U;
        auto qWs1 = reinterpret_cast<__gm__ bfloat16_t *>(qkWsBase + kWsQNormOff) + 4096U + rowBase * 64U;
        auto kWs0 = reinterpret_cast<__gm__ bfloat16_t *>(qkWsBase + kWsKNormOff) + rowBase * 64U;
        auto kWs1 = reinterpret_cast<__gm__ bfloat16_t *>(qkWsBase + kWsKNormOff) + 4096U + rowBase * 64U;

        if (__builtin_expect(rows > 0, true)) {
            const uint64_t qOff = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.qStrideB : 0ULL) +
                                  uint64_t(tok0 + rowBase) * t.qStrideT + uint64_t(hk) * t.qStrideH;
            const uint64_t kOff = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.kStrideB : 0ULL) +
                                  uint64_t(tok0 + rowBase) * t.kStrideT + uint64_t(hk) * t.kStrideH;
            StridedLoad2D<bfloat16_t>(qBf16, reinterpret_cast<__gm__ bfloat16_t *>(ptrs.q) + qOff, rows, kHeadDim,
                                      t.qStrideT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
            StridedLoad2D<bfloat16_t>(kBf16, reinterpret_cast<__gm__ bfloat16_t *>(ptrs.k) + kOff, rows, kHeadDim,
                                      t.kStrideT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);

            if (__builtin_expect(t.useQkL2norm != 0, true)) {
                // Normalize Q while MTE2 loads K (EVENT_ID7).
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
                NormalizeRows32<SaveKey>(qBf16, f32A, f32B, qRstdUb, rows, t.epsilon);
                CopyUbToGm32B(qWs0, qBf16[0U], 32, 4, 4, 0);
                CopyUbToGm32B(qWs1, qBf16[64U], 32, 4, 4, 0);
                if constexpr (SaveKey == 1) {
                    if (emitPublic && (t.outputMask & kOutBitQNorm)) {
                        StoreQkNormPublic(ptrs.qNorm, qBf16, seqId, tok0 + rowBase, rows, hk, t);
                    }
                    if (emitPublic && (t.outputMask & kOutBitQRstd)) {
                        StoreRstdPublic(ptrs.qRstd, qRstdUb, seqId, tok0 + rowBase, rows, hk, t);
                    }
                }
                // Normalize K while MTE3 stores Q.
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
                if constexpr (SaveKey == 1) {
                    NormalizeRows32<SaveKey>(kBf16, f32B, f32A, kRstdUb, rows, t.epsilon);
                } else {
                    NormalizeRows32<SaveKey>(kBf16, f32A, f32B, kRstdUb, rows, t.epsilon);
                }
                CopyUbToGm32B(kWs0, kBf16[0U], 32, 4, 4, 0);
                CopyUbToGm32B(kWs1, kBf16[64U], 32, 4, 4, 0);
                if constexpr (SaveKey == 1) {
                    if (emitPublic && (t.outputMask & kOutBitKNorm)) {
                        StoreQkNormPublic(ptrs.kNorm, kBf16, seqId, tok0 + rowBase, rows, hk, t);
                    }
                    if (emitPublic && (t.outputMask & kOutBitKRstd)) {
                        StoreRstdPublic(ptrs.kRstd, kRstdUb, seqId, tok0 + rowBase, rows, hk, t);
                    }
                }
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
                AscendC::PipeBarrier<PIPE_ALL>();
                CopyUbToGm32B(qWs0, qBf16[0U], 32, 4, 4, 0);
                CopyUbToGm32B(qWs1, qBf16[64U], 32, 4, 4, 0);
                CopyUbToGm32B(kWs0, kBf16[0U], 32, 4, 4, 0);
                CopyUbToGm32B(kWs1, kBf16[64U], 32, 4, 4, 0);
            }
        } else {
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            CopyUbToGm32B(qWs0, qBf16[0U], 32, 4, 4, 0);
            CopyUbToGm32B(qWs1, qBf16[64U], 32, 4, 4, 0);
            CopyUbToGm32B(kWs0, kBf16[0U], 32, 4, 4, 0);
            CopyUbToGm32B(kWs1, kBf16[64U], 32, 4, 4, 0);
        }
        const auto event = (index & 1U) ? EVENT_ID5 : EVENT_ID4;
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(event);
    }

    // Use full FP32 repeats for aligned rows. BF16 and FP32 occupy 4 and 8 blocks per repeat.
    // S2 publishes on MTE3 before the local slot is recycled. These flags
    // only guard reuse of its two BF16 sources by the same AIV.
    __aicore__ inline void WaitS2Stores()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
    }

    // S0a: Gate activation + 64-row Cumsum + 2-Exp Block-16 safe score factors
    // NormGo covers both AIV writers before each reads its own D half.
    template <uint32_t SaveKey, uint32_t GateKey>
    __aicore__ inline void RunS0a_GateAndScoreFactors(uint32_t slot, uint32_t rowSlot, uint32_t seqId, uint32_t tok0,
                                                      uint32_t validM, uint32_t hv, GM_ADDR slotBase, GM_ADDR qkWsBase,
                                                      const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs,
                                                      bool pendingS2)
    {
        const uint32_t dOff = subIdx_ * 64U;
        auto gCum = ubF32_[84 * kKiB / 4];     // [64, 64] FP32 = 16 KiB
        auto eTop = ubF32_[100 * kKiB / 4];    // [64, 64] FP32 = 16 KiB
        auto eBot = ubF32_[116 * kKiB / 4];    // [64, 64] FP32 = 16 KiB
        auto qkF32 = ubF32_[140 * kKiB / 4];   // [64, 64] FP32 = 16 KiB
        auto prodF32 = ubF32_[156 * kKiB / 4]; // [64, 64] FP32 = 16 KiB
        auto bfTmpA = ubBf16_[172 * kKiB / 2]; // [64, 64] BF16 =  8 KiB
        auto bfTmpB = ubBf16_[180 * kKiB / 2]; // [64, 64] BF16 =  8 KiB
        auto vecScr = ubF32_[132 * kKiB / 4];  // [18, 64] FP32, 4.5 KiB

        auto betaUb = BetaEffUb(slot);
        auto brcb = BrcbTmpUb();
        // Finish any BF16 input conversions before reusing the staging area.
        LoadBeta(betaUb, vecScr, bfTmpA, seqId, tok0, validM, hv, t, ptrs);
        if (__builtin_expect(!t.betaIsFp32, false)) {
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }
        LoadGHalf(gCum, bfTmpA, seqId, tok0, validM, hv, dOff, t, ptrs);
        if (__builtin_expect(!t.gIsFp32, false)) {
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }
        {
            auto qnGm = reinterpret_cast<__gm__ bfloat16_t *>(qkWsBase + kWsQNormOff) + subIdx_ * 4096U;
            auto knGm = reinterpret_cast<__gm__ bfloat16_t *>(qkWsBase + kWsKNormOff) + subIdx_ * 4096U;
            CopyGmToUb32B(bfTmpA, qnGm, 1, 256);
            CopyGmToUb32B(bfTmpB, knGm, 1, 256);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        }

        if (__builtin_expect(t.useBetaSigmoid != 0, true)) {
            AscendC::Muls(betaUb, betaUb, -1.0F, 64U, 1, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(betaUb, betaUb, -80.0F, 64U, 1, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(betaUb, betaUb, 80.0F, 64U, 1, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(betaUb, betaUb, 64U, 1, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(betaUb, betaUb, 1.0F, 64U, 1, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(betaUb, betaUb, 64U, 1, {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            if (__builtin_expect(t.allowNegEigval != 0, false)) {
                AscendC::Muls(betaUb, betaUb, 2.0F, 64U, 1, {1, 1, 8, 8});
                AscendC::PipeBarrier<PIPE_V>();
            }
            if constexpr (SaveKey == 1) {
                if (subIdx_ == 0 && (t.outputMask & kOutBitBetaAct)) {
                    SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                    StoreBetaActPublic(ptrs.betaAct, betaUb, seqId, tok0, validM, hv, t);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        }
        if (__builtin_expect(validM < kChunk, false)) {
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t r = validM; r < kChunk; ++r) {
                betaUb.SetValue(r, 0.0F);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        // Pre-broadcast betaUb[0..63] -> brcb[64, 8] ONCE for both k_bg and v_b
        AscendC::Brcb(brcb, betaUb, 8U, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();

        // The independent beta activation can overlap the FP32 gate load.
        // Q/K use event 7 and remain live until the later cast.
        if (__builtin_expect(t.gIsFp32 != 0, true)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
        }
        if constexpr (GateKey == 0) {
            // Safe gate: lb * sigmoid(exp_a * (g + dt_bias)) = lb / (1 + exp(-exp_a * (g + dt_bias)))
            const float negEig = -expALog_[slot];
            auto biasUb = DtBiasUb(slot);
            AscendC::Add(gCum, gCum, biasUb, 64U, static_cast<uint8_t>(validM), {1, 1, 1, 8, 8, 0});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(gCum, gCum, negEig, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(gCum, gCum, -80.0F, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(gCum, gCum, 80.0F, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(gCum, gCum, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(gCum, gCum, 1.0F, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(gCum, gCum, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(gCum, gCum, t.lowerBound, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            // The general gate uses eTop as scratch.
            if (pendingS2) {
                WaitS2Stores();
            }
            if (t.useGate) {
                const float negEig = -expALog_[slot];
                auto biasUb = DtBiasUb(slot);
                AscendC::Add(gCum, gCum, biasUb, 64U, static_cast<uint8_t>(validM), {1, 1, 1, 8, 8, 0});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(eTop, gCum, 0.0F, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
                AscendC::Abs(eBot, gCum, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(eBot, eBot, -1.0F, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(eBot, eBot, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(eBot, eBot, 1.0F, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Ln(eBot, eBot, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(gCum, eTop, eBot, 64U, static_cast<uint8_t>(validM), {1, 1, 1, 8, 8, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(gCum, gCum, negEig, 64U, static_cast<uint8_t>(validM), {1, 1, 8, 8});
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        if (__builtin_expect(validM < kChunk, false)) {
            AscendC::Duplicate<float>(gCum[validM * 64U], 0.0F, (kChunk - validM) * 64U);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // 2. Chunk-64 Cumsum with four 16-row scans.
        for (uint32_t r = 1; r < 16U; ++r) {
            AscendC::Add(gCum[r * 64U], gCum[r * 64U], gCum[(r - 1U) * 64U], 64U, 4U, {1, 1, 1, 128, 128, 128});
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t b = 1; b < 4U; ++b) {
            AscendC::Add(gCum[(b * 16U) * 64U], gCum[(b * 16U) * 64U], gCum[(b * 16U - 1U) * 64U], 64U, 16U,
                         {1, 1, 1, 8, 8, 0});
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::DataCopy(GLastUb(rowSlot), gCum[(validM - 1U) * 64U], 64U);
        // The following independent subtractions only read gCum. The
        // midpoint barriers precede the first read of the private last row.

        if constexpr (SaveKey == 1) {
            if (t.outputMask & kOutBitGCumsum) {
                AscendC::PipeBarrier<PIPE_ALL>();
                StoreHeadMajorF32Half(ptrs.gCumsum, gCum, seqId, tok0, validM, hv, dOff, t);
            }
        }

        if constexpr (GateKey == 0) {
            // The safe gate first writes [100,108) KiB in eTop below.
            if (pendingS2) {
                WaitS2Stores();
            }
        }
        // 3. 2-Exp Block-16 Factorization with one repeat-16 Sub per block.
#pragma clang loop unroll(full)
        for (uint32_t b = 0; b < 4U; ++b) {
            const uint32_t bOff = (b * 16U) * 64U;
            AscendC::Sub(eTop[bOff], gCum[bOff], gCum[bOff], 64U, 16U, {1, 1, 1, 8, 8, 0});
            AscendC::Sub(eBot[bOff], gCum[(b * 16U + 15U) * 64U], gCum[bOff], 64U, 16U, {1, 1, 1, 8, 0, 8});
        }
        // 4. Midpoint-shift scale vectors for 4 diagonal 16x16 blocks
        AscendC::Sub(vecScr, gCum[0], gCum[15U * 64U], 64U, 4U, {1, 1, 1, 8, 128, 128});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(vecScr, vecScr, 0.5F, 64U, 4, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(vecScr, vecScr, -40.0F, 64U, 4, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(vecScr, vecScr, 40.0F, 64U, 4, {1, 1, 8, 8});
        // Keep these rows adjacent to eBot for the combined Exp below.

        // Six off-diagonal bridges, four leading and four trailing factors.
        uint32_t offSlot = 0;
        for (uint32_t b = 1; b < 4U; ++b) {
            for (uint32_t c = 0; c < b; ++c) {
                AscendC::Sub(vecScr[(4U + offSlot) * 64U], gCum[(b * 16U) * 64U], gCum[(c * 16U + 15U) * 64U], 64U, 1,
                             {1, 1, 1, 8, 8, 8});
                ++offSlot;
            }
        }
#pragma clang loop unroll(full)
        for (uint32_t b = 0; b < 4U; ++b) {
            AscendC::DataCopy(vecScr[(10U + b) * 64U], gCum[b * 1024U], 64U);
            AscendC::Sub(vecScr[(14U + b) * 64U], GLastUb(rowSlot), gCum[(b * 16U + 15U) * 64U], 64U, 1,
                         {1, 1, 1, 8, 8, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();
        // [100,136.5) KiB stores both tiles and the 18 scale rows.
        // The four midpoint rows were already clipped to the tighter +/-40 bound.
        AscendC::Maxs(eTop, eTop, -85.0F, 64U, 146, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(eTop, eTop, 85.0F, 64U, 146, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(eTop, eTop, 64U, 146, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        // All uses of the prefix array are complete. Its 16 KiB can now
        // hold one FP32 factor, independent of both BF16 output buffers.
        if constexpr (SaveKey == 1) {
            if (t.outputMask & kOutBitGCumsum) {
                SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            }
        }
        auto factor = gCum;

        // Form the full decay first. Both Q and K use this FP32 factor.
        // Keep the original multiplication order across BF16 rounding boundaries.
#pragma clang loop unroll(full)
        for (uint32_t b = 0; b < 4U; ++b) {
            AscendC::Mul(factor[b * 1024U], eTop[b * 1024U], vecScr[(10U + b) * 64U], 64U, 16U, {1, 1, 1, 8, 8, 0});
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        AscendC::Cast(qkF32, bfTmpA, AscendC::RoundMode::CAST_NONE, 64U, 64, {1, 1, 8, 4});
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(prodF32, qkF32, eTop, 64U, 64, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(qkF32, qkF32, factor, 64U, 64, {1, 1, 1, 8, 8, 8});
        // Only rows 16..63 (48 rows) of q_top are read -> Split-D contiguous burst DataCopy
        AscendC::Cast(bfTmpA, prodF32[16U * 64U], AscendC::RoundMode::CAST_RINT, 64U, 48, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        {
            auto dst = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQTopOff) + (subIdx_ * kChunk + 16U) * 64U;
            CopyUbToGm32B(dst, bfTmpA, 1, 192);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6); // bfTmpA free when qTop finishes

#pragma clang loop unroll(full)
        for (uint32_t b = 0; b < 4U; ++b) {
            AscendC::Mul(prodF32[(b * 16U) * 64U], prodF32[(b * 16U) * 64U], vecScr[b * 64U], 64U, 16U,
                         {1, 1, 1, 8, 8, 0});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::Cast(bfTmpA, qkF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        {
            auto dst = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQgOff) + subIdx_ * kChunk * 64U;
            CopyUbToGm32B(dst, bfTmpA, 1, 256);
        }
        if constexpr (SaveKey == 1) {
            if (t.outputMask & kOutBitQg) {
                StoreHeadMajorBf16Half(ptrs.qg, bfTmpA, seqId, tok0, validM, hv, dOff, t);
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qkF32, bfTmpB, AscendC::RoundMode::CAST_NONE, 64U, 64, {1, 1, 8, 4});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfTmpB, prodF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        {
            auto dst = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQDiagOff) + subIdx_ * kChunk * 64U;
            CopyUbToGm32B(dst, bfTmpB, 1, 256);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7); // bfTmpB free when qDiag finishes

        // Keep normalized K live through all score and WY products.
        AscendC::Mul(prodF32, qkF32, eTop, 64U, 64, {1, 1, 1, 8, 8, 8});
        // The last eTop read releases C for kTop and D for the V prefetch.
        auto bfTmpC = ubBf16_[100 * kKiB / 2];
        auto bfTmpD = ubBf16_[108 * kKiB / 2];
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfTmpC, prodF32[16U * 64U], AscendC::RoundMode::CAST_RINT, 64U, 48, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        {
            auto dst = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKTopOff) + (subIdx_ * kChunk + 16U) * 64U;
            CopyUbToGm32B(dst, bfTmpC, 1, 192);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
        if (__builtin_expect(validM < kChunk, false)) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Duplicate<uint16_t>(bfTmpD.template ReinterpretCast<uint16_t>(), 0, 64U * 64U);
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        {
            const uint64_t vOff = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.vStrideB : 0ULL) +
                                  uint64_t(tok0) * t.vStrideT + uint64_t(hv) * t.vStrideH + dOff;
            StridedLoad2D<bfloat16_t>(bfTmpD, reinterpret_cast<__gm__ bfloat16_t *>(ptrs.v) + vOff, validM, 64U,
                                      t.vStrideT);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
        AscendC::Mul(factor, qkF32, factor, 64U, 64, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(factor, factor, brcb, 64U, kChunk, {1, 1, 0, 8, 8, 1});
        AscendC::PipeBarrier<PIPE_V>();
        // Reclaim A only after both private and public qg stores.
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::Cast(bfTmpA, factor, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        {
            auto dst = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKbgOff) + subIdx_ * kChunk * 64U;
            CopyUbToGm32B(dst, bfTmpA, 1, 256);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);

#pragma clang loop unroll(full)
        for (uint32_t b = 0; b < 4U; ++b) {
            AscendC::Mul(prodF32[(b * 16U) * 64U], prodF32[(b * 16U) * 64U], vecScr[b * 64U], 64U, 16U,
                         {1, 1, 1, 8, 8, 0});
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7); // qDiag done -> bfTmpB free
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfTmpB, prodF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        {
            auto dst = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKDiagLOff) + subIdx_ * kChunk * 64U;
            CopyUbToGm32B(dst, bfTmpB, 1, 256);
        }

        AscendC::Mul(prodF32, qkF32, eBot, 64U, 64, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        // Finish kg while K is live. S0b owns its FP32 product until export.
#pragma clang loop unroll(full)
        for (uint32_t b = 0; b < 4U; ++b) {
            AscendC::Mul(eBot[b * 1024U], eBot[b * 1024U], vecScr[(14U + b) * 64U], 64U, 16U, {1, 1, 1, 8, 8, 0});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(factor, qkF32, eBot, 64U, 64, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
#pragma clang loop unroll(full)
        for (uint32_t b = 0; b < 4U; ++b) {
            AscendC::Mul(qkF32[(b * 16U) * 64U], prodF32[(b * 16U) * 64U], vecScr[b * 64U], 64U, 16U,
                         {1, 1, 1, 8, 8, 0});
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5); // kTop done -> bfTmpC free
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfTmpC, qkF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        {
            auto dst = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKDiagROff) + subIdx_ * kChunk * 64U;
            CopyUbToGm32B(dst, bfTmpC, 1, 256);
        }

        AscendC::PipeBarrier<PIPE_V>();
        // V22: Batch 4+2 off-diagonal bridged blocks in 16 KiB qkF32 -> 2 big Casts & 4 barriers (was 12)
        AscendC::Mul(qkF32[0U * 1024U], prodF32[0U * 1024U], vecScr[4U * 64U], 64U, 16U, {1, 1, 1, 8, 8, 0});
        AscendC::Mul(qkF32[1U * 1024U], prodF32[0U * 1024U], vecScr[5U * 64U], 64U, 16U, {1, 1, 1, 8, 8, 0});
        AscendC::Mul(qkF32[2U * 1024U], prodF32[1U * 1024U], vecScr[6U * 64U], 64U, 16U, {1, 1, 1, 8, 8, 0});
        AscendC::Mul(qkF32[3U * 1024U], prodF32[0U * 1024U], vecScr[7U * 64U], 64U, 16U, {1, 1, 1, 8, 8, 0});
        AscendC::PipeBarrier<PIPE_V>();
        // The FP32 eBot tile is dead after kg. Use its first 12 KiB for
        // kOff while the two K diagonal stores are still outstanding.
        auto offBf16 = ubBf16_[116 * kKiB / 2];
        AscendC::Cast(offBf16[0U], qkF32[0U], AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(qkF32[0U * 1024U], prodF32[1U * 1024U], vecScr[8U * 64U], 64U, 16U, {1, 1, 1, 8, 8, 0});
        AscendC::Mul(qkF32[1U * 1024U], prodF32[2U * 1024U], vecScr[9U * 64U], 64U, 16U, {1, 1, 1, 8, 8, 0});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(offBf16[4U * 16U * 64U], qkF32[0U], AscendC::RoundMode::CAST_RINT, 64U, 32, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        {
            auto dst = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKOffOff) + subIdx_ * 96U * 64U;
            CopyUbToGm32B(dst, offBf16, 1, 384);
        }
        // Release S1 immediately. S0b still owns the kg product, beta
        // broadcast and the outstanding V prefetch (MTE2_V, event 6).
    }

    template <uint32_t SaveKey>
    __aicore__ inline void RunS0b_WyFactors(uint32_t seqId, uint32_t tok0, uint32_t validM, uint32_t hv,
                                            GM_ADDR slotBase, const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        const uint32_t dOff = subIdx_ * 64U;
        auto factor = ubF32_[84 * kKiB / 4];
        auto bfTmpD = ubBf16_[108 * kKiB / 2];
        auto kgBf16 = ubBf16_[172 * kKiB / 2];
        auto qkF32 = ubF32_[132 * kKiB / 4];
        auto brcb = BrcbTmpUb();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::Cast(kgBf16, factor, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        {
            auto dst = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKgOff) + subIdx_ * kChunk * 64U;
            CopyUbToGm32B(dst, kgBf16, 1, 256);
        }
        if constexpr (SaveKey == 1) {
            if (t.outputMask & kOutBitKg) {
                StoreHeadMajorBf16Half(ptrs.kg, kgBf16, seqId, tok0, validM, hv, dOff, t);
            }
        }

        // 5. v_b = v * beta_eff using the prefetched V tile in bfTmpD.
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
        AscendC::Cast(qkF32, bfTmpD, AscendC::RoundMode::CAST_NONE, 64U, 64, {1, 1, 8, 4});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(qkF32, qkF32, brcb, 64U, kChunk, {1, 1, 0, 8, 8, 1});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bfTmpD, qkF32, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        {
            auto dst = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsVbOff) + subIdx_ * kChunk * 64U;
            CopyUbToGm32B(dst, bfTmpD, 1, 256);
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
    }

    // S2: Apply the causal and signed triangular masks before the Cube solve.
    // AIV0 processes rows 0..31 (blocks b=0,1); AIV1 processes rows 32..63 (blocks b=2,3)
    template <uint32_t SaveKey>
    __aicore__ inline void RunS2_MaskScores(uint32_t slot, uint32_t seqId, uint32_t tok0, uint32_t validM, uint32_t hv,
                                            GM_ADDR slotBase, const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs,
                                            bool deferS2)
    {
        const uint32_t rowBase = subIdx_ * 32U;
        const uint32_t rows = (validM > rowBase) ? ((validM - rowBase > 32U) ? 32U : (validM - rowBase)) : 0U;
        auto aqkF32 = ubF32_[84 * kKiB / 4];    // [32, 64] = 8 KiB
        auto akkF32 = ubF32_[92 * kKiB / 4];    // [32, 64] = 8 KiB
        auto aqkBf16 = ubBf16_[100 * kKiB / 2]; // [32, 64] = 4 KiB
        auto stgBf16 = ubBf16_[104 * kKiB / 2]; // [32, 64] = 4 KiB
        auto betaUb = BetaEffUb(slot);
        auto brcb = BrcbTmpUb();

        AscendC::Duplicate<float>(aqkF32, 0.0F, 32U * kChunk);
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();

        // V22: Load aqkF32 FIRST (EVENT_ID6), then akkF32 (EVENT_ID7) -> akkF32 MTE2 overlaps with aqk compute
        auto aqkIn = reinterpret_cast<__gm__ float *>(slotBase + kWsAqkF32Off);
        auto akkIn = reinterpret_cast<__gm__ float *>(slotBase + kWsAkkRawF32Off);
        if (subIdx_ == 0U) {
            CopyGmToUb32B(aqkF32[0U * kChunk + 0U], aqkIn + 0U * 256U, 16, 2, 0, 6);
            CopyGmToUb32B(aqkF32[16U * kChunk + 0U], aqkIn + 1U * 256U, 16, 2, 0, 6);
            CopyGmToUb32B(aqkF32[16U * kChunk + 16U], aqkIn + 2U * 256U, 16, 2, 0, 6);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
            // Load Aqk while the disjoint Akk tile is still being cleared.
            AscendC::Duplicate<float>(akkF32, 0.0F, 32U * kChunk);
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
            CopyGmToUb32B(akkF32[0U * kChunk + 0U], akkIn + 0U * 256U, 16, 2, 0, 6);
            CopyGmToUb32B(akkF32[16U * kChunk + 0U], akkIn + 1U * 256U, 16, 2, 0, 6);
            CopyGmToUb32B(akkF32[16U * kChunk + 16U], akkIn + 2U * 256U, 16, 2, 0, 6);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        } else {
            CopyGmToUb32B(aqkF32[0U * kChunk + 0U], aqkIn + 3U * 256U, 16, 4, 0, 4);
            CopyGmToUb32B(aqkF32[0U * kChunk + 32U], aqkIn + 5U * 256U, 16, 2, 0, 6);
            CopyGmToUb32B(aqkF32[16U * kChunk + 0U], aqkIn + 6U * 256U, 16, 6, 0, 2);
            CopyGmToUb32B(aqkF32[16U * kChunk + 48U], aqkIn + 9U * 256U, 16, 2, 0, 6);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
            // Load Aqk while the disjoint Akk tile is still being cleared.
            AscendC::Duplicate<float>(akkF32, 0.0F, 32U * kChunk);
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
            CopyGmToUb32B(akkF32[0U * kChunk + 0U], akkIn + 3U * 256U, 16, 4, 0, 4);
            CopyGmToUb32B(akkF32[0U * kChunk + 32U], akkIn + 5U * 256U, 16, 2, 0, 6);
            CopyGmToUb32B(akkF32[16U * kChunk + 0U], akkIn + 6U * 256U, 16, 6, 0, 2);
            CopyGmToUb32B(akkF32[16U * kChunk + 48U], akkIn + 9U * 256U, 16, 2, 0, 6);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);

        // 1. Vectorized causal mask + scale on Aqk
        AscendC::Mul(aqkF32, aqkF32, CausalMaskUb(), 64U, 32, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(aqkF32, aqkF32, t.scale, 64U, 32, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        if (__builtin_expect(rows < 32U, false)) {
            AscendC::Duplicate<float>(aqkF32[rows * kChunk], 0.0F, (32U - rows) * kChunk);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Cast(aqkBf16, aqkF32, AscendC::RoundMode::CAST_RINT, 64U, 32, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
        auto aqkWsGm = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAqkBf16Off) + rowBase * kChunk;
        CopyUbToGm32B(aqkWsGm, aqkBf16, 1, 128);
        if constexpr (SaveKey == 1) {
            if (t.outputMask & kOutBitAqk) {
                StoreMatrix64Public(ptrs.aqk, aqkBf16, seqId, tok0 + rowBase, rows, hv, t);
            }
        }

        // 2. Apply signed strict-lower mask and beta before the BF16 stage write.
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        //    Cube S3 computes the 16x16 inverse and Schur factors in L1.
        AscendC::Mul(akkF32, akkF32, AkkMaskUb(), 64U, 32, {1, 1, 1, 8, 8, 8});
        AscendC::Brcb(brcb, betaUb[rowBase], 4U, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(akkF32, akkF32, brcb, 64U, 32U, {1, 1, 0, 8, 8, 1});
        AscendC::PipeBarrier<PIPE_V>();
        if (__builtin_expect(rows < 32U, false)) {
            AscendC::Duplicate<float>(akkF32[rows * kChunk], 0.0F, (32U - rows) * kChunk);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Cast(stgBf16, akkF32, AscendC::RoundMode::CAST_RINT, 64U, 32, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();

        auto stgGm = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAkkStageBf16Off) + rowBase * kChunk;
        CopyUbToGm32B(stgGm, stgBf16, 1, 128);
        // Only carry -> S0a(0) and full dual S2(0) -> S0a(2) have no
        // intervening S6, S2, Norm or task boundary.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        if (!deferS2) {
            WaitS2Stores();
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
    }

    // S4: v_new = u - wH (+ optional public exports for Akk, w, u, v_new)
    template <uint32_t SaveKey>
    __aicore__ inline void RunS4_Vnew(uint32_t seqId, uint32_t tok0, uint32_t validM, uint32_t hv, GM_ADDR slotBase,
                                      const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        const uint32_t rowBase = subIdx_ * 32U;
        const uint32_t rows = (validM > rowBase) ? ((validM - rowBase > 32U) ? 32U : (validM - rowBase)) : 0U;
        auto uUb = ubF32_[84 * kKiB / 4];   // [32, 128] = 16 KiB
        auto whUb = ubF32_[100 * kKiB / 4]; // [32, 128] = 16 KiB
        // Four independent export buffers. The non-saving path keeps its slot.
        auto vnBf16 = ubBf16_[(SaveKey == 1 ? 140U : 116U) * kKiB / 2];

        auto uGm = reinterpret_cast<__gm__ float *>(slotBase + kWsUF32Off) + rowBase * kHeadDim;
        auto whGm = reinterpret_cast<__gm__ float *>(slotBase + kWsWhF32Off) + rowBase * kHeadDim;
        CopyGmToUb32B(uUb, uGm, 1, 512);
        CopyGmToUb32B(whUb, whGm, 1, 512);
        if constexpr (SaveKey == 1) {
            auto uBf16 = ubBf16_[116 * kKiB / 2];
            auto wBf16 = ubBf16_[124 * kKiB / 2];
            auto akkBf16 = ubBf16_[132 * kKiB / 2];
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
            if (t.outputMask & kOutBitW) {
                auto wWsGm = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsWBf16Off) + rowBase * kHeadDim;
                CopyGmToUb32B(wBf16, wWsGm, 1, 256);
            }
            if (t.outputMask & kOutBitAkk) {
                auto akkWsGm = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAkkBf16Off);
                // Each AIV owns 32 rows. Zero the upper triangle, then unpack
                // its two diagonal tiles, the 16x16 strip, and (AIV1 only) A20.
                AscendC::Duplicate<uint16_t>(akkBf16.template ReinterpretCast<uint16_t>(), 0, 32U * kChunk);
                SyncVecPipe<AscendC::HardEvent::V_MTE2>();
                CopyGmToUb32B(akkBf16[rowBase], akkWsGm + subIdx_ * 512U, 16, 1, 0, 3);
                CopyGmToUb32B(akkBf16[16U * kChunk + rowBase + 16U], akkWsGm + subIdx_ * 512U + 256U, 16, 1, 0, 3);
                CopyGmToUb32B(akkBf16[16U * kChunk + rowBase], akkWsGm + 1024U + subIdx_ * 256U, 16, 1, 0, 3);
                if (subIdx_ != 0U) {
                    CopyGmToUb32B(akkBf16, akkWsGm + 1536U, 32, 2, 0, 2);
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
            if (t.outputMask & kOutBitU) {
                AscendC::Cast(uBf16, uUb, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
                SyncVecPipe<AscendC::HardEvent::V_MTE3>();
                StoreHeadMajorBf16Full(ptrs.u, uBf16, seqId, tok0 + rowBase, rows, hv, t);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (t.outputMask & (kOutBitW | kOutBitAkk)) {
                SyncVecPipe<AscendC::HardEvent::MTE2_MTE3>();
            }
            if (t.outputMask & kOutBitW) {
                StoreHeadMajorBf16Full(ptrs.w, wBf16, seqId, tok0 + rowBase, rows, hv, t);
            }
            if (t.outputMask & kOutBitAkk) {
                StoreMatrix64Public(ptrs.akk, akkBf16, seqId, tok0 + rowBase, rows, hv, t);
            }
        } else {
            SyncVecPipe<AscendC::HardEvent::MTE2_V>();
        }

        AscendC::Sub(uUb, uUb, whUb, 64U, 64, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        if (__builtin_expect(rows < 32U, false)) {
            AscendC::Duplicate<float>(uUb[rows * kHeadDim], 0.0F, (32U - rows) * kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Cast(vnBf16, uUb, AscendC::RoundMode::CAST_RINT, 64U, 64, {1, 1, 4, 8});
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();

        auto vnWsGm = reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsVNewBf16Off) + rowBase * kHeadDim;
        CopyUbToGm32B(vnWsGm, vnBf16, 1, 256);
        if constexpr (SaveKey == 1) {
            if (t.outputMask & kOutBitVNew) {
                StoreHeadMajorBf16Full(ptrs.vNew, vnBf16, seqId, tok0 + rowBase, rows, hv, t);
            }
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
        if constexpr (SaveKey == 1) {
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }
    }

    // S6: FP32 UB State update (H = exp(g_last)*H + delta_H) + H_bf16 + attn_out
    __aicore__ inline void RunS6_StateUpdateOut(uint32_t slot, uint32_t rowSlot, uint32_t seqId, uint32_t tok0,
                                                uint32_t validM, uint32_t hv, bool writeNextH, GM_ADDR slotBase,
                                                GM_ADDR hSlotBase, const FlashKdaFwdTiling &t,
                                                const FlashKdaFwdPtrs &ptrs, bool deferS6, bool waitPrevS6)
    {
        auto hUb = StateUb(slot);             // [64, 128] FP32
        auto gLast = GLastUb(rowSlot);        // [64] FP32, owned by this AIV until S6
        auto brcb = BrcbTmpUb();              // [64, 8] FP32
        auto deltaH = ubF32_[84 * kKiB / 4];  // [64, 128] FP32 = 32 KiB
        auto hBf16 = ubBf16_[116 * kKiB / 2]; // [64, 128] BF16 = 16 KiB
        auto qgH = ubF32_[132 * kKiB / 4];    // [32, 128] FP32 = 16 KiB
        auto oIntra = ubF32_[148 * kKiB / 4]; // [32, 128] FP32 = 16 KiB
        auto oBf16 = ubBf16_[164 * kKiB / 2]; // [32, 128] BF16 =  8 KiB

        // Fetch deltaH first. Event 7 separates it from the output merge inputs.
        {
            auto dhGm = reinterpret_cast<__gm__ float *>(slotBase + kWsDeltaHF32Off) + subIdx_ * 8192ULL;
            CopyGmToUb32B(deltaH, dhGm, 1, 1024);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);

        const uint32_t rowBase = subIdx_ * 32U;
        const uint32_t rows = (validM > rowBase) ? ((validM - rowBase > 32U) ? 32U : (validM - rowBase)) : 0U;
        if (__builtin_expect(rows > 0, true)) {
            auto qghGm = reinterpret_cast<__gm__ float *>(slotBase + kWsQgHF32Off) + rowBase * kHeadDim;
            auto oiGm = reinterpret_cast<__gm__ float *>(slotBase + kWsOIntraF32Off) + rowBase * kHeadDim;
            CopyGmToUb32B(qgH, qghGm, 1, static_cast<uint16_t>(rows * (kHeadDim / 8U)));
            CopyGmToUb32B(oIntra, oiGm, 1, static_cast<uint16_t>(rows * (kHeadDim / 8U)));
        }

        // Decay consumes the local S0a row while the remaining inputs load.
        AscendC::Maxs(gLast, gLast, -85.0F, 64U, 1, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(gLast, gLast, 85.0F, 64U, 1, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(gLast, gLast, 64U, 1, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(brcb, gLast, 8U, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(hUb, hUb, brcb, 64U, 64U, {1, 1, 0, 16, 16, 1});
        AscendC::Mul(hUb[64U], hUb[64U], brcb, 64U, 64U, {1, 1, 0, 16, 16, 1});
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(hUb, hUb, deltaH, 64U, 128, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();

        // Stream 1 loads only [84,116) and [132,164) KiB. Protect both
        // BF16 sources before the first cast, including output-only tails.
        if (waitPrevS6) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        }
        if (__builtin_expect(writeNextH, true)) {
            AscendC::Cast(hBf16, hUb, AscendC::RoundMode::CAST_RINT, 64U, 128, {1, 1, 4, 8});
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            auto hWsGm = reinterpret_cast<__gm__ bfloat16_t *>(hSlotBase + kWsHBf16Off) + subIdx_ * 8192ULL;
            CopyUbToGm32B(hWsGm, hBf16, 1, 512);
        }

        // 2. Output merge: o = scale * qgH + o_intra while MTE3 stores the state.
        if (__builtin_expect(rows > 0, true)) {
            SyncVecPipe<AscendC::HardEvent::MTE2_V>();

            AscendC::Muls(qgH, qgH, t.scale, 64U, static_cast<uint8_t>(rows * 2U), {1, 1, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(qgH, qgH, oIntra, 64U, static_cast<uint8_t>(rows * 2U), {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(oBf16, qgH, AscendC::RoundMode::CAST_RINT, 64U, static_cast<uint8_t>(rows * 2U),
                          {1, 1, 4, 8});
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();

            // Public attn_out is ALWAYS sequence-major: [B, S, HV, 128] or [T, HV, 128]
            const uint64_t outRowStride = uint64_t(t.HV) * kHeadDim;
            const uint64_t outOff = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.S * outRowStride : 0ULL) +
                                    uint64_t(tok0 + rowBase) * outRowStride + uint64_t(hv) * kHeadDim;
            StridedStore2D<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t *>(ptrs.attnOut) + outOff, oBf16, rows,
                                       kHeadDim, outRowStride);
        }
        if (deferS6) {
            // The following HReady0 publication is still ordered on MTE3.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        } else {
            if (waitPrevS6) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
            }
            SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            SyncVecPipe<AscendC::HardEvent::MTE3_MTE2>();
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE2>();
    }

private:
    template <uint32_t SaveKey>
    __aicore__ inline void NormalizeRows32(AscendC::LocalTensor<bfloat16_t> xBf16, AscendC::LocalTensor<float> xF32,
                                           AscendC::LocalTensor<float> sqF32, AscendC::LocalTensor<float> rstdUb,
                                           uint32_t rows, float eps)
    {
        AscendC::Cast(xF32, xBf16, AscendC::RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(rows * 2U), {1, 1, 8, 4});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(sqF32, xF32, xF32, 64U, static_cast<uint8_t>(rows * 2U), {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        // Fold D=128 -> 64 in 1 single repeat instruction
        AscendC::Add(sqF32, sqF32, sqF32[64U], 64U, static_cast<uint8_t>(rows), {1, 1, 1, 16, 16, 16});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum<float>(rstdUb, sqF32, 64, static_cast<int32_t>(rows), 1, 1, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(rstdUb, rstdUb, eps, rows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(rstdUb, rstdUb, rows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(rstdUb, rstdUb, rows);
        AscendC::PipeBarrier<PIPE_V>();
        auto brcb = BrcbTmpUb();
        AscendC::Brcb(brcb, rstdUb, 4U, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(xF32, xF32, brcb, 64U, static_cast<uint8_t>(rows), {1, 1, 0, 16, 16, 1});
        AscendC::Mul(xF32[64U], xF32[64U], brcb, 64U, static_cast<uint8_t>(rows), {1, 1, 0, 16, 16, 1});
        AscendC::PipeBarrier<PIPE_V>();
        // Training alternates FP32 inputs. Inference reuses the same input.
        AscendC::Cast(xBf16, xF32, AscendC::RoundMode::CAST_RINT, 64U, static_cast<uint8_t>(rows * 2U), {1, 1, 4, 8});
        if constexpr (SaveKey == 0) {
            AscendC::PipeBarrier<PIPE_V>();
        }
        SyncVecPipe<AscendC::HardEvent::V_MTE3>();
    }

    __aicore__ inline void LoadGHalf(AscendC::LocalTensor<float> dstF32, AscendC::LocalTensor<bfloat16_t> bfTmp,
                                     uint32_t seqId, uint32_t tok0, uint32_t rows, uint32_t hv, uint32_t dOff,
                                     const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        uint64_t gStrideT = 0;
        uint64_t gOff = 0;
        if (t.layout == kLayoutNTD) {
            gStrideT = kHeadDim;
            gOff = (uint64_t(hv) * t.T + tok0) * kHeadDim + dOff;
        } else {
            gStrideT = uint64_t(t.HV) * kHeadDim;
            gOff = ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.S * gStrideT : 0ULL) + uint64_t(tok0) * gStrideT +
                   uint64_t(hv) * kHeadDim + dOff;
        }
        if (__builtin_expect(t.gIsFp32 != 0, true)) {
            StridedLoad2D<float>(dstF32, reinterpret_cast<__gm__ float *>(ptrs.g) + gOff, rows, 64U, gStrideT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
        } else {
            StridedLoad2D<bfloat16_t>(bfTmp, reinterpret_cast<__gm__ bfloat16_t *>(ptrs.g) + gOff, rows, 64U, gStrideT);
            SyncVecPipe<AscendC::HardEvent::MTE2_V>();
            AscendC::Cast(dstF32, bfTmp, AscendC::RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(rows), {1, 1, 8, 4});
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void LoadBeta(AscendC::LocalTensor<float> dstF32, AscendC::LocalTensor<float> f32Tmp,
                                    AscendC::LocalTensor<bfloat16_t> bfTmp, uint32_t seqId, uint32_t tok0,
                                    uint32_t rows, uint32_t hv, const FlashKdaFwdTiling &t, const FlashKdaFwdPtrs &ptrs)
    {
        if (__builtin_expect(rows < kChunk, false)) {
            AscendC::Duplicate<float>(dstF32, 0.0F, kChunk);
            SyncVecPipe<AscendC::HardEvent::V_MTE2>();
        }
        if (__builtin_expect(rows == 0, false))
            return;
        if (t.layout == kLayoutNTD) {
            const uint64_t off = uint64_t(hv) * t.T + tok0;
            if (__builtin_expect(t.betaIsFp32 != 0, true)) {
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
            // Single 2D strided DataCopyPad MTE2 load
            const uint64_t strideT = t.HV;
            const uint64_t baseOff =
                ((t.layout < kLayoutTND) ? uint64_t(seqId) * t.S * strideT : 0ULL) + uint64_t(tok0) * strideT + hv;
            if (__builtin_expect(t.betaIsFp32 != 0, true)) {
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
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t r = 0; r < rows; ++r) {
                    dstF32.SetValue(r, f32Tmp.GetValue(r * 16U));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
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

    __aicore__ inline void StoreHeadMajorF32Half(GM_ADDR dst, AscendC::LocalTensor<float> src, uint32_t seqId,
                                                 uint32_t tok, uint32_t rows, uint32_t hv, uint32_t dOff,
                                                 const FlashKdaFwdTiling &t)
    {
        if (__builtin_expect(rows == 0, false))
            return;
        const uint64_t lenS = (t.layout < kLayoutTND) ? t.S : t.T;
        const uint64_t off =
            (((t.layout < kLayoutTND) ? uint64_t(seqId) * t.HV * lenS : 0ULL) + uint64_t(hv) * lenS + tok) * kHeadDim +
            dOff;
        StridedStore2D<float>(reinterpret_cast<__gm__ float *>(dst) + off, src, rows, 64U, kHeadDim);
    }

    __aicore__ inline void StoreHeadMajorBf16Half(GM_ADDR dst, AscendC::LocalTensor<bfloat16_t> src, uint32_t seqId,
                                                  uint32_t tok, uint32_t rows, uint32_t hv, uint32_t dOff,
                                                  const FlashKdaFwdTiling &t)
    {
        if (__builtin_expect(rows == 0, false))
            return;
        const uint64_t lenS = (t.layout < kLayoutTND) ? t.S : t.T;
        const uint64_t off =
            (((t.layout < kLayoutTND) ? uint64_t(seqId) * t.HV * lenS : 0ULL) + uint64_t(hv) * lenS + tok) * kHeadDim +
            dOff;
        StridedStore2D<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t *>(dst) + off, src, rows, 64U, kHeadDim);
    }

    __aicore__ inline void StoreHeadMajorBf16Full(GM_ADDR dst, AscendC::LocalTensor<bfloat16_t> src, uint32_t seqId,
                                                  uint32_t tok, uint32_t rows, uint32_t hv, const FlashKdaFwdTiling &t)
    {
        if (__builtin_expect(rows == 0, false))
            return;
        const uint64_t lenS = (t.layout < kLayoutTND) ? t.S : t.T;
        const uint64_t off =
            (((t.layout < kLayoutTND) ? uint64_t(seqId) * t.HV * lenS : 0ULL) + uint64_t(hv) * lenS + tok) * kHeadDim;
        StridedStore2D<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t *>(dst) + off, src, rows, kHeadDim, kHeadDim);
    }

    __aicore__ inline void StoreMatrix64Public(GM_ADDR dst, AscendC::LocalTensor<bfloat16_t> src, uint32_t seqId,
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
    float expALog_[2] = {1.0F, 1.0F};
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf_;
    AscendC::LocalTensor<float> ubF32_;
    AscendC::LocalTensor<bfloat16_t> ubBf16_;
};

} // namespace FlashKdaFwdArch22
#endif
