/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef FLASH_GDN_GRAD_ARCH22_VEC_H
#define FLASH_GDN_GRAD_ARCH22_VEC_H

#include "../flash_gdn_grad_common.h"
#include <type_traits>

namespace GDN::FlashBwd::Arch22 {

template <typename GateT, typename BetaT>
class FlashGdnGradVec {
    using Bf16 = bfloat16_t;

    // UB byte offsets (total 184 KiB, all 512B aligned)
    static constexpr uint32_t UB_META          = 0;        // 1024 B (8 x 32 fp32 live chunk meta)
    static constexpr uint32_t UB_AUX_SCAT      = 1024;     // 1024 B (32 x 32B strided scalar IO staging)
    static constexpr uint32_t UB_AUX_A         = 2048;     // 512 B
    static constexpr uint32_t UB_AUX_B         = 2560;     // 512 B
    static constexpr uint32_t UB_AUX_C         = 3072;     // 512 B (glocal / WinSD read)
    static constexpr uint32_t UB_AUX_D         = 3584;     // 512 B (state_dot / key_end)
    static constexpr uint32_t UB_AUX_E         = 4096;     // 512 B (dotA)
    static constexpr uint32_t UB_AUX_F         = 4608;     // 512 B (dotB)
    static constexpr uint32_t UB_AUX_G         = 5120;     // 512 B (dotC)
    static constexpr uint32_t UB_AUX_H         = 5632;     // 512 B (dbwUb / dotCSum)
    static constexpr uint32_t UB_AUX_I         = 6144;     // 512 B (qRstdUb)
    static constexpr uint32_t UB_AUX_J         = 6656;     // 512 B (kRstdUb)
    static constexpr uint32_t UB_RED_WORK      = 7168;     // 1024 B (WholeReduceSum work buffer)
    static constexpr uint32_t UB_BRCB          = 8192;     // 2048 B (4 x 16*8 = 512 fp32 Brcb buffer!)
    static constexpr uint32_t UB_GATHER_OFF    = 10240;    // 512 B  (static uint32_t[32] = {0,32,...,992})
    // Static read-only masks initialized once in Init()
    static constexpr uint32_t UB_MASK_STRICT_L = 10752;    // 4096 B (32x32 r > c)
    static constexpr uint32_t UB_MASK_LE       = 14848;    // 4096 B (32x32 r >= c)
    static constexpr uint32_t UB_MASK_GE       = 18944;    // 4096 B (32x32 r <= c)
    static constexpr uint32_t UB_LAM           = 23040;    // 512 B  (lam[2][32] fp32 in UB)
    // Dynamic 32x32 matrix scratch (UB_MAT32_A + UB_MAT32_B = 8 KiB contiguous temp in Run4EndPair!)
    static constexpr uint32_t UB_MAT32_A       = 23552;    // 4096 B
    static constexpr uint32_t UB_MAT32_B       = 27648;    // 4096 B
    static constexpr uint32_t UB_MAT32_C       = 31744;    // 4096 B
    static constexpr uint32_t UB_MAT32_BF16    = 35840;    // 2048 B
    static constexpr uint32_t UB_MAT32_BF16_B  = 37888;    // 2048 B (2nd 32x32 bf16 buffer)

    // Dual UB-resident half-states for 2-head Ping-Pong in Pass 2 (S) and Pass 3 (dH)!
    static constexpr uint32_t STATE_F32_BYTES  = 32768;    // 64 * 128 * 4B = 32 KiB
    static constexpr uint32_t STATE_BF16_BYTES = 16384;    // 64 * 128 * 2B = 16 KiB
    static constexpr uint32_t UB_STATE_0       = 40960;    // 40 KiB .. 72 KiB
    static constexpr uint32_t UB_STATE_1       = 73728;    // 72 KiB .. 104 KiB
    static constexpr uint32_t UB_WORK_BASE     = 106496;   // 104 KiB .. 184 KiB (80 KiB!)

    // Token-axis work slots (100% disjoint from UB_STATE_0/1!): 6 FP32 (48 KiB) + 8 BF16 (32 KiB) = 80 KiB
    static constexpr uint32_t SLOT_F32_BYTES   = 8192;     // 16 * 128 * 4B
    static constexpr uint32_t SLOT_BF16_BYTES  = 4096;     // 16 * 128 * 2B
    static constexpr uint32_t UB_BF16_BASE     = UB_WORK_BASE + 6 * SLOT_F32_BYTES;

    // State-axis work scratch (100% disjoint from UB_STATE_0/1!): 32 + 32 + 16 = 80 KiB
    static constexpr uint32_t UB_ST_F1         = UB_WORK_BASE;
    static constexpr uint32_t UB_ST_F2         = UB_ST_F1 + STATE_F32_BYTES;
    static constexpr uint32_t UB_ST_BF0        = UB_ST_F2 + STATE_F32_BYTES;

    static_assert(UB_MAT32_BF16_B + 2048 <= UB_STATE_0, "Fixed UB header overflow");
    static_assert(UB_MAT32_A + 8192 == UB_MAT32_C, "MAT32_A+B must be 8KiB contiguous");
    static_assert(UB_BF16_BASE + 8 * SLOT_BF16_BYTES <= UB_TOTAL_BYTES, "Token UB overflow");
    static_assert(UB_ST_BF0 + STATE_BF16_BYTES <= UB_TOTAL_BYTES, "State UB overflow");

    static constexpr float NORM_EPS = 1.0e-6f;

public:
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR dO,
        GM_ADDR dht, GM_ADDR aqk, GM_ADDR akk, GM_ADDR initialState,
        GM_ADDR chunkStates, GM_ADDR vNew, GM_ADDR qg, GM_ADDR kg,
        GM_ADDR gCumsum, GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaSigmoid,
        GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens,
        GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dh0, GM_ADDR dg,
        GM_ADDR dbeta, GM_ADDR dALog, GM_ADDR dBias,
        GM_ADDR workspace, const FlashGdnGradTilingData *__restrict tiling)
    {
        t_ = tiling;
        wsRaw_          = workspace;
        qRaw_           = reinterpret_cast<__gm__ Bf16 *>(q);
        kRaw_           = reinterpret_cast<__gm__ Bf16 *>(k);
        vRaw_           = reinterpret_cast<__gm__ Bf16 *>(v);
        gRaw_           = reinterpret_cast<__gm__ GateT *>(g);
        betaRaw_        = reinterpret_cast<__gm__ BetaT *>(beta);
        dORaw_          = reinterpret_cast<__gm__ Bf16 *>(dO);
        dhtRaw_         = reinterpret_cast<__gm__ float *>(dht);
        aqkRaw_         = reinterpret_cast<__gm__ Bf16 *>(aqk);
        akkRaw_         = reinterpret_cast<__gm__ Bf16 *>(akk);
        initRaw_        = reinterpret_cast<__gm__ float *>(initialState);
        csRaw_          = reinterpret_cast<__gm__ float *>(chunkStates);
        vNewRaw_        = reinterpret_cast<__gm__ Bf16 *>(vNew);
        qgRaw_          = reinterpret_cast<__gm__ Bf16 *>(qg);
        kgRaw_          = reinterpret_cast<__gm__ Bf16 *>(kg);
        gCsRaw_         = reinterpret_cast<__gm__ float *>(gCumsum);
        qRstdRaw_       = reinterpret_cast<__gm__ float *>(qRstd);
        kRstdRaw_       = reinterpret_cast<__gm__ float *>(kRstd);
        bSigRaw_        = reinterpret_cast<__gm__ float *>(betaSigmoid);
        aLogRaw_        = reinterpret_cast<__gm__ float *>(aLog);
        dtBiasRaw_      = reinterpret_cast<__gm__ float *>(dtBias);
        cuRaw_          = reinterpret_cast<__gm__ int64_t *>(cuSeqlens);
        dqRaw_          = reinterpret_cast<__gm__ Bf16 *>(dq);
        dkRaw_          = reinterpret_cast<__gm__ Bf16 *>(dk);
        dvRaw_          = reinterpret_cast<__gm__ Bf16 *>(dv);
        dh0Raw_         = reinterpret_cast<__gm__ float *>(dh0);
        dgRaw_          = reinterpret_cast<__gm__ GateT *>(dg);
        dbetaRaw_       = reinterpret_cast<__gm__ BetaT *>(dbeta);
        dALogRaw_       = reinterpret_cast<__gm__ float *>(dALog);
        dBiasRaw_       = reinterpret_cast<__gm__ float *>(dBias);

        subIdx_ = static_cast<uint32_t>(AscendC::GetSubBlockIdx());
        coreIdx_ = static_cast<uint64_t>(AscendC::GetBlockIdx() / AscendC::GetSubBlockNum());
        ws_.Init(coreIdx_, t_);
        scale_ = BitsToFloat(t_->scaleBits);
        directQK_ = CanDirectReadQK(t_);
        directDO_ = CanDirectReadDO(t_);
        disableL2Stream_ = ((t_->flags & FLAG_IS_VARLEN) == 0ULL) && (t_->seqLen >= 8192ULL);

        pipe_.InitBuffer(ub_, UB_TOTAL_BYTES);
        InitStaticMasks();
    }

    __aicore__ inline void Process()
    {
        const uint32_t K = static_cast<uint32_t>(t_->dimK);
        const uint32_t V = static_cast<uint32_t>(t_->dimV);
        const bool disableRecompute = (t_->flags & FLAG_DISABLE_RECOMPUTE) != 0;
        const bool hasAkk = (t_->flags & FLAG_HAS_AKK) != 0;
        const bool hasAqk = (t_->flags & FLAG_HAS_AQK) != 0;
        const bool hasInitState = (t_->flags & FLAG_HAS_INIT_STATE) != 0;
        const bool hasDht = (t_->flags & FLAG_HAS_DHT) != 0;
        const bool outDh0 = (t_->flags & FLAG_OUT_DH0) != 0;
        const bool outDALog = (t_->flags & FLAG_OUT_DA_LOG) != 0;
        const bool outDBias = (t_->flags & FLAG_OUT_DBIAS) != 0;
        const uint64_t G = t_->groupSize;
        const uint64_t seg = t_->segChunks;

        AscendC::GlobalTensor<int64_t> cuGm;
        if ((t_->flags & FLAG_IS_VARLEN) != 0) {
            cuGm.SetGlobalBuffer(cuRaw_);
        }

        if ((outDALog || outDBias) && subIdx_ == 0) {
            ZeroGlobalRedRow();
        }

        for (uint64_t work = coreIdx_; work < t_->workCount; work += t_->blockDim) {
            const uint64_t seqIdx = work / t_->hk;
            const uint64_t hk = work % t_->hk;
            const SeqMeta seq = ResolveSeq(seqIdx, t_, cuGm);

            if (seq.numChunks == 0) {
                if (outDh0) {
                    for (uint64_t gIdx = 0; gIdx < G; ++gIdx) {
                        const uint64_t hv = hk * G + gIdx;
                        LoadOptionalStateToUb(0, dhtRaw_, seqIdx, hv, K, V, hasDht);
                        StoreStateUbToGm(0, MakeGm(dh0Raw_)[(seqIdx * t_->hv + hv) * K * V], K, V);
                    }
                }
                continue;
            }

            const uint64_t numSegs = (seq.numChunks + seg - 1ULL) / seg;

            if (!disableRecompute) {
                if (numSegs == 1ULL) {
                    const uint32_t winLen = static_cast<uint32_t>(seq.numChunks);
                    const bool p0Cube = !hasAkk || !hasAqk;
                    if (directQK_) {
                        const uint32_t pc0 = (1ULL < G) ? 2U : 1U;
                        PrepareWindowMeta(seq, hk, 0ULL, pc0, 0ULL, winLen, false);
                        if (p0Cube) {
                            WaitCross(FLAG_AIC_TO_AIV_0);
                        }
                    } else {
                        RunPass0(seq, hk, 0ULL, winLen, K, true, true, false, hasAkk, hasAqk);
                    }
                    for (uint64_t pairBegin = 0; pairBegin < G; pairBegin += 2ULL) {
                        const uint32_t pairCount = (pairBegin + 1ULL < G) ? 2U : 1U;
                        float dALogAcc[2] = {0.0f, 0.0f};
                        float dBiasAcc[2] = {0.0f, 0.0f};
                        if (!(directQK_ && pairBegin == 0ULL)) {
                            PrepareWindowMeta(seq, hk, pairBegin, pairCount, 0ULL, winLen, false);
                        }
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            LoadOptionalStateToUb(h, initRaw_, seqIdx, hk * G + pairBegin + h, K, V, hasInitState);
                        }
                        RunPass1FAkk(seq, hk, pairBegin, pairCount, 0ULL, winLen, hasAkk);
                        RunPass1FBody(seq, hk, pairBegin, pairCount, 0ULL, winLen, V, true);
                        RunPass2(seq, pairCount, 0ULL, winLen, K, V, true, true, hasInitState);
                        RunPass1B(seq, hk, pairBegin, pairCount, 0ULL, winLen, V, hasAqk);
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            LoadOptionalStateToUb(h, dhtRaw_, seqIdx, hk * G + pairBegin + h, K, V, hasDht);
                        }
                        RunPass3(seq, hk, pairBegin, pairCount, 0ULL, winLen, K, V, true, hasDht);
                        if (outDh0) {
                            for (uint32_t h = 0; h < pairCount; ++h) {
                                const uint64_t hv = hk * G + pairBegin + h;
                                StoreStateUbToGm(h, MakeGm(dh0Raw_)[(seqIdx * t_->hv + hv) * K * V], K, V);
                            }
                        }
                        RunPass4(seq, hk, pairBegin, pairCount, 0ULL, winLen, K, true, true, hasDht, dALogAcc, dBiasAcc);
                        if ((outDALog || outDBias) && subIdx_ == 0) {
                            for (uint32_t h = 0; h < pairCount; ++h) {
                                AccumGlobalRed(hk * G + pairBegin + h, dALogAcc[h], dBiasAcc[h], outDALog, outDBias);
                            }
                        }
                    }
                } else {
                    for (uint64_t pairBegin = 0; pairBegin < G; pairBegin += 2ULL) {
                        const uint32_t pairCount = (pairBegin + 1ULL < G) ? 2U : 1U;
                        float dALogAcc[2] = {0.0f, 0.0f};
                        float dBiasAcc[2] = {0.0f, 0.0f};
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            LoadOptionalStateToUb(h, initRaw_, seqIdx, hk * G + pairBegin + h, K, V, hasInitState);
                        }
                        for (uint64_t s = 0; s < numSegs; ++s) {
                            const uint64_t cBegin = s * seg;
                            const uint32_t winLen = static_cast<uint32_t>(
                                (cBegin + seg < seq.numChunks) ? seg : (seq.numChunks - cBegin));
                            const bool isLastSeg = (s + 1ULL == numSegs);
                            const bool p0Cube = !hasAkk || (isLastSeg && !hasAqk);
                            if (!isLastSeg) {
                                for (uint32_t h = 0; h < pairCount; ++h) {
                                    StoreStateUbToGm(h, CkptS(h, s), K, V);
                                }
                            }
                            if (directQK_) {
                                PrepareWindowMeta(seq, hk, pairBegin, pairCount, cBegin, winLen, false);
                                if (p0Cube) WaitCross(FLAG_AIC_TO_AIV_0);
                            } else {
                                RunPass0(seq, hk, cBegin, winLen, K, isLastSeg, true, false, hasAkk, hasAqk);
                                PrepareWindowMeta(seq, hk, pairBegin, pairCount, cBegin, winLen, false);
                            }
                            RunPass1FAkk(seq, hk, pairBegin, pairCount, cBegin, winLen, hasAkk);
                            RunPass1FBody(seq, hk, pairBegin, pairCount, cBegin, winLen, V, isLastSeg);
                            RunPass2(seq, pairCount, cBegin, winLen, K, V, (s == 0ULL), isLastSeg, hasInitState);
                        }
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            LoadOptionalStateToUb(h, dhtRaw_, seqIdx, hk * G + pairBegin + h, K, V, hasDht);
                        }
                        for (int64_t s = static_cast<int64_t>(numSegs) - 1; s >= 0; --s) {
                            const uint64_t cBegin = static_cast<uint64_t>(s) * seg;
                            const uint32_t winLen = static_cast<uint32_t>(
                                (cBegin + seg < seq.numChunks) ? seg : (seq.numChunks - cBegin));
                            const bool isLastSeg = (s + 1 == static_cast<int64_t>(numSegs));
                            if (!isLastSeg) {
                                const bool p0Cube = !hasAkk || !hasAqk;
                                for (uint32_t h = 0; h < pairCount; ++h) {
                                    StoreStateUbToGm(h, CkptS(h, numSegs - 1ULL), K, V);
                                    LoadStateGmToUb(h, CkptS(h, static_cast<uint64_t>(s)), K, V);
                                }
                                if (directQK_) {
                                    PrepareWindowMeta(seq, hk, pairBegin, pairCount, cBegin, winLen, false);
                                    if (p0Cube) WaitCross(FLAG_AIC_TO_AIV_0);
                                } else {
                                    RunPass0(seq, hk, cBegin, winLen, K, true, true, false, hasAkk, hasAqk);
                                    PrepareWindowMeta(seq, hk, pairBegin, pairCount, cBegin, winLen, false);
                                }
                                RunPass1FAkk(seq, hk, pairBegin, pairCount, cBegin, winLen, hasAkk);
                                RunPass1FBody(seq, hk, pairBegin, pairCount, cBegin, winLen, V, true);
                                RunPass2(seq, pairCount, cBegin, winLen, K, V, (s == 0), true, hasInitState);
                                for (uint32_t h = 0; h < pairCount; ++h) {
                                    LoadStateGmToUb(h, CkptS(h, numSegs - 1ULL), K, V);
                                }
                            }
                            RunPass1B(seq, hk, pairBegin, pairCount, cBegin, winLen, V, hasAqk);
                            RunPass3(seq, hk, pairBegin, pairCount, cBegin, winLen, K, V, isLastSeg, hasDht);
                            RunPass4(seq, hk, pairBegin, pairCount, cBegin, winLen, K, false, isLastSeg, hasDht, dALogAcc, dBiasAcc);
                        }
                        if (outDh0) {
                            for (uint32_t h = 0; h < pairCount; ++h) {
                                const uint64_t hv = hk * G + pairBegin + h;
                                StoreStateUbToGm(h, MakeGm(dh0Raw_)[(seqIdx * t_->hv + hv) * K * V], K, V);
                            }
                        }
                        if ((outDALog || outDBias) && subIdx_ == 0) {
                            for (uint32_t h = 0; h < pairCount; ++h) {
                                AccumGlobalRed(hk * G + pairBegin + h, dALogAcc[h], dBiasAcc[h], outDALog, outDBias);
                            }
                        }
                    }
                }
            } else {
                for (uint64_t pairBegin = 0; pairBegin < G; pairBegin += 2ULL) {
                    const uint32_t pairCount = (pairBegin + 1ULL < G) ? 2U : 1U;
                    float dALogAcc[2] = {0.0f, 0.0f};
                    float dBiasAcc[2] = {0.0f, 0.0f};
                    for (uint32_t h = 0; h < pairCount; ++h) {
                        LoadOptionalStateToUb(h, dhtRaw_, seqIdx, hk * G + pairBegin + h, K, V, hasDht);
                    }
                    for (int64_t s = static_cast<int64_t>(numSegs) - 1; s >= 0; --s) {
                        const uint64_t cBegin = static_cast<uint64_t>(s) * seg;
                        const uint32_t winLen = static_cast<uint32_t>(
                            (cBegin + seg < seq.numChunks) ? seg : (seq.numChunks - cBegin));
                        const bool isLastSeg = (s + 1 == static_cast<int64_t>(numSegs));
                        RunPass0(seq, hk, cBegin, winLen, K, true, true, true, hasAkk, hasAqk);
                        PrepareWindowMeta(seq, hk, pairBegin, pairCount, cBegin, winLen, true);
                        RunPass1FAkk(seq, hk, pairBegin, pairCount, cBegin, winLen, hasAkk);
                        RunPass1BNoRecomp(seq, hk, pairBegin, pairCount, cBegin, winLen, K, V, hasAqk);
                        RunPass3(seq, hk, pairBegin, pairCount, cBegin, winLen, K, V, isLastSeg, hasDht);
                        RunPass4(seq, hk, pairBegin, pairCount, cBegin, winLen, K, false, isLastSeg, hasDht, dALogAcc, dBiasAcc);
                    }
                    if (outDh0) {
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            const uint64_t hv = hk * G + pairBegin + h;
                            StoreStateUbToGm(h, MakeGm(dh0Raw_)[(seqIdx * t_->hv + hv) * K * V], K, V);
                        }
                    }
                    if ((outDALog || outDBias) && subIdx_ == 0) {
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            AccumGlobalRed(hk * G + pairBegin + h, dALogAcc[h], dBiasAcc[h], outDALog, outDBias);
                        }
                    }
                }
            }
        }

        if (outDALog || outDBias) {
            AscendC::SyncAll<false>();
            if (coreIdx_ == 0 && subIdx_ == 0) {
                FinalizeGlobalRed(outDALog, outDBias);
            }
        }
    }

private:
    template <typename T>
    __aicore__ inline AscendC::GlobalTensor<T> MakeGm(__gm__ T *ptr, bool noL2 = false) const
    {
        AscendC::GlobalTensor<T> gt;
        gt.SetGlobalBuffer(ptr);
        if (noL2) {
            gt.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        return gt;
    }

    // ---- UB Accessors ----
    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> UbSlice(uint32_t byteOff)
    {
        return ub_.template Get<uint8_t>()[byteOff].template ReinterpretCast<T>();
    }
    __aicore__ inline AscendC::LocalTensor<float> StateUb(uint32_t h)
    {
        return UbSlice<float>(h == 0U ? UB_STATE_0 : UB_STATE_1);
    }
    __aicore__ inline AscendC::LocalTensor<float> SlotF32(uint32_t idx)
    {
        return UbSlice<float>(UB_WORK_BASE + idx * SLOT_F32_BYTES);
    }
    __aicore__ inline AscendC::LocalTensor<Bf16> SlotBf16(uint32_t idx)
    {
        return UbSlice<Bf16>(UB_BF16_BASE + idx * SLOT_BF16_BYTES);
    }
    __aicore__ inline AscendC::LocalTensor<float> MetaRowUb(uint32_t row)
    {
        return UbSlice<float>(UB_META)[row * CHUNK_SIZE];
    }
    __aicore__ inline AscendC::LocalTensor<float> MetaHalfUb(uint32_t row, uint32_t rowBegin)
    {
        return UbSlice<float>(UB_META)[row * CHUNK_SIZE + rowBegin];
    }
    __aicore__ inline void SetLam(uint32_t h, uint32_t c, float val)
    {
        UbSlice<float>(UB_LAM).SetValue(h * MAX_SEG_CHUNKS + c, val);
    }
    __aicore__ inline float GetLam(uint32_t h, uint32_t c)
    {
        return UbSlice<float>(UB_LAM).GetValue(h * MAX_SEG_CHUNKS + c);
    }

    __aicore__ __attribute__((noinline)) void InitStaticMasks()
    {
        auto mSL  = UbSlice<float>(UB_MASK_STRICT_L);
        auto mLE  = UbSlice<float>(UB_MASK_LE);
        auto mGE  = UbSlice<float>(UB_MASK_GE);
        auto gOff = UbSlice<uint32_t>(UB_GATHER_OFF);

        AscendC::Duplicate(mSL, 0.0f, CHUNK_SIZE * CHUNK_SIZE);
        AscendC::Duplicate(mLE, 0.0f, CHUNK_SIZE * CHUNK_SIZE);
        AscendC::Duplicate(mGE, 0.0f, CHUNK_SIZE * CHUNK_SIZE);
        Fence<AscendC::HardEvent::V_S>();
        for (uint32_t i = 0; i < CHUNK_SIZE; ++i) {
            gOff.SetValue(i, i * DMA_BLOCK_BYTES);
            mLE.SetValue(i * CHUNK_SIZE + i, 1.0f);
            mGE.SetValue(i * CHUNK_SIZE + i, 1.0f);
            for (uint32_t c = 0; c < i; ++c) {
                mSL.SetValue(i * CHUNK_SIZE + c, 1.0f);
                mLE.SetValue(i * CHUNK_SIZE + c, 1.0f);
            }
            for (uint32_t c = i + 1; c < CHUNK_SIZE; ++c) {
                mGE.SetValue(i * CHUNK_SIZE + c, 1.0f);
            }
        }
        Fence<AscendC::HardEvent::S_V>();
    }

    // ---- GM Workspace Accessors ----
    __aicore__ inline AscendC::GlobalTensor<Bf16> Slot2Bf16(uint32_t slot, uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + slot * SCRATCH_SLOT2_BYTES + off));
    }
    __aicore__ inline AscendC::GlobalTensor<float> Slot2F32(uint32_t slot, uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.scratchBase + slot * SCRATCH_SLOT2_BYTES + off));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P4Bf16(uint32_t slot, uint32_t cSub, uint32_t h, uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.scratchBase + slot * SCRATCH_SLOT2_BYTES + (cSub * 2U + h) * Slot2Off::P4_HEAD_STRIDE + off));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> BatCqBf16(uint32_t idx) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + idx * 4096ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<float> CkptS(uint32_t h, uint64_t s) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + ws_.ckptBase + (static_cast<uint64_t>(h) * ws_.maxCkpt + s) * ws_.stateFp32Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinQ(uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.sharedBase + ws_.offWinQ + c * ws_.chunkKStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinK(uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.sharedBase + ws_.offWinK + c * ws_.chunkKStride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> WinKK(uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.sharedBase + ws_.offWinKK + c * ws_.chunkMatF32Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> WinQK(uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.sharedBase + ws_.offWinQK + c * ws_.chunkMatF32Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> WinQRstd(uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.sharedBase + ws_.offWinQRstd + c * ws_.chunkVecStride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> WinKRstd(uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.sharedBase + ws_.offWinKRstd + c * ws_.chunkVecStride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> WinDQ(uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.sharedBase + ws_.offWinDQ + c * ws_.chunkKF32Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> WinDK(uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.sharedBase + ws_.offWinDK + c * ws_.chunkKF32Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinS(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadS + c * ws_.stateBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinR(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadR + c * ws_.chunkVStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinUP(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadPSDOS + c * ws_.chunkPSDOSStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinPSDOS(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadPSDOS + c * ws_.chunkPSDOSStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinWM(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadWM + c * ws_.chunkKStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinPRDOR(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadPRDOR + c * ws_.chunkPRDORStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinA(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadA + c * ws_.chunkMatBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinD(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadD + c * ws_.chunkMatBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> WinMeta(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadMeta + c * ws_.chunkMetaStride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> WinSD(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadSD + c * ws_.chunkVecStride));
    }

    __aicore__ inline void SyncVToMte2()
    {
        Fence<AscendC::HardEvent::V_MTE2>();
    }
    __aicore__ inline void SyncBeforeMte2()
    {
        Fence<AscendC::HardEvent::V_MTE2>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    // ---- Dual UB-Resident State Helpers ----
    __aicore__ inline void LoadOptionalStateToUb(
        uint32_t h, __gm__ float *optRaw,
        uint64_t seqIdx, uint64_t hv, uint32_t K, uint32_t V, bool present)
    {
        const uint32_t halfK = K / 2;
        const uint32_t rowBegin = subIdx_ * halfK;
        const uint32_t elems = halfK * V;
        auto stUb = StateUb(h);
        if (present) {
            auto optSrc = MakeGm(optRaw);
            SyncBeforeMte2();
            const uint64_t srcOff = (seqIdx * t_->hv + hv) * K * V + rowBegin * V;
            AscendC::DataCopy(stUb, optSrc[srcOff], elems);
            Fence<AscendC::HardEvent::MTE2_V>();
        } else {
            AscendC::Duplicate(stUb, 0.0f, elems);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void LoadStateGmToUb(uint32_t h, AscendC::GlobalTensor<float> src, uint32_t K, uint32_t V)
    {
        const uint32_t halfK = K / 2;
        const uint32_t rowBegin = subIdx_ * halfK;
        const uint32_t elems = halfK * V;
        SyncBeforeMte2();
        AscendC::DataCopy(StateUb(h), src[rowBegin * V], elems);
        Fence<AscendC::HardEvent::MTE2_V>();
    }

    __aicore__ inline void StoreStateUbToGm(uint32_t h, AscendC::GlobalTensor<float> dst, uint32_t K, uint32_t V)
    {
        const uint32_t halfK = K / 2;
        const uint32_t rowBegin = subIdx_ * halfK;
        const uint32_t elems = halfK * V;
        Fence<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(dst[rowBegin * V], StateUb(h), elems);
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void CastStateUbToBf16Gm(uint32_t h, AscendC::GlobalTensor<Bf16> dstBf16, uint32_t K, uint32_t V)
    {
        const uint32_t halfK = K / 2;
        const uint32_t rowBegin = subIdx_ * halfK;
        const uint32_t elems = halfK * V;
        auto bBuf = UbSlice<Bf16>(UB_ST_BF0);
        AscendC::Cast(bBuf, StateUb(h), AscendC::RoundMode::CAST_RINT, elems);
        Fence<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(dstBf16[rowBegin * V], bBuf, elems);
        Fence<AscendC::HardEvent::MTE3_V>();
    }

    __aicore__ inline void CastStateGmF32ToBf16Gm(
        AscendC::GlobalTensor<Bf16> dstBf16, AscendC::GlobalTensor<float> srcF32, uint32_t K, uint32_t V)
    {
        const uint32_t halfK = K / 2;
        const uint32_t rowBegin = subIdx_ * halfK;
        const uint32_t elems = halfK * V;
        auto fBuf = UbSlice<float>(UB_ST_F1);
        auto bBuf = UbSlice<Bf16>(UB_ST_BF0);
        SyncBeforeMte2();
        AscendC::DataCopy(fBuf, srcF32[rowBegin * V], elems);
        Fence<AscendC::HardEvent::MTE2_V>();
        AscendC::Cast(bBuf, fBuf, AscendC::RoundMode::CAST_RINT, elems);
        Fence<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(dstBf16[rowBegin * V], bBuf, elems);
        Fence<AscendC::HardEvent::MTE3_V>();
    }

    // ---- Pure Vector Math Helpers ----
    __aicore__ inline float ScalarExp(float x)
    {
        auto tmp = UbSlice<float>(UB_AUX_D);
        tmp.SetValue(0, x);
        Fence<AscendC::HardEvent::S_V>();
        AscendC::Exp(tmp, tmp, 8);
        Fence<AscendC::HardEvent::V_S>();
        return tmp.GetValue(0);
    }

    __aicore__ inline void VecSigmoid(
        AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src,
        AscendC::LocalTensor<float> tmp, uint32_t count)
    {
        AscendC::Muls(tmp, src, -1.0f, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(tmp, tmp, 80.0f, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(tmp, tmp, -80.0f, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(tmp, tmp, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmp, tmp, 1.0f, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(dst, tmp, count);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void VecSoftplus(
        AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src,
        AscendC::LocalTensor<float> tmpA, AscendC::LocalTensor<float> tmpB, uint32_t count)
    {
        AscendC::Maxs(tmpA, src, 0.0f, count);
        AscendC::Abs(tmpB, src, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(tmpB, tmpB, -1.0f, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(tmpB, tmpB, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmpB, tmpB, 1.0f, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Ln(tmpB, tmpB, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(dst, tmpA, tmpB, count);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BuildCausalDecay32(
        AscendC::LocalTensor<float> dstMat,
        AscendC::LocalTensor<float> gUb,
        uint32_t validTokens, bool strictLower)
    {
        auto negG   = UbSlice<float>(UB_AUX_A);
        auto brc    = UbSlice<float>(UB_BRCB);
        auto maskUb = UbSlice<float>(strictLower ? UB_MASK_STRICT_L : UB_MASK_LE);

        AscendC::Muls(negG, gUb, -1.0f, CHUNK_SIZE);
        AscendC::Brcb(brc, gUb, 4, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(dstMat, negG, brc, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 0, 4, 0, 1});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(dstMat, dstMat, maskUb, CHUNK_SIZE * CHUNK_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(dstMat, dstMat, 80.0f, CHUNK_SIZE * CHUNK_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(dstMat, dstMat, CHUNK_SIZE * CHUNK_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(dstMat, dstMat, maskUb, CHUNK_SIZE * CHUNK_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        if (validTokens < CHUNK_SIZE) {
            AscendC::Duplicate(dstMat[validTokens * CHUNK_SIZE], 0.0f,
                               (CHUNK_SIZE - validTokens) * CHUNK_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    // ---- Feature & Scalar IO Helpers (with Non-Blocking Burst Issue Variants!) ----
    __aicore__ inline void IssueStridedBf16Rows(
        AscendC::LocalTensor<Bf16> dst,
        __gm__ Bf16 *srcRaw, bool noL2,
        uint64_t baseOff, uint64_t bStride, uint64_t tStride, uint64_t hStride, uint64_t dStride,
        uint64_t batch, uint64_t tokBegin, uint64_t headIdx,
        uint32_t validRows, uint32_t D)
    {
        if (validRows == 0) {
            return;
        }
        auto srcGm = MakeGm(srcRaw, noL2);
        const uint64_t rowBase = baseOff + batch * bStride + tokBegin * tStride + headIdx * hStride;
        if (dStride == 1) {
            if (tStride == D) {
                AscendC::DataCopy(dst, srcGm[rowBase], validRows * D);
            } else {
                AscendC::DataCopyExtParams cp{
                    static_cast<uint16_t>(validRows),
                    static_cast<uint32_t>(D * sizeof(Bf16)),
                    static_cast<uint32_t>((tStride - D) * sizeof(Bf16)),
                    0, 0};
                AscendC::DataCopyPadExtParams<Bf16> pad{false, 0, 0, 0};
                AscendC::DataCopyPad(dst, srcGm[rowBase], cp, pad);
            }
        } else {
            Fence<AscendC::HardEvent::V_S>();
            for (uint32_t r = 0; r < validRows; ++r) {
                const uint64_t rOff = rowBase + r * tStride;
                for (uint32_t d = 0; d < D; ++d) {
                    dst.SetValue(r * D + d, srcGm.GetValue(rOff + d * dStride));
                }
            }
            Fence<AscendC::HardEvent::S_V>();
        }
    }

    __aicore__ inline void LoadStridedBf16Rows(
        AscendC::LocalTensor<Bf16> dst,
        __gm__ Bf16 *srcRaw, bool noL2,
        uint64_t baseOff, uint64_t bStride, uint64_t tStride, uint64_t hStride, uint64_t dStride,
        uint64_t batch, uint64_t tokBegin, uint64_t headIdx,
        uint32_t validRows, uint32_t D)
    {
        if (validRows < HALF_CHUNK) {
            AscendC::Duplicate(dst, Bf16(0), HALF_CHUNK * D);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (validRows == 0) {
            return;
        }
        if (dStride == 1) {
            SyncBeforeMte2();
            IssueStridedBf16Rows(dst, srcRaw, noL2, baseOff, bStride, tStride, hStride, dStride,
                                 batch, tokBegin, headIdx, validRows, D);
            Fence<AscendC::HardEvent::MTE2_V>();
        } else {
            IssueStridedBf16Rows(dst, srcRaw, noL2, baseOff, bStride, tStride, hStride, dStride,
                                 batch, tokBegin, headIdx, validRows, D);
        }
    }

    __aicore__ inline void IssueContigFeatRows(
        AscendC::LocalTensor<Bf16> dst,
        __gm__ Bf16 *srcRaw, bool noL2,
        const SeqMeta &seq, uint64_t tokLocal, uint64_t headIdx, uint64_t numHeads,
        uint32_t validRows, uint32_t D)
    {
        if (validRows == 0) {
            return;
        }
        auto srcGm = MakeGm(srcRaw, noL2);
        if (t_->layoutCode == LAYOUT_BNSD) {
            const uint64_t off = ((seq.batch * numHeads + headIdx) * t_->seqLen + seq.seqStart + tokLocal) * D;
            AscendC::DataCopy(dst, srcGm[off], validRows * D);
        } else {
            const uint64_t off = ((seq.batch * t_->seqLen + seq.seqStart + tokLocal) * numHeads + headIdx) * D;
            AscendC::DataCopyExtParams cp{
                static_cast<uint16_t>(validRows),
                static_cast<uint32_t>(D * sizeof(Bf16)),
                static_cast<uint32_t>((numHeads - 1ULL) * D * sizeof(Bf16)),
                0, 0};
            AscendC::DataCopyPadExtParams<Bf16> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(dst, srcGm[off], cp, pad);
        }
    }

    __aicore__ inline void LoadContigFeatRows(
        AscendC::LocalTensor<Bf16> dst,
        __gm__ Bf16 *srcRaw, bool noL2,
        const SeqMeta &seq, uint64_t tokLocal, uint64_t headIdx, uint64_t numHeads,
        uint32_t validRows, uint32_t D)
    {
        if (validRows < HALF_CHUNK) {
            AscendC::Duplicate(dst, Bf16(0), HALF_CHUNK * D);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (validRows == 0) {
            return;
        }
        SyncBeforeMte2();
        IssueContigFeatRows(dst, srcRaw, noL2, seq, tokLocal, headIdx, numHeads, validRows, D);
        Fence<AscendC::HardEvent::MTE2_V>();
    }

    __aicore__ inline void IssueStoreContigFeatRows(
        __gm__ Bf16 *dstRaw,
        AscendC::LocalTensor<Bf16> src,
        const SeqMeta &seq, uint64_t tokLocal, uint64_t headIdx, uint64_t numHeads,
        uint32_t validRows, uint32_t D)
    {
        if (validRows == 0) {
            return;
        }
        auto dstGm = MakeGm(dstRaw);
        if (t_->layoutCode == LAYOUT_BNSD) {
            const uint64_t off = ((seq.batch * numHeads + headIdx) * t_->seqLen + seq.seqStart + tokLocal) * D;
            AscendC::DataCopy(dstGm[off], src, validRows * D);
        } else {
            const uint64_t off = ((seq.batch * t_->seqLen + seq.seqStart + tokLocal) * numHeads + headIdx) * D;
            AscendC::DataCopyExtParams cp{
                static_cast<uint16_t>(validRows),
                static_cast<uint32_t>(D * sizeof(Bf16)),
                0,
                static_cast<uint32_t>((numHeads - 1ULL) * D * sizeof(Bf16)),
                0};
            AscendC::DataCopyPad(dstGm[off], src, cp);
        }
    }

    __aicore__ inline void StoreContigFeatRows(
        __gm__ Bf16 *dstRaw,
        AscendC::LocalTensor<Bf16> src,
        const SeqMeta &seq, uint64_t tokLocal, uint64_t headIdx, uint64_t numHeads,
        uint32_t validRows, uint32_t D)
    {
        if (validRows == 0) {
            return;
        }
        Fence<AscendC::HardEvent::V_MTE3>();
        IssueStoreContigFeatRows(dstRaw, src, seq, tokLocal, headIdx, numHeads, validRows, D);
        Fence<AscendC::HardEvent::MTE3_V>();
    }

    template <typename T>
    __aicore__ inline void LoadScalarChunk(
        AscendC::LocalTensor<float> dstF32,
        __gm__ T *srcRaw,
        const SeqMeta &seq, uint64_t chunkTok, uint64_t hv, uint32_t validTokens)
    {
        if (validTokens == 0) {
            AscendC::Duplicate(dstF32, 0.0f, CHUNK_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        auto srcGm = MakeGm(srcRaw);
        auto tmp = UbSlice<T>(UB_AUX_A);
        if (t_->layoutCode == LAYOUT_BNSD) {
            const uint64_t off = (seq.batch * t_->hv + hv) * t_->seqLen + seq.seqStart + chunkTok;
            SyncBeforeMte2();
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(validTokens * sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<T> pad{true, 0, 0, 0};
            AscendC::DataCopyPad(tmp, srcGm[off], cp, pad);
            Fence<AscendC::HardEvent::MTE2_V>();
            if constexpr (std::is_same_v<T, float>) {
                AscendC::DataCopy(dstF32, tmp, CHUNK_SIZE);
            } else {
                AscendC::Cast(dstF32, tmp, AscendC::RoundMode::CAST_NONE, CHUNK_SIZE);
            }
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            auto scat = UbSlice<T>(UB_AUX_SCAT);
            const uint64_t base = (seq.batch * t_->seqLen + seq.seqStart + chunkTok) * t_->hv + hv;
            SyncBeforeMte2();
            AscendC::DataCopyExtParams cp{
                static_cast<uint16_t>(validTokens),
                static_cast<uint32_t>(sizeof(T)),
                static_cast<uint32_t>((t_->hv - 1ULL) * sizeof(T)),
                0, 0};
            AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(scat, srcGm[base], cp, pad);
            Fence<AscendC::HardEvent::MTE2_V>();
            auto offUb = UbSlice<uint32_t>(UB_GATHER_OFF);
            if constexpr (std::is_same_v<T, float>) {
                AscendC::Gather(dstF32, scat, offUb, 0U, CHUNK_SIZE);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                auto tmpU16  = tmp.template ReinterpretCast<uint16_t>();
                auto scatU16 = scat.template ReinterpretCast<uint16_t>();
                AscendC::Gather(tmpU16, scatU16, offUb, 0U, CHUNK_SIZE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(dstF32, tmp, AscendC::RoundMode::CAST_NONE, CHUNK_SIZE);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        if (validTokens < CHUNK_SIZE) {
            Fence<AscendC::HardEvent::V_S>();
            for (uint32_t i = validTokens; i < CHUNK_SIZE; ++i) {
                dstF32.SetValue(i, 0.0f);
            }
            Fence<AscendC::HardEvent::S_V>();
        }
    }

    template <typename T>
    __aicore__ inline void PrepScalarStore(
        AscendC::LocalTensor<float> srcF32, uint32_t count)
    {
        auto tmp = UbSlice<T>(UB_AUX_A);
        if constexpr (!std::is_same_v<T, float>) {
            AscendC::Cast(tmp, srcF32, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (t_->layoutCode != LAYOUT_BNSD) {
            auto scat = UbSlice<T>(UB_AUX_SCAT);
            const uint8_t reps = static_cast<uint8_t>((count + 7U) / 8U);
            if constexpr (std::is_same_v<T, float>) {
                AscendC::Brcb(scat, srcF32, reps, {1, 8});
            } else {
                auto scatU16 = scat.template ReinterpretCast<uint16_t>();
                auto tmpU16  = tmp.template ReinterpretCast<uint16_t>();
                AscendC::Brcb(scatU16, tmpU16, reps, {1, 8});
            }
        }
    }

    template <typename T>
    __aicore__ inline void IssueScalarStore(
        __gm__ T *dstRaw, AscendC::LocalTensor<float> srcF32,
        const SeqMeta &seq, uint64_t tokLocal, uint64_t hv, uint32_t count)
    {
        if (count == 0) {
            return;
        }
        auto dstGm = MakeGm(dstRaw);
        if (t_->layoutCode == LAYOUT_BNSD) {
            const uint64_t off = (seq.batch * t_->hv + hv) * t_->seqLen + seq.seqStart + tokLocal;
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            if constexpr (std::is_same_v<T, float>) {
                AscendC::DataCopyPad(dstGm[off], srcF32, cp);
            } else {
                AscendC::DataCopyPad(dstGm[off], UbSlice<T>(UB_AUX_A), cp);
            }
        } else {
            const uint64_t base = (seq.batch * t_->seqLen + seq.seqStart + tokLocal) * t_->hv + hv;
            AscendC::DataCopyExtParams cp{
                static_cast<uint16_t>(count),
                static_cast<uint32_t>(sizeof(T)),
                0,
                static_cast<uint32_t>((t_->hv - 1ULL) * sizeof(T)),
                0};
            AscendC::DataCopyPad(dstGm[base], UbSlice<T>(UB_AUX_SCAT), cp);
        }
    }

    template <typename T>
    __aicore__ inline void StoreScalarRange(
        __gm__ T *dstRaw,
        AscendC::LocalTensor<float> srcF32,
        const SeqMeta &seq, uint64_t tokLocal, uint64_t hv, uint32_t count)
    {
        if (count == 0) {
            return;
        }
        PrepScalarStore<T>(srcF32, count);
        Fence<AscendC::HardEvent::V_MTE3>();
        IssueScalarStore<T>(dstRaw, srcF32, seq, tokLocal, hv, count);
        Fence<AscendC::HardEvent::MTE3_V>();
    }

    // ---- Fast Pure-Vector Row Operations (128->64 Fold RowDotF32 = 2.5x faster!) ----
    __aicore__ inline void RowDotF32(
        AscendC::LocalTensor<float> outDots,
        AscendC::LocalTensor<float> a,
        AscendC::LocalTensor<float> b,
        AscendC::LocalTensor<float> prodTmp,
        uint32_t validRows, uint32_t D)
    {
        if (validRows == 0) {
            return;
        }
        AscendC::Mul(prodTmp, a, b, validRows * D);
        AscendC::PipeBarrier<PIPE_V>();
        const uint8_t repStride = static_cast<uint8_t>(D / 8);
        if (D <= 64) {
            AscendC::WholeReduceSum(outDots, prodTmp, D, validRows, 1, 1, repStride);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            // Fold [0..63] += [64..D-1] in ONE single Add instruction, then ONE WholeReduceSum!
            AscendC::Add(prodTmp, prodTmp, prodTmp[64], D - 64, validRows, {1, 1, 1, repStride, repStride, repStride});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(outDots, prodTmp, 64, validRows, 1, 1, repStride);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void RowScaleFromBrc(
        AscendC::LocalTensor<float> dst,
        AscendC::LocalTensor<float> src,
        AscendC::LocalTensor<float> brc,
        uint32_t validRows, uint32_t D)
    {
        const uint8_t repStride = static_cast<uint8_t>(D / 8);
        if (D <= 64) {
            AscendC::Mul(dst, src, brc, D, validRows, {1, 1, 0, repStride, repStride, 1});
        } else {
            AscendC::Mul(dst, src, brc, 64, validRows, {1, 1, 0, repStride, repStride, 1});
            AscendC::Mul(dst[64], src[64], brc, D - 64, validRows, {1, 1, 0, repStride, repStride, 1});
        }
    }

    __aicore__ inline void RowScaleUbF32(
        AscendC::LocalTensor<float> dst,
        AscendC::LocalTensor<float> src,
        AscendC::LocalTensor<float> scalesUb,
        uint32_t validRows, uint32_t D)
    {
        if (validRows == 0) {
            return;
        }
        auto brc = UbSlice<float>(UB_BRCB);
        AscendC::Brcb(brc, scalesUb, static_cast<uint8_t>((validRows + 7) / 8), {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        RowScaleFromBrc(dst, src, brc, validRows, D);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RowAxpyUbF32(
        AscendC::LocalTensor<float> dst,
        AscendC::LocalTensor<float> src,
        AscendC::LocalTensor<float> scalesUb,
        AscendC::LocalTensor<float> tmp,
        uint32_t validRows, uint32_t D)
    {
        if (validRows == 0) {
            return;
        }
        RowScaleUbF32(tmp, src, scalesUb, validRows, D);
        AscendC::Add(dst, dst, tmp, validRows * D);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // ---- Hoisted Window Meta Prep (parallel AIV0 even / AIV1 odd) ----
    __aicore__ __attribute__((noinline)) void PrepareWindowMeta(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t winLen, bool disableRecompute)
    {
        const bool useGate    = (t_->flags & FLAG_USE_GATE) != 0;
        const bool hasBias    = (t_->flags & FLAG_HAS_DT_BIAS) != 0;
        const bool useBetaSig = (t_->flags & FLAG_USE_BETA_SIGMOID) != 0;
        const bool negEig     = (t_->flags & FLAG_ALLOW_NEG_EIGVAL) != 0;
        const float bFactor   = (useBetaSig && negEig) ? 2.0f : 1.0f;

        auto gCsUb    = MetaRowUb(MetaRow::G_CUMSUM);
        auto gammaUb  = MetaRowUb(MetaRow::GAMMA);
        auto rDecayUb = MetaRowUb(MetaRow::R_DECAY);
        auto bEffUb   = MetaRowUb(MetaRow::BETA_EFF);
        auto gStepUb  = MetaRowUb(MetaRow::G_STEP);
        auto dgGateUb = MetaRowUb(MetaRow::DG_GATE);
        auto dbActUb  = MetaRowUb(MetaRow::DB_ACT);
        auto dbWrUb   = MetaRowUb(MetaRow::DB_WRITE);

        auto rawG = SlotF32(0);
        auto rawB = SlotF32(1);
        auto tmp0 = SlotF32(2);
        auto tmp1 = SlotF32(3);
        auto matA = UbSlice<float>(UB_MAT32_A);

        auto aLogGm   = MakeGm(aLogRaw_);
        auto dtBiasGm = MakeGm(dtBiasRaw_);

        for (uint32_t h = 0; h < pairCount; ++h) {
            const uint64_t hv = hk * t_->groupSize + pairBegin + h;
            const float rate    = useGate ? (-ScalarExp(aLogGm.GetValue(hv))) : 1.0f;
            const float biasVal = (useGate && hasBias) ? dtBiasGm.GetValue(hv) : 0.0f;

            for (uint32_t c = subIdx_; c < winLen; c += 2U) {
                const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
                const uint32_t validTokens =
                    (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;

                LoadScalarChunk<GateT>(rawG, gRaw_, seq, chunkTok, hv, validTokens);
                LoadScalarChunk<BetaT>(rawB, betaRaw_, seq, chunkTok, hv, validTokens);

                if (useGate) {
                    if (hasBias) {
                        AscendC::Adds(rawG, rawG, biasVal, CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    VecSoftplus(gStepUb, rawG, tmp0, tmp1, CHUNK_SIZE);
                    AscendC::Muls(gStepUb, gStepUb, rate, CHUNK_SIZE);
                    VecSigmoid(dgGateUb, rawG, tmp0, CHUNK_SIZE);
                    AscendC::Muls(dgGateUb, dgGateUb, rate, CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::DataCopy(gStepUb, rawG, CHUNK_SIZE);
                    AscendC::Duplicate(dgGateUb, 1.0f, CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                if (disableRecompute) {
                    LoadScalarChunk<float>(gCsUb, gCsRaw_, seq, chunkTok, hv, validTokens);
                    LoadScalarChunk<float>(bEffUb, bSigRaw_, seq, chunkTok, hv, validTokens);
                    if (useBetaSig) {
                        AscendC::Muls(tmp0, bEffUb, -1.0f, CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(tmp0, tmp0, 1.0f, CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(dbActUb, bEffUb, tmp0, CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (negEig) {
                            AscendC::Muls(bEffUb, bEffUb, bFactor, CHUNK_SIZE);
                            AscendC::Muls(dbActUb, dbActUb, bFactor, CHUNK_SIZE);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    } else {
                        AscendC::Duplicate(dbActUb, 1.0f, CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                } else {
                    if (useBetaSig) {
                        VecSigmoid(bEffUb, rawB, tmp0, CHUNK_SIZE);
                        AscendC::Muls(tmp0, bEffUb, -1.0f, CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(tmp0, tmp0, 1.0f, CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(dbActUb, bEffUb, tmp0, CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (negEig) {
                            AscendC::Muls(bEffUb, bEffUb, bFactor, CHUNK_SIZE);
                            AscendC::Muls(dbActUb, dbActUb, bFactor, CHUNK_SIZE);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    } else {
                        AscendC::DataCopy(bEffUb, rawB, CHUNK_SIZE);
                        AscendC::Duplicate(dbActUb, 1.0f, CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }

                if (validTokens < CHUNK_SIZE) {
                    Fence<AscendC::HardEvent::V_S>();
                    for (uint32_t i = validTokens; i < CHUNK_SIZE; ++i) {
                        gStepUb.SetValue(i, 0.0f);
                        dgGateUb.SetValue(i, 0.0f);
                        bEffUb.SetValue(i, 0.0f);
                        dbActUb.SetValue(i, 0.0f);
                        if (disableRecompute) gCsUb.SetValue(i, 0.0f);
                    }
                    Fence<AscendC::HardEvent::S_V>();
                }

                if (!disableRecompute) {
                    AscendC::Mul(matA, UbSlice<float>(UB_MASK_LE), gStepUb, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 1, 4, 4, 0});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(gCsUb, matA, CHUNK_SIZE, CHUNK_SIZE, 1, 1, 4);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                Fence<AscendC::HardEvent::V_S>();
                const float gLast = (validTokens > 0) ? gCsUb.GetValue(validTokens - 1) : 0.0f;
                if (validTokens < CHUNK_SIZE) {
                    for (uint32_t i = validTokens; i < CHUNK_SIZE; ++i) {
                        gCsUb.SetValue(i, 0.0f);
                    }
                    Fence<AscendC::HardEvent::S_V>();
                }

                AscendC::Exp(gammaUb, gCsUb, CHUNK_SIZE);
                AscendC::Muls(rDecayUb, gCsUb, -1.0f, CHUNK_SIZE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(rDecayUb, rDecayUb, gLast, CHUNK_SIZE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(rDecayUb, rDecayUb, CHUNK_SIZE);
                AscendC::Duplicate(dbWrUb, 0.0f, CHUNK_SIZE);
                AscendC::PipeBarrier<PIPE_V>();

                if (validTokens < CHUNK_SIZE) {
                    Fence<AscendC::HardEvent::V_S>();
                    for (uint32_t i = validTokens; i < CHUNK_SIZE; ++i) {
                        gammaUb.SetValue(i, 0.0f);
                        rDecayUb.SetValue(i, 0.0f);
                    }
                    Fence<AscendC::HardEvent::S_V>();
                }

                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(WinMeta(h, c), UbSlice<float>(UB_META), MetaRow::CHUNK_ELEMS);
                Fence<AscendC::HardEvent::MTE3_V>();
            }
        }
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        SyncAivSubBlocks();
    }

    __aicore__ inline float LoadChunkMeta(uint32_t h, uint32_t localC, uint32_t validTokens)
    {
        auto metaUb = UbSlice<float>(UB_META);
        SyncBeforeMte2();
        AscendC::DataCopy(metaUb, WinMeta(h, localC), MetaRow::CHUNK_ELEMS);
        Fence<AscendC::HardEvent::MTE2_S>();
        Fence<AscendC::HardEvent::MTE2_V>();
        return (validTokens > 0) ? MetaRowUb(MetaRow::GAMMA).GetValue(validTokens - 1) : 1.0f;
    }

    __aicore__ inline void LoadAndNormalizeOne(
        __gm__ Bf16 *srcRaw,
        uint64_t baseOff, uint64_t bStride, uint64_t tStride, uint64_t hStride, uint64_t dStride,
        const SeqMeta &seq, uint64_t chunkTok, uint64_t hk, uint32_t validTokens, uint32_t K,
        bool doL2, AscendC::GlobalTensor<Bf16> dstHatGm, AscendC::GlobalTensor<float> dstRstdGm)
    {
        const uint32_t rowBegin = subIdx_ * HALF_CHUNK;
        const uint32_t validRows =
            (validTokens > rowBegin)
                ? ((validTokens - rowBegin) < HALF_CHUNK ? (validTokens - rowBegin) : HALF_CHUNK)
                : 0U;

        auto xBf16 = SlotBf16(0);
        LoadStridedBf16Rows(xBf16, srcRaw, disableL2Stream_, baseOff, bStride, tStride, hStride, dStride,
                            seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows, K);
        if (doL2 && validRows > 0) {
            auto xF32   = SlotF32(0);
            auto sqF32  = SlotF32(1);
            auto rstdUb = UbSlice<float>(UB_AUX_I);
            AscendC::Cast(xF32, xBf16, AscendC::RoundMode::CAST_NONE, validRows * K);
            AscendC::PipeBarrier<PIPE_V>();
            RowDotF32(rstdUb, xF32, xF32, sqF32, validRows, K);
            AscendC::Adds(rstdUb, rstdUb, NORM_EPS, HALF_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Rsqrt(rstdUb, rstdUb, HALF_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            RowScaleUbF32(xF32, xF32, rstdUb, validRows, K);
            AscendC::Cast(xBf16, xF32, AscendC::RoundMode::CAST_RINT, validRows * K);
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(dstRstdGm[rowBegin], rstdUb, HALF_CHUNK);
        } else {
            Fence<AscendC::HardEvent::V_MTE3>();
        }
        AscendC::DataCopy(dstHatGm[rowBegin * K], xBf16, HALF_CHUNK * K);
        Fence<AscendC::HardEvent::MTE3_V>();
    }

    // ---- PASS 0 (Non-Direct Path) ----
    __aicore__ __attribute__((noinline)) void RunPass0(
        const SeqMeta &seq, uint64_t hk, uint64_t cBegin, uint32_t winLen, uint32_t K,
        bool needQ, bool needK, bool disableRecompute, bool hasAkk, bool hasAqk)
    {
        const bool doL2 = (t_->flags & FLAG_USE_QK_L2NORM) != 0;
        const bool doCube = (needK && !hasAkk) || (needQ && !hasAqk);
        const uint32_t rowBegin = subIdx_ * HALF_CHUNK;

        for (uint32_t c = 0; c < winLen; ++c) {
            const uint32_t s = c & 1U;
            const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
            const uint32_t validRows =
                (validTokens > rowBegin)
                    ? ((validTokens - rowBegin) < HALF_CHUNK ? (validTokens - rowBegin) : HALF_CHUNK)
                    : 0U;

            if (disableRecompute) {
                auto xBf = SlotBf16(0);
                if (needK) {
                    LoadContigFeatRows(xBf, kgRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows, K);
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(WinK(c)[rowBegin * K], xBf, HALF_CHUNK * K);
                    Fence<AscendC::HardEvent::MTE3_V>();
                }
                if (needQ) {
                    LoadContigFeatRows(xBf, qgRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows, K);
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(WinQ(c)[rowBegin * K], xBf, HALF_CHUNK * K);
                    Fence<AscendC::HardEvent::MTE3_V>();
                }
                if (doL2 && validRows > 0) {
                    const uint64_t rOff = (seq.batch * t_->hk + hk) * t_->seqLen + seq.seqStart + chunkTok + rowBegin;
                    auto qR = UbSlice<float>(UB_AUX_I);
                    auto kR = UbSlice<float>(UB_AUX_J);
                    auto qRstdGm = MakeGm(qRstdRaw_);
                    auto kRstdGm = MakeGm(kRstdRaw_);
                    SyncBeforeMte2();
                    AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(validRows * sizeof(float)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<float> pad{true, 0, 0, 0};
                    AscendC::DataCopyPad(qR, qRstdGm[rOff], cp, pad);
                    AscendC::DataCopyPad(kR, kRstdGm[rOff], cp, pad);
                    Fence<AscendC::HardEvent::MTE2_MTE3>();
                    AscendC::DataCopy(WinQRstd(c)[rowBegin], qR, HALF_CHUNK);
                    AscendC::DataCopy(WinKRstd(c)[rowBegin], kR, HALF_CHUNK);
                    Fence<AscendC::HardEvent::MTE3_V>();
                }
            } else {
                if (needK) {
                    LoadAndNormalizeOne(kRaw_, t_->kOffset, t_->kBatchStride, t_->kTokenStride,
                                        t_->kHeadStride, t_->kDimStride,
                                        seq, chunkTok, hk, validTokens, K, doL2, WinK(c), WinKRstd(c));
                }
                if (needQ) {
                    LoadAndNormalizeOne(qRaw_, t_->qOffset, t_->qBatchStride, t_->qTokenStride,
                                        t_->qHeadStride, t_->qDimStride,
                                        seq, chunkTok, hk, validTokens, K, doL2, WinQ(c), WinQRstd(c));
                }
            }

            if (doCube) {
                NotifyCross<PIPE_MTE3>(FlagAivToAic(s));
                if (c > 0U) {
                    WaitCross(FlagAicToAiv(s ^ 1U));
                }
            }
        }
        if (doCube && winLen > 0U) {
            WaitCross(FlagAicToAiv((winLen - 1U) & 1U));
        }
    }

    // ---- PASS 1F-A: Pure-AIV 2-Chunk Interleaved 32x32 Triangular Gauss-Jordan (2x fewer barriers!) ----
    __aicore__ __attribute__((noinline)) void RunPass1FAkk(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t winLen, bool hasAkk)
    {
        if (hasAkk) {
            auto akkGm = MakeGm(akkRaw_);
            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint64_t hv = hk * t_->groupSize + pairBegin + h;
                for (uint32_t c = subIdx_; c < winLen; c += 2U) {
                    const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
                    const uint32_t validTokens =
                        (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
                    auto aBf16 = UbSlice<Bf16>(UB_MAT32_BF16);
                    if (validTokens < CHUNK_SIZE) {
                        AscendC::Duplicate(aBf16, Bf16(0), CHUNK_SIZE * CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if (validTokens > 0) {
                        const uint64_t off = ((seq.batch * t_->hv + hv) * t_->seqLen + seq.seqStart + chunkTok) * CHUNK_SIZE;
                        SyncBeforeMte2();
                        AscendC::DataCopy(aBf16, akkGm[off], validTokens * CHUNK_SIZE);
                        Fence<AscendC::HardEvent::MTE2_V>();
                    }
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(WinA(h, c), aBf16, CHUNK_SIZE * CHUNK_SIZE);
                    Fence<AscendC::HardEvent::MTE3_V>();
                }
            }
            Fence<AscendC::HardEvent::MTE3_MTE2>();
            SyncAivSubBlocks();
            return;
        }

        // Derive I_32 and STRICT_U once in scratch slots (disjoint from UB_STATE_0/1)
        auto strictU = SlotF32(0); // 1024 floats at offset 0 of 8 KiB slot 0
        auto eye32   = SlotF32(0)[1024]; // 1024 floats at offset 4 KiB of 8 KiB slot 0
        AscendC::Sub(eye32, UbSlice<float>(UB_MASK_LE), UbSlice<float>(UB_MASK_STRICT_L), CHUNK_SIZE * CHUNK_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(strictU, UbSlice<float>(UB_MASK_GE), eye32, CHUNK_SIZE * CHUNK_SIZE);
        AscendC::PipeBarrier<PIPE_V>();

        // Chunk 0 buffers in UB_MAT32_A/B/C; Chunk 1 buffers in SlotF32(1..2)
        auto kk0  = UbSlice<float>(UB_MAT32_A);
        auto lT0  = UbSlice<float>(UB_MAT32_B);
        auto a0   = UbSlice<float>(UB_MAT32_C);
        auto kk1  = SlotF32(1);         // 4 KiB
        auto lT1  = SlotF32(1)[1024];   // 4 KiB
        auto a1   = SlotF32(2);         // 4 KiB
        auto tmp1 = SlotF32(2)[1024];   // 4 KiB
        auto aBf0 = UbSlice<Bf16>(UB_MAT32_BF16);
        auto aBf1 = UbSlice<Bf16>(UB_MAT32_BF16_B);

        auto g0   = UbSlice<float>(UB_AUX_E);
        auto b0   = UbSlice<float>(UB_AUX_F);
        auto g1   = UbSlice<float>(UB_AUX_G);
        auto b1   = UbSlice<float>(UB_AUX_H);
        auto negG0 = UbSlice<float>(UB_AUX_A);
        auto negG1 = UbSlice<float>(UB_AUX_B);
        auto brc0  = UbSlice<float>(UB_BRCB);       // 256 floats (1024 B)
        auto brc1  = UbSlice<float>(UB_BRCB)[256];  // 256 floats (1024 B)

        for (uint32_t h = 0; h < pairCount; ++h) {
            for (uint32_t c0 = subIdx_; c0 < winLen; c0 += 4U) {
                const uint32_t c1 = c0 + 2U;
                const bool hasTwo = (c1 < winLen);
                const uint64_t tok0 = (cBegin + c0) * CHUNK_SIZE;
                const uint32_t vt0 = (seq.seqLen - tok0 < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - tok0) : CHUNK_SIZE;
                const uint32_t vt1 = hasTwo
                    ? (((seq.seqLen - (cBegin + c1) * CHUNK_SIZE) < CHUNK_SIZE)
                        ? static_cast<uint32_t>(seq.seqLen - (cBegin + c1) * CHUNK_SIZE) : CHUNK_SIZE)
                    : 0U;

                if (hasTwo && vt0 == CHUNK_SIZE && vt1 == CHUNK_SIZE) {
                    // Fast 2-chunk interleaved path: halves PipeBarrier<PIPE_V>()!
                    SyncBeforeMte2();
                    AscendC::DataCopy(kk0, WinKK(c0), CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::DataCopy(kk1, WinKK(c1), CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::DataCopy(g0, WinMeta(h, c0)[MetaRow::G_CUMSUM * CHUNK_SIZE], CHUNK_SIZE);
                    AscendC::DataCopy(b0, WinMeta(h, c0)[MetaRow::BETA_EFF * CHUNK_SIZE], CHUNK_SIZE);
                    AscendC::DataCopy(g1, WinMeta(h, c1)[MetaRow::G_CUMSUM * CHUNK_SIZE], CHUNK_SIZE);
                    AscendC::DataCopy(b1, WinMeta(h, c1)[MetaRow::BETA_EFF * CHUNK_SIZE], CHUNK_SIZE);
                    AscendC::DataCopy(a0, eye32, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::DataCopy(a1, eye32, CHUNK_SIZE * CHUNK_SIZE);
                    Fence<AscendC::HardEvent::MTE2_V>();

                    AscendC::Muls(negG0, g0, -1.0f, CHUNK_SIZE);
                    AscendC::Muls(negG1, g1, -1.0f, CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(brc0, negG0, 4, {1, 8});
                    AscendC::Brcb(brc1, negG1, 4, {1, 8});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(lT0, g0, brc0, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 0, 4, 0, 1});
                    AscendC::Add(lT1, g1, brc1, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 0, 4, 0, 1});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(lT0, lT0, strictU, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::Mul(lT1, lT1, strictU, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(lT0, lT0, 80.0f, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::Mins(lT1, lT1, 80.0f, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(lT0, lT0, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::Exp(lT1, lT1, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(lT0, lT0, strictU, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::Mul(lT1, lT1, strictU, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(lT0, lT0, kk0, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::Mul(lT1, lT1, kk1, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(lT0, lT0, b0, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 1, 4, 4, 0});
                    AscendC::Mul(lT1, lT1, b1, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 1, 4, 4, 0});
                    AscendC::PipeBarrier<PIPE_V>();

                    auto tmp0 = kk0;
                    for (uint32_t k = 0; k + 1U < CHUNK_SIZE; ++k) {
                        const uint32_t rStart = k + 1U;
                        const uint32_t remRows = CHUNK_SIZE - rStart;
                        AscendC::Brcb(brc0, lT0[k * CHUNK_SIZE], 4, {1, 8});
                        AscendC::Brcb(brc1, lT1[k * CHUNK_SIZE], 4, {1, 8});
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(tmp0, a0[k * CHUNK_SIZE], brc0[rStart * 8U], CHUNK_SIZE, remRows, {1, 1, 0, 4, 0, 1});
                        AscendC::Mul(tmp1, a1[k * CHUNK_SIZE], brc1[rStart * 8U], CHUNK_SIZE, remRows, {1, 1, 0, 4, 0, 1});
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Sub(a0[rStart * CHUNK_SIZE], a0[rStart * CHUNK_SIZE], tmp0, remRows * CHUNK_SIZE);
                        AscendC::Sub(a1[rStart * CHUNK_SIZE], a1[rStart * CHUNK_SIZE], tmp1, remRows * CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Cast(aBf0, a0, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::Cast(aBf1, a1, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(WinA(h, c0), aBf0, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::DataCopy(WinA(h, c1), aBf1, CHUNK_SIZE * CHUNK_SIZE);
                    Fence<AscendC::HardEvent::MTE3_V>();
                } else {
                    // Tail / single-chunk fallback
                    const uint32_t cArr[2] = {c0, c1};
                    const uint32_t vArr[2] = {vt0, vt1};
                    const uint32_t nDo = hasTwo ? 2U : 1U;
                    for (uint32_t idx = 0; idx < nDo; ++idx) {
                        const uint32_t c = cArr[idx];
                        const uint32_t validTokens = vArr[idx];
                        if (validTokens > 0) {
                            SyncBeforeMte2();
                            AscendC::DataCopy(kk0, WinKK(c), CHUNK_SIZE * CHUNK_SIZE);
                            AscendC::DataCopy(g0, WinMeta(h, c)[MetaRow::G_CUMSUM * CHUNK_SIZE], CHUNK_SIZE);
                            AscendC::DataCopy(b0, WinMeta(h, c)[MetaRow::BETA_EFF * CHUNK_SIZE], CHUNK_SIZE);
                            AscendC::DataCopy(a0, eye32, CHUNK_SIZE * CHUNK_SIZE);
                            Fence<AscendC::HardEvent::MTE2_V>();

                            AscendC::Muls(negG0, g0, -1.0f, CHUNK_SIZE);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Brcb(brc0, negG0, 4, {1, 8});
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(lT0, g0, brc0, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 0, 4, 0, 1});
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(lT0, lT0, strictU, CHUNK_SIZE * CHUNK_SIZE);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mins(lT0, lT0, 80.0f, CHUNK_SIZE * CHUNK_SIZE);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Exp(lT0, lT0, CHUNK_SIZE * CHUNK_SIZE);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(lT0, lT0, strictU, CHUNK_SIZE * CHUNK_SIZE);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(lT0, lT0, kk0, CHUNK_SIZE * CHUNK_SIZE);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(lT0, lT0, b0, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 1, 4, 4, 0});
                            AscendC::PipeBarrier<PIPE_V>();

                            if (validTokens < CHUNK_SIZE) {
                                AscendC::Duplicate(a0[validTokens * CHUNK_SIZE], 0.0f,
                                                   (CHUNK_SIZE - validTokens) * CHUNK_SIZE);
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                            auto tmp0 = kk0;
                            for (uint32_t k = 0; k + 1U < validTokens; ++k) {
                                const uint32_t rStart = k + 1U;
                                const uint32_t remRows = validTokens - rStart;
                                AscendC::Brcb(brc0, lT0[k * CHUNK_SIZE], 4, {1, 8});
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::Mul(tmp0, a0[k * CHUNK_SIZE], brc0[rStart * 8U], CHUNK_SIZE, remRows, {1, 1, 0, 4, 0, 1});
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::Sub(a0[rStart * CHUNK_SIZE], a0[rStart * CHUNK_SIZE], tmp0, remRows * CHUNK_SIZE);
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                            AscendC::Cast(aBf0, a0, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                            AscendC::PipeBarrier<PIPE_V>();
                        } else {
                            AscendC::Duplicate(aBf0, Bf16(0), CHUNK_SIZE * CHUNK_SIZE);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        Fence<AscendC::HardEvent::V_MTE3>();
                        AscendC::DataCopy(WinA(h, c), aBf0, CHUNK_SIZE * CHUNK_SIZE);
                        Fence<AscendC::HardEvent::MTE3_V>();
                    }
                }
            }
        }
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        SyncAivSubBlocks();
    }

    // ---- PASS 1F-B: Window-Decoupled Block-4 Stream (writes WinR/WinD/WinPRDOR, ZERO mid-window AIV waits!) ----
    __aicore__ __attribute__((noinline)) void RunPass1FBody(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t winLen, uint32_t V, bool needBwd)
    {
        const uint32_t rowBegin = subIdx_ * HALF_CHUNK;

        for (uint32_t c0 = 0; c0 < winLen; c0 += 4U) {
            const uint32_t blk = c0 >> 2;
            const uint32_t cEnd = (c0 + 4U < winLen) ? (c0 + 4U) : winLen;

            for (uint32_t c = c0; c < cEnd; ++c) {
                const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
                const uint32_t validTokens =
                    (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
                const uint32_t validRows =
                    (validTokens > rowBegin)
                        ? ((validTokens - rowBegin) < HALF_CHUNK ? (validTokens - rowBegin) : HALF_CHUNK)
                        : 0U;

                for (uint32_t h = 0; h < pairCount; ++h) {
                    const uint64_t hv = hk * t_->groupSize + pairBegin + h;
                    auto aBf = UbSlice<Bf16>(UB_MAT32_BF16);
                    auto aF  = UbSlice<float>(UB_MAT32_A);
                    auto bvBf = SlotBf16(0);
                    auto vIn  = SlotBf16(1);
                    auto vF   = SlotF32(0);

                    // Single MTE2 burst: WinMeta + WinA + V!
                    if (validRows < HALF_CHUNK) {
                        AscendC::Duplicate(bvBf, Bf16(0), HALF_CHUNK * V);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    SyncBeforeMte2();
                    AscendC::DataCopy(UbSlice<float>(UB_META), WinMeta(h, c), MetaRow::CHUNK_ELEMS);
                    if (subIdx_ == 0 || needBwd) {
                        AscendC::DataCopy(aBf, WinA(h, c), CHUNK_SIZE * CHUNK_SIZE);
                    }
                    if (validRows > 0 && t_->vDimStride == 1ULL) {
                        IssueStridedBf16Rows(vIn, vRaw_, disableL2Stream_, t_->vOffset, t_->vBatchStride,
                                             t_->vTokenStride, t_->vHeadStride, 1ULL,
                                             seq.batch, seq.seqStart + chunkTok + rowBegin, hv, validRows, V);
                    }
                    Fence<AscendC::HardEvent::MTE2_S>();
                    Fence<AscendC::HardEvent::MTE2_V>();
                    if (validRows > 0 && t_->vDimStride != 1ULL) {
                        IssueStridedBf16Rows(vIn, vRaw_, disableL2Stream_, t_->vOffset, t_->vBatchStride,
                                             t_->vTokenStride, t_->vHeadStride, t_->vDimStride,
                                             seq.batch, seq.seqStart + chunkTok + rowBegin, hv, validRows, V);
                    }
                    SetLam(h, c, (validTokens > 0) ? MetaRowUb(MetaRow::GAMMA).GetValue(validTokens - 1) : 1.0f);

                    // Compute A_BG (AIV0) or A_R (AIV1) + beta*V in ONE vector burst!
                    if (subIdx_ == 0) {
                        auto bgVec = UbSlice<float>(UB_AUX_A);
                        AscendC::Mul(bgVec, MetaRowUb(MetaRow::BETA_EFF), MetaRowUb(MetaRow::GAMMA), CHUNK_SIZE);
                        AscendC::Cast(aF, aBf, AscendC::RoundMode::CAST_NONE, CHUNK_SIZE * CHUNK_SIZE);
                        if (validRows > 0) {
                            AscendC::Cast(vF, vIn, AscendC::RoundMode::CAST_NONE, validRows * V);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(aF, aF, bgVec, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 1, 4, 4, 0});
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(aBf, aF, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                        if (validRows > 0) {
                            RowScaleUbF32(vF, vF, MetaHalfUb(MetaRow::BETA_EFF, rowBegin), validRows, V);
                            AscendC::Cast(bvBf, vF, AscendC::RoundMode::CAST_RINT, validRows * V);
                        }
                        Fence<AscendC::HardEvent::V_MTE3>();
                        AscendC::DataCopy(WinD(h, c), aBf, CHUNK_SIZE * CHUNK_SIZE);
                        AscendC::DataCopy(WinR(h, c)[rowBegin * V], bvBf, HALF_CHUNK * V);
                        Fence<AscendC::HardEvent::MTE3_V>();
                    } else {
                        if (needBwd) {
                            auto brc = UbSlice<float>(UB_BRCB);
                            AscendC::Brcb(brc, MetaRowUb(MetaRow::R_DECAY), 4, {1, 8});
                            AscendC::Cast(aF, aBf, AscendC::RoundMode::CAST_NONE, CHUNK_SIZE * CHUNK_SIZE);
                            if (validRows > 0) {
                                AscendC::Cast(vF, vIn, AscendC::RoundMode::CAST_NONE, validRows * V);
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(aF, aF, brc, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 0, 4, 4, 1});
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(aBf, aF, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                            if (validRows > 0) {
                                RowScaleUbF32(vF, vF, MetaHalfUb(MetaRow::BETA_EFF, rowBegin), validRows, V);
                                AscendC::Cast(bvBf, vF, AscendC::RoundMode::CAST_RINT, validRows * V);
                            }
                            Fence<AscendC::HardEvent::V_MTE3>();
                            AscendC::DataCopy(WinPRDOR(h, c), aBf, CHUNK_SIZE * CHUNK_SIZE);
                            AscendC::DataCopy(WinR(h, c)[rowBegin * V], bvBf, HALF_CHUNK * V);
                            Fence<AscendC::HardEvent::MTE3_V>();
                        } else {
                            if (validRows > 0) {
                                AscendC::Cast(vF, vIn, AscendC::RoundMode::CAST_NONE, validRows * V);
                                AscendC::PipeBarrier<PIPE_V>();
                                RowScaleUbF32(vF, vF, MetaHalfUb(MetaRow::BETA_EFF, rowBegin), validRows, V);
                                AscendC::Cast(bvBf, vF, AscendC::RoundMode::CAST_RINT, validRows * V);
                            }
                            Fence<AscendC::HardEvent::V_MTE3>();
                            AscendC::DataCopy(WinR(h, c)[rowBegin * V], bvBf, HALF_CHUNK * V);
                            Fence<AscendC::HardEvent::MTE3_V>();
                        }
                    }
                }
            }
            NotifyCross<PIPE_MTE3>(FlagAivToAic(blk & 1U));
        }
        WaitCross(FLAG_AIC_TO_AIV_0);
    }

    // ---- PASS 2: WY Forward Recurrence (BF16 dS overlapped with Muls(S, lam)!) ----
    __aicore__ __attribute__((noinline)) void RunPass2(
        const SeqMeta &seq, uint32_t pairCount, uint64_t cBegin, uint32_t winLen,
        uint32_t K, uint32_t V, bool isFirstSeg, bool saveAllWinS, bool hasInitState)
    {
        const uint32_t rowBegin = subIdx_ * HALF_CHUNK;
        const uint32_t halfK = K / 2;
        const uint32_t stOff = subIdx_ * halfK * V;
        const uint32_t stElems = halfK * V;

        for (uint32_t h = 0; h < pairCount; ++h) {
            CastStateUbToBf16Gm(h, WinS(h, 0), K, V);
            if (!(isFirstSeg && !hasInitState)) {
                NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
            }
        }

        for (uint32_t c = 0; c < winLen; ++c) {
            const bool skipWS = (c == 0U && isFirstSeg && !hasInitState);
            const uint32_t rIdx = saveAllWinS ? c : 0U;
            const uint32_t sNextIdx = saveAllWinS ? (c + 1U) : 0U;
            const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
            const uint32_t validRows =
                (validTokens > rowBegin)
                    ? ((validTokens - rowBegin) < HALF_CHUNK ? (validTokens - rowBegin) : HALF_CHUNK)
                    : 0U;

            for (uint32_t h = 0; h < pairCount; ++h) {
                auto uBf   = SlotBf16(0);
                auto wsBf  = SlotBf16(1);
                auto rBf   = SlotBf16(2);
                auto rsBf  = SlotBf16(3);
                auto rDec  = UbSlice<float>(UB_AUX_A);
                if (!skipWS) {
                    WaitCross(FlagAicToAiv(h));
                }
                if (validRows < HALF_CHUNK) {
                    AscendC::Duplicate(rBf, Bf16(0), HALF_CHUNK * V);
                    AscendC::Duplicate(rsBf, Bf16(0), HALF_CHUNK * V);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if (validRows > 0) {
                    SyncBeforeMte2();
                    AscendC::DataCopy(uBf, WinUP(h, c)[rowBegin * V], HALF_CHUNK * V);
                    AscendC::DataCopy(rDec, WinMeta(h, c)[MetaRow::R_DECAY * CHUNK_SIZE + rowBegin], HALF_CHUNK);
                    if (!skipWS) {
                        AscendC::DataCopy(wsBf, Slot2Bf16(h, Slot2Off::TMP_32V)[rowBegin * V], HALF_CHUNK * V);
                    }
                    Fence<AscendC::HardEvent::MTE2_V>();

                    auto uF = SlotF32(0);
                    AscendC::Cast(uF, uBf, AscendC::RoundMode::CAST_NONE, validRows * V);
                    if (!skipWS) {
                        auto wsF = SlotF32(1);
                        AscendC::Cast(wsF, wsBf, AscendC::RoundMode::CAST_NONE, validRows * V);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Sub(uF, uF, wsF, validRows * V);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(rBf, uF, AscendC::RoundMode::CAST_RINT, validRows * V);
                    } else {
                        AscendC::DataCopy(rBf, uBf, validRows * V);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    RowScaleUbF32(uF, uF, rDec, validRows, V);
                    AscendC::Cast(rsBf, uF, AscendC::RoundMode::CAST_RINT, validRows * V);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                Fence<AscendC::HardEvent::V_MTE3>();
                if (saveAllWinS) {
                    AscendC::DataCopy(WinR(h, rIdx)[rowBegin * V], rBf, HALF_CHUNK * V);
                }
                AscendC::DataCopy(Slot2Bf16(h, Slot2Off::TMP_32V)[rowBegin * V], rsBf, HALF_CHUNK * V);
                Fence<AscendC::HardEvent::MTE3_V>();
                NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
            }

            for (uint32_t h = 0; h < pairCount; ++h) {
                WaitCross(FlagAicToAiv(h));
                auto dsBf = UbSlice<Bf16>(UB_ST_BF0);
                auto dsF  = UbSlice<float>(UB_ST_F1);
                auto sUb  = StateUb(h);

                // Overlap MTE2 load of BF16 dS with Muls(sUb, lam)!
                SyncBeforeMte2();
                AscendC::DataCopy(dsBf, Slot2Bf16(h, Slot2Off::DH_DELTA)[stOff], stElems);
                AscendC::Muls(sUb, sUb, GetLam(h, c), stElems);
                Fence<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(dsF, dsBf, AscendC::RoundMode::CAST_NONE, stElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(sUb, sUb, dsF, stElems);
                AscendC::PipeBarrier<PIPE_V>();

                if (c + 1U < winLen) {
                    CastStateUbToBf16Gm(h, WinS(h, sNextIdx), K, V);
                    NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
                }
            }
        }
    }

    // ---- PASS 1B: Parallel AIV0/AIV1 WinD + Cq ----
    __aicore__ __attribute__((noinline)) void RunPass1B(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t winLen, uint32_t V, bool hasAqk)
    {
        const uint32_t total = pairCount * winLen;
        auto aqkGm = MakeGm(aqkRaw_);
        if (directDO_) {
            for (uint32_t i = subIdx_; i < total; i += 2U) {
                const uint32_t c = (pairCount == 2U) ? (i >> 1) : i;
                const uint32_t h = (pairCount == 2U) ? (i & 1U) : 0U;
                const uint64_t hv = hk * t_->groupSize + pairBegin + h;
                const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
                const uint32_t validTokens =
                    (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;

                auto gCs  = UbSlice<float>(UB_AUX_B);
                auto decF = UbSlice<float>(UB_MAT32_C);
                auto cqF  = UbSlice<float>(UB_MAT32_A);
                auto dBf  = UbSlice<Bf16>(UB_MAT32_BF16);
                auto cqBf = UbSlice<Bf16>(UB_MAT32_BF16_B);

                // Single MTE2 burst: gCs + (WinQK or aqk)!
                if (hasAqk && validTokens < CHUNK_SIZE) {
                    AscendC::Duplicate(cqBf, Bf16(0), CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                SyncBeforeMte2();
                AscendC::DataCopy(gCs, WinMeta(h, c)[MetaRow::G_CUMSUM * CHUNK_SIZE], CHUNK_SIZE);
                if (hasAqk) {
                    if (validTokens > 0) {
                        const uint64_t off = ((seq.batch * t_->hv + hv) * t_->seqLen + seq.seqStart + chunkTok) * CHUNK_SIZE;
                        AscendC::DataCopy(cqBf, aqkGm[off], validTokens * CHUNK_SIZE);
                    }
                } else {
                    AscendC::DataCopy(cqF, WinQK(c), CHUNK_SIZE * CHUNK_SIZE);
                }
                Fence<AscendC::HardEvent::MTE2_V>();

                BuildCausalDecay32(decF, gCs, validTokens, false);
                AscendC::Cast(dBf, decF, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                if (!hasAqk) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(decF, decF, scale_, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(cqF, cqF, decF, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(cqBf, cqF, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                }
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(WinD(h, c), dBf, CHUNK_SIZE * CHUNK_SIZE);
                AscendC::DataCopy(BatCqBf16(i), cqBf, CHUNK_SIZE * CHUNK_SIZE);
                Fence<AscendC::HardEvent::MTE3_V>();
            }
            NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_0);
            WaitCross(FLAG_AIC_TO_AIV_0);
        } else {
            const uint32_t rowBegin = subIdx_ * HALF_CHUNK;
            for (uint32_t i = 0; i < total; ++i) {
                const uint32_t s = i & 1U;
                const uint32_t c = (pairCount == 2U) ? (i >> 1) : i;
                const uint32_t h = (pairCount == 2U) ? (i & 1U) : 0U;
                const uint64_t hv = hk * t_->groupSize + pairBegin + h;
                const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
                const uint32_t validTokens =
                    (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
                const uint32_t validRows =
                    (validTokens > rowBegin)
                        ? ((validTokens - rowBegin) < HALF_CHUNK ? (validTokens - rowBegin) : HALF_CHUNK)
                        : 0U;

                if (subIdx_ == 0) {
                    auto gCs  = UbSlice<float>(UB_AUX_B);
                    auto decF = UbSlice<float>(UB_MAT32_C);
                    auto cqF  = UbSlice<float>(UB_MAT32_A);
                    auto dBf  = UbSlice<Bf16>(UB_MAT32_BF16);
                    auto cqBf = UbSlice<Bf16>(UB_MAT32_BF16_B);
                    if (hasAqk && validTokens < CHUNK_SIZE) {
                        AscendC::Duplicate(cqBf, Bf16(0), CHUNK_SIZE * CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    SyncBeforeMte2();
                    AscendC::DataCopy(gCs, WinMeta(h, c)[MetaRow::G_CUMSUM * CHUNK_SIZE], CHUNK_SIZE);
                    if (hasAqk) {
                        if (validTokens > 0) {
                            const uint64_t off = ((seq.batch * t_->hv + hv) * t_->seqLen + seq.seqStart + chunkTok) * CHUNK_SIZE;
                            AscendC::DataCopy(cqBf, aqkGm[off], validTokens * CHUNK_SIZE);
                        }
                    } else {
                        AscendC::DataCopy(cqF, WinQK(c), CHUNK_SIZE * CHUNK_SIZE);
                    }
                    Fence<AscendC::HardEvent::MTE2_V>();
                    BuildCausalDecay32(decF, gCs, validTokens, false);
                    AscendC::Cast(dBf, decF, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                    if (!hasAqk) {
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(decF, decF, scale_, CHUNK_SIZE * CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(cqF, cqF, decF, CHUNK_SIZE * CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(cqBf, cqF, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                    }
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(WinD(h, c), dBf, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::DataCopy(Slot2Bf16(s, Slot2Off::CQ_BF16), cqBf, CHUNK_SIZE * CHUNK_SIZE);
                    Fence<AscendC::HardEvent::MTE3_V>();
                }
                auto doBf = SlotBf16(0);
                LoadContigFeatRows(doBf, dORaw_, disableL2Stream_, seq, chunkTok + rowBegin, hv, t_->hv, validRows, V);
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(Slot2Bf16(s, Slot2Off::TMP_32V)[rowBegin * V], doBf, HALF_CHUNK * V);
                Fence<AscendC::HardEvent::MTE3_V>();

                NotifyCross<PIPE_MTE3>(FlagAivToAic(s));
                if (i > 0U) WaitCross(FlagAicToAiv(s ^ 1U));
            }
            if (total > 0U) WaitCross(FlagAicToAiv((total - 1U) & 1U));
        }
    }

    // ---- PASS 1B (disable_recompute) ----
    __aicore__ __attribute__((noinline)) void RunPass1BNoRecomp(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t winLen, uint32_t K, uint32_t V, bool hasAqk)
    {
        const uint32_t total = pairCount * winLen;
        const uint32_t rowBegin = subIdx_ * HALF_CHUNK;
        auto aqkGm = MakeGm(aqkRaw_);
        auto csGm  = MakeGm(csRaw_);

        for (uint32_t i = 0; i < total; ++i) {
            const uint32_t s = i & 1U;
            const uint32_t c = (pairCount == 2U) ? (i >> 1) : i;
            const uint32_t h = (pairCount == 2U) ? (i & 1U) : 0U;
            const uint64_t hv = hk * t_->groupSize + pairBegin + h;
            const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
            const uint32_t validRows =
                (validTokens > rowBegin)
                    ? ((validTokens - rowBegin) < HALF_CHUNK ? (validTokens - rowBegin) : HALF_CHUNK)
                    : 0U;

            SetLam(h, c, LoadChunkMeta(h, c, validTokens));

            auto rBf = SlotBf16(0);
            LoadContigFeatRows(rBf, vNewRaw_, false, seq, chunkTok + rowBegin, hv, t_->hv, validRows, V);
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(WinR(h, c)[rowBegin * V], rBf, HALF_CHUNK * V);
            Fence<AscendC::HardEvent::MTE3_V>();

            const uint64_t csOff = ((seq.chunkOffset + cBegin + c) * t_->hv + hv) * K * V;
            CastStateGmF32ToBf16Gm(WinS(h, c), csGm[csOff], K, V);

            if (subIdx_ == 0) {
                auto decF = UbSlice<float>(UB_MAT32_C);
                auto dBf  = UbSlice<Bf16>(UB_MAT32_BF16);
                BuildCausalDecay32(decF, MetaRowUb(MetaRow::G_CUMSUM), validTokens, false);
                AscendC::Cast(dBf, decF, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(WinD(h, c), dBf, CHUNK_SIZE * CHUNK_SIZE);
                Fence<AscendC::HardEvent::MTE3_V>();

                auto cqBf = UbSlice<Bf16>(UB_MAT32_BF16);
                if (hasAqk) {
                    if (validTokens < CHUNK_SIZE) {
                        AscendC::Duplicate(cqBf, Bf16(0), CHUNK_SIZE * CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if (validTokens > 0) {
                        const uint64_t off = ((seq.batch * t_->hv + hv) * t_->seqLen + seq.seqStart + chunkTok) * CHUNK_SIZE;
                        SyncBeforeMte2();
                        AscendC::DataCopy(cqBf, aqkGm[off], validTokens * CHUNK_SIZE);
                        Fence<AscendC::HardEvent::MTE2_V>();
                    }
                } else {
                    auto cqF = UbSlice<float>(UB_MAT32_A);
                    SyncBeforeMte2();
                    AscendC::DataCopy(cqF, WinQK(c), CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::Muls(decF, decF, scale_, CHUNK_SIZE * CHUNK_SIZE);
                    Fence<AscendC::HardEvent::MTE2_V>();
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(cqF, cqF, decF, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(cqBf, cqF, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(Slot2Bf16(s, Slot2Off::CQ_BF16), cqBf, CHUNK_SIZE * CHUNK_SIZE);
                Fence<AscendC::HardEvent::MTE3_V>();
            } else {
                auto aBf = UbSlice<Bf16>(UB_MAT32_BF16);
                auto aF  = UbSlice<float>(UB_MAT32_A);
                auto brc = UbSlice<float>(UB_BRCB);
                SyncBeforeMte2();
                AscendC::DataCopy(aBf, WinA(h, c), CHUNK_SIZE * CHUNK_SIZE);
                AscendC::Brcb(brc, MetaRowUb(MetaRow::R_DECAY), 4, {1, 8});
                Fence<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(aF, aBf, AscendC::RoundMode::CAST_NONE, CHUNK_SIZE * CHUNK_SIZE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(aF, aF, brc, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 0, 4, 4, 1});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(aBf, aF, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(Slot2Bf16(s, Slot2Off::A_R_BF16), aBf, CHUNK_SIZE * CHUNK_SIZE);
                Fence<AscendC::HardEvent::MTE3_V>();
            }

            if (!directDO_) {
                auto doBf = SlotBf16(0);
                LoadContigFeatRows(doBf, dORaw_, disableL2Stream_, seq, chunkTok + rowBegin, hv, t_->hv, validRows, V);
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(Slot2Bf16(s, Slot2Off::TMP_32V)[rowBegin * V], doBf, HALF_CHUNK * V);
                Fence<AscendC::HardEvent::MTE3_V>();
            }

            NotifyCross<PIPE_MTE3>(FlagAivToAic(s));
            if (i > 0U) WaitCross(FlagAicToAiv(s ^ 1U));
        }
        if (total > 0U) WaitCross(FlagAicToAiv((total - 1U) & 1U));
    }

    // ---- PASS 3: Single-Burst MTE2/MTE3 + Pre-Brcb + Fast Tree-Fold state_dot + BF16 DH_DELTA ----
    __aicore__ __attribute__((noinline)) void RunPass3(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t winLen, uint32_t K, uint32_t V,
        bool isLastSeg, bool hasDht)
    {
        const uint32_t rowBegin = subIdx_ * HALF_CHUNK;
        const uint32_t halfK = K / 2;
        const uint32_t stOff = subIdx_ * halfK * V;
        const uint32_t stElems = halfK * V;

        const bool firstHasDh = !isLastSeg || hasDht;
        if (firstHasDh) {
            for (uint32_t h = 0; h < pairCount; ++h) {
                CastStateUbToBf16Gm(h, Slot2Bf16(h, Slot2Off::DH_BF16), K, V);
                NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
            }
        }

        for (int32_t ci = static_cast<int32_t>(winLen) - 1; ci >= 0; --ci) {
            const uint32_t c = static_cast<uint32_t>(ci);
            const bool hasDhIn = (c + 1U < winLen) || !isLastSeg || hasDht;
            const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
            const uint32_t validRows =
                (validTokens > rowBegin)
                    ? ((validTokens - rowBegin) < HALF_CHUNK ? (validTokens - rowBegin) : HALF_CHUNK)
                    : 0U;

            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint64_t hv = hk * t_->groupSize + pairBegin + h;
                if (hasDhIn) {
                    WaitCross(FlagAicToAiv(h));
                }

                auto pBf    = SlotBf16(0);
                auto dvBf   = SlotBf16(1);
                auto pbgBf  = SlotBf16(2);
                auto dosgBf = SlotBf16(3);
                auto doIn   = SlotBf16(4);
                auto vIn    = SlotBf16(5);
                auto dbwUb  = UbSlice<float>(UB_AUX_H);

                if (validRows < HALF_CHUNK) {
                    AscendC::Duplicate(pBf,    Bf16(0), HALF_CHUNK * V);
                    AscendC::Duplicate(dvBf,   Bf16(0), HALF_CHUNK * V);
                    AscendC::Duplicate(pbgBf,  Bf16(0), HALF_CHUNK * V);
                    AscendC::Duplicate(dosgBf, Bf16(0), HALF_CHUNK * V);
                    AscendC::Duplicate(doIn,   Bf16(0), HALF_CHUNK * V);
                    AscendC::Duplicate(dbwUb,  0.0f, HALF_CHUNK);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                if (validRows > 0) {
                    auto gmHalf = UbSlice<float>(UB_AUX_E);
                    auto bHalf  = UbSlice<float>(UB_AUX_F);
                    // ONE single MTE2 burst for dO + V + P_intra + gamma + beta + MdH!
                    SyncBeforeMte2();
                    IssueContigFeatRows(doIn, dORaw_, disableL2Stream_, seq, chunkTok + rowBegin, hv, t_->hv, validRows, V);
                    if (t_->vDimStride == 1ULL) {
                        IssueStridedBf16Rows(vIn, vRaw_, disableL2Stream_, t_->vOffset, t_->vBatchStride,
                                             t_->vTokenStride, t_->vHeadStride, 1ULL,
                                             seq.batch, seq.seqStart + chunkTok + rowBegin, hv, validRows, V);
                    }
                    AscendC::DataCopy(pBf, WinUP(h, c)[rowBegin * V], HALF_CHUNK * V);
                    AscendC::DataCopy(gmHalf, WinMeta(h, c)[MetaRow::GAMMA * CHUNK_SIZE + rowBegin], HALF_CHUNK);
                    AscendC::DataCopy(bHalf,  WinMeta(h, c)[MetaRow::BETA_EFF * CHUNK_SIZE + rowBegin], HALF_CHUNK);
                    if (hasDhIn) {
                        AscendC::DataCopy(dvBf, Slot2Bf16(h, Slot2Off::TMP_32V)[rowBegin * V], HALF_CHUNK * V);
                    }
                    Fence<AscendC::HardEvent::MTE2_V>();
                    if (t_->vDimStride != 1ULL) {
                        IssueStridedBf16Rows(vIn, vRaw_, disableL2Stream_, t_->vOffset, t_->vBatchStride,
                                             t_->vTokenStride, t_->vHeadStride, t_->vDimStride,
                                             seq.batch, seq.seqStart + chunkTok + rowBegin, hv, validRows, V);
                    }

                    auto pF    = SlotF32(0);
                    auto vF    = SlotF32(1);
                    auto dvF   = SlotF32(2);
                    auto doF   = SlotF32(3);
                    auto tmpF  = SlotF32(4);
                    auto negBg = UbSlice<float>(UB_AUX_A);
                    auto sgSc  = UbSlice<float>(UB_AUX_B);
                    auto brc   = UbSlice<float>(UB_BRCB);
                    const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);

                    // Back-to-back independent Casts + scale vector prep (zero redundant barriers!)
                    AscendC::Cast(pF, pBf, AscendC::RoundMode::CAST_NONE, validRows * V);
                    AscendC::Cast(vF, vIn, AscendC::RoundMode::CAST_NONE, validRows * V);
                    AscendC::Cast(doF, doIn, AscendC::RoundMode::CAST_NONE, validRows * V);
                    if (hasDhIn) {
                        AscendC::Cast(tmpF, dvBf, AscendC::RoundMode::CAST_NONE, validRows * V);
                    }
                    AscendC::Mul(negBg, bHalf, gmHalf, HALF_CHUNK);
                    AscendC::Muls(sgSc, gmHalf, scale_, HALF_CHUNK);
                    AscendC::Brcb(brc, bHalf, brcReps, {1, 8});
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Muls(negBg, negBg, -1.0f, HALF_CHUNK);
                    AscendC::Brcb(brc[256], sgSc, brcReps, {1, 8});
                    if (hasDhIn) {
                        AscendC::Add(pF, pF, tmpF, validRows * V);
                    }
                    AscendC::PipeBarrier<PIPE_V>();

                    if (hasDhIn) {
                        AscendC::Cast(pBf, pF, AscendC::RoundMode::CAST_RINT, validRows * V);
                    }
                    AscendC::Brcb(brc[128], negBg, brcReps, {1, 8});
                    RowDotF32(dbwUb, vF, pF, tmpF, validRows, V);

                    // All 3 row-scales back-to-back into disjoint outputs (dvF, tmpF, doF) with 1 barrier!
                    RowScaleFromBrc(dvF,  pF,  brc,      validRows, V);
                    RowScaleFromBrc(tmpF, pF,  brc[128], validRows, V);
                    RowScaleFromBrc(doF,  doF, brc[256], validRows, V);
                    AscendC::PipeBarrier<PIPE_V>();

                    // All 3 Casts back-to-back!
                    AscendC::Cast(dvBf,   dvF,  AscendC::RoundMode::CAST_RINT, validRows * V);
                    AscendC::Cast(pbgBf,  tmpF, AscendC::RoundMode::CAST_RINT, validRows * V);
                    AscendC::Cast(dosgBf, doF,  AscendC::RoundMode::CAST_RINT, validRows * V);
                }

                // ONE single MTE3 burst for dvRaw_ + all 5 scratch writes!
                Fence<AscendC::HardEvent::V_MTE3>();
                IssueStoreContigFeatRows(dvRaw_, dvBf, seq, chunkTok + rowBegin, hv, t_->hv, validRows, V);
                AscendC::DataCopy(Slot2Bf16(h, Slot2Off::TMP_32V)[rowBegin * V], pbgBf, HALF_CHUNK * V);
                AscendC::DataCopy(Slot2Bf16(h, Slot2Off::TMP_32V_B)[rowBegin * V], dosgBf, HALF_CHUNK * V);
                AscendC::DataCopy(Slot2Bf16(h, Slot2Off::TMP_64V)[rowBegin * V], pBf, HALF_CHUNK * V);
                AscendC::DataCopy(Slot2Bf16(h, Slot2Off::TMP_64V)[(CHUNK_SIZE + rowBegin) * V], doIn, HALF_CHUNK * V);
                AscendC::DataCopy(WinMeta(h, c)[MetaRow::DB_WRITE * CHUNK_SIZE + rowBegin], dbwUb, HALF_CHUNK);
                Fence<AscendC::HardEvent::MTE3_V>();
                NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
            }

            for (uint32_t h = 0; h < pairCount; ++h) {
                WaitCross(FlagAicToAiv(h));
                auto dhUb     = StateUb(h);
                auto workOrD  = UbSlice<float>(UB_ST_F1);
                auto sFUb     = UbSlice<float>(UB_ST_F2);
                auto sBfUb    = UbSlice<Bf16>(UB_ST_BF0);
                auto sdScalar = UbSlice<float>(UB_AUX_D);

                if (hasDhIn) {
                    SyncBeforeMte2();
                    AscendC::DataCopy(sBfUb, WinS(h, c)[stOff], stElems);
                    Fence<AscendC::HardEvent::MTE2_V>();

                    AscendC::Cast(sFUb, sBfUb, AscendC::RoundMode::CAST_NONE, stElems);
                    // Start loading BF16 DH_DELTA into sBfUb IMMEDIATELY while PIPE_V runs Mul + Muls + Tree-Fold!
                    Fence<AscendC::HardEvent::V_MTE2>();
                    AscendC::DataCopy(sBfUb, Slot2Bf16(h, Slot2Off::DH_DELTA)[stOff], stElems);

                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(sFUb, sFUb, dhUb, stElems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(dhUb, dhUb, GetLam(h, c), stElems);
                    if (stElems == 8192U) {
                        AscendC::Add(sFUb, sFUb, sFUb[4096], 4096); AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(sFUb, sFUb, sFUb[2048], 2048); AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(sFUb, sFUb, sFUb[1024], 1024); AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(sFUb, sFUb, sFUb[512],   512); AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(sFUb, sFUb, sFUb[256],   256); AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(sFUb, sFUb, sFUb[128],   128); AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(sFUb, sFUb, sFUb[64],     64); AscendC::PipeBarrier<PIPE_V>();
                        AscendC::WholeReduceSum(sdScalar, sFUb, 64, 1, 1, 1, 1);
                    } else {
                        AscendC::ReduceSum(sdScalar, sFUb, workOrD, stElems);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    Fence<AscendC::HardEvent::MTE2_V>();
                    AscendC::Cast(workOrD, sBfUb, AscendC::RoundMode::CAST_NONE, stElems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(dhUb, dhUb, workOrD, stElems);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::Duplicate(sdScalar, 0.0f, 8);
                    SyncBeforeMte2();
                    AscendC::DataCopy(sBfUb, Slot2Bf16(h, Slot2Off::DH_DELTA)[stOff], stElems);
                    Fence<AscendC::HardEvent::MTE2_V>();
                    AscendC::Cast(dhUb, sBfUb, AscendC::RoundMode::CAST_NONE, stElems);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                if (c > 0U) {
                    AscendC::Cast(sBfUb, dhUb, AscendC::RoundMode::CAST_RINT, stElems);
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(WinSD(h, c)[WinSdOff::STATE_DOT_0 + subIdx_ * 16U], sdScalar, 8);
                    AscendC::DataCopy(Slot2Bf16(h, Slot2Off::DH_BF16)[stOff], sBfUb, stElems);
                    Fence<AscendC::HardEvent::MTE3_V>();
                    NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
                } else {
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(WinSD(h, c)[WinSdOff::STATE_DOT_0 + subIdx_ * 16U], sdScalar, 8);
                    Fence<AscendC::HardEvent::MTE3_V>();
                }
            }
        }
        // Wait for Cube's final drain (all WinPSDOS / WinPRDOR / WinWM complete before Pass 4!)
        WaitCross(FLAG_AIC_TO_AIV_0);
    }

    // ---- PASS 4: 2-Chunk x 2-Head Batched per Sync + Single-Burst MTE2/MTE3 + Pre-Brcb ----
    __aicore__ __attribute__((noinline)) void Prep4BBlock(uint32_t c0, uint32_t cnt, uint32_t pairCount, uint32_t s)
    {
        auto matIn = UbSlice<float>(UB_MAT32_A);
        auto decF  = UbSlice<float>(UB_MAT32_B);
        auto matBf = UbSlice<Bf16>(UB_MAT32_BF16);
        auto dBf   = UbSlice<Bf16>(UB_MAT32_BF16_B);

        for (uint32_t cSub = 0; cSub < cnt; ++cSub) {
            const uint32_t c = c0 + cSub;
            for (uint32_t h = 0; h < pairCount; ++h) {
                if (subIdx_ == 0) {
                    SyncBeforeMte2();
                    AscendC::DataCopy(matBf, WinPRDOR(h, c)[CHUNK_SIZE * CHUNK_SIZE], CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::DataCopy(dBf,   WinD(h, c), CHUNK_SIZE * CHUNK_SIZE);
                    Fence<AscendC::HardEvent::MTE2_V>();
                    AscendC::Cast(matIn, matBf, AscendC::RoundMode::CAST_NONE, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::Cast(decF,  dBf,   AscendC::RoundMode::CAST_NONE, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(decF, decF, matIn, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(decF, decF, scale_, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(matBf, decF, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(P4Bf16(s, cSub, h, Slot2Off::P4_GAMMA_Q), matBf, CHUNK_SIZE * CHUNK_SIZE);
                    Fence<AscendC::HardEvent::MTE3_V>();
                } else {
                    auto bVec = UbSlice<float>(UB_AUX_A);
                    auto brc  = UbSlice<float>(UB_BRCB);
                    SyncBeforeMte2();
                    AscendC::DataCopy(matBf, WinPRDOR(h, c), CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::DataCopy(dBf,   WinD(h, c), CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::DataCopy(bVec,  WinMeta(h, c)[MetaRow::BETA_EFF * CHUNK_SIZE], CHUNK_SIZE);
                    Fence<AscendC::HardEvent::MTE2_V>();
                    AscendC::Cast(matIn, matBf, AscendC::RoundMode::CAST_NONE, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::Cast(decF,  dBf,   AscendC::RoundMode::CAST_NONE, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::Brcb(brc, bVec, 4, {1, 8});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(decF, decF, UbSlice<float>(UB_MASK_STRICT_L), CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(decF, decF, -1.0f, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(decF, decF, matIn, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(matBf, decF, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::Mul(matIn, decF, brc, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 0, 4, 4, 1});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(dBf, matIn, AscendC::RoundMode::CAST_RINT, CHUNK_SIZE * CHUNK_SIZE);
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(P4Bf16(s, cSub, h, Slot2Off::P4_GAMMA_K), matBf, CHUNK_SIZE * CHUNK_SIZE);
                    AscendC::DataCopy(P4Bf16(s, cSub, h, Slot2Off::P4_GAMMA_KB), dBf, CHUNK_SIZE * CHUNK_SIZE);
                    Fence<AscendC::HardEvent::MTE3_V>();
                }
            }
        }
    }

    __aicore__ __attribute__((noinline)) void Run4EndPair(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t winLen, uint32_t c, uint32_t cSub, uint32_t s, uint32_t K,
        bool singleSegFast, bool isLastSeg, bool hasDht)
    {
        const uint64_t G = t_->groupSize;
        const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
        const uint32_t validTokens =
            (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
        const uint32_t rowBegin = subIdx_ * HALF_CHUNK;
        const uint32_t validRows =
            (validTokens > rowBegin)
                ? ((validTokens - rowBegin) < HALF_CHUNK ? (validTokens - rowBegin) : HALF_CHUNK)
                : 0U;
        const bool hasDhIn = (c + 1U < winLen) || !isLastSeg || hasDht;
        const bool doL2    = (t_->flags & FLAG_USE_QK_L2NORM) != 0;

        auto glocalUb = UbSlice<float>(UB_AUX_C);
        auto keScalar = UbSlice<float>(UB_AUX_D);

        if (validRows == 0) {
            AscendC::Duplicate(glocalUb, 0.0f, HALF_CHUNK);
            AscendC::Duplicate(keScalar, 0.0f, 8);
            Fence<AscendC::HardEvent::V_MTE3>();
            for (uint32_t h = 0; h < pairCount; ++h) {
                AscendC::DataCopy(WinSD(h, c)[WinSdOff::GLOCAL_0 + rowBegin], glocalUb, HALF_CHUNK);
                AscendC::DataCopy(WinSD(h, c)[WinSdOff::KEY_END_0 + subIdx_ * 16U], keScalar, 8);
            }
            Fence<AscendC::HardEvent::MTE3_V>();
            return;
        }

        auto qBf = SlotBf16(0);
        auto kBf = SlotBf16(1);
        auto psBf  = SlotBf16(2);
        auto dosBf = SlotBf16(3);
        auto rdhBf = SlotBf16(4);
        auto aqBf  = SlotBf16(5);
        auto akBf  = SlotBf16(6);
        auto bqkBf = SlotBf16(7);

        auto qF     = SlotF32(0);
        auto kF     = SlotF32(1);
        auto dqAcc  = SlotF32(2);
        auto dkAcc  = SlotF32(3);
        auto curAcc = SlotF32(4);
        auto curF   = SlotF32(5);
        auto prodTmp = UbSlice<float>(UB_MAT32_A); // 8 KiB contiguous

        auto qRstdUb = UbSlice<float>(UB_AUX_I);
        auto kRstdUb = UbSlice<float>(UB_AUX_J);
        auto dotCSum = UbSlice<float>(UB_AUX_H);
        auto dotDSum = UbSlice<float>(UB_MAT32_C);
        const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);

        // ONE SINGLE MTE2 BURST loads q, k (and rstd) + h=0 meta, ps, dos, rdh, aq, ak, bqk!
        if (validRows < HALF_CHUNK) {
            AscendC::Duplicate(qBf, Bf16(0), HALF_CHUNK * K);
            AscendC::Duplicate(kBf, Bf16(0), HALF_CHUNK * K);
            AscendC::PipeBarrier<PIPE_V>();
        }
        SyncBeforeMte2();
        if (directQK_) {
            IssueStridedBf16Rows(qBf, qRaw_, disableL2Stream_, t_->qOffset, t_->qBatchStride, t_->qTokenStride,
                                 t_->qHeadStride, 1ULL, seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows, K);
            IssueStridedBf16Rows(kBf, kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride, t_->kTokenStride,
                                 t_->kHeadStride, 1ULL, seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows, K);
        } else {
            AscendC::DataCopy(qBf, WinQ(c)[rowBegin * K], HALF_CHUNK * K);
            AscendC::DataCopy(kBf, WinK(c)[rowBegin * K], HALF_CHUNK * K);
            if (doL2) {
                AscendC::DataCopy(qRstdUb, WinQRstd(c)[rowBegin], HALF_CHUNK);
                AscendC::DataCopy(kRstdUb, WinKRstd(c)[rowBegin], HALF_CHUNK);
            }
        }
        AscendC::DataCopy(UbSlice<float>(UB_META), WinMeta(0, c), MetaRow::CHUNK_ELEMS);
        AscendC::DataCopy(psBf,  WinPSDOS(0, c)[rowBegin * K], HALF_CHUNK * K);
        AscendC::DataCopy(dosBf, WinPSDOS(0, c)[(CHUNK_SIZE + rowBegin) * K], HALF_CHUNK * K);
        if (hasDhIn) {
            AscendC::DataCopy(rdhBf, WinWM(0, c)[rowBegin * K], HALF_CHUNK * K);
        }
        AscendC::DataCopy(aqBf,  P4Bf16(s, cSub, 0, Slot2Off::P4_AQ_AK)[rowBegin * K], HALF_CHUNK * K);
        AscendC::DataCopy(akBf,  P4Bf16(s, cSub, 0, Slot2Off::P4_AQ_AK)[(CHUNK_SIZE + rowBegin) * K], HALF_CHUNK * K);
        AscendC::DataCopy(bqkBf, P4Bf16(s, cSub, 0, Slot2Off::P4_BQK)[rowBegin * K], HALF_CHUNK * K);
        Fence<AscendC::HardEvent::MTE2_V>();

        AscendC::Cast(qF, qBf, AscendC::RoundMode::CAST_NONE, validRows * K);
        AscendC::Cast(kF, kBf, AscendC::RoundMode::CAST_NONE, validRows * K);

        for (uint32_t h = 0; h < pairCount; ++h) {
            const uint64_t hv = hk * G + pairBegin + h;
            if (h > 0U) {
                SyncBeforeMte2();
                AscendC::DataCopy(UbSlice<float>(UB_META), WinMeta(h, c), MetaRow::CHUNK_ELEMS);
                AscendC::DataCopy(psBf,  WinPSDOS(h, c)[rowBegin * K], HALF_CHUNK * K);
                AscendC::DataCopy(dosBf, WinPSDOS(h, c)[(CHUNK_SIZE + rowBegin) * K], HALF_CHUNK * K);
                if (hasDhIn) {
                    AscendC::DataCopy(rdhBf, WinWM(h, c)[rowBegin * K], HALF_CHUNK * K);
                }
                AscendC::DataCopy(aqBf,  P4Bf16(s, cSub, h, Slot2Off::P4_AQ_AK)[rowBegin * K], HALF_CHUNK * K);
                AscendC::DataCopy(akBf,  P4Bf16(s, cSub, h, Slot2Off::P4_AQ_AK)[(CHUNK_SIZE + rowBegin) * K], HALF_CHUNK * K);
                AscendC::DataCopy(bqkBf, P4Bf16(s, cSub, h, Slot2Off::P4_BQK)[rowBegin * K], HALF_CHUNK * K);
                Fence<AscendC::HardEvent::MTE2_V>();
            }

            auto gmHalf = MetaHalfUb(MetaRow::GAMMA, rowBegin);
            auto bHalf  = MetaHalfUb(MetaRow::BETA_EFF, rowBegin);
            auto rHalf  = MetaHalfUb(MetaRow::R_DECAY, rowBegin);
            auto dbwUb  = MetaHalfUb(MetaRow::DB_WRITE, rowBegin);
            auto dbActH = MetaHalfUb(MetaRow::DB_ACT, rowBegin);
            auto sgSc   = UbSlice<float>(UB_AUX_A);
            auto negBg  = UbSlice<float>(UB_AUX_B);
            auto dotA   = UbSlice<float>(UB_AUX_E);
            auto dotB   = UbSlice<float>(UB_AUX_F);
            auto dotC   = UbSlice<float>(UB_AUX_G);
            auto brc    = UbSlice<float>(UB_BRCB); // 4 x 128-float slots: sgSc, negBg, rHalf, bHalf!

            // Pre-compute & pre-broadcast ALL 4 scale vectors + Cast(dosBf) in parallel!
            AscendC::Muls(sgSc, gmHalf, scale_, HALF_CHUNK);
            AscendC::Mul(negBg, bHalf, gmHalf, HALF_CHUNK);
            AscendC::Brcb(brc[256], rHalf, brcReps, {1, 8});
            AscendC::Brcb(brc[384], bHalf, brcReps, {1, 8});
            AscendC::Duplicate(keScalar, 0.0f, 8);
            AscendC::Cast(curF, dosBf, AscendC::RoundMode::CAST_NONE, validRows * K);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Muls(negBg, negBg, -1.0f, HALF_CHUNK);
            AscendC::Brcb(brc[0], sgSc, brcReps, {1, 8});
            AscendC::PipeBarrier<PIPE_V>();

            // dqH = sg * dO_S^T + A_Q
            auto dqTgt = (h == 0U) ? dqAcc : curAcc;
            AscendC::Brcb(brc[128], negBg, brcReps, {1, 8});
            RowScaleFromBrc(dqTgt, curF, brc[0], validRows, K);
            AscendC::Cast(prodTmp, aqBf, AscendC::RoundMode::CAST_NONE, validRows * K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(dqTgt, dqTgt, prodTmp, validRows * K);
            AscendC::Cast(curF, psBf, AscendC::RoundMode::CAST_NONE, validRows * K);
            AscendC::PipeBarrier<PIPE_V>();

            RowDotF32(dotC, dqTgt, qF, prodTmp, validRows, K);
            if (h == 1U) {
                AscendC::Add(dqAcc, dqAcc, curAcc, validRows * K);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // dkH = (-b*g)*P_S^T + r*R_dH + b*A_K + B_QK
            auto dkTgt = (h == 0U) ? dkAcc : curAcc;
            RowScaleFromBrc(dkTgt, curF, brc[128], validRows, K);
            RowDotF32(dotA, kF, curF, prodTmp, validRows, K);

            if (hasDhIn) {
                auto dotE = UbSlice<float>(UB_AUX_B);
                AscendC::Cast(curF, rdhBf, AscendC::RoundMode::CAST_NONE, validRows * K);
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc(curF, curF, brc[256], validRows, K);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(dkTgt, dkTgt, curF, validRows * K);
                RowDotF32(dotE, kF, curF, prodTmp, validRows, K);
                AscendC::WholeReduceSum(keScalar, dotE, validRows, 1, 1, 1, 1);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::Cast(curF, akBf, AscendC::RoundMode::CAST_NONE, validRows * K);
            AscendC::PipeBarrier<PIPE_V>();
            RowDotF32(dotB, kF, curF, prodTmp, validRows, K);
            RowScaleFromBrc(curF, curF, brc[384], validRows, K);
            AscendC::Cast(prodTmp, bqkBf, AscendC::RoundMode::CAST_NONE, validRows * K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(dkTgt, dkTgt, curF, validRows * K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(dkTgt, dkTgt, prodTmp, validRows * K);
            AscendC::PipeBarrier<PIPE_V>();

            auto dotD = UbSlice<float>(UB_AUX_A);
            RowDotF32(dotD, dkTgt, kF, prodTmp, validRows, K);
            if (h == 1U) {
                AscendC::Add(dkAcc, dkAcc, curAcc, validRows * K);
            }
            if (doL2) {
                if (h == 0U) {
                    AscendC::DataCopy(dotCSum, dotC, HALF_CHUNK);
                    AscendC::DataCopy(dotDSum, dotD, HALF_CHUNK);
                } else {
                    AscendC::Add(dotCSum, dotCSum, dotC, HALF_CHUNK);
                    AscendC::Add(dotDSum, dotDSum, dotD, HALF_CHUNK);
                }
            }

            auto bErase = dotB;
            auto dbetaV = prodTmp;
            auto tmp16  = prodTmp[64];
            AscendC::Mul(tmp16, gmHalf, dotA, HALF_CHUNK);
            AscendC::Sub(glocalUb, dotC, dotD, HALF_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(bErase, dotB, tmp16, HALF_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(dbetaV, dbwUb, bErase, HALF_CHUNK);
            AscendC::Mul(tmp16, bHalf, bErase, HALF_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(dbetaV, dbetaV, dbActH, HALF_CHUNK);
            AscendC::Muls(tmp16, tmp16, 2.0f, HALF_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(glocalUb, glocalUb, tmp16, HALF_CHUNK);
            PrepScalarStore<BetaT>(dbetaV, validRows);
            if (validRows < HALF_CHUNK) {
                Fence<AscendC::HardEvent::V_S>();
                for (uint32_t r = validRows; r < HALF_CHUNK; ++r) {
                    glocalUb.SetValue(r, 0.0f);
                }
                Fence<AscendC::HardEvent::S_V>();
            }

            // ONE single MTE3 burst for WinSD(glocal + key_end) + dbetaRaw_!
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(WinSD(h, c)[WinSdOff::GLOCAL_0 + rowBegin], glocalUb, HALF_CHUNK);
            AscendC::DataCopy(WinSD(h, c)[WinSdOff::KEY_END_0 + subIdx_ * 16U], keScalar, 8);
            IssueScalarStore<BetaT>(dbetaRaw_, dbetaV, seq, chunkTok + rowBegin, hv, validRows);
            Fence<AscendC::HardEvent::MTE3_V>();
        }

        if (doL2) {
            AscendC::Muls(dotCSum, dotCSum, -1.0f, HALF_CHUNK);
            AscendC::Muls(dotDSum, dotDSum, -1.0f, HALF_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            RowAxpyUbF32(dqAcc, qF, dotCSum, prodTmp, validRows, K);
            RowScaleUbF32(dqAcc, dqAcc, qRstdUb, validRows, K);
            RowAxpyUbF32(dkAcc, kF, dotDSum, prodTmp, validRows, K);
            RowScaleUbF32(dkAcc, dkAcc, kRstdUb, validRows, K);
        }

        auto dqBf = SlotBf16(2);
        auto dkBf = SlotBf16(3);
        const bool isFirstPair = (pairBegin == 0ULL);
        const bool isLastPair  = (pairBegin + pairCount >= G);

        if (isFirstPair && isLastPair) {
            AscendC::Cast(dqBf, dqAcc, AscendC::RoundMode::CAST_RINT, validRows * K);
            AscendC::Cast(dkBf, dkAcc, AscendC::RoundMode::CAST_RINT, validRows * K);
            Fence<AscendC::HardEvent::V_MTE3>();
            IssueStoreContigFeatRows(dqRaw_, dqBf, seq, chunkTok + rowBegin, hk, t_->hk, validRows, K);
            IssueStoreContigFeatRows(dkRaw_, dkBf, seq, chunkTok + rowBegin, hk, t_->hk, validRows, K);
            Fence<AscendC::HardEvent::MTE3_V>();
        } else if (singleSegFast) {
            if (!isFirstPair) {
                SyncBeforeMte2();
                AscendC::DataCopy(curAcc, WinDQ(c)[rowBegin * K], HALF_CHUNK * K);
                AscendC::DataCopy(curF,   WinDK(c)[rowBegin * K], HALF_CHUNK * K);
                Fence<AscendC::HardEvent::MTE2_V>();
                AscendC::Add(dqAcc, dqAcc, curAcc, validRows * K);
                AscendC::Add(dkAcc, dkAcc, curF,   validRows * K);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (!isLastPair) {
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(WinDQ(c)[rowBegin * K], dqAcc, HALF_CHUNK * K);
                AscendC::DataCopy(WinDK(c)[rowBegin * K], dkAcc, HALF_CHUNK * K);
                Fence<AscendC::HardEvent::MTE3_V>();
            } else {
                AscendC::Cast(dqBf, dqAcc, AscendC::RoundMode::CAST_RINT, validRows * K);
                AscendC::Cast(dkBf, dkAcc, AscendC::RoundMode::CAST_RINT, validRows * K);
                Fence<AscendC::HardEvent::V_MTE3>();
                IssueStoreContigFeatRows(dqRaw_, dqBf, seq, chunkTok + rowBegin, hk, t_->hk, validRows, K);
                IssueStoreContigFeatRows(dkRaw_, dkBf, seq, chunkTok + rowBegin, hk, t_->hk, validRows, K);
                Fence<AscendC::HardEvent::MTE3_V>();
            }
        } else {
            if (!isFirstPair) {
                auto prevQ = SlotBf16(4);
                auto prevK = SlotBf16(5);
                SyncBeforeMte2();
                IssueContigFeatRows(prevQ, dqRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows, K);
                IssueContigFeatRows(prevK, dkRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows, K);
                Fence<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(curAcc, prevQ, AscendC::RoundMode::CAST_NONE, validRows * K);
                AscendC::Cast(curF,   prevK, AscendC::RoundMode::CAST_NONE, validRows * K);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(dqAcc, dqAcc, curAcc, validRows * K);
                AscendC::Add(dkAcc, dkAcc, curF,   validRows * K);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Cast(dqBf, dqAcc, AscendC::RoundMode::CAST_RINT, validRows * K);
            AscendC::Cast(dkBf, dkAcc, AscendC::RoundMode::CAST_RINT, validRows * K);
            Fence<AscendC::HardEvent::V_MTE3>();
            IssueStoreContigFeatRows(dqRaw_, dqBf, seq, chunkTok + rowBegin, hk, t_->hk, validRows, K);
            IssueStoreContigFeatRows(dkRaw_, dkBf, seq, chunkTok + rowBegin, hk, t_->hk, validRows, K);
            Fence<AscendC::HardEvent::MTE3_V>();
        }
    }

    __aicore__ __attribute__((noinline)) void FinalizeWindowDg(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t winLen, bool isLastSeg, bool hasDht,
        float dALogAcc[2], float dBiasAcc[2])
    {
        const bool outDALog = (t_->flags & FLAG_OUT_DA_LOG) != 0;
        const bool outDBias = (t_->flags & FLAG_OUT_DBIAS) != 0;
        const uint32_t hMine = (pairCount == 2U) ? subIdx_ : 0U;
        const uint32_t cStart = (pairCount == 2U) ? 0U : subIdx_;
        const uint32_t cStep  = (pairCount == 2U) ? 1U : 2U;
        const uint64_t hv = hk * t_->groupSize + pairBegin + hMine;

        auto sdBuf    = UbSlice<float>(UB_AUX_C);
        auto dgStepUb = SlotF32(0);
        auto dgOutUb  = SlotF32(1);
        auto tmp      = SlotF32(2);
        auto matA     = UbSlice<float>(UB_MAT32_A);

        float localDA = 0.0f;
        float localDB = 0.0f;

        for (uint32_t c = cStart; c < winLen; c += cStep) {
            const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
            if (validTokens == 0) {
                continue;
            }
            const bool hasDhIn = (c + 1U < winLen) || !isLastSeg || hasDht;

            SyncBeforeMte2();
            AscendC::DataCopy(sdBuf, WinSD(hMine, c), 96);
            AscendC::DataCopy(MetaRowUb(MetaRow::DG_GATE), WinMeta(hMine, c)[MetaRow::DG_GATE * CHUNK_SIZE], CHUNK_SIZE);
            if (outDALog) {
                AscendC::DataCopy(MetaRowUb(MetaRow::G_STEP), WinMeta(hMine, c)[MetaRow::G_STEP * CHUNK_SIZE], CHUNK_SIZE);
            }
            if (hasDhIn) {
                Fence<AscendC::HardEvent::MTE2_S>();
            }
            Fence<AscendC::HardEvent::MTE2_V>();

            const float endpoint = hasDhIn
                ? (GetLam(hMine, c) * (sdBuf.GetValue(WinSdOff::STATE_DOT_0) + sdBuf.GetValue(WinSdOff::STATE_DOT_1)) +
                   (sdBuf.GetValue(WinSdOff::KEY_END_0) + sdBuf.GetValue(WinSdOff::KEY_END_1)))
                : 0.0f;

            auto glAll = sdBuf[WinSdOff::GLOCAL_0];
            AscendC::Mul(matA, UbSlice<float>(UB_MASK_GE), glAll, CHUNK_SIZE, CHUNK_SIZE, {1, 1, 1, 4, 4, 0});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(dgStepUb, matA, CHUNK_SIZE, CHUNK_SIZE, 1, 1, 4);
            AscendC::PipeBarrier<PIPE_V>();
            if (hasDhIn) {
                AscendC::Adds(dgStepUb, dgStepUb, endpoint, CHUNK_SIZE);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::Mul(dgOutUb, dgStepUb, MetaRowUb(MetaRow::DG_GATE), CHUNK_SIZE);
            AscendC::PipeBarrier<PIPE_V>();

            if (outDALog) {
                AscendC::Mul(tmp, dgStepUb, MetaRowUb(MetaRow::G_STEP), CHUNK_SIZE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(tmp, tmp, validTokens, 1, 1, 1, 1);
                Fence<AscendC::HardEvent::V_S>();
                localDA += tmp.GetValue(0);
            }
            if (outDBias) {
                AscendC::WholeReduceSum(tmp, dgOutUb, validTokens, 1, 1, 1, 1);
                Fence<AscendC::HardEvent::V_S>();
                localDB += tmp.GetValue(0);
            }
            StoreScalarRange<GateT>(dgRaw_, dgOutUb, seq, chunkTok, hv, validTokens);
        }

        if (outDALog || outDBias) {
            auto handoff = UbSlice<float>(UB_AUX_D);
            if (subIdx_ == 1U) {
                handoff.SetValue(0, localDA);
                handoff.SetValue(1, localDB);
                Fence<AscendC::HardEvent::S_MTE3>();
                AscendC::DataCopy(Slot2F32(0, Slot2Off::AIV_RED_TMP), handoff, 8);
                Fence<AscendC::HardEvent::MTE3_MTE2>();
            }
            SyncAivSubBlocks();
            if (subIdx_ == 0U) {
                SyncBeforeMte2();
                AscendC::DataCopy(handoff, Slot2F32(0, Slot2Off::AIV_RED_TMP), 8);
                Fence<AscendC::HardEvent::MTE2_S>();
                const float peerDA = handoff.GetValue(0);
                const float peerDB = handoff.GetValue(1);
                if (pairCount == 2U) {
                    dALogAcc[0] += localDA;
                    dBiasAcc[0] += localDB;
                    dALogAcc[1] += peerDA;
                    dBiasAcc[1] += peerDB;
                } else {
                    dALogAcc[0] += localDA + peerDA;
                    dBiasAcc[0] += localDB + peerDB;
                }
            }
            SyncAivSubBlocks();
        }
    }

    __aicore__ __attribute__((noinline)) void RunPass4(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t winLen, uint32_t K,
        bool singleSegFast, bool isLastSeg, bool hasDht,
        float dALogAcc[2], float dBiasAcc[2])
    {
        const uint32_t numBlks = (winLen + 1U) >> 1;
        for (uint32_t b = 0; b < numBlks; ++b) {
            const uint32_t s = b & 1U;
            const uint32_t c0 = b << 1;
            const uint32_t cnt = (c0 + 2U <= winLen) ? 2U : (winLen - c0);
            Prep4BBlock(c0, cnt, pairCount, s);
            NotifyCross<PIPE_MTE3>(FlagAivToAic(s));
            if (b > 0U) {
                const uint32_t prevS = s ^ 1U;
                const uint32_t prevC0 = (b - 1U) << 1;
                WaitCross(FlagAicToAiv(prevS));
                Run4EndPair(seq, hk, pairBegin, pairCount, cBegin, winLen, prevC0, 0U, prevS, K, singleSegFast, isLastSeg, hasDht);
                Run4EndPair(seq, hk, pairBegin, pairCount, cBegin, winLen, prevC0 + 1U, 1U, prevS, K, singleSegFast, isLastSeg, hasDht);
            }
        }
        if (numBlks > 0U) {
            const uint32_t lastB = numBlks - 1U;
            const uint32_t lastS = lastB & 1U;
            const uint32_t lastC0 = lastB << 1;
            const uint32_t lastCnt = (lastC0 + 2U <= winLen) ? 2U : (winLen - lastC0);
            WaitCross(FlagAicToAiv(lastS));
            for (uint32_t cSub = 0; cSub < lastCnt; ++cSub) {
                Run4EndPair(seq, hk, pairBegin, pairCount, cBegin, winLen, lastC0 + cSub, cSub, lastS, K, singleSegFast, isLastSeg, hasDht);
            }
        }
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        SyncAivSubBlocks();
        FinalizeWindowDg(seq, hk, pairBegin, pairCount, cBegin, winLen, isLastSeg, hasDht, dALogAcc, dBiasAcc);
    }

    // ---- Deterministic dA_log / dBias reduction across cores ----
    __aicore__ inline uint64_t RedRowFloats() const
    {
        return ((t_->hv + 127ULL) / 128ULL) * 128ULL;
    }

    __aicore__ inline AscendC::GlobalTensor<float> GlobalRedGm() const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + t_->globalRedOffset));
    }

    __aicore__ __attribute__((noinline)) void ZeroGlobalRedRow()
    {
        auto red = GlobalRedGm();
        const uint64_t rowF = RedRowFloats();
        const uint64_t aOff = coreIdx_ * rowF;
        const uint64_t bOff = (t_->blockDim + coreIdx_) * rowF;
        auto zBuf = UbSlice<float>(UB_ST_F1);
        for (uint64_t off = 0; off < rowF; off += 128) {
            AscendC::Duplicate(zBuf, 0.0f, 128);
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(red[aOff + off], zBuf, 128);
            AscendC::DataCopy(red[bOff + off], zBuf, 128);
            Fence<AscendC::HardEvent::MTE3_V>();
        }
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ __attribute__((noinline)) void AccumGlobalRed(uint64_t hv, float da, float db, bool outA, bool outB)
    {
        auto red = GlobalRedGm();
        const uint64_t rowF = RedRowFloats();
        auto tmp = UbSlice<float>(UB_AUX_A);
        AscendC::DataCopyExtParams cp{1, sizeof(float), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        if (outA) {
            const uint64_t off = coreIdx_ * rowF + hv;
            SyncBeforeMte2();
            AscendC::DataCopyPad(tmp, red[off], cp, pad);
            Fence<AscendC::HardEvent::MTE2_S>();
            tmp.SetValue(0, tmp.GetValue(0) + da);
            Fence<AscendC::HardEvent::S_MTE3>();
            AscendC::DataCopyPad(red[off], tmp, cp);
            Fence<AscendC::HardEvent::MTE3_MTE2>();
        }
        if (outB) {
            const uint64_t off = (t_->blockDim + coreIdx_) * rowF + hv;
            SyncBeforeMte2();
            AscendC::DataCopyPad(tmp, red[off], cp, pad);
            Fence<AscendC::HardEvent::MTE2_S>();
            tmp.SetValue(0, tmp.GetValue(0) + db);
            Fence<AscendC::HardEvent::S_MTE3>();
            AscendC::DataCopyPad(red[off], tmp, cp);
            Fence<AscendC::HardEvent::MTE3_MTE2>();
        }
    }

    __aicore__ __attribute__((noinline)) void FinalizeGlobalRed(bool outA, bool outB)
    {
        auto red = GlobalRedGm();
        const uint64_t rowF = RedRowFloats();
        auto rowBuf = UbSlice<float>(UB_ST_F1);
        auto outBuf = UbSlice<float>(UB_ST_F2);
        const uint32_t hv32 = static_cast<uint32_t>(t_->hv);
        const uint32_t hvPad = static_cast<uint32_t>(((t_->hv + 7ULL) / 8ULL) * 8ULL);
        AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(hv32 * sizeof(float)), 0, 0, 0};
        if (outA) {
            AscendC::Duplicate(outBuf, 0.0f, hvPad);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint64_t c = 0; c < t_->blockDim; ++c) {
                SyncBeforeMte2();
                AscendC::DataCopy(rowBuf, red[c * rowF], hvPad);
                Fence<AscendC::HardEvent::MTE2_V>();
                AscendC::Add(outBuf, outBuf, rowBuf, hvPad);
                AscendC::PipeBarrier<PIPE_V>();
            }
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopyPad(MakeGm(dALogRaw_), outBuf, cpOut);
            Fence<AscendC::HardEvent::MTE3_V>();
        }
        if (outB) {
            AscendC::Duplicate(outBuf, 0.0f, hvPad);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint64_t c = 0; c < t_->blockDim; ++c) {
                SyncBeforeMte2();
                AscendC::DataCopy(rowBuf, red[(t_->blockDim + c) * rowF], hvPad);
                Fence<AscendC::HardEvent::MTE2_V>();
                AscendC::Add(outBuf, outBuf, rowBuf, hvPad);
                AscendC::PipeBarrier<PIPE_V>();
            }
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopyPad(MakeGm(dBiasRaw_), outBuf, cpOut);
            Fence<AscendC::HardEvent::MTE3_V>();
        }
    }

    const FlashGdnGradTilingData *__restrict t_ = nullptr;
    GM_ADDR wsRaw_ = nullptr;
    __gm__ Bf16    *qRaw_ = nullptr, *kRaw_ = nullptr, *vRaw_ = nullptr, *dORaw_ = nullptr;
    __gm__ Bf16    *aqkRaw_ = nullptr, *akkRaw_ = nullptr, *vNewRaw_ = nullptr, *qgRaw_ = nullptr, *kgRaw_ = nullptr;
    __gm__ Bf16    *dqRaw_ = nullptr, *dkRaw_ = nullptr, *dvRaw_ = nullptr;
    __gm__ GateT   *gRaw_ = nullptr, *dgRaw_ = nullptr;
    __gm__ BetaT   *betaRaw_ = nullptr, *dbetaRaw_ = nullptr;
    __gm__ float   *dhtRaw_ = nullptr, *initRaw_ = nullptr, *csRaw_ = nullptr, *gCsRaw_ = nullptr;
    __gm__ float   *qRstdRaw_ = nullptr, *kRstdRaw_ = nullptr, *bSigRaw_ = nullptr;
    __gm__ float   *aLogRaw_ = nullptr, *dtBiasRaw_ = nullptr, *dh0Raw_ = nullptr, *dALogRaw_ = nullptr, *dBiasRaw_ = nullptr;
    __gm__ int64_t *cuRaw_ = nullptr;

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;

    uint32_t subIdx_ = 0;
    uint64_t coreIdx_ = 0;
    CoreWorkspaceOffsets ws_{};
    float scale_ = 1.0f;
    bool directQK_ = false;
    bool directDO_ = false;
    bool disableL2Stream_ = false;
};

} // namespace GDN::FlashBwd::Arch22

#endif // FLASH_GDN_GRAD_ARCH22_VEC_H
