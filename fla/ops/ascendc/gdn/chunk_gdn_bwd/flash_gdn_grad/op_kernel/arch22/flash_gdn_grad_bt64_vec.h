/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef FLASH_GDN_GRAD_ARCH22_BT64_VEC_H
#define FLASH_GDN_GRAD_ARCH22_BT64_VEC_H

#include "../flash_gdn_grad_common.h"
#include <type_traits>

namespace GDN::FlashBwd::Arch22 {

// Ultra-fast BT=64, K=128, V=128, directQK, directDO ReWY + Gram-Free Vector kernel.
// HALF_BT=32 rows/AIV doubles vector batch size and halves PipeBarrier bubbles & S/dH recurrence steps!
template <typename GateT, typename BetaT>
class FlashGdnGradBt64Vec {
    using Bf16 = bfloat16_t;

    static constexpr uint32_t BT   = 64;
    static constexpr uint32_t HBT  = 32;
    static constexpr uint32_t KD   = 128;
    static constexpr uint32_t VD   = 128;
    static constexpr uint32_t MAX_SEG_CHUNKS_64 = 80;
    static_assert(3U * MAX_SEG_CHUNKS_64 * sizeof(float) <= 1024U, "UB_LAM overflow for seg<=80");

    // Fixed tiny UB header: 0 .. 12.5 KiB (supports MAX_SEG_CHUNKS = 64 in UB_LAM!)
    static constexpr uint32_t UB_META       = 0;        // 2048 B (8 x 64 fp32)
    static constexpr uint32_t UB_AUX_SCAT   = 2048;     // 2048 B (64 x 32B strided scalar IO staging)
    static constexpr uint32_t UB_GATHER_OFF = 4096;     // 256 B  (uint32_t[64] = {0,32,...,2016})
    static constexpr uint32_t UB_LAM        = 4352;     // 1024 B (lam[4][64] fp32 -> supports BIG_SEG <= 64!)
    static constexpr uint32_t UB_BRCB       = 5440;     // 4096 B (320 mod 512 -> ZERO bank conflicts with all SLOTs!)
    static constexpr uint32_t UB_AUX_0      = 9728;     // 512 B  (dotA / aux / WinSD[0..127])
    static constexpr uint32_t UB_AUX_1      = 10240;    // 512 B  (dotB / aux)
    static constexpr uint32_t UB_AUX_2      = 10752;    // 512 B  (dotC / glocal)
    static constexpr uint32_t UB_AUX_3      = 11264;    // 512 B  (keScalar / state_dot)
    static constexpr uint32_t UB_AUX_4      = 11776;    // 512 B  (sgSc / dotD)
    static constexpr uint32_t UB_AUX_5      = 12288;    // 512 B  (negBg / dotE)

    // State-Mode UB (Fused P1FB+P2 & Pass 3): 12.5 KiB .. 184 KiB (supports 2-head AND 3-head!)
    static constexpr uint32_t STATE_F32_BYTES  = 32768; // 64 * 128 * 4B
    static constexpr uint32_t STATE_F32_STRIDE = 32768 + 64; // 32,832 B (64B bank-staggered across StateUb(0/1/2)!)
    static constexpr uint32_t STATE_BF16_BYTES = 16384; // 64 * 128 * 2B
    static constexpr uint32_t UB_STATE_0       = 12800;                           // 12,800 (0 mod 512)
    static constexpr uint32_t UB_STATE_1       = UB_STATE_0 + STATE_F32_STRIDE;   // 45,632 (64 mod 512 -> V68 5.97ms aiv_vec_time!)
    static constexpr uint32_t UB_STATE_2       = UB_STATE_1 + STATE_F32_STRIDE;   // 78,464 (128 mod 512, 3-head mode!)
    static constexpr uint32_t UB_ST_WORK       = UB_STATE_1 + STATE_F32_BYTES;    // 78,400 (UB_ST_F1 = 256 mod 512 -> exact anti-phase vs UB_STATE_0!)
    static constexpr uint32_t UB_ST_WORK3      = UB_STATE_2 + STATE_F32_BYTES;    // 111,232 (75.3 KiB unified 3-head P2/P3 work!)

    // Inside UB_ST_WORK (Pass 2 & Pass 3 Step 3A: 192B staggered slots eliminate Ascend 910B UB bank conflicts!)
    static constexpr uint32_t SLOT_F32_BYTES   = 16384 + 192; // 16576 B (gcd(192,512)=64 -> 8 unique banks!)
    static constexpr uint32_t SLOT_BF16_BYTES  = 8192  + 192; //  8384 B
    static constexpr uint32_t UB_ST_BF_BASE    = UB_ST_WORK + 4 * SLOT_F32_BYTES;

    // Inside UB_ST_WORK (Pass 2B & Pass 3B state updates: ping-pong BF0 & BF1 for MTE2||V||MTE3 overlap!)
    static constexpr uint32_t UB_ST_F1         = UB_ST_WORK + 192;
    static constexpr uint32_t UB_ST_F2         = UB_ST_F1 + STATE_F32_BYTES + 192;
    static constexpr uint32_t UB_ST_BF0        = UB_ST_F2 + STATE_F32_BYTES + 192;
    static constexpr uint32_t UB_ST_BF1        = UB_ST_BF0 + STATE_BF16_BYTES + 192;

    // Non-State-Mode UB (PrepareWindowMeta, Pass 1FA, Mini-P1B, Pass 4): 12.5 KiB .. 184 KiB (171.5 KiB!)
    static constexpr uint32_t UB_FREE_BASE     = 12800;
    // Pass 4 Run4EndPair: 7 staggered FP32 + 6 staggered BF16 (+320B -> ZERO bank conflicts across all 5 BF16->FP32 casts!)
    static constexpr uint32_t UB_P4_F32_BASE   = UB_FREE_BASE;
    static constexpr uint32_t UB_P4_BF_BASE    = UB_P4_F32_BASE + 7 * SLOT_F32_BYTES + 320U;
    static constexpr uint32_t UB_P4_NEG_MSL    = UB_P4_BF_BASE + 6 * SLOT_BF16_BYTES;

    // Matrix-64 scratch inside UB_FREE_BASE (192B bank-group staggered!)
    static constexpr uint32_t UB_MAT64_0       = UB_FREE_BASE;
    static constexpr uint32_t UB_MAT64_1       = UB_MAT64_0 + SLOT_F32_BYTES;
    static constexpr uint32_t UB_MAT64_2       = UB_MAT64_1 + SLOT_F32_BYTES;
    static constexpr uint32_t UB_MAT64_3       = UB_MAT64_2 + SLOT_F32_BYTES;
    static constexpr uint32_t UB_MAT64_4       = UB_MAT64_3 + SLOT_F32_BYTES;
    static constexpr uint32_t UB_MAT64_BF0     = UB_MAT64_4 + SLOT_F32_BYTES;
    static constexpr uint32_t UB_MAT64_BF1     = UB_MAT64_BF0 + SLOT_BF16_BYTES;
    static constexpr uint32_t UB_MAT64_BF2     = UB_MAT64_BF1 + SLOT_BF16_BYTES;
    static constexpr uint32_t UB_MAT64_BF3     = UB_MAT64_BF2 + SLOT_BF16_BYTES;

    // SPRINT V59/V68: 190 KiB UB (2 KiB below 192 KiB physical UB) holds 8 KiB CacheA constants resident above dsBf1!
    static constexpr uint32_t BT64_UB_BYTES = 190U * 1024U; // 194,560 B
    static constexpr uint32_t UB_CACHE_FLIP = 185856U;      // 4096 B (0 mod 512)
    static constexpr uint32_t UB_CACHE_MSL  = 190016U;      // 2048 B (64 mod 512)
    static constexpr uint32_t UB_CACHE_AUX  = 192256U;      // 2048 B (256 mod 512 -> 194,304 <= 194,560!)
    static_assert(UB_ST_WORK + 91072U + 16384U <= UB_CACHE_FLIP, "dsBf1 overlaps UB_CACHE_FLIP");
    static_assert(UB_CACHE_AUX + 2048U <= BT64_UB_BYTES, "UB_CACHE_AUX overflow");
    static_assert(UB_AUX_5 + 512 <= UB_STATE_0, "BT64 UB header overflow");
    static_assert(UB_ST_BF_BASE + 5 * SLOT_BF16_BYTES <= UB_TOTAL_BYTES, "BT64 State-mode UB overflow");
    static_assert(UB_ST_WORK3 + 2 * SLOT_F32_BYTES + 5 * SLOT_BF16_BYTES <= UB_TOTAL_BYTES, "BT64 3-head P3 UB overflow");
    static_assert(UB_ST_BF1 + STATE_BF16_BYTES <= UB_TOTAL_BYTES, "BT64 State-update UB overflow");
    static_assert(UB_ST_WORK3 + 6U * (2048U * 4U + 192U) + 6U * (2048U * 2U + 192U) <= UB_TOTAL_BYTES,
                  "BT64 Prep4BInPlace 3-head UB overflow");
    static_assert(UB_P4_NEG_MSL + 8192 <= UB_TOTAL_BYTES, "BT64 Pass4 UB overflow");
    static_assert(UB_MAT64_BF3 + 8192 <= UB_TOTAL_BYTES, "BT64 Mat64 UB overflow");

public:
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR dO,
        GM_ADDR dht, GM_ADDR initialState,
        GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens,
        GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dh0, GM_ADDR dg,
        GM_ADDR dbeta, GM_ADDR dALog, GM_ADDR dBias,
        GM_ADDR workspace, const FlashGdnGradTilingData *__restrict tiling)
    {
        t_ = tiling;
        wsRaw_     = workspace;
        qRaw_      = reinterpret_cast<__gm__ Bf16 *>(q);
        kRaw_      = reinterpret_cast<__gm__ Bf16 *>(k);
        vRaw_      = reinterpret_cast<__gm__ Bf16 *>(v);
        gRaw_      = reinterpret_cast<__gm__ GateT *>(g);
        betaRaw_   = reinterpret_cast<__gm__ BetaT *>(beta);
        dORaw_     = reinterpret_cast<__gm__ Bf16 *>(dO);
        dhtRaw_    = reinterpret_cast<__gm__ float *>(dht);
        initRaw_   = reinterpret_cast<__gm__ float *>(initialState);
        aLogRaw_   = reinterpret_cast<__gm__ float *>(aLog);
        dtBiasRaw_ = reinterpret_cast<__gm__ float *>(dtBias);
        cuRaw_     = reinterpret_cast<__gm__ int64_t *>(cuSeqlens);
        dqRaw_     = reinterpret_cast<__gm__ Bf16 *>(dq);
        dkRaw_     = reinterpret_cast<__gm__ Bf16 *>(dk);
        dvRaw_     = reinterpret_cast<__gm__ Bf16 *>(dv);
        dh0Raw_    = reinterpret_cast<__gm__ float *>(dh0);
        dgRaw_     = reinterpret_cast<__gm__ GateT *>(dg);
        dbetaRaw_  = reinterpret_cast<__gm__ BetaT *>(dbeta);
        dALogRaw_  = reinterpret_cast<__gm__ float *>(dALog);
        dBiasRaw_  = reinterpret_cast<__gm__ float *>(dBias);

        subIdx_ = static_cast<uint32_t>(AscendC::GetSubBlockIdx());
        coreIdx_ = static_cast<uint64_t>(AscendC::GetBlockIdx() / AscendC::GetSubBlockNum());
        ws_.Init(coreIdx_, t_);
        targetHeadsBase_ = ws_.headsBase;
        targetScratchBase_ = ws_.scratchBase;
        aBank_ = 0U;
        mBank_ = 0U;
        scale_ = BitsToFloat(t_->scaleBits);
        disableL2Stream_ = false;
        disableL2VDO_ = (t_->batchSize * t_->seqLen * t_->hv >= 65536ULL);
        disableL2Out_ = true;
        cacheWinA4K_ = (t_->flags & FLAG_CACHE_WINA4K) != 0ULL;

        pipe_.InitBuffer(ub_, BT64_UB_BYTES);
        InitGatherOff();
    }

    __aicore__ __attribute__((noinline)) void InitConstTables()
    {
        // CONST_EYE64_BF16 stores: eye32(+0..2K) + strictU32(+2K..4K)!
        if (subIdx_ == 0U) {
            auto preOff = UbSlice<uint32_t>(UB_MAT64_0);
            auto sufOff = UbSlice<uint32_t>(UB_MAT64_0 + 2048);
            auto e32    = UbSlice<float>(UB_MAT64_1);
            auto u32    = UbSlice<float>(UB_MAT64_1 + 4096);
            auto mBf    = UbSlice<Bf16>(UB_MAT64_BF0);
            InitPrefixScan64Offs(preOff);
            InitSuffixScan64Offs(sufOff);
            VecDupF32(e32, 0.0f, HBT * HBT);
            VecDupF32(u32, 1.0f, HBT * HBT);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < HBT; ++r) VecDupF32(u32[r * HBT], 0.0f, r + 1U);
            Fence<AscendC::HardEvent::V_S>();
            for (uint32_t r = 0; r < HBT; ++r) e32.SetValue(r * HBT + r, 1.0f);
            Fence<AscendC::HardEvent::S_V>();
            VecCastF32ToBf16(mBf, e32, HBT * HBT);
            VecCastF32ToBf16(mBf[HBT * HBT], u32, HBT * HBT);
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(ConstU32(Slot2Off64::CONST_PREFIX_OFFS), preOff, 384);
            AscendC::DataCopy(ConstU32(Slot2Off64::CONST_SUFFIX_OFFS), sufOff, 384);
            AscendC::DataCopy(ConstBf16(Slot2Off64::CONST_EYE64_BF16), mBf, 2 * HBT * HBT);
            if (cacheWinA4K_) {
                auto flipOff = UbSlice<uint32_t>(UB_MAT64_2);
                Fence<AscendC::HardEvent::V_S>();
                for (uint32_t r = 0; r < HBT; ++r) {
                    for (uint32_t c = 0; c < HBT; ++c) {
                        flipOff.SetValue(r * HBT + c, ((HBT - 1U - r) * HBT + (HBT - 1U - c)) * 2U);
                    }
                }
                Fence<AscendC::HardEvent::S_MTE3>();
                AscendC::DataCopy(ConstU32(Slot2Off64::CONST_FLIP32_OFFS), flipOff, HBT * HBT);
            }
        } else {
            auto mF  = UbSlice<float>(UB_MAT64_0);
            auto mF2 = UbSlice<float>(UB_MAT64_1);
            auto b0  = UbSlice<Bf16>(UB_MAT64_BF0);
            auto b1  = UbSlice<Bf16>(UB_MAT64_BF1);
            VecDupF32(mF,  0.0f, BT * BT);
            VecDupF32(mF2, 0.0f, BT * BT);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < BT; ++r) VecDupF32(mF[r * BT], 1.0f, r + 1U);
            for (uint32_t r = 1; r < BT; ++r) VecDupF32(mF2[r * BT], -1.0f, r);
            AscendC::PipeBarrier<PIPE_V>();
            VecCastF32ToBf16(b0, mF,  BT * BT);
            VecCastF32ToBf16(b1, mF2, BT * BT);
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(ConstBf16(Slot2Off64::CONST_MLE64_BF16),     b0, BT * BT);
            AscendC::DataCopy(ConstBf16(Slot2Off64::CONST_NEG_MSL64_BF16), b1, BT * BT);
            if (cacheWinA4K_) {
                auto mSL  = UbSlice<uint16_t>(UB_MAT64_2);
                auto mSU  = UbSlice<uint16_t>(UB_MAT64_2 + 2048U);
                auto mEye = UbSlice<uint16_t>(UB_MAT64_2 + 4096U);
                AscendC::Duplicate(mSL,  static_cast<uint16_t>(0U), 128ULL, 8, 1, 8);
                AscendC::Duplicate(mSU,  static_cast<uint16_t>(0U), 128ULL, 8, 1, 8);
                AscendC::Duplicate(mEye, static_cast<uint16_t>(0U), 128ULL, 8, 1, 8);
                Fence<AscendC::HardEvent::V_S>();
                for (uint32_t r = 0; r < HBT; ++r) {
                    mEye.SetValue(r * HBT + r, static_cast<uint16_t>(0x3F80U));
                    for (uint32_t c = 0; c < r; ++c) mSL.SetValue(r * HBT + c, static_cast<uint16_t>(0xFFFFU));
                    for (uint32_t c = r + 1U; c < HBT; ++c) mSU.SetValue(r * HBT + c, static_cast<uint16_t>(0xFFFFU));
                }
                Fence<AscendC::HardEvent::S_MTE3>();
                AscendC::DataCopy(ConstU16(Slot2Off64::CONST_MASKSL32_U16), mSL,  HBT * HBT);
                AscendC::DataCopy(ConstU16(Slot2Off64::CONST_MASKSU32_U16), mSU,  HBT * HBT);
                AscendC::DataCopy(ConstU16(Slot2Off64::CONST_EYE32_U16),    mEye, HBT * HBT);
            }
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        SyncAivSubBlocks();
    }

    __aicore__ inline void Process()
    {
        const bool hasInitState = (t_->flags & FLAG_HAS_INIT_STATE) != 0;
        const bool hasDht = (t_->flags & FLAG_HAS_DHT) != 0;
        const bool outDh0 = (t_->flags & FLAG_OUT_DH0) != 0;
        const bool outDALog = (t_->flags & FLAG_OUT_DA_LOG) != 0;
        const bool outDBias = (t_->flags & FLAG_OUT_DBIAS) != 0;
        const uint64_t G = t_->groupSize;
        const uint64_t seg = t_->segChunks;

        InitConstTables();

        AscendC::GlobalTensor<int64_t> cuGm;
        if ((t_->flags & FLAG_IS_VARLEN) != 0) {
            cuGm.SetGlobalBuffer(cuRaw_);
        }

        if ((outDALog || outDBias) && subIdx_ == 0) {
            ZeroGlobalRedRow();
        }

        if ((t_->flags & FLAG_COOP_20) != 0ULL) {
            ProcessCoop20();
            if (outDALog || outDBias) {
                AscendC::SyncAll<false>();
                if (coreIdx_ == 0 && subIdx_ == 0) {
                    FinalizeGlobalRed(outDALog, outDBias);
                }
            }
            return;
        }

        VarlenLptScheduler64 sched;
        sched.Init(coreIdx_, t_, cuGm);
        uint64_t seqIdx = 0;
        uint64_t hk = 0;
        while (sched.Next(seqIdx, hk)) {
            const SeqMeta seq = ResolveSeq64(seqIdx, t_, cuGm);

            if (seq.numChunks == 0) {
                if (outDh0) {
                    for (uint64_t gIdx = 0; gIdx < G; ++gIdx) {
                        const uint64_t hv = hk * G + gIdx;
                        LoadOptionalStateToUb(0, dhtRaw_, seqIdx, hv, hasDht);
                        StoreStateUbToGm(0, MakeGm(dh0Raw_)[(seqIdx * t_->hv + hv) * KD * VD]);
                    }
                }
                continue;
            }

            const uint64_t numSegs = (seq.numChunks + seg - 1ULL) / seg;
            const uint64_t stepH = (t_->winMetaBytes >= 1ULL && t_->winMetaBytes <= 4ULL)
                ? t_->winMetaBytes
                : ((G == 3ULL) ? 3ULL : 2ULL);

            for (uint64_t pairBegin = 0; pairBegin < G; pairBegin += stepH) {
                const uint32_t pairCount = static_cast<uint32_t>((pairBegin + stepH < G) ? stepH : (G - pairBegin));
                float dALogAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dBiasAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                if (numSegs == 1ULL) {
                    const uint32_t winLen = static_cast<uint32_t>(seq.numChunks);
                    curSegIsLast_ = true;
                    curSegCBegin_ = 0ULL;
                    RunPass1FAkk(seq, hk, pairBegin, pairCount, 0ULL, winLen, true);
                    LoadPairOptionalState(pairCount, initRaw_, seqIdx, hk, pairBegin, hasInitState);
                    if (pairCount == 2U) {
                        RunFused1FBAndP2Pair2(seq, hk, pairBegin, 0ULL, 0U, winLen, winLen, true, true, hasInitState, true);
                    } else {
                        for (uint32_t c0 = 0; c0 < winLen; c0 += 8U) {
                            const uint32_t mLen = (c0 + 8U < winLen) ? 8U : (winLen - c0);
                            RunMiniPass1FB(seq, hk, pairBegin, pairCount, c0, c0, mLen, (c0 == 0U));
                            RunMiniPass2(seq, hk, pairCount, c0, c0, c0, winLen, mLen, (c0 == 0U), true, hasInitState);
                        }
                    }

                    LoadPairOptionalState(pairCount, dhtRaw_, seqIdx, hk, pairBegin, hasDht);
                    StorePairMiniDh(pairCount);
                    const uint32_t numMini = (winLen + 7U) >> 3;
                    for (int32_t m = static_cast<int32_t>(numMini) - 1; m >= 0; --m) {
                        const uint32_t cStart = static_cast<uint32_t>(m) << 3;
                        const uint32_t mLen = (cStart + 8U < winLen) ? 8U : (winLen - cStart);
                        const bool isLastMini = (m + 1 == static_cast<int32_t>(numMini));
                        RunMiniPass1B(seq, pairCount, 0ULL, cStart, mLen);
                        RunPass3(seq, hk, pairBegin, pairCount, 0ULL, cStart, mLen, isLastMini, hasDht, true);
                        NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_2);
                        if (m > 0) {
                            StorePairMiniDh(pairCount);
                        } else if (outDh0) {
                            StorePairDh0(pairCount, seqIdx, hk, pairBegin);
                        }
                        RunPass4(seq, hk, pairBegin, pairCount, 0ULL, cStart, mLen, isLastMini, hasDht, dALogAcc, dBiasAcc, 0U, 0U, false);
                    }
                } else {
                    LoadPairOptionalState(pairCount, initRaw_, seqIdx, hk, pairBegin, hasInitState);
                    StorePairCkpt(pairCount, 0ULL);
                    for (uint64_t s = 0; s < numSegs; ++s) {
                        uint64_t cBegin = 0;
                        uint32_t winLen = 0;
                        GetSegRange64(seq.numChunks, seg, numSegs, s, cBegin, winLen);
                        const bool isLastSeg = (s + 1ULL == numSegs);
                        curSegIsLast_ = isLastSeg;
                        curSegCBegin_ = cBegin;
                        RunPass1FAkk(seq, hk, pairBegin, pairCount, cBegin, winLen, isLastSeg);
                        const bool doPackCache = cacheWinA4K_ && !isLastSeg;
                        if (doPackCache && pairCount != 2U) {
                            WaitCross(FLAG_AIC_TO_AIV_PRPS_0);
                            PackWinASegToCache(cBegin, winLen);
                        }
                        LoadPairCkpt(pairCount, s);
                        if (pairCount == 2U) {
                            RunFused1FBAndP2Pair2(seq, hk, pairBegin, cBegin, 0U, winLen, winLen, (s == 0ULL), isLastSeg, hasInitState, true, doPackCache ? 1U : 0U);
                        } else {
                            for (uint32_t c0 = 0; c0 < winLen; c0 += 8U) {
                                const uint32_t mLen = (c0 + 8U < winLen) ? 8U : (winLen - c0);
                                RunMiniPass1FB(seq, hk, pairBegin, pairCount, cBegin + c0, c0, mLen, (c0 == 0U) && !doPackCache);
                                RunMiniPass2(seq, hk, pairCount, cBegin + c0, c0, c0, winLen, mLen,
                                             (s == 0ULL && c0 == 0U), isLastSeg, hasInitState);
                            }
                        }
                        if (!isLastSeg) StorePairCkpt(pairCount, s + 1ULL);
                    }
                    LoadPairOptionalState(pairCount, dhtRaw_, seqIdx, hk, pairBegin, hasDht);
                    StorePairMiniDh(pairCount);
                    for (int64_t s = static_cast<int64_t>(numSegs) - 1; s >= 0; --s) {
                        uint64_t cBegin = 0;
                        uint32_t winLen = 0;
                        GetSegRange64(seq.numChunks, seg, numSegs, static_cast<uint64_t>(s), cBegin, winLen);
                        const bool isLastSeg = (s + 1 == static_cast<int64_t>(numSegs));
                        curSegIsLast_ = isLastSeg;
                        curSegCBegin_ = cBegin;
                        if (!isLastSeg) {
                            if (cacheWinA4K_) {
                                if (pairCount != 2U) {
                                    UnpackCacheAToWinASeg(seq, cBegin, winLen);
                                }
                            } else {
                                RunPass1FAkk(seq, hk, pairBegin, pairCount, cBegin, winLen, true);
                            }
                            LoadPairCkpt(pairCount, static_cast<uint64_t>(s));
                            if (pairCount == 2U) {
                                RunFused1FBAndP2Pair2(seq, hk, pairBegin, cBegin, 0U, winLen, winLen, (s == 0), true, hasInitState, !cacheWinA4K_, cacheWinA4K_ ? 2U : 0U);
                            } else {
                                for (uint32_t c0 = 0; c0 < winLen; c0 += 8U) {
                                    const uint32_t mLen = (c0 + 8U < winLen) ? 8U : (winLen - c0);
                                    RunMiniPass1FB(seq, hk, pairBegin, pairCount, cBegin + c0, c0, mLen, (c0 == 0U));
                                    RunMiniPass2(seq, hk, pairCount, cBegin + c0, c0, c0, winLen, mLen,
                                                 (s == 0 && c0 == 0U), true, hasInitState);
                                }
                            }
                        }
                        const uint32_t numMini = (winLen + 7U) >> 3;
                        for (int32_t m = static_cast<int32_t>(numMini) - 1; m >= 0; --m) {
                            const uint32_t cStart = static_cast<uint32_t>(m) << 3;
                            const uint32_t mLen = (cStart + 8U < winLen) ? 8U : (winLen - cStart);
                            const bool isLastMini = isLastSeg && (m + 1 == static_cast<int32_t>(numMini));
                            RunMiniPass1B(seq, pairCount, cBegin, cStart, mLen);
                            RunPass3(seq, hk, pairBegin, pairCount, cBegin, cStart, mLen, isLastMini, hasDht, true);
                            NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_2);
                            if (m > 0 || s > 0) {
                                StorePairMiniDh(pairCount);
                            } else if (outDh0) {
                                StorePairDh0(pairCount, seqIdx, hk, pairBegin);
                            }
                            RunPass4(seq, hk, pairBegin, pairCount, cBegin, cStart, mLen, isLastMini, hasDht, dALogAcc, dBiasAcc, 0U, 0U, false);
                        }
                    }
                }
                if ((outDALog || outDBias) && subIdx_ == 0) {
                    for (uint32_t h = 0; h < pairCount; ++h) {
                        AccumGlobalRed(hk * G + pairBegin + h, dALogAcc[h], dBiasAcc[h], outDALog, outDBias);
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

    __aicore__ inline void CoopSyncAll()
    {
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_0);
        WaitCross(FLAG_AIC_TO_AIV_0);
        AscendC::SyncAll<false>();
    }

    __aicore__ inline SeqMeta MakeFixedSeq(uint64_t ownerIdx, uint64_t numChunks, uint64_t &outSeqIdx, uint64_t &outHk) const
    {
        outSeqIdx = ownerIdx / t_->hk;
        outHk = ownerIdx % t_->hk;
        SeqMeta sm{};
        sm.batch = outSeqIdx;
        sm.seqStart = 0ULL;
        sm.seqLen = t_->seqLen;
        sm.numChunks = numChunks;
        return sm;
    }

    __aicore__ __attribute__((noinline)) void ProcessCoop20()
    {
        const bool hasInitState = (t_->flags & FLAG_HAS_INIT_STATE) != 0;
        const bool hasDht = (t_->flags & FLAG_HAS_DHT) != 0;
        const bool outDh0 = (t_->flags & FLAG_OUT_DH0) != 0;
        const bool outDALog = (t_->flags & FLAG_OUT_DA_LOG) != 0;
        const bool outDBias = (t_->flags & FLAG_OUT_DBIAS) != 0;
        const uint64_t seg = t_->segChunks;
        const uint64_t numChunks = (t_->seqLen + BT - 1ULL) / BT;
        const uint64_t numSegs = (numChunks + seg - 1ULL) / seg;
        const bool isOwner = (coreIdx_ < 16ULL);
        const uint64_t hIdx = isOwner ? 0ULL : (coreIdx_ - 16ULL);
        const uint64_t oBase = hIdx * 4ULL;

        coopMode_ = 0U;
        aBank_ = 0U;
        mBank_ = 0U;

        uint64_t mySeqIdx = 0, myHk = 0;
        SeqMeta mySeq{};
        float dALogAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dBiasAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float hDA[4][4] = {};
        float hDB[4][4] = {};

        if (isOwner) {
            mySeq = MakeFixedSeq(coreIdx_, numChunks, mySeqIdx, myHk);
            targetHeadsBase_ = ws_.headsBase;
            targetScratchBase_ = ws_.scratchBase;
            LoadPairOptionalState(2U, initRaw_, mySeqIdx, myHk, 0ULL, hasInitState);
            if (numSegs > 1ULL) StorePairCkpt(2U, 0ULL);
        }

        // ---- Phase 1: Forward across all segments ----
        for (uint64_t s = 0; s < numSegs; ++s) {
            uint64_t cBegin = 0; uint32_t winLen = 0;
            GetSegRange64(numChunks, seg, numSegs, s, cBegin, winLen);
            const bool isLastSeg = (s + 1ULL == numSegs);
            const uint32_t hChunks = (winLen >= 48U) ? 16U : ((winLen >= 24U) ? 8U : 0U);
            const uint32_t oChunks = winLen - hChunks;

            if (isOwner) {
                targetHeadsBase_ = ws_.headsBase;
                targetScratchBase_ = ws_.scratchBase;
                RunPass1FAkk(mySeq, myHk, 0ULL, 2U, cBegin, oChunks, isLastSeg, 0U);
                if (numSegs > 1ULL) LoadPairCkpt(2U, s);
                else LoadPairOptionalState(2U, initRaw_, mySeqIdx, myHk, 0ULL, hasInitState);
                RunFused1FBAndP2Pair2(mySeq, myHk, 0ULL, cBegin, 0U, oChunks, winLen, (s == 0ULL), isLastSeg, hasInitState, true);
            } else if (hChunks > 0U) {
                for (uint64_t k = 0; k < 4ULL; ++k) {
                    const uint64_t o = oBase + k;
                    uint64_t oSeqIdx = 0, oHk = 0;
                    SeqMeta oSeq = MakeFixedSeq(o, numChunks, oSeqIdx, oHk);
                    targetHeadsBase_ = ws_.OwnerHeadsBase(o, t_);
                    targetScratchBase_ = ws_.OwnerScratchBase(o, t_);
                    RunPass1FAkk(oSeq, oHk, 0ULL, 2U, cBegin + oChunks, hChunks, isLastSeg, oChunks);
                    WaitCross(FLAG_AIC_TO_AIV_PRPS_1);
                }
            }
            if (hChunks > 0U) {
                CoopSyncAll();
                if (isOwner) {
                    targetHeadsBase_ = ws_.headsBase;
                    targetScratchBase_ = ws_.scratchBase;
                    RunFused1FBAndP2Pair2(mySeq, myHk, 0ULL, cBegin, oChunks, hChunks, winLen, false, isLastSeg, hasInitState, false);
                }
                if (!isLastSeg) {
                    CoopSyncAll();
                }
            }
            if (isOwner && !isLastSeg) {
                StorePairCkpt(2U, s + 1ULL);
            }
        }

        // ---- Phase 2: Backward (+ Replay for s < numSegs - 1) ----
        if (isOwner) {
            LoadPairOptionalState(2U, dhtRaw_, mySeqIdx, myHk, 0ULL, hasDht);
            StorePairMiniDh(2U);
        }
        for (int64_t si = static_cast<int64_t>(numSegs) - 1; si >= 0; --si) {
            const uint64_t s = static_cast<uint64_t>(si);
            uint64_t cBegin = 0; uint32_t winLen = 0;
            GetSegRange64(numChunks, seg, numSegs, s, cBegin, winLen);
            const bool isLastSeg = (s + 1ULL == numSegs);

            if (!isLastSeg) {
                const uint32_t hChunks = (winLen >= 48U) ? 16U : ((winLen >= 24U) ? 8U : 0U);
                const uint32_t oChunks = winLen - hChunks;
                if (isOwner) {
                    targetHeadsBase_ = ws_.headsBase;
                    targetScratchBase_ = ws_.scratchBase;
                    RunPass1FAkk(mySeq, myHk, 0ULL, 2U, cBegin, oChunks, true, 0U);
                    LoadPairCkpt(2U, s);
                    RunFused1FBAndP2Pair2(mySeq, myHk, 0ULL, cBegin, 0U, oChunks, winLen, (s == 0ULL), true, hasInitState, true);
                } else if (hChunks > 0U) {
                    for (uint64_t k = 0; k < 4ULL; ++k) {
                        const uint64_t o = oBase + k;
                        uint64_t oSeqIdx = 0, oHk = 0;
                        SeqMeta oSeq = MakeFixedSeq(o, numChunks, oSeqIdx, oHk);
                        targetHeadsBase_ = ws_.OwnerHeadsBase(o, t_);
                        targetScratchBase_ = ws_.OwnerScratchBase(o, t_);
                        RunPass1FAkk(oSeq, oHk, 0ULL, 2U, cBegin + oChunks, hChunks, true, oChunks);
                        WaitCross(FLAG_AIC_TO_AIV_PRPS_1);
                    }
                }
                if (hChunks > 0U) {
                    CoopSyncAll();
                    if (isOwner) {
                        targetHeadsBase_ = ws_.headsBase;
                        targetScratchBase_ = ws_.scratchBase;
                        RunFused1FBAndP2Pair2(mySeq, myHk, 0ULL, cBegin, oChunks, hChunks, winLen, false, true, hasInitState, false);
                    }
                }
            }

            // Symmetric Pipelined Backward:
            //   m > 0: Owners do 1B+P3(8)+P4(0..oLen-1) in bank || Helpers do P4(oLen..mLen-1) of (m+1) in prevBank!
            //   m == 0: Owners do 1B+P3(8)+P4(ALL mLen) in bank || Helpers finish P4 of (m=1) -> ZERO drain stall!
            const uint32_t numMini = (winLen + 7U) >> 3;
            for (int32_t m = static_cast<int32_t>(numMini) - 1; m >= 0; --m) {
                const uint32_t stepIdx = static_cast<uint32_t>(static_cast<int32_t>(numMini) - 1 - m);
                const uint32_t bank = stepIdx & 1U;
                const uint32_t cStart = static_cast<uint32_t>(m) << 3;
                const uint32_t mLen = (cStart + 8U < winLen) ? 8U : (winLen - cStart);
                const bool isLastMini = isLastSeg && (m + 1 == static_cast<int32_t>(numMini));

                if (isOwner) {
                    targetHeadsBase_ = ws_.headsBase;
                    targetScratchBase_ = ws_.scratchBase;
                    mBank_ = bank;
                    const uint32_t oLen = (m == 0) ? mLen : ((mLen >= 6U) ? (mLen - 3U) : mLen);
                    RunMiniPass1B(mySeq, 2U, cBegin, cStart, mLen);
                    LoadPairMiniDh(2U);
                    RunPass3(mySeq, myHk, 0ULL, 2U, cBegin, cStart, mLen, isLastMini, hasDht);
                    if (m > 0 || si > 0) {
                        StorePairMiniDh(2U);
                    } else if (outDh0) {
                        StorePairDh0(2U, mySeqIdx, myHk, 0ULL);
                    }
                    RunPass4(mySeq, myHk, 0ULL, 2U, cBegin, cStart, mLen, isLastMini, hasDht, dALogAcc, dBiasAcc, 0U, oLen);
                } else if (stepIdx > 0U) {
                    const uint32_t mp = static_cast<uint32_t>(m + 1);
                    const uint32_t pStart = mp << 3;
                    const uint32_t pLen = (pStart + 8U < winLen) ? 8U : (winLen - pStart);
                    const uint32_t oLenP = (pLen >= 6U) ? (pLen - 3U) : pLen;
                    const uint32_t hLenP = pLen - oLenP;
                    const bool isLastMiniP = isLastSeg && (mp + 1U == numMini);
                    if (hLenP > 0U) {
                        mBank_ = bank ^ 1U;
                        for (uint64_t k = 0; k < 4ULL; ++k) {
                            const uint64_t o = oBase + k;
                            uint64_t oSeqIdx = 0, oHk = 0;
                            SeqMeta oSeq = MakeFixedSeq(o, numChunks, oSeqIdx, oHk);
                            targetHeadsBase_ = ws_.OwnerHeadsBase(o, t_);
                            targetScratchBase_ = ws_.OwnerScratchBase(o, t_);
                            RunPass4(oSeq, oHk, 0ULL, 2U, cBegin, pStart, pLen, isLastMiniP, hasDht, hDA[k], hDB[k], oLenP, hLenP);
                        }
                    }
                }
                if (m > 0 || si > 0) {
                    CoopSyncAll();
                }
            }
        }

        if ((outDALog || outDBias) && subIdx_ == 0U) {
            if (isOwner) {
                for (uint32_t h = 0; h < 2U; ++h) {
                    AccumGlobalRed(myHk * 2ULL + h, dALogAcc[h], dBiasAcc[h], outDALog, outDBias);
                }
            } else {
                for (uint64_t k = 0; k < 4ULL; ++k) {
                    const uint64_t o = oBase + k;
                    const uint64_t oHk = o % t_->hk;
                    for (uint32_t h = 0; h < 2U; ++h) {
                        AccumGlobalRed(oHk * 2ULL + h, hDA[k][h], hDB[k][h], outDALog, outDBias);
                    }
                }
            }
        }
        mBank_ = 0U;
    }

private:
    template <typename T>
    __aicore__ inline AscendC::GlobalTensor<T> MakeGm(__gm__ T *ptr, bool noL2 = false) const
    {
        AscendC::GlobalTensor<T> gt;
        gt.SetGlobalBuffer(ptr);
        if (noL2) gt.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        return gt;
    }

    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> UbSlice(uint32_t byteOff)
    {
        return ub_.template Get<uint8_t>()[byteOff].template ReinterpretCast<T>();
    }
    __aicore__ inline AscendC::LocalTensor<float> StateUb(uint32_t h)
    {
        return UbSlice<float>(UB_STATE_0 + h * STATE_F32_STRIDE);
    }
    __aicore__ inline AscendC::LocalTensor<float> StSlotF32(uint32_t idx)
    {
        return UbSlice<float>(UB_ST_WORK + idx * SLOT_F32_BYTES);
    }
    __aicore__ inline AscendC::LocalTensor<Bf16> StSlotBf16(uint32_t idx)
    {
        return UbSlice<Bf16>(UB_ST_BF_BASE + idx * SLOT_BF16_BYTES);
    }
    __aicore__ inline AscendC::LocalTensor<float> P4SlotF32(uint32_t idx)
    {
        return UbSlice<float>(UB_P4_F32_BASE + idx * SLOT_F32_BYTES);
    }
    __aicore__ inline AscendC::LocalTensor<Bf16> P4SlotBf16(uint32_t idx)
    {
        return UbSlice<Bf16>(UB_P4_BF_BASE + idx * SLOT_BF16_BYTES);
    }
    __aicore__ inline AscendC::LocalTensor<float> MetaRowUb(uint32_t row)
    {
        return UbSlice<float>(UB_META)[row * BT];
    }
    __aicore__ inline AscendC::LocalTensor<float> MetaHalfUb(uint32_t row, uint32_t rowBegin)
    {
        return UbSlice<float>(UB_META)[row * BT + rowBegin];
    }
    __aicore__ inline void SetLam(uint32_t h, uint32_t c, float val)
    {
        UbSlice<float>(UB_LAM).SetValue(h * MAX_SEG_CHUNKS_64 + c, val);
    }
    __aicore__ inline float GetLam(uint32_t h, uint32_t c)
    {
        return UbSlice<float>(UB_LAM).GetValue(h * MAX_SEG_CHUNKS_64 + c);
    }

    __aicore__ __attribute__((noinline)) void InitGatherOff()
    {
        auto gOff = UbSlice<uint32_t>(UB_GATHER_OFF);
        for (uint32_t i = 0; i < BT; ++i) {
            gOff.SetValue(i, i * DMA_BLOCK_BYTES);
        }
        Fence<AscendC::HardEvent::S_V>();
    }

    // ---- GM Workspace Accessors ----
    __aicore__ inline AscendC::GlobalTensor<uint32_t> ConstU32(uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ uint32_t *>(wsRaw_ + ws_.scratchBase + off));
    }
    __aicore__ inline AscendC::GlobalTensor<uint16_t> ConstU16(uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ uint16_t *>(wsRaw_ + ws_.scratchBase + off));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> ConstBf16(uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + off));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P12Bf16(uint32_t h, uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + h * Slot2Off64::P12_HEAD_STRIDE + off));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P12AbgBf16(uint32_t sp, uint32_t h) const
    {
        return P12Bf16(h, sp == 0U ? Slot2Off64::P12_ABG_0 : Slot2Off64::P12_ABG_1);
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P12BvBf16(uint32_t sp, uint32_t h) const
    {
        return P12Bf16(h, sp == 0U ? Slot2Off64::P12_BV_0 : Slot2Off64::P12_BV_1);
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P12RkBf16(uint32_t sp, uint32_t h) const
    {
        return P12Bf16(h, sp == 0U ? Slot2Off64::P12_RK_0 : Slot2Off64::P12_RK_1);
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P12DsBf16(uint32_t h) const
    {
        return P12Bf16(h, Slot2Off64::P12_DS);
    }
    __aicore__ inline AscendC::GlobalTensor<float> MiniDh(uint32_t h) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + ws_.scratchBase + Slot2Off64::MINI_DH_BASE + h * Slot2Off64::MINI_DH_STRIDE));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> Slot2Bf16(uint32_t h, uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + h * Slot2Off64::P23_HEAD_STRIDE + off));
    }
    __aicore__ inline AscendC::GlobalTensor<float> Slot2F32(uint32_t slot, uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.scratchBase + slot * Slot2Off64::P4_SLOT_STRIDE + off));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P4DirectBf16(uint32_t slot, uint32_t h, uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.scratchBase + slot * Slot2Off64::P4_SLOT_STRIDE + h * Slot2Off64::P4_D_HEAD_STRIDE + off));
    }
    __aicore__ inline AscendC::GlobalTensor<float> P4DotBMini(uint32_t h, uint32_t mc) const
    {
        // 320..324 KiB (mBank 0), 324..328 KiB (mBank 1), 328..332 KiB (mBank 2) for coop20 (h in 0..1);
        // non-coop pairCount==3 uses mBank 0 only (320..326 KiB <= 336 KiB)!
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + targetScratchBase_ + 327680ULL + mBank_ * 4096ULL + (static_cast<uint64_t>(h) * 8ULL + mc) * 256ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<float> P4GvaVecs(uint32_t h, uint32_t mc) const
    {
        // 304..328 KiB (24 KiB = 3 heads x 8 chunks x 1024 B): disjoint from P23 (0..240 KiB) & P4 GVA (0..32, 168..200 KiB)!
        // Layout per (h, mc) [256 floats]: [0..63] dotB, [64..127] dotC_intra, [128..191] colSum_top, [192..255] colSum_bot.
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + targetScratchBase_ + 311296ULL + (static_cast<uint64_t>(h) * 8ULL + mc) * 1024ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<float> CkptS(uint32_t h, uint64_t s) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + ws_.ckptBase + (static_cast<uint64_t>(h) * ws_.maxCkpt + s) * ws_.stateFp32Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> CkptSBf16(uint32_t h, uint64_t s) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.ckptBase + (static_cast<uint64_t>(h) * ws_.maxCkpt + s) * ws_.stateBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> BlkPW(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.Blk16Off(ws_.offBlkPW, b2, h, k)));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> BlkDOBV(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.Blk16Off(ws_.offBlkDOBV, b2, h, k)));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> BlkRRK(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.Blk16Off(ws_.offBlkRRK, b2, h, k)));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> BlkCqA(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.Blk16Off(ws_.offBlkCqA, b2, h, k)));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> BlkM(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.Blk16Off(ws_.offBlkM, b2, h, k)));
    }
    __aicore__ inline AscendC::GlobalTensor<float> BlkSD(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.BlkSDOff(b2, h, k)));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniKK(uint32_t kkSlot, uint32_t mc) const
    {
        if (coopMode_ >= 2U) {
            return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.BlkKKOff(coopB3_, coopBlkOff_ + mc)));
        }
        const uint64_t off = (kkSlot == 0U) ? ws_.offMiniKK0 : ws_.offMiniKK1;
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.sharedBase + off + mc * ws_.chunkMatBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> LbotBf16(uint32_t h, uint32_t kkSlot, uint32_t j) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.scratchBase + Slot2Off64::P1FA_LBOT_BASE +
            ((static_cast<uint64_t>(h) * 2ULL + kkSlot) * 8ULL + j) * 2048ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniQK(uint32_t mc) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.sharedBase + ws_.offMiniQK + mc * ws_.chunkMatBf16Stride));
    }
    __aicore__ inline uint64_t HeadBase(uint32_t h) const
    {
        return targetHeadsBase_ + static_cast<uint64_t>(h) * ws_.headSlotBytes;
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinS(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadS + c * ws_.stateBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinR(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadR + c * ws_.chunkVStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinPRDOR(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadPRDOR + c * ws_.chunkPRDORStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinA(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadA + aBank_ * ws_.aBankStride + c * ws_.chunkMatBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> WinMeta(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadMeta + aBank_ * ws_.metaBankStride + c * ws_.chunkMetaStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> CacheA(uint32_t h, uint64_t globalC) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadCache + globalC * ws_.chunkCacheStride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> CacheMeta4(uint32_t h, uint64_t globalC) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadCache + globalC * ws_.chunkCacheStride + 4096ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<float> LastMeta4(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadLastMeta4 + c * 1024ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<float> WinMeta1FA(uint32_t h, uint32_t c) const
    {
        if (!cacheWinA4K_) return WinMeta(h, c);
        return curSegIsLast_ ? LastMeta4(h, c) : CacheMeta4(h, curSegCBegin_ + c);
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniUP(uint32_t h, uint32_t mc) const
    {
        if (coopMode_ != 0U) {
            if (coopMode_ == 1U) return BlkRRK(coopB2_, h, coopBlkOff_ + mc);
            if (coopMode_ == 2U) return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + (static_cast<uint64_t>(h) * 8ULL + mc) * 8192ULL));
            return BlkPW(coopB2_, h, coopBlkOff_ + mc);
        }
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadPSDOS + mBank_ * ws_.psdosBankStride + mc * ws_.chunkPSDOSStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniM(uint32_t h, uint32_t mc) const
    {
        if (coopMode_ != 0U) {
            if (coopMode_ == 2U) return BlkM(coopB2_, h, coopBlkOff_ + mc);
            return BlkDOBV(coopB2_, h, coopBlkOff_ + mc);
        }
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadPSDOS + mBank_ * ws_.psdosBankStride + mc * ws_.chunkPSDOSStride + ws_.chunkVStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniWM(uint32_t h, uint32_t mc) const
    {
        if (coopMode_ != 0U) {
            if (coopMode_ == 2U) return BlkCqA(coopB2_, h, coopBlkOff_ + mc);
            return BlkRRK(coopB2_, h, coopBlkOff_ + mc);
        }
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadWM + mBank_ * ws_.wmBankStride + mc * ws_.chunkKStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniD(uint32_t h, uint32_t mc) const
    {
        if (coopMode_ != 0U) {
            const uint32_t b3 = (coopMode_ == 1U) ? 0U : coopB3_;
            return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.BlkDOff(b3, h, coopBlkOff_ + mc)));
        }
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadD + mc * ws_.chunkMatBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> MiniSD(uint32_t h, uint32_t mc) const
    {
        if (coopMode_ == 3U) {
            return BlkSD(coopB2_, h, coopBlkOff_ + mc);
        }
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadSD + mBank_ * ws_.sdBankStride + mc * ws_.chunkSdStride));
    }

    __aicore__ inline void SyncBeforeMte2()
    {
        Fence<AscendC::HardEvent::V_MTE2>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    // ---- Zero-MOV-CTRL Normal-Mode Vector Primitives (Ascend 910B: 64 f32 / 128 bf16 per repeat) ----
    // Exact-multiple-of-64 fast variants (ZERO remainder branch, const-ref LocalTensor -> ZERO stack spills!)
    __aicore__ inline void VecAddF32R(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &a,
        const AscendC::LocalTensor<float> &b, uint8_t reps)
    {
        AscendC::Add(dst, a, b, 64ULL, reps, {1, 1, 1, 8, 8, 8});
    }

    __aicore__ inline void VecSubF32R(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &a,
        const AscendC::LocalTensor<float> &b, uint8_t reps)
    {
        AscendC::Sub(dst, a, b, 64ULL, reps, {1, 1, 1, 8, 8, 8});
    }

    __aicore__ inline void VecMulF32R(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &a,
        const AscendC::LocalTensor<float> &b, uint8_t reps)
    {
        AscendC::Mul(dst, a, b, 64ULL, reps, {1, 1, 1, 8, 8, 8});
    }

    __aicore__ inline void VecMulsF32R(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src, float scalar, uint8_t reps)
    {
        AscendC::Muls(dst, src, scalar, 64ULL, reps, {1, 1, 8, 8});
    }

    template <typename DstT>
    __aicore__ inline void VecCastF32ToBf16R(
        const AscendC::LocalTensor<DstT> &dst, const AscendC::LocalTensor<float> &src, uint8_t reps)
    {
        AscendC::Cast(dst, src, AscendC::RoundMode::CAST_RINT, 64ULL, reps, {1, 1, 4, 8});
    }

    template <typename SrcT>
    __aicore__ inline void VecCastBf16ToF32R(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<SrcT> &src, uint8_t reps)
    {
        AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, 64ULL, reps, {1, 1, 8, 4});
    }

    __aicore__ inline void VecAddF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &a,
        const AscendC::LocalTensor<float> &b, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Add(dst, a, b, 64ULL, static_cast<uint8_t>(full), {1, 1, 1, 8, 8, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Add(dst[off], a[off], b[off], static_cast<uint64_t>(rem), 1, {1, 1, 1, 8, 8, 8});
        }
    }

    __aicore__ inline void VecSubF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &a,
        const AscendC::LocalTensor<float> &b, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Sub(dst, a, b, 64ULL, static_cast<uint8_t>(full), {1, 1, 1, 8, 8, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Sub(dst[off], a[off], b[off], static_cast<uint64_t>(rem), 1, {1, 1, 1, 8, 8, 8});
        }
    }

    __aicore__ inline void VecMulF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &a,
        const AscendC::LocalTensor<float> &b, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Mul(dst, a, b, 64ULL, static_cast<uint8_t>(full), {1, 1, 1, 8, 8, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Mul(dst[off], a[off], b[off], static_cast<uint64_t>(rem), 1, {1, 1, 1, 8, 8, 8});
        }
    }

    __aicore__ inline void VecMulsF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src, float scalar, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Muls(dst, src, scalar, 64ULL, static_cast<uint8_t>(full), {1, 1, 8, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Muls(dst[off], src[off], scalar, static_cast<uint64_t>(rem), 1, {1, 1, 8, 8});
        }
    }

    __aicore__ inline void VecAddsF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src, float scalar, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Adds(dst, src, scalar, 64ULL, static_cast<uint8_t>(full), {1, 1, 8, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Adds(dst[off], src[off], scalar, static_cast<uint64_t>(rem), 1, {1, 1, 8, 8});
        }
    }

    __aicore__ inline void VecMinsF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src, float scalar, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Mins(dst, src, scalar, 64ULL, static_cast<uint8_t>(full), {1, 1, 8, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Mins(dst[off], src[off], scalar, static_cast<uint64_t>(rem), 1, {1, 1, 8, 8});
        }
    }

    __aicore__ inline void VecMaxsF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src, float scalar, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Maxs(dst, src, scalar, 64ULL, static_cast<uint8_t>(full), {1, 1, 8, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Maxs(dst[off], src[off], scalar, static_cast<uint64_t>(rem), 1, {1, 1, 8, 8});
        }
    }

    __aicore__ inline void VecExpF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Exp(dst, src, 64ULL, static_cast<uint8_t>(full), {1, 1, 8, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Exp(dst[off], src[off], static_cast<uint64_t>(rem), 1, {1, 1, 8, 8});
        }
    }

    __aicore__ inline void VecLnF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Ln(dst, src, 64ULL, static_cast<uint8_t>(full), {1, 1, 8, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Ln(dst[off], src[off], static_cast<uint64_t>(rem), 1, {1, 1, 8, 8});
        }
    }

    __aicore__ inline void VecAbsF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Abs(dst, src, 64ULL, static_cast<uint8_t>(full), {1, 1, 8, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Abs(dst[off], src[off], static_cast<uint64_t>(rem), 1, {1, 1, 8, 8});
        }
    }

    __aicore__ inline void VecRecipF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Reciprocal(dst, src, 64ULL, static_cast<uint8_t>(full), {1, 1, 8, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Reciprocal(dst[off], src[off], static_cast<uint64_t>(rem), 1, {1, 1, 8, 8});
        }
    }

    template <typename DstT>
    __aicore__ inline void VecCastF32ToBf16(
        const AscendC::LocalTensor<DstT> &dst, const AscendC::LocalTensor<float> &src, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Cast(dst, src, AscendC::RoundMode::CAST_RINT, 64ULL, static_cast<uint8_t>(full), {1, 1, 4, 8});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Cast(dst[off], src[off], AscendC::RoundMode::CAST_RINT, static_cast<uint64_t>(rem), 1, {1, 1, 4, 8});
        }
    }

    template <typename SrcT>
    __aicore__ inline void VecCastBf16ToF32(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<SrcT> &src, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, 64ULL, static_cast<uint8_t>(full), {1, 1, 8, 4});
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Cast(dst[off], src[off], AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(rem), 1, {1, 1, 8, 4});
        }
    }

    __aicore__ inline void VecDupF32(const AscendC::LocalTensor<float> &dst, float scalar, uint32_t count)
    {
        const uint32_t full = count >> 6;
        if (full > 0U) {
            AscendC::Duplicate(dst, scalar, 64ULL, static_cast<uint8_t>(full), 1, 8);
        }
        const uint32_t rem = count & 63U;
        if (rem > 0U) {
            const uint32_t off = full << 6;
            AscendC::Duplicate(dst[off], scalar, static_cast<uint64_t>(rem), 1, 1, 8);
        }
    }

    __aicore__ inline void VecDupBf16(const AscendC::LocalTensor<Bf16> &dst, Bf16 scalar, uint32_t count)
    {
        const uint32_t full = count >> 7;
        if (full > 0U) {
            AscendC::Duplicate(dst, scalar, 128ULL, static_cast<uint8_t>(full), 1, 8);
        }
        const uint32_t rem = count & 127U;
        if (rem > 0U) {
            const uint32_t off = full << 7;
            AscendC::Duplicate(dst[off], scalar, static_cast<uint64_t>(rem), 1, 1, 8);
        }
    }

    // ---- State Helpers (K=128, V=128 -> stElems = 8192!) ----
    __aicore__ inline void LoadOptionalStateToUb(uint32_t h, __gm__ float *optRaw, uint64_t seqIdx, uint64_t hv, bool present)
    {
        constexpr uint32_t stElems = 64U * VD;
        const uint32_t stOff = subIdx_ * stElems;
        auto stUb = StateUb(h);
        if (present) {
            auto optSrc = MakeGm(optRaw);
            SyncBeforeMte2();
            AscendC::DataCopy(stUb, optSrc[(seqIdx * t_->hv + hv) * KD * VD + stOff], stElems);
            Fence<AscendC::HardEvent::MTE2_V>();
        } else {
            VecDupF32(stUb, 0.0f, stElems);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void LoadStateGmToUb(uint32_t h, AscendC::GlobalTensor<float> src)
    {
        constexpr uint32_t stElems = 64U * VD;
        SyncBeforeMte2();
        AscendC::DataCopy(StateUb(h), src[subIdx_ * stElems], stElems);
        Fence<AscendC::HardEvent::MTE2_V>();
    }

    __aicore__ inline void StoreStateUbToGm(uint32_t h, AscendC::GlobalTensor<float> dst)
    {
        constexpr uint32_t stElems = 64U * VD;
        Fence<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(dst[subIdx_ * stElems], StateUb(h), stElems);
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void CastStateUbToBf16Gm(uint32_t h, AscendC::GlobalTensor<Bf16> dstBf16)
    {
        constexpr uint32_t stElems = 64U * VD;
        auto bBuf = UbSlice<Bf16>(UB_ST_BF0);
        VecCastF32ToBf16(bBuf, StateUb(h), stElems);
        Fence<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(dstBf16[subIdx_ * stElems], bBuf, stElems);
        Fence<AscendC::HardEvent::MTE3_V>();
    }

    __aicore__ inline void LoadPairOptionalState(
        uint32_t pairCount, __gm__ float *optRaw, uint64_t seqIdx, uint64_t hk, uint64_t pairBegin, bool present)
    {
        for (uint32_t h = 0; h < pairCount; ++h) {
            LoadOptionalStateToUb(h, optRaw, seqIdx, hk * t_->groupSize + pairBegin + h, present);
        }
    }

    __aicore__ inline void LoadPairCkpt(uint32_t pairCount, uint64_t s)
    {
        if (cacheWinA4K_) {
            constexpr uint32_t stElems = 64U * VD;
            auto bBuf = UbSlice<Bf16>(UB_ST_BF0);
            for (uint32_t h = 0; h < pairCount; ++h) {
                SyncBeforeMte2();
                AscendC::DataCopy(bBuf, CkptSBf16(h, s)[subIdx_ * stElems], stElems);
                Fence<AscendC::HardEvent::MTE2_V>();
                VecCastBf16ToF32(StateUb(h), bBuf, stElems);
                AscendC::PipeBarrier<PIPE_V>();
            }
            return;
        }
        for (uint32_t h = 0; h < pairCount; ++h) {
            LoadStateGmToUb(h, CkptS(h, s));
        }
    }

    __aicore__ inline void StorePairCkpt(uint32_t pairCount, uint64_t s)
    {
        if (cacheWinA4K_) {
            for (uint32_t h = 0; h < pairCount; ++h) {
                CastStateUbToBf16Gm(h, CkptSBf16(h, s));
            }
            Fence<AscendC::HardEvent::MTE3_MTE2>();
            return;
        }
        for (uint32_t h = 0; h < pairCount; ++h) {
            StoreStateUbToGm(h, CkptS(h, s));
        }
    }

    __aicore__ inline void LoadPairMiniDh(uint32_t pairCount)
    {
        constexpr uint32_t stElems = 64U * VD;
        SyncBeforeMte2();
        for (uint32_t h = 0; h < pairCount; ++h) {
            AscendC::DataCopy(StateUb(h), MiniDh(h)[subIdx_ * stElems], stElems);
        }
        Fence<AscendC::HardEvent::MTE2_V>();
    }

    __aicore__ inline void StorePairMiniDh(uint32_t pairCount)
    {
        constexpr uint32_t stElems = 64U * VD;
        Fence<AscendC::HardEvent::V_MTE3>();
        for (uint32_t h = 0; h < pairCount; ++h) {
            AscendC::DataCopy(MiniDh(h)[subIdx_ * stElems], StateUb(h), stElems);
        }
        Fence<AscendC::HardEvent::MTE3_V>();
    }

    __aicore__ inline void StorePairDh0(uint32_t pairCount, uint64_t seqIdx, uint64_t hk, uint64_t pairBegin)
    {
        for (uint32_t h = 0; h < pairCount; ++h) {
            const uint64_t hv = hk * t_->groupSize + pairBegin + h;
            StoreStateUbToGm(h, MakeGm(dh0Raw_, disableL2Out_)[(seqIdx * t_->hv + hv) * KD * VD]);
        }
    }

    // ---- Pure Vector Math Helpers ----
    __aicore__ inline float ScalarExp(float x)
    {
        auto tmp = UbSlice<float>(UB_AUX_3);
        tmp.SetValue(0, x);
        Fence<AscendC::HardEvent::S_V>();
        VecExpF32(tmp, tmp, 8);
        Fence<AscendC::HardEvent::V_S>();
        return tmp.GetValue(0);
    }

    __aicore__ inline void VecSigmoid(
        AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src, AscendC::LocalTensor<float> tmp, uint32_t count)
    {
        VecMulsF32(tmp, src, -1.0f, count); AscendC::PipeBarrier<PIPE_V>();
        VecMinsF32(tmp, tmp, 80.0f, count); AscendC::PipeBarrier<PIPE_V>();
        VecMaxsF32(tmp, tmp, -80.0f, count); AscendC::PipeBarrier<PIPE_V>();
        VecExpF32(tmp, tmp, count); AscendC::PipeBarrier<PIPE_V>();
        VecAddsF32(tmp, tmp, 1.0f, count); AscendC::PipeBarrier<PIPE_V>();
        VecRecipF32(dst, tmp, count); AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void VecSoftplus(
        AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src,
        AscendC::LocalTensor<float> tmpA, AscendC::LocalTensor<float> tmpB, uint32_t count)
    {
        VecMaxsF32(tmpA, src, 0.0f, count);
        VecAbsF32(tmpB, src, count); AscendC::PipeBarrier<PIPE_V>();
        VecMulsF32(tmpB, tmpB, -1.0f, count); AscendC::PipeBarrier<PIPE_V>();
        VecExpF32(tmpB, tmpB, count); AscendC::PipeBarrier<PIPE_V>();
        VecAddsF32(tmpB, tmpB, 1.0f, count); AscendC::PipeBarrier<PIPE_V>();
        VecLnF32(tmpB, tmpB, count); AscendC::PipeBarrier<PIPE_V>();
        VecAddF32(dst, tmpA, tmpB, count); AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BuildMask64LE(AscendC::LocalTensor<float> mLE)
    {
        VecDupF32(mLE, 0.0f, BT * BT);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < BT; ++r) {
            VecDupF32(mLE[r * BT], 1.0f, r + 1U);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BuildMask64SL(AscendC::LocalTensor<float> mSL)
    {
        VecDupF32(mSL, 0.0f, BT * BT);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t r = 1; r < BT; ++r) {
            VecDupF32(mSL[r * BT], 1.0f, r);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BuildMask64GE(AscendC::LocalTensor<float> mGE)
    {
        VecDupF32(mGE, 1.0f, BT * BT);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t r = 1; r < BT; ++r) {
            VecDupF32(mGE[r * BT], 0.0f, r);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BuildCausalDecay64(
        const AscendC::LocalTensor<float> &dstMat, const AscendC::LocalTensor<float> &gUb,
        const AscendC::LocalTensor<float> &maskLE, uint32_t validTokens)
    {
        auto negG = UbSlice<float>(UB_AUX_0);
        auto brc  = UbSlice<float>(UB_BRCB); // 64*8 = 512 floats (2 KiB)
        VecMulsF32(negG, gUb, -1.0f, BT);
        AscendC::Brcb(brc, gUb, 8, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(dstMat, negG, brc, BT, BT, {1, 1, 0, 8, 0, 1});
        AscendC::PipeBarrier<PIPE_V>();
        VecMinsF32(dstMat, dstMat, 80.0f, BT * BT);
        AscendC::PipeBarrier<PIPE_V>();
        VecExpF32(dstMat, dstMat, BT * BT);
        AscendC::PipeBarrier<PIPE_V>();
        VecMulF32R(dstMat, dstMat, maskLE, 64);
        AscendC::PipeBarrier<PIPE_V>();
        if (validTokens < BT) {
            VecDupF32(dstMat[validTokens * BT], 0.0f, (BT - validTokens) * BT);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    // ---- Feature & Scalar IO Helpers (D=128, last-dim always contiguous!) ----
    __aicore__ inline void IssueStridedBf16Rows(
        const AscendC::LocalTensor<Bf16> &dst, __gm__ Bf16 *srcRaw, bool noL2,
        uint64_t baseOff, uint64_t bStride, uint64_t tStride, uint64_t hStride,
        uint64_t batch, uint64_t tokBegin, uint64_t headIdx, uint32_t validRows)
    {
        if (validRows == 0) return;
        auto srcGm = MakeGm(srcRaw, noL2);
        const uint64_t rowBase = baseOff + batch * bStride + tokBegin * tStride + headIdx * hStride;
        if (tStride == KD) {
            AscendC::DataCopy(dst, srcGm[rowBase], validRows * KD);
        } else {
            AscendC::DataCopyExtParams cp{
                static_cast<uint16_t>(validRows), static_cast<uint32_t>(KD * sizeof(Bf16)),
                static_cast<uint32_t>((tStride - KD) * sizeof(Bf16)), 0, 0};
            AscendC::DataCopyPadExtParams<Bf16> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(dst, srcGm[rowBase], cp, pad);
        }
    }

    __aicore__ inline void IssueContigFeatRows(
        const AscendC::LocalTensor<Bf16> &dst, __gm__ Bf16 *srcRaw, bool noL2,
        const SeqMeta &seq, uint64_t tokLocal, uint64_t headIdx, uint64_t numHeads, uint32_t validRows)
    {
        if (validRows == 0) return;
        auto srcGm = MakeGm(srcRaw, noL2);
        if (t_->layoutCode == LAYOUT_BNSD) {
            const uint64_t off = ((seq.batch * numHeads + headIdx) * t_->seqLen + seq.seqStart + tokLocal) * KD;
            AscendC::DataCopy(dst, srcGm[off], validRows * KD);
        } else {
            const uint64_t off = ((seq.batch * t_->seqLen + seq.seqStart + tokLocal) * numHeads + headIdx) * KD;
            AscendC::DataCopyExtParams cp{
                static_cast<uint16_t>(validRows), static_cast<uint32_t>(KD * sizeof(Bf16)),
                static_cast<uint32_t>((numHeads - 1ULL) * KD * sizeof(Bf16)), 0, 0};
            AscendC::DataCopyPadExtParams<Bf16> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(dst, srcGm[off], cp, pad);
        }
    }

    __aicore__ inline void IssueStoreContigFeatRows(
        __gm__ Bf16 *dstRaw, const AscendC::LocalTensor<Bf16> &src,
        const SeqMeta &seq, uint64_t tokLocal, uint64_t headIdx, uint64_t numHeads, uint32_t validRows,
        bool noL2 = false)
    {
        if (validRows == 0) return;
        auto dstGm = MakeGm(dstRaw, noL2);
        if (t_->layoutCode == LAYOUT_BNSD) {
            const uint64_t off = ((seq.batch * numHeads + headIdx) * t_->seqLen + seq.seqStart + tokLocal) * KD;
            AscendC::DataCopy(dstGm[off], src, validRows * KD);
        } else {
            const uint64_t off = ((seq.batch * t_->seqLen + seq.seqStart + tokLocal) * numHeads + headIdx) * KD;
            AscendC::DataCopyExtParams cp{
                static_cast<uint16_t>(validRows), static_cast<uint32_t>(KD * sizeof(Bf16)),
                0, static_cast<uint32_t>((numHeads - 1ULL) * KD * sizeof(Bf16)), 0};
            AscendC::DataCopyPad(dstGm[off], src, cp);
        }
    }

    template <typename T>
    __aicore__ inline void LoadScalarChunk64(
        AscendC::LocalTensor<float> dstF32, __gm__ T *srcRaw,
        const SeqMeta &seq, uint64_t chunkTok, uint64_t hv, uint32_t validTokens)
    {
        if (validTokens == 0) {
            AscendC::Duplicate(dstF32, 0.0f, BT);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        auto srcGm = MakeGm(srcRaw);
        auto tmp = UbSlice<T>(UB_AUX_0);
        if (t_->layoutCode == LAYOUT_BNSD) {
            const uint64_t off = (seq.batch * t_->hv + hv) * t_->seqLen + seq.seqStart + chunkTok;
            SyncBeforeMte2();
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(validTokens * sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<T> pad{true, 0, 0, 0};
            AscendC::DataCopyPad(tmp, srcGm[off], cp, pad);
            Fence<AscendC::HardEvent::MTE2_V>();
            if constexpr (std::is_same_v<T, float>) AscendC::DataCopy(dstF32, tmp, BT);
            else VecCastBf16ToF32(dstF32, tmp, BT);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            auto scat = UbSlice<T>(UB_AUX_SCAT);
            const uint64_t base = (seq.batch * t_->seqLen + seq.seqStart + chunkTok) * t_->hv + hv;
            SyncBeforeMte2();
            AscendC::DataCopyExtParams cp{
                static_cast<uint16_t>(validTokens), static_cast<uint32_t>(sizeof(T)),
                static_cast<uint32_t>((t_->hv - 1ULL) * sizeof(T)), 0, 0};
            AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(scat, srcGm[base], cp, pad);
            Fence<AscendC::HardEvent::MTE2_V>();
            auto offUb = UbSlice<uint32_t>(UB_GATHER_OFF);
            if constexpr (std::is_same_v<T, float>) {
                AscendC::Gather(dstF32, scat, offUb, 0U, BT);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                auto tmpU16  = tmp.template ReinterpretCast<uint16_t>();
                auto scatU16 = scat.template ReinterpretCast<uint16_t>();
                AscendC::Gather(tmpU16, scatU16, offUb, 0U, BT);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastBf16ToF32(dstF32, tmp, BT);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        if (validTokens < BT) {
            Fence<AscendC::HardEvent::V_S>();
            for (uint32_t i = validTokens; i < BT; ++i) dstF32.SetValue(i, 0.0f);
            Fence<AscendC::HardEvent::S_V>();
        }
    }

    template <typename T>
    __aicore__ inline void PrepScalarStore(AscendC::LocalTensor<float> srcF32, uint32_t count)
    {
        auto tmp = UbSlice<T>(UB_AUX_4);
        if constexpr (!std::is_same_v<T, float>) {
            VecCastF32ToBf16(tmp, srcF32, BT);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (t_->layoutCode != LAYOUT_BNSD) {
            auto scat = UbSlice<T>(UB_AUX_SCAT);
            const uint8_t reps = static_cast<uint8_t>((count + 7U) / 8U);
            if constexpr (std::is_same_v<T, float>) {
                AscendC::Brcb(scat, srcF32, reps, {1, 8});
            } else {
                AscendC::Brcb(scat.template ReinterpretCast<uint16_t>(), tmp.template ReinterpretCast<uint16_t>(), reps, {1, 8});
            }
        }
    }

    template <typename T>
    __aicore__ inline void IssueScalarStore(
        __gm__ T *dstRaw, AscendC::LocalTensor<float> srcF32,
        const SeqMeta &seq, uint64_t tokLocal, uint64_t hv, uint32_t count)
    {
        if (count == 0) return;
        auto dstGm = MakeGm(dstRaw, false);
        if (t_->layoutCode == LAYOUT_BNSD) {
            const uint64_t off = (seq.batch * t_->hv + hv) * t_->seqLen + seq.seqStart + tokLocal;
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            if constexpr (std::is_same_v<T, float>) AscendC::DataCopyPad(dstGm[off], srcF32, cp);
            else AscendC::DataCopyPad(dstGm[off], UbSlice<T>(UB_AUX_4), cp);
        } else {
            const uint64_t base = (seq.batch * t_->seqLen + seq.seqStart + tokLocal) * t_->hv + hv;
            AscendC::DataCopyExtParams cp{
                static_cast<uint16_t>(count), static_cast<uint32_t>(sizeof(T)),
                0, static_cast<uint32_t>((t_->hv - 1ULL) * sizeof(T)), 0};
            AscendC::DataCopyPad(dstGm[base], UbSlice<T>(UB_AUX_SCAT), cp);
        }
    }

    // ---- Fast 2-Step BlockReduceSum + 6-Step Hillis-Steele Prefix/Suffix Scan Helpers ----
    __aicore__ inline void FastRowSum64(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src,
        const AscendC::LocalTensor<float> &tmp, uint32_t validRows, uint32_t srcRepStride)
    {
        AscendC::BlockReduceSum(tmp, src, static_cast<int32_t>(validRows), 64, 1, 1, static_cast<int32_t>(srcRepStride));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum(dst, tmp, static_cast<int32_t>((validRows + 7U) / 8U), 64, 1, 1, 8);
    }

    __aicore__ inline void InitPrefixScan64Offs(AscendC::LocalTensor<uint32_t> offs)
    {
        // 6 x 64 uint32 byte-offset tables: sh1, sh2, sh4, shB1, shB2, shB4 (zero sentinel at index 64 -> byte 256!)
        Fence<AscendC::HardEvent::V_S>();
        for (uint32_t i = 0; i < BT; ++i) {
            const uint32_t lane = i & 7U;
            const uint32_t blk  = i >> 3;
            offs.SetValue(0 * 64 + i, (lane >= 1U) ? ((i - 1U) * 4U) : 256U);
            offs.SetValue(1 * 64 + i, (lane >= 2U) ? ((i - 2U) * 4U) : 256U);
            offs.SetValue(2 * 64 + i, (lane >= 4U) ? ((i - 4U) * 4U) : 256U);
            offs.SetValue(3 * 64 + i, (blk  >= 1U) ? (((blk - 1U) * 8U + 7U) * 4U) : 256U);
            offs.SetValue(4 * 64 + i, (blk  >= 2U) ? (((blk - 2U) * 8U + 7U) * 4U) : 256U);
            offs.SetValue(5 * 64 + i, (blk  >= 4U) ? (((blk - 4U) * 8U + 7U) * 4U) : 256U);
        }
        Fence<AscendC::HardEvent::S_V>();
    }

    __aicore__ inline void InitSuffixScan64Offs(AscendC::LocalTensor<uint32_t> offs)
    {
        Fence<AscendC::HardEvent::V_S>();
        for (uint32_t i = 0; i < BT; ++i) {
            const uint32_t lane = i & 7U;
            const uint32_t blk  = i >> 3;
            offs.SetValue(0 * 64 + i, (lane <= 6U) ? ((i + 1U) * 4U) : 256U);
            offs.SetValue(1 * 64 + i, (lane <= 5U) ? ((i + 2U) * 4U) : 256U);
            offs.SetValue(2 * 64 + i, (lane <= 3U) ? ((i + 4U) * 4U) : 256U);
            offs.SetValue(3 * 64 + i, (blk  <= 6U) ? (((blk + 1U) * 8U) * 4U) : 256U);
            offs.SetValue(4 * 64 + i, (blk  <= 5U) ? (((blk + 2U) * 8U) * 4U) : 256U);
            offs.SetValue(5 * 64 + i, (blk  <= 3U) ? (((blk + 4U) * 8U) * 4U) : 256U);
        }
        Fence<AscendC::HardEvent::S_V>();
    }

    __aicore__ inline void RunScan64(
        AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src,
        AscendC::LocalTensor<float> scanBuf, AscendC::LocalTensor<float> tmp,
        AscendC::LocalTensor<uint32_t> offs)
    {
        // scanBuf[0..63] = src[0..63], scanBuf[64..71] = 0.0f (pre-zeroed!)
        AscendC::DataCopy(scanBuf, src, BT);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t st = 0; st < 6U; ++st) {
            AscendC::Gather(tmp, scanBuf, offs[st * 64U], 0U, BT);
            AscendC::PipeBarrier<PIPE_V>();
            VecAddF32(scanBuf, scanBuf, tmp, BT);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::DataCopy(dst, scanBuf, BT);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // ---- Fast 128->64 Fold RowDotF32 (D=128 fixed!) ----
    __aicore__ inline void RowDot128(
        AscendC::LocalTensor<float> outDots, AscendC::LocalTensor<float> a,
        AscendC::LocalTensor<float> b, AscendC::LocalTensor<float> prodTmp, uint32_t validRows)
    {
        if (validRows == 0) return;
        VecMulF32(prodTmp, a, b, validRows * KD);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(prodTmp, prodTmp, prodTmp[64], 64, validRows, {1, 1, 1, 16, 16, 16});
        AscendC::PipeBarrier<PIPE_V>();
        FastRowSum64(outDots, prodTmp, UbSlice<float>(UB_BRCB + 3072), validRows, 16);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RowScaleFromBrc128(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src,
        const AscendC::LocalTensor<float> &brc, uint32_t validRows)
    {
        AscendC::Mul(dst, src, brc, 64, validRows, {1, 1, 0, 16, 16, 1});
        AscendC::Mul(dst[64], src[64], brc, 64, validRows, {1, 1, 0, 16, 16, 1});
    }

    __aicore__ inline void RowScaleAddFromBrc128(
        const AscendC::LocalTensor<float> &dst, const AscendC::LocalTensor<float> &src,
        const AscendC::LocalTensor<float> &brc, uint32_t validRows)
    {
        AscendC::MulAddDst<float, float, false>(dst, src, brc, 64ULL, static_cast<uint8_t>(validRows), {1, 1, 0, 16, 16, 1});
        AscendC::MulAddDst<float, float, false>(dst[64], src[64], brc, 64ULL, static_cast<uint8_t>(validRows), {1, 1, 0, 16, 16, 1});
    }

    // ---- PrepareWindowMeta Fast Path (Isolated noinline -> ZERO cold-path stack spills!) ----
    __aicore__ __attribute__((noinline)) void PrepareWindowMetaFastTail(
        const SeqMeta &seq, uint64_t hv0, uint32_t pairCount, uint64_t chunkTok, uint32_t validTokens,
        uint32_t metaDstC, uint32_t metaCopyFloats, uint32_t ps, bool pairLoadM)
    {
        auto scanOffs = UbSlice<uint32_t>(UB_MAT64_0);
        auto scanBuf  = UbSlice<float>(UB_MAT64_0 + 2048);
        auto scanTmp  = UbSlice<float>(UB_MAT64_0 + 3584);
        auto rawG     = UbSlice<float>(UB_MAT64_2);
        auto rawB     = UbSlice<float>(UB_MAT64_2)[256];
        auto gOffUb   = UbSlice<uint32_t>(UB_MAT64_2 + 4096);
        auto bOffUb   = UbSlice<uint32_t>(UB_MAT64_2 + 4608);
        auto cOffUb   = UbSlice<uint32_t>(UB_MAT64_2 + 5120);
        auto gBufPs   = UbSlice<GateT>(UB_MAT64_1 + ps * 8192U);
        auto bBufPs   = UbSlice<BetaT>(UB_MAT64_3 + ps * 8192U);
        auto gCsUb    = MetaRowUb(MetaRow::G_CUMSUM);
        auto gammaUb  = MetaRowUb(MetaRow::GAMMA);
        auto rDecayUb = MetaRowUb(MetaRow::R_DECAY);
        auto bEffUb   = MetaRowUb(MetaRow::BETA_EFF);
        auto gStepUb  = MetaRowUb(MetaRow::G_STEP);
        auto dgGateUb = MetaRowUb(MetaRow::DG_GATE);
        auto dbActUb  = MetaRowUb(MetaRow::DB_ACT);
        auto dbWrUb   = MetaRowUb(MetaRow::DB_WRITE);
        VecDupF32(dbWrUb, 0.0f, BT);
        for (uint32_t h = 0; h < pairCount; ++h) {
            const uint64_t hv = hv0 + h;
            if (pairLoadM && validTokens > 0U) {
                auto offH = (h == 0U) ? gOffUb : ((h == 1U) ? bOffUb : cOffUb);
                AscendC::Gather(rawG, gBufPs.template ReinterpretCast<float>(), offH, 0U, BT);
                AscendC::Gather(rawB, bBufPs.template ReinterpretCast<float>(), offH, 0U, BT);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                LoadScalarChunk64<GateT>(rawG, gRaw_, seq, chunkTok, hv, validTokens);
                LoadScalarChunk64<BetaT>(rawB, betaRaw_, seq, chunkTok, hv, validTokens);
            }
            AscendC::DataCopy(gStepUb, rawG, BT);
            AscendC::DataCopy(bEffUb, rawB, BT);
            VecDupF32(dgGateUb, 1.0f, BT);
            VecDupF32(dbActUb, 1.0f, BT);
            AscendC::PipeBarrier<PIPE_V>();
            Fence<AscendC::HardEvent::V_S>();
            for (uint32_t i = validTokens; i < BT; ++i) {
                gStepUb.SetValue(i, 0.0f); dgGateUb.SetValue(i, 0.0f);
                bEffUb.SetValue(i, 0.0f);  dbActUb.SetValue(i, 0.0f);
            }
            Fence<AscendC::HardEvent::S_V>();
            RunScan64(gCsUb, gStepUb, scanBuf, scanTmp, scanOffs);
            Fence<AscendC::HardEvent::V_S>();
            const float gLast = (validTokens > 0U) ? gCsUb.GetValue(validTokens - 1U) : 0.0f;
            for (uint32_t i = validTokens; i < BT; ++i) gCsUb.SetValue(i, 0.0f);
            Fence<AscendC::HardEvent::S_V>();
            VecExpF32(gammaUb, gCsUb, BT);
            VecMulsF32(rDecayUb, gCsUb, -1.0f, BT);
            AscendC::PipeBarrier<PIPE_V>();
            VecAddsF32(rDecayUb, rDecayUb, gLast, BT);
            AscendC::PipeBarrier<PIPE_V>();
            VecExpF32(rDecayUb, rDecayUb, BT);
            AscendC::PipeBarrier<PIPE_V>();
            Fence<AscendC::HardEvent::V_S>();
            for (uint32_t i = validTokens; i < BT; ++i) {
                gammaUb.SetValue(i, 0.0f); rDecayUb.SetValue(i, 0.0f);
            }
            Fence<AscendC::HardEvent::S_V>();
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(WinMeta1FA(h, metaDstC), UbSlice<float>(UB_META), metaCopyFloats);
            Fence<AscendC::HardEvent::MTE3_V>();
        }
    }

    __aicore__ inline void IssueMetaFastLoad(
        const SeqMeta &seq, uint64_t hv0, uint32_t pairCount, bool pairLoadM,
        uint32_t slot, uint64_t tok, uint32_t vt)
    {
        if (vt == 0U) return;
        auto gDst = UbSlice<GateT>(UB_MAT64_1 + slot * 8192U);
        auto bDst = UbSlice<BetaT>(UB_MAT64_3 + slot * 8192U);
        if (pairLoadM) {
            const uint64_t base = (seq.batch * t_->seqLen + seq.seqStart + tok) * t_->hv + hv0;
            AscendC::DataCopyExtParams cpM{
                static_cast<uint16_t>(vt), static_cast<uint32_t>(pairCount * sizeof(float)),
                static_cast<uint32_t>((t_->hv - pairCount) * sizeof(float)), 0, 0};
            AscendC::DataCopyPadExtParams<float> padM{false, 0, 0, 0};
            AscendC::DataCopyPad(gDst.template ReinterpretCast<float>(), MakeGm(reinterpret_cast<__gm__ float *>(gRaw_))[base], cpM, padM);
            AscendC::DataCopyPad(bDst.template ReinterpretCast<float>(), MakeGm(reinterpret_cast<__gm__ float *>(betaRaw_))[base], cpM, padM);
        } else if (vt == BT) {
            const uint64_t base = (seq.batch * t_->seqLen + seq.seqStart + tok) * t_->hv;
            AscendC::DataCopyExtParams cpG{1, static_cast<uint32_t>(BT * t_->hv * sizeof(GateT)), 0, 0, 0};
            AscendC::DataCopyExtParams cpB{1, static_cast<uint32_t>(BT * t_->hv * sizeof(BetaT)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<GateT> padG{false, 0, 0, 0};
            AscendC::DataCopyPadExtParams<BetaT> padB{false, 0, 0, 0};
            AscendC::DataCopyPad(gDst, MakeGm(gRaw_)[base], cpG, padG);
            AscendC::DataCopyPad(bDst, MakeGm(betaRaw_)[base], cpB, padB);
        }
    }

    __aicore__ __attribute__((noinline)) void PrepareWindowMetaFast(
        const SeqMeta &seq, uint64_t hv0, uint32_t pairCount,
        uint64_t cBegin, uint32_t metaBaseC, uint32_t winLen, bool fullMeta, bool pairLoadM)
    {
        if constexpr (std::is_same_v<GateT, BetaT>) {
            const uint32_t metaCopyFloats = fullMeta ? (8U * BT) : (4U * BT);
            auto scanOffs = UbSlice<uint32_t>(UB_MAT64_0);
            auto scanBuf  = UbSlice<float>(UB_MAT64_0 + 2048);
            auto scanTmp  = UbSlice<float>(UB_MAT64_0 + 3584);
            auto gOffUb   = UbSlice<uint32_t>(UB_MAT64_2 + 4096);
            auto bOffUb   = UbSlice<uint32_t>(UB_MAT64_2 + 4608);
            auto cOffUb   = UbSlice<uint32_t>(UB_MAT64_2 + 5120);
            auto metaPing = UbSlice<float>(UB_MAT64_4);

            SyncBeforeMte2();
            AscendC::DataCopy(scanOffs, ConstU32(Slot2Off64::CONST_PREFIX_OFFS), 384);
            const uint32_t hv32 = static_cast<uint32_t>(t_->hv);
            const uint32_t hv0_32 = static_cast<uint32_t>(hv0);
            constexpr uint32_t elemB = static_cast<uint32_t>(sizeof(GateT));
            const uint32_t chunkRowBytes = pairLoadM ? (BT * DMA_BLOCK_BYTES) : (BT * hv32 * elemB);
            const bool useBatched4 = std::is_same_v<GateT, float> && !fullMeta && (winLen == 8U) &&
                                     (chunkRowBytes <= 4096U) && (seq.seqLen >= (cBegin + 8U) * BT);
            if (!useBatched4) {
                VecDupF32(scanBuf[64],  0.0f, 64);
                VecDupF32(scanBuf[192], 0.0f, 64);
                VecDupF32(scanBuf[320], 0.0f, 64);
                if (fullMeta) {
                    for (uint32_t sl = 0; sl < 2U; ++sl) {
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            auto mH = metaPing[(sl * 3U + h) * 512U];
                            VecDupF32(mH[MetaRow::DG_GATE * BT],  1.0f, BT);
                            VecDupF32(mH[MetaRow::DB_ACT * BT],   1.0f, BT);
                            VecDupF32(mH[MetaRow::DB_WRITE * BT], 0.0f, BT);
                        }
                    }
                }
            }
            Fence<AscendC::HardEvent::V_S>();
            if (pairLoadM) {
                for (uint32_t i = 0; i < BT; ++i) {
                    gOffUb.SetValue(i, i * DMA_BLOCK_BYTES);
                    bOffUb.SetValue(i, i * DMA_BLOCK_BYTES + 4U);
                    if (pairCount >= 3U) cOffUb.SetValue(i, i * DMA_BLOCK_BYTES + 8U);
                }
            } else {
                for (uint32_t i = 0; i < BT; ++i) {
                    gOffUb.SetValue(i, (i * hv32 + hv0_32 + 0U) * elemB);
                    bOffUb.SetValue(i, (i * hv32 + hv0_32 + 1U) * elemB);
                    if (pairCount >= 3U) cOffUb.SetValue(i, (i * hv32 + hv0_32 + 2U) * elemB);
                }
            }
            Fence<AscendC::HardEvent::S_V>();
            Fence<AscendC::HardEvent::MTE2_V>();

            // SPRINT V54/V61: Batched 4-chunk x pairCount single-pass PrepareWindowMeta with multi-repeat vector ops!
            if constexpr (std::is_same_v<GateT, float>) {
                if (useBatched4) {
                    const uint32_t nVec = 4U * pairCount; // 8 or 12 vectors of 64 floats
                    auto sbAll = UbSlice<float>(UB_MAT64_0 + 2048U);  // 12 x 128 f32 = 6144 B
                    auto stAll = UbSlice<float>(UB_MAT64_0 + 8192U);  // 12 x 64 f32 = 3072 B
                    auto metaAll = UbSlice<float>(UB_MAT64_4);        // 12 x 256 f32 = 12288 B <= 16576 B!
                    SyncBeforeMte2();
                    for (uint32_t stp = 0; stp < 4U; ++stp) {
                        const uint64_t tok = (cBegin + subIdx_ + stp * 2U) * BT;
                        const uint64_t baseOff = (seq.batch * t_->seqLen + seq.seqStart + tok) * t_->hv;
                        auto gDst = UbSlice<float>(UB_MAT64_1 + stp * chunkRowBytes);
                        auto bDst = UbSlice<float>(UB_MAT64_3 + stp * chunkRowBytes);
                        if (pairLoadM) {
                            AscendC::DataCopyExtParams cpP{
                                static_cast<uint16_t>(BT), static_cast<uint32_t>(pairCount * sizeof(float)),
                                static_cast<uint32_t>((t_->hv - pairCount) * sizeof(float)), 0, 0};
                            AscendC::DataCopyPadExtParams<float> pad0{false, 0, 0, 0.0f};
                            AscendC::DataCopyPad(gDst, MakeGm(reinterpret_cast<__gm__ float *>(gRaw_))[baseOff + hv0], cpP, pad0);
                            AscendC::DataCopyPad(bDst, MakeGm(reinterpret_cast<__gm__ float *>(betaRaw_))[baseOff + hv0], cpP, pad0);
                        } else {
                            AscendC::DataCopy(gDst, MakeGm(reinterpret_cast<__gm__ float *>(gRaw_))[baseOff], BT * hv32);
                            AscendC::DataCopy(bDst, MakeGm(reinterpret_cast<__gm__ float *>(betaRaw_))[baseOff], BT * hv32);
                        }
                    }
                    VecDupF32(sbAll, 0.0f, nVec * 128U);
                    Fence<AscendC::HardEvent::MTE2_V>();
                    AscendC::PipeBarrier<PIPE_V>();

                    for (uint32_t stp = 0; stp < 4U; ++stp) {
                        auto gCur = UbSlice<float>(UB_MAT64_1 + stp * chunkRowBytes);
                        auto bCur = UbSlice<float>(UB_MAT64_3 + stp * chunkRowBytes);
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            const uint32_t v = stp * pairCount + h;
                            auto offH = (h == 0U) ? gOffUb : ((h == 1U) ? bOffUb : cOffUb);
                            auto mH = metaAll[v * 256U];
                            AscendC::Gather(sbAll[v * 128U], gCur, offH, 0U, BT);
                            AscendC::Gather(mH[MetaRow::BETA_EFF * BT], bCur, offH, 0U, BT);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t st = 0; st < 6U; ++st) {
                        auto offSt = scanOffs[st * 64U];
                        for (uint32_t v = 0; v < nVec; ++v) {
                            AscendC::Gather(stAll[v * 64U], sbAll[v * 128U], offSt, 0U, BT);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(sbAll, sbAll, stAll, 64, static_cast<uint8_t>(nVec), {1, 1, 1, 16, 16, 8});
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    Fence<AscendC::HardEvent::V_S>();
                    float gLast[12];
                    for (uint32_t v = 0; v < nVec; ++v) {
                        gLast[v] = sbAll[v * 128U].GetValue(BT - 1U);
                    }
                    AscendC::Copy(metaAll[MetaRow::G_CUMSUM * BT], sbAll, 64, static_cast<uint8_t>(nVec), {1, 1, 32, 16});
                    AscendC::Exp(metaAll[MetaRow::GAMMA * BT],     sbAll, 64, static_cast<uint8_t>(nVec), {1, 1, 32, 16});
                    AscendC::Muls(metaAll[MetaRow::R_DECAY * BT],  sbAll, -1.0f, 64, static_cast<uint8_t>(nVec), {1, 1, 32, 16});
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t v = 0; v < nVec; ++v) {
                        auto mH = metaAll[v * 256U];
                        VecAddsF32(mH[MetaRow::R_DECAY * BT], mH[MetaRow::R_DECAY * BT], gLast[v], BT);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(metaAll[MetaRow::R_DECAY * BT], metaAll[MetaRow::R_DECAY * BT], 64, static_cast<uint8_t>(nVec), {1, 1, 32, 32});
                    Fence<AscendC::HardEvent::V_MTE3>();
                    for (uint32_t stp = 0; stp < 4U; ++stp) {
                        const uint32_t c = subIdx_ + stp * 2U;
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            const uint32_t v = stp * pairCount + h;
                            AscendC::DataCopy(WinMeta1FA(h, metaBaseC + c), metaAll[v * 256U], 4U * BT);
                        }
                    }
                    Fence<AscendC::HardEvent::MTE3_V>();
                    Fence<AscendC::HardEvent::MTE3_MTE2>();
                    SyncAivSubBlocks();
                    return;
                }
            }

            if (subIdx_ < winLen) {
                const uint64_t tok0 = (cBegin + subIdx_) * BT;
                const uint32_t vt0 = (seq.seqLen - tok0 < BT) ? static_cast<uint32_t>(seq.seqLen - tok0) : BT;
                SyncBeforeMte2();
                IssueMetaFastLoad(seq, hv0, pairCount, pairLoadM, 0U, tok0, vt0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            }
            uint32_t step = 0U;
            for (uint32_t c = subIdx_; c < winLen; c += 2U, ++step) {
                const uint32_t ps = step & 1U;
                const uint32_t nps = ps ^ 1U;
                if (c + 2U < winLen) {
                    if (step >= 1U) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nps);
                    const uint64_t tokN = (cBegin + c + 2U) * BT;
                    const uint32_t vtN = (seq.seqLen - tokN < BT) ? static_cast<uint32_t>(seq.seqLen - tokN) : BT;
                    IssueMetaFastLoad(seq, hv0, pairCount, pairLoadM, nps, tokN, vtN);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nps);
                }
                const uint64_t chunkTok = (cBegin + c) * BT;
                const uint32_t validTokens =
                    (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ps);
                if (step >= 2U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ps);

                if (validTokens == BT) {
                    auto gCur = UbSlice<GateT>(UB_MAT64_1 + ps * 8192U);
                    auto bCur = UbSlice<BetaT>(UB_MAT64_3 + ps * 8192U);
                    for (uint32_t h = 0; h < pairCount; ++h) {
                        auto offH = (h == 0U) ? gOffUb : ((h == 1U) ? bOffUb : cOffUb);
                        auto mH = metaPing[(ps * 3U + h) * 512U];
                        if constexpr (std::is_same_v<GateT, float>) {
                            AscendC::Gather(scanBuf[h * 128U], gCur, offH, 0U, BT);
                            AscendC::Gather(mH[MetaRow::BETA_EFF * BT], bCur, offH, 0U, BT);
                        } else {
                            auto tmpG = UbSlice<GateT>(UB_AUX_0)[h * 64U];
                            auto tmpB = UbSlice<BetaT>(UB_AUX_1)[h * 64U];
                            AscendC::Gather(tmpG.template ReinterpretCast<uint16_t>(), gCur.template ReinterpretCast<uint16_t>(), offH, 0U, BT);
                            AscendC::Gather(tmpB.template ReinterpretCast<uint16_t>(), bCur.template ReinterpretCast<uint16_t>(), offH, 0U, BT);
                        }
                    }
                    if (c + 4U < winLen) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ps);
                    AscendC::PipeBarrier<PIPE_V>();
                    if constexpr (!std::is_same_v<GateT, float>) {
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            auto mH = metaPing[(ps * 3U + h) * 512U];
                            VecCastBf16ToF32R(scanBuf[h * 128U], UbSlice<GateT>(UB_AUX_0)[h * 64U], 1);
                            VecCastBf16ToF32R(mH[MetaRow::BETA_EFF * BT], UbSlice<BetaT>(UB_AUX_1)[h * 64U], 1);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if (fullMeta) {
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            AscendC::DataCopy(metaPing[(ps * 3U + h) * 512U + MetaRow::G_STEP * BT], scanBuf[h * 128U], BT);
                        }
                    }
                    for (uint32_t st = 0; st < 6U; ++st) {
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            AscendC::Gather(scanTmp[h * 64U], scanBuf[h * 128U], scanOffs[st * 64U], 0U, BT);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            VecAddF32R(scanBuf[h * 128U], scanBuf[h * 128U], scanTmp[h * 64U], 1);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    Fence<AscendC::HardEvent::V_S>();
                    float gLast[3] = {0.0f, 0.0f, 0.0f};
                    for (uint32_t h = 0; h < pairCount; ++h) {
                        gLast[h] = scanBuf[h * 128U].GetValue(BT - 1U);
                    }
                    for (uint32_t h = 0; h < pairCount; ++h) {
                        auto mH = metaPing[(ps * 3U + h) * 512U];
                        AscendC::DataCopy(mH[MetaRow::G_CUMSUM * BT], scanBuf[h * 128U], BT);
                        VecExpF32(mH[MetaRow::GAMMA * BT], scanBuf[h * 128U], BT);
                        VecMulsF32R(mH[MetaRow::R_DECAY * BT], scanBuf[h * 128U], -1.0f, 1);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t h = 0; h < pairCount; ++h) {
                        auto mH = metaPing[(ps * 3U + h) * 512U];
                        VecAddsF32(mH[MetaRow::R_DECAY * BT], mH[MetaRow::R_DECAY * BT], gLast[h], BT);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t h = 0; h < pairCount; ++h) {
                        auto mH = metaPing[(ps * 3U + h) * 512U];
                        VecExpF32(mH[MetaRow::R_DECAY * BT], mH[MetaRow::R_DECAY * BT], BT);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ps);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ps);
                    for (uint32_t h = 0; h < pairCount; ++h) {
                        AscendC::DataCopy(WinMeta1FA(h, metaBaseC + c), metaPing[(ps * 3U + h) * 512U], metaCopyFloats);
                    }
                    if (c + 4U < winLen) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ps);
                } else {
                    PrepareWindowMetaFastTail(seq, hv0, pairCount, chunkTok, validTokens, metaBaseC + c, metaCopyFloats, ps, pairLoadM);
                    if (c + 4U < winLen) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ps);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ps);
                    }
                }
            }
            Fence<AscendC::HardEvent::MTE3_V>();
            Fence<AscendC::HardEvent::MTE3_MTE2>();
            SyncAivSubBlocks();
        }
    }

    // ---- PrepareWindowMeta (BT=64, Dispatches to Isolated Fast Path or General Path!) ----
    __aicore__ __attribute__((noinline)) void PrepareWindowMeta(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t metaBaseC, uint32_t winLen, bool fullMeta)
    {
        const uint32_t metaCopyFloats = fullMeta ? (8U * BT) : (4U * BT);
        const bool useGate    = (t_->flags & FLAG_USE_GATE) != 0;
        const bool hasBias    = (t_->flags & FLAG_HAS_DT_BIAS) != 0;
        const bool useBetaSig = (t_->flags & FLAG_USE_BETA_SIGMOID) != 0;
        const bool negEig     = (t_->flags & FLAG_ALLOW_NEG_EIGVAL) != 0;
        const float bFactor   = (useBetaSig && negEig) ? 2.0f : 1.0f;
        const bool fastBulk   = (t_->layoutCode != LAYOUT_BNSD) && (t_->hv <= 32ULL);
        const bool pairLoadM  = std::is_same_v<GateT, float> && std::is_same_v<BetaT, float> &&
                                (pairCount >= 2U) && (t_->layoutCode != LAYOUT_BNSD) && !fastBulk;

        if constexpr (std::is_same_v<GateT, BetaT>) {
            if (!useGate && !useBetaSig && pairCount <= 3U && (pairLoadM || (fastBulk && pairCount >= 2U))) {
                PrepareWindowMetaFast(seq, hk * t_->groupSize + pairBegin, pairCount, cBegin, metaBaseC, winLen, fullMeta, pairLoadM);
                return;
            }
        }

        auto scanOffs = UbSlice<uint32_t>(UB_MAT64_0);
        auto scanBuf  = UbSlice<float>(UB_MAT64_0 + 2048);
        auto scanTmp  = UbSlice<float>(UB_MAT64_0 + 3584);
        auto rawG   = UbSlice<float>(UB_MAT64_2);
        auto rawB   = UbSlice<float>(UB_MAT64_2)[256];
        auto tmp0   = UbSlice<float>(UB_MAT64_2)[512];
        auto tmp1   = UbSlice<float>(UB_MAT64_2)[768];
        auto gOffUb = UbSlice<uint32_t>(UB_MAT64_2 + 4096);
        auto bOffUb = UbSlice<uint32_t>(UB_MAT64_2 + 4608);
        auto cOffUb = UbSlice<uint32_t>(UB_MAT64_2 + 5120);
        auto dOffUb = UbSlice<uint32_t>(UB_MAT64_2 + 5632);
        SyncBeforeMte2();
        AscendC::DataCopy(scanOffs, ConstU32(Slot2Off64::CONST_PREFIX_OFFS), 384);
        VecDupF32(scanBuf[64],  0.0f, 64);
        VecDupF32(scanBuf[192], 0.0f, 64);
        VecDupF32(scanBuf[320], 0.0f, 64);
        Fence<AscendC::HardEvent::MTE2_V>();

        auto gCsUb    = MetaRowUb(MetaRow::G_CUMSUM);
        auto gammaUb  = MetaRowUb(MetaRow::GAMMA);
        auto rDecayUb = MetaRowUb(MetaRow::R_DECAY);
        auto bEffUb   = MetaRowUb(MetaRow::BETA_EFF);
        auto gStepUb  = MetaRowUb(MetaRow::G_STEP);
        auto dgGateUb = MetaRowUb(MetaRow::DG_GATE);
        auto dbActUb  = MetaRowUb(MetaRow::DB_ACT);
        auto dbWrUb   = MetaRowUb(MetaRow::DB_WRITE);
        if (!useGate) VecDupF32(dgGateUb, 1.0f, BT);
        if (!useBetaSig) VecDupF32(dbActUb, 1.0f, BT);
        VecDupF32(dbWrUb, 0.0f, BT);
        AscendC::PipeBarrier<PIPE_V>();

        auto aLogGm   = MakeGm(aLogRaw_);
        auto dtBiasGm = MakeGm(dtBiasRaw_);

        // General coalesced multi-head path (useGate || useBetaSig || pairCount == 4)
        if constexpr (std::is_same_v<GateT, BetaT>) {
        if (pairLoadM || (fastBulk && pairCount >= 2U)) {
            const uint64_t hv0 = hk * t_->groupSize + pairBegin;
            float rates[4], biases[4];
            for (uint32_t h = 0; h < pairCount; ++h) {
                rates[h]  = useGate ? (-ScalarExp(aLogGm.GetValue(hv0 + h))) : 1.0f;
                biases[h] = (useGate && hasBias) ? dtBiasGm.GetValue(hv0 + h) : 0.0f;
            }
            const uint32_t hv32 = static_cast<uint32_t>(t_->hv);
            const uint32_t hv0_32 = static_cast<uint32_t>(hv0);
            constexpr uint32_t elemB = static_cast<uint32_t>(sizeof(GateT));
            Fence<AscendC::HardEvent::V_S>();
            if (pairLoadM) {
                for (uint32_t i = 0; i < BT; ++i) {
                    gOffUb.SetValue(i, i * DMA_BLOCK_BYTES);
                    bOffUb.SetValue(i, i * DMA_BLOCK_BYTES + 4U);
                    if (pairCount >= 3U) cOffUb.SetValue(i, i * DMA_BLOCK_BYTES + 8U);
                    if (pairCount >= 4U) dOffUb.SetValue(i, i * DMA_BLOCK_BYTES + 12U);
                }
            } else {
                for (uint32_t i = 0; i < BT; ++i) {
                    gOffUb.SetValue(i, (i * hv32 + hv0_32 + 0U) * elemB);
                    bOffUb.SetValue(i, (i * hv32 + hv0_32 + 1U) * elemB);
                    if (pairCount >= 3U) cOffUb.SetValue(i, (i * hv32 + hv0_32 + 2U) * elemB);
                    if (pairCount >= 4U) dOffUb.SetValue(i, (i * hv32 + hv0_32 + 3U) * elemB);
                }
            }
            Fence<AscendC::HardEvent::S_V>();
            auto gBulk = UbSlice<GateT>(UB_MAT64_1);
            auto bBulk = UbSlice<BetaT>(UB_MAT64_3);
            for (uint32_t c = subIdx_; c < winLen; c += 2U) {
                const uint64_t chunkTok = (cBegin + c) * BT;
                const uint32_t validTokens =
                    (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
                if (pairLoadM && validTokens > 0U) {
                    const uint64_t base = (seq.batch * t_->seqLen + seq.seqStart + chunkTok) * t_->hv + hv0;
                    AscendC::DataCopyExtParams cpM{
                        static_cast<uint16_t>(validTokens), static_cast<uint32_t>(pairCount * sizeof(float)),
                        static_cast<uint32_t>((t_->hv - pairCount) * sizeof(float)), 0, 0};
                    AscendC::DataCopyPadExtParams<float> padM{false, 0, 0, 0};
                    SyncBeforeMte2();
                    AscendC::DataCopyPad(gBulk.template ReinterpretCast<float>(), MakeGm(reinterpret_cast<__gm__ float *>(gRaw_))[base], cpM, padM);
                    AscendC::DataCopyPad(bBulk.template ReinterpretCast<float>(), MakeGm(reinterpret_cast<__gm__ float *>(betaRaw_))[base], cpM, padM);
                    Fence<AscendC::HardEvent::MTE2_V>();
                } else if (!pairLoadM && validTokens == BT) {
                    const uint64_t base = (seq.batch * t_->seqLen + seq.seqStart + chunkTok) * t_->hv;
                    AscendC::DataCopyExtParams cpG{1, static_cast<uint32_t>(BT * t_->hv * sizeof(GateT)), 0, 0, 0};
                    AscendC::DataCopyExtParams cpB{1, static_cast<uint32_t>(BT * t_->hv * sizeof(BetaT)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<GateT> padG{false, 0, 0, 0};
                    AscendC::DataCopyPadExtParams<BetaT> padB{false, 0, 0, 0};
                    SyncBeforeMte2();
                    AscendC::DataCopyPad(gBulk, MakeGm(gRaw_)[base], cpG, padG);
                    AscendC::DataCopyPad(bBulk, MakeGm(betaRaw_)[base], cpB, padB);
                    Fence<AscendC::HardEvent::MTE2_V>();
                }
                for (uint32_t h = 0; h < pairCount; ++h) {
                    const uint64_t hv = hv0 + h;
                    auto offH = (h == 0U) ? gOffUb : ((h == 1U) ? bOffUb : ((h == 2U) ? cOffUb : dOffUb));
                    if (pairLoadM) {
                        if (validTokens > 0U) {
                            AscendC::Gather(rawG, gBulk.template ReinterpretCast<float>(), offH, 0U, BT);
                            AscendC::Gather(rawB, bBulk.template ReinterpretCast<float>(), offH, 0U, BT);
                        } else {
                            VecDupF32(rawG, 0.0f, BT); VecDupF32(rawB, 0.0f, BT);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                    } else if (validTokens == BT) {
                        if constexpr (std::is_same_v<GateT, float>) {
                            AscendC::Gather(rawG, gBulk, offH, 0U, BT);
                            AscendC::Gather(rawB, bBulk, offH, 0U, BT);
                        } else {
                            auto tmpG = UbSlice<GateT>(UB_AUX_0);
                            auto tmpB = UbSlice<BetaT>(UB_AUX_1);
                            AscendC::Gather(tmpG.template ReinterpretCast<uint16_t>(), gBulk.template ReinterpretCast<uint16_t>(), offH, 0U, BT);
                            AscendC::Gather(tmpB.template ReinterpretCast<uint16_t>(), bBulk.template ReinterpretCast<uint16_t>(), offH, 0U, BT);
                            AscendC::PipeBarrier<PIPE_V>();
                            VecCastBf16ToF32(rawG, tmpG, BT);
                            VecCastBf16ToF32(rawB, tmpB, BT);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        LoadScalarChunk64<GateT>(rawG, gRaw_, seq, chunkTok, hv, validTokens);
                        LoadScalarChunk64<BetaT>(rawB, betaRaw_, seq, chunkTok, hv, validTokens);
                    }
                    if (useGate) {
                        if (hasBias) { VecAddsF32(rawG, rawG, biases[h], BT); AscendC::PipeBarrier<PIPE_V>(); }
                        VecSoftplus(gStepUb, rawG, tmp0, tmp1, BT);
                        VecMulsF32(gStepUb, gStepUb, rates[h], BT);
                        VecSigmoid(dgGateUb, rawG, tmp0, BT);
                        VecMulsF32(dgGateUb, dgGateUb, rates[h], BT);
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        AscendC::DataCopy(gStepUb, rawG, BT);
                        if (validTokens < BT) VecDupF32(dgGateUb, 1.0f, BT);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if (useBetaSig) {
                        VecSigmoid(bEffUb, rawB, tmp0, BT);
                        VecMulsF32(tmp0, bEffUb, -1.0f, BT); AscendC::PipeBarrier<PIPE_V>();
                        VecAddsF32(tmp0, tmp0, 1.0f, BT); AscendC::PipeBarrier<PIPE_V>();
                        VecMulF32(dbActUb, bEffUb, tmp0, BT); AscendC::PipeBarrier<PIPE_V>();
                        if (negEig) {
                            VecMulsF32(bEffUb, bEffUb, bFactor, BT);
                            VecMulsF32(dbActUb, dbActUb, bFactor, BT);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    } else {
                        AscendC::DataCopy(bEffUb, rawB, BT);
                        if (validTokens < BT) VecDupF32(dbActUb, 1.0f, BT);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if (validTokens < BT) {
                        Fence<AscendC::HardEvent::V_S>();
                        for (uint32_t i = validTokens; i < BT; ++i) {
                            gStepUb.SetValue(i, 0.0f); dgGateUb.SetValue(i, 0.0f);
                            bEffUb.SetValue(i, 0.0f);  dbActUb.SetValue(i, 0.0f);
                        }
                        Fence<AscendC::HardEvent::S_V>();
                    }
                    RunScan64(gCsUb, gStepUb, scanBuf, scanTmp, scanOffs);
                    Fence<AscendC::HardEvent::V_S>();
                    const float gLast = (validTokens > 0) ? gCsUb.GetValue(validTokens - 1) : 0.0f;
                    if (validTokens < BT) {
                        for (uint32_t i = validTokens; i < BT; ++i) gCsUb.SetValue(i, 0.0f);
                        Fence<AscendC::HardEvent::S_V>();
                    }
                    VecExpF32(gammaUb, gCsUb, BT);
                    VecMulsF32(rDecayUb, gCsUb, -1.0f, BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    VecAddsF32(rDecayUb, rDecayUb, gLast, BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    VecExpF32(rDecayUb, rDecayUb, BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (validTokens < BT) {
                        Fence<AscendC::HardEvent::V_S>();
                        for (uint32_t i = validTokens; i < BT; ++i) {
                            gammaUb.SetValue(i, 0.0f); rDecayUb.SetValue(i, 0.0f);
                        }
                        Fence<AscendC::HardEvent::S_V>();
                    }
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(WinMeta1FA(h, metaBaseC + c), UbSlice<float>(UB_META), metaCopyFloats);
                    Fence<AscendC::HardEvent::MTE3_V>();
                }
            }
            Fence<AscendC::HardEvent::MTE3_MTE2>();
            SyncAivSubBlocks();
            return;
        }
        }

        for (uint32_t h = 0; h < pairCount; ++h) {
            const uint64_t hv = hk * t_->groupSize + pairBegin + h;
            const float rate    = useGate ? (-ScalarExp(aLogGm.GetValue(hv))) : 1.0f;
            const float biasVal = (useGate && hasBias) ? dtBiasGm.GetValue(hv) : 0.0f;

            if (fastBulk) {
                Fence<AscendC::HardEvent::V_S>();
                const uint32_t hv32 = static_cast<uint32_t>(t_->hv);
                const uint32_t hvIdx = static_cast<uint32_t>(hv);
                for (uint32_t i = 0; i < BT; ++i) {
                    gOffUb.SetValue(i, (i * hv32 + hvIdx) * static_cast<uint32_t>(sizeof(GateT)));
                    bOffUb.SetValue(i, (i * hv32 + hvIdx) * static_cast<uint32_t>(sizeof(BetaT)));
                }
                Fence<AscendC::HardEvent::S_V>();
            }

            for (uint32_t c = subIdx_; c < winLen; c += 2U) {
                const uint64_t chunkTok = (cBegin + c) * BT;
                const uint32_t validTokens =
                    (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;

                if (fastBulk && validTokens == BT) {
                    const uint64_t base = (seq.batch * t_->seqLen + seq.seqStart + chunkTok) * t_->hv;
                    auto gBulk = UbSlice<GateT>(UB_MAT64_1);
                    auto bBulk = UbSlice<BetaT>(UB_MAT64_3);
                    AscendC::DataCopyExtParams cpG{1, static_cast<uint32_t>(BT * t_->hv * sizeof(GateT)), 0, 0, 0};
                    AscendC::DataCopyExtParams cpB{1, static_cast<uint32_t>(BT * t_->hv * sizeof(BetaT)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<GateT> padG{false, 0, 0, 0};
                    AscendC::DataCopyPadExtParams<BetaT> padB{false, 0, 0, 0};
                    SyncBeforeMte2();
                    AscendC::DataCopyPad(gBulk, MakeGm(gRaw_)[base], cpG, padG);
                    AscendC::DataCopyPad(bBulk, MakeGm(betaRaw_)[base], cpB, padB);
                    Fence<AscendC::HardEvent::MTE2_V>();
                    if constexpr (std::is_same_v<GateT, float>) {
                        AscendC::Gather(rawG, gBulk, gOffUb, 0U, BT);
                    } else {
                        auto tmpG = UbSlice<GateT>(UB_AUX_0);
                        AscendC::Gather(tmpG.template ReinterpretCast<uint16_t>(), gBulk.template ReinterpretCast<uint16_t>(), gOffUb, 0U, BT);
                        AscendC::PipeBarrier<PIPE_V>();
                        VecCastBf16ToF32(rawG, tmpG, BT);
                    }
                    if constexpr (std::is_same_v<BetaT, float>) {
                        AscendC::Gather(rawB, bBulk, bOffUb, 0U, BT);
                    } else {
                        auto tmpB = UbSlice<BetaT>(UB_AUX_1);
                        AscendC::Gather(tmpB.template ReinterpretCast<uint16_t>(), bBulk.template ReinterpretCast<uint16_t>(), bOffUb, 0U, BT);
                        AscendC::PipeBarrier<PIPE_V>();
                        VecCastBf16ToF32(rawB, tmpB, BT);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    LoadScalarChunk64<GateT>(rawG, gRaw_, seq, chunkTok, hv, validTokens);
                    LoadScalarChunk64<BetaT>(rawB, betaRaw_, seq, chunkTok, hv, validTokens);
                }

                if (useGate) {
                    if (hasBias) {
                        VecAddsF32(rawG, rawG, biasVal, BT);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    VecSoftplus(gStepUb, rawG, tmp0, tmp1, BT);
                    VecMulsF32(gStepUb, gStepUb, rate, BT);
                    VecSigmoid(dgGateUb, rawG, tmp0, BT);
                    VecMulsF32(dgGateUb, dgGateUb, rate, BT);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::DataCopy(gStepUb, rawG, BT);
                    VecDupF32(dgGateUb, 1.0f, BT);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                if (useBetaSig) {
                    VecSigmoid(bEffUb, rawB, tmp0, BT);
                    VecMulsF32(tmp0, bEffUb, -1.0f, BT); AscendC::PipeBarrier<PIPE_V>();
                    VecAddsF32(tmp0, tmp0, 1.0f, BT); AscendC::PipeBarrier<PIPE_V>();
                    VecMulF32(dbActUb, bEffUb, tmp0, BT); AscendC::PipeBarrier<PIPE_V>();
                    if (negEig) {
                        VecMulsF32(bEffUb, bEffUb, bFactor, BT);
                        VecMulsF32(dbActUb, dbActUb, bFactor, BT);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                } else {
                    AscendC::DataCopy(bEffUb, rawB, BT);
                    VecDupF32(dbActUb, 1.0f, BT);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                if (validTokens < BT) {
                    Fence<AscendC::HardEvent::V_S>();
                    for (uint32_t i = validTokens; i < BT; ++i) {
                        gStepUb.SetValue(i, 0.0f);
                        dgGateUb.SetValue(i, 0.0f);
                        bEffUb.SetValue(i, 0.0f);
                        dbActUb.SetValue(i, 0.0f);
                    }
                    Fence<AscendC::HardEvent::S_V>();
                }

                RunScan64(gCsUb, gStepUb, scanBuf, scanTmp, scanOffs);

                Fence<AscendC::HardEvent::V_S>();
                const float gLast = (validTokens > 0) ? gCsUb.GetValue(validTokens - 1) : 0.0f;
                if (validTokens < BT) {
                    for (uint32_t i = validTokens; i < BT; ++i) gCsUb.SetValue(i, 0.0f);
                    Fence<AscendC::HardEvent::S_V>();
                }

                VecExpF32(gammaUb, gCsUb, BT);
                VecMulsF32(rDecayUb, gCsUb, -1.0f, BT);
                AscendC::PipeBarrier<PIPE_V>();
                VecAddsF32(rDecayUb, rDecayUb, gLast, BT);
                AscendC::PipeBarrier<PIPE_V>();
                VecExpF32(rDecayUb, rDecayUb, BT);
                VecDupF32(dbWrUb, 0.0f, BT);
                AscendC::PipeBarrier<PIPE_V>();

                if (validTokens < BT) {
                    Fence<AscendC::HardEvent::V_S>();
                    for (uint32_t i = validTokens; i < BT; ++i) {
                        gammaUb.SetValue(i, 0.0f);
                        rDecayUb.SetValue(i, 0.0f);
                    }
                    Fence<AscendC::HardEvent::S_V>();
                }

                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(WinMeta1FA(h, metaBaseC + c), UbSlice<float>(UB_META), metaCopyFloats);
                Fence<AscendC::HardEvent::MTE3_V>();
            }
        }
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        SyncAivSubBlocks();
    }

    // ---- PASS 1F-A: Isolated noinline Full-8-Chunk Head Kernel (ZERO tail-path stack spills!) ----
    // SPRINT V55: Reuses MiniKK BF16 cached in UB_FREE_BASE+140416 across h=0..pairCount-1 (halves DataCopyPad!)
    __aicore__ __attribute__((noinline)) void RunPass1FAkkFull8Head(
        uint32_t kkSlot, uint32_t h, uint32_t metaBase, uint32_t winABase, bool reuseKk = false)
    {
        // SPRINT V56: Reuse BOTH MiniKK_diag (kkCacheBf) AND MiniKK_bot (brc1) across h=0..pairCount-1!
        auto kk32      = UbSlice<float>(UB_FREE_BASE);           // 32 KiB (0 mod 512, reused as topBase!)
        auto lT32      = UbSlice<float>(UB_FREE_BASE + 32960);   // 32 KiB (192 mod 512; upper 16K = lBotOutBf!)
        auto a32       = UbSlice<float>(UB_FREE_BASE + 65920);   // 32 KiB (384 mod 512)
        auto aBfBase   = UbSlice<Bf16>(UB_FREE_BASE + 98880);    // 16 KiB
        auto brc0      = UbSlice<float>(UB_FREE_BASE + 115456);  //  8 KiB
        auto kkBotBf   = UbSlice<Bf16>(UB_FREE_BASE + 123840);   //  8 KiB (reuses brc1 slot across h=0..pairCount-1!)
        auto meta8     = UbSlice<float>(UB_FREE_BASE + 132224);  //  8 KiB (132224..140416)
        auto kkCacheBf = UbSlice<Bf16>(UB_FREE_BASE + 140416);   // 16 KiB (140416..156800 <= 163840!)
        auto strictU32 = UbSlice<float>(UB_FREE_BASE + 167936);  //  4 KiB
        auto topBase   = UbSlice<Bf16>(UB_FREE_BASE);            // 32 KiB aliases kk32 AFTER GJ!
        auto lBotOutBf = UbSlice<Bf16>(UB_FREE_BASE + 32960 + 16384); // 8 KiB upper half of lT32 (disjoint from lT32[0..4095]!)

        const uint32_t blkOff = subIdx_ * HBT;
        const uint32_t l10RowOff = subIdx_ * 16U;
        AscendC::DataCopyExtParams cpKK32{
            static_cast<uint16_t>(HBT), static_cast<uint32_t>(HBT * sizeof(Bf16)),
            static_cast<uint32_t>(HBT * sizeof(Bf16)), 0, 0};
        AscendC::DataCopyExtParams cpKK16{
            static_cast<uint16_t>(16), static_cast<uint32_t>(HBT * sizeof(Bf16)),
            static_cast<uint32_t>(HBT * sizeof(Bf16)), 0, 0};
        AscendC::DataCopyPadExtParams<Bf16> padB{false, 0, 0, 0};
        AscendC::DataCopyExtParams cpA11{
            static_cast<uint16_t>(HBT), static_cast<uint32_t>(HBT * sizeof(Bf16)),
            0, static_cast<uint32_t>(HBT * sizeof(Bf16)), 0};

        SyncBeforeMte2();
        for (uint32_t j = 0; j < 8U; ++j) {
            const uint32_t mc = metaBase + j;
            if (!reuseKk) {
                AscendC::DataCopyPad(kkCacheBf[j * 1024U], MiniKK(kkSlot, j)[blkOff * BT + blkOff], cpKK32, padB);
            }
            AscendC::DataCopy(meta8[j * 64U], WinMeta1FA(h, mc)[MetaRow::G_CUMSUM * BT], BT);
            AscendC::DataCopy(meta8[512U + j * 64U], WinMeta1FA(h, mc)[MetaRow::BETA_EFF * BT], BT);
        }
        Fence<AscendC::HardEvent::MTE2_V>();
        VecCastBf16ToF32R(kk32, kkCacheBf, 128);
        VecMulsF32R(meta8[1024U], meta8, -1.0f, 8);
        VecMulsF32R(meta8[1536U], meta8[512U], -1.0f, 8);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < 8U; ++j) {
            AscendC::Brcb(brc0[j * 256U], meta8[1024U + j * 64U + blkOff], 4, {1, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < 8U; ++j) {
            AscendC::Add(lT32[j * 1024U], meta8[j * 64U + blkOff], brc0[j * 256U], HBT, HBT, {1, 1, 0, 4, 0, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(lT32, lT32, 80.0f, 64ULL, 128, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(lT32, lT32, 64ULL, 128, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < 8U; ++j) {
            VecMulF32R(lT32[j * 1024U], lT32[j * 1024U], strictU32, 16);
        }
        AscendC::PipeBarrier<PIPE_V>();
        VecMulF32R(lT32, lT32, kk32, 128);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < 8U; ++j) {
            AscendC::Mul(lT32[j * 1024U], lT32[j * 1024U], meta8[1536U + j * 64U + blkOff], HBT, HBT, {1, 1, 1, 4, 4, 0});
        }
        AscendC::Duplicate(a32, 0.0f, 64ULL, 128, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();

        // Reuse ONE pair of 16-element address tables for pack + unpack (halves stack frame!)
        const uint64_t lTAddr = lT32.GetPhyAddr();
        const uint64_t kkAddr = kk32.GetPhyAddr();
        const uint64_t aAddr  = a32.GetPhyAddr();
        uint64_t tSrc[16], tDst[16];
        for (uint32_t j = 0; j < 8U; ++j) {
            tSrc[j]           = lTAddr + j * 1024U * sizeof(float);
            tSrc[8U + j]      = lTAddr + (j * 1024U + 8U) * sizeof(float);
            tDst[2U * j]      = kkAddr + j * 8U * sizeof(float);
            tDst[2U * j + 1U] = kkAddr + (8U + j) * 8U * sizeof(float);
        }
        AscendC::TransDataTo5HD<float>(tDst, tSrc, {false, false, 64, 16, 2});
        AscendC::Duplicate(a32, 1.0f, 8ULL, 32, 1, 33);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::MulAddDst<float, float, true>(
            a32[HBT * 8U], a32[0U], kk32[8U], 64ULL, static_cast<uint8_t>(HBT - 1U), {1, 1, 0, 32, 0, 1});
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t k = 1U; k + 1U < HBT; ++k) {
            const uint32_t rStart = k + 1U;
            const uint8_t remRows = static_cast<uint8_t>(HBT - rStart);
            const uint32_t nColGrp = (k >> 3) + 1U;
            for (uint32_t cg = 0; cg < nColGrp; ++cg) {
                AscendC::MulAddDst<float, float, false>(
                    a32[(rStart * HBT + cg * 8U) * 8U],
                    a32[(k      * HBT + cg * 8U) * 8U],
                    kk32[(k     * HBT + rStart)  * 8U],
                    64ULL, remRows, {1, 1, 0, 32, 0, 1});
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        for (uint32_t j = 0; j < 8U; ++j) {
            tSrc[j]           = aAddr  + j * 8U * sizeof(float);
            tSrc[8U + j]      = aAddr  + (8U + j) * 8U * sizeof(float);
            tDst[2U * j]      = lTAddr + j * 1024U * sizeof(float);
            tDst[2U * j + 1U] = lTAddr + (j * 1024U + 8U) * sizeof(float);
        }
        AscendC::TransDataTo5HD<float>(tDst, tSrc, {false, false, 64, 2, 16});
        AscendC::PipeBarrier<PIPE_V>();
        VecCastF32ToBf16R(aBfBase, lT32, 128);

        if (subIdx_ == 0U) {
            AscendC::Duplicate(topBase, Bf16(0), 128ULL, 128, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < 8U; ++j) {
                AscendC::Copy(topBase[j * 2048U], aBfBase[j * 1024U], HBT, HBT, {1, 1, 4, 2});
            }
            Fence<AscendC::HardEvent::V_MTE3>();
            for (uint32_t j = 0; j < 8U; ++j) {
                AscendC::DataCopy(WinA(h, winABase + j), topBase[j * 2048U], HBT * BT);
            }
        } else {
            Fence<AscendC::HardEvent::V_MTE3>();
            for (uint32_t j = 0; j < 8U; ++j) {
                AscendC::DataCopyPad(WinA(h, winABase + j)[HBT * BT + HBT], aBfBase[j * 1024U], cpA11);
            }
        }

        // Batched -L_bot overlapped 100% with WinA MTE3 DMA (MiniKK_bot cached across h=0..pairCount-1!)
        if (!reuseKk) {
            for (uint32_t j = 0; j < 8U; ++j) {
                AscendC::DataCopyPad(kkBotBf[j * 512U], MiniKK(kkSlot, j)[(HBT + l10RowOff) * BT], cpKK16, padB);
            }
            Fence<AscendC::HardEvent::MTE2_V>();
        }
        VecCastBf16ToF32R(a32, kkBotBf, 64);
        for (uint32_t j = 0; j < 8U; ++j) {
            AscendC::Brcb(brc0[j * 128U], meta8[j * 64U + HBT + l10RowOff], 2, {1, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < 8U; ++j) {
            AscendC::Add(lT32[j * 512U], meta8[1024U + j * 64U], brc0[j * 128U], HBT, 16, {1, 1, 0, 4, 0, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(lT32, lT32, 80.0f, 64ULL, 64, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(lT32, lT32, 64ULL, 64, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        VecMulF32R(lT32, lT32, a32, 64);
        for (uint32_t j = 0; j < 8U; ++j) {
            AscendC::Brcb(brc0[j * 128U], meta8[1536U + j * 64U + HBT + l10RowOff], 2, {1, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < 8U; ++j) {
            AscendC::Mul(lT32[j * 512U], lT32[j * 512U], brc0[j * 128U], HBT, 16, {1, 1, 0, 4, 4, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();
        VecCastF32ToBf16R(lBotOutBf, lT32, 64);
        Fence<AscendC::HardEvent::V_MTE3>();
        for (uint32_t j = 0; j < 8U; ++j) {
            AscendC::DataCopy(LbotBf16(h, kkSlot, j)[l10RowOff * HBT], lBotOutBf[j * 512U], 512U);
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ __attribute__((noinline)) void RunPass1FAkkTailHead(
        const SeqMeta &seq, uint64_t cBegin, uint32_t c0, uint32_t cEnd,
        uint32_t metaBase, uint32_t winABase, uint32_t kkSlot, uint32_t h)
    {
        auto kk0       = UbSlice<float>(UB_FREE_BASE);
        auto lT0       = UbSlice<float>(UB_FREE_BASE + 32960);
        auto a0        = UbSlice<float>(UB_FREE_BASE + 65920);
        auto aBf0      = UbSlice<Bf16>(UB_FREE_BASE + 98880);
        auto brcS      = UbSlice<float>(UB_FREE_BASE + 115456);
        auto gAll0     = UbSlice<float>(UB_FREE_BASE + 132224);
        auto bAll0     = gAll0[64];
        auto negG0     = gAll0[128];
        auto eye32     = UbSlice<float>(UB_FREE_BASE + 163840);
        auto strictU32 = UbSlice<float>(UB_FREE_BASE + 167936);
        auto topRow    = UbSlice<Bf16>(UB_FREE_BASE);

        const uint32_t blkOff = subIdx_ * HBT;
        const uint32_t l10RowOff = subIdx_ * 16U;
        AscendC::DataCopyExtParams cpKK32{
            static_cast<uint16_t>(HBT), static_cast<uint32_t>(HBT * sizeof(Bf16)),
            static_cast<uint32_t>(HBT * sizeof(Bf16)), 0, 0};
        AscendC::DataCopyExtParams cpKK16{
            static_cast<uint16_t>(16), static_cast<uint32_t>(HBT * sizeof(Bf16)),
            static_cast<uint32_t>(HBT * sizeof(Bf16)), 0, 0};
        AscendC::DataCopyPadExtParams<Bf16> padB{false, 0, 0, 0};
        AscendC::DataCopyExtParams cpA11{
            static_cast<uint16_t>(HBT), static_cast<uint32_t>(HBT * sizeof(Bf16)),
            0, static_cast<uint32_t>(HBT * sizeof(Bf16)), 0};

        for (uint32_t c = c0; c < cEnd; ++c) {
            const uint32_t j = c - c0;
            const uint32_t mc = metaBase + j;
            const uint32_t ac = winABase + j;
            auto kkSrc = MiniKK(kkSlot, j);
            const uint64_t tok = (cBegin + c) * BT;
            const uint32_t validTokens = (seq.seqLen - tok < BT) ? static_cast<uint32_t>(seq.seqLen - tok) : BT;
            const uint32_t validHalf =
                (validTokens > blkOff)
                    ? ((validTokens - blkOff) < HBT ? (validTokens - blkOff) : HBT)
                    : 0U;

            SyncBeforeMte2();
            AscendC::DataCopy(gAll0, WinMeta1FA(h, mc)[MetaRow::G_CUMSUM * BT], BT);
            AscendC::DataCopy(bAll0, WinMeta1FA(h, mc)[MetaRow::BETA_EFF * BT], BT);
            if (validHalf > 0) {
                AscendC::DataCopyPad(aBf0, kkSrc[blkOff * BT + blkOff], cpKK32, padB);
                AscendC::DataCopy(a0, eye32, HBT * HBT);
            }
            Fence<AscendC::HardEvent::MTE2_V>();

            if (validHalf > 0) {
                VecCastBf16ToF32R(kk0, aBf0, 16);
                auto gH0 = gAll0[blkOff]; auto bH0 = bAll0[blkOff];
                VecMulsF32(negG0, gH0, -1.0f, HBT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(brcS, negG0, 4, {1, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(lT0, gH0, brcS, HBT, HBT, {1, 1, 0, 4, 0, 1});
                AscendC::PipeBarrier<PIPE_V>();
                VecMulF32R(lT0, lT0, strictU32, 16); AscendC::PipeBarrier<PIPE_V>();
                VecMinsF32(lT0, lT0, 80.0f, HBT * HBT); AscendC::PipeBarrier<PIPE_V>();
                VecExpF32(lT0, lT0, HBT * HBT); AscendC::PipeBarrier<PIPE_V>();
                VecMulF32R(lT0, lT0, strictU32, 16); AscendC::PipeBarrier<PIPE_V>();
                VecMulF32R(lT0, lT0, kk0, 16); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(lT0, lT0, bH0, HBT, HBT, {1, 1, 1, 4, 4, 0}); AscendC::PipeBarrier<PIPE_V>();
                if (validHalf < HBT) {
                    VecDupF32(a0[validHalf * HBT], 0.0f, (HBT - validHalf) * HBT);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                for (uint32_t k = 0; k + 1U < validHalf; ++k) {
                    const uint32_t rStart = k + 1U;
                    const uint32_t remRows = validHalf - rStart;
                    AscendC::Brcb(brcS, lT0[k * HBT], 4, {1, 8}); AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(kk0, a0[k * HBT], brcS[rStart * 8U], HBT, remRows, {1, 1, 0, 4, 0, 1}); AscendC::PipeBarrier<PIPE_V>();
                    VecSubF32(a0[rStart * HBT], a0[rStart * HBT], kk0, remRows * HBT); AscendC::PipeBarrier<PIPE_V>();
                }
                VecCastF32ToBf16R(aBf0, a0, 16);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                VecDupBf16(aBf0, Bf16(0), HBT * HBT);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if (subIdx_ == 0) {
                VecDupBf16(topRow, Bf16(0), HBT * BT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Copy(topRow, aBf0, HBT, HBT, {1, 1, 4, 2});
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(WinA(h, ac), topRow, HBT * BT);
                Fence<AscendC::HardEvent::MTE3_V>();
            } else {
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopyPad(WinA(h, ac)[HBT * BT + HBT], aBf0, cpA11);
                Fence<AscendC::HardEvent::MTE3_V>();
            }

            if (validTokens > HBT + l10RowOff) {
                SyncBeforeMte2();
                AscendC::DataCopyPad(aBf0, kkSrc[(HBT + l10RowOff) * BT], cpKK16, padB);
                VecMulsF32(negG0, gAll0, -1.0f, HBT);
                AscendC::Brcb(brcS, gAll0[HBT + l10RowOff], 2, {1, 8});
                Fence<AscendC::HardEvent::MTE2_V>();
                VecCastBf16ToF32R(kk0, aBf0, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(lT0, negG0, brcS, HBT, 16, {1, 1, 0, 4, 0, 1}); AscendC::PipeBarrier<PIPE_V>();
                VecMinsF32(lT0, lT0, 80.0f, 512); AscendC::PipeBarrier<PIPE_V>();
                VecExpF32(lT0, lT0, 512); AscendC::PipeBarrier<PIPE_V>();
                VecMulF32R(lT0, lT0, kk0, 8);
                VecMulsF32(negG0, bAll0[HBT + l10RowOff], -1.0f, 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(brcS, negG0, 2, {1, 8}); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(lT0, lT0, brcS, HBT, 16, {1, 1, 0, 4, 4, 1}); AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(aBf0, lT0, 8);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                VecDupBf16(aBf0, Bf16(0), 512);
                AscendC::PipeBarrier<PIPE_V>();
            }
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(LbotBf16(h, kkSlot, j)[l10RowOff * HBT], aBf0, 512);
            Fence<AscendC::HardEvent::MTE3_V>();
        }
    }

    // ---- SPRINT V46B/V47: 4-Chunk Double-Buffered Vectorized Pack WinA[0..winLen-1] -> CacheA ----
    __aicore__ __attribute__((noinline)) void PackWinASegToCache(uint64_t cBegin, uint32_t winLen)
    {
        const uint32_t h = subIdx_;
        auto flipOff = UbSlice<uint32_t>(UB_FREE_BASE);
        auto maskSL  = UbSlice<uint16_t>(UB_FREE_BASE + 4096U);
        auto maskSU  = UbSlice<uint16_t>(UB_FREE_BASE + 6144U);
        auto a00     = UbSlice<uint16_t>(UB_FREE_BASE + 8192U);   // 4 * 2 KiB = 8 KiB
        auto a11     = UbSlice<uint16_t>(UB_FREE_BASE + 16384U);  // 4 * 2 KiB = 8 KiB
        auto rot11   = UbSlice<uint16_t>(UB_FREE_BASE + 24576U);  // 4 * 2 KiB = 8 KiB
        AscendC::LocalTensor<Bf16> inBuf[2]  = {UbSlice<Bf16>(UB_FREE_BASE + 32768U), UbSlice<Bf16>(UB_FREE_BASE + 65536U)};
        AscendC::LocalTensor<Bf16> outBuf[2] = {UbSlice<Bf16>(UB_FREE_BASE + 98304U), UbSlice<Bf16>(UB_FREE_BASE + 114688U)};

        SyncBeforeMte2();
        AscendC::DataCopy(flipOff, ConstU32(Slot2Off64::CONST_FLIP32_OFFS), HBT * HBT);
        AscendC::DataCopy(maskSL,  ConstU16(Slot2Off64::CONST_MASKSL32_U16), HBT * HBT);
        AscendC::DataCopy(maskSU,  ConstU16(Slot2Off64::CONST_MASKSU32_U16), HBT * HBT);
        const uint32_t n0 = (winLen < 4U) ? winLen : 4U;
        AscendC::DataCopy(inBuf[0], WinA(h, 0U), n0 * BT * BT);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0U);

        for (uint32_t b = 0; b < winLen; b += 4U) {
            const uint32_t step = b >> 2;
            const uint32_t ps   = step & 1U;
            const uint32_t nps  = ps ^ 1U;
            const uint32_t n    = (b + 4U < winLen) ? 4U : (winLen - b);

            if (b + 4U < winLen) {
                if (step >= 1U) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nps);
                const uint32_t nN = (b + 8U < winLen) ? 4U : (winLen - (b + 4U));
                AscendC::DataCopy(inBuf[nps], WinA(h, b + 4U), nN * BT * BT);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nps);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ps);
            if (step >= 2U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ps);
            auto outU16 = outBuf[ps].template ReinterpretCast<uint16_t>();
            auto a00Bf  = a00.template ReinterpretCast<Bf16>();
            auto a11Bf  = a11.template ReinterpretCast<Bf16>();
            for (uint32_t j = 0; j < n; ++j) {
                AscendC::Copy(a00Bf[j * 1024U], inBuf[ps][j * BT * BT], HBT, HBT, {1, 1, 2, 4});
                AscendC::Copy(a11Bf[j * 1024U], inBuf[ps][j * BT * BT + HBT * BT + HBT], HBT, HBT, {1, 1, 2, 4});
                AscendC::Copy(outBuf[ps][j * 2048U + 1024U], inBuf[ps][j * BT * BT + HBT * BT], HBT, HBT, {1, 1, 2, 4});
            }
            if (b + 8U < winLen) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ps);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < n; ++j) {
                AscendC::Gather(rot11[j * 1024U], a11[j * 1024U], flipOff, 0U, HBT * HBT);
                AscendC::And(a00[j * 1024U], a00[j * 1024U], maskSL, 128ULL, 8, {1, 1, 1, 8, 8, 8});
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < n; ++j) {
                AscendC::And(rot11[j * 1024U], rot11[j * 1024U], maskSU, 128ULL, 8, {1, 1, 1, 8, 8, 8});
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < n; ++j) {
                AscendC::Or(outU16[j * 2048U], a00[j * 1024U], rot11[j * 1024U], 128ULL, 8, {1, 1, 1, 8, 8, 8});
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ps);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ps);
            for (uint32_t j = 0; j < n; ++j) {
                AscendC::DataCopy(CacheA(h, cBegin + b + j), outBuf[ps][j * 2048U], 2U * HBT * HBT);
            }
            if (b + 8U < winLen) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ps);
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    // ---- SPRINT V46B/V47: 4-Chunk Double-Buffered Vectorized Unpack CacheA -> WinA[0..winLen-1] ----
    __aicore__ __attribute__((noinline)) void UnpackCacheAToWinASeg(
        const SeqMeta &seq, uint64_t cBegin, uint32_t winLen)
    {
        const uint32_t h = subIdx_;
        auto flipOff = UbSlice<uint32_t>(UB_FREE_BASE);
        auto maskSL  = UbSlice<uint16_t>(UB_FREE_BASE + 4096U);
        auto eyeU16  = UbSlice<uint16_t>(UB_FREE_BASE + 6144U);
        auto a00U16  = UbSlice<uint16_t>(UB_FREE_BASE + 8192U);   // 4 * 2 KiB = 8 KiB
        auto a11U16  = UbSlice<uint16_t>(UB_FREE_BASE + 16384U);  // 4 * 2 KiB = 8 KiB
        AscendC::LocalTensor<Bf16> inBuf[2]  = {UbSlice<Bf16>(UB_FREE_BASE + 24576U), UbSlice<Bf16>(UB_FREE_BASE + 40960U)};
        AscendC::LocalTensor<Bf16> outBuf[2] = {UbSlice<Bf16>(UB_FREE_BASE + 57344U), UbSlice<Bf16>(UB_FREE_BASE + 90112U)};

        SyncBeforeMte2();
        AscendC::DataCopy(flipOff, ConstU32(Slot2Off64::CONST_FLIP32_OFFS), HBT * HBT);
        AscendC::DataCopy(maskSL,  ConstU16(Slot2Off64::CONST_MASKSL32_U16), HBT * HBT);
        AscendC::DataCopy(eyeU16,  ConstU16(Slot2Off64::CONST_EYE32_U16),    HBT * HBT);
        const uint32_t n0 = (winLen < 4U) ? winLen : 4U;
        for (uint32_t j = 0; j < n0; ++j) {
            AscendC::DataCopy(inBuf[0][j * 2048U], CacheA(h, cBegin + j), 2U * HBT * HBT);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0U);

        for (uint32_t b = 0; b < winLen; b += 4U) {
            const uint32_t step = b >> 2;
            const uint32_t ps   = step & 1U;
            const uint32_t nps  = ps ^ 1U;
            const uint32_t n    = (b + 4U < winLen) ? 4U : (winLen - b);

            if (b + 4U < winLen) {
                if (step >= 1U) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nps);
                const uint32_t nN = (b + 8U < winLen) ? 4U : (winLen - (b + 4U));
                for (uint32_t j = 0; j < nN; ++j) {
                    AscendC::DataCopy(inBuf[nps][j * 2048U], CacheA(h, cBegin + b + 4U + j), 2U * HBT * HBT);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nps);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ps);
            if (step >= 2U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ps);
            auto inU16 = inBuf[ps].template ReinterpretCast<uint16_t>();
            auto a00Bf = a00U16.template ReinterpretCast<Bf16>();
            auto a11Bf = a11U16.template ReinterpretCast<Bf16>();
            for (uint32_t j = 0; j < n; ++j) {
                auto pU16 = inU16[j * 2048U];
                AscendC::Gather(a11U16[j * 1024U], pU16, flipOff, 0U, HBT * HBT);
                AscendC::And(a00U16[j * 1024U], pU16, maskSL, 128ULL, 8, {1, 1, 1, 8, 8, 8});
                VecDupBf16(outBuf[ps][j * BT * BT], Bf16(0), HBT * BT);
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < n; ++j) {
                AscendC::And(a11U16[j * 1024U], a11U16[j * 1024U], maskSL, 128ULL, 8, {1, 1, 1, 8, 8, 8});
                AscendC::Or(a00U16[j * 1024U], a00U16[j * 1024U], eyeU16, 128ULL, 8, {1, 1, 1, 8, 8, 8});
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < n; ++j) {
                auto dstJ = outBuf[ps][j * BT * BT];
                AscendC::Or(a11U16[j * 1024U], a11U16[j * 1024U], eyeU16, 128ULL, 8, {1, 1, 1, 8, 8, 8});
                AscendC::Copy(dstJ[0U], a00Bf[j * 1024U], HBT, HBT, {1, 1, 4, 2});
                AscendC::Copy(dstJ[HBT * BT], inBuf[ps][j * 2048U + 1024U], HBT, HBT, {1, 1, 4, 2});
            }
            if (b + 8U < winLen) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ps);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < n; ++j) {
                auto dstJ = outBuf[ps][j * BT * BT];
                AscendC::Copy(dstJ[HBT * BT + HBT], a11Bf[j * 1024U], HBT, HBT, {1, 1, 4, 2});
            }
            const uint64_t lastTok = (cBegin + b + n - 1U) * BT;
            if (seq.seqLen - lastTok < BT) {
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t j = 0; j < n; ++j) {
                    const uint64_t chunkTok = (cBegin + b + j) * BT;
                    if (seq.seqLen - chunkTok < BT) {
                        const uint32_t vt = static_cast<uint32_t>(seq.seqLen - chunkTok);
                        VecDupBf16(outBuf[ps][j * BT * BT + vt * BT], Bf16(0), (BT - vt) * BT);
                    }
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ps);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ps);
            AscendC::DataCopy(WinA(h, b), outBuf[ps], n * BT * BT);
            if (b + 8U < winLen) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ps);
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    // ---- SPRINT V46B: Fast 8-Chunk Meta4 Copy into WinMeta[0..mLen-1] (100% hidden behind Cube 1B!) ----
    __aicore__ __attribute__((noinline)) void CopyMiniMeta4ToWinMeta(uint32_t cStart, uint32_t mLen)
    {
        const uint32_t h = subIdx_;
        auto buf = UbSlice<float>(UB_MAT64_0);
        SyncBeforeMte2();
        for (uint32_t mc = 0; mc < mLen; ++mc) {
            AscendC::DataCopy(buf[mc * 256U], WinMeta1FA(h, cStart + mc), 4U * BT);
        }
        Fence<AscendC::HardEvent::MTE2_MTE3>();
        for (uint32_t mc = 0; mc < mLen; ++mc) {
            AscendC::DataCopy(WinMeta(h, mc), buf[mc * 256U], 4U * BT);
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        SyncAivSubBlocks();
    }

    // ---- PASS 1F-A: Block-Overlapped PrepareWindowMeta + Bank-Free 8-Chunk 32x32 GJ ----
    __aicore__ __attribute__((noinline)) void RunPass1FAkk(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t winLen, bool fullMeta, uint32_t dstBaseC = 0U)
    {
        auto aBfBase   = UbSlice<Bf16>(UB_FREE_BASE + 98880);
        auto eye32     = UbSlice<float>(UB_FREE_BASE + 163840);
        auto strictU32 = UbSlice<float>(UB_FREE_BASE + 167936);

        SyncBeforeMte2();
        AscendC::DataCopy(aBfBase, ConstBf16(Slot2Off64::CONST_EYE64_BF16), 2 * HBT * HBT);
        Fence<AscendC::HardEvent::MTE2_V>();
        VecCastBf16ToF32R(eye32,     aBfBase, 16);
        VecCastBf16ToF32R(strictU32, aBfBase[HBT * HBT], 16);
        AscendC::PipeBarrier<PIPE_V>();

        uint32_t step = 0U;
        for (uint32_t c0 = 0; c0 < winLen; c0 += 8U) {
            const uint32_t kkSlot = (c0 >> 3) & 1U;
            const uint32_t cEnd = (c0 + 8U < winLen) ? (c0 + 8U) : winLen;
            const uint32_t nBlk = cEnd - c0;
            const uint32_t gc0 = dstBaseC + c0;
            PrepareWindowMeta(seq, hk, pairBegin, pairCount, cBegin + c0, gc0, nBlk, fullMeta && !cacheWinA4K_);
            WaitCross(kkSlot == 0U ? FLAG_AIC_TO_AIV_0 : FLAG_AIC_TO_AIV_1);
            const uint64_t lastTok = (cBegin + cEnd - 1U) * BT;
            const bool allFull8 = (nBlk == 8U) && (seq.seqLen - lastTok >= BT);

            for (uint32_t h = 0; h < pairCount; ++h) {
                if (allFull8) {
                    RunPass1FAkkFull8Head(kkSlot, h, gc0, gc0, (h > 0U));
                } else {
                    RunPass1FAkkTailHead(seq, cBegin, c0, cEnd, gc0, gc0, kkSlot, h);
                }
                NotifyCross<PIPE_MTE3>(FlagAivToAic(step & 1U));
                ++step;
            }
        }
        SyncAivSubBlocks();
    }

    // ---- MINI-PASS 1F-B (pairCount==2): FULL 64-Row workF (32 KiB!) + Single aBf Slot Overlapped w/ rK! ----
    __aicore__ __attribute__((noinline)) void RunMiniPass1FBPair2(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint64_t cBlkBegin, uint32_t baseC, uint32_t mLen)
    {
        if (mLen == 0U) return;
        const uint32_t h = subIdx_;
        const uint32_t hOther = h ^ 1U;
        const uint64_t hv = hk * t_->groupSize + pairBegin + h;
        // 32.2 + 4*16.2 + 8.2 = 105.1 KiB <= 107.5 KiB (UB_ST_WORK..184 KiB)!
        // metaB[0..1] live in UB_META (2 KiB); gmOther[0..1] live in UB_AUX_1/2!
        auto workF = UbSlice<float>(UB_ST_WORK);                     // 32960 B (64x128 f32 IN ONE SHOT!)
        AscendC::LocalTensor<Bf16>  vBuf[2]    = {UbSlice<Bf16>(UB_ST_WORK + 32960U), UbSlice<Bf16>(UB_ST_WORK + 49536U)};
        AscendC::LocalTensor<Bf16>  kBuf[2]    = {UbSlice<Bf16>(UB_ST_WORK + 66112U), UbSlice<Bf16>(UB_ST_WORK + 82688U)};
        auto aBf   = UbSlice<Bf16>(UB_ST_WORK + 99264U);             //  8384 B (single slot, overlapped w/ rK!)
        AscendC::LocalTensor<float> metaB[2]   = {UbSlice<float>(UB_META), UbSlice<float>(UB_META + 1024U)};
        AscendC::LocalTensor<float> gmOther[2] = {UbSlice<float>(UB_AUX_1), UbSlice<float>(UB_AUX_2)};

        {
            const uint64_t chunkTok = cBlkBegin * BT;
            const uint32_t vt = (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            if (vt < BT) {
                VecDupBf16(vBuf[0], Bf16(0), BT * VD);
                VecDupBf16(kBuf[0], Bf16(0), BT * KD);
                AscendC::PipeBarrier<PIPE_V>();
            }
            SyncBeforeMte2();
            AscendC::DataCopy(metaB[0], WinMeta(h, baseC), 4 * BT);
            if (coopMode_ == 0U) AscendC::DataCopy(gmOther[0], WinMeta(hOther, baseC)[MetaRow::GAMMA * BT], BT);
            AscendC::DataCopy(aBf, WinA(h, baseC), BT * BT);
            if (vt > 0) {
                IssueStridedBf16Rows(vBuf[0], vRaw_, disableL2VDO_, t_->vOffset, t_->vBatchStride,
                                     t_->vTokenStride, t_->vHeadStride,
                                     seq.batch, seq.seqStart + chunkTok, hv, vt);
                IssueStridedBf16Rows(kBuf[0], kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride,
                                     t_->kTokenStride, t_->kHeadStride,
                                     seq.batch, seq.seqStart + chunkTok, hk, vt);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
        }

        auto brc   = UbSlice<float>(UB_BRCB);
        auto bgVec = UbSlice<float>(UB_AUX_0);

        for (uint32_t j = 0; j < mLen; ++j) {
            const uint32_t s = j & 1U;
            const uint32_t ns = s ^ 1U;
            if (j + 1U < mLen) {
                const uint64_t tokN = (cBlkBegin + j + 1U) * BT;
                const uint32_t vtN = (seq.seqLen - tokN < BT) ? static_cast<uint32_t>(seq.seqLen - tokN) : BT;
                if (j >= 1U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ns);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ns);
                }
                if (vtN < BT) {
                    VecDupBf16(vBuf[ns], Bf16(0), BT * VD);
                    VecDupBf16(kBuf[ns], Bf16(0), BT * KD);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2U);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2U);
                }
                AscendC::DataCopy(metaB[ns], WinMeta(h, baseC + j + 1U), 4 * BT);
                if (coopMode_ == 0U) AscendC::DataCopy(gmOther[ns], WinMeta(hOther, baseC + j + 1U)[MetaRow::GAMMA * BT], BT);
                if (vtN > 0) {
                    IssueStridedBf16Rows(vBuf[ns], vRaw_, disableL2VDO_, t_->vOffset, t_->vBatchStride,
                                         t_->vTokenStride, t_->vHeadStride,
                                         seq.batch, seq.seqStart + tokN, hv, vtN);
                    IssueStridedBf16Rows(kBuf[ns], kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride,
                                         t_->kTokenStride, t_->kHeadStride,
                                         seq.batch, seq.seqStart + tokN, hk, vtN);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(ns);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ns);
            }

            const uint64_t chunkTok = (cBlkBegin + j) * BT;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            const uint8_t brcReps = static_cast<uint8_t>((validTokens + 7U) / 8U);
            const uint8_t rowReps = static_cast<uint8_t>(validTokens << 1);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(s);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(s);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
            if (coopMode_ == 0U) {
                SetLam(h,      baseC + j, (validTokens > 0) ? metaB[s][MetaRow::GAMMA * BT].GetValue(validTokens - 1) : 1.0f);
                SetLam(hOther, baseC + j, (validTokens > 0) ? gmOther[s].GetValue(validTokens - 1) : 1.0f);
            }

            VecMulF32R(bgVec, metaB[s][MetaRow::BETA_EFF * BT], metaB[s][MetaRow::GAMMA * BT], 1);
            VecCastBf16ToF32R(workF, aBf, 64);
            if (validTokens > 0U) {
                AscendC::Brcb(brc, metaB[s][MetaRow::BETA_EFF * BT], brcReps, {1, 8});
                AscendC::Brcb(brc[512U], metaB[s][MetaRow::R_DECAY * BT], brcReps, {1, 8});
            }
            AscendC::PipeBarrier<PIPE_V>();
            VecMulsF32R(bgVec, bgVec, -1.0f, 1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(workF, workF, bgVec, BT, BT, {1, 1, 1, 8, 8, 0});
            AscendC::PipeBarrier<PIPE_V>();
            VecCastF32ToBf16R(aBf, workF, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
            AscendC::DataCopy(MiniD(h, j), aBf, BT * BT);
            if (j + 1U < mLen) AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2);

            // FULL 64-row betaV in ONE shot (2 PipeBarriers instead of 6!) overlapped with MiniD MTE3!
            if (validTokens > 0U) {
                VecCastBf16ToF32R(workF, vBuf[s], rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc128(workF, workF, brc, validTokens);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(vBuf[s], workF, rowReps);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(s);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(s);
            AscendC::DataCopy(MiniM(h, j), vBuf[s], BT * VD);
            NotifyCross<PIPE_MTE3>(FlagAivToAic(2U + (j & 1U)));

            // Prefetch next WinA into aBf (L2-hot 8 KiB) overlapped 100% with rK compute + MiniUP MTE3!
            if (j + 1U < mLen) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2);
                AscendC::DataCopy(aBf, WinA(h, baseC + j + 1U), BT * BT);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
            }

            // FULL 64-row rK in ONE shot (2 PipeBarriers instead of 6!) overlapped with Cube -W matmul!
            if (validTokens > 0U) {
                VecCastBf16ToF32R(workF, kBuf[s], rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc128(workF, workF, brc[512U], validTokens);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(kBuf[s], workF, rowReps);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(s);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(s);
            AscendC::DataCopy(MiniUP(h, j), kBuf[s], BT * KD);
            if (j + 2U < mLen) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(s);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(s);
            }
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ __attribute__((noinline)) void RunMiniPass1FBGeneral(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBlkBegin, uint32_t baseC, uint32_t mLen)
    {
        const uint32_t rowBegin = subIdx_ * HBT;
        const uint32_t baseWork = (pairCount <= 2U) ? UB_ST_WORK : UB_ST_WORK3;
        auto aF   = UbSlice<float>(baseWork);                     //  8 KiB (32x64 f32, reused as rkOut Bf16!)
        auto vF   = UbSlice<float>(baseWork + 8384U);             // 16 KiB (32x128 f32)
        AscendC::LocalTensor<Bf16> aBf[2]    = {UbSlice<Bf16>(baseWork + 24960U), UbSlice<Bf16>(baseWork + 45824U)};
        AscendC::LocalTensor<Bf16> vIn[2]    = {UbSlice<Bf16>(baseWork + 29184U), UbSlice<Bf16>(baseWork + 50048U)};
        AscendC::LocalTensor<Bf16> bvBf[2]   = {UbSlice<Bf16>(baseWork + 37504U), UbSlice<Bf16>(baseWork + 58368U)};
        AscendC::LocalTensor<float> metaB[2] = {UbSlice<float>(UB_META), UbSlice<float>(baseWork + 66688U)};
        auto kIn  = UbSlice<Bf16>(baseWork + 67712U);             //  8 KiB (32x128 bf16, shared across h!)

        const uint32_t totalIt = mLen * pairCount;
        if (totalIt > 0U) {
            const uint64_t hv = hk * t_->groupSize + pairBegin;
            const uint64_t chunkTok = cBlkBegin * BT;
            const uint32_t vt = (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            const uint32_t vr = (vt > rowBegin) ? ((vt - rowBegin < HBT) ? (vt - rowBegin) : HBT) : 0U;
            if (vr < HBT) { VecDupBf16(bvBf[0], Bf16(0), HBT * VD); AscendC::PipeBarrier<PIPE_V>(); }
            SyncBeforeMte2();
            AscendC::DataCopy(metaB[0], WinMeta(0, baseC), 4 * BT);
            AscendC::DataCopy(aBf[0], WinA(0, baseC)[rowBegin * BT], HBT * BT);
            if (vr > 0) {
                IssueStridedBf16Rows(vIn[0], vRaw_, disableL2VDO_, t_->vOffset, t_->vBatchStride,
                                     t_->vTokenStride, t_->vHeadStride,
                                     seq.batch, seq.seqStart + chunkTok + rowBegin, hv, vr);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        }

        uint32_t j = 0U;
        uint32_t h = 0U;
        for (uint32_t it = 0; it < totalIt; ++it) {
            const uint32_t s = it & 1U;
            const uint32_t ns = s ^ 1U;
            if (it + 1U < totalIt) {
                const uint32_t hN = (h + 1U < pairCount) ? (h + 1U) : 0U;
                const uint32_t jN = (h + 1U < pairCount) ? j : (j + 1U);
                const uint64_t hvN = hk * t_->groupSize + pairBegin + hN;
                const uint64_t tokN = (cBlkBegin + jN) * BT;
                const uint32_t vtN = (seq.seqLen - tokN < BT) ? static_cast<uint32_t>(seq.seqLen - tokN) : BT;
                const uint32_t vrN = (vtN > rowBegin) ? ((vtN - rowBegin < HBT) ? (vtN - rowBegin) : HBT) : 0U;
                if (it >= 1U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ns);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ns);
                }
                if (vrN < HBT) {
                    VecDupBf16(bvBf[ns], Bf16(0), HBT * VD);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3U);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3U);
                }
                AscendC::DataCopy(metaB[ns], WinMeta(hN, baseC + jN), 4 * BT);
                AscendC::DataCopy(aBf[ns], WinA(hN, baseC + jN)[rowBegin * BT], HBT * BT);
                if (vrN > 0) {
                    IssueStridedBf16Rows(vIn[ns], vRaw_, disableL2VDO_, t_->vOffset, t_->vBatchStride,
                                         t_->vTokenStride, t_->vHeadStride,
                                         seq.batch, seq.seqStart + tokN + rowBegin, hvN, vrN);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(ns);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ns);
            }

            const uint64_t chunkTok = (cBlkBegin + j) * BT;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            const uint32_t validRows =
                (validTokens > rowBegin)
                    ? ((validTokens - rowBegin) < HBT ? (validTokens - rowBegin) : HBT)
                    : 0U;

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(s);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(s);
            SetLam(h, baseC + j, (validTokens > 0) ? metaB[s][MetaRow::GAMMA * BT].GetValue(validTokens - 1) : 1.0f);

            auto brc = UbSlice<float>(UB_BRCB);
            auto bgVec = UbSlice<float>(UB_AUX_0);
            const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);
            const uint8_t rowReps = static_cast<uint8_t>(validRows << 1);
            if (it >= 1U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U);

            VecMulF32R(bgVec, metaB[s][MetaRow::BETA_EFF * BT], metaB[s][MetaRow::GAMMA * BT], 1);
            VecCastBf16ToF32R(aF, aBf[s], 32);
            if (validRows > 0) {
                VecCastBf16ToF32R(vF, vIn[s], rowReps);
                AscendC::Brcb(brc,       metaB[s][MetaRow::BETA_EFF * BT + rowBegin], brcReps, {1, 8});
                AscendC::Brcb(brc[512U], metaB[s][MetaRow::R_DECAY * BT + rowBegin],  brcReps, {1, 8});
            }
            AscendC::PipeBarrier<PIPE_V>();
            VecMulsF32R(bgVec, bgVec, -1.0f, 1);
            if (validRows > 0) RowScaleFromBrc128(vF, vF, brc, validRows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(aF, aF, bgVec, BT, HBT, {1, 1, 1, 8, 8, 0});
            if (validRows > 0) VecCastF32ToBf16R(bvBf[s], vF, rowReps);
            AscendC::PipeBarrier<PIPE_V>();
            VecCastF32ToBf16R(aBf[s], aF, 32);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(s);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(s);
            AscendC::DataCopy(MiniD(h, j)[rowBegin * BT], aBf[s], HBT * BT);
            AscendC::DataCopy(MiniM(h, j)[rowBegin * VD], bvBf[s], HBT * VD);
            if (h + 1U == pairCount) {
                NotifyCross<PIPE_MTE3>(FlagAivToAic(2U + (j & 1U)));
            }
            if (it + 2U < totalIt) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(s);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(s);
            }

            // Hoisted rK -> MiniUP(h, j)[rowBegin * KD] (K loaded ONCE per chunk j when h == 0!)
            auto rkOut = aF.template ReinterpretCast<Bf16>();
            if (h == 0U && validRows > 0U) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2U);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2U);
                IssueStridedBf16Rows(kIn, kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride,
                                     t_->kTokenStride, t_->kHeadStride,
                                     seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2U);
            }
            if (validRows < HBT) {
                VecDupBf16(rkOut, Bf16(0), HBT * KD);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (validRows > 0U) {
                VecCastBf16ToF32R(vF, kIn, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc128(vF, vF, brc[512U], validRows);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(rkOut, vF, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::DataCopy(MiniUP(h, j)[rowBegin * KD], rkOut, HBT * KD);
            if (it + 1U < totalIt) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2U);
            }
            if (++h == pairCount) { h = 0U; ++j; }
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    // ---- SPRINT V43/V45/V46B/V51/V56: Continuous Fused 1FB + P2 + Full-32K Inline CacheA Pack/Unpack ----
    // cacheMode: 0 = direct WinA; 1 = pack WinA -> CacheA inline (packOut at +16576 disjoint from A_bg workF[0..16384]!);
    //            2 = unpack CacheA -> WinA inline (full 32 KiB single-shot workF for vBuf/kBuf/dsF!).
    // SPRINT V66/V68: workF from 3-bank-staggered Axpy rotation + cacheMode=2 WinA overlap (ZERO WaitCross bubbles!)
    __aicore__ inline void Compute1FBChunkPair2(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint64_t cBegin, uint32_t c, uint32_t sp, bool skipAbg, bool waitPrevMte3, bool noL2V,
        const AscendC::LocalTensor<float> &workF, uint32_t cacheMode = 0U)
    {
        const uint32_t h = subIdx_;
        const uint32_t hOther = h ^ 1U;
        const uint64_t hv = hk * t_->groupSize + pairBegin + h;
        const uint64_t chunkTok = (cBegin + c) * BT;
        const uint32_t validTokens =
            (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
        const uint8_t brcReps = static_cast<uint8_t>((validTokens + 7U) / 8U);
        const uint8_t rowReps = static_cast<uint8_t>(validTokens << 1);

        auto vBuf   = UbSlice<Bf16>(UB_ST_WORK + 33088U);      // 111488 (384 mod 512 -> max 50% vs stBuf[0..2]!)
        auto kBuf   = UbSlice<Bf16>(UB_ST_WORK + 49472U);      // 127872 (384 mod 512)
        auto aBf    = UbSlice<Bf16>(UB_ST_WORK + 65856U);      // 144256 (384 mod 512)
        auto metaB  = UbSlice<float>(UB_META);
        auto gmOth  = UbSlice<float>(UB_AUX_1);
        auto bgVec  = UbSlice<float>(UB_AUX_0);
        auto brc    = UbSlice<float>(UB_BRCB);

        if (waitPrevMte3) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2U);
        }
        if (validTokens < BT) {
            VecDupBf16(vBuf, Bf16(0), BT * VD);
            VecDupBf16(kBuf, Bf16(0), BT * KD);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2U);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2U);
        AscendC::DataCopy(metaB, WinMeta1FA(h, c), 4 * BT);
        AscendC::DataCopy(gmOth, WinMeta1FA(hOther, c)[MetaRow::GAMMA * BT], BT);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(2U);
        if (cacheMode == 2U) {
            AscendC::DataCopy(workF.template ReinterpretCast<Bf16>()[2112U], CacheA(h, cBegin + c), 2U * HBT * HBT);
        } else if (!skipAbg || cacheMode == 1U) {
            AscendC::DataCopy(aBf, WinA(h, c), BT * BT);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2U);
        if (validTokens > 0U) {
            IssueStridedBf16Rows(vBuf, vRaw_, noL2V, t_->vOffset, t_->vBatchStride,
                                 t_->vTokenStride, t_->vHeadStride,
                                 seq.batch, seq.seqStart + chunkTok, hv, validTokens);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3U);
            IssueStridedBf16Rows(kBuf, kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride,
                                 t_->kTokenStride, t_->kHeadStride,
                                 seq.batch, seq.seqStart + chunkTok, hk, validTokens);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4U);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(2U);
        SetLam(h,      c, (validTokens > 0U) ? metaB[MetaRow::GAMMA * BT].GetValue(validTokens - 1U) : 1.0f);
        SetLam(hOther, c, (validTokens > 0U) ? gmOth.GetValue(validTokens - 1U) : 1.0f);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2U);

        if (cacheMode == 1U) {
            // SPRINT V59/V66: Resident 190K-UB consts + full 32K workF + packOut(+16576) disjoint from A_bg workF[0..16384]!
            auto flipOff = UbSlice<uint32_t>(UB_CACHE_FLIP);
            auto maskSL  = UbSlice<uint16_t>(UB_CACHE_MSL);
            auto maskSU  = UbSlice<uint16_t>(UB_CACHE_AUX);
            auto a00     = workF.template ReinterpretCast<uint16_t>();
            auto a11     = workF.template ReinterpretCast<uint16_t>()[1120U];
            auto rot11   = workF.template ReinterpretCast<uint16_t>()[2112U];
            auto packOut = workF.template ReinterpretCast<Bf16>()[8288U];
            auto packU16 = packOut.template ReinterpretCast<uint16_t>();
            AscendC::Copy(a00.template ReinterpretCast<Bf16>(), aBf, HBT, HBT, {1, 1, 2, 4});
            AscendC::Copy(a11.template ReinterpretCast<Bf16>(), aBf[HBT * BT + HBT], HBT, HBT, {1, 1, 2, 4});
            AscendC::Copy(packOut[1024U], aBf[HBT * BT], HBT, HBT, {1, 1, 2, 4});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(rot11, a11, flipOff, 0U, HBT * HBT);
            AscendC::And(a00, a00, maskSL, 128ULL, 8, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::And(rot11, rot11, maskSU, 128ULL, 8, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(packU16, a00, rot11, 128ULL, 8, {1, 1, 1, 8, 8, 8});
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::DataCopy(CacheA(h, cBegin + c), packOut, 2U * HBT * HBT);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2U);
        } else if (cacheMode == 2U) {
            auto flipOff = UbSlice<uint32_t>(UB_CACHE_FLIP);
            auto maskSL  = UbSlice<uint16_t>(UB_CACHE_MSL);
            auto eyeU16  = UbSlice<uint16_t>(UB_CACHE_AUX);
            auto a00U16  = workF.template ReinterpretCast<uint16_t>();
            auto a11U16  = workF.template ReinterpretCast<uint16_t>()[1120U];
            auto packIn  = workF.template ReinterpretCast<Bf16>()[2112U];
            auto packU16 = packIn.template ReinterpretCast<uint16_t>();
            AscendC::Gather(a11U16, packU16, flipOff, 0U, HBT * HBT);
            AscendC::And(a00U16, packU16, maskSL, 128ULL, 8, {1, 1, 1, 8, 8, 8});
            VecDupBf16(aBf, Bf16(0), HBT * BT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::And(a11U16, a11U16, maskSL, 128ULL, 8, {1, 1, 1, 8, 8, 8});
            AscendC::Or(a00U16, a00U16, eyeU16, 128ULL, 8, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(a11U16, a11U16, eyeU16, 128ULL, 8, {1, 1, 1, 8, 8, 8});
            AscendC::Copy(aBf[0U], a00U16.template ReinterpretCast<Bf16>(), HBT, HBT, {1, 1, 4, 2});
            AscendC::Copy(aBf[HBT * BT], packIn[1024U], HBT, HBT, {1, 1, 4, 2});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Copy(aBf[HBT * BT + HBT], a11U16.template ReinterpretCast<Bf16>(), HBT, HBT, {1, 1, 4, 2});
            if (validTokens < BT) {
                AscendC::PipeBarrier<PIPE_V>();
                VecDupBf16(aBf[validTokens * BT], Bf16(0), (BT - validTokens) * BT);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::DataCopy(WinA(h, c), aBf, BT * BT);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2U);
        }

        if (validTokens > 0U) {
            AscendC::Brcb(brc,       metaB[MetaRow::BETA_EFF * BT], brcReps, {1, 8});
            AscendC::Brcb(brc[512U], metaB[MetaRow::R_DECAY * BT],  brcReps, {1, 8});
        }
        // SPRINT V67: In cacheMode==2U, run beta*V BEFORE -A_bg so WinA store overlaps 384 vector reps -> ZERO MTE3_V stall!
        if (cacheMode == 2U) {
            if (validTokens > 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3U);
                VecCastBf16ToF32R(workF, vBuf, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc128(workF, workF, brc, validTokens);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(vBuf, workF, rowReps);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::DataCopy(P12BvBf16(sp, h), vBuf, BT * VD);
            if (!skipAbg) {
                VecMulF32R(bgVec, metaB[MetaRow::BETA_EFF * BT], metaB[MetaRow::GAMMA * BT], 1);
                VecCastBf16ToF32R(workF, aBf, 64);
                AscendC::PipeBarrier<PIPE_V>();
                VecMulsF32R(bgVec, bgVec, -1.0f, 1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(workF, workF, bgVec, BT, BT, {1, 1, 1, 8, 8, 0});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U);
                VecCastF32ToBf16R(aBf, workF, 64);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U);
                AscendC::DataCopy(P12AbgBf16(sp, h), aBf, BT * BT);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U);
            }
        } else {
            if (!skipAbg) {
                VecMulF32R(bgVec, metaB[MetaRow::BETA_EFF * BT], metaB[MetaRow::GAMMA * BT], 1);
                VecCastBf16ToF32R(workF, aBf, 64);
                AscendC::PipeBarrier<PIPE_V>();
                VecMulsF32R(bgVec, bgVec, -1.0f, 1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(workF, workF, bgVec, BT, BT, {1, 1, 1, 8, 8, 0});
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(aBf, workF, 64);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U);
                AscendC::DataCopy(P12AbgBf16(sp, h), aBf, BT * BT);
            }
            if (cacheMode == 1U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U);

            if (validTokens > 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3U);
                VecCastBf16ToF32R(workF, vBuf, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc128(workF, workF, brc, validTokens);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(vBuf, workF, rowReps);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::DataCopy(P12BvBf16(sp, h), vBuf, BT * VD);
        }

        if (validTokens > 0U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4U);
            VecCastBf16ToF32R(workF, kBuf, rowReps);
            AscendC::PipeBarrier<PIPE_V>();
            RowScaleFromBrc128(workF, workF, brc[512U], validTokens);
            AscendC::PipeBarrier<PIPE_V>();
            VecCastF32ToBf16R(kBuf, workF, rowReps);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U);
        AscendC::DataCopy(P12RkBf16(sp, h), kBuf, BT * KD);
        NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2U);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2U);
    }

    __aicore__ __attribute__((noinline)) void RunFused1FBAndP2Pair2(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, uint32_t winLen,
        bool isFirstSeg, bool saveAllWinS, bool hasInitState, bool waitWinA, uint32_t cacheMode = 0U)
    {
        if (mLen == 0U) return;
        constexpr uint32_t stElems = 64U * VD;
        const uint32_t stOff = subIdx_ * stElems;
        // SPRINT V64/V66: Keep V in L2 on REPLAY (saveAllWinS) so Pass 3 hits L2 on V!
        const bool noL2V = (!saveAllWinS) && disableL2VDO_;
        // SPRINT V66/V68: 3-buffer bank-staggered Axpy rotation eliminates 254K VecMulsF32 repeats on Case 3!
        AscendC::LocalTensor<float> stBuf[3] = {
            UbSlice<float>(UB_STATE_0),
            UbSlice<float>(UB_STATE_1),
            UbSlice<float>(UB_ST_F1)
        };
        uint32_t sIdx[2] = {0U, 1U};
        uint32_t tmpIdx  = 2U;
        auto dsBf0 = UbSlice<Bf16>(UB_ST_WORK + 74560U);       // 152960 (384 mod 512)
        auto dsBf1 = UbSlice<Bf16>(UB_ST_WORK + 90944U);       // 169344 (384 mod 512 -> end 185728 <= UB_CACHE_FLIP!)

        // SPRINT V59: Load 8 KiB CacheA constants ONCE per segment into top-of-190K UB (above dsBf1 -> full 32K workF!)
        if (cacheMode == 1U || cacheMode == 2U) {
            SyncBeforeMte2();
            AscendC::DataCopy(UbSlice<uint32_t>(UB_CACHE_FLIP), ConstU32(Slot2Off64::CONST_FLIP32_OFFS), HBT * HBT);
            AscendC::DataCopy(UbSlice<uint16_t>(UB_CACHE_MSL),  ConstU16(Slot2Off64::CONST_MASKSL32_U16), HBT * HBT);
            AscendC::DataCopy(UbSlice<uint16_t>(UB_CACHE_AUX),
                              ConstU16(cacheMode == 1U ? Slot2Off64::CONST_MASKSU32_U16 : Slot2Off64::CONST_EYE32_U16),
                              HBT * HBT);
            Fence<AscendC::HardEvent::MTE2_V>();
        }
        if (waitWinA) WaitCross(FLAG_AIC_TO_AIV_PRPS_0);
        const bool skipWS0 = (isFirstSeg && cStart == 0U && !hasInitState);
        Compute1FBChunkPair2(seq, hk, pairBegin, cBegin, cStart, 0U, skipWS0, false, noL2V, stBuf[tmpIdx], cacheMode);

        bool mte3Pending[2] = {false, false};
        const bool storeS0 = (cStart == 0U) && (!skipWS0 || saveAllWinS);
        for (uint32_t h = 0; h < 2U; ++h) {
            auto dsBf = (h == 0U) ? dsBf0 : dsBf1;
            if (storeS0) {
                VecCastF32ToBf16(dsBf, stBuf[sIdx[h]], stElems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(h);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(h);
                AscendC::DataCopy(WinS(h, 0U)[stOff], dsBf, stElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(h);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(h);
                mte3Pending[h] = true;
            }
            NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
        }

        for (uint32_t j = 0; j < mLen; ++j) {
            const uint32_t c = cStart + j;
            if (j + 1U < mLen) {
                Compute1FBChunkPair2(seq, hk, pairBegin, cBegin, c + 1U, (j + 1U) & 1U, false, true, noL2V, stBuf[tmpIdx], cacheMode);
            }
            const bool storeNextS = (c + 1U < winLen || saveAllWinS);
            for (uint32_t h = 0; h < 2U; ++h) {
                auto dsBf = (h == 0U) ? dsBf0 : dsBf1;
                if (mte3Pending[h]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(h);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(h);
                    mte3Pending[h] = false;
                }
                WaitCross(FlagAicToAiv(h));
                AscendC::DataCopy(dsBf, P12DsBf16(h)[stOff], stElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(h);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(h);
                VecCastBf16ToF32(stBuf[tmpIdx], dsBf, stElems);
                AscendC::PipeBarrier<PIPE_V>();
                if (!(j == 0U && skipWS0)) {
                    AscendC::Axpy<float, float>(stBuf[tmpIdx], stBuf[sIdx[h]], GetLam(h, c), stElems);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                const uint32_t newS = tmpIdx;
                tmpIdx = sIdx[h];
                sIdx[h] = newS;

                if (storeNextS) {
                    VecCastF32ToBf16(dsBf, stBuf[newS], stElems);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(h);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(h);
                    AscendC::DataCopy(WinS(h, saveAllWinS ? (c + 1U) : 0U)[stOff], dsBf, stElems);
                    if (j + 1U < mLen) {
                        NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(h);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(h);
                    mte3Pending[h] = true;
                }
            }
        }
        // Restore canonical UB_STATE_0 / UB_STATE_1 layout ONCE per segment!
        if (sIdx[0] != 0U || sIdx[1] != 1U) {
            AscendC::PipeBarrier<PIPE_V>();
            if (sIdx[0] == 1U && sIdx[1] == 0U) {
                AscendC::DataCopy(stBuf[2], stBuf[0], stElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopy(stBuf[0], stBuf[1], stElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopy(stBuf[1], stBuf[2], stElems);
                AscendC::PipeBarrier<PIPE_V>();
            } else if (sIdx[0] == 0U) {
                AscendC::DataCopy(stBuf[1], stBuf[2], stElems);
                AscendC::PipeBarrier<PIPE_V>();
            } else if (sIdx[1] == 1U) {
                AscendC::DataCopy(stBuf[0], stBuf[2], stElems);
                AscendC::PipeBarrier<PIPE_V>();
            } else if (sIdx[0] == 2U && sIdx[1] == 0U) {
                AscendC::DataCopy(stBuf[1], stBuf[0], stElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopy(stBuf[0], stBuf[2], stElems);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::DataCopy(stBuf[0], stBuf[1], stElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopy(stBuf[1], stBuf[2], stElems);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2U);
        for (uint32_t h = 0; h < 2U; ++h) {
            if (mte3Pending[h]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(h);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(h);
            }
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        SyncAivSubBlocks();
    }

    // ---- MINI-PASS 1F-B Dispatch ----
    __aicore__ inline void RunMiniPass1FB(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBlkBegin, uint32_t baseC, uint32_t mLen, bool waitWinA)
    {
        if (waitWinA) WaitCross(FLAG_AIC_TO_AIV_PRPS_0);
        if (pairCount == 2U) {
            RunMiniPass1FBPair2(seq, hk, pairBegin, cBlkBegin, baseC, mLen);
        } else {
            RunMiniPass1FBGeneral(seq, hk, pairBegin, pairCount, cBlkBegin, baseC, mLen);
        }
    }

    // ---- MINI-PASS 2 (<= 8 chunks): Zero-rK-Load Per-Head Pipelined State Recurrence! ----
    __aicore__ __attribute__((noinline)) void RunMiniPass2(
        const SeqMeta &seq, uint64_t hk, uint32_t pairCount,
        uint64_t cBlkBegin, uint32_t baseC, uint32_t c0, uint32_t winLen, uint32_t mLen,
        bool isFirstBlockOfFirstSeg, bool saveAllWinS, bool hasInitState)
    {
        (void)seq; (void)hk; (void)cBlkBegin;
        constexpr uint32_t stElems = 64U * VD;
        const uint32_t stOff = subIdx_ * stElems;
        if (mLen == 0U) return;

        const uint32_t baseWork = (pairCount <= 2U) ? UB_ST_WORK : UB_ST_WORK3;
        auto dsF   = UbSlice<float>(baseWork);
        auto dsBf0 = UbSlice<Bf16>(baseWork + STATE_F32_BYTES + 192U);
        auto dsBf1 = UbSlice<Bf16>(baseWork + STATE_F32_BYTES + STATE_BF16_BYTES + 384U);

        bool mte3Pending[2] = {false, false};
        const bool skipWS0 = isFirstBlockOfFirstSeg && !hasInitState;
        const bool storeS0 = (c0 == 0U && (!skipWS0 || saveAllWinS));
        for (uint32_t h = 0; h < pairCount; ++h) {
            const uint32_t p = h & 1U;
            auto dsBf = (p == 0U) ? dsBf0 : dsBf1;
            if (storeS0) {
                if (mte3Pending[p]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                    mte3Pending[p] = false;
                }
                VecCastF32ToBf16(dsBf, StateUb(h), stElems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::DataCopy(WinS(h, 0)[stOff], dsBf, stElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                mte3Pending[p] = true;
            }
            NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
        }

        for (uint32_t j = 0; j < mLen; ++j) {
            const uint32_t c = c0 + j;
            const bool storeNextS = (c + 1U < winLen || saveAllWinS);
            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t p = h & 1U;
                auto dsBf = (p == 0U) ? dsBf0 : dsBf1;
                auto sUb = StateUb(h);
                VecMulsF32(sUb, sUb, GetLam(h, baseC + j), stElems);
                if (mte3Pending[p]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                    mte3Pending[p] = false;
                }
                WaitCross(FlagAicToAiv(h));
                AscendC::DataCopy(dsBf, P12DsBf16(h)[stOff], stElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
                VecCastBf16ToF32(dsF, dsBf, stElems);
                AscendC::PipeBarrier<PIPE_V>();
                VecAddF32(sUb, sUb, dsF, stElems);
                AscendC::PipeBarrier<PIPE_V>();

                if (storeNextS) {
                    VecCastF32ToBf16(dsBf, sUb, stElems);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                    AscendC::DataCopy(WinS(h, saveAllWinS ? (c + 1U) : 0U)[stOff], dsBf, stElems);
                    if (j + 1U < mLen) {
                        NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                    mte3Pending[p] = true;
                }
            }
        }
        for (uint32_t p = 0; p < 2U; ++p) {
            if (mte3Pending[p]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(p);
            }
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    // ---- MINI-PASS 1B (<= 8 chunks, 100% L2-hot!): Overlapped A_r (BEFORE WaitCross!) + MiniD & Cq! ----
    // SPRINT V51: Reads WinMeta1FA(h, c) directly -> ZERO CopyMiniMeta4ToWinMeta (-124 us)!
    __aicore__ __attribute__((noinline)) void RunMiniPass1B(
        const SeqMeta &seq, uint32_t pairCount, uint64_t cBegin, uint32_t cStart, uint32_t mLen)
    {
        auto mLE64 = UbSlice<float>(UB_MAT64_0);
        auto decF  = UbSlice<float>(UB_MAT64_3);
        auto arF   = UbSlice<float>(UB_MAT64_4);
        AscendC::LocalTensor<float> cqBuf[2] = {UbSlice<float>(UB_MAT64_1), UbSlice<float>(UB_MAT64_2)};
        AscendC::LocalTensor<Bf16>  dBf[2]   = {UbSlice<Bf16>(UB_MAT64_BF0), UbSlice<Bf16>(UB_MAT64_BF2)};
        AscendC::LocalTensor<Bf16>  cqBf[2]  = {UbSlice<Bf16>(UB_MAT64_BF1), UbSlice<Bf16>(UB_MAT64_BF3)};
        AscendC::LocalTensor<float> gBuf[2]  = {UbSlice<float>(UB_AUX_1), UbSlice<float>(UB_AUX_2)};
        AscendC::LocalTensor<float> rBuf[2]  = {UbSlice<float>(UB_AUX_4), UbSlice<float>(UB_AUX_5)};
        auto brc = UbSlice<float>(UB_BRCB);

        SyncBeforeMte2();
        AscendC::DataCopy(dBf[0], ConstBf16(Slot2Off64::CONST_MLE64_BF16), BT * BT);
        Fence<AscendC::HardEvent::MTE2_V>();
        VecCastBf16ToF32(mLE64, dBf[0], BT * BT);
        AscendC::PipeBarrier<PIPE_V>();

        if (pairCount == 1U) {
            for (uint32_t mc = 0; mc < mLen; ++mc) {
                const uint32_t c = cStart + mc;
                const uint64_t chunkTok = (cBegin + c) * BT;
                const uint32_t validTokens =
                    (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
                WaitCross(FlagAicToAiv(mc & 1U));
                if (subIdx_ == 0U) {
                    SyncBeforeMte2();
                    AscendC::DataCopy(cqBf[0], MiniQK(mc), BT * BT);
                    AscendC::DataCopy(gBuf[0], WinMeta(0, c)[MetaRow::G_CUMSUM * BT], BT);
                    Fence<AscendC::HardEvent::MTE2_V>();
                    VecCastBf16ToF32(cqBuf[0], cqBf[0], BT * BT);
                    BuildCausalDecay64(decF, gBuf[0], mLE64, validTokens);
                    VecCastF32ToBf16(dBf[0], decF, BT * BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    VecMulsF32(decF, decF, scale_, BT * BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    VecMulF32(decF, cqBuf[0], decF, BT * BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    VecCastF32ToBf16(cqBf[0], decF, BT * BT);
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(MiniD(0, mc),  dBf[0],  BT * BT);
                    AscendC::DataCopy(MiniWM(0, mc), cqBf[0], BT * BT);
                    Fence<AscendC::HardEvent::MTE3_V>();
                } else {
                    SyncBeforeMte2();
                    AscendC::DataCopy(dBf[0],  WinA(0, c), BT * BT);
                    AscendC::DataCopy(rBuf[0], WinMeta(0, c)[MetaRow::R_DECAY * BT], BT);
                    Fence<AscendC::HardEvent::MTE2_V>();
                    VecCastBf16ToF32(arF, dBf[0], BT * BT);
                    AscendC::Brcb(brc, rBuf[0], 8, {1, 8});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(arF, arF, brc, BT, BT, {1, 1, 0, 8, 8, 1});
                    AscendC::PipeBarrier<PIPE_V>();
                    VecCastF32ToBf16(dBf[0], arF, BT * BT);
                    Fence<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopy(MiniUP(0, mc), dBf[0], BT * BT);
                    Fence<AscendC::HardEvent::MTE3_V>();
                }
                NotifyCross<PIPE_MTE3>(FlagAivToAic(mc & 1U));
            }
            Fence<AscendC::HardEvent::MTE3_MTE2>();
            return;
        }

        // Interleaved Step 1+2 (Sprint V39A): Compute ONLY A_r(0) before WaitCross(MiniQK), then
        // emit MiniD(mc)+MiniWM(mc) -> NotifyCross IMMEDIATELY before A_r(mc+1)! Wakes Cube ~8 us earlier!
        auto dBf2   = UbSlice<Bf16>(UB_MAT64_BF3 + 1 * SLOT_BF16_BYTES);
        auto cqBf2  = UbSlice<Bf16>(UB_MAT64_BF3 + 2 * SLOT_BF16_BYTES);
        AscendC::LocalTensor<Bf16> arBf[2] = {
            UbSlice<Bf16>(UB_MAT64_BF3 + 3 * SLOT_BF16_BYTES),
            UbSlice<Bf16>(UB_MAT64_BF3 + 4 * SLOT_BF16_BYTES)
        };
        auto arBf2  = UbSlice<Bf16>(UB_MAT64_BF3 + 5 * SLOT_BF16_BYTES);
        auto gBuf2  = UbSlice<float>(UB_AUX_3);
        auto rBuf2  = UbSlice<float>(UB_AUX_3 + 256U);

        if (mLen > 0U) {
            SyncBeforeMte2();
            AscendC::DataCopy(arBf[0], WinA(subIdx_, cStart), BT * BT);
            AscendC::DataCopy(rBuf[0], WinMeta1FA(subIdx_, cStart)[MetaRow::R_DECAY * BT], BT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);
            if (pairCount == 3U && subIdx_ == 0U) {
                AscendC::DataCopy(arBf2, WinA(2U, cStart), BT * BT);
                AscendC::DataCopy(rBuf2, WinMeta1FA(2U, cStart)[MetaRow::R_DECAY * BT], BT);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
            }
            if (mLen > 1U) {
                AscendC::DataCopy(arBf[1], WinA(subIdx_, cStart + 1U), BT * BT);
                AscendC::DataCopy(rBuf[1], WinMeta1FA(subIdx_, cStart + 1U)[MetaRow::R_DECAY * BT], BT);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
            VecCastBf16ToF32(arF, arBf[0], BT * BT);
            AscendC::Brcb(brc[512], rBuf[0], 8, {1, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(arF, arF, brc[512], BT, BT, {1, 1, 0, 8, 8, 1});
            AscendC::PipeBarrier<PIPE_V>();
            VecCastF32ToBf16(arBf[0], arF, BT * BT);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(4);
            AscendC::DataCopy(MiniUP(subIdx_, 0U), arBf[0], BT * BT);
            if (mLen > 2U) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(4);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(4);
            }
            if (pairCount == 3U && subIdx_ == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
                VecCastBf16ToF32(arF, arBf2, BT * BT);
                AscendC::Brcb(brc[512], rBuf2, 8, {1, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(arF, arF, brc[512], BT, BT, {1, 1, 0, 8, 8, 1});
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16(arBf2, arF, BT * BT);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(6);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(6);
                AscendC::DataCopy(MiniUP(2U, 0U), arBf2, BT * BT);
                if (mLen > 2U) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(6);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(6);
                }
            }
        }

        // SPRINT V54: Per-chunk MiniQK streaming — wake on chunk 0 IMMEDIATELY (~1.8 us earlier per mini-window)!
        if (mLen > 0U) {
            WaitCross(FlagAicToAiv(0U));
            AscendC::DataCopy(cqBf[0], MiniQK(0U), BT * BT);
            AscendC::DataCopy(gBuf[0], WinMeta1FA(subIdx_, cStart)[MetaRow::G_CUMSUM * BT], BT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        }
        for (uint32_t mc = 0; mc < mLen; ++mc) {
            const uint32_t c = cStart + mc;
            const uint32_t s = mc & 1U;
            const uint32_t ns = s ^ 1U;
            const bool doThird = (pairCount == 3U && ((mc & 1U) == subIdx_));
            const bool doThirdNext = (pairCount == 3U && (mc + 1U < mLen) && (((mc + 1U) & 1U) == subIdx_));
            if (mc + 1U < mLen) {
                if (mc >= 1U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ns);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ns);
                }
                WaitCross(FlagAicToAiv(ns));
                AscendC::DataCopy(cqBf[ns], MiniQK(mc + 1U), BT * BT);
                AscendC::DataCopy(gBuf[ns], WinMeta1FA(subIdx_, c + 1U)[MetaRow::G_CUMSUM * BT], BT);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ns);
            }
            if (doThird) {
                if (mc >= 2U) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
                AscendC::DataCopy(gBuf2, WinMeta1FA(2U, c)[MetaRow::G_CUMSUM * BT], BT);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
            }
            const uint64_t chunkTok = (cBegin + c) * BT;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            const uint32_t h = subIdx_;

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(s);
            VecCastBf16ToF32(cqBuf[s], cqBf[s], BT * BT);
            BuildCausalDecay64(decF, gBuf[s], mLE64, validTokens);
            VecCastF32ToBf16(dBf[s], decF, BT * BT);
            VecMulsF32(cqBuf[s], cqBuf[s], scale_, BT * BT);
            AscendC::PipeBarrier<PIPE_V>();
            VecMulF32(decF, cqBuf[s], decF, BT * BT);
            AscendC::PipeBarrier<PIPE_V>();
            VecCastF32ToBf16(cqBf[s], decF, BT * BT);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(s);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(s);
            AscendC::DataCopy(MiniD(h, mc),  dBf[s],  BT * BT);
            AscendC::DataCopy(MiniWM(h, mc), cqBf[s], BT * BT);

            if (doThird) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
                if (mc >= 2U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
                BuildCausalDecay64(decF, gBuf2, mLE64, validTokens);
                if (mc + 2U < mLen) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
                VecCastF32ToBf16(dBf2, decF, BT * BT);
                AscendC::PipeBarrier<PIPE_V>();
                VecMulF32(decF, cqBuf[s], decF, BT * BT);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16(cqBf2, decF, BT * BT);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
                AscendC::DataCopy(MiniD(2U, mc),  dBf2,  BT * BT);
                AscendC::DataCopy(MiniWM(2U, mc), cqBf2, BT * BT);
                if (mc + 2U < mLen) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
            }
            NotifyCross<PIPE_MTE3>(FlagAivToAic(mc & 1U));
            if (mc + 2U < mLen) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(s);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(s);
            }

            // Compute A_r(mc + 1) overlapped with Cube Cq@A + M_c for chunk mc!
            if (mc + 1U < mLen) {
                if (mc + 2U < mLen) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(4U + s);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(4U + s);
                    AscendC::DataCopy(arBf[s], WinA(subIdx_, c + 2U), BT * BT);
                    AscendC::DataCopy(rBuf[s], WinMeta1FA(subIdx_, c + 2U)[MetaRow::R_DECAY * BT], BT);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4U + s);
                }
                if (doThirdNext) {
                    if (mc + 1U >= 2U) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(6);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(6);
                    }
                    AscendC::DataCopy(arBf2, WinA(2U, c + 1U), BT * BT);
                    AscendC::DataCopy(rBuf2, WinMeta1FA(2U, c + 1U)[MetaRow::R_DECAY * BT], BT);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4U + ns);
                VecCastBf16ToF32(arF, arBf[ns], BT * BT);
                AscendC::Brcb(brc[512], rBuf[ns], 8, {1, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(arF, arF, brc[512], BT, BT, {1, 1, 0, 8, 8, 1});
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16(arBf[ns], arF, BT * BT);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(4U + ns);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(4U + ns);
                AscendC::DataCopy(MiniUP(subIdx_, mc + 1U), arBf[ns], BT * BT);
                if (mc + 3U < mLen) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(4U + ns);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(4U + ns);
                }
                if (doThirdNext) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
                    VecCastBf16ToF32(arF, arBf2, BT * BT);
                    AscendC::Brcb(brc[512], rBuf2, 8, {1, 8});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(arF, arF, brc[512], BT, BT, {1, 1, 0, 8, 8, 1});
                    AscendC::PipeBarrier<PIPE_V>();
                    VecCastF32ToBf16(arBf2, arF, BT * BT);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(6);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(6);
                    AscendC::DataCopy(MiniUP(2U, mc + 1U), arBf2, BT * BT);
                    if (mc + 3U < mLen) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(6);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(6);
                    }
                }
            }
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        if (pairCount != 2U) SyncAivSubBlocks();
    }

    // ---- PASS 3 (<= 8 chunks mini-window): P-First + Overlapped Step 3A + Overlapped Step 3B! ----
    __aicore__ __attribute__((noinline)) void RunPass3(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, bool isLastMini, bool hasDht,
        bool loadMiniDh = false)
    {
        if (mLen == 0U) return;
        const uint32_t rowBegin = subIdx_ * HBT;
        constexpr uint32_t stElems = 64U * VD;
        const uint32_t stOff = subIdx_ * stElems;
        const uint32_t baseWork = (pairCount <= 2U) ? UB_ST_WORK : UB_ST_WORK3;

        // SPRINT V52/V73: Pipelined MiniDh load -> DH_BF16 cast -> NotifyCross(2+h for pairCount==2 -> ZERO P1B->P3 SyncAivSubBlocks!)
        if (!isLastMini || hasDht) {
            auto bBf0 = UbSlice<Bf16>(baseWork);
            auto bBf1 = UbSlice<Bf16>(baseWork + STATE_BF16_BYTES + 192);
            if (loadMiniDh) {
                SyncBeforeMte2();
                AscendC::DataCopy(StateUb(0U), MiniDh(0U)[stOff], stElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0U);
            }
            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t p  = h & 1U;
                const uint32_t np = p ^ 1U;
                auto bBuf = (p == 0U) ? bBf0 : bBf1;
                if (loadMiniDh && (h + 1U < pairCount)) {
                    AscendC::DataCopy(StateUb(h + 1U), MiniDh(h + 1U)[stOff], stElems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(np);
                }
                if (loadMiniDh) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
                if (h >= 2U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                VecCastF32ToBf16(bBuf, StateUb(h), stElems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::DataCopy(Slot2Bf16(h, Slot2Off64::DH_BF16)[stOff], bBuf, stElems);
                NotifyCross<PIPE_MTE3>(FlagAivToAic((pairCount == 2U) ? (2U + h) : h));
                if (h + 2U < pairCount) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
            }
            Fence<AscendC::HardEvent::MTE3_V>();
            Fence<AscendC::HardEvent::MTE3_MTE2>();
        } else if (loadMiniDh) {
            LoadPairMiniDh(pairCount);
        }

        for (int32_t mci = static_cast<int32_t>(mLen) - 1; mci >= 0; --mci) {
            const uint32_t mc = static_cast<uint32_t>(mci);
            const uint32_t c  = cStart + mc;
            const uint32_t metaC = cacheWinA4K_ ? mc : c;
            const bool hasDhIn = (mc + 1U < mLen) || !isLastMini || hasDht;
            const uint64_t chunkTok = (cBegin + c) * BT;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            const uint32_t validRows =
                (validTokens > rowBegin)
                    ? ((validTokens - rowBegin) < HBT ? (validTokens - rowBegin) : HBT)
                    : 0U;

            // Step 3A: dO_sg computed BEFORE WaitCross(h), then dv/dbw/P_bg overlapped with Cube Stage 2!
            // When pairCount<=2, place vBf/pBf/doBf in +66304..108224 (100% disjoint from Step 3B sFUb/sBf0/sBf1!),
            // so HBM dv writes drain asynchronously behind Step 3B with ZERO Fence<MTE3_V> stall!
            auto pF    = UbSlice<float>(baseWork);
            auto vF    = UbSlice<float>(baseWork + SLOT_F32_BYTES);
            const uint32_t bf3 = (pairCount <= 2U) ? (baseWork + 66304U) : (baseWork + 2U * SLOT_F32_BYTES);
            AscendC::LocalTensor<Bf16> pBf[2]  = {UbSlice<Bf16>(bf3), UbSlice<Bf16>(bf3 + SLOT_BF16_BYTES)};
            AscendC::LocalTensor<Bf16> vBf[2]  = {UbSlice<Bf16>(bf3 + 2U * SLOT_BF16_BYTES), UbSlice<Bf16>(bf3 + 3U * SLOT_BF16_BYTES)};
            auto doBf  = UbSlice<Bf16>(bf3 + 4U * SLOT_BF16_BYTES);
            auto gmArr = UbSlice<float>(UB_AUX_0);
            auto bArr  = UbSlice<float>(UB_AUX_1);
            auto dbwBase = UbSlice<float>(UB_AUX_2);
            auto negBg = UbSlice<float>(UB_AUX_4);
            auto sgSc  = UbSlice<float>(UB_AUX_5);
            auto brc   = UbSlice<float>(UB_BRCB);
            const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);

            if (validRows == 0U) {
                VecDupF32(dbwBase, 0.0f, HBT);
                VecDupBf16(doBf, Bf16(0), HBT * VD);
                Fence<AscendC::HardEvent::V_MTE3>();
                for (uint32_t h = 0; h < pairCount; ++h) {
                    WaitCross(FlagAicToAiv(h));
                    AscendC::DataCopy(WinMeta(h, metaC)[MetaRow::DB_WRITE * BT + rowBegin], dbwBase, HBT);
                    AscendC::DataCopy(Slot2Bf16(h, Slot2Off64::TMP_64V)[rowBegin * VD], doBf, HBT * VD);
                    AscendC::DataCopy(MiniM(h, mc)[rowBegin * VD], doBf, HBT * VD);
                    NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
                }
                Fence<AscendC::HardEvent::MTE3_V>();
            } else {
                if (validRows < HBT) {
                    VecDupF32(dbwBase, 0.0f, 2U * HBT);
                    VecDupBf16(doBf, Bf16(0), HBT * VD);
                    VecDupBf16(vBf[0], Bf16(0), HBT * VD);
                    VecDupBf16(vBf[1], Bf16(0), HBT * VD);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                const uint64_t hv0 = hk * t_->groupSize + pairBegin;
                SyncBeforeMte2();
                for (uint32_t h = 0; h < pairCount; ++h) {
                    AscendC::DataCopy(gmArr[h * HBT], WinMeta1FA(h, c)[MetaRow::GAMMA * BT + rowBegin], HBT);
                    AscendC::DataCopy(bArr[h * HBT],  WinMeta1FA(h, c)[MetaRow::BETA_EFF * BT + rowBegin], HBT);
                }
                IssueStridedBf16Rows(vBf[0], vRaw_, false, t_->vOffset, t_->vBatchStride,
                                     t_->vTokenStride, t_->vHeadStride,
                                     seq.batch, seq.seqStart + chunkTok + rowBegin, hv0, validRows);
                IssueContigFeatRows(doBf, dORaw_, false, seq, chunkTok + rowBegin, hv0, t_->hv, validRows);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

                const uint8_t rowReps = static_cast<uint8_t>(validRows << 1);
                for (uint32_t h = 0; h < pairCount; ++h) {
                    const uint32_t s = h & 1U;
                    const uint32_t ns = s ^ 1U;
                    const uint64_t hv = hk * t_->groupSize + pairBegin + h;
                    auto dbwUb = dbwBase[s * HBT];

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(s);
                    VecCastBf16ToF32R(vF, doBf, rowReps);
                    VecMulF32(negBg, bArr[h * HBT], gmArr[h * HBT], HBT);
                    VecMulsF32(sgSc, gmArr[h * HBT], scale_, HBT);
                    AscendC::PipeBarrier<PIPE_V>();
                    VecMulsF32(negBg, negBg, -1.0f, HBT);
                    AscendC::Brcb(brc[512], sgSc, brcReps, {1, 8});
                    AscendC::PipeBarrier<PIPE_V>();
                    RowScaleFromBrc128(vF, vF, brc[512], validRows);
                    AscendC::Brcb(brc[256], negBg, brcReps, {1, 8});
                    AscendC::Brcb(brc[0],   bArr[h * HBT], brcReps, {1, 8});
                    AscendC::PipeBarrier<PIPE_V>();
                    VecCastF32ToBf16R(doBf, vF, rowReps);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);

                    WaitCross(FlagAicToAiv(h));
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
                    AscendC::DataCopy(MiniM(h, mc)[rowBegin * VD], doBf, HBT * VD);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2);
                    AscendC::DataCopy(pBf[s], MiniUP(h, mc)[rowBegin * VD], HBT * VD);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
                    VecCastBf16ToF32R(pF, pBf[s], rowReps);
                    VecCastBf16ToF32R(vF, vBf[s], rowReps);
                    if (h + 1U < pairCount) {
                        const uint64_t hvN = hk * t_->groupSize + pairBegin + h + 1U;
                        if (h >= 1U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ns);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2);
                        IssueStridedBf16Rows(vBf[ns], vRaw_, false, t_->vOffset, t_->vBatchStride,
                                             t_->vTokenStride, t_->vHeadStride,
                                             seq.batch, seq.seqStart + chunkTok + rowBegin, hvN, validRows);
                        IssueContigFeatRows(doBf, dORaw_, false, seq, chunkTok + rowBegin, hvN, t_->hv, validRows);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ns);
                    }
                    AscendC::PipeBarrier<PIPE_V>();

                    if (pairCount <= 2U) {
                        auto pbgF = UbSlice<float>(baseWork + 2U * SLOT_F32_BYTES);
                        RowScaleFromBrc128(pbgF, pF, brc[256], validRows); // pbgF = P_bg
                        VecMulF32R(vF, vF, pF, rowReps);                   // vF = v * P
                        AscendC::PipeBarrier<PIPE_V>();
                        VecCastF32ToBf16R(vBf[s], pbgF, rowReps);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(s);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(s);
                        AscendC::DataCopy(Slot2Bf16(h, Slot2Off64::TMP_64V)[rowBegin * VD], vBf[s], HBT * VD);
                        NotifyCross<PIPE_MTE3>(FlagAivToAic(h));

                        // Compute & store dv + dbw hidden 100% behind Cube dH_delta(h)!
                        AscendC::Add(vF, vF, vF[64], 64, validRows, {1, 1, 1, 16, 16, 16});
                        RowScaleFromBrc128(pF, pF, brc[0], validRows);     // pF = dv
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::BlockReduceSum(brc[768], vF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
                        VecCastF32ToBf16R(pBf[s], pF, rowReps);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::BlockReduceSum(dbwUb, brc[768], static_cast<int32_t>((validRows + 7U) / 8U), 64, 1, 1, 8);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3U);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3U);
                        IssueStoreContigFeatRows(dvRaw_, pBf[s], seq, chunkTok + rowBegin, hv, t_->hv, validRows, disableL2Out_);
                        AscendC::DataCopy(WinMeta(h, metaC)[MetaRow::DB_WRITE * BT + rowBegin], dbwUb, HBT);
                        if (h + 1U == pairCount) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2);
                    } else {
                        VecMulF32R(vF, vF, pF, rowReps);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(vF, vF, vF[64], 64, validRows, {1, 1, 1, 16, 16, 16});
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::BlockReduceSum(brc[768], vF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (h >= 2U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(s);
                        RowScaleFromBrc128(vF, pF, brc[256], validRows); // vF = P_bg
                        AscendC::PipeBarrier<PIPE_V>();
                        VecCastF32ToBf16R(vBf[s], vF, rowReps);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(s);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(s);
                        AscendC::DataCopy(Slot2Bf16(h, Slot2Off64::TMP_64V)[rowBegin * VD], vBf[s], HBT * VD);
                        NotifyCross<PIPE_MTE3>(FlagAivToAic(h));

                        RowScaleFromBrc128(pF, pF, brc[0], validRows); // pF = dv
                        AscendC::BlockReduceSum(dbwUb, brc[768], static_cast<int32_t>((validRows + 7U) / 8U), 64, 1, 1, 8);
                        AscendC::PipeBarrier<PIPE_V>();
                        VecCastF32ToBf16R(pBf[s], pF, rowReps);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3U);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3U);
                        IssueStoreContigFeatRows(dvRaw_, pBf[s], seq, chunkTok + rowBegin, hv, t_->hv, validRows, disableL2Out_);
                        AscendC::DataCopy(WinMeta(h, metaC)[MetaRow::DB_WRITE * BT + rowBegin], dbwUb, HBT);
                        if (h + 1U == pairCount) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2);
                        if (h + 2U < pairCount) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(s);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(s);
                        }
                    }
                }
                if (pairCount > 2U) {
                    Fence<AscendC::HardEvent::MTE3_V>();
                    Fence<AscendC::HardEvent::MTE3_MTE2>();
                }
            }

            // Step 3B: Per-head fused S*dH(h) -> WaitCross(dH_delta(h)) -> dH(h) -> DH_BF16(h) -> NotifyCross(h)!
            // SPRINT V73: Per-head 256B anti-phase sFUb (h=0: 256 mod 512 vs StateUb(0)=0; h=1: 320 mod 512 vs StateUb(1)=64)!
            auto sBf0   = UbSlice<Bf16>(baseWork + STATE_F32_BYTES + 384);
            auto sBf1   = UbSlice<Bf16>(baseWork + STATE_F32_BYTES + STATE_BF16_BYTES + 576);
            auto redTmp = UbSlice<float>(UB_BRCB);

            if (hasDhIn) {
                if (pairCount <= 2U) {
                    Fence<AscendC::HardEvent::V_MTE2>();
                } else {
                    SyncBeforeMte2();
                }
                AscendC::DataCopy(sBf0, WinS(0, c + 1U)[stOff], stElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            }

            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t p  = h & 1U;
                const uint32_t np = p ^ 1U;
                auto sBf  = (p == 0U) ? sBf0 : sBf1;
                auto sBfN = (np == 0U) ? sBf0 : sBf1;
                auto sFUb = UbSlice<float>(baseWork + 192U + ((pairCount <= 2U && h == 1U) ? 64U : 0U));
                auto dhUb = StateUb(h);
                auto sdH  = UbSlice<float>(UB_AUX_SCAT + h * 32U);

                if (hasDhIn) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
                    VecCastBf16ToF32(sFUb, sBf, stElems);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2U);
                    AscendC::PipeBarrier<PIPE_V>();
                    VecMulF32(sFUb, sFUb, dhUb, stElems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceSum(redTmp, sFUb, 128, 64, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceSum(sFUb, redTmp, 16, 64, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceSum(redTmp, sFUb, 2, 64, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(sdH, redTmp, 16, 1, 1, 1, 1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2U);
                } else {
                    VecDupF32(sdH, 0.0f, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (h >= 2U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                }

                WaitCross(FlagAicToAiv(h));
                AscendC::DataCopy(sBf, Slot2Bf16(h, Slot2Off64::DH_DELTA)[stOff], stElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2U);
                // Prefetch WinS(h+1, c+1) into sBfN overlapped with dhUb*=lam & dH(h) update!
                if (hasDhIn && (h + 1U < pairCount)) {
                    if (h >= 1U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(np);
                    AscendC::DataCopy(sBfN, WinS(h + 1U, c + 1U)[stOff], stElems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(np);
                }
                if (hasDhIn) {
                    // Overlap 128-rep dhUb *= lam 100% with 16 KiB DH_DELTA MTE2 load!
                    VecMulsF32(dhUb, dhUb, GetLam(h, c), stElems);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2U);
                if (hasDhIn) {
                    VecCastBf16ToF32(sFUb, sBf, stElems);
                    AscendC::PipeBarrier<PIPE_V>();
                    VecAddF32(dhUb, dhUb, sFUb, stElems);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    VecCastBf16ToF32(dhUb, sBf, stElems);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if (mc > 0U) VecCastF32ToBf16(sBf, dhUb, stElems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::DataCopy(MiniSD(h, mc)[WinSdOff::STATE_DOT_0 + subIdx_ * 16U], sdH, 8);
                if (mc > 0U) {
                    AscendC::DataCopy(Slot2Bf16(h, Slot2Off64::DH_BF16)[stOff], sBf, stElems);
                    NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
                }
                if (h + 2U < pairCount) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                }
            }
            Fence<AscendC::HardEvent::MTE3_V>();
            Fence<AscendC::HardEvent::MTE3_MTE2>();

            // Hidden inside Cube Stage 3 Loop 2 (PS + dOS) + next chunk Stage 1 (P_0):
            // Precompute Gamma_q & Gamma_kb IN-PLACE into WinPRDOR(h, c) + dotB -> P4DotBMini!
            Prep4BInPlace(c, mc, pairCount, baseWork);
        }
    }

    // ---- Hoisted Row-Split Prep4B (50/50 balanced for pairCount=1,2,3; fits inside UB_ST_WORK3!) ----
    __aicore__ __attribute__((noinline)) void Prep4BInPlace(
        uint32_t c, uint32_t mc, uint32_t pairCount, uint32_t baseWork)
    {
        const uint32_t rowBegin = subIdx_ * HBT;
        constexpr uint32_t HALF_MAT = HBT * BT; // 32 * 64 = 2048 elems
        constexpr uint32_t HALF_F32_STRIDE = HALF_MAT * 4U + 192U; // 8384 B
        constexpr uint32_t HALF_BF_STRIDE  = HALF_MAT * 2U + 192U; // 4288 B

        auto kkF     = UbSlice<float>(baseWork + 0U * HALF_F32_STRIDE);
        auto negMslF = UbSlice<float>(baseWork + 1U * HALF_F32_STRIDE);
        auto dF      = UbSlice<float>(baseWork + 2U * HALF_F32_STRIDE);
        auto dorF    = UbSlice<float>(baseWork + 3U * HALF_F32_STRIDE);
        auto prF     = UbSlice<float>(baseWork + 4U * HALF_F32_STRIDE);
        auto gkbF    = UbSlice<float>(baseWork + 5U * HALF_F32_STRIDE);

        const uint32_t bfBase = baseWork + 6U * HALF_F32_STRIDE;
        AscendC::LocalTensor<Bf16> prBf[2]  = {UbSlice<Bf16>(bfBase + 0U * HALF_BF_STRIDE), UbSlice<Bf16>(bfBase + 3U * HALF_BF_STRIDE)};
        AscendC::LocalTensor<Bf16> dorBf[2] = {UbSlice<Bf16>(bfBase + 1U * HALF_BF_STRIDE), UbSlice<Bf16>(bfBase + 4U * HALF_BF_STRIDE)};
        AscendC::LocalTensor<Bf16> dBf[2]   = {UbSlice<Bf16>(bfBase + 2U * HALF_BF_STRIDE), UbSlice<Bf16>(bfBase + 5U * HALF_BF_STRIDE)};

        AscendC::LocalTensor<float> bVec[2]   = {UbSlice<float>(UB_AUX_0), UbSlice<float>(UB_AUX_0)[64]};
        AscendC::LocalTensor<float> dotBUb[2] = {UbSlice<float>(UB_AUX_1), UbSlice<float>(UB_AUX_1)[64]};
        auto brc = UbSlice<float>(UB_BRCB);

        // Single-batch MTE2: load KK + negMsl (into prBf[1]/dorBf[1]) TOGETHER with h=0 PR/dOR/D/beta!
        SyncBeforeMte2();
        AscendC::DataCopy(prBf[1],  MiniKK(0U, mc)[rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(dorBf[1], ConstBf16(Slot2Off64::CONST_NEG_MSL64_BF16)[rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(prBf[0],  WinPRDOR(0U, c)[rowBegin * BT],           HALF_MAT);
        AscendC::DataCopy(dorBf[0], WinPRDOR(0U, c)[BT * BT + rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(dBf[0],   MiniD(0U, mc)[rowBegin * BT],             HALF_MAT);
        AscendC::DataCopy(bVec[0],  WinMeta1FA(0U, c)[MetaRow::BETA_EFF * BT + rowBegin], HBT);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

        for (uint32_t h = 0; h < pairCount; ++h) {
            const uint32_t p  = h & 1U;
            const uint32_t np = p ^ 1U;
            if (h == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                VecCastBf16ToF32(kkF,     prBf[1],  HALF_MAT);
                VecCastBf16ToF32(negMslF, dorBf[1], HALF_MAT);
                if (pairCount > 1U) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1U);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1U);
                    AscendC::DataCopy(prBf[1],  WinPRDOR(1U, c)[rowBegin * BT],           HALF_MAT);
                    AscendC::DataCopy(dorBf[1], WinPRDOR(1U, c)[BT * BT + rowBegin * BT], HALF_MAT);
                    AscendC::DataCopy(dBf[1],   MiniD(1U, mc)[rowBegin * BT],             HALF_MAT);
                    AscendC::DataCopy(bVec[1],  WinMeta1FA(1U, c)[MetaRow::BETA_EFF * BT + rowBegin], HBT);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1U);
                }
            } else {
                if (h + 1U < pairCount) {
                    if (h >= 1U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(np);
                    AscendC::DataCopy(prBf[np],  WinPRDOR(h + 1U, c)[rowBegin * BT],           HALF_MAT);
                    AscendC::DataCopy(dorBf[np], WinPRDOR(h + 1U, c)[BT * BT + rowBegin * BT], HALF_MAT);
                    AscendC::DataCopy(dBf[np],   MiniD(h + 1U, mc)[rowBegin * BT],             HALF_MAT);
                    AscendC::DataCopy(bVec[np],  WinMeta1FA(h + 1U, c)[MetaRow::BETA_EFF * BT + rowBegin], HBT);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(np);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
            }
            VecCastBf16ToF32(dF,   dBf[p],   HALF_MAT);
            VecCastBf16ToF32(dorF, dorBf[p], HALF_MAT);
            VecCastBf16ToF32(prF,  prBf[p],  HALF_MAT);
            AscendC::Brcb(brc, bVec[p], 4, {1, 8});
            AscendC::PipeBarrier<PIPE_V>();

            VecMulF32(dorF, dF, dorF,    HALF_MAT);
            VecMulF32(dF,   dF, negMslF, HALF_MAT);
            AscendC::PipeBarrier<PIPE_V>();

            VecMulsF32(dorF, dorF, scale_, HALF_MAT); // Gamma_q
            VecMulF32(dF,    dF,   prF,    HALF_MAT); // Gamma_k
            AscendC::PipeBarrier<PIPE_V>();

            if (h >= 2U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
            VecCastF32ToBf16(prBf[p], dorF, HALF_MAT);
            VecMulF32(prF, dF, kkF, HALF_MAT);
            AscendC::Mul(gkbF, dF, brc, BT, HBT, {1, 1, 0, 8, 8, 1});
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::BlockReduceSum(brc[256], prF, 32, 64, 1, 1, 8);
            VecCastF32ToBf16(dorBf[p], gkbF, HALF_MAT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum(dotBUb[p], brc[256], 4, 64, 1, 1, 8);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
            AscendC::DataCopy(WinPRDOR(h, c)[rowBegin * BT],           prBf[p],   HALF_MAT);
            AscendC::DataCopy(WinPRDOR(h, c)[BT * BT + rowBegin * BT], dorBf[p],  HALF_MAT);
            AscendC::DataCopy(P4DotBMini(h, mc)[rowBegin],             dotBUb[p], HBT);
            if (h + 2U < pairCount) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
            }
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ __attribute__((noinline)) void StoreDbetaGeneral(
        const SeqMeta &seq, uint64_t chunkTok, uint32_t rowBegin, uint64_t hv,
        uint32_t h, uint32_t mc, uint32_t validRows, const AscendC::LocalTensor<float> &glOut)
    {
        auto dbetaV = P4SlotF32(6);
        PrepScalarStore<BetaT>(dbetaV, validRows);
        if (validRows < HBT) {
            Fence<AscendC::HardEvent::V_S>();
            for (uint32_t r = validRows; r < HBT; ++r) glOut.SetValue(r, 0.0f);
            Fence<AscendC::HardEvent::S_V>();
        }
        Fence<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(MiniSD(h, mc)[WinSdOff::GLOCAL_0 + rowBegin], glOut, HBT);
        IssueScalarStore<BetaT>(dbetaRaw_, dbetaV, seq, chunkTok + rowBegin, hv, validRows);
        Fence<AscendC::HardEvent::MTE3_V>();
    }

    __aicore__ __attribute__((noinline)) void Run4EndPair(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, uint32_t mc, uint32_t s,
        bool isLastMini, bool hasDht, bool &prevStorePending, bool preloadMini = false)
    {
        const uint32_t c = cStart + mc;
        const uint64_t G = t_->groupSize;
        const uint64_t chunkTok = (cBegin + c) * BT;
        const uint32_t validTokens =
            (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
        const uint32_t rowBegin = subIdx_ * HBT;
        const uint32_t validRows =
            (validTokens > rowBegin)
                ? ((validTokens - rowBegin) < HBT ? (validTokens - rowBegin) : HBT)
                : 0U;
        const bool hasDhIn = (mc + 1U < mLen) || !isLastMini || hasDht;

        if (validRows == 0) {
            WaitCross(FlagAicToAiv(s));
            if (pairCount == 2U) WaitCross(FlagAicToAiv(2U + s));
            auto glocalUb = UbSlice<float>(UB_AUX_2);
            VecDupF32(glocalUb, 0.0f, HBT);
            Fence<AscendC::HardEvent::V_MTE3>();
            for (uint32_t h = 0; h < pairCount; ++h) {
                AscendC::DataCopy(MiniSD(h, mc)[WinSdOff::GLOCAL_0 + rowBegin], glocalUb, HBT);
            }
            Fence<AscendC::HardEvent::MTE3_V>();
            return;
        }

        const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);
        const uint8_t rowReps = static_cast<uint8_t>(validRows << 1);
        const bool isFirstPair = (pairBegin == 0ULL);
        const bool isLastPair  = (pairBegin + pairCount >= G);

        auto qF      = P4SlotF32(0);
        auto kF      = P4SlotF32(1);
        auto dqAcc   = P4SlotF32(2);
        auto dkAcc   = P4SlotF32(3);
        auto curAcc  = P4SlotF32(4);
        auto curF    = P4SlotF32(5);
        auto prodTmp = P4SlotF32(6);
        auto qBf     = UbSlice<Bf16>(UB_P4_F32_BASE + 2 * SLOT_F32_BYTES);
        auto kBf     = UbSlice<Bf16>(UB_P4_F32_BASE + 2 * SLOT_F32_BYTES + 8192);
        auto psBf    = P4SlotBf16(0);
        auto rdhBf   = P4SlotBf16(2);
        auto dosBf   = P4SlotBf16(3);
        auto bqkBf   = P4SlotBf16(4);
        auto aqBf    = P4SlotBf16(5);

        // Issue Q, K, Meta, dotB BEFORE WaitCross(s); wait Cube before reading MiniUP/MiniM on mc==0!
        Fence<AscendC::HardEvent::V_MTE2>();
        IssueStridedBf16Rows(qBf, qRaw_, disableL2Stream_, t_->qOffset, t_->qBatchStride, t_->qTokenStride,
                             t_->qHeadStride, seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows);
        IssueStridedBf16Rows(kBf, kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride, t_->kTokenStride,
                             t_->kHeadStride, seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

        const uint32_t metaC = cacheWinA4K_ ? mc : c;
        if (cacheWinA4K_) {
            auto m0 = UbSlice<float>(UB_META);
            AscendC::DataCopy(m0, WinMeta1FA(0, c), 4 * BT);
            AscendC::DataCopy(m0[MetaRow::DB_WRITE * BT + rowBegin], WinMeta(0, mc)[MetaRow::DB_WRITE * BT + rowBegin], HBT);
        } else {
            AscendC::DataCopy(UbSlice<float>(UB_META), WinMeta(0, metaC), 8 * BT);
        }
        AscendC::DataCopy(UbSlice<float>(UB_P4_BF_BASE + 1 * SLOT_BF16_BYTES + 2048), P4DotBMini(0, mc)[rowBegin], HBT);
        const bool doPreload = (mc > 0U) || preloadMini;
        if (doPreload) {
            AscendC::DataCopy(psBf,  MiniUP(0, mc)[rowBegin * KD], HBT * KD);
            AscendC::DataCopy(dosBf, MiniM(0, mc)[rowBegin * KD],  HBT * KD);
            if (hasDhIn) {
                AscendC::DataCopy(rdhBf, MiniWM(0, mc)[rowBegin * KD], HBT * KD);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        VecCastBf16ToF32R(qF, qBf, rowReps);
        VecCastBf16ToF32R(kF, kBf, rowReps);

        WaitCross(FlagAicToAiv(s));
        if (!doPreload) {
            AscendC::DataCopy(psBf,  MiniUP(0, mc)[rowBegin * KD], HBT * KD);
            AscendC::DataCopy(dosBf, MiniM(0, mc)[rowBegin * KD],  HBT * KD);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
            if (hasDhIn) {
                AscendC::DataCopy(rdhBf, MiniWM(0, mc)[rowBegin * KD], HBT * KD);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
            }
        }
        AscendC::DataCopy(aqBf,  P4DirectBf16(s, 0, Slot2Off64::P4_D_AQ)[rowBegin * KD], HBT * KD);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
        AscendC::DataCopy(bqkBf, P4DirectBf16(s, 0, Slot2Off64::P4_D_BQK)[rowBegin * KD], HBT * KD);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);

        for (uint32_t h = 0; h < pairCount; ++h) {
            const uint64_t hv = hk * G + pairBegin + h;
            const uint32_t mb = h & 1U;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
            if (h == 0U || pairCount == 2U) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
            if (h == 1U && prevStorePending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3U);
                prevStorePending = false;
            }

            auto metaCur = (mb == 0U) ? UbSlice<float>(UB_META) : UbSlice<float>(UB_P4_BF_BASE + 1 * SLOT_BF16_BYTES);
            auto dotB    = UbSlice<float>(UB_P4_BF_BASE + 1 * SLOT_BF16_BYTES + 2048 + mb * 1024U);
            auto gmHalf  = metaCur[MetaRow::GAMMA * BT + rowBegin];
            auto bHalf   = metaCur[MetaRow::BETA_EFF * BT + rowBegin];
            auto rHalf   = metaCur[MetaRow::R_DECAY * BT + rowBegin];
            auto dbwUb   = metaCur[MetaRow::DB_WRITE * BT + rowBegin];
            auto dbActH  = metaCur[MetaRow::DB_ACT * BT + rowBegin];
            auto dotA    = UbSlice<float>(UB_AUX_0);
            auto dotD    = UbSlice<float>(UB_AUX_1);
            auto dotC    = UbSlice<float>(UB_AUX_2);
            auto negBg   = UbSlice<float>(UB_AUX_5);
            auto brc     = UbSlice<float>(UB_BRCB);

            auto dqTgt = (h == 0U) ? dqAcc : curAcc;

            VecMulF32(negBg, bHalf, gmHalf, HBT);
            if (hasDhIn) AscendC::Brcb(brc[512], rHalf, brcReps, {1, 8});
            VecCastBf16ToF32R(dqTgt,   dosBf, rowReps);
            VecCastBf16ToF32R(prodTmp, aqBf,  rowReps);
            VecCastBf16ToF32R(curF,    psBf,  rowReps);
            if (h + 1U < pairCount) {
                const uint32_t nmb = mb ^ 1U;
                auto metaNxt = (nmb == 0U) ? UbSlice<float>(UB_META) : UbSlice<float>(UB_P4_BF_BASE + 1 * SLOT_BF16_BYTES);
                auto dotNxt  = UbSlice<float>(UB_P4_BF_BASE + 1 * SLOT_BF16_BYTES + 2048 + nmb * 1024U);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1U);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1U);
                if (cacheWinA4K_) {
                    AscendC::DataCopy(metaNxt, WinMeta1FA(h + 1U, c), 4 * BT);
                    AscendC::DataCopy(metaNxt[MetaRow::DB_WRITE * BT + rowBegin], WinMeta(h + 1U, mc)[MetaRow::DB_WRITE * BT + rowBegin], HBT);
                } else {
                    AscendC::DataCopy(metaNxt, WinMeta(h + 1U, metaC), 8 * BT);
                }
                AscendC::DataCopy(dotNxt,  P4DotBMini(h + 1U, mc)[rowBegin], HBT);
                AscendC::DataCopy(psBf,    MiniUP(h + 1U, mc)[rowBegin * KD], HBT * KD);
                AscendC::DataCopy(dosBf,   MiniM(h + 1U, mc)[rowBegin * KD],  HBT * KD);
                if (pairCount != 2U) {
                    AscendC::DataCopy(aqBf, P4DirectBf16(s, h + 1U, Slot2Off64::P4_D_AQ)[rowBegin * KD], HBT * KD);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1U);
            }
            AscendC::PipeBarrier<PIPE_V>();

            VecAddF32R(dqTgt, dqTgt, prodTmp, rowReps);
            VecMulsF32(negBg, negBg, -1.0f, HBT);
            AscendC::PipeBarrier<PIPE_V>();

            VecMulF32R(prodTmp, dqTgt, qF, rowReps);
            if (h > 0U) VecAddF32R(dqAcc, dqAcc, curAcc, rowReps);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Brcb(brc[256], negBg, brcReps, {1, 8});
            AscendC::Add(prodTmp, prodTmp, prodTmp[64], 64, validRows, {1, 1, 1, 16, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();

            auto dkTgt = (h == 0U) ? dkAcc : curAcc;
            RowScaleFromBrc128(dkTgt, curF, brc[256], validRows);
            AscendC::BlockReduceSum(brc[768], prodTmp, static_cast<int32_t>(validRows), 64, 1, 1, 16);
            VecMulF32R(curF, kF, curF, rowReps);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::BlockReduceSum(dotC, brc[768], static_cast<int32_t>((validRows + 7U) / 8U), 64, 1, 1, 8);
            AscendC::Add(curF, curF, curF[64], 64, validRows, {1, 1, 1, 16, 16, 16});
            if (hasDhIn) {
                if (h == 0U) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(5);
                else         AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
                VecCastBf16ToF32R(prodTmp, rdhBf, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleAddFromBrc128(dkTgt, prodTmp, brc[512], validRows);
                AscendC::BlockReduceSum(brc[768], curF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
                if (h == 0U) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastBf16ToF32R(prodTmp, bqkBf, rowReps);
                if (h + 1U < pairCount) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(4U);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(4U);
                    AscendC::DataCopy(rdhBf, MiniWM(h + 1U, mc)[rowBegin * KD], HBT * KD);
                    if (pairCount == 2U) {
                        WaitCross(FlagAicToAiv(2U + s));
                        AscendC::DataCopy(aqBf, P4DirectBf16(s, h + 1U, Slot2Off64::P4_D_AQ)[rowBegin * KD], HBT * KD);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6U);
                    }
                    AscendC::DataCopy(bqkBf, P4DirectBf16(s, h + 1U, Slot2Off64::P4_D_BQK)[rowBegin * KD], HBT * KD);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4U);
                } else if (!isFirstPair) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
                    IssueContigFeatRows(rdhBf, dqRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                    IssueContigFeatRows(dosBf, dkRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
                }
                AscendC::PipeBarrier<PIPE_V>();
                VecAddF32R(dkTgt, dkTgt, prodTmp, rowReps);
                AscendC::BlockReduceSum(dotA, brc[768], static_cast<int32_t>((validRows + 7U) / 8U), 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
                VecCastBf16ToF32R(prodTmp, bqkBf, rowReps);
                if (h + 1U < pairCount) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(4U);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(4U);
                    if (pairCount == 2U) {
                        WaitCross(FlagAicToAiv(2U + s));
                        AscendC::DataCopy(aqBf, P4DirectBf16(s, h + 1U, Slot2Off64::P4_D_AQ)[rowBegin * KD], HBT * KD);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6U);
                    }
                    AscendC::DataCopy(bqkBf, P4DirectBf16(s, h + 1U, Slot2Off64::P4_D_BQK)[rowBegin * KD], HBT * KD);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4U);
                } else if (!isFirstPair) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
                    IssueContigFeatRows(rdhBf, dqRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                    IssueContigFeatRows(dosBf, dkRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
                }
                AscendC::PipeBarrier<PIPE_V>();
                VecAddF32R(dkTgt, dkTgt, prodTmp, rowReps);
                AscendC::BlockReduceSum(brc[768], curF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum(dotA, brc[768], static_cast<int32_t>((validRows + 7U) / 8U), 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            }

            VecMulF32R(prodTmp, dkTgt, kF, rowReps);
            if (h > 0U) VecAddF32R(dkAcc, dkAcc, curAcc, rowReps);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(prodTmp, prodTmp, prodTmp[64], 64, validRows, {1, 1, 1, 16, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();
            FastRowSum64(dotD, prodTmp, brc[768], validRows, 16);
            AscendC::PipeBarrier<PIPE_V>();

            auto glOut = UbSlice<float>(UB_AUX_SCAT + 1024U + (mc & 1U) * 512U + h * 128U);
            auto tmp32 = prodTmp[64];
            auto bErase = prodTmp[128];
            auto dbetaV = prodTmp;
            const bool useBetaSig = (t_->flags & FLAG_USE_BETA_SIGMOID) != 0;
            VecMulF32(tmp32, gmHalf, dotA, HBT);
            VecSubF32(glOut, dotC, dotD, HBT);
            AscendC::PipeBarrier<PIPE_V>();
            VecSubF32(bErase, dotB, tmp32, HBT);
            VecMulsF32(prodTmp[192], bHalf, 2.0f, HBT);
            AscendC::PipeBarrier<PIPE_V>();
            VecAddF32(dbetaV, dbwUb, bErase, HBT);
            VecMulF32(tmp32, prodTmp[192], bErase, HBT);
            AscendC::PipeBarrier<PIPE_V>();
            if (useBetaSig) VecMulF32(dbetaV, dbetaV, dbActH, HBT);
            VecAddF32(glOut, glOut, tmp32, HBT);
            if (validRows < HBT) {
                AscendC::PipeBarrier<PIPE_V>();
                Fence<AscendC::HardEvent::V_S>();
                for (uint32_t r = validRows; r < HBT; ++r) glOut.SetValue(r, 0.0f);
                Fence<AscendC::HardEvent::S_V>();
            }

            const bool packMultiDb = std::is_same_v<BetaT, float> && (pairCount >= 2U) && (t_->layoutCode != LAYOUT_BNSD);
            if (packMultiDb) {
                if (h + 1U < pairCount) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::DataCopy(UbSlice<float>(UB_AUX_3)[h * 32U], dbetaV, HBT);
                } else {
                    auto scat0 = UbSlice<float>(UB_AUX_SCAT);
                    auto scat1 = prodTmp[256];
                    const uint8_t reps = static_cast<uint8_t>((validRows + 7U) / 8U);
                    uint64_t m1[2] = {0x0202020202020202ULL, 0ULL};
                    uint64_t m2[2] = {0x0404040404040404ULL, 0ULL};
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(scat0, UbSlice<float>(UB_AUX_3), reps, {1, 8});
                    if (pairCount == 2U) {
                        AscendC::Brcb(scat1, dbetaV, reps, {1, 8});
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(scat0, scat1, 0.0f, m1, reps, {1, 1, 8, 8});
                    } else {
                        auto scat2 = prodTmp[512];
                        AscendC::Brcb(scat1, UbSlice<float>(UB_AUX_3)[32], reps, {1, 8});
                        AscendC::Brcb(scat2, dbetaV, reps, {1, 8});
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(scat0, scat1, 0.0f, m1, reps, {1, 1, 8, 8});
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(scat0, scat2, 0.0f, m2, reps, {1, 1, 8, 8});
                    }
                }
            } else {
                AscendC::PipeBarrier<PIPE_V>();
                StoreDbetaGeneral(seq, chunkTok, rowBegin, hv, h, mc, validRows, glOut);
            }
        }

        if (prevStorePending) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3U);
            prevStorePending = false;
        }
        // SPRINT V61: Emit MiniSD + strided dbetaRaw_ MTE3 BEFORE dqBf/dkBf casts (100% overlapped with 128-rep casts!)
        const bool packMultiDbEnd = std::is_same_v<BetaT, float> && (pairCount >= 2U) && (t_->layoutCode != LAYOUT_BNSD);
        if (packMultiDbEnd) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3U);
            for (uint32_t h = 0; h < pairCount; ++h) {
                AscendC::DataCopy(MiniSD(h, mc)[WinSdOff::GLOCAL_0 + rowBegin], UbSlice<float>(UB_AUX_SCAT + 1024U + (mc & 1U) * 512U + h * 128U), HBT);
            }
            const uint64_t hv0 = hk * G + pairBegin;
            const uint64_t baseOff = (seq.batch * t_->seqLen + seq.seqStart + chunkTok + rowBegin) * t_->hv + hv0;
            AscendC::DataCopyExtParams cpM{
                static_cast<uint16_t>(validRows), static_cast<uint32_t>(pairCount * sizeof(float)),
                0, static_cast<uint32_t>((t_->hv - pairCount) * sizeof(float)), 0};
            AscendC::DataCopyPad(MakeGm(reinterpret_cast<__gm__ float *>(dbetaRaw_), false)[baseOff], UbSlice<float>(UB_AUX_SCAT), cpM);
        }
        auto dqBf = curAcc.template ReinterpretCast<Bf16>();
        auto dkBf = curAcc.template ReinterpretCast<Bf16>()[4096];

        if (!isFirstPair) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
            VecCastBf16ToF32R(prodTmp, rdhBf, rowReps);
            VecCastBf16ToF32R(curF,    dosBf, rowReps);
            AscendC::PipeBarrier<PIPE_V>();
            VecAddF32R(dqAcc, dqAcc, prodTmp, rowReps);
            VecAddF32R(dkAcc, dkAcc, curF,    rowReps);
            AscendC::PipeBarrier<PIPE_V>();
        }
        VecCastF32ToBf16R(dqBf, dqAcc, rowReps);
        VecCastF32ToBf16R(dkBf, dkAcc, rowReps);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3U);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3U);
        IssueStoreContigFeatRows(dqRaw_, dqBf, seq, chunkTok + rowBegin, hk, t_->hk, validRows, disableL2Out_ && isLastPair);
        IssueStoreContigFeatRows(dkRaw_, dkBf, seq, chunkTok + rowBegin, hk, t_->hk, validRows, disableL2Out_ && isLastPair);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3U);
        prevStorePending = true;
    }

    __aicore__ __attribute__((noinline)) void FinalizeWindowDgFast(
        const SeqMeta &seq, uint64_t hv0, uint32_t pairCount,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, bool isLastMini, bool hasDht,
        bool outDBias, float dBiasAcc[4], uint32_t mcOff = 0U, uint32_t subLenIn = 0U)
    {
        const uint32_t subLen = (subLenIn > 0U) ? subLenIn : (mLen - mcOff);
        auto scanOffs = UbSlice<uint32_t>(UB_MAT64_0);           // 384 u32 = 1536 B
        auto sbAll    = UbSlice<float>(UB_MAT64_0 + 2048U);      // up to 12 x 128 f32 = 6144 B
        auto stAll    = UbSlice<float>(UB_MAT64_0 + 8192U);      // up to 12 x 64 f32 = 3072 B
        auto scatOut  = UbSlice<float>(UB_MAT64_1);              // 4 x 2048 B = 8192 B (192 mod 512)
        auto tmp      = UbSlice<float>(UB_MAT64_2)[768];
        auto scat1    = UbSlice<float>(UB_MAT64_3);              // 4 x 2048 B = 8192 B (64 mod 512)
        auto scat2    = UbSlice<float>(UB_MAT64_3 + 8192U);      // 4 x 2048 B = 8192 B (64 mod 512)
        auto sdAll    = UbSlice<float>(UB_MAT64_4);              // up to 12 x 128 f32 = 6144 B

        // SPRINT V53/V61: Single-batch MiniSD load + multi-repeat 6-stage suffix scan + single-batch Brcb/Adds/MTE3!
        SyncBeforeMte2();
        AscendC::DataCopy(scanOffs, ConstU32(Slot2Off64::CONST_SUFFIX_OFFS), 384);
        uint32_t nSteps = 0U;
        for (uint32_t j = subIdx_; j < subLen; j += 2U, ++nSteps) {
            const uint32_t mc = mcOff + j;
            for (uint32_t h = 0; h < pairCount; ++h) {
                AscendC::DataCopy(sdAll[(nSteps * pairCount + h) * 128U], MiniSD(h, mc), 128);
            }
        }
        const uint32_t nVec = nSteps * pairCount;
        if (nVec > 0U) {
            VecDupF32(sbAll, 0.0f, nVec * 128U);
            Fence<AscendC::HardEvent::MTE2_S>();
            Fence<AscendC::HardEvent::MTE2_V>();
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Copy(sbAll, sdAll[WinSdOff::GLOCAL_0], 64, static_cast<uint8_t>(nVec), {1, 1, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t st = 0; st < 6U; ++st) {
                auto offSt = scanOffs[st * 64U];
                for (uint32_t v = 0; v < nVec; ++v) {
                    AscendC::Gather(stAll[v * 64U], sbAll[v * 128U], offSt, 0U, BT);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(sbAll, sbAll, stAll, 64, static_cast<uint8_t>(nVec), {1, 1, 1, 16, 16, 8});
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            Fence<AscendC::HardEvent::MTE2_V>();
        }

        float localDB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint64_t m1[2] = {0x0202020202020202ULL, 0ULL};
        uint64_t m2[2] = {0x0404040404040404ULL, 0ULL};
        uint32_t step = 0U;
        uint32_t vtArr[4] = {0U, 0U, 0U, 0U};
        uint64_t baseArr[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        bool anyAdded = false;
        for (uint32_t j = subIdx_; j < subLen; j += 2U, ++step) {
            const uint32_t mc = mcOff + j;
            const uint32_t c = cStart + mc;
            const uint64_t chunkTok = (cBegin + c) * BT;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            vtArr[step] = validTokens;
            baseArr[step] = (seq.batch * t_->seqLen + seq.seqStart + chunkTok) * t_->hv + hv0;
            if (validTokens == 0) continue;
            const bool hasDhIn = (mc + 1U < mLen) || !isLastMini || hasDht;
            if (hasDhIn) {
                anyAdded = true;
                auto dgOut0 = sbAll[(step * pairCount + 0U) * 128U];
                auto dgOut1 = sbAll[(step * pairCount + 1U) * 128U];
                auto sdBuf0 = sdAll[(step * pairCount + 0U) * 128U];
                auto sdBuf1 = sdAll[(step * pairCount + 1U) * 128U];
                const float ep0 = sdBuf0.GetValue(WinSdOff::STATE_DOT_0) + sdBuf0.GetValue(WinSdOff::STATE_DOT_1);
                const float ep1 = sdBuf1.GetValue(WinSdOff::STATE_DOT_0) + sdBuf1.GetValue(WinSdOff::STATE_DOT_1);
                VecAddsF32(dgOut0, dgOut0, ep0, BT);
                VecAddsF32(dgOut1, dgOut1, ep1, BT);
                if (pairCount >= 3U) {
                    auto dgOut2 = sbAll[(step * pairCount + 2U) * 128U];
                    auto sdBuf2 = sdAll[(step * pairCount + 2U) * 128U];
                    const float ep2 = sdBuf2.GetValue(WinSdOff::STATE_DOT_0) + sdBuf2.GetValue(WinSdOff::STATE_DOT_1);
                    VecAddsF32(dgOut2, dgOut2, ep2, BT);
                }
            }
        }
        if (anyAdded) AscendC::PipeBarrier<PIPE_V>();
        if (outDBias) {
            for (uint32_t stp = 0; stp < nSteps; ++stp) {
                if (vtArr[stp] == 0U) continue;
                for (uint32_t h = 0; h < pairCount; ++h) {
                    auto dgOutUb = sbAll[(stp * pairCount + h) * 128U];
                    AscendC::WholeReduceSum(tmp, dgOutUb, vtArr[stp], 1, 1, 1, 1);
                    Fence<AscendC::HardEvent::V_S>();
                    localDB[h] += tmp.GetValue(0);
                }
            }
        }
        for (uint32_t stp = 0; stp < nSteps; ++stp) {
            if (vtArr[stp] == 0U) continue;
            const uint8_t reps = static_cast<uint8_t>((vtArr[stp] + 7U) / 8U);
            AscendC::Brcb(scatOut[stp * 512U], sbAll[(stp * pairCount + 0U) * 128U], reps, {1, 8});
            AscendC::Brcb(scat1[stp * 512U],   sbAll[(stp * pairCount + 1U) * 128U], reps, {1, 8});
            if (pairCount >= 3U) AscendC::Brcb(scat2[stp * 512U], sbAll[(stp * pairCount + 2U) * 128U], reps, {1, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t stp = 0; stp < nSteps; ++stp) {
            if (vtArr[stp] == 0U) continue;
            const uint8_t reps = static_cast<uint8_t>((vtArr[stp] + 7U) / 8U);
            AscendC::Adds(scatOut[stp * 512U], scat1[stp * 512U], 0.0f, m1, reps, {1, 1, 8, 8});
        }
        if (pairCount >= 3U) {
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t stp = 0; stp < nSteps; ++stp) {
                if (vtArr[stp] == 0U) continue;
                const uint8_t reps = static_cast<uint8_t>((vtArr[stp] + 7U) / 8U);
                AscendC::Adds(scatOut[stp * 512U], scat2[stp * 512U], 0.0f, m2, reps, {1, 1, 8, 8});
            }
        }
        Fence<AscendC::HardEvent::V_MTE3>();
        for (uint32_t stp = 0; stp < nSteps; ++stp) {
            if (vtArr[stp] == 0U) continue;
            AscendC::DataCopyExtParams cpM{
                static_cast<uint16_t>(vtArr[stp]), static_cast<uint32_t>(pairCount * sizeof(float)),
                0, static_cast<uint32_t>((t_->hv - pairCount) * sizeof(float)), 0};
            AscendC::DataCopyPad(MakeGm(reinterpret_cast<__gm__ float *>(dgRaw_), false)[baseArr[stp]], scatOut[stp * 512U], cpM);
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();

        if (outDBias) {
            auto handoff = UbSlice<float>(UB_AUX_3);
            if (subIdx_ == 1U) {
                for (uint32_t h = 0; h < pairCount; ++h) handoff.SetValue(h, localDB[h]);
                Fence<AscendC::HardEvent::S_MTE3>();
                AscendC::DataCopy(Slot2F32(0, Slot2Off64::AIV_RED_TMP), handoff, 8);
                Fence<AscendC::HardEvent::MTE3_MTE2>();
            }
            SyncAivSubBlocks();
            if (subIdx_ == 0U) {
                SyncBeforeMte2();
                AscendC::DataCopy(handoff, Slot2F32(0, Slot2Off64::AIV_RED_TMP), 8);
                Fence<AscendC::HardEvent::MTE2_S>();
                for (uint32_t h = 0; h < pairCount; ++h) dBiasAcc[h] += localDB[h] + handoff.GetValue(h);
            }
            SyncAivSubBlocks();
        }
    }

    __aicore__ __attribute__((noinline)) void FinalizeWindowDg(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, bool isLastMini, bool hasDht,
        float dALogAcc[4], float dBiasAcc[4], uint32_t mcOff = 0U, uint32_t subLenIn = 0U)
    {
        const uint32_t subLen = (subLenIn > 0U) ? subLenIn : (mLen - mcOff);
        const bool useGate  = (t_->flags & FLAG_USE_GATE) != 0;
        const bool outDALog = (t_->flags & FLAG_OUT_DA_LOG) != 0;
        const bool outDBias = (t_->flags & FLAG_OUT_DBIAS) != 0;
        const bool packMultiDg = std::is_same_v<GateT, float> && (pairCount >= 2U) && (t_->layoutCode != LAYOUT_BNSD);
        if (packMultiDg && !useGate && !outDALog) {
            FinalizeWindowDgFast(seq, hk * t_->groupSize + pairBegin, pairCount,
                                 cBegin, cStart, mLen, isLastMini, hasDht, outDBias, dBiasAcc, mcOff, subLen);
            return;
        }

        auto scanOffs = UbSlice<uint32_t>(UB_MAT64_0);
        auto scanBuf  = UbSlice<float>(UB_MAT64_0 + 2048);
        auto scanTmp  = UbSlice<float>(UB_MAT64_0 + 2560);
        auto dgStepUb = UbSlice<float>(UB_MAT64_2);
        auto dgOut0   = UbSlice<float>(UB_MAT64_2)[256];
        auto dgOut1   = UbSlice<float>(UB_MAT64_2)[512];
        auto tmp      = UbSlice<float>(UB_MAT64_2)[768];
        auto dgOut2   = UbSlice<float>(UB_MAT64_2)[1024];
        auto sdBuf    = UbSlice<float>(UB_AUX_0);
        SyncBeforeMte2();
        AscendC::DataCopy(scanOffs, ConstU32(Slot2Off64::CONST_SUFFIX_OFFS), 384);
        VecDupF32(scanBuf[64], 0.0f, 64);
        Fence<AscendC::HardEvent::MTE2_V>();
        AscendC::PipeBarrier<PIPE_V>();

        if (packMultiDg) {
            float localDA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float localDB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint64_t hv0 = hk * t_->groupSize + pairBegin;
            uint64_t m1[2] = {0x0202020202020202ULL, 0ULL};
            uint64_t m2[2] = {0x0404040404040404ULL, 0ULL};
            AscendC::LocalTensor<float> scat0Arr[2] = {UbSlice<float>(UB_AUX_SCAT), UbSlice<float>(UB_MAT64_3 + 2048)};
            auto scat1 = UbSlice<float>(UB_MAT64_3);
            auto scat2 = UbSlice<float>(UB_MAT64_3 + 4096);

            uint32_t step = 0U;
            for (uint32_t j = subIdx_; j < subLen; j += 2U, ++step) {
                const uint32_t mc = mcOff + j;
                const uint32_t c = cStart + mc;
                const uint32_t ps = step & 1U;
                const uint64_t chunkTok = (cBegin + c) * BT;
                const uint32_t validTokens =
                    (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
                if (validTokens == 0) continue;
                const bool hasDhIn = (mc + 1U < mLen) || !isLastMini || hasDht;

                auto sdBuf0 = UbSlice<float>(UB_AUX_0);
                auto sdBuf1 = UbSlice<float>(UB_AUX_1);
                auto sdBuf2 = UbSlice<float>(UB_AUX_2);
                if (!useGate && !outDALog) {
                    Fence<AscendC::HardEvent::V_MTE2>();
                    AscendC::DataCopy(sdBuf0, MiniSD(0, mc), 128);
                    AscendC::DataCopy(sdBuf1, MiniSD(1, mc), 128);
                    if (pairCount >= 3U) AscendC::DataCopy(sdBuf2, MiniSD(2, mc), 128);
                    if (hasDhIn) Fence<AscendC::HardEvent::MTE2_S>();
                    Fence<AscendC::HardEvent::MTE2_V>();
                    auto sb0 = UbSlice<float>(UB_MAT64_0 + 2048);
                    auto sb1 = UbSlice<float>(UB_MAT64_0 + 2816);
                    auto sb2 = UbSlice<float>(UB_MAT64_0 + 3328);
                    auto st0 = UbSlice<float>(UB_MAT64_0 + 2560);
                    auto st1 = UbSlice<float>(UB_MAT64_0 + 3840);
                    auto st2 = UbSlice<float>(UB_MAT64_0 + 4096);
                    AscendC::DataCopy(sb0, sdBuf0[WinSdOff::GLOCAL_0], BT);
                    AscendC::DataCopy(sb1, sdBuf1[WinSdOff::GLOCAL_0], BT);
                    VecDupF32(sb1[64], 0.0f, 64);
                    if (pairCount >= 3U) {
                        AscendC::DataCopy(sb2, sdBuf2[WinSdOff::GLOCAL_0], BT);
                        VecDupF32(sb2[64], 0.0f, 64);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t st = 0; st < 6U; ++st) {
                        AscendC::Gather(st0, sb0, scanOffs[st * 64U], 0U, BT);
                        AscendC::Gather(st1, sb1, scanOffs[st * 64U], 0U, BT);
                        if (pairCount >= 3U) AscendC::Gather(st2, sb2, scanOffs[st * 64U], 0U, BT);
                        AscendC::PipeBarrier<PIPE_V>();
                        VecAddF32(sb0, sb0, st0, BT);
                        VecAddF32(sb1, sb1, st1, BT);
                        if (pairCount >= 3U) VecAddF32(sb2, sb2, st2, BT);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if (hasDhIn) {
                        const float ep0 = sdBuf0.GetValue(WinSdOff::STATE_DOT_0) + sdBuf0.GetValue(WinSdOff::STATE_DOT_1);
                        const float ep1 = sdBuf1.GetValue(WinSdOff::STATE_DOT_0) + sdBuf1.GetValue(WinSdOff::STATE_DOT_1);
                        VecAddsF32(dgOut0, sb0, ep0, BT);
                        VecAddsF32(dgOut1, sb1, ep1, BT);
                        if (pairCount >= 3U) {
                            const float ep2 = sdBuf2.GetValue(WinSdOff::STATE_DOT_0) + sdBuf2.GetValue(WinSdOff::STATE_DOT_1);
                            VecAddsF32(dgOut2, sb2, ep2, BT);
                        }
                    } else {
                        AscendC::DataCopy(dgOut0, sb0, BT);
                        AscendC::DataCopy(dgOut1, sb1, BT);
                        if (pairCount >= 3U) AscendC::DataCopy(dgOut2, sb2, BT);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    if (outDBias) {
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            auto dgOutUb = (h == 0U) ? dgOut0 : ((h == 1U) ? dgOut1 : dgOut2);
                            AscendC::WholeReduceSum(tmp, dgOutUb, validTokens, 1, 1, 1, 1);
                            Fence<AscendC::HardEvent::V_S>();
                            localDB[h] += tmp.GetValue(0);
                        }
                    }
                } else {
                    for (uint32_t h = 0; h < pairCount; ++h) {
                        auto dgOutUb = (h == 0U) ? dgOut0 : ((h == 1U) ? dgOut1 : dgOut2);
                        SyncBeforeMte2();
                        AscendC::DataCopy(sdBuf, MiniSD(h, mc), 128);
                        if (useGate) AscendC::DataCopy(MetaRowUb(MetaRow::DG_GATE), WinMeta(h, c)[MetaRow::DG_GATE * BT], BT);
                        if (outDALog) AscendC::DataCopy(MetaRowUb(MetaRow::G_STEP), WinMeta(h, c)[MetaRow::G_STEP * BT], BT);
                        if (hasDhIn) Fence<AscendC::HardEvent::MTE2_S>();
                        Fence<AscendC::HardEvent::MTE2_V>();

                        const float endpoint = hasDhIn
                            ? (sdBuf.GetValue(WinSdOff::STATE_DOT_0) + sdBuf.GetValue(WinSdOff::STATE_DOT_1))
                            : 0.0f;

                        auto glAll = sdBuf[WinSdOff::GLOCAL_0];
                        RunScan64(dgStepUb, glAll, scanBuf, scanTmp, scanOffs);
                        if (hasDhIn) {
                            VecAddsF32(dgStepUb, dgStepUb, endpoint, BT);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        if (useGate) {
                            VecMulF32(dgOutUb, dgStepUb, MetaRowUb(MetaRow::DG_GATE), BT);
                            AscendC::PipeBarrier<PIPE_V>();
                        } else {
                            AscendC::DataCopy(dgOutUb, dgStepUb, BT);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        if (outDALog) {
                            VecMulF32(tmp, dgStepUb, MetaRowUb(MetaRow::G_STEP), BT);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::WholeReduceSum(tmp, tmp, validTokens, 1, 1, 1, 1);
                            Fence<AscendC::HardEvent::V_S>();
                            localDA[h] += tmp.GetValue(0);
                        }
                        if (outDBias) {
                            AscendC::WholeReduceSum(tmp, dgOutUb, validTokens, 1, 1, 1, 1);
                            Fence<AscendC::HardEvent::V_S>();
                            localDB[h] += tmp.GetValue(0);
                        }
                    }
                }

                if (step >= 2U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ps);
                const uint8_t reps = static_cast<uint8_t>((validTokens + 7U) / 8U);
                AscendC::Brcb(scat0Arr[ps], dgOut0, reps, {1, 8});
                AscendC::Brcb(scat1, dgOut1, reps, {1, 8});
                if (pairCount >= 3U) AscendC::Brcb(scat2, dgOut2, reps, {1, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(scat0Arr[ps], scat1, 0.0f, m1, reps, {1, 1, 8, 8});
                if (pairCount >= 3U) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(scat0Arr[ps], scat2, 0.0f, m2, reps, {1, 1, 8, 8});
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ps);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ps);
                const uint64_t base = (seq.batch * t_->seqLen + seq.seqStart + chunkTok) * t_->hv + hv0;
                AscendC::DataCopyExtParams cpM{
                    static_cast<uint16_t>(validTokens), static_cast<uint32_t>(pairCount * sizeof(float)),
                    0, static_cast<uint32_t>((t_->hv - pairCount) * sizeof(float)), 0};
                AscendC::DataCopyPad(MakeGm(reinterpret_cast<__gm__ float *>(dgRaw_), false)[base], scat0Arr[ps], cpM);
                if (j + 4U < subLen) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ps);
            }
            Fence<AscendC::HardEvent::MTE3_V>();
            Fence<AscendC::HardEvent::MTE3_MTE2>();

            if (outDALog || outDBias) {
                auto handoff = UbSlice<float>(UB_AUX_3);
                if (subIdx_ == 1U) {
                    for (uint32_t h = 0; h < pairCount; ++h) {
                        handoff.SetValue(2U * h, localDA[h]);
                        handoff.SetValue(2U * h + 1U, localDB[h]);
                    }
                    Fence<AscendC::HardEvent::S_MTE3>();
                    AscendC::DataCopy(Slot2F32(0, Slot2Off64::AIV_RED_TMP), handoff, 8);
                    Fence<AscendC::HardEvent::MTE3_MTE2>();
                }
                SyncAivSubBlocks();
                if (subIdx_ == 0U) {
                    SyncBeforeMte2();
                    AscendC::DataCopy(handoff, Slot2F32(0, Slot2Off64::AIV_RED_TMP), 8);
                    Fence<AscendC::HardEvent::MTE2_S>();
                    for (uint32_t h = 0; h < pairCount; ++h) {
                        dALogAcc[h] += localDA[h] + handoff.GetValue(2U * h);
                        dBiasAcc[h] += localDB[h] + handoff.GetValue(2U * h + 1U);
                    }
                }
                SyncAivSubBlocks();
            }
            return;
        }

        const uint32_t hBegin = (pairCount == 2U) ? subIdx_ : 0U;
        const uint32_t hEnd   = (pairCount == 2U) ? (subIdx_ + 1U) : pairCount;
        const uint32_t mcStart = (pairCount == 2U) ? 0U : subIdx_;
        const uint32_t mcStep  = (pairCount == 2U) ? 1U : 2U;
        auto dgOutUb = dgOut0;

        float localDA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float localDB[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t h = hBegin; h < hEnd; ++h) {
            const uint64_t hv = hk * t_->groupSize + pairBegin + h;
            for (uint32_t j = mcStart; j < subLen; j += mcStep) {
                const uint32_t mc = mcOff + j;
                const uint32_t c = cStart + mc;
                const uint64_t chunkTok = (cBegin + c) * BT;
                const uint32_t validTokens =
                    (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
                if (validTokens == 0) continue;
                const bool hasDhIn = (mc + 1U < mLen) || !isLastMini || hasDht;

                SyncBeforeMte2();
                const uint32_t metaC = cacheWinA4K_ ? mc : c;
                AscendC::DataCopy(sdBuf, MiniSD(h, mc), 128);
                if (useGate) {
                    AscendC::DataCopy(MetaRowUb(MetaRow::DG_GATE), WinMeta(h, metaC)[MetaRow::DG_GATE * BT], BT);
                } else {
                    VecDupF32(MetaRowUb(MetaRow::DG_GATE), 1.0f, BT);
                }
                if (outDALog) {
                    AscendC::DataCopy(MetaRowUb(MetaRow::G_STEP), WinMeta(h, metaC)[MetaRow::G_STEP * BT], BT);
                }
                if (hasDhIn) Fence<AscendC::HardEvent::MTE2_S>();
                Fence<AscendC::HardEvent::MTE2_V>();

                const float endpoint = hasDhIn
                    ? (sdBuf.GetValue(WinSdOff::STATE_DOT_0) + sdBuf.GetValue(WinSdOff::STATE_DOT_1))
                    : 0.0f;

                auto glAll = sdBuf[WinSdOff::GLOCAL_0];
                RunScan64(dgStepUb, glAll, scanBuf, scanTmp, scanOffs);
                if (hasDhIn) {
                    VecAddsF32(dgStepUb, dgStepUb, endpoint, BT);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                VecMulF32(dgOutUb, dgStepUb, MetaRowUb(MetaRow::DG_GATE), BT);
                AscendC::PipeBarrier<PIPE_V>();

                if (outDALog) {
                    VecMulF32(tmp, dgStepUb, MetaRowUb(MetaRow::G_STEP), BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(tmp, tmp, validTokens, 1, 1, 1, 1);
                    Fence<AscendC::HardEvent::V_S>();
                    localDA[h] += tmp.GetValue(0);
                }
                if (outDBias) {
                    AscendC::WholeReduceSum(tmp, dgOutUb, validTokens, 1, 1, 1, 1);
                    Fence<AscendC::HardEvent::V_S>();
                    localDB[h] += tmp.GetValue(0);
                }
                PrepScalarStore<GateT>(dgOutUb, validTokens);
                Fence<AscendC::HardEvent::V_MTE3>();
                IssueScalarStore<GateT>(dgRaw_, dgOutUb, seq, chunkTok, hv, validTokens);
                Fence<AscendC::HardEvent::MTE3_V>();
            }
        }

        if (outDALog || outDBias) {
            auto handoff = UbSlice<float>(UB_AUX_3);
            if (subIdx_ == 1U) {
                for (uint32_t h = 0; h < pairCount; ++h) {
                    handoff.SetValue(2U * h, localDA[h]);
                    handoff.SetValue(2U * h + 1U, localDB[h]);
                }
                Fence<AscendC::HardEvent::S_MTE3>();
                AscendC::DataCopy(Slot2F32(0, Slot2Off64::AIV_RED_TMP), handoff, 8);
                Fence<AscendC::HardEvent::MTE3_MTE2>();
            }
            SyncAivSubBlocks();
            if (subIdx_ == 0U) {
                SyncBeforeMte2();
                AscendC::DataCopy(handoff, Slot2F32(0, Slot2Off64::AIV_RED_TMP), 8);
                Fence<AscendC::HardEvent::MTE2_S>();
                for (uint32_t h = 0; h < pairCount; ++h) {
                    dALogAcc[h] += localDA[h] + handoff.GetValue(2U * h);
                    dBiasAcc[h] += localDB[h] + handoff.GetValue(2U * h + 1U);
                }
            }
            SyncAivSubBlocks();
        }
    }

    __aicore__ __attribute__((noinline)) void RunPass4(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen,
        bool isLastMini, bool hasDht,
        float dALogAcc[4], float dBiasAcc[4], uint32_t mcOff = 0U, uint32_t subLenIn = 0U,
        bool notifyStart = true)
    {
        const uint32_t subLen = (subLenIn > 0U) ? subLenIn : (mLen - mcOff);
        if (subLen == 0U) return;
        // All mLen chunks of Gamma_q/Gamma_kb are ALREADY precomputed in WinPRDOR during Pass 3!
        if (notifyStart) {
            NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_0);
        }
        const bool rev = (!notifyStart && mcOff == 0U && subLenIn == 0U);
        bool prevStorePending = false;
        for (uint32_t j = 0; j < subLen; ++j) {
            const uint32_t mc = rev ? (subLen - 1U - j) : (mcOff + j);
            const uint32_t s = j & 1U;
            Run4EndPair(seq, hk, pairBegin, pairCount, cBegin, cStart, mLen, mc, s, isLastMini, hasDht, prevStorePending, rev && (subLen > 1U));
            if (j + 2U < subLen) {
                NotifyCross<PIPE_V>(FlagAivToAic(s));
            }
        }
        if (prevStorePending) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3U);
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        SyncAivSubBlocks();
        FinalizeWindowDg(seq, hk, pairBegin, pairCount, cBegin, cStart, mLen, isLastMini, hasDht, dALogAcc, dBiasAcc, mcOff, subLen);
    }

    // ---- COOP5x4 HEAD-OWNER: Single-Head Pass 2 (StateUb(0) stays in UB across all blocks!) ----
    __aicore__ __attribute__((noinline)) void RunP2SingleHead(
        const SeqMeta &seq, uint32_t h, uint64_t cBegin, uint32_t blkStart, uint32_t blkLen, uint32_t winLen,
        bool isFirstBlockOfSeg, bool isFirstBlockOfFirstSeg, bool saveAllWinS, bool hasInitState)
    {
        if (blkLen == 0U) return;
        constexpr uint32_t stElems = 64U * VD;
        const uint32_t stOff = subIdx_ * stElems;
        auto sUb   = StateUb(0U);
        auto dsF   = UbSlice<float>(UB_ST_WORK);
        auto dsBf0 = UbSlice<Bf16>(UB_ST_WORK + STATE_F32_BYTES + 192U);
        auto dsBf1 = UbSlice<Bf16>(UB_ST_WORK + STATE_F32_BYTES + STATE_BF16_BYTES + 384U);
        auto gmUb  = UbSlice<float>(UB_AUX_0);

        bool mte3Pending[2] = {false, false};
        const bool skipWS0 = isFirstBlockOfFirstSeg && !hasInitState;
        if (isFirstBlockOfSeg && (!skipWS0 || saveAllWinS)) {
            VecCastF32ToBf16(dsBf0, sUb, stElems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::DataCopy(WinS(h, 0U)[stOff], dsBf0, stElems);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0U);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0U);
            mte3Pending[0] = true;
        }
        NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_0);

        for (uint32_t k = 0; k < blkLen; ++k) {
            const uint32_t c = blkStart + k;
            const uint32_t p = k & 1U;
            auto dsBf = (p == 0U) ? dsBf0 : dsBf1;
            const uint64_t chunkTok = (cBegin + c) * BT;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            const bool storeNextS = (c + 1U < winLen || saveAllWinS);

            SyncBeforeMte2();
            AscendC::DataCopy(gmUb, WinMeta(h, c)[MetaRow::GAMMA * BT], BT);
            Fence<AscendC::HardEvent::MTE2_S>();
            const float lam = (validTokens > 0U) ? gmUb.GetValue(validTokens - 1U) : 1.0f;
            VecMulsF32(sUb, sUb, lam, stElems);

            if (mte3Pending[p]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                mte3Pending[p] = false;
            }
            WaitCross(FLAG_AIC_TO_AIV_0);
            AscendC::DataCopy(dsBf, P12DsBf16(0U)[stOff], stElems);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
            VecCastBf16ToF32(dsF, dsBf, stElems);
            AscendC::PipeBarrier<PIPE_V>();
            VecAddF32(sUb, sUb, dsF, stElems);
            AscendC::PipeBarrier<PIPE_V>();

            if (storeNextS) {
                VecCastF32ToBf16(dsBf, sUb, stElems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::DataCopy(WinS(h, saveAllWinS ? (c + 1U) : 0U)[stOff], dsBf, stElems);
                if (k + 1U < blkLen) {
                    NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_0);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                mte3Pending[p] = true;
            }
        }
        for (uint32_t p = 0; p < 2U; ++p) {
            if (mte3Pending[p]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(p);
            }
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    // ---- COOP5x4 HEAD-OWNER: Single-Head Sequential Pass 3 (Step 3A + Step 3B ONLY — NO Prep4B!) ----
    __aicore__ __attribute__((noinline)) void RunP3SeqSingleHead(
        const SeqMeta &seq, uint64_t hk, uint32_t h, uint64_t cBegin,
        uint32_t blkStart, uint32_t blkLen, uint32_t b2, uint32_t winLen,
        bool isLastSeg, bool hasDht)
    {
        if (blkLen == 0U) return;
        const uint32_t rowBegin = subIdx_ * HBT;
        constexpr uint32_t stElems = 64U * VD;
        const uint32_t stOff = subIdx_ * stElems;
        const uint64_t hv = hk * 2ULL + h;
        auto dhUb = StateUb(0U);

        // Initial dH_bf16 for top chunk of block (if hasDhIn)!
        const bool hasDhInTop = !(isLastSeg && (blkStart + blkLen == winLen)) || hasDht;
        if (hasDhInTop) {
            auto bBf = UbSlice<Bf16>(UB_ST_WORK);
            VecCastF32ToBf16(bBf, dhUb, stElems);
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(Slot2Bf16(0U, Slot2Off64::DH_BF16)[stOff], bBf, stElems);
            NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_0);
            Fence<AscendC::HardEvent::MTE3_V>();
            Fence<AscendC::HardEvent::MTE3_MTE2>();
        }

        auto pF      = UbSlice<float>(UB_ST_WORK);
        auto vF      = UbSlice<float>(UB_ST_WORK + SLOT_F32_BYTES);
        auto bf3     = UB_ST_WORK + 2 * SLOT_F32_BYTES;
        auto pBf     = UbSlice<Bf16>(bf3);
        auto vBf     = UbSlice<Bf16>(bf3 + SLOT_BF16_BYTES);
        auto doBf    = UbSlice<Bf16>(bf3 + 2 * SLOT_BF16_BYTES);
        auto sFUb    = UbSlice<float>(UB_ST_WORK + 192);
        auto sBf     = UbSlice<Bf16>(UB_ST_WORK + STATE_F32_BYTES + 384);
        auto gmAll   = UbSlice<float>(UB_AUX_0);
        auto bArr    = UbSlice<float>(UB_AUX_1);
        auto dbwUb   = UbSlice<float>(UB_AUX_2);
        auto negBg   = UbSlice<float>(UB_AUX_4);
        auto sgSc    = UbSlice<float>(UB_AUX_5);
        auto brc     = UbSlice<float>(UB_BRCB);

        for (int32_t ki = static_cast<int32_t>(blkLen) - 1; ki >= 0; --ki) {
            const uint32_t k = static_cast<uint32_t>(ki);
            const uint32_t c = blkStart + k;
            const bool hasDhIn = !(isLastSeg && (c + 1U == winLen)) || hasDht;
            const uint64_t chunkTok = (cBegin + c) * BT;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            const uint32_t validRows =
                (validTokens > rowBegin)
                    ? ((validTokens - rowBegin) < HBT ? (validTokens - rowBegin) : HBT)
                    : 0U;

            float lam = 1.0f;
            if (validRows == 0U) {
                SyncBeforeMte2();
                AscendC::DataCopy(gmAll, WinMeta(h, c)[MetaRow::GAMMA * BT], BT);
                Fence<AscendC::HardEvent::MTE2_S>();
                lam = (validTokens > 0U) ? gmAll.GetValue(validTokens - 1U) : 1.0f;
                VecDupF32(dbwUb, 0.0f, HBT);
                VecDupBf16(doBf, Bf16(0), HBT * VD);
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(BlkDOBV(b2, h, k)[rowBegin * VD], doBf, HBT * VD);
                WaitCross(FLAG_AIC_TO_AIV_0);
                AscendC::DataCopy(WinMeta(h, c)[MetaRow::DB_WRITE * BT + rowBegin], dbwUb, HBT);
                AscendC::DataCopy(Slot2Bf16(0U, Slot2Off64::TMP_64V)[rowBegin * VD], doBf, HBT * VD);
                NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_0);
                Fence<AscendC::HardEvent::MTE3_V>();
            } else {
                const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);
                const uint8_t rowReps = static_cast<uint8_t>(validRows << 1);
                if (validRows < HBT) {
                    VecDupF32(dbwUb, 0.0f, HBT);
                    VecDupBf16(doBf, Bf16(0), HBT * VD);
                    VecDupBf16(vBf,  Bf16(0), HBT * VD);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                SyncBeforeMte2();
                AscendC::DataCopy(gmAll, WinMeta(h, c)[MetaRow::GAMMA * BT], BT);
                AscendC::DataCopy(bArr,  WinMeta(h, c)[MetaRow::BETA_EFF * BT + rowBegin], HBT);
                IssueStridedBf16Rows(vBf, vRaw_, disableL2VDO_, t_->vOffset, t_->vBatchStride,
                                     t_->vTokenStride, t_->vHeadStride,
                                     seq.batch, seq.seqStart + chunkTok + rowBegin, hv, validRows);
                IssueContigFeatRows(doBf, dORaw_, disableL2VDO_, seq, chunkTok + rowBegin, hv, t_->hv, validRows);
                Fence<AscendC::HardEvent::MTE2_S>();
                Fence<AscendC::HardEvent::MTE2_V>();
                lam = (validTokens > 0U) ? gmAll.GetValue(validTokens - 1U) : 1.0f;

                // Step 3A-1: Compute & store dO_sg -> BlkDOBV IMMEDIATELY (disjoint from BlkM -> before WaitCross!)
                auto gmHalf = gmAll[rowBegin];
                VecCastBf16ToF32R(vF, doBf, rowReps);
                VecMulF32(negBg, bArr, gmHalf, HBT);
                VecMulsF32(sgSc, gmHalf, scale_, HBT);
                AscendC::PipeBarrier<PIPE_V>();
                VecMulsF32(negBg, negBg, -1.0f, HBT);
                AscendC::Brcb(brc[512], sgSc, brcReps, {1, 8});
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc128(vF, vF, brc[512], validRows);
                AscendC::Brcb(brc[256], negBg, brcReps, {1, 8});
                AscendC::Brcb(brc[0],   bArr,  brcReps, {1, 8});
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(doBf, vF, rowReps);
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(BlkDOBV(b2, h, k)[rowBegin * VD], doBf, HBT * VD);

                // Step 3A-2: Wait for P -> BlkPW(b2, h, k), compute P_bg (NotifyCross first!), dv, dbw!
                WaitCross(FLAG_AIC_TO_AIV_0);
                AscendC::DataCopy(pBf, BlkPW(b2, h, k)[rowBegin * VD], HBT * VD);
                Fence<AscendC::HardEvent::MTE2_V>();
                VecCastBf16ToF32R(pF, pBf, rowReps);
                VecCastBf16ToF32R(vF, vBf, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                VecMulF32R(vF, vF, pF, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(vF, vF, vF[64], 64, validRows, {1, 1, 1, 16, 16, 16});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum(brc[768], vF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc128(vF, pF, brc[256], validRows); // P_bg
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(vBf, vF, rowReps);
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(Slot2Bf16(0U, Slot2Off64::TMP_64V)[rowBegin * VD], vBf, HBT * VD);
                NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_0);

                RowScaleFromBrc128(pF, pF, brc[0], validRows); // dv
                AscendC::BlockReduceSum(dbwUb, brc[768], static_cast<int32_t>((validRows + 7U) / 8U), 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(pBf, pF, rowReps);
                Fence<AscendC::HardEvent::V_MTE3>();
                IssueStoreContigFeatRows(dvRaw_, pBf, seq, chunkTok + rowBegin, hv, t_->hv, validRows, disableL2Out_);
                AscendC::DataCopy(WinMeta(h, c)[MetaRow::DB_WRITE * BT + rowBegin], dbwUb, HBT);
                Fence<AscendC::HardEvent::MTE3_V>();
                Fence<AscendC::HardEvent::MTE3_MTE2>();
            }

            // Step 3B: Single-head S*dH -> BlkSD, WaitCross(dH_delta) -> dH update -> DH_BF16 (if k > 0)!
            auto sdH = UbSlice<float>(UB_AUX_SCAT);
            if (hasDhIn) {
                SyncBeforeMte2();
                AscendC::DataCopy(sBf, WinS(h, c + 1U)[stOff], stElems);
                Fence<AscendC::HardEvent::MTE2_V>();
                VecCastBf16ToF32(sFUb, sBf, stElems);
                AscendC::PipeBarrier<PIPE_V>();
                VecMulF32(sFUb, sFUb, dhUb, stElems);
                AscendC::PipeBarrier<PIPE_V>();
                VecMulsF32(dhUb, dhUb, lam, stElems);
                AscendC::BlockReduceSum(brc, sFUb, 128, 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum(sFUb, brc, 16, 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum(brc, sFUb, 2, 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(sdH, brc, 16, 1, 1, 1, 1);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                VecDupF32(sdH, 0.0f, 8);
                AscendC::PipeBarrier<PIPE_V>();
            }

            WaitCross(FLAG_AIC_TO_AIV_0);
            SyncBeforeMte2();
            AscendC::DataCopy(sBf, Slot2Bf16(0U, Slot2Off64::DH_DELTA)[stOff], stElems);
            Fence<AscendC::HardEvent::MTE2_V>();
            if (hasDhIn) {
                VecCastBf16ToF32(sFUb, sBf, stElems);
                AscendC::PipeBarrier<PIPE_V>();
                VecAddF32(dhUb, dhUb, sFUb, stElems);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                VecCastBf16ToF32(dhUb, sBf, stElems);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (k > 0U) VecCastF32ToBf16(sBf, dhUb, stElems);
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(BlkSD(b2, h, k)[WinSdOff::STATE_DOT_0 + subIdx_ * 16U], sdH, 8);
            if (k > 0U) {
                AscendC::DataCopy(Slot2Bf16(0U, Slot2Off64::DH_BF16)[stOff], sBf, stElems);
                NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_0);
            }
            Fence<AscendC::HardEvent::MTE3_V>();
            Fence<AscendC::HardEvent::MTE3_MTE2>();
        }
    }

    // ---- COOP5x4 WORKER: Prep4BInPlace (overlapped w/ Cube PS+dOS!) -> WaitCross -> existing RunPass4! ----
    __aicore__ __attribute__((noinline)) void RunP3ParAndP4Vec(
        const SeqMeta &seq, uint64_t hk, uint64_t cBegin, uint32_t cStart, uint32_t mLen,
        bool isLastMini, bool hasDht, float dALogAcc[4], float dBiasAcc[4])
    {
        if (mLen == 0U) return;
        for (uint32_t mc = 0; mc < mLen; ++mc) {
            Prep4BInPlace(cStart + mc, mc, 2U, UB_ST_WORK);
        }
        WaitCross(FLAG_AIC_TO_AIV_0);
        RunPass4(seq, hk, 0ULL, 2U, cBegin, cStart, mLen, isLastMini, hasDht, dALogAcc, dBiasAcc);
    }

    // ---- Deterministic dA_log / dBias reduction across cores ----
    __aicore__ inline uint64_t RedRowFloats() const { return ((t_->hv + 127ULL) / 128ULL) * 128ULL; }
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
        auto zBuf = UbSlice<float>(UB_MAT64_0);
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
        auto tmp = UbSlice<float>(UB_AUX_0);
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
        auto rowBuf = UbSlice<float>(UB_MAT64_0);
        auto outBuf = UbSlice<float>(UB_MAT64_1);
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
    __gm__ Bf16    *dqRaw_ = nullptr, *dkRaw_ = nullptr, *dvRaw_ = nullptr;
    __gm__ GateT   *gRaw_ = nullptr, *dgRaw_ = nullptr;
    __gm__ BetaT   *betaRaw_ = nullptr, *dbetaRaw_ = nullptr;
    __gm__ float   *dhtRaw_ = nullptr, *initRaw_ = nullptr;
    __gm__ float   *aLogRaw_ = nullptr, *dtBiasRaw_ = nullptr, *dh0Raw_ = nullptr, *dALogRaw_ = nullptr, *dBiasRaw_ = nullptr;
    __gm__ int64_t *cuRaw_ = nullptr;

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;

    uint32_t subIdx_ = 0;
    uint64_t coreIdx_ = 0;
    CoreWorkspaceOffsets64 ws_{};
    uint64_t targetHeadsBase_ = 0;
    uint64_t targetScratchBase_ = 0;
    uint32_t aBank_ = 0;
    uint32_t mBank_ = 0;
    uint32_t coopMode_ = 0;
    uint32_t coopB2_ = 0;
    uint32_t coopB3_ = 0;
    uint32_t coopBlkOff_ = 0;
    float scale_ = 1.0f;
    bool disableL2Stream_ = false;
    bool disableL2VDO_ = false;
    bool disableL2Out_ = false;
    bool cacheWinA4K_ = false;
    bool curSegIsLast_ = true;
    uint64_t curSegCBegin_ = 0ULL;
};

} // namespace GDN::FlashBwd::Arch22

#endif // FLASH_GDN_GRAD_ARCH22_BT64_VEC_H
