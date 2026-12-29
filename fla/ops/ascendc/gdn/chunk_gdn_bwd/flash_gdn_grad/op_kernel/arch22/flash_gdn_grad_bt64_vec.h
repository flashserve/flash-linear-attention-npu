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
    static constexpr uint32_t MAX_SEG_CHUNKS_64 = 88;
    static_assert(3U * MAX_SEG_CHUNKS_64 * sizeof(float) <= 1088U, "UB_LAM overflow for seg<=88");

    // Fixed tiny UB header: 0 .. 12.5 KiB (supports MAX_SEG_CHUNKS = 64 in UB_LAM!)
    static constexpr uint32_t UB_META       = 0;        // 2048 B (8 x 64 fp32)
    static constexpr uint32_t UB_AUX_SCAT   = 2048;     // 2048 B (64 x 32B strided scalar IO staging)
    static constexpr uint32_t UB_GATHER_OFF = 4096;     // 256 B  (uint32_t[64] = {0,32,...,2016})
    static constexpr uint32_t UB_LAM        = 4352;     // 1056 B (lam[3][88] fp32 -> 4352..5408)
    static constexpr uint32_t UB_BRCB       = 5632;     // 4096 B (0 mod 512 -> exact BG01 anti-phase vs BG23!)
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
        targetCkptBase_ = ws_.ckptBase;
        targetHeadsBase_ = ws_.headsBase;
        winSRBase_ = ws_.headsBase;
        winSRHeadStride_ = ws_.headSlotBytes;
        targetScratchBase_ = ws_.scratchBase;
        scale_ = BitsToFloat(t_->scaleBits);
        disableL2Stream_ = false;
        disableL2VDO_ = (t_->batchSize * t_->seqLen * t_->hv >= 65536ULL);
        disableL2Out_ = true;
        cacheWinA4K_ = (t_->flags & FLAG_CACHE_WINA4K) != 0ULL;
        directV_ = (t_->vDimStride == 1ULL) && (t_->vTokenStride <= 32768ULL);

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

        const bool coopPass1FA = cacheWinA4K_ && (t_->blockDim > t_->workCount);
        const bool helperSave1FB = coopPass1FA && (ws_.helperBufs > 0U);
        if (coopPass1FA) {
            if (helperSave1FB && coreIdx_ == 0ULL && subIdx_ == 0U) {
                ZeroSyncFlags();
            }
            RunCoopPass1FA(cuGm);
        }

        if (helperSave1FB && ws_.isHelperCore) {
            const uint32_t helperIdx = static_cast<uint32_t>(coreIdx_ - t_->workCount);
            HelperRingSim64 ring;
            ring.Init(helperIdx, t_, cuGm);
            bool ckptSeen[HelperRingSim64::MAX_K];
            for (uint32_t r = 0U; r < HelperRingSim64::MAX_K; ++r) ckptSeen[r] = false;
            RingStep64 st{};
            while (ring.NextStep(st)) {
                if (subIdx_ == 0U) {
                    if (!ckptSeen[st.r]) {
                        WaitSyncFlag(st.w, 1ULL);
                        ckptSeen[st.r] = true;
                    }
                    if (st.prevR != 0xFFU) {
                        WaitSyncFlag(32U + st.prevW, static_cast<uint64_t>(st.prevRelNeed));
                    }
                }
                SyncAivSubBlocks();
                NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_P4);

                const SeqMeta seq = ResolveSeq64(st.seqIdx, t_, cuGm);
                const uint64_t numSegs = (seq.numChunks + seg - 1ULL) / seg;
                uint64_t cBegin = 0;
                uint32_t winLen = 0;
                GetSegRange64(seq.numChunks, seg, numSegs, static_cast<uint64_t>(st.s), cBegin, winLen);
                targetCkptBase_ = static_cast<uint64_t>(st.w) * t_->coreStrideBytes;
                targetHeadsBase_ = targetCkptBase_ + t_->ckptBytes + t_->winSBytes;
                ws_.ResolveWinSRBuf(st.dstBuf, helperIdx, ring.K, ring.H, t_, winSRBase_, winSRHeadStride_);
                curSegIsLast_ = false;
                curSegCBegin_ = cBegin;
                if (st.s == 0 && hasInitState) {
                    LoadPairOptionalState(2U, initRaw_, st.seqIdx, st.hk, 0ULL, true);
                }
                RunFused1FBAndP2Pair2(seq, st.hk, 0ULL, cBegin, 0U, winLen, winLen, (st.s == 0), true, hasInitState,
                                      false, 3U, static_cast<uint64_t>(st.s));
                WaitCross(FLAG_AIC_TO_AIV_PRPS_0);
                SyncAivSubBlocks();
                if (subIdx_ == 0U) {
                    WriteSyncFlag(64U + st.w, static_cast<uint64_t>(st.rdySeq));
                }
            }
            targetCkptBase_ = ws_.ckptBase;
            targetHeadsBase_ = ws_.headsBase;
            winSRBase_ = ws_.headsBase;
            winSRHeadStride_ = ws_.headSlotBytes;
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
            const uint64_t wmLow = t_->winMetaBytes & 0xFFULL;
            const uint64_t stepH = (wmLow >= 1ULL && wmLow <= 4ULL)
                ? wmLow
                : ((G == 3ULL) ? 3ULL : 2ULL);

            for (uint64_t pairBegin = 0; pairBegin < G; pairBegin += stepH) {
                const uint32_t pairCount = static_cast<uint32_t>((pairBegin + stepH < G) ? stepH : (G - pairBegin));
                winSRBase_ = ws_.headsBase;
                winSRHeadStride_ = ws_.headSlotBytes;
                float dALogAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dBiasAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dhErrCarry[3] = {1.0f, 1.0f, 1.0f};

                if (numSegs == 1ULL) {
                    const uint32_t winLen = static_cast<uint32_t>(seq.numChunks);
                    curSegIsLast_ = true;
                    curSegCBegin_ = 0ULL;
                    if (!coopPass1FA) {
                        RunPass1FAkk(seq, hk, pairBegin, pairCount, 0ULL, winLen, true);
                    }
                    if (pairCount == 2U) {
                        if (hasInitState) LoadPairOptionalState(2U, initRaw_, seqIdx, hk, pairBegin, true);
                        RunFused1FBAndP2Pair2(seq, hk, pairBegin, 0ULL, 0U, winLen, winLen, true, true, hasInitState, !coopPass1FA, cacheWinA4K_ ? 3U : 0U, 0ULL);
                    } else if (pairCount == 3U) {
                        if (hasInitState) LoadPairOptionalState(3U, initRaw_, seqIdx, hk, pairBegin, true);
                        RunFused1FBAndP2Pair3(seq, hk, pairBegin, 0ULL, 0U, winLen, true, true, hasInitState, true);
                    } else {
                        LoadPairOptionalState(pairCount, initRaw_, seqIdx, hk, pairBegin, hasInitState);
                        RunFused1FBAndP2General(seq, hk, pairBegin, pairCount, 0ULL, 0U, winLen, winLen, true, true, hasInitState, true);
                    }

                    if (hasDht) {
                        LoadPairOptionalState(pairCount, dhtRaw_, seqIdx, hk, pairBegin, true);
                        if (pairCount >= 2U) {
                            for (uint32_t h = 0; h < pairCount; ++h) CastStateUbToBf16Gm(h, MiniDhBf16(h));
                            Fence<AscendC::HardEvent::MTE3_MTE2>();
                            NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_P4);
                        } else {
                            StorePairMiniDh(pairCount);
                        }
                    }
                    const uint32_t numMini = (winLen + 7U) >> 3;
                    for (int32_t m = static_cast<int32_t>(numMini) - 1; m >= 0; --m) {
                        const uint32_t cStart = static_cast<uint32_t>(m) << 3;
                        const uint32_t mLen = (cStart + 8U < winLen) ? 8U : (winLen - cStart);
                        const bool isLastMini = (m + 1 == static_cast<int32_t>(numMini));
                        RunMiniPass1B(seq, pairCount, 0ULL, cStart, mLen);
                        if (pairCount == 2U) {
                            RunMiniBackwardFused<2U>(seq, hk, pairBegin, 0ULL, cStart, mLen, isLastMini, hasDht, dhErrCarry, (m > 0), outDh0, dALogAcc, dBiasAcc);
                        } else if (pairCount == 3U) {
                            RunMiniBackwardFused<3U>(seq, hk, pairBegin, 0ULL, cStart, mLen, isLastMini, hasDht, dhErrCarry, (m > 0), outDh0, dALogAcc, dBiasAcc);
                        } else {
                            RunPass3(seq, hk, pairBegin, pairCount, 0ULL, cStart, mLen, isLastMini, hasDht, dhErrCarry, true, (m > 0), outDh0);
                            NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_2);
                            if (m > 0) {
                                StorePairMiniDh(pairCount);
                            } else if (outDh0) {
                                StorePairDh0(pairCount, seqIdx, hk, pairBegin);
                            }
                            RunPass4(seq, hk, pairBegin, pairCount, 0ULL, cStart, mLen, isLastMini, hasDht, dALogAcc, dBiasAcc, 0U, 0U, false);
                        }
                    }
                } else {
                    if (pairCount < 2U || hasInitState) {
                        LoadPairOptionalState(pairCount, initRaw_, seqIdx, hk, pairBegin, hasInitState);
                        StorePairCkpt(pairCount, 0ULL);
                    }
                    for (uint64_t s = 0; s < numSegs; ++s) {
                        uint64_t cBegin = 0;
                        uint32_t winLen = 0;
                        GetSegRange64(seq.numChunks, seg, numSegs, s, cBegin, winLen);
                        const bool isLastSeg = (s + 1ULL == numSegs);
                        curSegIsLast_ = isLastSeg;
                        curSegCBegin_ = cBegin;
                        if (!coopPass1FA) {
                            RunPass1FAkk(seq, hk, pairBegin, pairCount, cBegin, winLen, isLastSeg);
                        }
                        const uint32_t fwdCacheMode = cacheWinA4K_ ? 3U : 0U;
                        if (pairCount == 2U) {
                            if ((s == 0ULL && hasInitState) || (s > 0ULL && !cacheWinA4K_)) {
                                LoadPairCkpt(2U, s);
                            }
                            bool needWaitPrps = (!coopPass1FA) || (s > 0ULL);
                            if (helperSave1FB && isLastSeg && s > 0ULL) {
                                WaitCross(FLAG_AIC_TO_AIV_PRPS_0);
                                SyncAivSubBlocks();
                                if (subIdx_ == 0U) {
                                    WriteSyncFlag(static_cast<uint32_t>(coreIdx_), 1ULL);
                                }
                                needWaitPrps = false;
                            }
                            RunFused1FBAndP2Pair2(seq, hk, pairBegin, cBegin, 0U, winLen, winLen, (s == 0ULL), isLastSeg, hasInitState, needWaitPrps, fwdCacheMode, s);
                        } else if (pairCount == 3U) {
                            if (s > 0ULL || hasInitState) {
                                LoadPairCkpt(3U, s);
                            }
                            RunFused1FBAndP2Pair3(seq, hk, pairBegin, cBegin, 0U, winLen, (s == 0ULL), isLastSeg, hasInitState, true);
                        } else {
                            LoadPairCkpt(pairCount, s);
                            RunFused1FBAndP2General(seq, hk, pairBegin, pairCount, cBegin, 0U, winLen, winLen, (s == 0ULL), isLastSeg, hasInitState, true);
                            if (!isLastSeg) StorePairCkpt(pairCount, s + 1ULL);
                        }
                    }
                    if (hasDht) {
                        LoadPairOptionalState(pairCount, dhtRaw_, seqIdx, hk, pairBegin, true);
                        if (pairCount >= 2U) {
                            for (uint32_t h = 0; h < pairCount; ++h) CastStateUbToBf16Gm(h, MiniDhBf16(h));
                            Fence<AscendC::HardEvent::MTE3_MTE2>();
                            NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_P4);
                        } else {
                            StorePairMiniDh(pairCount);
                        }
                    }
                    HelperRingSim64 ownRing;
                    uint32_t myHelperIdx = 0U;
                    uint32_t myR = 0U;
                    if (helperSave1FB && numSegs > 1ULL) {
                        const uint32_t numH = static_cast<uint32_t>(t_->blockDim - t_->workCount);
                        myHelperIdx = static_cast<uint32_t>(coreIdx_ % numH);
                        myR = static_cast<uint32_t>(coreIdx_ / numH);
                        ownRing.Init(myHelperIdx, t_, cuGm);
                    }
                    for (int64_t s = static_cast<int64_t>(numSegs) - 1; s >= 0; --s) {
                        uint64_t cBegin = 0;
                        uint32_t winLen = 0;
                        GetSegRange64(seq.numChunks, seg, numSegs, static_cast<uint64_t>(s), cBegin, winLen);
                        const bool isLastSeg = (s + 1 == static_cast<int64_t>(numSegs));
                        curSegIsLast_ = isLastSeg;
                        curSegCBegin_ = cBegin;
                        if (!isLastSeg) {
                            if (helperSave1FB && !ownRing.IsLocalSave(myR, s)) {
                                RingStep64 st{};
                                while (ownRing.NextStep(st)) {
                                    if (st.w == static_cast<uint32_t>(coreIdx_) && st.s == s) break;
                                }
                                SyncAivSubBlocks();
                                if (subIdx_ == 0U) {
                                    WriteSyncFlag(32U + static_cast<uint32_t>(coreIdx_), static_cast<uint64_t>(st.relSeq));
                                    WaitSyncFlag(64U + static_cast<uint32_t>(coreIdx_), static_cast<uint64_t>(st.rdySeq));
                                    LoadSegmentLamFromCacheMeta(seq, cBegin, winLen);
                                }
                                SyncAivSubBlocks();
                                NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_P4);
                                ws_.ResolveWinSRBuf(st.dstBuf, myHelperIdx, ownRing.K, ownRing.H, t_, winSRBase_, winSRHeadStride_);
                            } else {
                                if (!cacheWinA4K_) {
                                    RunPass1FAkk(seq, hk, pairBegin, pairCount, cBegin, winLen, true);
                                }
                                if (pairCount == 2U) {
                                    if ((s == 0 && hasInitState) || (s > 0 && !cacheWinA4K_)) {
                                        LoadPairCkpt(2U, static_cast<uint64_t>(s));
                                    }
                                    RunFused1FBAndP2Pair2(seq, hk, pairBegin, cBegin, 0U, winLen, winLen, (s == 0), true, hasInitState, !cacheWinA4K_, cacheWinA4K_ ? 3U : 0U, static_cast<uint64_t>(s));
                                } else if (pairCount == 3U) {
                                    if (s > 0 || hasInitState) {
                                        LoadPairCkpt(3U, static_cast<uint64_t>(s));
                                    }
                                    RunFused1FBAndP2Pair3(seq, hk, pairBegin, cBegin, 0U, winLen, (s == 0), true, hasInitState, true);
                                } else {
                                    LoadPairCkpt(pairCount, static_cast<uint64_t>(s));
                                    RunFused1FBAndP2General(seq, hk, pairBegin, pairCount, cBegin, 0U, winLen, winLen, (s == 0), true, hasInitState, true);
                                }
                            }
                        }
                        const uint32_t numMini = (winLen + 7U) >> 3;
                        for (int32_t m = static_cast<int32_t>(numMini) - 1; m >= 0; --m) {
                            const uint32_t cStart = static_cast<uint32_t>(m) << 3;
                            const uint32_t mLen = (cStart + 8U < winLen) ? 8U : (winLen - cStart);
                            const bool isLastMini = isLastSeg && (m + 1 == static_cast<int32_t>(numMini));
                            RunMiniPass1B(seq, pairCount, cBegin, cStart, mLen);
                            if (pairCount == 2U) {
                                RunMiniBackwardFused<2U>(seq, hk, pairBegin, cBegin, cStart, mLen, isLastMini, hasDht, dhErrCarry, (m > 0 || s > 0), outDh0, dALogAcc, dBiasAcc);
                            } else if (pairCount == 3U) {
                                RunMiniBackwardFused<3U>(seq, hk, pairBegin, cBegin, cStart, mLen, isLastMini, hasDht, dhErrCarry, (m > 0 || s > 0), outDh0, dALogAcc, dBiasAcc);
                            } else {
                                RunPass3(seq, hk, pairBegin, pairCount, cBegin, cStart, mLen, isLastMini, hasDht, dhErrCarry, true, (m > 0 || s > 0), outDh0);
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
        return MakeGm(reinterpret_cast<__gm__ uint32_t *>(wsRaw_ + ws_.constBase + (off - Slot2Off64::CONST_BASE)));
    }
    __aicore__ inline AscendC::GlobalTensor<uint16_t> ConstU16(uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ uint16_t *>(wsRaw_ + ws_.constBase + (off - Slot2Off64::CONST_BASE)));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> ConstBf16(uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.constBase + (off - Slot2Off64::CONST_BASE)));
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
    __aicore__ inline AscendC::GlobalTensor<Bf16> P12Lam16(uint32_t sp, uint32_t h) const
    {
        return P12Bf16(h, sp == 0U ? Slot2Off64::P12_LAM16_0 : Slot2Off64::P12_LAM16_1);
    }
    __aicore__ static inline uint32_t FloatToBits32(float f)
    {
        union { float fv; uint32_t u; } cvt;
        cvt.fv = f;
        return cvt.u;
    }
    __aicore__ inline AscendC::GlobalTensor<float> MiniDh(uint32_t h) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + ws_.scratchBase + Slot2Off64::MINI_DH_BASE + h * Slot2Off64::MINI_DH_STRIDE));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniDhBf16(uint32_t h) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.scratchBase + Slot2Off64::MINI_DH_BASE + h * Slot2Off64::MINI_DH_BF16_STRIDE));
    }
    __aicore__ inline AscendC::GlobalTensor<float> P3StateDotMat(uint32_t h, uint32_t mc) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + ws_.scratchBase + Slot2Off64::P3_SDOT_BASE +
            (static_cast<uint64_t>(h) * 8ULL + mc) * 1024ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P3Lam16(uint32_t h, uint32_t mc) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.scratchBase + Slot2Off64::P3_LAM16_BASE +
            (static_cast<uint64_t>(h) * 8ULL + mc) * 512ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P3KbgBf16(uint32_t s, uint32_t h) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + 32768ULL + s * 65536ULL + h * 32768ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P3QsgBf16(uint32_t s, uint32_t h) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + 32768ULL + s * 65536ULL + h * 32768ULL + 16384ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P3PBf16(uint32_t s, uint32_t h) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + 204800ULL + s * 32768ULL + h * 16384ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P4Fused3Bf16(uint32_t slot, uint64_t off) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + slot * 32768ULL + off));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P3Kbg3Bf16(uint32_t s, uint32_t h) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + 65536ULL + s * 98304ULL + h * 32768ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P3Qsg3Bf16(uint32_t s, uint32_t h) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + 65536ULL + s * 98304ULL + h * 32768ULL + 16384ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> P3P3Bf16(uint32_t s, uint32_t h) const
    {
        const uint64_t base = (s == 0U) ? 262144ULL : Slot2Off64::P3_P_SLOT1_BASE;
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + base + h * 16384ULL));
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
        return MakeGm(reinterpret_cast<__gm__ float *>(
            wsRaw_ + targetScratchBase_ + 327680ULL + (static_cast<uint64_t>(h) * 8ULL + mc) * 256ULL));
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
            wsRaw_ + targetCkptBase_ + (static_cast<uint64_t>(h) * ws_.maxCkpt + s) * ws_.stateBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniKK(uint32_t kkSlot, uint32_t mc) const
    {
        const uint64_t off = (kkSlot == 0U) ? ws_.offMiniKK0 : ws_.offMiniKK1;
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.sharedBase + off + mc * ws_.chunkMatBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> LbotBf16(uint32_t h, uint32_t kkSlot, uint32_t j) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.lbotBase + ((static_cast<uint64_t>(h) * 2ULL + kkSlot) * 8ULL + j) * 2048ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> TmpABf16(uint32_t kkSlot, uint32_t h, uint32_t j) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.tmpABase + ((static_cast<uint64_t>(kkSlot) * 2ULL + h) * 8ULL + j) * 4096ULL));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniQK(uint32_t mc) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.sharedBase + ws_.offMiniQK + mc * ws_.chunkMatBf16Stride));
    }
    __aicore__ inline uint64_t HeadBase(uint32_t h) const
    {
        return targetHeadsBase_ + static_cast<uint64_t>(h) * ws_.headSlotBytes;
    }
    __aicore__ inline uint64_t WinSRBase(uint32_t h) const
    {
        return winSRBase_ + static_cast<uint64_t>(h) * winSRHeadStride_;
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinS(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + WinSRBase(h) + ws_.offHeadS + c * ws_.stateBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinR(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + WinSRBase(h) + ws_.offHeadR + c * ws_.chunkVStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinPRDOR(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + WinSRBase(h) + ws_.offHeadPRDOR + c * ws_.chunkPRDORStride));
    }
    __aicore__ inline AscendC::GlobalTensor<uint64_t> SyncFlagGm(uint32_t slot) const
    {
        return MakeGm(reinterpret_cast<__gm__ uint64_t *>(wsRaw_ + ws_.syncFlagsBase + static_cast<uint64_t>(slot) * 64ULL));
    }
    __aicore__ __attribute__((noinline)) void ZeroSyncFlags()
    {
        auto zBuf = UbSlice<uint32_t>(UB_MAT64_0);
        AscendC::Duplicate(zBuf, 0U, 64ULL, 32, 1, 8); // 2048 u32 = 8192 B
        Fence<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(MakeGm(reinterpret_cast<__gm__ uint32_t *>(wsRaw_ + ws_.syncFlagsBase)), zBuf, 2048U);
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }
    __aicore__ inline void WriteSyncFlag(uint32_t slot, uint64_t val)
    {
        auto fBuf = UbSlice<uint64_t>(UB_AUX_SCAT);
        Fence<AscendC::HardEvent::MTE3_S>();
        fBuf.SetValue(0U, val);
        for (uint32_t k = 1U; k < 8U; ++k) fBuf.SetValue(k, 0ULL);
        Fence<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopy(SyncFlagGm(slot), fBuf, 8U);
        Fence<AscendC::HardEvent::MTE3_S>();
    }
    __aicore__ inline void WaitSyncFlag(uint32_t slot, uint64_t targetVal)
    {
        auto gm = SyncFlagGm(slot);
        while (true) {
            AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(gm);
            if (gm.GetValue(0U) >= targetVal) break;
        }
    }
    __aicore__ __attribute__((noinline)) void LoadSegmentLamFromCacheMeta(
        const SeqMeta &seq, uint64_t cBegin, uint32_t winLen)
    {
        auto gmBuf = UbSlice<float>(UB_MAT64_0);
        SyncBeforeMte2();
        for (uint32_t c = 0U; c < winLen; ++c) {
            AscendC::DataCopy(gmBuf[c * 128U],       CacheMeta4(0U, cBegin + c)[MetaRow::GAMMA * BT], BT);
            AscendC::DataCopy(gmBuf[c * 128U + 64U], CacheMeta4(1U, cBegin + c)[MetaRow::GAMMA * BT], BT);
        }
        Fence<AscendC::HardEvent::MTE2_S>();
        for (uint32_t c = 0U; c < winLen; ++c) {
            const uint64_t tok = (cBegin + c) * BT;
            const uint32_t vt = (seq.seqLen - tok < BT) ? static_cast<uint32_t>(seq.seqLen - tok) : BT;
            SetLam(0U, c, (vt > 0U) ? gmBuf[c * 128U].GetValue(vt - 1U) : 1.0f);
            SetLam(1U, c, (vt > 0U) ? gmBuf[c * 128U + 64U].GetValue(vt - 1U) : 1.0f);
        }
        Fence<AscendC::HardEvent::S_V>();
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> WinA(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadA + c * ws_.chunkMatBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> WinMeta(uint32_t h, uint32_t c) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + HeadBase(h) + ws_.offHeadMeta + c * ws_.chunkMetaStride));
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
        return CacheMeta4(h, curSegCBegin_ + c);
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniUP(uint32_t h, uint32_t mc) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadPSDOS + mc * ws_.chunkPSDOSStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniM(uint32_t h, uint32_t mc) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadPSDOS + mc * ws_.chunkPSDOSStride + ws_.chunkVStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniWM(uint32_t h, uint32_t mc) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadWM + mc * ws_.chunkKStride));
    }
    __aicore__ inline AscendC::GlobalTensor<Bf16> MiniD(uint32_t h, uint32_t mc) const
    {
        return MakeGm(reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadD + mc * ws_.chunkMatBf16Stride));
    }
    __aicore__ inline AscendC::GlobalTensor<float> MiniSD(uint32_t h, uint32_t mc) const
    {
        return MakeGm(reinterpret_cast<__gm__ float *>(wsRaw_ + HeadBase(h) + ws_.offHeadSD + mc * ws_.chunkSdStride));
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
        // Hillis-Steele suffix scan shifts d = 1, 2, 4, 8, 16, 32 (zero sentinel at index 64 -> byte 256!)
        Fence<AscendC::HardEvent::V_S>();
        constexpr uint32_t kShifts[6] = {1U, 2U, 4U, 8U, 16U, 32U};
        for (uint32_t st = 0; st < 6U; ++st) {
            const uint32_t d = kShifts[st];
            for (uint32_t i = 0; i < BT; ++i) {
                offs.SetValue(st * 64U + i, (i + d < BT) ? ((i + d) * 4U) : 256U);
            }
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
        auto scanOffs = UbSlice<uint32_t>(181760U);
        auto scanBuf  = UbSlice<float>(UB_MAT64_0 + 2048);
        auto scanTmp  = UbSlice<float>(UB_MAT64_0 + 3584);
        auto rawG     = UbSlice<float>(UB_MAT64_2);
        auto rawB     = UbSlice<float>(UB_MAT64_2)[256];
        auto gOffUb   = UbSlice<uint32_t>(183296U);
        auto bOffUb   = UbSlice<uint32_t>(183552U);
        auto cOffUb   = UbSlice<uint32_t>(183808U);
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
        uint64_t cBegin, uint32_t metaBaseC, uint32_t winLen, bool fullMeta, bool pairLoadM,
        bool offsetsReady = false)
    {
        if constexpr (std::is_same_v<GateT, BetaT>) {
            const bool needFullMeta = fullMeta && ((t_->flags & FLAG_OUT_DA_LOG) != 0ULL);
            const uint32_t metaCopyFloats = needFullMeta ? (8U * BT) : (4U * BT);
            // SPRINT V104B: Cache scanOffs + gOffUb/bOffUb/cOffUb in 181760..184064 across 8-chunk blocks!
            auto scanOffs = UbSlice<uint32_t>(181760U);
            auto scanBuf  = UbSlice<float>(UB_MAT64_0 + 2048);
            auto scanTmp  = UbSlice<float>(UB_MAT64_0 + 3584);
            auto gOffUb   = UbSlice<uint32_t>(183296U);
            auto bOffUb   = UbSlice<uint32_t>(183552U);
            auto cOffUb   = UbSlice<uint32_t>(183808U);
            auto metaPing = UbSlice<float>(UB_MAT64_4);

            const uint32_t hv32 = static_cast<uint32_t>(t_->hv);
            const uint32_t hv0_32 = static_cast<uint32_t>(hv0);
            constexpr uint32_t elemB = static_cast<uint32_t>(sizeof(GateT));
            const uint32_t chunkRowBytes = pairLoadM ? (BT * DMA_BLOCK_BYTES) : (BT * hv32 * elemB);
            const bool useBatched4 = std::is_same_v<GateT, float> && !needFullMeta && (winLen >= 1U) && (winLen <= 8U) &&
                                     (chunkRowBytes <= 4096U) && (seq.seqLen >= (cBegin + winLen) * BT);
            if (!offsetsReady) {
                SyncBeforeMte2();
                AscendC::DataCopy(scanOffs, ConstU32(Slot2Off64::CONST_PREFIX_OFFS), 384);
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
            }
            if (!useBatched4) {
                VecDupF32(scanBuf[64],  0.0f, 64);
                VecDupF32(scanBuf[192], 0.0f, 64);
                VecDupF32(scanBuf[320], 0.0f, 64);
                if (needFullMeta) {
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

            // SPRINT V54/V61/V77/V104B: Contiguous 1-DMA 4-chunk batched PrepareWindowMeta for ALL !outDALog cases!
            if constexpr (std::is_same_v<GateT, float>) {
                if (useBatched4) {
                    const uint32_t cStartSub = (subIdx_ == 0U) ? 0U : 4U;
                    const uint32_t nSteps =
                        (subIdx_ == 0U) ? ((winLen < 4U) ? winLen : 4U)
                                        : ((winLen > 4U) ? (winLen - 4U) : 0U);
                    const uint32_t nVec = nSteps * pairCount;
                    if (nVec > 0U) {
                        auto sbAll = UbSlice<float>(UB_MAT64_0 + 2048U);  // up to 12 x 128 f32 = 6144 B
                        auto stAll = UbSlice<float>(UB_MAT64_0 + 8192U);  // up to 12 x 64 f32 = 3072 B
                        auto metaAll = UbSlice<float>(UB_MAT64_4);        // up to 12 x 256 f32 = 12288 B
                        if (offsetsReady) {
                            SyncBeforeMte2();
                        }
                        const uint64_t tok0 = (cBegin + cStartSub) * BT;
                        const uint64_t baseOff0 = (seq.batch * t_->seqLen + seq.seqStart + tok0) * t_->hv;
                        auto gDst0 = UbSlice<float>(UB_MAT64_1);
                        auto bDst0 = UbSlice<float>(UB_MAT64_3);
                        if (pairLoadM) {
                            AscendC::DataCopyExtParams cpP{
                                static_cast<uint16_t>(nSteps * BT), static_cast<uint32_t>(pairCount * sizeof(float)),
                                static_cast<uint32_t>((t_->hv - pairCount) * sizeof(float)), 0, 0};
                            AscendC::DataCopyPadExtParams<float> pad0{false, 0, 0, 0.0f};
                            AscendC::DataCopyPad(gDst0, MakeGm(reinterpret_cast<__gm__ float *>(gRaw_))[baseOff0 + hv0], cpP, pad0);
                            AscendC::DataCopyPad(bDst0, MakeGm(reinterpret_cast<__gm__ float *>(betaRaw_))[baseOff0 + hv0], cpP, pad0);
                        } else {
                            AscendC::DataCopy(gDst0, MakeGm(reinterpret_cast<__gm__ float *>(gRaw_))[baseOff0], nSteps * BT * hv32);
                            AscendC::DataCopy(bDst0, MakeGm(reinterpret_cast<__gm__ float *>(betaRaw_))[baseOff0], nSteps * BT * hv32);
                        }
                        AscendC::Duplicate(sbAll[64], 0.0f, 64, static_cast<uint8_t>(nVec), 1, 16);
                        Fence<AscendC::HardEvent::MTE2_V>();
                        AscendC::PipeBarrier<PIPE_V>();

                        for (uint32_t stp = 0; stp < nSteps; ++stp) {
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
                        for (uint32_t stp = 0; stp < nSteps; ++stp) {
                            const uint32_t c = cStartSub + stp;
                            for (uint32_t h = 0; h < pairCount; ++h) {
                                const uint32_t v = stp * pairCount + h;
                                AscendC::DataCopy(WinMeta1FA(h, metaBaseC + c), metaAll[v * 256U], 4U * BT);
                            }
                        }
                        Fence<AscendC::HardEvent::MTE3_V>();
                        Fence<AscendC::HardEvent::MTE3_MTE2>();
                    }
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
                    if (needFullMeta) {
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
        uint64_t cBegin, uint32_t metaBaseC, uint32_t winLen, bool fullMeta, bool offsetsReady = false)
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
                PrepareWindowMetaFast(seq, hk * t_->groupSize + pairBegin, pairCount, cBegin, metaBaseC, winLen,
                                      fullMeta, pairLoadM, offsetsReady);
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

    // ---- PASS 1F-A: Unified 1..8-Chunk Batched 32x32 GJ + Lbot (handles ALL full & tail varlen blocks!) ----
    // SPRINT V55/V56/V77: Reuses MiniKK_diag & MiniKK_bot across h=0..pairCount-1 AND eliminates 10x slower scalar tail loop!
    __aicore__ __attribute__((noinline)) void RunPass1FAkkBlockHead(
        const SeqMeta &seq, uint64_t cBegin, uint32_t c0, uint32_t nBlk,
        uint32_t kkSlot, uint32_t h, uint32_t metaBase, uint32_t winABase, bool reuseKk = false,
        bool skipTrailingMte2Fence = false, bool directCacheA = false)
    {
        // SPRINT V97A: Pure 256B BG01 (0 mod 512) vs BG23 (256 mod 512) anti-phase alignment!
        auto kk32      = UbSlice<float>(UB_FREE_BASE);              // 12800 (  0 mod 512, 32 KiB)
        auto lT32      = UbSlice<float>(UB_FREE_BASE + 33024U);     // 45824 (256 mod 512, 32 KiB)
        auto a32       = UbSlice<float>(UB_FREE_BASE + 65792U);     // 78592 (256 mod 512, 32 KiB)
        auto aBfBase   = UbSlice<Bf16>(UB_FREE_BASE + 98816U);      // 111616 (  0 mod 512, 16 KiB)
        auto brc0      = UbSlice<float>(UB_FREE_BASE + 115200U);    // 128000 (  0 mod 512,  8 KiB)
        auto kkBotBf   = UbSlice<Bf16>(UB_FREE_BASE + 123392U);     // 136192 (  0 mod 512,  8 KiB)
        auto meta8     = UbSlice<float>(UB_FREE_BASE + 131584U);    // 144384 (  0 mod 512,  8 KiB)
        auto kkCacheBf = UbSlice<Bf16>(UB_FREE_BASE + 140032U);     // 152832 (256 mod 512, 16 KiB)
        auto strictU32 = UbSlice<float>(UB_FREE_BASE + 156672U);    // 169472 (  0 mod 512,  4 KiB)
        auto lBotOutBf = UbSlice<Bf16>(UB_FREE_BASE + 160768U);     // 173568 (  0 mod 512,  8 KiB -> ends 181760!)
        auto topBase   = UbSlice<Bf16>(UB_FREE_BASE);               // 32 KiB aliases kk32 AFTER GJ!

        const uint32_t blkOff = subIdx_ * HBT;
        const uint32_t l10RowOff = subIdx_ * 16U;
        const uint8_t kkReps = static_cast<uint8_t>(nBlk << 4);  // nBlk * 16 reps (1024 floats/chunk)
        const uint8_t botReps = static_cast<uint8_t>(nBlk << 3); // nBlk * 8 reps (512 floats/chunk)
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

        const uint64_t lastTok = (cBegin + c0 + nBlk - 1U) * BT;
        const uint32_t lastVt = (seq.seqLen - lastTok < BT) ? static_cast<uint32_t>(seq.seqLen - lastTok) : BT;

        if (reuseKk) {
            Fence<AscendC::HardEvent::V_MTE2>();
        } else {
            SyncBeforeMte2();
        }
        for (uint32_t j = 0; j < nBlk; ++j) {
            const uint32_t mc = metaBase + j;
            if (!reuseKk) {
                AscendC::DataCopyPad(kkCacheBf[j * 1024U], MiniKK(kkSlot, j)[blkOff * BT + blkOff], cpKK32, padB);
            }
            AscendC::DataCopy(meta8[j * 64U], WinMeta1FA(h, mc)[MetaRow::G_CUMSUM * BT], BT);
            AscendC::DataCopy(meta8[512U + j * 64U], WinMeta1FA(h, mc)[MetaRow::BETA_EFF * BT], BT);
        }
        Fence<AscendC::HardEvent::MTE2_V>();
        VecCastBf16ToF32R(kk32, kkCacheBf, kkReps);
        VecMulsF32R(meta8[1024U], meta8, -1.0f, static_cast<uint8_t>(nBlk));
        VecMulsF32R(meta8[1536U], meta8[512U], -1.0f, static_cast<uint8_t>(nBlk));
        if (nBlk < 8U) {
            VecDupF32(lT32[nBlk * 1024U], 0.0f, (8U - nBlk) * 1024U);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < nBlk; ++j) {
            AscendC::Brcb(brc0[j * 256U], meta8[1024U + j * 64U + blkOff], 4, {1, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < nBlk; ++j) {
            AscendC::Add(lT32[j * 1024U], meta8[j * 64U + blkOff], brc0[j * 256U], HBT, HBT, {1, 1, 0, 4, 0, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(lT32, lT32, 80.0f, 64ULL, kkReps, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(lT32, lT32, 64ULL, kkReps, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < nBlk; ++j) {
            VecMulF32R(lT32[j * 1024U], lT32[j * 1024U], strictU32, 16);
        }
        AscendC::PipeBarrier<PIPE_V>();
        VecMulF32R(lT32, lT32, kk32, kkReps);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < nBlk; ++j) {
            AscendC::Mul(lT32[j * 1024U], lT32[j * 1024U], meta8[1536U + j * 64U + blkOff], HBT, HBT, {1, 1, 1, 4, 4, 0});
        }
        AscendC::Duplicate(a32, 0.0f, 64ULL, 128, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();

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
        VecCastF32ToBf16R(aBfBase, lT32, kkReps);

        if (lastVt < BT) {
            const uint32_t lastHalf =
                (lastVt > blkOff) ? ((lastVt - blkOff < HBT) ? (lastVt - blkOff) : HBT) : 0U;
            if (lastHalf < HBT) {
                AscendC::PipeBarrier<PIPE_V>();
                VecDupBf16(aBfBase[(nBlk - 1U) * 1024U + lastHalf * HBT], Bf16(0), (HBT - lastHalf) * HBT);
            }
        }

        if (directCacheA) {
            Fence<AscendC::HardEvent::V_MTE3>();
            const uint32_t tmpOff = subIdx_ * 1024U;
            for (uint32_t j = 0; j < nBlk; ++j) {
                AscendC::DataCopy(TmpABf16(kkSlot, h, j)[tmpOff], aBfBase[j * 1024U], 1024U);
            }
        } else if (subIdx_ == 0U) {
            AscendC::Duplicate(topBase, Bf16(0), 128ULL, static_cast<uint8_t>(nBlk << 4), 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < nBlk; ++j) {
                AscendC::Copy(topBase[j * 2048U], aBfBase[j * 1024U], HBT, HBT, {1, 1, 4, 2});
            }
            Fence<AscendC::HardEvent::V_MTE3>();
            for (uint32_t j = 0; j < nBlk; ++j) {
                AscendC::DataCopy(WinA(h, winABase + j), topBase[j * 2048U], HBT * BT);
            }
        } else {
            Fence<AscendC::HardEvent::V_MTE3>();
            for (uint32_t j = 0; j < nBlk; ++j) {
                AscendC::DataCopyPad(WinA(h, winABase + j)[HBT * BT + HBT], aBfBase[j * 1024U], cpA11);
            }
        }

        // Batched -L_bot overlapped 100% with WinA MTE3 DMA (MiniKK_bot cached across h=0..pairCount-1!)
        if (!reuseKk) {
            for (uint32_t j = 0; j < nBlk; ++j) {
                AscendC::DataCopyPad(kkBotBf[j * 512U], MiniKK(kkSlot, j)[(HBT + l10RowOff) * BT], cpKK16, padB);
            }
            Fence<AscendC::HardEvent::MTE2_V>();
        }
        VecCastBf16ToF32R(a32, kkBotBf, botReps);
        for (uint32_t j = 0; j < nBlk; ++j) {
            AscendC::Brcb(brc0[j * 128U], meta8[j * 64U + HBT + l10RowOff], 2, {1, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < nBlk; ++j) {
            AscendC::Add(lT32[j * 512U], meta8[1024U + j * 64U], brc0[j * 128U], HBT, 16, {1, 1, 0, 4, 0, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(lT32, lT32, 80.0f, 64ULL, botReps, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(lT32, lT32, 64ULL, botReps, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        VecMulF32R(lT32, lT32, a32, botReps);
        for (uint32_t j = 0; j < nBlk; ++j) {
            AscendC::Brcb(brc0[j * 128U], meta8[1536U + j * 64U + HBT + l10RowOff], 2, {1, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < nBlk; ++j) {
            AscendC::Mul(lT32[j * 512U], lT32[j * 512U], brc0[j * 128U], HBT, 16, {1, 1, 0, 4, 4, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();
        VecCastF32ToBf16R(lBotOutBf, lT32, botReps);
        if (lastVt < BT) {
            const uint32_t validLbot =
                (lastVt > HBT + l10RowOff)
                    ? ((lastVt - (HBT + l10RowOff) < 16U) ? (lastVt - (HBT + l10RowOff)) : 16U)
                    : 0U;
            if (validLbot < 16U) {
                AscendC::PipeBarrier<PIPE_V>();
                VecDupBf16(lBotOutBf[(nBlk - 1U) * 512U + validLbot * HBT], Bf16(0), (16U - validLbot) * HBT);
            }
        }
        Fence<AscendC::HardEvent::V_MTE3>();
        for (uint32_t j = 0; j < nBlk; ++j) {
            AscendC::DataCopy(LbotBf16(h, kkSlot, j)[l10RowOff * HBT], lBotOutBf[j * 512U], 512U);
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        if (!skipTrailingMte2Fence) {
            Fence<AscendC::HardEvent::MTE3_MTE2>();
        }
    }

    // ---- PASS 1F-A: Block-Overlapped PrepareWindowMeta + Unified Batched 1..8-Chunk 32x32 GJ ----
    __aicore__ __attribute__((noinline)) void RunPass1FAkk(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t winLen, bool fullMeta, uint32_t dstBaseC = 0U)
    {
        auto aBfBase   = UbSlice<Bf16>(UB_FREE_BASE + 98816U);
        auto strictU32 = UbSlice<float>(UB_FREE_BASE + 156672U);
        auto flipOff   = UbSlice<uint32_t>(UB_CACHE_FLIP);
        auto maskSL    = UbSlice<uint16_t>(UB_CACHE_MSL);
        auto maskSU    = UbSlice<uint16_t>(UB_CACHE_AUX);

        SyncBeforeMte2();
        AscendC::DataCopy(aBfBase, ConstBf16(Slot2Off64::CONST_EYE64_BF16)[HBT * HBT], HBT * HBT);
        if (cacheWinA4K_) {
            AscendC::DataCopy(flipOff, ConstU32(Slot2Off64::CONST_FLIP32_OFFS), HBT * HBT);
            AscendC::DataCopy(maskSL,  ConstU16(Slot2Off64::CONST_MASKSL32_U16), HBT * HBT);
            AscendC::DataCopy(maskSU,  ConstU16(Slot2Off64::CONST_MASKSU32_U16), HBT * HBT);
        }
        Fence<AscendC::HardEvent::MTE2_V>();
        VecCastBf16ToF32R(strictU32, aBfBase, 16);
        AscendC::PipeBarrier<PIPE_V>();

        uint32_t step = 0U;
        for (uint32_t c0 = 0; c0 < winLen; c0 += 8U) {
            const uint32_t kkSlot = (c0 >> 3) & 1U;
            const uint32_t cEnd = (c0 + 8U < winLen) ? (c0 + 8U) : winLen;
            const uint32_t nBlk = cEnd - c0;
            const uint32_t gc0 = dstBaseC + c0;
            PrepareWindowMeta(seq, hk, pairBegin, pairCount, cBegin + c0, gc0, nBlk,
                              fullMeta && !cacheWinA4K_, (c0 > 0U));
            WaitCross(kkSlot == 0U ? FLAG_AIC_TO_AIV_0 : FLAG_AIC_TO_AIV_1);

            for (uint32_t h = 0; h < pairCount; ++h) {
                RunPass1FAkkBlockHead(seq, cBegin, c0, nBlk, kkSlot, h, gc0, gc0, (h > 0U),
                                      (h + 1U < pairCount), cacheWinA4K_);
                NotifyCross<PIPE_MTE3>(FlagAivToAic(step & 1U));
                ++step;
            }
            if (cacheWinA4K_) {
                SyncAivSubBlocks();
                auto tmpIn   = UbSlice<uint16_t>(UB_FREE_BASE);
                auto rotOut  = UbSlice<uint16_t>(UB_FREE_BASE + 33024U);
                auto packOut = UbSlice<uint16_t>(UB_FREE_BASE + 49408U);
                SyncBeforeMte2();
                AscendC::DataCopy(tmpIn.template ReinterpretCast<Bf16>(), TmpABf16(kkSlot, subIdx_, 0U), nBlk * 2048U);
                Fence<AscendC::HardEvent::MTE2_V>();
                for (uint32_t j = 0; j < nBlk; ++j) {
                    AscendC::Gather(rotOut[j * 1024U], tmpIn[j * 2048U + 1024U], flipOff, 0U, HBT * HBT);
                    AscendC::And(packOut[j * 1024U], tmpIn[j * 2048U], maskSL, 128ULL, 8, {1, 1, 1, 8, 8, 8});
                }
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t j = 0; j < nBlk; ++j) {
                    AscendC::And(rotOut[j * 1024U], rotOut[j * 1024U], maskSU, 128ULL, 8, {1, 1, 1, 8, 8, 8});
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Or(packOut, packOut, rotOut, 128ULL, static_cast<uint8_t>(nBlk << 3), {1, 1, 1, 8, 8, 8});
                Fence<AscendC::HardEvent::V_MTE3>();
                for (uint32_t j = 0; j < nBlk; ++j) {
                    AscendC::DataCopy(CacheA(subIdx_, cBegin + c0 + j),
                                      packOut[j * 1024U].template ReinterpretCast<Bf16>(), 1024U);
                }
                Fence<AscendC::HardEvent::MTE3_V>();
                Fence<AscendC::HardEvent::MTE3_MTE2>();
            }
        }
        SyncAivSubBlocks();
    }

    // ---- SPRINT V121: General Multi-Core Cooperative Pass0+1FA + Direct CacheA/CacheMeta4! ----
    __aicore__ __attribute__((noinline)) void RunCoopPass1FA(AscendC::GlobalTensor<int64_t> &cuGm)
    {
        auto aBfBase   = UbSlice<Bf16>(UB_FREE_BASE + 98816U);
        auto strictU32 = UbSlice<float>(UB_FREE_BASE + 156672U);
        auto flipOff   = UbSlice<uint32_t>(UB_CACHE_FLIP);
        auto maskSL    = UbSlice<uint16_t>(UB_CACHE_MSL);
        auto maskSU    = UbSlice<uint16_t>(UB_CACHE_AUX);

        SyncBeforeMte2();
        AscendC::DataCopy(aBfBase, ConstBf16(Slot2Off64::CONST_EYE64_BF16)[HBT * HBT], HBT * HBT);
        AscendC::DataCopy(flipOff, ConstU32(Slot2Off64::CONST_FLIP32_OFFS), HBT * HBT);
        AscendC::DataCopy(maskSL,  ConstU16(Slot2Off64::CONST_MASKSL32_U16), HBT * HBT);
        AscendC::DataCopy(maskSU,  ConstU16(Slot2Off64::CONST_MASKSU32_U16), HBT * HBT);
        Fence<AscendC::HardEvent::MTE2_V>();
        VecCastBf16ToF32R(strictU32, aBfBase, 16);
        AscendC::PipeBarrier<PIPE_V>();

        CoopBlockIter64 iter;
        iter.Init(coreIdx_, t_, cuGm);
        CoopBlock64 blk{};
        uint32_t kkSlot = 0U;
        uint32_t step = 0U;
        bool firstBlk = true;
        uint64_t prevHk = ~0ULL;
        while (iter.Next(blk)) {
            const SeqMeta seq = ResolveSeq64(blk.seqIdx, t_, cuGm);
            targetHeadsBase_ = static_cast<uint64_t>(blk.w) * t_->coreStrideBytes + t_->ckptBytes + t_->winSBytes;
            curSegIsLast_ = blk.isLastSegBlk;
            curSegCBegin_ = blk.segCBegin;

            PrepareWindowMeta(seq, blk.hk, 0ULL, 2U, blk.cGlobal0, blk.localDstC0, blk.nBlk, false,
                              (!firstBlk && blk.hk == prevHk));
            prevHk = blk.hk;
            WaitCross(kkSlot == 0U ? FLAG_AIC_TO_AIV_0 : FLAG_AIC_TO_AIV_1);

            for (uint32_t h = 0; h < 2U; ++h) {
                RunPass1FAkkBlockHead(seq, blk.segCBegin, blk.localDstC0, blk.nBlk, kkSlot, h,
                                      blk.localDstC0, blk.localDstC0, (h > 0U), (h == 0U), !blk.isLastSegBlk);
                NotifyCross<PIPE_MTE3>(FlagAivToAic(step & 1U));
                ++step;
            }
            if (!blk.isLastSegBlk) {
                // Pack A_00 (lower) | rot180(A_11 lower) -> CacheA(subIdx_, c)[0..1023] overlapped 100% with Cube A_10!
                SyncAivSubBlocks();
                auto tmpIn   = UbSlice<uint16_t>(UB_FREE_BASE);             // 32 KiB (0 mod 512)
                auto rotOut  = UbSlice<uint16_t>(UB_FREE_BASE + 33024U);    // 16 KiB (256 mod 512)
                auto packOut = UbSlice<uint16_t>(UB_FREE_BASE + 49408U);    // 16 KiB (256 mod 512)
                SyncBeforeMte2();
                AscendC::DataCopy(tmpIn.template ReinterpretCast<Bf16>(), TmpABf16(kkSlot, subIdx_, 0U), blk.nBlk * 2048U);
                Fence<AscendC::HardEvent::MTE2_V>();
                for (uint32_t j = 0; j < blk.nBlk; ++j) {
                    AscendC::Gather(rotOut[j * 1024U], tmpIn[j * 2048U + 1024U], flipOff, 0U, HBT * HBT);
                    AscendC::And(packOut[j * 1024U], tmpIn[j * 2048U], maskSL, 128ULL, 8, {1, 1, 1, 8, 8, 8});
                }
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t j = 0; j < blk.nBlk; ++j) {
                    AscendC::And(rotOut[j * 1024U], rotOut[j * 1024U], maskSU, 128ULL, 8, {1, 1, 1, 8, 8, 8});
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Or(packOut, packOut, rotOut, 128ULL, static_cast<uint8_t>(blk.nBlk << 3), {1, 1, 1, 8, 8, 8});
                Fence<AscendC::HardEvent::V_MTE3>();
                for (uint32_t j = 0; j < blk.nBlk; ++j) {
                    AscendC::DataCopy(CacheA(subIdx_, blk.cGlobal0 + j),
                                      packOut[j * 1024U].template ReinterpretCast<Bf16>(), 1024U);
                }
                Fence<AscendC::HardEvent::MTE3_V>();
                Fence<AscendC::HardEvent::MTE3_MTE2>();
            }
            kkSlot ^= 1U;
            firstBlk = false;
        }
        SyncAivSubBlocks();
        targetHeadsBase_ = ws_.headsBase;
        AscendC::SyncAll<false>();
        WaitCross(FLAG_AIC_TO_AIV_PRPS_0);
    }

    // ---- SPRINT V84: Full Double-Buffered 1FB Producer for Cube-L1 Resident S Recurrence (pairCount == 2)! ----
    // 2 completely disjoint UB banks (sp = j & 1): prefetches chunk j+1 cold HBM V/K/WinA/CacheA/Meta
    // 100% overlapped with chunk j vector compute & MTE3 -> ZERO MTE2 stall, ZERO MTE3 stall!
    __aicore__ inline void Issue1FBLoadPair2(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint64_t cBegin, uint32_t c, uint32_t sp, bool skipAbg, bool noL2V, uint32_t cacheMode, bool saveAllWinS)
    {
        const uint32_t h = subIdx_;
        const uint32_t hOther = h ^ 1U;
        const uint64_t hv = hk * t_->groupSize + pairBegin + h;
        const uint64_t chunkTok = (cBegin + c) * BT;
        const uint32_t validTokens =
            (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
        const bool loadV = !directV_;
        const bool loadK = !directV_;

        const uint32_t bankBase = (sp == 0U) ? 45824U : 91392U; // 256 mod 512 (pure BG23 anti-phase vs workF=12800!)
        auto vBuf   = UbSlice<Bf16>(bankBase);
        auto kBuf   = UbSlice<Bf16>(bankBase + 16384U);
        auto aBf    = UbSlice<Bf16>(bankBase + 32768U);
        auto packIn = UbSlice<Bf16>(bankBase + 40960U);
        auto metaB  = UbSlice<float>(UB_META + sp * 1024U);
        auto gmOth  = UbSlice<float>(UB_AUX_1 + sp * 256U);

        if (validTokens < BT && (loadV || loadK)) {
            if (loadV) VecDupBf16(vBuf, Bf16(0), BT * VD);
            if (loadK) VecDupBf16(kBuf, Bf16(0), BT * KD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sp);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(sp);
        }
        AscendC::DataCopy(metaB, WinMeta1FA(h, c), 4U * BT);
        AscendC::DataCopy(gmOth, WinMeta1FA(hOther, c)[MetaRow::GAMMA * BT], BT);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(sp);
        if (cacheMode == 2U || cacheMode == 3U) {
            AscendC::DataCopy(packIn, CacheA(h, cBegin + c), 2U * HBT * HBT);
        } else if (directV_ || !skipAbg || cacheMode == 1U) {
            AscendC::DataCopy(aBf, WinA(h, c), BT * BT);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(sp);
        if (validTokens > 0U) {
            if (loadV) {
                IssueStridedBf16Rows(vBuf, vRaw_, noL2V, t_->vOffset, t_->vBatchStride,
                                     t_->vTokenStride, t_->vHeadStride,
                                     seq.batch, seq.seqStart + chunkTok, hv, validTokens);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2U + sp);
            }
            if (loadK) {
                IssueStridedBf16Rows(kBuf, kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride,
                                     t_->kTokenStride, t_->kHeadStride,
                                     seq.batch, seq.seqStart + chunkTok, hk, validTokens);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4U + sp);
            }
        }
    }

    __aicore__ __attribute__((noinline)) void RunFused1FBAndP2Pair2(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, uint32_t winLen,
        bool isFirstSeg, bool saveAllWinS, bool hasInitState, bool waitWinA,
        uint32_t cacheMode = 0U, uint64_t segIdx = 0ULL)
    {
        (void)winLen;
        if (mLen == 0U) return;
        constexpr uint32_t stElems = 64U * VD;
        const uint32_t stOff = subIdx_ * stElems;
        const uint32_t h = subIdx_;
        const uint32_t hOther = h ^ 1U;
        const bool noL2V = (!saveAllWinS) && disableL2VDO_;
        const bool skipWS0 = (isFirstSeg && cStart == 0U && !hasInitState);
        const bool loadFromCkpt = cacheWinA4K_ && !isFirstSeg;

        auto workF = UbSlice<float>(UB_STATE_0); // 32 KiB at 12800 (0 mod 512 -> anti-phase vs 384 mod 512 banks!)
        auto dsBf0 = UbSlice<Bf16>(140000U);     // temp only for initial WinS(0) handoff
        auto dsBf1 = UbSlice<Bf16>(156576U);

        // Pre-zero 2x512B lam16 ping-pong buffers ONCE per segment!
        VecDupBf16(UbSlice<Bf16>(UB_AUX_SCAT), Bf16(0), 512U);
        AscendC::PipeBarrier<PIPE_V>();

        if (waitWinA) WaitCross(FLAG_AIC_TO_AIV_PRPS_0);

        // One-time initial S_0 / S_1 handoff (ONCE per segment, ZERO per-chunk S traffic!)
        if (skipWS0) {
            if (saveAllWinS && cStart == 0U) {
                VecDupBf16(dsBf0, Bf16(0), stElems);
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(WinS(0U, 0U)[stOff], dsBf0, stElems);
                AscendC::DataCopy(WinS(1U, 0U)[stOff], dsBf0, stElems);
                Fence<AscendC::HardEvent::MTE3_V>();
            }
        } else if (loadFromCkpt) {
            if (saveAllWinS && cStart == 0U) {
                SyncBeforeMte2();
                AscendC::DataCopy(dsBf0, CkptSBf16(0U, segIdx)[stOff], stElems);
                AscendC::DataCopy(dsBf1, CkptSBf16(1U, segIdx)[stOff], stElems);
                Fence<AscendC::HardEvent::MTE2_MTE3>();
                AscendC::DataCopy(WinS(0U, 0U)[stOff], dsBf0, stElems);
                AscendC::DataCopy(WinS(1U, 0U)[stOff], dsBf1, stElems);
                Fence<AscendC::HardEvent::MTE3_V>();
            }
        } else {
            VecCastF32ToBf16(dsBf0, StateUb(0U), stElems);
            VecCastF32ToBf16(dsBf1, StateUb(1U), stElems);
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(WinS(0U, 0U)[stOff], dsBf0, stElems);
            AscendC::DataCopy(WinS(1U, 0U)[stOff], dsBf1, stElems);
            NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_P4);
            Fence<AscendC::HardEvent::MTE3_V>();
        }

        if (cacheMode >= 1U) {
            SyncBeforeMte2();
            AscendC::DataCopy(UbSlice<uint32_t>(UB_CACHE_FLIP), ConstU32(Slot2Off64::CONST_FLIP32_OFFS), HBT * HBT);
            AscendC::DataCopy(UbSlice<uint16_t>(UB_CACHE_MSL),  ConstU16(Slot2Off64::CONST_MASKSL32_U16), HBT * HBT);
            AscendC::DataCopy(UbSlice<uint16_t>(UB_CACHE_AUX),
                              ConstU16(cacheMode == 1U ? Slot2Off64::CONST_MASKSU32_U16 : Slot2Off64::CONST_EYE32_U16),
                              HBT * HBT);
            Fence<AscendC::HardEvent::MTE2_V>();
        }

        SyncBeforeMte2();
        Issue1FBLoadPair2(seq, hk, pairBegin, cBegin, cStart, 0U, skipWS0, noL2V, cacheMode, saveAllWinS);

        auto bgVec = UbSlice<float>(UB_AUX_0);
        auto brc   = UbSlice<float>(UB_BRCB);
        const bool absorbR = directV_;
        float errCarry = 1.0f;

        for (uint32_t j = 0; j < mLen; ++j) {
            const uint32_t c = cStart + j;
            const uint32_t sp = j & 1U;
            const uint32_t nsp = sp ^ 1U;
            const bool skipAbg = (j == 0U && skipWS0);
            const uint64_t chunkTok = (cBegin + c) * BT;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            const uint8_t brcReps = static_cast<uint8_t>((validTokens + 7U) / 8U);
            const uint8_t rowReps = static_cast<uint8_t>(validTokens << 1);

            const uint32_t bankBase = (sp == 0U) ? 45824U : 91392U;
            auto vBuf   = UbSlice<Bf16>(bankBase);
            auto kBuf   = UbSlice<Bf16>(bankBase + 16384U);
            auto aBf    = UbSlice<Bf16>(bankBase + 32768U);
            auto packIn = UbSlice<Bf16>(bankBase + 40960U);
            auto metaB  = UbSlice<float>(UB_META + sp * 1024U);
            auto gmOth  = UbSlice<float>(UB_AUX_1 + sp * 256U);
            auto lam16  = UbSlice<Bf16>(UB_AUX_SCAT + sp * 512U);

            // Prefetch chunk j+1 into disjoint bank `nsp` overlapped 100% with chunk j compute & MTE3!
            if (j + 1U < mLen) {
                if (j >= 1U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(nsp);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(nsp);
                }
                Issue1FBLoadPair2(seq, hk, pairBegin, cBegin, c + 1U, nsp, false, noL2V, cacheMode, saveAllWinS);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(sp);
            const float lamF = (validTokens > 0U) ? metaB[MetaRow::GAMMA * BT].GetValue(validTokens - 1U) : 1.0f;
            SetLam(h,      c, lamF);
            SetLam(hOther, c, (validTokens > 0U) ? gmOth.GetValue(validTokens - 1U) : 1.0f);
            if (!skipAbg) {
                const float lamAdj = lamF * errCarry;
                uint32_t u = FloatToBits32(lamAdj);
                u = (u + 0x7FFFU + ((u >> 16) & 1U)) & 0xFFFF0000U;
                const uint16_t bfBits = static_cast<uint16_t>(u >> 16);
                const float lamRnd = BitsToFloat(static_cast<uint64_t>(u));
                errCarry = (lamRnd > 0.0f) ? (lamAdj / lamRnd) : 1.0f;
                auto lamU16 = lam16.template ReinterpretCast<uint16_t>();
                for (uint32_t d = 0; d < 16U; ++d) {
                    lamU16.SetValue(d * 17U, bfBits);
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(sp);

            if (cacheMode == 1U) {
                auto flipOff = UbSlice<uint32_t>(UB_CACHE_FLIP);
                auto maskSL  = UbSlice<uint16_t>(UB_CACHE_MSL);
                auto maskSU  = UbSlice<uint16_t>(UB_CACHE_AUX);
                auto a00     = workF.template ReinterpretCast<uint16_t>();
                auto a11     = workF.template ReinterpretCast<uint16_t>()[1120U];
                auto rot11   = workF.template ReinterpretCast<uint16_t>()[2112U];
                auto packU16 = packIn.template ReinterpretCast<uint16_t>();
                AscendC::Copy(a00.template ReinterpretCast<Bf16>(), aBf, HBT, HBT, {1, 1, 2, 4});
                AscendC::Copy(a11.template ReinterpretCast<Bf16>(), aBf[HBT * BT + HBT], HBT, HBT, {1, 1, 2, 4});
                AscendC::Copy(packIn[1024U], aBf[HBT * BT], HBT, HBT, {1, 1, 2, 4});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(rot11, a11, flipOff, 0U, HBT * HBT);
                AscendC::And(a00, a00, maskSL, 128ULL, 8, {1, 1, 1, 8, 8, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::And(rot11, rot11, maskSU, 128ULL, 8, {1, 1, 1, 8, 8, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Or(packU16, a00, rot11, 128ULL, 8, {1, 1, 1, 8, 8, 8});
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                AscendC::DataCopy(CacheA(h, cBegin + c), packIn, 2U * HBT * HBT);
            } else if (cacheMode == 2U || cacheMode == 3U) {
                auto flipOff = UbSlice<uint32_t>(UB_CACHE_FLIP);
                auto maskSL  = UbSlice<uint16_t>(UB_CACHE_MSL);
                auto eyeU16  = UbSlice<uint16_t>(UB_CACHE_AUX);
                auto a00U16  = workF.template ReinterpretCast<uint16_t>();
                auto a11U16  = workF.template ReinterpretCast<uint16_t>()[1120U];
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
                if (cacheMode == 2U) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::DataCopy(WinA(h, c), aBf, BT * BT);
                    if (!directV_) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2U);
                } else {
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }

            if (directV_) {
                // SPRINT V92/V108C: Absorb beta (AND r_decay in Fwd1FB!) into 64x64 WinA!
                // Uses free upper half vBuf[BT*BT] for P12AbgBf16 -> ZERO MTE3_V(2U) stall on WinA store!
                VecCastBf16ToF32R(workF, aBf, 64);
                if (absorbR) {
                    AscendC::Brcb(brc[512U], metaB[MetaRow::R_DECAY * BT], 8, {1, 8});
                } else if (validTokens > 0U) {
                    AscendC::Brcb(brc[512U], metaB[MetaRow::R_DECAY * BT], brcReps, {1, 8});
                }
                if (!skipAbg) {
                    VecMulsF32R(bgVec, metaB[MetaRow::GAMMA * BT], -1.0f, 1);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(workF, workF, metaB[MetaRow::BETA_EFF * BT], BT, BT, {1, 1, 1, 8, 8, 0});
                AscendC::PipeBarrier<PIPE_V>();
                if (absorbR) {
                    AscendC::Mul(workF, workF, brc[512U], BT, BT, {1, 1, 0, 8, 8, 1});
                    AscendC::PipeBarrier<PIPE_V>();
                }
                VecCastF32ToBf16R(vBuf, workF, 64);
                if (j >= 2U) {
                    WaitCross(FlagAicToAiv(sp));
                }
                if (!skipAbg) {
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(sp);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(sp);
                    AscendC::DataCopy(P12Lam16(sp, h), lam16, 256U);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                AscendC::DataCopy(P12BvBf16(sp, h), vBuf, BT * BT);
                if (!skipAbg) {
                    AscendC::Mul(workF, workF, bgVec, BT, BT, {1, 1, 1, 8, 8, 0});
                    AscendC::PipeBarrier<PIPE_V>();
                    VecCastF32ToBf16R(vBuf[BT * BT], workF, 64);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::DataCopy(P12AbgBf16(sp, h), vBuf[BT * BT], BT * BT);
                }
                if (!absorbR) {
                    if (validTokens > 0U) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4U + sp);
                        VecCastBf16ToF32R(workF, kBuf, rowReps);
                        AscendC::PipeBarrier<PIPE_V>();
                        RowScaleFromBrc128(workF, workF, brc[512U], validTokens);
                        AscendC::PipeBarrier<PIPE_V>();
                        VecCastF32ToBf16R(kBuf, workF, rowReps);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::DataCopy(P12RkBf16(sp, h), kBuf, BT * KD);
                }
                NotifyCross<PIPE_MTE3>(FlagAivToAic(2U + sp));
                if (j + 2U < mLen) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(sp);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(sp);
                }
                continue;
            }

            if (validTokens > 0U) {
                AscendC::Brcb(brc,       metaB[MetaRow::BETA_EFF * BT], brcReps, {1, 8});
                AscendC::Brcb(brc[512U], metaB[MetaRow::R_DECAY * BT],  brcReps, {1, 8});
            }
            // Wait Cube to release GM slot `sp` ONLY right before writing to P12(sp)!
            if (j >= 2U) {
                WaitCross(FlagAicToAiv(sp));
            }
            if (!skipAbg) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(sp);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(sp);
                AscendC::DataCopy(P12Lam16(sp, h), lam16, 256U);
            }

            if (cacheMode == 2U) {
            if (validTokens > 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2U + sp);
                    VecCastBf16ToF32R(workF, vBuf, rowReps);
                    AscendC::PipeBarrier<PIPE_V>();
                    RowScaleFromBrc128(workF, workF, brc, validTokens);
                    AscendC::PipeBarrier<PIPE_V>();
                    VecCastF32ToBf16R(vBuf, workF, rowReps);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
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
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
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
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::DataCopy(P12AbgBf16(sp, h), aBf, BT * BT);
                }
            if (validTokens > 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2U + sp);
                    VecCastBf16ToF32R(workF, vBuf, rowReps);
                    AscendC::PipeBarrier<PIPE_V>();
                    RowScaleFromBrc128(workF, workF, brc, validTokens);
                    AscendC::PipeBarrier<PIPE_V>();
                    VecCastF32ToBf16R(vBuf, workF, rowReps);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                AscendC::DataCopy(P12BvBf16(sp, h), vBuf, BT * VD);
            }

            if (validTokens > 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4U + sp);
                VecCastBf16ToF32R(workF, kBuf, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc128(workF, workF, brc[512U], validTokens);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(kBuf, workF, rowReps);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
            AscendC::DataCopy(P12RkBf16(sp, h), kBuf, BT * KD);
            NotifyCross<PIPE_MTE3>(FlagAivToAic(2U + sp));
            if (j + 2U < mLen) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(sp);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(sp);
            }
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        SyncAivSubBlocks();
    }

    // ---- SPRINT V112: 100% Cube-L1 Resident S_0..2 + directV + absorbR for pairCount == 3! ----
    // 50/50 row-split (HBT=32 rows/AIV) across all 3 heads; double-buffered by sp = j & 1!
    // ZERO StateUb S traffic, ZERO P12DsBf16, ZERO WinS writes, ZERO V loads when directV_!
    __aicore__ inline void Issue1FBLoadPair3(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint64_t cBegin,
        uint32_t c, uint32_t sp, bool skipAbg, bool noL2V, bool saveAllWinS)
    {
        const uint32_t rowBegin = subIdx_ * HBT;
        const uint64_t chunkTok = (cBegin + c) * BT;
        const uint32_t validTokens =
            (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
        const uint32_t validRows =
            (validTokens > rowBegin)
                ? ((validTokens - rowBegin) < HBT ? (validTokens - rowBegin) : HBT)
                : 0U;
        const bool loadK = !directV_;
        const bool loadV = !directV_;

        auto kBuf  = UbSlice<Bf16>(29440U + sp * 8192U);
        auto aBase = 45824U + sp * 12288U;
        auto vBase = 70400U + sp * 24576U;
        auto mBase = 152832U + sp * 3072U;

        if (validRows < HBT) {
            if (loadK) VecDupBf16(kBuf, Bf16(0), HBT * KD);
            if (loadV) {
                for (uint32_t h = 0; h < 3U; ++h) {
                    VecDupBf16(UbSlice<Bf16>(vBase + h * 8192U), Bf16(0), HBT * VD);
                }
            }
            if (validRows == 0U && (directV_ || !skipAbg)) {
                for (uint32_t h = 0; h < 3U; ++h) {
                    VecDupBf16(UbSlice<Bf16>(aBase + h * 4096U), Bf16(0), HBT * BT);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(sp);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(sp);
        for (uint32_t h = 0; h < 3U; ++h) {
            AscendC::DataCopy(UbSlice<float>(mBase + h * 1024U), WinMeta1FA(h, c), 4U * BT);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(sp);
        if (validRows > 0U) {
            if (directV_ || !skipAbg) {
                for (uint32_t h = 0; h < 3U; ++h) {
                    AscendC::DataCopy(UbSlice<Bf16>(aBase + h * 4096U), WinA(h, c)[rowBegin * BT], HBT * BT);
                }
            }
            if (loadV) {
                for (uint32_t h = 0; h < 3U; ++h) {
                    const uint64_t hv = hk * t_->groupSize + pairBegin + h;
                    IssueStridedBf16Rows(UbSlice<Bf16>(vBase + h * 8192U), vRaw_, noL2V, t_->vOffset, t_->vBatchStride,
                                         t_->vTokenStride, t_->vHeadStride,
                                         seq.batch, seq.seqStart + chunkTok + rowBegin, hv, validRows);
                }
            }
            if (loadK) {
                IssueStridedBf16Rows(kBuf, kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride,
                                     t_->kTokenStride, t_->kHeadStride,
                                     seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(sp);
    }

    __aicore__ __attribute__((noinline)) void RunFused1FBAndP2Pair3(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen,
        bool isFirstSeg, bool saveAllWinS, bool hasInitState, bool waitWinA)
    {
        if (mLen == 0U) return;
        constexpr uint32_t stElems = 64U * VD;
        const uint32_t stOff = subIdx_ * stElems;
        const uint32_t rowBegin = subIdx_ * HBT;
        const bool noL2V = (!saveAllWinS) && disableL2VDO_;
        const bool skipWS0 = (isFirstSeg && cStart == 0U && !hasInitState);
        const bool absorbR = directV_;

        auto dsBf0 = UbSlice<Bf16>(128256U);
        auto dsBf1 = UbSlice<Bf16>(144640U);

        // One-time initial S_0..2 handoff (ONCE per segment, ZERO per-chunk S traffic!)
        if (skipWS0) {
            if (saveAllWinS && cStart == 0U) {
                VecDupBf16(dsBf0, Bf16(0), stElems);
                Fence<AscendC::HardEvent::V_MTE3>();
                for (uint32_t h = 0; h < 3U; ++h) {
                    AscendC::DataCopy(WinS(h, 0U)[stOff], dsBf0, stElems);
                }
                Fence<AscendC::HardEvent::MTE3_V>();
            }
        } else {
            for (uint32_t h = 0; h < 3U; ++h) {
                auto buf = ((h & 1U) == 0U) ? dsBf0 : dsBf1;
                if (h == 2U) Fence<AscendC::HardEvent::MTE3_V>();
                VecCastF32ToBf16(buf, StateUb(h), stElems);
                Fence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(WinS(h, 0U)[stOff], buf, stElems);
            }
            NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_P4);
            Fence<AscendC::HardEvent::MTE3_V>();
        }

        // Pre-zero 2 x 3 x 512B lam16 buffers at 144640..147712 ONCE per segment!
        if (subIdx_ == 0U) {
            VecDupBf16(UbSlice<Bf16>(144640U), Bf16(0), 6U * 256U);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (waitWinA) WaitCross(FLAG_AIC_TO_AIV_PRPS_0);

        SyncBeforeMte2();
        Issue1FBLoadPair3(seq, hk, pairBegin, cBegin, cStart, 0U, skipWS0, noL2V, saveAllWinS);

        auto workF = UbSlice<float>(12800U); // 16 KiB (0 mod 512 -> anti-phase vs 256 mod 512 BF16 buffers!)
        auto bgVec = UbSlice<float>(UB_AUX_0);
        auto brc   = UbSlice<float>(UB_BRCB);
        float errCarry[3] = {1.0f, 1.0f, 1.0f};

        for (uint32_t j = 0; j < mLen; ++j) {
            const uint32_t c = cStart + j;
            const uint32_t sp = j & 1U;
            const uint32_t nsp = sp ^ 1U;
            const bool skipAbg = (j == 0U && skipWS0);
            const uint64_t chunkTok = (cBegin + c) * BT;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            const uint32_t validRows =
                (validTokens > rowBegin)
                    ? ((validTokens - rowBegin) < HBT ? (validTokens - rowBegin) : HBT)
                    : 0U;
            const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);
            const uint8_t rowReps = static_cast<uint8_t>(validRows << 1);

            auto kBuf  = UbSlice<Bf16>(29440U + sp * 8192U);
            auto aBase = 45824U + sp * 12288U;
            auto vBase = 70400U + sp * 24576U;
            auto mBase = 152832U + sp * 3072U;
            auto rkOut = UbSlice<Bf16>(128256U + sp * 8192U);

            if (j + 1U < mLen) {
                if (j >= 1U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(nsp);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(nsp);
                }
                Issue1FBLoadPair3(seq, hk, pairBegin, cBegin, c + 1U, nsp, false, noL2V, saveAllWinS);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(sp);
            if (subIdx_ == 0U && j >= 2U) {
                Fence<AscendC::HardEvent::MTE3_S>();
            }
            for (uint32_t h = 0; h < 3U; ++h) {
                auto metaH = UbSlice<float>(mBase + h * 1024U);
                const float lamF = (validTokens > 0U) ? metaH[MetaRow::GAMMA * BT].GetValue(validTokens - 1U) : 1.0f;
                SetLam(h, c, lamF);
                if (subIdx_ == 0U && !skipAbg) {
                    const float lamAdj = lamF * errCarry[h];
                    uint32_t u = FloatToBits32(lamAdj);
                    u = (u + 0x7FFFU + ((u >> 16) & 1U)) & 0xFFFF0000U;
                    const uint16_t bfBits = static_cast<uint16_t>(u >> 16);
                    const float lamRnd = BitsToFloat(static_cast<uint64_t>(u));
                    errCarry[h] = (lamRnd > 0.0f) ? (lamAdj / lamRnd) : 1.0f;
                    auto lamU16 = UbSlice<Bf16>(144640U + (sp * 3U + h) * 512U).template ReinterpretCast<uint16_t>();
                    for (uint32_t d = 0; d < 16U; ++d) {
                        lamU16.SetValue(d * 17U, bfBits);
                    }
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(sp);
            if (j >= 2U) {
                WaitCross(FlagAicToAiv(sp));
            }
            if (subIdx_ == 0U && !skipAbg) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(sp);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(sp);
                for (uint32_t h = 0; h < 3U; ++h) {
                    AscendC::DataCopy(P12Lam16(sp, h), UbSlice<Bf16>(144640U + (sp * 3U + h) * 512U), 256U);
                }
            }

            for (uint32_t h = 0; h < 3U; ++h) {
                auto metaH = UbSlice<float>(mBase + h * 1024U);
                auto aBf   = UbSlice<Bf16>(aBase + h * 4096U);
                auto vBuf  = UbSlice<Bf16>(vBase + h * 8192U);

                if (directV_) {
                    if (validRows > 0U) {
                        VecCastBf16ToF32R(workF, aBf, 32);
                        if (absorbR) {
                            AscendC::Brcb(brc[512U], metaH[MetaRow::R_DECAY * BT + rowBegin], 4, {1, 8});
                        } else {
                            AscendC::Brcb(brc[512U], metaH[MetaRow::R_DECAY * BT + rowBegin], brcReps, {1, 8});
                        }
                        if (!skipAbg) VecMulsF32R(bgVec, metaH[MetaRow::GAMMA * BT], -1.0f, 1);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(workF, workF, metaH[MetaRow::BETA_EFF * BT], BT, HBT, {1, 1, 1, 8, 8, 0});
                        AscendC::PipeBarrier<PIPE_V>();
                        if (absorbR) {
                            AscendC::Mul(workF, workF, brc[512U], BT, HBT, {1, 1, 0, 8, 8, 1});
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        VecCastF32ToBf16R(vBuf, workF, 32);
                    } else {
                        VecDupBf16(vBuf, Bf16(0), HBT * BT);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::DataCopy(P12BvBf16(sp, h)[rowBegin * BT], vBuf, HBT * BT);
                    if (!skipAbg) {
                        if (validRows > 0U) {
                            AscendC::Mul(workF, workF, bgVec, BT, HBT, {1, 1, 1, 8, 8, 0});
                            AscendC::PipeBarrier<PIPE_V>();
                            VecCastF32ToBf16R(vBuf[HBT * BT], workF, 32);
                        } else {
                            VecDupBf16(vBuf[HBT * BT], Bf16(0), HBT * BT);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                        AscendC::DataCopy(P12AbgBf16(sp, h)[rowBegin * BT], vBuf[HBT * BT], HBT * BT);
                    }
                } else {
                    if (!skipAbg) {
                        if (validRows > 0U) {
                            VecMulF32R(bgVec, metaH[MetaRow::BETA_EFF * BT], metaH[MetaRow::GAMMA * BT], 1);
                            VecCastBf16ToF32R(workF, aBf, 32);
                            AscendC::PipeBarrier<PIPE_V>();
                            VecMulsF32R(bgVec, bgVec, -1.0f, 1);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(workF, workF, bgVec, BT, HBT, {1, 1, 1, 8, 8, 0});
                            AscendC::PipeBarrier<PIPE_V>();
                            VecCastF32ToBf16R(aBf, workF, 32);
                        } else {
                            VecDupBf16(aBf, Bf16(0), HBT * BT);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                        AscendC::DataCopy(P12AbgBf16(sp, h)[rowBegin * BT], aBf, HBT * BT);
                    }
                    if (validRows > 0U) {
                        AscendC::Brcb(brc,       metaH[MetaRow::BETA_EFF * BT + rowBegin], brcReps, {1, 8});
                        AscendC::Brcb(brc[512U], metaH[MetaRow::R_DECAY * BT + rowBegin],  brcReps, {1, 8});
                        VecCastBf16ToF32R(workF, vBuf, rowReps);
                        AscendC::PipeBarrier<PIPE_V>();
                        RowScaleFromBrc128(workF, workF, brc, validRows);
                        AscendC::PipeBarrier<PIPE_V>();
                        VecCastF32ToBf16R(vBuf, workF, rowReps);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::DataCopy(P12BvBf16(sp, h)[rowBegin * VD], vBuf, HBT * VD);
                }

                if (!absorbR) {
                    if (h > 0U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U);
                    if (validRows < HBT) {
                        VecDupBf16(rkOut, Bf16(0), HBT * KD);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if (validRows > 0U) {
                        VecCastBf16ToF32R(workF, kBuf, rowReps);
                        AscendC::PipeBarrier<PIPE_V>();
                        RowScaleFromBrc128(workF, workF, brc[512U], validRows);
                        AscendC::PipeBarrier<PIPE_V>();
                        VecCastF32ToBf16R(rkOut, workF, rowReps);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sp);
                    AscendC::DataCopy(P12RkBf16(sp, h)[rowBegin * KD], rkOut, HBT * KD);
                    if (h < 2U) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2U);
                }
            }
            NotifyCross<PIPE_MTE3>(FlagAivToAic(2U + sp));
            if (j + 2U < mLen) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(sp);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(sp);
            }
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        SyncAivSubBlocks();
    }

    // ---- SPRINT V76: Continuous Fused 1FB + P2 General (pairCount == 1; ZERO MiniD/MiniM/MiniUP GM round-trips!) ----
    // Row-split (HBT=32 rows/AIV) shares K ONCE across all pairCount heads + 4-buffer Axpy rotation eliminates VecMulsF32!
    __aicore__ __attribute__((noinline)) void Compute1FBChunkGen(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t c, uint32_t sp, bool skipAbg, bool waitPrevMte3, bool noL2V,
        const AscendC::LocalTensor<float> &workF)
    {
        const uint32_t rowBegin = subIdx_ * HBT;
        const uint64_t chunkTok = (cBegin + c) * BT;
        const uint32_t validTokens =
            (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
        const uint32_t validRows =
            (validTokens > rowBegin)
                ? ((validTokens - rowBegin) < HBT ? (validTokens - rowBegin) : HBT)
                : 0U;
        const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);
        const uint8_t rowReps = static_cast<uint8_t>(validRows << 1);

        auto kBuf  = UbSlice<Bf16>(177536U);                   // 8 KiB (384 mod 512, shared across h=0..pairCount-1!)
        auto vBuf  = UbSlice<Bf16>(185920U);                   // 8 KiB ( 64 mod 512 <= 194560!)
        auto aBf   = workF.template ReinterpretCast<Bf16>()[8288U];  // 4 KiB (+16576..+20672 inside 32 KiB workF!)
        auto rkOut = workF.template ReinterpretCast<Bf16>()[12288U]; // 8 KiB (+24576..+32768 inside 32 KiB workF!)
        auto metaB = UbSlice<float>(UB_META);
        auto bgVec = UbSlice<float>(UB_AUX_0);
        auto brc   = UbSlice<float>(UB_BRCB);

        if (waitPrevMte3) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2U);
        }
        if (validRows < HBT) {
            VecDupBf16(kBuf, Bf16(0), HBT * KD);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (validRows > 0U) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2U);
            IssueStridedBf16Rows(kBuf, kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride,
                                 t_->kTokenStride, t_->kHeadStride,
                                 seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4U);
        }

        for (uint32_t h = 0; h < pairCount; ++h) {
            const uint64_t hv = hk * t_->groupSize + pairBegin + h;
            if (h > 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2U);
            }
            if (validRows < HBT) {
                VecDupBf16(vBuf, Bf16(0), HBT * VD);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2U);
            AscendC::DataCopy(metaB, WinMeta1FA(h, c), 4U * BT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(2U);
            if (!skipAbg && validRows > 0U) {
                AscendC::DataCopy(aBf, WinA(h, c)[rowBegin * BT], HBT * BT);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2U);
            if (validRows > 0U) {
                IssueStridedBf16Rows(vBuf, vRaw_, noL2V, t_->vOffset, t_->vBatchStride,
                                     t_->vTokenStride, t_->vHeadStride,
                                     seq.batch, seq.seqStart + chunkTok + rowBegin, hv, validRows);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3U);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(2U);
            SetLam(h, c, (validTokens > 0U) ? metaB[MetaRow::GAMMA * BT].GetValue(validTokens - 1U) : 1.0f);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2U);

            if (!skipAbg) {
                if (validRows > 0U) {
                    VecMulF32R(bgVec, metaB[MetaRow::BETA_EFF * BT], metaB[MetaRow::GAMMA * BT], 1);
                    VecCastBf16ToF32R(workF, aBf, 32);
                    AscendC::PipeBarrier<PIPE_V>();
                    VecMulsF32R(bgVec, bgVec, -1.0f, 1);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(workF, workF, bgVec, BT, HBT, {1, 1, 1, 8, 8, 0});
                    AscendC::PipeBarrier<PIPE_V>();
                    VecCastF32ToBf16R(aBf, workF, 32);
                } else {
                    VecDupBf16(aBf, Bf16(0), HBT * BT);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U);
                AscendC::DataCopy(P12AbgBf16(sp, h)[rowBegin * BT], aBf, HBT * BT);
            }

            if (validRows > 0U) {
                AscendC::Brcb(brc,       metaB[MetaRow::BETA_EFF * BT + rowBegin], brcReps, {1, 8});
                AscendC::Brcb(brc[512U], metaB[MetaRow::R_DECAY * BT + rowBegin],  brcReps, {1, 8});
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3U);
                VecCastBf16ToF32R(workF, vBuf, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc128(workF, workF, brc, validRows);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(vBuf, workF, rowReps);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::DataCopy(P12BvBf16(sp, h)[rowBegin * VD], vBuf, HBT * VD);

            if (validRows < HBT) {
                VecDupBf16(rkOut, Bf16(0), HBT * KD);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (validRows > 0U) {
                if (h == 0U) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4U);
                VecCastBf16ToF32R(workF, kBuf, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc128(workF, workF, brc[512U], validRows);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(rkOut, workF, rowReps);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U);
            AscendC::DataCopy(P12RkBf16(sp, h)[rowBegin * KD], rkOut, HBT * KD);
            if (h + 1U == pairCount) {
                NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_3);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2U);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2U);
        }
    }

    __aicore__ __attribute__((noinline)) void RunFused1FBAndP2General(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, uint32_t winLen,
        bool isFirstSeg, bool saveAllWinS, bool hasInitState, bool waitWinA)
    {
        if (mLen == 0U) return;
        constexpr uint32_t stElems = 64U * VD;
        const uint32_t stOff = subIdx_ * stElems;
        const bool noL2V = (!saveAllWinS) && disableL2VDO_;

        AscendC::LocalTensor<float> stBuf[4] = {
            UbSlice<float>(UB_STATE_0),
            UbSlice<float>(UB_STATE_1),
            UbSlice<float>(UB_STATE_2),
            UbSlice<float>(UB_ST_WORK3 + 192U)
        };
        uint32_t sIdx[3] = {0U, 1U, 2U};
        uint32_t tmpIdx  = (pairCount == 1U) ? 1U : 3U;
        auto dsBf0 = UbSlice<Bf16>(144384U); // 16 KiB (  0 mod 512)
        auto dsBf1 = UbSlice<Bf16>(160960U); // 16 KiB (192 mod 512)

        if (waitWinA) WaitCross(FLAG_AIC_TO_AIV_PRPS_0);
        const bool skipWS0 = (isFirstSeg && cStart == 0U && !hasInitState);
        Compute1FBChunkGen(seq, hk, pairBegin, pairCount, cBegin, cStart, 0U, skipWS0, false, noL2V, stBuf[tmpIdx]);
        bool c1fbPending = true;

        bool mte3Pending[2] = {false, false};
        const bool storeS0 = (cStart == 0U) && (!skipWS0 || saveAllWinS);
        for (uint32_t h = 0; h < pairCount; ++h) {
            const uint32_t p = h & 1U;
            auto dsBf = (p == 0U) ? dsBf0 : dsBf1;
            if (storeS0) {
                if (mte3Pending[p]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                    mte3Pending[p] = false;
                }
                VecCastF32ToBf16(dsBf, stBuf[sIdx[h]], stElems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::DataCopy(WinS(h, 0U)[stOff], dsBf, stElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                mte3Pending[p] = true;
            }
            NotifyCross<PIPE_MTE3>(FlagAivToAic(h));
        }

        if (mLen > 1U) {
            Compute1FBChunkGen(seq, hk, pairBegin, pairCount, cBegin, cStart + 1U, 1U, false, c1fbPending, noL2V, stBuf[tmpIdx]);
            c1fbPending = true;
        }

        for (uint32_t j = 0; j < mLen; ++j) {
            const uint32_t c = cStart + j;
            const bool storeNextS = (c + 1U < winLen || saveAllWinS);
            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t p = h & 1U;
                auto dsBf = (p == 0U) ? dsBf0 : dsBf1;
                if (mte3Pending[p]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(p);
                    mte3Pending[p] = false;
                }
                WaitCross(FlagAicToAiv(h));
                AscendC::DataCopy(dsBf, P12DsBf16(h)[stOff], stElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p);
                if (c1fbPending) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2U);
                    c1fbPending = false;
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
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
            if (j + 2U < mLen) {
                Compute1FBChunkGen(seq, hk, pairBegin, pairCount, cBegin, c + 2U, (j + 2U) & 1U, false, c1fbPending, noL2V, stBuf[tmpIdx]);
                c1fbPending = true;
            }
        }

        if (c1fbPending) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2U);
        }
        // Restore canonical StateUb(0..pairCount-1) layout ONCE per segment!
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t target = 0U; target < pairCount; ++target) {
            if (sIdx[target] == target) continue;
            for (uint32_t k = target + 1U; k < pairCount; ++k) {
                if (sIdx[k] == target) {
                    AscendC::DataCopy(stBuf[tmpIdx], stBuf[target], stElems);
                    AscendC::PipeBarrier<PIPE_V>();
                    sIdx[k] = tmpIdx;
                    tmpIdx = target;
                    break;
                }
            }
            const uint32_t src = sIdx[target];
            AscendC::DataCopy(stBuf[target], stBuf[src], stElems);
            AscendC::PipeBarrier<PIPE_V>();
            sIdx[target] = target;
            tmpIdx = src;
        }
        for (uint32_t p = 0U; p < 2U; ++p) {
            if (mte3Pending[p]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(p);
            }
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        SyncAivSubBlocks();
    }

    __aicore__ __attribute__((noinline)) void UnpackCacheAToAr(
        const AscendC::LocalTensor<Bf16> &dstBf,
        const AscendC::LocalTensor<Bf16> &srcPack,
        const AscendC::LocalTensor<float> &scratchF, uint32_t vt)
    {
        auto flipOff = UbSlice<uint32_t>(UB_CACHE_FLIP);
        auto maskSL  = UbSlice<uint16_t>(UB_CACHE_MSL);
        auto eyeU16  = UbSlice<uint16_t>(UB_CACHE_AUX);
        auto a00U16  = scratchF.template ReinterpretCast<uint16_t>();
        auto a11U16  = scratchF.template ReinterpretCast<uint16_t>()[1120U];
        auto packU16 = srcPack.template ReinterpretCast<uint16_t>();
        AscendC::Gather(a11U16, packU16, flipOff, 0U, HBT * HBT);
        AscendC::And(a00U16, packU16, maskSL, 128ULL, 8, {1, 1, 1, 8, 8, 8});
        VecDupBf16(dstBf, Bf16(0), HBT * BT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(a11U16, a11U16, maskSL, 128ULL, 8, {1, 1, 1, 8, 8, 8});
        AscendC::Or(a00U16, a00U16, eyeU16, 128ULL, 8, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(a11U16, a11U16, eyeU16, 128ULL, 8, {1, 1, 1, 8, 8, 8});
        AscendC::Copy(dstBf[0U], a00U16.template ReinterpretCast<Bf16>(), HBT, HBT, {1, 1, 4, 2});
        AscendC::Copy(dstBf[HBT * BT], srcPack[1024U], HBT, HBT, {1, 1, 4, 2});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Copy(dstBf[HBT * BT + HBT], a11U16.template ReinterpretCast<Bf16>(), HBT, HBT, {1, 1, 4, 2});
        if (vt < BT) {
            AscendC::PipeBarrier<PIPE_V>();
            VecDupBf16(dstBf[vt * BT], Bf16(0), (BT - vt) * BT);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    // ---- MINI-PASS 1B (<= 8 chunks, 100% L2-hot!): Overlapped A_r (BEFORE WaitCross!) + MiniD & Cq! ----
    // SPRINT V51: Reads WinMeta1FA(h, c) directly -> ZERO CopyMiniMeta4ToWinMeta (-124 us)!
    __aicore__ __attribute__((noinline)) void RunMiniPass1B(
        const SeqMeta &seq, uint32_t pairCount, uint64_t cBegin, uint32_t cStart, uint32_t mLen)
    {
        // SPRINT V107B: Pure 256B anti-phase BG01 (0 mod 512) vs BG23 (256 mod 512) UB layout!
        // ZERO bank-group conflicts across ALL 64-rep Mul/Cast ops (decF/arF/cqBf=BG01 vs mLE64/cqBuf/dBf/arBf=BG23)!
        auto decF  = UbSlice<float>(12800U);   // 12800..29184   (  0 mod 512)
        auto arF   = UbSlice<float>(29184U);   // 29184..45568   (  0 mod 512)
        auto mLE64 = UbSlice<float>(45824U);   // 45824..62208   (256 mod 512)
        AscendC::LocalTensor<float> cqBuf[2] = {UbSlice<float>(62208U), UbSlice<float>(78592U)};  // 256 mod 512
        AscendC::LocalTensor<Bf16>  dBf[2]   = {UbSlice<Bf16>(94976U),  UbSlice<Bf16>(103168U)};  // 256 mod 512
        AscendC::LocalTensor<Bf16>  cqBf[2]  = {UbSlice<Bf16>(111616U), UbSlice<Bf16>(119808U)};  //   0 mod 512
        AscendC::LocalTensor<float> gBuf[2]  = {UbSlice<float>(UB_AUX_1), UbSlice<float>(UB_AUX_2)};
        AscendC::LocalTensor<float> rBuf[2]  = {UbSlice<float>(UB_AUX_4), UbSlice<float>(UB_AUX_5)};
        auto brc = UbSlice<float>(UB_BRCB);

        SyncBeforeMte2();
        AscendC::DataCopy(cqBf[0], ConstBf16(Slot2Off64::CONST_MLE64_BF16), BT * BT);
        if (cacheWinA4K_) {
            AscendC::DataCopy(UbSlice<uint32_t>(UB_CACHE_FLIP), ConstU32(Slot2Off64::CONST_FLIP32_OFFS), HBT * HBT);
            AscendC::DataCopy(UbSlice<uint16_t>(UB_CACHE_MSL),  ConstU16(Slot2Off64::CONST_MASKSL32_U16), HBT * HBT);
            AscendC::DataCopy(UbSlice<uint16_t>(UB_CACHE_AUX),  ConstU16(Slot2Off64::CONST_EYE32_U16), HBT * HBT);
        }
        Fence<AscendC::HardEvent::MTE2_V>();
        VecCastBf16ToF32(mLE64, cqBf[0], BT * BT);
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
            SyncAivSubBlocks();
            return;
        }

        // Interleaved Step 1+2 (Sprint V39A/V107B/V122A): Pure anti-phase buffers + CacheA unpack when cacheWinA4K_!
        AscendC::LocalTensor<Bf16> arBf[2] = {
            UbSlice<Bf16>(128256U), // 256 mod 512 -> anti-phase vs arF(0)
            UbSlice<Bf16>(136448U)  // 256 mod 512 -> anti-phase vs arF(0)
        };
        AscendC::LocalTensor<Bf16> packAr[2] = {
            UbSlice<Bf16>(169728U), // 4 KiB (256 mod 512)
            UbSlice<Bf16>(173824U)  // 4 KiB (256 mod 512 -> ends 177920 <= 185856!)
        };
        auto dBf2   = UbSlice<Bf16>(144640U); // 256 mod 512 -> anti-phase vs decF(0)
        auto cqBf2  = UbSlice<Bf16>(153088U); //   0 mod 512 -> anti-phase vs cqBuf(256)
        auto arBf2  = UbSlice<Bf16>(161536U); // 256 mod 512 -> ends 169728!
        auto gBuf2  = UbSlice<float>(UB_AUX_3);
        auto rBuf2  = UbSlice<float>(UB_AUX_3 + 256U);

        if (mLen > 0U) {
            SyncBeforeMte2();
            if (cacheWinA4K_) {
                AscendC::DataCopy(packAr[0], CacheA(subIdx_, cBegin + cStart), 2U * HBT * HBT);
            } else {
                AscendC::DataCopy(arBf[0], WinA(subIdx_, cStart), BT * BT);
            }
            AscendC::DataCopy(rBuf[0], WinMeta1FA(subIdx_, cStart)[MetaRow::R_DECAY * BT], BT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);
            if (pairCount == 3U && subIdx_ == 0U) {
                AscendC::DataCopy(arBf2, WinA(2U, cStart), BT * BT);
                AscendC::DataCopy(rBuf2, WinMeta1FA(2U, cStart)[MetaRow::R_DECAY * BT], BT);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
            }
            if (mLen > 1U) {
                if (cacheWinA4K_) {
                    AscendC::DataCopy(packAr[1], CacheA(subIdx_, cBegin + cStart + 1U), 2U * HBT * HBT);
                } else {
                    AscendC::DataCopy(arBf[1], WinA(subIdx_, cStart + 1U), BT * BT);
                }
                AscendC::DataCopy(rBuf[1], WinMeta1FA(subIdx_, cStart + 1U)[MetaRow::R_DECAY * BT], BT);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
            if (cacheWinA4K_) {
                const uint64_t tok0 = (cBegin + cStart) * BT;
                const uint32_t vt0 = (seq.seqLen - tok0 < BT) ? static_cast<uint32_t>(seq.seqLen - tok0) : BT;
                UnpackCacheAToAr(arBf[0], packAr[0], arF, vt0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(4);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(4);
                AscendC::DataCopy(MiniUP(subIdx_, 0U)[4096U], arBf[0], BT * BT);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(4);
            }
            VecCastBf16ToF32(arF, arBf[0], BT * BT);
            AscendC::Brcb(brc[512], rBuf[0], 8, {1, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(arF, arF, brc[512], BT, BT, {1, 1, 0, 8, 8, 1});
            if (cacheWinA4K_) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(4);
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

        // SPRINT V118A-clean: Pre-scale mLE64 by scale_ ONCE per mini-window (eliminates 64 Mul reps + 1 barrier/chunk!)
        if (mLen > 0U) {
            VecMulsF32R(mLE64, mLE64, scale_, 64);
            WaitCross(FlagAicToAiv(0U));
            AscendC::DataCopy(cqBf[0], MiniQK(0U), BT * BT);
            AscendC::DataCopy(gBuf[0], WinMeta1FA(subIdx_, cStart)[MetaRow::G_CUMSUM * BT], BT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::PipeBarrier<PIPE_V>();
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
            VecCastBf16ToF32R(cqBuf[s], cqBf[s], 64);
            BuildCausalDecay64(decF, gBuf[s], mLE64, validTokens);
            if (doThird) {
                VecMulF32R(decF, cqBuf[s], decF, 64);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(cqBf[s], decF, 64);
            } else {
                VecMulF32R(cqBuf[s], cqBuf[s], decF, 64);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(cqBf[s], cqBuf[s], 64);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(s);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(s);
            AscendC::DataCopy(MiniWM(h, mc), cqBf[s], BT * BT);

            if (doThird) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
                if (mc >= 2U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
                BuildCausalDecay64(decF, gBuf2, mLE64, validTokens);
                if (mc + 2U < mLen) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
                VecMulF32R(cqBuf[s], cqBuf[s], decF, 64);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(cqBf2, cqBuf[s], 64);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
                AscendC::DataCopy(MiniWM(2U, mc), cqBf2, BT * BT);
                if (mc + 2U < mLen) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
            }
            NotifyCross<PIPE_MTE3>(FlagAivToAic(mc & 1U));
            if (mc + 2U < mLen) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(s);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(s);
            }

            // Compute A_r(mc + 1) AFTER NotifyCross(mc), overlapped 100% with Cube Cq@A + M_c(mc)!
            if (mc + 1U < mLen) {
                if (mc + 2U < mLen) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(4U + s);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(4U + s);
                    if (cacheWinA4K_) {
                        AscendC::DataCopy(packAr[s], CacheA(subIdx_, cBegin + c + 2U), 2U * HBT * HBT);
                    } else {
                        AscendC::DataCopy(arBf[s], WinA(subIdx_, c + 2U), BT * BT);
                    }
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
                if (cacheWinA4K_) {
                    const uint64_t tokN = (cBegin + c + 1U) * BT;
                    const uint32_t vtN = (seq.seqLen - tokN < BT) ? static_cast<uint32_t>(seq.seqLen - tokN) : BT;
                    UnpackCacheAToAr(arBf[ns], packAr[ns], arF, vtN);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(4U + ns);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(4U + ns);
                    AscendC::DataCopy(MiniUP(subIdx_, mc + 1U)[4096U], arBf[ns], BT * BT);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(4U + ns);
                }
                VecCastBf16ToF32R(arF, arBf[ns], 64);
                AscendC::Brcb(brc[512], rBuf[ns], 8, {1, 8});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(arF, arF, brc[512], BT, BT, {1, 1, 0, 8, 8, 1});
                if (cacheWinA4K_) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(4U + ns);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(arBf[ns], arF, 64);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(4U + ns);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(4U + ns);
                AscendC::DataCopy(MiniUP(subIdx_, mc + 1U), arBf[ns], BT * BT);
                if (mc + 3U < mLen) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(4U + ns);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(4U + ns);
                }
                if (doThirdNext) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
                    VecCastBf16ToF32R(arF, arBf2, 64);
                    AscendC::Brcb(brc[512], rBuf2, 8, {1, 8});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(arF, arF, brc[512], BT, BT, {1, 1, 0, 8, 8, 1});
                    AscendC::PipeBarrier<PIPE_V>();
                    VecCastF32ToBf16R(arBf2, arF, 64);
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
        SyncAivSubBlocks();
    }

    // ---- PASS 3 (<= 8 chunks mini-window): SPRINT V93 Algebraic K_bg/Q_sg (pairCount==2 -> ZERO dO load & ZERO WaitCross!) ----
    template <uint32_t P>
    __aicore__ __attribute__((noinline)) void RunPass3Fused(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, bool isLastMini, bool hasDht,
        float dhErrCarry[3], bool needMiniDhOut, bool outDh0)
    {
        const uint32_t rowBegin = subIdx_ * HBT;
        // Emit error-diffused P3Lam16(0..P-1, 0..mLen-1) ONCE per mini-window!
        if (subIdx_ == 0U) {
            auto lamBuf = UbSlice<Bf16>(UB_ST_WORK);
            VecDupBf16(lamBuf, Bf16(0), P * mLen * 256U);
            Fence<AscendC::HardEvent::V_S>();
            auto lamU16 = lamBuf.template ReinterpretCast<uint16_t>();
            for (uint32_t h = 0; h < P; ++h) {
                float ec = dhErrCarry[h];
                for (int32_t mci = static_cast<int32_t>(mLen) - 1; mci >= 0; --mci) {
                    const uint32_t mc = static_cast<uint32_t>(mci);
                    if (!((mc + 1U < mLen) || !isLastMini || hasDht)) continue;
                    const float lamF = GetLam(h, cStart + mc);
                    const float lamAdj = lamF * ec;
                    uint32_t u = FloatToBits32(lamAdj);
                    u = (u + 0x7FFFU + ((u >> 16) & 1U)) & 0xFFFF0000U;
                    const uint16_t bfBits = static_cast<uint16_t>(u >> 16);
                    const float lamRnd = BitsToFloat(static_cast<uint64_t>(u));
                    ec = (lamRnd > 0.0f) ? (lamAdj / lamRnd) : 1.0f;
                    const uint32_t base = (h * mLen + mc) * 256U;
                    for (uint32_t d = 0; d < 16U; ++d) {
                        lamU16.SetValue(base + d * 17U, bfBits);
                    }
                }
                dhErrCarry[h] = ec;
            }
            Fence<AscendC::HardEvent::S_MTE3>();
            for (uint32_t h = 0; h < P; ++h) {
                AscendC::DataCopy(P3Lam16(h, 0U), lamBuf[h * mLen * 256U], mLen * 256U);
            }
            Fence<AscendC::HardEvent::MTE3_V>();
        }

        // SPRINT V99B/V111B: Pure 256B anti-phase + disjoint outBf[0/1] (dqCur/bqkBf) for ZERO-fence async dv HBM stores!
        auto kF     = UbSlice<float>(12800U); // 12800..29184   (  0 mod 512)
        auto qF     = UbSlice<float>(29440U); // 29440..45824   (256 mod 512)
        auto tmpF   = UbSlice<float>(45824U); // 45824..62208   (  0 mod 512)
        AscendC::LocalTensor<Bf16> outBf[2] = {
            UbSlice<Bf16>(128256U),           // 128256..136448 (256 mod 512, inside Run4EndPair dqCur -> untouched until h=1!)
            UbSlice<Bf16>(152832U)            // 152832..161024 (256 mod 512, exact Run4EndPair bqkBf -> untouched until PRPS!)
        };
        auto kBf    = UbSlice<Bf16>(136448U); // 136448..144640 (256 mod 512 vs kF=0)
        auto qBf    = UbSlice<Bf16>(161280U); // 161280..169472 (  0 mod 512 vs qF=256)
        AscendC::LocalTensor<Bf16> vBf[2]   = {
            UbSlice<Bf16>(169472U),           // 169472..177664 (  0 mod 512 vs qF=256)
            UbSlice<Bf16>(177664U)            // 177664..185856 (  0 mod 512 vs qF=256 <= 188416!)
        };
        auto dbwBase = UbSlice<float>(UB_AUX_2); // 512 B (3 x 32 f32 = 384 B <= 512 B!)
        auto gmArr   = UbSlice<float>(UB_AUX_0); // 512 B
        auto bArr    = UbSlice<float>(UB_AUX_1); // 512 B
        auto negBg   = UbSlice<float>(UB_AUX_4);
        auto sgSc    = UbSlice<float>(UB_AUX_5);
        auto brc     = UbSlice<float>(UB_BRCB);

        for (int32_t mci = static_cast<int32_t>(mLen) - 1; mci >= 0; --mci) {
            const uint32_t mc = static_cast<uint32_t>(mci);
            const uint32_t c  = cStart + mc;
            const uint32_t sp = mc & 1U;
            const uint32_t metaC = cacheWinA4K_ ? mc : c;
            const bool needDhOut = (mc > 0U) || needMiniDhOut || outDh0;
            const uint64_t chunkTok = (cBegin + c) * BT;
            const uint32_t validTokens =
                (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            const uint32_t validRows =
                (validTokens > rowBegin)
                    ? ((validTokens - rowBegin) < HBT ? (validTokens - rowBegin) : HBT)
                    : 0U;

            bool dvPending = false;
            if (validRows == 0U) {
                VecDupF32(dbwBase, 0.0f, HBT);
                if (needDhOut) {
                    VecDupBf16(outBf[0], Bf16(0), HBT * KD);
                    Fence<AscendC::HardEvent::V_MTE3>();
                    for (uint32_t h = 0; h < P; ++h) {
                        if constexpr (P == 2U) {
                            AscendC::DataCopy(P3KbgBf16(sp, h)[rowBegin * KD], outBf[0], HBT * KD);
                            AscendC::DataCopy(P3QsgBf16(sp, h)[rowBegin * KD], outBf[0], HBT * KD);
                        } else {
                            AscendC::DataCopy(P3Kbg3Bf16(sp, h)[rowBegin * KD], outBf[0], HBT * KD);
                            AscendC::DataCopy(P3Qsg3Bf16(sp, h)[rowBegin * KD], outBf[0], HBT * KD);
                        }
                    }
                    NotifyCross<PIPE_MTE3>(FlagAivToAic(sp));
                } else {
                    Fence<AscendC::HardEvent::V_MTE3>();
                    NotifyCross<PIPE_MTE3>(FlagAivToAic(sp));
                }
                for (uint32_t h = 0; h < P; ++h) {
                    WaitCross(FlagAicToAiv(h));
                    AscendC::DataCopy(WinMeta(h, metaC)[MetaRow::DB_WRITE * BT + rowBegin], dbwBase, HBT);
                }
                Fence<AscendC::HardEvent::MTE3_V>();
            } else {
                const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);
                const uint8_t rowReps = static_cast<uint8_t>(validRows << 1);
                const uint64_t hv0 = hk * t_->groupSize + pairBegin;
                if (validRows < HBT) {
                    VecDupF32(dbwBase, 0.0f, P * HBT);
                    VecDupBf16(outBf[0], Bf16(0), HBT * KD);
                    VecDupBf16(outBf[1], Bf16(0), HBT * KD);
                    VecDupBf16(vBf[0], Bf16(0), HBT * VD);
                    VecDupBf16(vBf[1], Bf16(0), HBT * VD);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                SyncBeforeMte2();
                for (uint32_t h = 0; h < P; ++h) {
                    AscendC::DataCopy(gmArr[h * HBT], WinMeta1FA(h, c)[MetaRow::GAMMA * BT + rowBegin], HBT);
                    AscendC::DataCopy(bArr[h * HBT],  WinMeta1FA(h, c)[MetaRow::BETA_EFF * BT + rowBegin], HBT);
                }
                if (needDhOut) {
                    IssueStridedBf16Rows(kBf, kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride,
                                         t_->kTokenStride, t_->kHeadStride,
                                         seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows);
                    IssueStridedBf16Rows(qBf, qRaw_, disableL2Stream_, t_->qOffset, t_->qBatchStride,
                                         t_->qTokenStride, t_->qHeadStride,
                                         seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0U);
                }
                IssueStridedBf16Rows(vBf[0], vRaw_, false, t_->vOffset, t_->vBatchStride,
                                     t_->vTokenStride, t_->vHeadStride,
                                     seq.batch, seq.seqStart + chunkTok + rowBegin, hv0, validRows);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1U);

                if (needDhOut) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0U);
                    VecCastBf16ToF32R(kF, kBf, rowReps);
                    VecCastBf16ToF32R(qF, qBf, rowReps);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0U);
                    for (uint32_t h = 0; h < P; ++h) {
                        VecMulF32(negBg, bArr[h * HBT], gmArr[h * HBT], HBT);
                        VecMulsF32(sgSc, gmArr[h * HBT], scale_, HBT);
                        AscendC::PipeBarrier<PIPE_V>();
                        VecMulsF32(negBg, negBg, -1.0f, HBT);
                        AscendC::Brcb(brc[512], sgSc, brcReps, {1, 8});
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Brcb(brc[256], negBg, brcReps, {1, 8});
                        RowScaleFromBrc128(tmpF, qF, brc[512], validRows);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (h > 0U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1U);
                        VecCastF32ToBf16R(outBf[1], tmpF, rowReps);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1U);
                        AscendC::PipeBarrier<PIPE_V>();
                        RowScaleFromBrc128(tmpF, kF, brc[256], validRows);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1U);
                        if constexpr (P == 2U) {
                            AscendC::DataCopy(P3QsgBf16(sp, h)[rowBegin * KD], outBf[1], HBT * KD);
                        } else {
                            AscendC::DataCopy(P3Qsg3Bf16(sp, h)[rowBegin * KD], outBf[1], HBT * KD);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1U);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (h > 0U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0U);
                        VecCastF32ToBf16R(outBf[0], tmpF, rowReps);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0U);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0U);
                        if constexpr (P == 2U) {
                            AscendC::DataCopy(P3KbgBf16(sp, h)[rowBegin * KD], outBf[0], HBT * KD);
                        } else {
                            AscendC::DataCopy(P3Kbg3Bf16(sp, h)[rowBegin * KD], outBf[0], HBT * KD);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0U);
                    }
                    NotifyCross<PIPE_MTE3>(FlagAivToAic(sp));
                } else {
                    NotifyCross<PIPE_MTE3>(FlagAivToAic(sp));
                }

                // Lean dv + dbw for h=0..P-1 (compile-time unrolled for P=2 and P=3!)
                if constexpr (P == 2U) {
                    for (uint32_t h = 0; h < 2U; ++h) {
                        const uint64_t hv = hv0 + h;
                        auto dbwUb = dbwBase[h * HBT];
                        auto pInBf = (h == 0U) ? kBf : qBf;
                        WaitCross(FlagAicToAiv(h));
                        if (h == 0U && needDhOut) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);
                        AscendC::DataCopy(pInBf, P3PBf16(sp, h)[rowBegin * VD], HBT * VD);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2U);
                        if (h == 0U) {
                            IssueStridedBf16Rows(vBf[1], vRaw_, false, t_->vOffset, t_->vBatchStride,
                                                 t_->vTokenStride, t_->vHeadStride,
                                                 seq.batch, seq.seqStart + chunkTok + rowBegin, hv0 + 1U, validRows);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3U);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(h == 0U ? 1U : 3U);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2U);
                        VecCastBf16ToF32R(kF, pInBf,  rowReps);
                        VecCastBf16ToF32R(qF, vBf[h], rowReps);
                        AscendC::Brcb(brc[0], bArr[h * HBT], brcReps, {1, 8});
                        AscendC::PipeBarrier<PIPE_V>();
                        VecMulF32R(qF, qF, kF, rowReps);
                        RowScaleFromBrc128(kF, kF, brc[0], validRows);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (needDhOut) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(h);
                        AscendC::Add(qF, qF, qF[64], 64, validRows, {1, 1, 1, 16, 16, 16});
                        VecCastF32ToBf16R(outBf[h], kF, rowReps);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::BlockReduceSum(brc[768], qF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::BlockReduceSum(dbwUb, brc[768], static_cast<int32_t>(brcReps), 64, 1, 1, 8);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(h);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(h);
                        IssueStoreContigFeatRows(dvRaw_, outBf[h], seq, chunkTok + rowBegin, hv, t_->hv, validRows, disableL2Out_);
                        AscendC::DataCopy(WinMeta(h, metaC)[MetaRow::DB_WRITE * BT + rowBegin], dbwUb, HBT);
                        if (mc + 1U < mLen) {
                            if (h == 0U) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0U);
                            else         AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1U);
                        }
                    }
                } else {
                    for (uint32_t h = 0; h < 3U; ++h) {
                        const uint32_t p  = h & 1U;
                        const uint32_t np = p ^ 1U;
                        const uint64_t hv = hv0 + h;
                        auto dbwUb = dbwBase[h * HBT];
                        auto pInBf = (p == 0U) ? kBf : qBf;
                        WaitCross(FlagAicToAiv(h));
                        if (h == 0U && needDhOut) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);
                        if (h == 2U) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2U);
                        AscendC::DataCopy(pInBf, P3P3Bf16(sp, h)[rowBegin * VD], HBT * VD);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2U);
                        if (h < 2U) {
                            if (h == 1U) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1U);
                            IssueStridedBf16Rows(vBf[np], vRaw_, false, t_->vOffset, t_->vBatchStride,
                                                 t_->vTokenStride, t_->vHeadStride,
                                                 seq.batch, seq.seqStart + chunkTok + rowBegin, hv0 + h + 1U, validRows);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(np == 0U ? 1U : 3U);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p == 0U ? 1U : 3U);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2U);
                        VecCastBf16ToF32R(kF, pInBf,  rowReps);
                        VecCastBf16ToF32R(qF, vBf[p], rowReps);
                        if (h == 0U) {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1U);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2U);
                        }
                        AscendC::Brcb(brc[0], bArr[h * HBT], brcReps, {1, 8});
                        AscendC::PipeBarrier<PIPE_V>();
                        VecMulF32R(qF, qF, kF, rowReps);
                        RowScaleFromBrc128(kF, kF, brc[0], validRows);
                        AscendC::PipeBarrier<PIPE_V>();
                        if ((h < 2U && needDhOut) || (h == 2U)) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                        AscendC::Add(qF, qF, qF[64], 64, validRows, {1, 1, 1, 16, 16, 16});
                        VecCastF32ToBf16R(outBf[p], kF, rowReps);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::BlockReduceSum(brc[768], qF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::BlockReduceSum(dbwUb, brc[768], static_cast<int32_t>(brcReps), 64, 1, 1, 8);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                        IssueStoreContigFeatRows(dvRaw_, outBf[p], seq, chunkTok + rowBegin, hv, t_->hv, validRows, disableL2Out_);
                        AscendC::DataCopy(WinMeta(h, metaC)[MetaRow::DB_WRITE * BT + rowBegin], dbwUb, HBT);
                        if (h == 0U) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0U);
                        } else if (mc + 1U < mLen) {
                            if (p == 0U) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0U);
                            else         AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1U);
                        }
                    }
                }
                if (mc + 1U < mLen) {
                    dvPending = true;
                } else {
                    Fence<AscendC::HardEvent::MTE3_V>();
                    Fence<AscendC::HardEvent::MTE3_MTE2>();
                }
            }
            bool fusedPending = false;
            if (mc + 1U < mLen) {
                Run4EndPairFused<P>(seq, hk, pairBegin, cBegin, cStart, mLen, mc + 1U, (mc + 1U) & 1U,
                                    isLastMini, hasDht, fusedPending, dvPending, false);
            }
            if constexpr (P == 2U) {
                WaitCross(FlagAicToAiv(2U));
                WaitCross(FlagAicToAiv(3U));
            } else {
                WaitCross(FlagAicToAiv(3U));
            }
            Prep4BInPlaceFused<P>(c, mc, UB_FREE_BASE);
            if (fusedPending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3U);
            }
        }
    }

    __aicore__ __attribute__((noinline)) void RunPass3(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, bool isLastMini, bool hasDht,
        float dhErrCarry[3], bool loadMiniDh = false, bool needMiniDhOut = true, bool outDh0 = true)
    {
        (void)pairCount;
        (void)dhErrCarry;
        (void)needMiniDhOut;
        (void)outDh0;
        if (mLen == 0U) return;
        // Fallback is strictly pairCount == 1U (pairCount == 2U and 3U use RunPass3Fused<P>).
        const uint32_t rowBegin = subIdx_ * HBT;
        constexpr uint32_t stElems = 64U * VD;
        const uint32_t stOff = subIdx_ * stElems;
        const uint32_t baseWork = UB_ST_WORK;
        if (!isLastMini || hasDht) {
            auto bBf0 = UbSlice<Bf16>(baseWork);
            if (loadMiniDh) {
                SyncBeforeMte2();
                AscendC::DataCopy(StateUb(0U), MiniDh(0U)[stOff], stElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0U);
            }
            VecCastF32ToBf16(bBf0, StateUb(0U), stElems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::DataCopy(Slot2Bf16(0U, Slot2Off64::DH_BF16)[stOff], bBf0, stElems);
            NotifyCross<PIPE_MTE3>(FlagAivToAic(0U));
            Fence<AscendC::HardEvent::MTE3_V>();
            Fence<AscendC::HardEvent::MTE3_MTE2>();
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

            auto pF    = UbSlice<float>(baseWork);
            auto vF    = UbSlice<float>(baseWork + SLOT_F32_BYTES);
            const uint32_t bf3 = baseWork + 66304U;
            auto pBf0  = UbSlice<Bf16>(bf3);
            auto vBf0  = UbSlice<Bf16>(bf3 + 2U * SLOT_BF16_BYTES);
            auto doBf  = UbSlice<Bf16>(bf3 + 4U * SLOT_BF16_BYTES);
            auto gmArr = UbSlice<float>(UB_AUX_0);
            auto bArr  = UbSlice<float>(UB_AUX_1);
            auto dbwUb = UbSlice<float>(UB_AUX_2);
            auto negBg = UbSlice<float>(UB_AUX_4);
            auto sgSc  = UbSlice<float>(UB_AUX_5);
            auto brc   = UbSlice<float>(UB_BRCB);
            const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);

            if (validRows == 0U) {
                VecDupF32(dbwUb, 0.0f, HBT);
                VecDupBf16(doBf, Bf16(0), HBT * VD);
                Fence<AscendC::HardEvent::V_MTE3>();
                WaitCross(FlagAicToAiv(0U));
                AscendC::DataCopy(WinMeta(0U, metaC)[MetaRow::DB_WRITE * BT + rowBegin], dbwUb, HBT);
                AscendC::DataCopy(Slot2Bf16(0U, Slot2Off64::TMP_64V)[rowBegin * VD], doBf, HBT * VD);
                AscendC::DataCopy(MiniM(0U, mc)[rowBegin * VD], doBf, HBT * VD);
                NotifyCross<PIPE_MTE3>(FlagAivToAic(0U));
                Fence<AscendC::HardEvent::MTE3_V>();
            } else {
                if (validRows < HBT) {
                    VecDupF32(dbwUb, 0.0f, HBT);
                    VecDupBf16(doBf, Bf16(0), HBT * VD);
                    VecDupBf16(vBf0, Bf16(0), HBT * VD);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                const uint64_t hv0 = hk * t_->groupSize + pairBegin;
                SyncBeforeMte2();
                AscendC::DataCopy(gmArr, WinMeta1FA(0U, c)[MetaRow::GAMMA * BT + rowBegin], HBT);
                AscendC::DataCopy(bArr,  WinMeta1FA(0U, c)[MetaRow::BETA_EFF * BT + rowBegin], HBT);
                IssueStridedBf16Rows(vBf0, vRaw_, false, t_->vOffset, t_->vBatchStride,
                                     t_->vTokenStride, t_->vHeadStride,
                                     seq.batch, seq.seqStart + chunkTok + rowBegin, hv0, validRows);
                IssueContigFeatRows(doBf, dORaw_, false, seq, chunkTok + rowBegin, hv0, t_->hv, validRows);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

                const uint8_t rowReps = static_cast<uint8_t>(validRows << 1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                VecCastBf16ToF32R(vF, doBf, rowReps);
                VecMulF32(negBg, bArr, gmArr, HBT);
                VecMulsF32(sgSc, gmArr, scale_, HBT);
                AscendC::PipeBarrier<PIPE_V>();
                VecMulsF32(negBg, negBg, -1.0f, HBT);
                AscendC::Brcb(brc[512], sgSc, brcReps, {1, 8});
                AscendC::PipeBarrier<PIPE_V>();
                RowScaleFromBrc128(vF, vF, brc[512], validRows);
                AscendC::Brcb(brc[256], negBg, brcReps, {1, 8});
                AscendC::Brcb(brc[0],   bArr,  brcReps, {1, 8});
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(doBf, vF, rowReps);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);

                WaitCross(FlagAicToAiv(0U));
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
                AscendC::DataCopy(MiniM(0U, mc)[rowBegin * VD], doBf, HBT * VD);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2);
                AscendC::DataCopy(pBf0, MiniUP(0U, mc)[rowBegin * VD], HBT * VD);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
                VecCastBf16ToF32R(pF, pBf0, rowReps);
                VecCastBf16ToF32R(vF, vBf0, rowReps);
                AscendC::PipeBarrier<PIPE_V>();

                auto pbgF = UbSlice<float>(baseWork + 2U * SLOT_F32_BYTES);
                RowScaleFromBrc128(pbgF, pF, brc[256], validRows);
                VecMulF32R(vF, vF, pF, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                VecCastF32ToBf16R(vBf0, pbgF, rowReps);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(Slot2Bf16(0U, Slot2Off64::TMP_64V)[rowBegin * VD], vBf0, HBT * VD);
                NotifyCross<PIPE_MTE3>(FlagAivToAic(0U));

                AscendC::Add(vF, vF, vF[64], 64, validRows, {1, 1, 1, 16, 16, 16});
                RowScaleFromBrc128(pF, pF, brc[0], validRows);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum(brc[768], vF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
                VecCastF32ToBf16R(pBf0, pF, rowReps);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum(dbwUb, brc[768], static_cast<int32_t>((validRows + 7U) / 8U), 64, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3U);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3U);
                IssueStoreContigFeatRows(dvRaw_, pBf0, seq, chunkTok + rowBegin, hv0, t_->hv, validRows, disableL2Out_);
                AscendC::DataCopy(WinMeta(0U, metaC)[MetaRow::DB_WRITE * BT + rowBegin], dbwUb, HBT);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2);
                Fence<AscendC::HardEvent::MTE3_V>();
                Fence<AscendC::HardEvent::MTE3_MTE2>();
            }

            // Step 3B (pairCount == 1U)
            auto sBf0   = UbSlice<Bf16>(baseWork + STATE_F32_BYTES + 384);
            auto sFUb   = UbSlice<float>(baseWork + 192U);
            auto dhUb   = StateUb(0U);
            auto sdH    = UbSlice<float>(UB_AUX_SCAT);
            auto redTmp = UbSlice<float>(UB_BRCB);

            if (hasDhIn) {
                Fence<AscendC::HardEvent::V_MTE2>();
                AscendC::DataCopy(sBf0, WinS(0, c + 1U)[stOff], stElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                VecCastBf16ToF32(sFUb, sBf0, stElems);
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
            }

            WaitCross(FlagAicToAiv(0U));
            AscendC::DataCopy(sBf0, Slot2Bf16(0U, Slot2Off64::DH_DELTA)[stOff], stElems);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2U);
            if (hasDhIn) {
                VecMulsF32(dhUb, dhUb, GetLam(0U, c), stElems);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2U);
            if (hasDhIn) {
                VecCastBf16ToF32(sFUb, sBf0, stElems);
                AscendC::PipeBarrier<PIPE_V>();
                VecAddF32(dhUb, dhUb, sFUb, stElems);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                VecCastBf16ToF32(dhUb, sBf0, stElems);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (mc > 0U) VecCastF32ToBf16(sBf0, dhUb, stElems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::DataCopy(MiniSD(0U, mc)[WinSdOff::STATE_DOT_0 + subIdx_ * 16U], sdH, 8);
            if (mc > 0U) {
                AscendC::DataCopy(Slot2Bf16(0U, Slot2Off64::DH_BF16)[stOff], sBf0, stElems);
                NotifyCross<PIPE_MTE3>(FlagAivToAic(0U));
            }
            Fence<AscendC::HardEvent::MTE3_V>();
            Fence<AscendC::HardEvent::MTE3_MTE2>();

            Prep4BInPlace(c, mc, 1U, baseWork);
        }
    }

    template <uint32_t P>
    __aicore__ __attribute__((noinline)) void Prep4BInPlaceFused(
        uint32_t c, uint32_t mc, uint32_t baseWork)
    {
        const uint32_t rowBegin = subIdx_ * HBT;
        constexpr uint32_t HALF_MAT = HBT * BT; // 32 * 64 = 2048 elems

        // SPRINT V99B/V111B/V115: GVA Sum Theorem + absorbR inv_r identity!
        // ZERO MiniD GM loads (-8/-12 KiB/ch) and ZERO MiniD casts (-64/-96 reps/ch)!
        // Leaves 95232..111616 (Run4EndPair dqBf/dkBf) 100% UNTOUCHED for async dq/dk drain!
        auto kkF      = UbSlice<float>(baseWork + 0U * 8192U);         // 12800 (  0)
        auto negMslF  = UbSlice<float>(baseWork + 1U * 8192U);         // 20992 (  0)
        auto qkF      = UbSlice<float>(baseWork + 2U * 8192U);         // 29184 (  0)
        auto dorF     = UbSlice<float>(baseWork + 3U * 8192U);         // 37376 (  0)
        auto prF      = UbSlice<float>(baseWork + 4U * 8192U);         // 45568 (  0)
        auto colTmpF  = UbSlice<float>(baseWork + 5U * 8192U);         // 53760 (  0)
        auto dF       = UbSlice<float>(baseWork + 6U * 8192U + 256U);  // 62208 (256)
        auto gqSumF   = UbSlice<float>(baseWork + 7U * 8192U + 256U);  // 70400 (256)
        auto gkbSumF  = UbSlice<float>(baseWork + 8U * 8192U + 256U);  // 78592 (256)
        auto gkbF     = UbSlice<float>(baseWork + 9U * 8192U + 256U);  // 86784 (256) -> ends 94976 (< 95232!)

        const uint32_t bfBg23 = 111872U;                               // 111872..128256 (256 mod 512, > 111616!)
        const uint32_t bfBg01 = 128512U;                               // 128512..136704 (  0 mod 512)
        auto colTmpF1 = UbSlice<float>(136704U);                       // 136704..144896 (  0 mod 512)
        auto mLeF     = UbSlice<float>(145152U);                       // 145152..153344 (256 mod 512)
        AscendC::LocalTensor<Bf16> prBf[2]  = {UbSlice<Bf16>(bfBg23 + 0U * 4096U), UbSlice<Bf16>(bfBg23 + 2U * 4096U)};
        AscendC::LocalTensor<Bf16> dorBf[2] = {UbSlice<Bf16>(bfBg23 + 1U * 4096U), UbSlice<Bf16>(bfBg23 + 3U * 4096U)};
        AscendC::LocalTensor<Bf16> dBf[2]   = {UbSlice<Bf16>(bfBg01 + 0U * 4096U), UbSlice<Bf16>(bfBg01 + 1U * 4096U)};

        AscendC::LocalTensor<float> bVec[2]   = {UbSlice<float>(UB_AUX_0), UbSlice<float>(UB_AUX_0)[64]};
        AscendC::LocalTensor<float> dotBUb[2] = {UbSlice<float>(UB_AUX_1), UbSlice<float>(UB_AUX_1)[64]};
        AscendC::LocalTensor<float> dotCUb[2] = {UbSlice<float>(UB_AUX_2), UbSlice<float>(UB_AUX_2)[64]};
        AscendC::LocalTensor<float> rVec[2]   = {UbSlice<float>(UB_AUX_4), UbSlice<float>(UB_AUX_4)[64]};
        auto invR  = UbSlice<float>(UB_AUX_5);
        auto invRS = UbSlice<float>(UB_AUX_5)[64];
        auto brc   = UbSlice<float>(UB_BRCB);

        Fence<AscendC::HardEvent::V_MTE2>();
        AscendC::DataCopy(prBf[1],  MiniKK(0U, mc)[rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(dorBf[1], ConstBf16(Slot2Off64::CONST_NEG_MSL64_BF16)[rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(dBf[1],   MiniQK(mc)[rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(dBf[0],   ConstBf16(Slot2Off64::CONST_MLE64_BF16)[rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(prBf[0],  WinPRDOR(0U, c)[rowBegin * BT],           HALF_MAT);
        AscendC::DataCopy(dorBf[0], WinPRDOR(0U, c)[BT * BT + rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(bVec[0],  WinMeta1FA(0U, c)[MetaRow::BETA_EFF * BT + rowBegin], HBT);
        AscendC::DataCopy(rVec[0],  WinMeta1FA(0U, c)[MetaRow::R_DECAY * BT + rowBegin],  HBT);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        // SPRINT V116B: Hoist h=0 invR + invRS + Brcb into initial cast stage + interleave h=0 colTmpF tree sum into h=1!
        VecCastBf16ToF32(kkF,     prBf[1],  HALF_MAT);
        VecCastBf16ToF32(negMslF, dorBf[1], HALF_MAT);
        VecCastBf16ToF32(qkF,     dBf[1],   HALF_MAT);
        VecCastBf16ToF32(mLeF,    dBf[0],   HALF_MAT);
        VecMaxsF32(invR, rVec[0], 1e-30f, HBT);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1U);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1U);
        AscendC::DataCopy(prBf[1],  WinPRDOR(1U, c)[rowBegin * BT],           HALF_MAT);
        AscendC::DataCopy(dorBf[1], WinPRDOR(1U, c)[BT * BT + rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(bVec[1],  WinMeta1FA(1U, c)[MetaRow::BETA_EFF * BT + rowBegin], HBT);
        AscendC::DataCopy(rVec[1],  WinMeta1FA(1U, c)[MetaRow::R_DECAY * BT + rowBegin],  HBT);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1U);
        AscendC::PipeBarrier<PIPE_V>();

        // h = 0 (invR computed in parallel with dorF/prF casts!)
        VecRecipF32(invR, invR, HBT);
        VecCastBf16ToF32(dorF, dorBf[0], HALF_MAT);
        VecCastBf16ToF32(prF,  prBf[0],  HALF_MAT);
        AscendC::Brcb(brc, bVec[0], 4, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();

        VecMulsF32(invRS, invR, scale_, HBT);
        AscendC::Brcb(brc[512], invR, 4, {1, 8});
        VecMulF32(dorF, dorF, mLeF,    HALF_MAT);
        VecMulF32(dF,   prF,  negMslF, HALF_MAT);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Brcb(brc[256], invRS, 4, {1, 8});
        AscendC::Mul(dF, dF, brc[512], BT, HBT, {1, 1, 0, 8, 8, 1});
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(gqSumF, dorF, brc[256], BT, HBT, {1, 1, 0, 8, 8, 1});
        VecMulF32(prF, dF, kkF, HALF_MAT);
        AscendC::Mul(gkbSumF, dF, brc, BT, HBT, {1, 1, 0, 8, 8, 1});
        AscendC::PipeBarrier<PIPE_V>();

        VecMulF32(colTmpF, gqSumF, qkF, HALF_MAT);
        AscendC::BlockReduceSum(brc[256], prF, 32, 64, 1, 1, 8);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1U);
        VecMaxsF32(invR, rVec[1], 1e-30f, HBT);
        AscendC::PipeBarrier<PIPE_V>();

        // Interleave h=0 dotB/dotC/colTmpF reduction 100% INSIDE h=1 compute barriers (ZERO extra barriers, hazard-free!)
        AscendC::BlockReduceSum(brc[512], colTmpF, 32, 64, 1, 1, 8);
        AscendC::BlockReduceSum(dotBUb[0], brc[256], 4, 64, 1, 1, 8);
        VecRecipF32(invR, invR, HBT);
        VecCastBf16ToF32(dorF, dorBf[1], HALF_MAT);
        VecCastBf16ToF32(prF,  prBf[1],  HALF_MAT);
        AscendC::Brcb(brc, bVec[1], 4, {1, 8});
        if constexpr (P == 3U) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);
            AscendC::DataCopy(prBf[0],  WinPRDOR(2U, c)[rowBegin * BT],           HALF_MAT);
            AscendC::DataCopy(dorBf[0], WinPRDOR(2U, c)[BT * BT + rowBegin * BT], HALF_MAT);
            AscendC::DataCopy(bVec[0],  WinMeta1FA(2U, c)[MetaRow::BETA_EFF * BT + rowBegin], HBT);
            AscendC::DataCopy(rVec[0],  WinMeta1FA(2U, c)[MetaRow::R_DECAY * BT + rowBegin],  HBT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0U);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Step 0 of h=0 colTmpF (MulAddDst AFTER BlockReduceSum finished reading colTmpF!) + dotC(0) + h=1 mask & invRS
        AscendC::BlockReduceSum(dotCUb[0], brc[512], 4, 64, 1, 1, 8);
        AscendC::MulAddDst<float, float, false>(colTmpF, gkbSumF, kkF, 64ULL, 32, {1, 1, 1, 8, 8, 8});
        VecMulsF32(invRS, invR, scale_, HBT);
        VecMulF32(dorF, dorF, mLeF,    HALF_MAT);
        VecMulF32(dF,   prF,  negMslF, HALF_MAT);
        AscendC::PipeBarrier<PIPE_V>();

        // Step 1 of h=0 colTmpF + h=1 brc(invR, invRS)
        AscendC::Add(colTmpF, colTmpF, colTmpF[16U * BT], 64ULL, 16, {1, 1, 1, 8, 8, 8});
        AscendC::Brcb(brc[512], invR,  4, {1, 8});
        AscendC::Brcb(brc[256], invRS, 4, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();

        // Step 2 of h=0 colTmpF + h=1 row-scale dF & dorF
        AscendC::Add(colTmpF, colTmpF, colTmpF[8U * BT], 64ULL, 8, {1, 1, 1, 8, 8, 8});
        AscendC::Mul(dF,   dF,   brc[512], BT, HBT, {1, 1, 0, 8, 8, 1});
        AscendC::Mul(dorF, dorF, brc[256], BT, HBT, {1, 1, 0, 8, 8, 1});
        AscendC::PipeBarrier<PIPE_V>();

        // Step 3 of h=0 colTmpF + h=1 gqSum/prF/gkbF/colTmpF1
        AscendC::Add(colTmpF, colTmpF, colTmpF[4U * BT], 64ULL, 4, {1, 1, 1, 8, 8, 8});
        VecAddF32(gqSumF, gqSumF, dorF, HALF_MAT);
        VecMulF32(prF, dF, kkF, HALF_MAT);
        AscendC::Mul(gkbF, dF, brc, BT, HBT, {1, 1, 0, 8, 8, 1});
        VecMulF32(colTmpF1, dorF, qkF, HALF_MAT);
        AscendC::PipeBarrier<PIPE_V>();

        // Step 4 of h=0 colTmpF + h=1 gkbSum & BlockReduceSum
        AscendC::Add(colTmpF, colTmpF, colTmpF[2U * BT], 64ULL, 2, {1, 1, 1, 8, 8, 8});
        VecAddF32(gkbSumF, gkbSumF, gkbF, HALF_MAT);
        if constexpr (P == 2U) VecCastF32ToBf16(dorBf[1], gqSumF, HALF_MAT);
        AscendC::BlockReduceSum(brc[256], prF,      32, 64, 1, 1, 8);
        AscendC::BlockReduceSum(brc[512], colTmpF1, 32, 64, 1, 1, 8);
        if constexpr (P == 3U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0U);
            VecMaxsF32(invR, rVec[0], 1e-30f, HBT);
        }
        AscendC::PipeBarrier<PIPE_V>();

        if constexpr (P == 2U) {
            // Step 5 of h=0 colTmpF (DONE!) overlapped with h=1 MulAddDst/dotB/dotC!
            AscendC::Add(colTmpF, colTmpF, colTmpF[1U * BT], 64ULL, 1, {1, 1, 1, 8, 8, 8});
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0U);
            VecCastF32ToBf16(dBf[1], gkbSumF, HALF_MAT);
            AscendC::MulAddDst<float, float, false>(colTmpF1, gkbF, kkF, 64ULL, 32, {1, 1, 1, 8, 8, 8});
            AscendC::BlockReduceSum(dotBUb[1], brc[256], 4, 64, 1, 1, 8);
            AscendC::BlockReduceSum(dotCUb[1], brc[512], 4, 64, 1, 1, 8);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::DataCopy(P4GvaVecs(0U, mc)[rowBegin],            dotBUb[0], HBT);
            AscendC::DataCopy(P4GvaVecs(0U, mc)[64U + rowBegin],      dotCUb[0], HBT);
            AscendC::DataCopy(P4GvaVecs(0U, mc)[128U + subIdx_ * BT], colTmpF,   BT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(colTmpF1, colTmpF1, colTmpF1[16U * BT], 64ULL, 16, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(colTmpF1, colTmpF1, colTmpF1[8U * BT],  64ULL,  8, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(colTmpF1, colTmpF1, colTmpF1[4U * BT],  64ULL,  4, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(colTmpF1, colTmpF1, colTmpF1[2U * BT],  64ULL,  2, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(colTmpF1, colTmpF1, colTmpF1[1U * BT],  64ULL,  1, {1, 1, 1, 8, 8, 8});
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1U);
            AscendC::DataCopy(WinPRDOR(0U, c)[rowBegin * BT], dorBf[1], HALF_MAT);
            AscendC::DataCopy(WinPRDOR(1U, c)[rowBegin * BT], dBf[1],   HALF_MAT);
            AscendC::DataCopy(P4GvaVecs(1U, mc)[rowBegin],            dotBUb[1], HBT);
            AscendC::DataCopy(P4GvaVecs(1U, mc)[64U + rowBegin],      dotCUb[1], HBT);
            AscendC::DataCopy(P4GvaVecs(1U, mc)[128U + subIdx_ * BT], colTmpF1,  BT);
        } else {
            // Step 5 of h=0 colTmpF (DONE!) + Interleave h=1 colTmpF1 reduction 100% INSIDE h=2 compute barriers!
            AscendC::Add(colTmpF, colTmpF, colTmpF[1U * BT], 64ULL, 1, {1, 1, 1, 8, 8, 8});
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::MulAddDst<float, float, false>(colTmpF1, gkbF, kkF, 64ULL, 32, {1, 1, 1, 8, 8, 8});
            AscendC::BlockReduceSum(dotBUb[1], brc[256], 4, 64, 1, 1, 8);
            AscendC::BlockReduceSum(dotCUb[1], brc[512], 4, 64, 1, 1, 8);
            VecRecipF32(invR, invR, HBT);
            VecCastBf16ToF32(dorF, dorBf[0], HALF_MAT);
            VecCastBf16ToF32(prF,  prBf[0],  HALF_MAT);
            AscendC::Brcb(brc, bVec[0], 4, {1, 8});
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::DataCopy(P4GvaVecs(0U, mc)[rowBegin],            dotBUb[0], HBT);
            AscendC::DataCopy(P4GvaVecs(0U, mc)[64U + rowBegin],      dotCUb[0], HBT);
            AscendC::DataCopy(P4GvaVecs(0U, mc)[128U + subIdx_ * BT], colTmpF,   BT);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0U);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Add(colTmpF1, colTmpF1, colTmpF1[16U * BT], 64ULL, 16, {1, 1, 1, 8, 8, 8});
            VecMulsF32(invRS, invR, scale_, HBT);
            VecMulF32(dorF, dorF, mLeF,    HALF_MAT);
            VecMulF32(dF,   prF,  negMslF, HALF_MAT);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Add(colTmpF1, colTmpF1, colTmpF1[8U * BT], 64ULL, 8, {1, 1, 1, 8, 8, 8});
            AscendC::Brcb(brc[512], invR,  4, {1, 8});
            AscendC::Brcb(brc[256], invRS, 4, {1, 8});
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Add(colTmpF1, colTmpF1, colTmpF1[4U * BT], 64ULL, 4, {1, 1, 1, 8, 8, 8});
            AscendC::Mul(dF,   dF,   brc[512], BT, HBT, {1, 1, 0, 8, 8, 1});
            AscendC::Mul(dorF, dorF, brc[256], BT, HBT, {1, 1, 0, 8, 8, 1});
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0U);
            AscendC::Add(colTmpF1, colTmpF1, colTmpF1[2U * BT], 64ULL, 2, {1, 1, 1, 8, 8, 8});
            VecAddF32(gqSumF, gqSumF, dorF, HALF_MAT);
            VecMulF32(prF, dF, kkF, HALF_MAT);
            AscendC::Mul(gkbF, dF, brc, BT, HBT, {1, 1, 0, 8, 8, 1});
            VecMulF32(colTmpF, dorF, qkF, HALF_MAT);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Add(colTmpF1, colTmpF1, colTmpF1[1U * BT], 64ULL, 1, {1, 1, 1, 8, 8, 8});
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1U);
            VecAddF32(gkbSumF, gkbSumF, gkbF, HALF_MAT);
            VecCastF32ToBf16(dorBf[0], gqSumF, HALF_MAT);
            AscendC::BlockReduceSum(brc[256], prF,     32, 64, 1, 1, 8);
            AscendC::BlockReduceSum(brc[512], colTmpF, 32, 64, 1, 1, 8);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1U);
            AscendC::DataCopy(P4GvaVecs(1U, mc)[rowBegin],            dotBUb[1], HBT);
            AscendC::DataCopy(P4GvaVecs(1U, mc)[64U + rowBegin],      dotCUb[1], HBT);
            AscendC::DataCopy(P4GvaVecs(1U, mc)[128U + subIdx_ * BT], colTmpF1,  BT);
            AscendC::PipeBarrier<PIPE_V>();

            VecCastF32ToBf16(dBf[0], gkbSumF, HALF_MAT);
            AscendC::MulAddDst<float, float, false>(colTmpF, gkbF, kkF, 64ULL, 32, {1, 1, 1, 8, 8, 8});
            AscendC::BlockReduceSum(dotBUb[0], brc[256], 4, 64, 1, 1, 8);
            AscendC::BlockReduceSum(dotCUb[0], brc[512], 4, 64, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(colTmpF, colTmpF, colTmpF[16U * BT], 64ULL, 16, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(colTmpF, colTmpF, colTmpF[8U * BT],  64ULL,  8, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(colTmpF, colTmpF, colTmpF[4U * BT],  64ULL,  4, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(colTmpF, colTmpF, colTmpF[2U * BT],  64ULL,  2, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(colTmpF, colTmpF, colTmpF[1U * BT],  64ULL,  1, {1, 1, 1, 8, 8, 8});
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::DataCopy(WinPRDOR(0U, c)[rowBegin * BT], dorBf[0], HALF_MAT);
            AscendC::DataCopy(WinPRDOR(1U, c)[rowBegin * BT], dBf[0],   HALF_MAT);
            AscendC::DataCopy(P4GvaVecs(2U, mc)[rowBegin],            dotBUb[0], HBT);
            AscendC::DataCopy(P4GvaVecs(2U, mc)[64U + rowBegin],      dotCUb[0], HBT);
            AscendC::DataCopy(P4GvaVecs(2U, mc)[128U + subIdx_ * BT], colTmpF,   BT);
        }
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    // ---- Hoisted Row-Split Prep4B (50/50 balanced; V87B B_all_sum GVA Sum Theorem for pairCount>=2!) ----
    __aicore__ __attribute__((noinline)) void Prep4BInPlace(
        uint32_t c, uint32_t mc, uint32_t pairCount, uint32_t baseWork)
    {
        (void)pairCount;
        // Fallback is strictly pairCount == 1U.
        const uint32_t rowBegin = subIdx_ * HBT;
        constexpr uint32_t HALF_MAT = HBT * BT;
        constexpr uint32_t HALF_F32_STRIDE = HALF_MAT * 4U + 192U;
        constexpr uint32_t HALF_BF_STRIDE  = HALF_MAT * 2U + 192U;

        auto kkF     = UbSlice<float>(baseWork + 0U * HALF_F32_STRIDE);
        auto negMslF = UbSlice<float>(baseWork + 1U * HALF_F32_STRIDE);
        auto dF      = UbSlice<float>(baseWork + 2U * HALF_F32_STRIDE);
        auto dorF    = UbSlice<float>(baseWork + 3U * HALF_F32_STRIDE);
        auto prF     = UbSlice<float>(baseWork + 4U * HALF_F32_STRIDE);
        auto gkbF    = UbSlice<float>(baseWork + 5U * HALF_F32_STRIDE);

        const uint32_t bfBase = baseWork + 6U * HALF_F32_STRIDE;
        auto prBf0  = UbSlice<Bf16>(bfBase + 0U * HALF_BF_STRIDE);
        auto dorBf0 = UbSlice<Bf16>(bfBase + 1U * HALF_BF_STRIDE);
        auto dBf0   = UbSlice<Bf16>(bfBase + 2U * HALF_BF_STRIDE);
        auto kkBf   = UbSlice<Bf16>(bfBase + 3U * HALF_BF_STRIDE);
        auto mslBf  = UbSlice<Bf16>(bfBase + 4U * HALF_BF_STRIDE);

        auto bVec0   = UbSlice<float>(UB_AUX_0);
        auto dotBUb0 = UbSlice<float>(UB_AUX_1);
        auto brc     = UbSlice<float>(UB_BRCB);

        SyncBeforeMte2();
        AscendC::DataCopy(kkBf,   MiniKK(0U, mc)[rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(mslBf,  ConstBf16(Slot2Off64::CONST_NEG_MSL64_BF16)[rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(prBf0,  WinPRDOR(0U, c)[rowBegin * BT],           HALF_MAT);
        AscendC::DataCopy(dorBf0, WinPRDOR(0U, c)[BT * BT + rowBegin * BT], HALF_MAT);
        AscendC::DataCopy(dBf0,   MiniD(0U, mc)[rowBegin * BT],             HALF_MAT);
        AscendC::DataCopy(bVec0,  WinMeta1FA(0U, c)[MetaRow::BETA_EFF * BT + rowBegin], HBT);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        VecCastBf16ToF32(kkF,     kkBf,   HALF_MAT);
        VecCastBf16ToF32(negMslF, mslBf,  HALF_MAT);
        VecCastBf16ToF32(dF,      dBf0,   HALF_MAT);
        VecCastBf16ToF32(dorF,    dorBf0, HALF_MAT);
        VecCastBf16ToF32(prF,     prBf0,  HALF_MAT);
        AscendC::Brcb(brc, bVec0, 4, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();

        VecMulF32(dorF, dF, dorF,    HALF_MAT);
        VecMulF32(dF,   dF, negMslF, HALF_MAT);
        AscendC::PipeBarrier<PIPE_V>();

        VecMulsF32(dorF, dorF, scale_, HALF_MAT);
        VecMulF32(dF,    dF,   prF,    HALF_MAT);
        AscendC::PipeBarrier<PIPE_V>();

        VecCastF32ToBf16(prBf0, dorF, HALF_MAT);
        VecMulF32(prF, dF, kkF, HALF_MAT);
        AscendC::Mul(gkbF, dF, brc, BT, HBT, {1, 1, 0, 8, 8, 1});
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::BlockReduceSum(brc[256], prF, 32, 64, 1, 1, 8);
        VecCastF32ToBf16(dorBf0, gkbF, HALF_MAT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum(dotBUb0, brc[256], 4, 64, 1, 1, 8);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(WinPRDOR(0U, c)[rowBegin * BT],           prBf0,   HALF_MAT);
        AscendC::DataCopy(WinPRDOR(0U, c)[BT * BT + rowBegin * BT], dorBf0,  HALF_MAT);
        AscendC::DataCopy(P4DotBMini(0U, mc)[rowBegin],             dotBUb0, HBT);
        Fence<AscendC::HardEvent::MTE3_V>();
        Fence<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ __attribute__((noinline)) void StoreDbetaGeneral(
        const SeqMeta &seq, uint64_t chunkTok, uint32_t rowBegin, uint64_t hv,
        uint32_t h, uint32_t mc, uint32_t validRows,
        const AscendC::LocalTensor<float> &dbetaV, const AscendC::LocalTensor<float> &glOut)
    {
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

    template <uint32_t P>
    __aicore__ __attribute__((noinline)) void Run4EndPairFused(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, uint32_t mc, uint32_t s,
        bool isLastMini, bool hasDht, bool &prevStorePending,
        bool dvStorePending = false, bool syncBeforeDqDk = false)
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
            if (dvStorePending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1U);
                dvStorePending = false;
            }
            WaitCross((s == 0U) ? FLAG_AIC_TO_AIV_PRPS_0 : FLAG_AIC_TO_AIV_PRPS_1);
            auto glocalUb = UbSlice<float>(UB_AUX_2);
            VecDupF32(glocalUb, 0.0f, HBT);
            Fence<AscendC::HardEvent::V_MTE3>();
            for (uint32_t h = 0; h < P; ++h) {
                AscendC::DataCopy(MiniSD(h, mc)[WinSdOff::GLOCAL_0 + rowBegin], glocalUb, HBT);
            }
            Fence<AscendC::HardEvent::MTE3_V>();
            if (syncBeforeDqDk) {
                Fence<AscendC::HardEvent::MTE3_MTE2>();
                SyncAivSubBlocks();
            }
            return;
        }

        const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);
        const uint8_t rowReps = static_cast<uint8_t>(validRows << 1);
        const bool isFirstPair = (pairBegin == 0ULL);
        const bool isLastPair  = (pairBegin + P >= G);

        // SPRINT V97A/V111B: Pure 256B BG01 (0 mod 512) vs BG23 (256 mod 512) anti-phase layout!
        auto qF      = UbSlice<float>(12800U);   // 12800..29184   (  0 mod 512)
        auto kF      = UbSlice<float>(29184U);   // 29184..45568   (  0 mod 512)
        auto prodTmp = UbSlice<float>(45568U);   // 45568..61952   (  0 mod 512)
        auto dqAcc   = UbSlice<float>(62208U);   // 62208..78592   (256 mod 512)
        auto dkAcc   = UbSlice<float>(78592U);   // 78592..94976   (256 mod 512)
        auto curAcc  = UbSlice<float>(94976U);   // 94976..111360  (256 mod 512; +256..+16640 aliases dqBf/dkBf!)
        auto curF    = UbSlice<float>(111872U);  // 111872..128256 (256 mod 512)
        auto dqCur   = UbSlice<float>(128256U);  // 128256..144640 (256 mod 512)
        auto qBf     = UbSlice<Bf16>(62208U);    // 256 mod 512 -> qF(0)
        auto kBf     = UbSlice<Bf16>(70400U);    // 256 mod 512 -> kF(0)
        auto rdhBf   = UbSlice<Bf16>(144640U);   // 256 mod 512 -> prodTmp(0)
        auto bqkBf   = UbSlice<Bf16>(152832U);   // 256 mod 512 -> prodTmp(0)
        auto psBf    = UbSlice<Bf16>(161280U);   //   0 mod 512 -> curF(256)
        auto aqBf    = UbSlice<Bf16>(169472U);   //   0 mod 512 -> dqTgt(256)
        constexpr uint32_t P4_META1_OFF = 177664U;

        Fence<AscendC::HardEvent::V_MTE2>();
        IssueStridedBf16Rows(qBf, qRaw_, disableL2Stream_, t_->qOffset, t_->qBatchStride, t_->qTokenStride,
                             t_->qHeadStride, seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows);
        IssueStridedBf16Rows(kBf, kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride, t_->kTokenStride,
                             t_->kHeadStride, seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

        const uint32_t metaC = cacheWinA4K_ ? mc : c;
        const bool needFullMetaP4 = (t_->flags & FLAG_USE_BETA_SIGMOID) != 0ULL;
        if (cacheWinA4K_ || !needFullMetaP4) {
            auto m0 = UbSlice<float>(UB_META);
            AscendC::DataCopy(m0, WinMeta1FA(0, c), 4 * BT);
            AscendC::DataCopy(m0[MetaRow::DB_WRITE * BT + rowBegin], WinMeta(0, metaC)[MetaRow::DB_WRITE * BT + rowBegin], HBT);
        } else {
            AscendC::DataCopy(UbSlice<float>(UB_META), WinMeta(0, metaC), 8 * BT);
        }
        AscendC::DataCopy(psBf, MiniUP(0, mc)[rowBegin * KD], HBT * KD);
        AscendC::DataCopy(aqBf, MiniM(0, mc)[rowBegin * KD], HBT * KD);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
        if (hasDhIn) {
            AscendC::DataCopy(rdhBf, MiniWM(0, mc)[rowBegin * KD], HBT * KD);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        VecCastBf16ToF32R(qF, qBf, rowReps);
        VecCastBf16ToF32R(kF, kBf, rowReps);
        AscendC::PipeBarrier<PIPE_V>();
        VecMulsF32R(qF, qF, -1.0f, rowReps);

        // SPRINT V118C/V120: Interleave h-1 dotDmc INSIDE head h's barriers (using anti-phase brc[768]!)
        // AND interleave last head's dotDmc INSIDE gva stages 1..3 while psBf/bqkBf MTE2 drains!
        for (uint32_t h = 0; h < P; ++h) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
            if (h == 1U && prevStorePending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3U);
                prevStorePending = false;
            }
            if (h == 1U && dvStorePending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0U);
            }

            auto metaCur = (h == 0U) ? UbSlice<float>(UB_META)
                         : ((h == 1U) ? UbSlice<float>(P4_META1_OFF) : UbSlice<float>(P4_META1_OFF + 2048U));
            auto gmHalf  = metaCur[MetaRow::GAMMA * BT + rowBegin];
            auto bHalf   = metaCur[MetaRow::BETA_EFF * BT + rowBegin];
            auto dotA    = UbSlice<float>(UB_AUX_0 + h * 128U);
            auto sgSc    = UbSlice<float>(UB_AUX_4);
            auto negBg   = UbSlice<float>(UB_AUX_5);
            auto brc     = UbSlice<float>(UB_BRCB);

            auto dqTgt = (h == 0U) ? dqAcc : dqCur;
            auto dkTgt = (h == 0U) ? dkAcc : curAcc;

            // Stage 1 (+ h-1 dotDmc fold 128->64!)
            if (h > 0U) {
                AscendC::Add(prodTmp, prodTmp, prodTmp[64], 64, validRows, {1, 1, 1, 16, 16, 16});
            }
            VecMulF32(negBg, bHalf, gmHalf, HBT);
            VecMulsF32(sgSc, gmHalf, scale_, HBT);
            VecCastBf16ToF32R(dqTgt, aqBf, rowReps);
            VecCastBf16ToF32R(curF,  psBf, rowReps);
            if (h + 1U < P) {
                auto metaNxt = (h + 1U == 1U) ? UbSlice<float>(P4_META1_OFF) : UbSlice<float>(P4_META1_OFF + 2048U);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1U);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1U);
                if (cacheWinA4K_ || !needFullMetaP4) {
                    AscendC::DataCopy(metaNxt, WinMeta1FA(h + 1U, c), 4 * BT);
                    AscendC::DataCopy(metaNxt[MetaRow::DB_WRITE * BT + rowBegin], WinMeta(h + 1U, metaC)[MetaRow::DB_WRITE * BT + rowBegin], HBT);
                } else {
                    AscendC::DataCopy(metaNxt, WinMeta(h + 1U, metaC), 8 * BT);
                }
                AscendC::DataCopy(aqBf, MiniM(h + 1U, mc)[rowBegin * KD], HBT * KD);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6U);
                AscendC::DataCopy(psBf, MiniUP(h + 1U, mc)[rowBegin * KD], HBT * KD);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1U);
            }
            AscendC::PipeBarrier<PIPE_V>();

            // Stage 2 (+ h-1 dotDmc BlockReduceSum step 1 -> anti-phase brc[768]!)
            if (h > 0U) {
                AscendC::BlockReduceSum(brc[768], prodTmp, static_cast<int32_t>(validRows), 64, 1, 1, 16);
            }
            VecMulsF32(negBg, negBg, -1.0f, HBT);
            AscendC::Brcb(brc[0], sgSc, brcReps, {1, 8});
            AscendC::PipeBarrier<PIPE_V>();

            // Stage 3 (+ h-1 dotDmc BlockReduceSum step 2 -> dotDmc[h-1]!)
            if (h > 0U) {
                auto dotDmcPrev = UbSlice<float>(UB_AUX_1 + (h - 1U) * 128U);
                AscendC::BlockReduceSum(dotDmcPrev, brc[768], static_cast<int32_t>(brcReps), 64, 1, 1, 8);
            }
            AscendC::Brcb(brc[256], negBg, brcReps, {1, 8});
            RowScaleFromBrc128(dqTgt, dqTgt, brc[0], validRows);
            AscendC::PipeBarrier<PIPE_V>();

            RowScaleFromBrc128(dkTgt, curF, brc[256], validRows);
            VecMulF32R(curF, kF, curF, rowReps);
            if (h > 0U) VecAddF32R(dqAcc, dqAcc, dqCur, rowReps);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Add(curF, curF, curF[64], 64, validRows, {1, 1, 1, 16, 16, 16});
            if (hasDhIn) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(5);
                VecCastBf16ToF32R(prodTmp, rdhBf, rowReps);
                if (h + 1U < P) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(5U);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(5U);
                    AscendC::DataCopy(rdhBf, MiniWM(h + 1U, mc)[rowBegin * KD], HBT * KD);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5U);
                } else if (!isFirstPair) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
                    IssueContigFeatRows(rdhBf, dqRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                    IssueContigFeatRows(aqBf,  dkRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
                }
                AscendC::PipeBarrier<PIPE_V>();
                VecAddF32R(dkTgt, dkTgt, prodTmp, rowReps);
                AscendC::BlockReduceSum(brc[768], curF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum(dotA, brc[768], static_cast<int32_t>(brcReps), 64, 1, 1, 8);
                VecMulF32R(prodTmp, dkTgt, kF, rowReps);
                if (h > 0U) VecAddF32R(dkAcc, dkAcc, curAcc, rowReps);
            } else {
                if (h + 1U == P && !isFirstPair) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
                    IssueContigFeatRows(rdhBf, dqRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                    IssueContigFeatRows(aqBf,  dkRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum(brc[768], curF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum(dotA, brc[768], static_cast<int32_t>(brcReps), 64, 1, 1, 8);
                VecMulF32R(prodTmp, dkTgt, kF, rowReps);
                if (h > 0U) VecAddF32R(dkAcc, dkAcc, curAcc, rowReps);
            }

            AscendC::PipeBarrier<PIPE_V>();
            AscendC::MulAddDst<float, float, false>(prodTmp, dqTgt, qF, 64ULL, rowReps, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Issue WaitCross(PRPS) + gva/psBf/bqkBf MTE2 IMMEDIATELY, hidden behind last head's dotDmc + dbeta/glOut!
        WaitCross((s == 0U) ? FLAG_AIC_TO_AIV_PRPS_0 : FLAG_AIC_TO_AIV_PRPS_1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(4U);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(4U);
        auto gva0 = UbSlice<float>((P == 2U) ? (P4_META1_OFF + 2048U) : 12800U);
        auto gva1 = UbSlice<float>((P == 2U) ? (P4_META1_OFF + 3072U) : 13824U);
        auto gva2 = UbSlice<float>(14848U);
        AscendC::DataCopy(gva0, P4GvaVecs(0U, mc), 256U);
        AscendC::DataCopy(gva1, P4GvaVecs(1U, mc), 256U);
        if constexpr (P == 3U) AscendC::DataCopy(gva2, P4GvaVecs(2U, mc), 256U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(7U);
        if constexpr (P == 2U) {
            AscendC::DataCopy(psBf, P4DirectBf16(s, 0U, Slot2Off64::P4_D_AQ)[rowBegin * KD], HBT * KD);
        } else {
            AscendC::DataCopy(psBf, P4Fused3Bf16(s, Slot2Off64::P4_D_AQ)[rowBegin * KD], HBT * KD);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6U);
        if (dvStorePending) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1U);
            dvStorePending = false;
        }
        if constexpr (P == 2U) {
            AscendC::DataCopy(bqkBf, P4DirectBf16(s, 0U, Slot2Off64::P4_D_BQK)[rowBegin * KD], HBT * KD);
        } else {
            AscendC::DataCopy(bqkBf, P4Fused3Bf16(s, Slot2Off64::P4_D_BQK)[rowBegin * KD], HBT * KD);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4U);

        auto brcE    = UbSlice<float>(UB_BRCB);
        auto meta0   = UbSlice<float>(UB_META);
        auto meta1   = UbSlice<float>(P4_META1_OFF);
        auto meta2   = UbSlice<float>(P4_META1_OFF + 2048U);
        auto gm0     = meta0[MetaRow::GAMMA * BT + rowBegin];
        auto gm1     = meta1[MetaRow::GAMMA * BT + rowBegin];
        auto gm2     = meta2[MetaRow::GAMMA * BT + rowBegin];
        auto b0      = meta0[MetaRow::BETA_EFF * BT + rowBegin];
        auto b1      = meta1[MetaRow::BETA_EFF * BT + rowBegin];
        auto b2      = meta2[MetaRow::BETA_EFF * BT + rowBegin];
        auto dbw0    = meta0[MetaRow::DB_WRITE * BT + rowBegin];
        auto dbw1    = meta1[MetaRow::DB_WRITE * BT + rowBegin];
        auto dbw2    = meta2[MetaRow::DB_WRITE * BT + rowBegin];
        auto dotA0   = UbSlice<float>(UB_AUX_0);
        auto dotA1   = UbSlice<float>(UB_AUX_0 + 128U);
        auto dotA2   = UbSlice<float>(UB_AUX_0 + 256U);
        auto dotDmc0 = UbSlice<float>(UB_AUX_1);
        auto dotDmc1 = UbSlice<float>(UB_AUX_1 + 128U);
        auto dotDmc2 = UbSlice<float>(UB_AUX_1 + 256U);
        auto glOut0  = UbSlice<float>(UB_AUX_SCAT + 1024U + (mc & 1U) * 512U + 0U);
        auto glOut1  = UbSlice<float>(UB_AUX_SCAT + 1024U + (mc & 1U) * 512U + 128U);
        auto glOut2  = UbSlice<float>(UB_AUX_SCAT + 1024U + (mc & 1U) * 512U + 256U);

        auto dbeta0  = kF[0];
        auto tmp0    = kF[64];
        auto bEr0    = kF[128];
        auto twoB0   = kF[192];
        auto colS0   = kF[256];
        auto bDotB0  = kF[320];
        auto dbeta1  = kF[512];
        auto tmp1    = kF[576];
        auto bEr1    = kF[640];
        auto twoB1   = kF[704];
        auto colS1   = kF[768];
        auto bDotB1  = kF[832];
        auto dbeta2  = kF[1024];
        auto tmp2    = kF[1088];
        auto bEr2    = kF[1152];
        auto twoB2   = kF[1216];
        auto colS2   = kF[1280];
        auto bDotB2  = kF[1344];

        // Stage G1: Wait gva ONLY (2 KiB instant!) + fold last head dotDmc!
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(7U);
        AscendC::Add(prodTmp, prodTmp, prodTmp[64], 64, validRows, {1, 1, 1, 16, 16, 16});
        VecAddF32(colS0,  gva0[128U + rowBegin], gva0[192U + rowBegin], HBT);
        VecAddF32(colS1,  gva1[128U + rowBegin], gva1[192U + rowBegin], HBT);
        VecMulF32(bDotB0, b0, gva0[rowBegin], HBT);
        VecMulF32(bDotB1, b1, gva1[rowBegin], HBT);
        VecMulF32(tmp0,   gm0, dotA0, HBT);
        VecMulF32(tmp1,   gm1, dotA1, HBT);
        VecMulsF32(twoB0, b0, 2.0f, HBT);
        VecMulsF32(twoB1, b1, 2.0f, HBT);
        if constexpr (P == 3U) {
            VecAddF32(colS2,  gva2[128U + rowBegin], gva2[192U + rowBegin], HBT);
            VecMulF32(bDotB2, b2, gva2[rowBegin], HBT);
            VecMulF32(tmp2,   gm2, dotA2, HBT);
            VecMulsF32(twoB2, b2, 2.0f, HBT);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Stage G2: last head dotDmc BlockReduceSum step 1 -> anti-phase brcE[768] + gva step 2!
        AscendC::BlockReduceSum(brcE[768], prodTmp, static_cast<int32_t>(validRows), 64, 1, 1, 16);
        VecAddF32(colS0, colS0, bDotB0, HBT);
        VecAddF32(colS1, colS1, bDotB1, HBT);
        VecSubF32(bEr0,  gva0[rowBegin], tmp0, HBT);
        VecSubF32(bEr1,  gva1[rowBegin], tmp1, HBT);
        if constexpr (P == 3U) {
            VecAddF32(colS2, colS2, bDotB2, HBT);
            VecSubF32(bEr2,  gva2[rowBegin], tmp2, HBT);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Stage G3: last head dotDmc BlockReduceSum step 2 + gva step 3!
        AscendC::BlockReduceSum(UbSlice<float>(UB_AUX_1 + (P - 1U) * 128U), brcE[768], static_cast<int32_t>(brcReps), 64, 1, 1, 8);
        VecSubF32(colS0,  colS0, gva0[64U + rowBegin], HBT);
        VecSubF32(colS1,  colS1, gva1[64U + rowBegin], HBT);
        VecAddF32(dbeta0, dbw0,  bEr0, HBT);
        VecAddF32(dbeta1, dbw1,  bEr1, HBT);
        VecMulF32(tmp0,   twoB0, bEr0, HBT);
        VecMulF32(tmp1,   twoB1, bEr1, HBT);
        if constexpr (P == 3U) {
            VecSubF32(colS2,  colS2, gva2[64U + rowBegin], HBT);
            VecAddF32(dbeta2, dbw2,  bEr2, HBT);
            VecMulF32(tmp2,   twoB2, bEr2, HBT);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Stage G4: dotDmc += colS + optional beta sigmoid!
        VecAddF32(dotDmc0, dotDmc0, colS0, HBT);
        VecAddF32(dotDmc1, dotDmc1, colS1, HBT);
        if constexpr (P == 3U) VecAddF32(dotDmc2, dotDmc2, colS2, HBT);
        const bool useBetaSig = (t_->flags & FLAG_USE_BETA_SIGMOID) != 0;
        if (useBetaSig) {
            VecMulF32(dbeta0, dbeta0, meta0[MetaRow::DB_ACT * BT + rowBegin], HBT);
            VecMulF32(dbeta1, dbeta1, meta1[MetaRow::DB_ACT * BT + rowBegin], HBT);
            if constexpr (P == 3U) VecMulF32(dbeta2, dbeta2, meta2[MetaRow::DB_ACT * BT + rowBegin], HBT);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Stage G5: glOut = tmp - dotDmc + packMultiDb2 Brcb in ONE barrier!
        VecSubF32(glOut0, tmp0, dotDmc0, HBT);
        VecSubF32(glOut1, tmp1, dotDmc1, HBT);
        if constexpr (P == 3U) VecSubF32(glOut2, tmp2, dotDmc2, HBT);
        const bool packMultiDb2 = std::is_same_v<BetaT, float> && (t_->layoutCode != LAYOUT_BNSD);
        if (packMultiDb2) {
            auto scat0 = UbSlice<float>(UB_AUX_SCAT);
            auto scat1 = kF[2048];
            auto scat2 = kF[2560];
            const uint8_t reps = static_cast<uint8_t>((validRows + 7U) / 8U);
            uint64_t m1[2] = {0x0202020202020202ULL, 0ULL};
            uint64_t m2[2] = {0x0404040404040404ULL, 0ULL};
            AscendC::Brcb(scat0, dbeta0, reps, {1, 8});
            AscendC::Brcb(scat1, dbeta1, reps, {1, 8});
            if constexpr (P == 3U) AscendC::Brcb(scat2, dbeta2, reps, {1, 8});
            AscendC::PipeBarrier<PIPE_V>();
            if (validRows < HBT) {
                Fence<AscendC::HardEvent::V_S>();
                for (uint32_t r = validRows; r < HBT; ++r) {
                    glOut0.SetValue(r, 0.0f);
                    glOut1.SetValue(r, 0.0f);
                    if constexpr (P == 3U) glOut2.SetValue(r, 0.0f);
                }
                Fence<AscendC::HardEvent::S_V>();
                Fence<AscendC::HardEvent::S_MTE3>();
            }
            AscendC::Adds(scat0, scat1, 0.0f, m1, reps, {1, 1, 8, 8});
            if constexpr (P == 3U) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(scat0, scat2, 0.0f, m2, reps, {1, 1, 8, 8});
            }
            if (prevStorePending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3U);
                prevStorePending = false;
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3U);
            for (uint32_t h = 0; h < P; ++h) {
                AscendC::DataCopy(MiniSD(h, mc)[WinSdOff::GLOCAL_0 + rowBegin], UbSlice<float>(UB_AUX_SCAT + 1024U + (mc & 1U) * 512U + h * 128U), HBT);
            }
            const uint64_t hv0 = hk * G + pairBegin;
            const uint64_t baseOff = (seq.batch * t_->seqLen + seq.seqStart + chunkTok + rowBegin) * t_->hv + hv0;
            AscendC::DataCopyExtParams cpM{
                static_cast<uint16_t>(validRows), static_cast<uint32_t>(P * sizeof(float)),
                0, static_cast<uint32_t>((t_->hv - P) * sizeof(float)), 0};
            AscendC::DataCopyPad(MakeGm(reinterpret_cast<__gm__ float *>(dbetaRaw_), false)[baseOff], UbSlice<float>(UB_AUX_SCAT), cpM);
        } else {
            AscendC::PipeBarrier<PIPE_V>();
            StoreDbetaGeneral(seq, chunkTok, rowBegin, hk * G + pairBegin + 0U, 0U, mc, validRows, dbeta0, glOut0);
            StoreDbetaGeneral(seq, chunkTok, rowBegin, hk * G + pairBegin + 1U, 1U, mc, validRows, dbeta1, glOut1);
            if constexpr (P == 3U) {
                StoreDbetaGeneral(seq, chunkTok, rowBegin, hk * G + pairBegin + 2U, 2U, mc, validRows, dbeta2, glOut2);
            }
            if (prevStorePending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3U);
                prevStorePending = false;
            }
        }

        auto dqBf = UbSlice<Bf16>(95232U);
        auto dkBf = UbSlice<Bf16>(103424U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4U);
        VecCastBf16ToF32R(curF,    psBf,  rowReps);
        VecCastBf16ToF32R(prodTmp, bqkBf, rowReps);
        AscendC::PipeBarrier<PIPE_V>();
        VecAddF32R(dqAcc, dqAcc, curF,    rowReps);
        VecAddF32R(dkAcc, dkAcc, prodTmp, rowReps);
        AscendC::PipeBarrier<PIPE_V>();
        if (!isFirstPair) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
            VecCastBf16ToF32R(prodTmp, rdhBf, rowReps);
            VecCastBf16ToF32R(curF,    aqBf,  rowReps);
            AscendC::PipeBarrier<PIPE_V>();
            VecAddF32R(dqAcc, dqAcc, prodTmp, rowReps);
            VecAddF32R(dkAcc, dkAcc, curF,    rowReps);
            AscendC::PipeBarrier<PIPE_V>();
        }
        VecCastF32ToBf16R(dqBf, dqAcc, rowReps);
        VecCastF32ToBf16R(dkBf, dkAcc, rowReps);
        if (syncBeforeDqDk) {
            SyncAivSubBlocks();
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3U);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3U);
        IssueStoreContigFeatRows(dqRaw_, dqBf, seq, chunkTok + rowBegin, hk, t_->hk, validRows, disableL2Out_ && isLastPair);
        IssueStoreContigFeatRows(dkRaw_, dkBf, seq, chunkTok + rowBegin, hk, t_->hk, validRows, disableL2Out_ && isLastPair);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3U);
        prevStorePending = true;
    }

    __aicore__ __attribute__((noinline)) void Run4EndPair(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, uint32_t mc, uint32_t s,
        bool isLastMini, bool hasDht, bool &prevStorePending, bool preloadMini = false,
        bool dvStorePending = false, bool syncBeforeDqDk = false)
    {
        (void)pairCount;
        (void)dvStorePending;
        // Fallback is strictly pairCount == 1U (pairCount == 2U and 3U use Run4EndPairFused<P>).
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
            auto glocalUb = UbSlice<float>(UB_AUX_2);
            VecDupF32(glocalUb, 0.0f, HBT);
            Fence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(MiniSD(0U, mc)[WinSdOff::GLOCAL_0 + rowBegin], glocalUb, HBT);
            Fence<AscendC::HardEvent::MTE3_V>();
            if (syncBeforeDqDk) {
                Fence<AscendC::HardEvent::MTE3_MTE2>();
                SyncAivSubBlocks();
            }
            return;
        }

        const uint8_t brcReps = static_cast<uint8_t>((validRows + 7U) / 8U);
        const uint8_t rowReps = static_cast<uint8_t>(validRows << 1);
        const bool isFirstPair = (pairBegin == 0ULL);
        const bool isLastPair  = (pairBegin + 1ULL >= G);

        auto qF      = UbSlice<float>(12800U);
        auto kF      = UbSlice<float>(29184U);
        auto prodTmp = UbSlice<float>(45568U);
        auto dqAcc   = UbSlice<float>(62208U);
        auto dkAcc   = UbSlice<float>(78592U);
        auto curF    = UbSlice<float>(111872U);
        auto qBf     = UbSlice<Bf16>(62208U);
        auto kBf     = UbSlice<Bf16>(70400U);
        auto rdhBf   = UbSlice<Bf16>(144640U);
        auto bqkBf   = UbSlice<Bf16>(152832U);
        auto psBf    = UbSlice<Bf16>(161280U);
        auto aqBf    = UbSlice<Bf16>(169472U);
        constexpr uint32_t P4_META1_OFF = 177664U;

        Fence<AscendC::HardEvent::V_MTE2>();
        IssueStridedBf16Rows(qBf, qRaw_, disableL2Stream_, t_->qOffset, t_->qBatchStride, t_->qTokenStride,
                             t_->qHeadStride, seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows);
        IssueStridedBf16Rows(kBf, kRaw_, disableL2Stream_, t_->kOffset, t_->kBatchStride, t_->kTokenStride,
                             t_->kHeadStride, seq.batch, seq.seqStart + chunkTok + rowBegin, hk, validRows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

        const uint32_t metaC = cacheWinA4K_ ? mc : c;
        const bool needFullMetaP4 = (t_->flags & FLAG_USE_BETA_SIGMOID) != 0ULL;
        if (cacheWinA4K_ || !needFullMetaP4) {
            auto m0 = UbSlice<float>(UB_META);
            AscendC::DataCopy(m0, WinMeta1FA(0, c), 4 * BT);
            AscendC::DataCopy(m0[MetaRow::DB_WRITE * BT + rowBegin], WinMeta(0, metaC)[MetaRow::DB_WRITE * BT + rowBegin], HBT);
        } else {
            AscendC::DataCopy(UbSlice<float>(UB_META), WinMeta(0, metaC), 8 * BT);
        }
        AscendC::DataCopy(UbSlice<float>(P4_META1_OFF + 2048U), P4DotBMini(0, mc)[rowBegin], HBT);
        const bool doPreload = (mc > 0U) || preloadMini;
        if (doPreload) {
            AscendC::DataCopy(psBf, MiniUP(0, mc)[rowBegin * KD], HBT * KD);
            if (hasDhIn) {
                AscendC::DataCopy(rdhBf, MiniWM(0, mc)[rowBegin * KD], HBT * KD);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        VecCastBf16ToF32R(qF, qBf, rowReps);
        VecCastBf16ToF32R(kF, kBf, rowReps);
        AscendC::PipeBarrier<PIPE_V>();
        VecMulsF32R(qF, qF, -1.0f, rowReps);

        WaitCross(FlagAicToAiv(s));
        if (!doPreload) {
            AscendC::DataCopy(psBf, MiniUP(0, mc)[rowBegin * KD], HBT * KD);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
            if (hasDhIn) {
                AscendC::DataCopy(rdhBf, MiniWM(0, mc)[rowBegin * KD], HBT * KD);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
            }
        }
        AscendC::DataCopy(aqBf,  P4DirectBf16(s, 0, Slot2Off64::P4_D_AQ)[rowBegin * KD],  HBT * KD);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
        AscendC::DataCopy(bqkBf, P4DirectBf16(s, 0, Slot2Off64::P4_D_BQK)[rowBegin * KD], HBT * KD);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);

        const uint64_t hv = hk * G + pairBegin;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);

        auto metaCur = UbSlice<float>(UB_META);
        auto dotB    = UbSlice<float>(P4_META1_OFF + 2048U);
        auto gmHalf  = metaCur[MetaRow::GAMMA * BT + rowBegin];
        auto bHalf   = metaCur[MetaRow::BETA_EFF * BT + rowBegin];
        auto rHalf   = metaCur[MetaRow::R_DECAY * BT + rowBegin];
        auto dbwUb   = metaCur[MetaRow::DB_WRITE * BT + rowBegin];
        auto dbActH  = metaCur[MetaRow::DB_ACT * BT + rowBegin];
        auto dotA    = UbSlice<float>(UB_AUX_0);
        auto dotDmc  = UbSlice<float>(UB_AUX_1);
        auto negBg   = UbSlice<float>(UB_AUX_5);
        auto brc     = UbSlice<float>(UB_BRCB);

        VecMulF32(negBg, bHalf, gmHalf, HBT);
        if (hasDhIn) AscendC::Brcb(brc[512], rHalf, brcReps, {1, 8});
        VecCastBf16ToF32R(dqAcc, aqBf, rowReps);
        VecCastBf16ToF32R(curF,  psBf, rowReps);
        AscendC::PipeBarrier<PIPE_V>();

        VecMulsF32(negBg, negBg, -1.0f, HBT);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Brcb(brc[256], negBg, brcReps, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();

        RowScaleFromBrc128(dkAcc, curF, brc[256], validRows);
        VecMulF32R(curF, kF, curF, rowReps);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Add(curF, curF, curF[64], 64, validRows, {1, 1, 1, 16, 16, 16});
        if (hasDhIn) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(5);
            VecCastBf16ToF32R(prodTmp, rdhBf, rowReps);
            if (!isFirstPair) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
                IssueContigFeatRows(rdhBf, dqRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                IssueContigFeatRows(aqBf,  dkRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
            }
            AscendC::PipeBarrier<PIPE_V>();
            RowScaleAddFromBrc128(dkAcc, prodTmp, brc[512], validRows);
            AscendC::BlockReduceSum(brc[768], curF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
            AscendC::PipeBarrier<PIPE_V>();
            VecCastBf16ToF32R(prodTmp, bqkBf, rowReps);
            AscendC::PipeBarrier<PIPE_V>();
            VecAddF32R(dkAcc, dkAcc, prodTmp, rowReps);
            AscendC::BlockReduceSum(dotA, brc[768], static_cast<int32_t>((validRows + 7U) / 8U), 64, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            VecMulF32R(prodTmp, dkAcc, kF, rowReps);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
            VecCastBf16ToF32R(prodTmp, bqkBf, rowReps);
            if (!isFirstPair) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
                IssueContigFeatRows(rdhBf, dqRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                IssueContigFeatRows(aqBf,  dkRaw_, false, seq, chunkTok + rowBegin, hk, t_->hk, validRows);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
            }
            AscendC::PipeBarrier<PIPE_V>();
            VecAddF32R(dkAcc, dkAcc, prodTmp, rowReps);
            AscendC::BlockReduceSum(brc[768], curF, static_cast<int32_t>(validRows), 64, 1, 1, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum(dotA, brc[768], static_cast<int32_t>((validRows + 7U) / 8U), 64, 1, 1, 8);
            VecMulF32R(prodTmp, dkAcc, kF, rowReps);
        }

        AscendC::PipeBarrier<PIPE_V>();
        AscendC::MulAddDst<float, float, false>(prodTmp, dqAcc, qF, 64ULL, rowReps, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(prodTmp, prodTmp, prodTmp[64], 64, validRows, {1, 1, 1, 16, 16, 16});
        AscendC::PipeBarrier<PIPE_V>();
        FastRowSum64(dotDmc, prodTmp, brc[768], validRows, 16);
        AscendC::PipeBarrier<PIPE_V>();

        auto glOut = UbSlice<float>(UB_AUX_SCAT + 1024U + (mc & 1U) * 512U);
        auto tmp32 = prodTmp[64];
        auto bErase = prodTmp[128];
        auto dbetaV = prodTmp;
        const bool useBetaSig = (t_->flags & FLAG_USE_BETA_SIGMOID) != 0;
        VecMulF32(tmp32, gmHalf, dotA, HBT);
        VecMulsF32(prodTmp[192], bHalf, 2.0f, HBT);
        AscendC::PipeBarrier<PIPE_V>();
        VecSubF32(bErase, dotB, tmp32, HBT);
        AscendC::PipeBarrier<PIPE_V>();
        VecAddF32(dbetaV, dbwUb, bErase, HBT);
        VecMulF32(tmp32, prodTmp[192], bErase, HBT);
        AscendC::PipeBarrier<PIPE_V>();
        if (useBetaSig) VecMulF32(dbetaV, dbetaV, dbActH, HBT);
        VecSubF32(glOut, tmp32, dotDmc, HBT);
        AscendC::PipeBarrier<PIPE_V>();
        StoreDbetaGeneral(seq, chunkTok, rowBegin, hv, 0U, mc, validRows, dbetaV, glOut);

        if (prevStorePending) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3U);
            prevStorePending = false;
        }
        auto dqBf = UbSlice<Bf16>(95232U);
        auto dkBf = UbSlice<Bf16>(103424U);
        if (!isFirstPair) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
            VecCastBf16ToF32R(prodTmp, rdhBf, rowReps);
            VecCastBf16ToF32R(curF,    aqBf,  rowReps);
            AscendC::PipeBarrier<PIPE_V>();
            VecAddF32R(dqAcc, dqAcc, prodTmp, rowReps);
            VecAddF32R(dkAcc, dkAcc, curF,    rowReps);
            AscendC::PipeBarrier<PIPE_V>();
        }
        VecCastF32ToBf16R(dqBf, dqAcc, rowReps);
        VecCastF32ToBf16R(dkBf, dkAcc, rowReps);
        if (syncBeforeDqDk) {
            SyncAivSubBlocks();
        }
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
        auto scanOffs = UbSlice<uint32_t>(UB_MAT64_0);           // 192 u32 = 768 B (d=1,2,4 only!)
        auto sbAll    = UbSlice<float>(UB_MAT64_0 + 2048U);      // up to 12 x 128 f32 = 6144 B
        auto stAll    = UbSlice<float>(UB_MAT64_0 + 8192U);      // up to 12 x 128 f32 = 6144 B (ends +14336 <= 16384!)
        auto scatOut  = UbSlice<float>(UB_MAT64_1);              // 4 x 2048 B = 8192 B (192 mod 512)
        auto tmp      = UbSlice<float>(UB_MAT64_2)[768];
        auto scat1    = UbSlice<float>(UB_MAT64_3);              // 4 x 2048 B = 8192 B (64 mod 512)
        auto scat2    = UbSlice<float>(UB_MAT64_3 + 8192U);      // 4 x 2048 B = 8192 B (64 mod 512)
        auto sdAll    = UbSlice<float>(UB_MAT64_4);              // up to 12 x 128 f32 = 6144 B
        auto sdMatAll = UbSlice<float>(111616U);                 // up to 4 x 3 x 256 f32 = 12288 B (disjoint from dqBf/dkBf 95232..111616!)

        // SPRINT V120D: Zero-Gather d=32/16/8 direct Add + scalar ep trace overlapped 100% inside PIPE_V suffix scan!
        Fence<AscendC::HardEvent::V_MTE2>();
        AscendC::DataCopy(scanOffs, ConstU32(Slot2Off64::CONST_SUFFIX_OFFS), 192);
        uint32_t nSteps = 0U;
        for (uint32_t j = subIdx_; j < subLen; j += 2U, ++nSteps) {
            const uint32_t mc = mcOff + j;
            const bool hasDhIn = (mc + 1U < mLen) || !isLastMini || hasDht;
            for (uint32_t h = 0; h < pairCount; ++h) {
                AscendC::DataCopy(sdAll[(nSteps * pairCount + h) * 128U], MiniSD(h, mc), 128);
                if (pairCount >= 2U && hasDhIn) {
                    AscendC::DataCopy(sdMatAll[(nSteps * pairCount + h) * 256U], P3StateDotMat(h, mc), 256);
                }
            }
        }
        const uint32_t nVec = nSteps * pairCount;
        uint32_t vtArr[4] = {0U, 0U, 0U, 0U};
        uint64_t baseArr[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        float epArr[4][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
        bool hasDhArr[4] = {false, false, false, false};
        if (nVec > 0U) {
            VecDupF32(sbAll, 0.0f, nVec * 128U);
            VecDupF32(stAll, 0.0f, nVec * 128U);
            Fence<AscendC::HardEvent::MTE2_S>();
            Fence<AscendC::HardEvent::MTE2_V>();
            AscendC::PipeBarrier<PIPE_V>();

            // Steps 1..3 (d = 32, 16, 8): Direct 1-instruction Add (ZERO Gather, 3 fewer barriers!)
            AscendC::Copy(sbAll, sdAll[WinSdOff::GLOCAL_0], 64, static_cast<uint8_t>(nVec), {1, 1, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(stAll, sbAll, sbAll[32], 64, static_cast<uint8_t>(nVec), {1, 1, 1, 16, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(sbAll, stAll, stAll[16], 64, static_cast<uint8_t>(nVec), {1, 1, 1, 16, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(stAll, sbAll, sbAll[8],  64, static_cast<uint8_t>(nVec), {1, 1, 1, 16, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();

            // Overlap scalar diagonal trace (epArr) on Scalar pipe while PIPE_V executes d=4, 2, 1 Gather+Add!
            auto off4 = scanOffs[128U];
            for (uint32_t v = 0; v < nVec; ++v) AscendC::Gather(sbAll[v * 128U], stAll[v * 128U], off4, 0U, BT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(stAll, stAll, sbAll, 64, static_cast<uint8_t>(nVec), {1, 1, 1, 16, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();

            auto off2 = scanOffs[64U];
            for (uint32_t v = 0; v < nVec; ++v) AscendC::Gather(sbAll[v * 128U], stAll[v * 128U], off2, 0U, BT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(stAll, stAll, sbAll, 64, static_cast<uint8_t>(nVec), {1, 1, 1, 16, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();

            auto off1 = scanOffs[0U];
            for (uint32_t v = 0; v < nVec; ++v) AscendC::Gather(sbAll[v * 128U], stAll[v * 128U], off1, 0U, BT);
            uint32_t step = 0U;
            for (uint32_t j = subIdx_; j < subLen; j += 2U, ++step) {
                const uint32_t mc = mcOff + j;
                const uint32_t c = cStart + mc;
                const uint64_t chunkTok = (cBegin + c) * BT;
                const uint32_t validTokens =
                    (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
                vtArr[step] = validTokens;
                baseArr[step] = (seq.batch * t_->seqLen + seq.seqStart + chunkTok) * t_->hv + hv0;
                const bool hasDhIn = (validTokens > 0U) && ((mc + 1U < mLen) || !isLastMini || hasDht);
                hasDhArr[step] = hasDhIn;
                if (hasDhIn) {
                    if (pairCount >= 2U) {
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            auto mat = sdMatAll[(step * pairCount + h) * 256U];
                            float ep = 0.0f;
                            for (uint32_t d = 0; d < 16U; ++d) ep += mat.GetValue(d * 17U);
                            epArr[step][h] = ep;
                        }
                    } else {
                        for (uint32_t h = 0; h < pairCount; ++h) {
                            auto sdBuf = sdAll[(step * pairCount + h) * 128U];
                            epArr[step][h] = sdBuf.GetValue(WinSdOff::STATE_DOT_0) + sdBuf.GetValue(WinSdOff::STATE_DOT_1);
                        }
                    }
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(sbAll, stAll, sbAll, 64, static_cast<uint8_t>(nVec), {1, 1, 1, 16, 16, 16});
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            Fence<AscendC::HardEvent::MTE2_V>();
        }

        float localDB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint64_t m1[2] = {0x0202020202020202ULL, 0ULL};
        uint64_t m2[2] = {0x0404040404040404ULL, 0ULL};
        bool anyAdded = false;
        for (uint32_t step = 0U; step < nSteps; ++step) {
            if (!hasDhArr[step]) continue;
            anyAdded = true;
            for (uint32_t h = 0; h < pairCount; ++h) {
                auto dgOut = sbAll[(step * pairCount + h) * 128U];
                VecAddsF32(dgOut, dgOut, epArr[step][h], BT);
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
                        auto sdMat = UbSlice<float>(UB_MAT64_4);
                        SyncBeforeMte2();
                        AscendC::DataCopy(sdBuf, MiniSD(h, mc), 128);
                        if (pairCount >= 2U && hasDhIn) AscendC::DataCopy(sdMat, P3StateDotMat(h, mc), 256);
                        if (useGate) AscendC::DataCopy(MetaRowUb(MetaRow::DG_GATE), WinMeta(h, c)[MetaRow::DG_GATE * BT], BT);
                        if (outDALog) AscendC::DataCopy(MetaRowUb(MetaRow::G_STEP), WinMeta(h, c)[MetaRow::G_STEP * BT], BT);
                        if (hasDhIn) Fence<AscendC::HardEvent::MTE2_S>();
                        Fence<AscendC::HardEvent::MTE2_V>();

                        float endpoint = 0.0f;
                        if (hasDhIn) {
                            if (pairCount >= 2U) {
                                for (uint32_t d = 0; d < 16U; ++d) endpoint += sdMat.GetValue(d * 17U);
                            } else {
                                endpoint = sdBuf.GetValue(WinSdOff::STATE_DOT_0) + sdBuf.GetValue(WinSdOff::STATE_DOT_1);
                            }
                        }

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
                auto sdMat = UbSlice<float>(UB_MAT64_4);
                AscendC::DataCopy(sdBuf, MiniSD(h, mc), 128);
                if (pairCount >= 2U && hasDhIn) AscendC::DataCopy(sdMat, P3StateDotMat(h, mc), 256);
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

                float endpoint = 0.0f;
                if (hasDhIn) {
                    if (pairCount >= 2U) {
                        for (uint32_t d = 0; d < 16U; ++d) endpoint += sdMat.GetValue(d * 17U);
                    } else {
                        endpoint = sdBuf.GetValue(WinSdOff::STATE_DOT_0) + sdBuf.GetValue(WinSdOff::STATE_DOT_1);
                    }
                }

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

    // SPRINT V114B: Contiguous Hot Backward Wrapper per P (eliminates I-cache set conflicts between P=2, P=3, and P=1!)
    template <uint32_t P>
    __aicore__ __attribute__((noinline)) void RunMiniBackwardFused(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen,
        bool isLastMini, bool hasDht, float dhErrCarry[3],
        bool needMiniDhOut, bool outDh0, float dALogAcc[4], float dBiasAcc[4])
    {
        if (mLen == 0U) return;
        RunPass3Fused<P>(seq, hk, pairBegin, cBegin, cStart, mLen, isLastMini, hasDht, dhErrCarry, needMiniDhOut, outDh0);
        NotifyCross<PIPE_MTE3>(FLAG_AIV_TO_AIC_2);
        const bool useFastDg = std::is_same_v<GateT, float> && (t_->layoutCode != LAYOUT_BNSD) &&
                               ((t_->flags & (FLAG_USE_GATE | FLAG_OUT_DA_LOG)) == 0ULL);
        bool prevStorePending = false;
        Run4EndPairFused<P>(seq, hk, pairBegin, cBegin, cStart, mLen, 0U, 0U, isLastMini, hasDht,
                            prevStorePending, false, useFastDg);
        if (useFastDg) {
            const bool outDBias = (t_->flags & FLAG_OUT_DBIAS) != 0;
            FinalizeWindowDgFast(seq, hk * t_->groupSize + pairBegin, P,
                                 cBegin, cStart, mLen, isLastMini, hasDht, outDBias, dBiasAcc, 0U, mLen);
            if (prevStorePending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3U);
            }
        } else {
            if (prevStorePending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3U);
            }
            Fence<AscendC::HardEvent::MTE3_V>();
            Fence<AscendC::HardEvent::MTE3_MTE2>();
            SyncAivSubBlocks();
            FinalizeWindowDg(seq, hk, pairBegin, P, cBegin, cStart, mLen, isLastMini, hasDht, dALogAcc, dBiasAcc, 0U, mLen);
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
    uint64_t targetCkptBase_ = 0;
    uint64_t targetHeadsBase_ = 0;
    uint64_t winSRBase_ = 0;
    uint64_t winSRHeadStride_ = 0;
    uint64_t targetScratchBase_ = 0;
    float scale_ = 1.0f;
    bool disableL2Stream_ = false;
    bool disableL2VDO_ = false;
    bool disableL2Out_ = false;
    bool cacheWinA4K_ = false;
    bool directV_ = false;
    bool curSegIsLast_ = true;
    uint64_t curSegCBegin_ = 0ULL;
};

} // namespace GDN::FlashBwd::Arch22

#endif // FLASH_GDN_GRAD_ARCH22_BT64_VEC_H
