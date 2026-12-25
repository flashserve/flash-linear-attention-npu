/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef FLASH_GDN_GRAD_ARCH22_BT64_CUBE_H
#define FLASH_GDN_GRAD_ARCH22_BT64_CUBE_H

#include "../flash_gdn_grad_common.h"
#include "catlass/arch/resource.hpp"
#include <type_traits>

namespace GDN::FlashBwd::Arch22 {

// Ultra-fast BT=64, K=128, V=128, directQK, directDO ReWY + Gram-Free Cube kernel.
// Zero Catlass/TLA GEMM overhead: direct AscendC Nd2Nz + LoadData + Mmad + Fixpipe with unified L1 zN reuse!
class FlashGdnGradBt64Cube {
    using Arch = Catlass::Arch::AtlasA2;
    using Bf16 = bfloat16_t;

    static constexpr uint32_t BT   = 64;
    static constexpr uint32_t HBT  = 32;
    static constexpr uint32_t KD   = 128;
    static constexpr uint32_t VD   = 128;
    static constexpr uint32_t FRAC = 16;
    static constexpr uint32_t FRAC_ELEMS = FRAC * FRAC; // 256

    static constexpr uint32_t L1_SLOT_ELEMS  = 16384; // 32 KiB of bf16 (fits up to 128x128 bf16!)
    static constexpr uint32_t L1_HALF_ELEMS  = 8192;  // 16 KiB of bf16 (32 half-slots in 512 KiB L1!)
    static constexpr uint32_t L0A_SLOT_ELEMS = 16384; // 32 KiB of bf16
    static constexpr uint32_t L0B_SLOT_ELEMS = 16384; // 32 KiB of bf16
    static constexpr uint32_t L0C_SLOT_ELEMS = 16384; // 64 KiB of fp32

public:
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR dO, GM_ADDR cuSeqlens, GM_ADDR workspace,
        const FlashGdnGradTilingData *__restrict tiling)
    {
        t_ = tiling;
        wsRaw_ = workspace;
        qRaw_ = reinterpret_cast<__gm__ Bf16 *>(q);
        kRaw_ = reinterpret_cast<__gm__ Bf16 *>(k);
        dORaw_ = reinterpret_cast<__gm__ Bf16 *>(dO);
        cuRaw_ = reinterpret_cast<__gm__ int64_t *>(cuSeqlens);
        coreIdx_ = static_cast<uint64_t>(AscendC::GetBlockIdx());
        ws_.Init(coreIdx_, t_);
        targetHeadsBase_ = ws_.headsBase;
        aBank_ = 0U;
        mBank_ = 0U;
        disableL2Stream_ = false;
        disableL2DO_ = (t_->batchSize * t_->seqLen * t_->hv >= 65536ULL);
        cacheWinA4K_ = (t_->flags & FLAG_CACHE_WINA4K) != 0ULL;
        curL0_ = 0U;
    }

    __aicore__ inline void Process()
    {
        Catlass::Arch::Resource<Arch> res;
        l1_  = res.l1Buf.template GetBufferByByte<Bf16>(0);
        l0a_ = res.l0ABuf.template GetBufferByByte<Bf16>(0);
        l0b_ = res.l0BBuf.template GetBufferByByte<Bf16>(0);
        l0c_ = res.l0CBuf.template GetBufferByByte<float>(0);

        const bool hasInitState = (t_->flags & FLAG_HAS_INIT_STATE) != 0;
        const bool hasDht = (t_->flags & FLAG_HAS_DHT) != 0;
        const uint64_t G = t_->groupSize;
        const uint64_t seg = t_->segChunks;

        InitCubeEvents();

        if ((t_->flags & FLAG_COOP_20) != 0ULL) {
            ProcessCoop20();
            DrainCubeEvents();
            if ((t_->flags & (FLAG_OUT_DA_LOG | FLAG_OUT_DBIAS)) != 0) {
                AscendC::SyncAll<false>();
            }
            return;
        }

        AscendC::GlobalTensor<int64_t> cuGm;
        if ((t_->flags & FLAG_IS_VARLEN) != 0) {
            cuGm.SetGlobalBuffer(cuRaw_);
        }

        VarlenLptScheduler64 sched;
        sched.Init(coreIdx_, t_, cuGm);
        uint64_t seqIdx = 0;
        uint64_t hk = 0;
        while (sched.Next(seqIdx, hk)) {
            const SeqMeta seq = ResolveSeq64(seqIdx, t_, cuGm);
            if (seq.numChunks == 0) {
                continue;
            }
            const uint64_t numSegs = (seq.numChunks + seg - 1ULL) / seg;
            const uint64_t stepH = (t_->winMetaBytes >= 1ULL && t_->winMetaBytes <= 4ULL)
                ? t_->winMetaBytes
                : ((G == 3ULL) ? 3ULL : 2ULL);

            for (uint64_t pairBegin = 0; pairBegin < G; pairBegin += stepH) {
                const uint32_t pairCount = static_cast<uint32_t>((pairBegin + stepH < G) ? stepH : (G - pairBegin));
                // Forward sweep across BIG_SEG segments (Continuous P0+1FA ping-pong + 8-chunk MiniP1FB/MiniP2!)
                for (uint64_t s = 0; s < numSegs; ++s) {
                    uint64_t cBegin = 0;
                    uint32_t winLen = 0;
                    GetSegRange64(seq.numChunks, seg, numSegs, s, cBegin, winLen);
                    const bool isLastSeg = (s + 1ULL == numSegs);
                    RunPass0And1FA(seq, hk, cBegin, pairCount, winLen);
                    if (pairCount == 2U) {
                        RunFused1FBAndP2Pair2(seq, hk, pairBegin, cBegin, 0U, winLen, winLen, (s == 0ULL), isLastSeg, hasInitState);
                    } else {
                        for (uint32_t c0 = 0; c0 < winLen; c0 += 8U) {
                            const uint32_t mLen = (c0 + 8U < winLen) ? 8U : (winLen - c0);
                            RunMiniPass1FB(seq, hk, cBegin + c0, pairCount, mLen);
                            RunMiniPass2(pairCount, c0, c0, mLen, (s == 0ULL && c0 == 0U), isLastSeg, hasInitState);
                        }
                    }
                }
                // Backward sweep across BIG_SEG segments, with 100% L2-hot 8-chunk MINI_SEG windows for P1B+P3+P4!
                for (int64_t s = static_cast<int64_t>(numSegs) - 1; s >= 0; --s) {
                    uint64_t cBegin = 0;
                    uint32_t winLen = 0;
                    GetSegRange64(seq.numChunks, seg, numSegs, static_cast<uint64_t>(s), cBegin, winLen);
                    const bool isLastSeg = (s + 1 == static_cast<int64_t>(numSegs));
                    if (!isLastSeg) {
                        if (!cacheWinA4K_) {
                            RunPass0And1FA(seq, hk, cBegin, pairCount, winLen);
                        }
                        if (pairCount == 2U) {
                            RunFused1FBAndP2Pair2(seq, hk, pairBegin, cBegin, 0U, winLen, winLen, (s == 0), true, hasInitState);
                        } else {
                            for (uint32_t c0 = 0; c0 < winLen; c0 += 8U) {
                                const uint32_t mLen = (c0 + 8U < winLen) ? 8U : (winLen - c0);
                                RunMiniPass1FB(seq, hk, cBegin + c0, pairCount, mLen);
                                RunMiniPass2(pairCount, c0, c0, mLen, (s == 0 && c0 == 0U), true, hasInitState);
                            }
                        }
                    }
                    const uint32_t numMini = (winLen + 7U) >> 3;
                    for (int32_t m = static_cast<int32_t>(numMini) - 1; m >= 0; --m) {
                        const uint32_t cStart = static_cast<uint32_t>(m) << 3;
                        const uint32_t mLen = (cStart + 8U < winLen) ? 8U : (winLen - cStart);
                        const bool isLastMini = isLastSeg && (m + 1 == static_cast<int32_t>(numMini));
                        RunMiniPass0And1B(seq, hk, cBegin, cStart, pairCount, mLen);
                        RunPass3(seq, hk, pairBegin, pairCount, cBegin, cStart, mLen, isLastMini, hasDht);
                        RunPass4(seq, hk, pairCount, cBegin, cStart, mLen);
                    }
                }
            }
        }

        DrainCubeEvents();
        if ((t_->flags & (FLAG_OUT_DA_LOG | FLAG_OUT_DBIAS)) != 0) {
            AscendC::SyncAll<false>();
        }
    }

    __aicore__ inline void CoopSyncAll()
    {
        Fence<AscendC::HardEvent::FIX_MTE2>();
        NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_0);
        WaitCross(FLAG_AIV_TO_AIC_0);
        AscendC::SyncAll<false>();
    }

    __aicore__ inline SeqMeta MakeFixedSeq(uint64_t ownerIdx, uint64_t numChunks, uint64_t &outHk) const
    {
        const uint64_t seqIdx = ownerIdx / t_->hk;
        outHk = ownerIdx % t_->hk;
        SeqMeta sm{};
        sm.batch = seqIdx;
        sm.seqStart = 0ULL;
        sm.seqLen = t_->seqLen;
        sm.numChunks = numChunks;
        return sm;
    }

    __aicore__ __attribute__((noinline)) void ProcessCoop20()
    {
        const bool hasInitState = (t_->flags & FLAG_HAS_INIT_STATE) != 0;
        const bool hasDht = (t_->flags & FLAG_HAS_DHT) != 0;
        const uint64_t seg = t_->segChunks;
        const uint64_t numChunks = (t_->seqLen + BT - 1ULL) / BT;
        const uint64_t numSegs = (numChunks + seg - 1ULL) / seg;
        const bool isOwner = (coreIdx_ < 16ULL);
        const uint64_t hIdx = isOwner ? 0ULL : (coreIdx_ - 16ULL);
        const uint64_t oBase = hIdx * 4ULL;

        coopMode_ = 0U;
        aBank_ = 0U;
        mBank_ = 0U;

        uint64_t myHk = 0;
        SeqMeta mySeq{};
        if (isOwner) {
            mySeq = MakeFixedSeq(coreIdx_, numChunks, myHk);
            targetHeadsBase_ = ws_.headsBase;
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
                RunPass0And1FA(mySeq, myHk, cBegin, 2U, oChunks, 0U, true);
                RunFused1FBAndP2Pair2(mySeq, myHk, 0ULL, cBegin, 0U, oChunks, winLen, (s == 0ULL), isLastSeg, hasInitState);
            } else if (hChunks > 0U) {
                for (uint64_t k = 0; k < 4ULL; ++k) {
                    const uint64_t o = oBase + k;
                    uint64_t oHk = 0;
                    SeqMeta oSeq = MakeFixedSeq(o, numChunks, oHk);
                    targetHeadsBase_ = ws_.OwnerHeadsBase(o, t_);
                    RunPass0And1FA(oSeq, oHk, cBegin + oChunks, 2U, hChunks, oChunks, false);
                }
            }
            if (hChunks > 0U) {
                CoopSyncAll();
                if (isOwner) {
                    targetHeadsBase_ = ws_.headsBase;
                    RunFused1FBAndP2Pair2(mySeq, myHk, 0ULL, cBegin, oChunks, hChunks, winLen, false, isLastSeg, hasInitState);
                }
                if (!isLastSeg) {
                    CoopSyncAll();
                }
            }
        }

        // ---- Phase 2: Backward (+ Replay for s < numSegs - 1) ----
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
                    RunPass0And1FA(mySeq, myHk, cBegin, 2U, oChunks, 0U, true);
                    RunFused1FBAndP2Pair2(mySeq, myHk, 0ULL, cBegin, 0U, oChunks, winLen, (s == 0ULL), true, hasInitState);
                } else if (hChunks > 0U) {
                    for (uint64_t k = 0; k < 4ULL; ++k) {
                        const uint64_t o = oBase + k;
                        uint64_t oHk = 0;
                        SeqMeta oSeq = MakeFixedSeq(o, numChunks, oHk);
                        targetHeadsBase_ = ws_.OwnerHeadsBase(o, t_);
                        RunPass0And1FA(oSeq, oHk, cBegin + oChunks, 2U, hChunks, oChunks, false);
                    }
                }
                if (hChunks > 0U) {
                    CoopSyncAll();
                    if (isOwner) {
                        targetHeadsBase_ = ws_.headsBase;
                        RunFused1FBAndP2Pair2(mySeq, myHk, 0ULL, cBegin, oChunks, hChunks, winLen, false, true, hasInitState);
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
                    mBank_ = bank;
                    const uint32_t oLen = (m == 0) ? mLen : ((mLen >= 6U) ? (mLen - 3U) : mLen);
                    RunMiniPass0And1B(mySeq, myHk, cBegin, cStart, 2U, mLen);
                    RunPass3(mySeq, myHk, 0ULL, 2U, cBegin, cStart, mLen, isLastMini, hasDht);
                    RunPass4(mySeq, myHk, 2U, cBegin, cStart, mLen, false, 0U, oLen);
                } else if (stepIdx > 0U) {
                    const uint32_t mp = static_cast<uint32_t>(m + 1);
                    const uint32_t pStart = mp << 3;
                    const uint32_t pLen = (pStart + 8U < winLen) ? 8U : (winLen - pStart);
                    const uint32_t oLenP = (pLen >= 6U) ? (pLen - 3U) : pLen;
                    const uint32_t hLenP = pLen - oLenP;
                    if (hLenP > 0U) {
                        mBank_ = bank ^ 1U;
                        for (uint64_t k = 0; k < 4ULL; ++k) {
                            const uint64_t o = oBase + k;
                            uint64_t oHk = 0;
                            SeqMeta oSeq = MakeFixedSeq(o, numChunks, oHk);
                            targetHeadsBase_ = ws_.OwnerHeadsBase(o, t_);
                            RunPass4(oSeq, oHk, 2U, cBegin, pStart, pLen, true, oLenP, hLenP);
                        }
                    }
                }
                if (m > 0 || si > 0) {
                    CoopSyncAll();
                }
            }
        }
        mBank_ = 0U;
    }

private:
    __aicore__ inline void InitCubeEvents()
    {
        for (uint32_t e = 0; e < 8U; ++e) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(e);
        for (uint32_t s = 0; s < 2U; ++s) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
        for (uint32_t e = 0; e < 6U; ++e) AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(e);
    }

    __aicore__ inline void DrainCubeEvents()
    {
        for (uint32_t e = 0; e < 8U; ++e) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(e);
        for (uint32_t s = 0; s < 2U; ++s) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
        for (uint32_t e = 0; e < 6U; ++e) AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(e);
    }

    // ---- GM Workspace Pointers ----
    __aicore__ inline __gm__ Bf16 *ConstEye64Bf16() const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + Slot2Off64::CONST_EYE64_BF16);
    }
    __aicore__ inline __gm__ Bf16 *P12Bf16(uint32_t h, uint64_t off) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + h * Slot2Off64::P12_HEAD_STRIDE + off);
    }
    __aicore__ inline __gm__ Bf16 *P12AbgBf16(uint32_t sp, uint32_t h) const
    {
        return P12Bf16(h, sp == 0U ? Slot2Off64::P12_ABG_0 : Slot2Off64::P12_ABG_1);
    }
    __aicore__ inline __gm__ Bf16 *P12BvBf16(uint32_t sp, uint32_t h) const
    {
        return P12Bf16(h, sp == 0U ? Slot2Off64::P12_BV_0 : Slot2Off64::P12_BV_1);
    }
    __aicore__ inline __gm__ Bf16 *P12RkBf16(uint32_t sp, uint32_t h) const
    {
        return P12Bf16(h, sp == 0U ? Slot2Off64::P12_RK_0 : Slot2Off64::P12_RK_1);
    }
    __aicore__ inline __gm__ Bf16 *P12DsBf16(uint32_t h) const
    {
        return P12Bf16(h, Slot2Off64::P12_DS);
    }
    __aicore__ inline __gm__ Bf16 *Slot2Bf16(uint32_t h, uint64_t off) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + h * Slot2Off64::P23_HEAD_STRIDE + off);
    }
    __aicore__ inline __gm__ Bf16 *P4DirectBf16(uint32_t slot, uint32_t h, uint64_t off) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.scratchBase + slot * Slot2Off64::P4_SLOT_STRIDE + h * Slot2Off64::P4_D_HEAD_STRIDE + off);
    }
    __aicore__ inline __gm__ Bf16 *BlkPW(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.Blk16Off(ws_.offBlkPW, b2, h, k));
    }
    __aicore__ inline __gm__ Bf16 *BlkDOBV(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.Blk16Off(ws_.offBlkDOBV, b2, h, k));
    }
    __aicore__ inline __gm__ Bf16 *BlkRRK(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.Blk16Off(ws_.offBlkRRK, b2, h, k));
    }
    __aicore__ inline __gm__ Bf16 *BlkCqA(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.Blk16Off(ws_.offBlkCqA, b2, h, k));
    }
    __aicore__ inline __gm__ Bf16 *BlkM(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.Blk16Off(ws_.offBlkM, b2, h, k));
    }
    __aicore__ inline __gm__ Bf16 *MiniKK(uint32_t kkSlot, uint32_t mc) const
    {
        if (coopMode_ >= 2U) {
            return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.BlkKKOff(coopB3_, coopBlkOff_ + mc));
        }
        const uint64_t off = (kkSlot == 0U) ? ws_.offMiniKK0 : ws_.offMiniKK1;
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.sharedBase + off + mc * ws_.chunkMatBf16Stride);
    }
    __aicore__ inline __gm__ Bf16 *LbotBf16(uint32_t h, uint32_t kkSlot, uint32_t j) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.scratchBase + Slot2Off64::P1FA_LBOT_BASE +
            ((static_cast<uint64_t>(h) * 2ULL + kkSlot) * 8ULL + j) * 2048ULL);
    }
    __aicore__ inline __gm__ Bf16 *MiniQK(uint32_t mc) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.sharedBase + ws_.offMiniQK + mc * ws_.chunkMatBf16Stride);
    }
    __aicore__ inline uint64_t HeadBase(uint32_t h) const
    {
        return targetHeadsBase_ + static_cast<uint64_t>(h) * ws_.headSlotBytes;
    }
    __aicore__ inline __gm__ Bf16 *WinS(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadS + c * ws_.stateBf16Stride);
    }
    __aicore__ inline __gm__ Bf16 *WinR(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadR + c * ws_.chunkVStride);
    }
    __aicore__ inline __gm__ Bf16 *WinPRDOR(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadPRDOR + c * ws_.chunkPRDORStride);
    }
    __aicore__ inline __gm__ Bf16 *WinA(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadA + aBank_ * ws_.aBankStride + c * ws_.chunkMatBf16Stride);
    }
    __aicore__ inline __gm__ Bf16 *CacheA(uint32_t h, uint64_t globalC) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadCache + globalC * ws_.chunkCacheStride);
    }
    __aicore__ inline __gm__ Bf16 *MiniUP(uint32_t h, uint32_t mc) const
    {
        if (coopMode_ != 0U) {
            if (coopMode_ == 1U) return BlkRRK(coopB2_, h, coopBlkOff_ + mc);
            if (coopMode_ == 2U) return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + (static_cast<uint64_t>(h) * 8ULL + mc) * 8192ULL);
            return BlkPW(coopB2_, h, coopBlkOff_ + mc);
        }
        return reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadPSDOS + mBank_ * ws_.psdosBankStride + mc * ws_.chunkPSDOSStride);
    }
    __aicore__ inline __gm__ Bf16 *MiniM(uint32_t h, uint32_t mc) const
    {
        if (coopMode_ != 0U) {
            if (coopMode_ == 2U) return BlkM(coopB2_, h, coopBlkOff_ + mc);
            return BlkDOBV(coopB2_, h, coopBlkOff_ + mc);
        }
        return reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadPSDOS + mBank_ * ws_.psdosBankStride + mc * ws_.chunkPSDOSStride + ws_.chunkVStride);
    }
    __aicore__ inline __gm__ Bf16 *MiniWM(uint32_t h, uint32_t mc) const
    {
        if (coopMode_ != 0U) {
            if (coopMode_ == 2U) return BlkCqA(coopB2_, h, coopBlkOff_ + mc);
            return BlkRRK(coopB2_, h, coopBlkOff_ + mc);
        }
        return reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadWM + mBank_ * ws_.wmBankStride + mc * ws_.chunkKStride);
    }
    __aicore__ inline __gm__ Bf16 *MiniD(uint32_t h, uint32_t mc) const
    {
        if (coopMode_ != 0U) {
            const uint32_t b3 = (coopMode_ == 1U) ? 0U : coopB3_;
            return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.BlkDOff(b3, h, coopBlkOff_ + mc));
        }
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadD + mc * ws_.chunkMatBf16Stride);
    }

    // ---- Direct Zero-TLA AscendC L1 Load Primitives (Unified zN Layout!) ----
    // Every GM matrix (rows x cols, RowMajor) is loaded into L1 zN(rows, cols).
    // That single L1 slot can then be consumed as normal OR transposed A or B!
    template <uint32_t Rows, uint32_t Cols, uint32_t SrcD = Cols>
    __aicore__ inline void LoadGmToL1Ev(__gm__ Bf16 *ptr, uint32_t l1Id, uint32_t evId)
    {
        AscendC::GlobalTensor<Bf16> gmT;
        gmT.SetGlobalBuffer(ptr);
        AscendC::Nd2NzParams nd2nz;
        nd2nz.ndNum = 1;
        nd2nz.nValue = Rows;
        nd2nz.dValue = Cols;
        nd2nz.srcNdMatrixStride = 0;
        nd2nz.srcDValue = SrcD;
        nd2nz.dstNzC0Stride = Rows;
        nd2nz.dstNzNStride = 1;
        nd2nz.dstNzMatrixStride = 0;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evId);
        AscendC::DataCopy(l1_[l1Id * L1_SLOT_ELEMS], gmT, nd2nz);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evId);
    }

    template <uint32_t Rows, uint32_t Cols, uint32_t SrcD = Cols>
    __aicore__ inline void LoadGmToL1(__gm__ Bf16 *ptr, uint32_t l1Id)
    {
        LoadGmToL1Ev<Rows, Cols, SrcD>(ptr, l1Id, l1Id);
    }

    __aicore__ inline void LoadStrided64x128ToL1Ev(__gm__ Bf16 *ptr, uint32_t validRows, uint32_t tokStride, uint32_t l1Id, uint32_t evId, bool noL2 = false)
    {
        auto dst = l1_[l1Id * L1_SLOT_ELEMS];
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evId);
        if (validRows < BT) {
            AscendC::InitConstValueParams<Bf16> zero{1, static_cast<uint16_t>((BT * KD) / FRAC), 0, Bf16(0)};
            AscendC::InitConstValue(dst, zero);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        if (validRows > 0U) {
            AscendC::GlobalTensor<Bf16> gmT;
            gmT.SetGlobalBuffer(ptr);
            if (noL2) gmT.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::Nd2NzParams nd2nz;
            nd2nz.ndNum = 1;
            nd2nz.nValue = static_cast<uint16_t>(validRows);
            nd2nz.dValue = KD;
            nd2nz.srcNdMatrixStride = 0;
            nd2nz.srcDValue = static_cast<uint16_t>(tokStride);
            nd2nz.dstNzC0Stride = BT;
            nd2nz.dstNzNStride = 1;
            nd2nz.dstNzMatrixStride = 0;
            AscendC::DataCopy(dst, gmT, nd2nz);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evId);
    }

    __aicore__ inline void LoadStrided64x128ToL1(__gm__ Bf16 *ptr, uint32_t validRows, uint32_t tokStride, uint32_t l1Id, bool noL2 = false)
    {
        LoadStrided64x128ToL1Ev(ptr, validRows, tokStride, l1Id, l1Id, noL2);
    }

    __aicore__ inline void LoadKToL1(const SeqMeta &seq, uint64_t hk, uint64_t cBegin, uint32_t c, uint32_t l1Id)
    {
        const uint64_t chunkTok = (cBegin + c) * BT;
        const uint32_t valid = (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
        const uint64_t off = t_->kOffset + seq.batch * t_->kBatchStride +
                             (seq.seqStart + chunkTok) * t_->kTokenStride + hk * t_->kHeadStride;
        LoadStrided64x128ToL1(kRaw_ + off, valid, static_cast<uint32_t>(t_->kTokenStride), l1Id, disableL2Stream_);
    }

    __aicore__ inline void LoadQToL1(const SeqMeta &seq, uint64_t hk, uint64_t cBegin, uint32_t c, uint32_t l1Id)
    {
        const uint64_t chunkTok = (cBegin + c) * BT;
        const uint32_t valid = (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
        const uint64_t off = t_->qOffset + seq.batch * t_->qBatchStride +
                             (seq.seqStart + chunkTok) * t_->qTokenStride + hk * t_->qHeadStride;
        LoadStrided64x128ToL1(qRaw_ + off, valid, static_cast<uint32_t>(t_->qTokenStride), l1Id, disableL2Stream_);
    }

    __aicore__ inline void LoadDOToL1Ev(const SeqMeta &seq, uint64_t hv, uint64_t cBegin, uint32_t c, uint32_t l1Id, uint32_t evId)
    {
        const uint64_t chunkTok = (cBegin + c) * BT;
        const uint32_t valid = (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
        if (t_->layoutCode == LAYOUT_BNSD) {
            const uint64_t off = ((seq.batch * t_->hv + hv) * t_->seqLen + seq.seqStart + chunkTok) * VD;
            LoadStrided64x128ToL1Ev(dORaw_ + off, valid, VD, l1Id, evId, disableL2DO_);
        } else {
            const uint64_t off = ((seq.batch * t_->seqLen + seq.seqStart + chunkTok) * t_->hv + hv) * VD;
            LoadStrided64x128ToL1Ev(dORaw_ + off, valid, static_cast<uint32_t>(t_->hv * VD), l1Id, evId, disableL2DO_);
        }
    }

    __aicore__ inline void LoadDOToL1(const SeqMeta &seq, uint64_t hv, uint64_t cBegin, uint32_t c, uint32_t l1Id)
    {
        LoadDOToL1Ev(seq, hv, cBegin, c, l1Id, l1Id);
    }

    // ---- 16-KiB Half-Slot L1 Primitives (32 half-slots: 0..7=K[0..7], 8..15=Q[0..7], 16..31=work!) ----
    template <uint32_t Rows, uint32_t Cols, uint32_t SrcD = Cols>
    __aicore__ inline void LoadGmToL1Half(__gm__ Bf16 *ptr, uint32_t halfId, uint32_t evId)
    {
        AscendC::GlobalTensor<Bf16> gmT;
        gmT.SetGlobalBuffer(ptr);
        AscendC::Nd2NzParams nd2nz;
        nd2nz.ndNum = 1;
        nd2nz.nValue = Rows;
        nd2nz.dValue = Cols;
        nd2nz.srcNdMatrixStride = 0;
        nd2nz.srcDValue = SrcD;
        nd2nz.dstNzC0Stride = Rows;
        nd2nz.dstNzNStride = 1;
        nd2nz.dstNzMatrixStride = 0;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evId);
        AscendC::DataCopy(l1_[halfId * L1_HALF_ELEMS], gmT, nd2nz);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evId);
    }

    __aicore__ inline void LoadStrided64x128ToL1Half(
        __gm__ Bf16 *ptr, uint32_t validRows, uint32_t tokStride, uint32_t halfId, uint32_t evId, bool noL2 = false)
    {
        auto dst = l1_[halfId * L1_HALF_ELEMS];
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evId);
        if (validRows < BT) {
            AscendC::InitConstValueParams<Bf16> zero{1, static_cast<uint16_t>((BT * KD) / FRAC), 0, Bf16(0)};
            AscendC::InitConstValue(dst, zero);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        if (validRows > 0U) {
            AscendC::GlobalTensor<Bf16> gmT;
            gmT.SetGlobalBuffer(ptr);
            if (noL2) gmT.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::Nd2NzParams nd2nz;
            nd2nz.ndNum = 1;
            nd2nz.nValue = static_cast<uint16_t>(validRows);
            nd2nz.dValue = KD;
            nd2nz.srcNdMatrixStride = 0;
            nd2nz.srcDValue = static_cast<uint16_t>(tokStride);
            nd2nz.dstNzC0Stride = BT;
            nd2nz.dstNzNStride = 1;
            nd2nz.dstNzMatrixStride = 0;
            AscendC::DataCopy(dst, gmT, nd2nz);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evId);
    }

    __aicore__ inline void LoadKToL1Half(const SeqMeta &seq, uint64_t hk, uint64_t cBegin, uint32_t c, uint32_t halfId, uint32_t evId)
    {
        const uint64_t chunkTok = (cBegin + c) * BT;
        const uint32_t valid = (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
        const uint64_t off = t_->kOffset + seq.batch * t_->kBatchStride +
                             (seq.seqStart + chunkTok) * t_->kTokenStride + hk * t_->kHeadStride;
        LoadStrided64x128ToL1Half(kRaw_ + off, valid, static_cast<uint32_t>(t_->kTokenStride), halfId, evId, disableL2Stream_);
    }

    __aicore__ inline void LoadQToL1Half(const SeqMeta &seq, uint64_t hk, uint64_t cBegin, uint32_t c, uint32_t halfId, uint32_t evId)
    {
        const uint64_t chunkTok = (cBegin + c) * BT;
        const uint32_t valid = (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
        const uint64_t off = t_->qOffset + seq.batch * t_->qBatchStride +
                             (seq.seqStart + chunkTok) * t_->qTokenStride + hk * t_->qHeadStride;
        LoadStrided64x128ToL1Half(qRaw_ + off, valid, static_cast<uint32_t>(t_->qTokenStride), halfId, evId, disableL2Stream_);
    }

    __aicore__ inline void LoadDOToL1Half(const SeqMeta &seq, uint64_t hv, uint64_t cBegin, uint32_t c, uint32_t halfId, uint32_t evId)
    {
        const uint64_t chunkTok = (cBegin + c) * BT;
        const uint32_t valid = (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
        if (t_->layoutCode == LAYOUT_BNSD) {
            const uint64_t off = ((seq.batch * t_->hv + hv) * t_->seqLen + seq.seqStart + chunkTok) * VD;
            LoadStrided64x128ToL1Half(dORaw_ + off, valid, VD, halfId, evId, false);
        } else {
            const uint64_t off = ((seq.batch * t_->seqLen + seq.seqStart + chunkTok) * t_->hv + hv) * VD;
            LoadStrided64x128ToL1Half(dORaw_ + off, valid, static_cast<uint32_t>(t_->hv * VD), halfId, evId, false);
        }
    }

    template <bool TransA, uint32_t M, uint32_t K>
    __aicore__ inline void LoadL1HalfToL0A(uint32_t s, uint32_t halfIdA)
    {
        constexpr uint32_t mF = M / FRAC;
        constexpr uint32_t kF = K / FRAC;
        auto dst = l0a_[s * L0A_SLOT_ELEMS];
        auto src = l1_[halfIdA * L1_HALF_ELEMS];
        if constexpr (TransA) {
            AscendC::LoadData2DParams p;
            p.startIndex = 0; p.repeatTimes = static_cast<uint8_t>(mF * kF);
            p.srcStride = 1; p.sid = 0; p.dstGap = 0; p.ifTranspose = true; p.addrMode = 0;
            AscendC::LoadData(dst, src, p);
        } else {
            AscendC::LoadData2DParams p;
            p.startIndex = 0; p.repeatTimes = static_cast<uint8_t>(kF);
            p.srcStride = static_cast<uint16_t>(mF); p.sid = 0; p.dstGap = 0; p.ifTranspose = false; p.addrMode = 0;
            #pragma unroll
            for (uint32_t i = 0; i < mF; ++i) {
                AscendC::LoadData(dst[i * kF * FRAC_ELEMS], src[i * FRAC_ELEMS], p);
            }
        }
    }

    template <bool TransB, uint32_t K, uint32_t N>
    __aicore__ inline void LoadL1HalfToL0B(uint32_t s, uint32_t halfIdB)
    {
        constexpr uint32_t kF = K / FRAC;
        constexpr uint32_t nF = N / FRAC;
        auto dst = l0b_[s * L0B_SLOT_ELEMS];
        auto src = l1_[halfIdB * L1_HALF_ELEMS];
        if constexpr (TransB) {
            AscendC::LoadData2DParams p;
            p.startIndex = 0; p.repeatTimes = static_cast<uint8_t>(kF * nF);
            p.srcStride = 1; p.sid = 0; p.dstGap = 0; p.ifTranspose = false; p.addrMode = 0;
            AscendC::LoadData(dst, src, p);
        } else {
            AscendC::LoadData2DParams p;
            p.startIndex = 0; p.repeatTimes = static_cast<uint8_t>(nF);
            p.srcStride = static_cast<uint16_t>(kF); p.sid = 0; p.dstGap = 0; p.ifTranspose = true; p.addrMode = 0;
            #pragma unroll
            for (uint32_t i = 0; i < kF; ++i) {
                AscendC::LoadData(dst[i * nF * FRAC_ELEMS], src[i * FRAC_ELEMS], p);
            }
        }
    }

    template <bool TransA, bool TransB, uint32_t M, uint32_t N, uint32_t K, typename OutT, uint32_t DstStride = N>
    __aicore__ inline void MmadHalfAsync(
        uint32_t halfA, uint32_t evA, bool waitA, bool releaseA,
        uint32_t halfB, uint32_t evB, bool waitB, bool releaseB,
        __gm__ OutT *cPtr)
    {
        const uint32_t s = curL0_;
        curL0_ ^= 1U;
        if (waitA) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evA);
        if (waitB) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evB);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
        LoadL1HalfToL0A<TransA, M, K>(s, halfA);
        LoadL1HalfToL0B<TransB, K, N>(s, halfB);
        if (releaseA) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evA);
        if (releaseB) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evB);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
        IssueMmad<M, N, K>(s, true, 3U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
        IssueFixpipe<OutT, M, N, DstStride>(s, cPtr);
    }

    template <uint32_t M, uint32_t N, uint32_t K, typename OutT>
    __aicore__ inline void MmadCR2AccumHalfAsync(
        uint32_t halfA1, uint32_t halfB1, uint32_t evB1,
        uint32_t halfA2, uint32_t halfB2, uint32_t evB2, bool releaseB2,
        __gm__ OutT *outPtr)
    {
        const uint32_t s1 = curL0_;
        const uint32_t s2 = s1 ^ 1U;
        curL0_ = s2;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evB1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s1);
        LoadL1HalfToL0A<true,  M, K>(s1, halfA1);
        LoadL1HalfToL0B<false, K, N>(s1, halfB1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evB1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s1);
        IssueMmad<M, N, K>(s1, true, 2U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evB2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s2);
        LoadL1HalfToL0A<true,  M, K>(s2, halfA2);
        LoadL1HalfToL0B<false, K, N>(s2, halfB2);
        if (releaseB2) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evB2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::MmadParams mma;
        mma.m = M; mma.n = N; mma.k = K;
        mma.unitFlag = 3U; mma.cmatrixInitVal = false; mma.cmatrixSource = false;
        AscendC::Mmad(l0c_[s1 * L0C_SLOT_ELEMS], l0a_[s2 * L0A_SLOT_ELEMS], l0b_[s2 * L0B_SLOT_ELEMS], mma);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s2);
        IssueFixpipe<OutT, M, N, N>(s1, outPtr);
    }

    __aicore__ inline void MmadP4BAllHalfAsync(
        uint32_t halfGq, uint32_t evGq, uint32_t halfQ,
        uint32_t halfGkb, uint32_t evGkb, uint32_t halfK,
        __gm__ Bf16 *outPtr)
    {
        const uint32_t s1 = curL0_;
        const uint32_t s2 = s1 ^ 1U;
        curL0_ = s2;

        // Term 1 (s1): Gamma_q^T @ Q (Gamma_q already waited in Gamma_q@K; release evGq now!)
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s1);
        LoadL1HalfToL0A<true,  BT, BT>(s1, halfGq);
        LoadL1HalfToL0B<false, BT, KD>(s1, halfQ);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evGq);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s1);
        IssueMmad<BT, KD, BT>(s1, true, 2U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s1);

        // Term 2 (s2): Gamma_kb^T @ K (keep K in L0B[s2] for Term 3!)
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evGkb);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s2);
        LoadL1HalfToL0A<true,  BT, BT>(s2, halfGkb);
        LoadL1HalfToL0B<false, BT, KD>(s2, halfK);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::MmadParams mma2;
        mma2.m = BT; mma2.n = KD; mma2.k = BT;
        mma2.unitFlag = 2U; mma2.cmatrixInitVal = false; mma2.cmatrixSource = false;
        AscendC::Mmad(l0c_[s1 * L0C_SLOT_ELEMS], l0a_[s2 * L0A_SLOT_ELEMS], l0b_[s2 * L0B_SLOT_ELEMS], mma2);

        // Term 3 (l0a_[s1], resident l0b_[s2]): Gamma_kb @ K
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s1);
        LoadL1HalfToL0A<false, BT, BT>(s1, halfGkb);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evGkb);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s1);
        AscendC::MmadParams mma3;
        mma3.m = BT; mma3.n = KD; mma3.k = BT;
        mma3.unitFlag = 3U; mma3.cmatrixInitVal = false; mma3.cmatrixSource = false;
        AscendC::Mmad(l0c_[s1 * L0C_SLOT_ELEMS], l0a_[s1 * L0A_SLOT_ELEMS], l0b_[s2 * L0B_SLOT_ELEMS], mma3);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s2);
        IssueFixpipe<Bf16, BT, KD, KD>(s1, outPtr);
    }

    template <uint32_t M, uint32_t N>
    __aicore__ inline void IssueFixpipeToL1Half(uint32_t s, uint32_t dstHalfId, uint8_t unitFlag = 3U)
    {
        AscendC::FixpipeParamsV220 fp;
        fp.nSize = N;
        fp.mSize = M;
        fp.srcStride = M;
        fp.dstStride = M;
        fp.quantPre = QuantMode_t::F322BF16;
        fp.reluEn = false;
        fp.unitFlag = unitFlag;
        AscendC::Fixpipe<Bf16, float, AscendC::CFG_NZ>(l1_[dstHalfId * L1_HALF_ELEMS], l0c_[s * L0C_SLOT_ELEMS], fp);
    }

    template <bool TransA, bool TransB, uint32_t M, uint32_t N, uint32_t K>
    __aicore__ inline void MmadHalfToL1NoEvAsync(
        uint32_t halfA, uint32_t evA, bool waitA, bool releaseA,
        uint32_t halfB, uint32_t evB, bool waitB, bool releaseB,
        uint32_t dstHalfId)
    {
        const uint32_t s = curL0_;
        curL0_ ^= 1U;
        if (waitA) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evA);
        if (waitB) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evB);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
        LoadL1HalfToL0A<TransA, M, K>(s, halfA);
        LoadL1HalfToL0B<TransB, K, N>(s, halfB);
        if (releaseA) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evA);
        if (releaseB) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evB);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
        IssueMmad<M, N, K>(s, true, 3U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
        IssueFixpipeToL1Half<M, N>(s, dstHalfId, 3U);
    }

    // ---- Direct Zero-TLA L1 -> L0A / L0B Primitives ----
    template <bool TransA, uint32_t M, uint32_t K>
    __aicore__ inline void LoadL1ToL0A(uint32_t s, uint32_t idA)
    {
        constexpr uint32_t mF = M / FRAC;
        constexpr uint32_t kF = K / FRAC;
        auto dst = l0a_[s * L0A_SLOT_ELEMS];
        auto src = l1_[idA * L1_SLOT_ELEMS];
        if constexpr (TransA) {
            // L1 holds zN(K, M): fractals already in (m_blk, k_blk) order; transpose inside each 16x16!
            AscendC::LoadData2DParams p;
            p.startIndex = 0;
            p.repeatTimes = static_cast<uint8_t>(mF * kF);
            p.srcStride = 1;
            p.sid = 0;
            p.dstGap = 0;
            p.ifTranspose = true;
            p.addrMode = 0;
            AscendC::LoadData(dst, src, p);
        } else {
            // L1 holds zN(M, K): stride mF across k_blk, no intra-fractal transpose!
            AscendC::LoadData2DParams p;
            p.startIndex = 0;
            p.repeatTimes = static_cast<uint8_t>(kF);
            p.srcStride = static_cast<uint16_t>(mF);
            p.sid = 0;
            p.dstGap = 0;
            p.ifTranspose = false;
            p.addrMode = 0;
            #pragma unroll
            for (uint32_t i = 0; i < mF; ++i) {
                AscendC::LoadData(dst[i * kF * FRAC_ELEMS], src[i * FRAC_ELEMS], p);
            }
        }
    }

    template <bool TransB, uint32_t K, uint32_t N>
    __aicore__ inline void LoadL1ToL0B(uint32_t s, uint32_t idB)
    {
        constexpr uint32_t kF = K / FRAC;
        constexpr uint32_t nF = N / FRAC;
        auto dst = l0b_[s * L0B_SLOT_ELEMS];
        auto src = l1_[idB * L1_SLOT_ELEMS];
        if constexpr (TransB) {
            // L1 holds zN(N, K): fractals already in (k_blk, n_blk) order and (n, k) intra-fractal!
            AscendC::LoadData2DParams p;
            p.startIndex = 0;
            p.repeatTimes = static_cast<uint8_t>(kF * nF);
            p.srcStride = 1;
            p.sid = 0;
            p.dstGap = 0;
            p.ifTranspose = false;
            p.addrMode = 0;
            AscendC::LoadData(dst, src, p);
        } else {
            // L1 holds zN(K, N): stride kF across n_blk, transpose (k, n) -> (n, k)!
            AscendC::LoadData2DParams p;
            p.startIndex = 0;
            p.repeatTimes = static_cast<uint8_t>(nF);
            p.srcStride = static_cast<uint16_t>(kF);
            p.sid = 0;
            p.dstGap = 0;
            p.ifTranspose = true;
            p.addrMode = 0;
            #pragma unroll
            for (uint32_t i = 0; i < kF; ++i) {
                AscendC::LoadData(dst[i * nF * FRAC_ELEMS], src[i * FRAC_ELEMS], p);
            }
        }
    }

    template <uint32_t M, uint32_t N, uint32_t K>
    __aicore__ inline void IssueMmad(uint32_t s, bool initC, uint8_t unitFlag = 3U)
    {
        AscendC::MmadParams mma;
        mma.m = M;
        mma.n = N;
        mma.k = K;
        mma.unitFlag = unitFlag;
        mma.cmatrixInitVal = initC;
        mma.cmatrixSource = false;
        AscendC::Mmad(l0c_[s * L0C_SLOT_ELEMS], l0a_[s * L0A_SLOT_ELEMS], l0b_[s * L0B_SLOT_ELEMS], mma);
    }

    template <typename OutT, uint32_t M, uint32_t N, uint32_t DstStride = N>
    __aicore__ inline void IssueFixpipe(uint32_t s, __gm__ OutT *cPtr, uint8_t unitFlag = 3U)
    {
        AscendC::GlobalTensor<OutT> cGmT;
        cGmT.SetGlobalBuffer(cPtr);
        AscendC::FixpipeParamsV220 fp;
        fp.nSize = N;
        fp.mSize = M;
        fp.srcStride = M;
        fp.dstStride = DstStride;
        fp.quantPre = std::is_same_v<OutT, Bf16> ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
        fp.reluEn = false;
        fp.unitFlag = unitFlag;
        AscendC::Fixpipe<OutT, float, AscendC::CFG_ROW_MAJOR>(cGmT, l0c_[s * L0C_SLOT_ELEMS], fp);
    }

    template <uint32_t M, uint32_t N>
    __aicore__ inline void IssueFixpipeToL1(uint32_t s, uint32_t dstL1Id, uint8_t unitFlag = 3U)
    {
        AscendC::FixpipeParamsV220 fp;
        fp.nSize = N;
        fp.mSize = M;
        fp.srcStride = M;
        fp.dstStride = M; // contiguous zN(M, N) in L1 (units of 32B: M*16*2B/32B = M)
        fp.quantPre = QuantMode_t::F322BF16;
        fp.reluEn = false;
        fp.unitFlag = unitFlag;
        AscendC::Fixpipe<Bf16, float, AscendC::CFG_NZ>(l1_[dstL1Id * L1_SLOT_ELEMS], l0c_[s * L0C_SLOT_ELEMS], fp);
    }

    // Mmad directly L0C -> L1 zN (ZERO GM write, ZERO FIX_MTE2 barrier!)
    template <bool TransA, bool TransB, uint32_t M, uint32_t N, uint32_t K>
    __aicore__ inline void MmadToL1Async(
        uint32_t idA, bool waitA, bool releaseA,
        uint32_t idB, bool waitB, bool releaseB,
        uint32_t dstL1Id, uint32_t fixEvId)
    {
        const uint32_t s = curL0_;
        curL0_ ^= 1U;

        if (waitA) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idA);
        if (waitB) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idB);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
        LoadL1ToL0A<TransA, M, K>(s, idA);
        LoadL1ToL0B<TransB, K, N>(s, idB);
        if (releaseA) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idA);
        if (releaseB) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idB);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
        IssueMmad<M, N, K>(s, true, 3U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(fixEvId);
        IssueFixpipeToL1<M, N>(s, dstL1Id);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(fixEvId);
    }

    // Mmad consuming one L1 operand produced by MmadToL1Async (FIX_MTE1 / MTE1_FIX synced!)
    template <bool TransA, bool TransB, bool L1FromFixA, uint32_t M, uint32_t N, uint32_t K, typename OutT, uint32_t DstStride = N>
    __aicore__ inline void MmadFromFixL1Async(
        uint32_t idA, uint32_t idB, uint32_t fixEvId, __gm__ OutT *cPtr)
    {
        const uint32_t s = curL0_;
        curL0_ ^= 1U;

        if constexpr (L1FromFixA) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(fixEvId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idB);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idA);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(fixEvId);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
        LoadL1ToL0A<TransA, M, K>(s, idA);
        LoadL1ToL0B<TransB, K, N>(s, idB);
        if constexpr (L1FromFixA) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(fixEvId);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idB);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idA);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(fixEvId);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
        IssueMmad<M, N, K>(s, true, 3U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
        IssueFixpipe<OutT, M, N, DstStride>(s, cPtr);
    }

    // ---- Async Pipelined Direct Mmad (Hardware unitFlag=3 M<->FIX zero-barrier!) ----
    template <bool TransA, bool TransB, uint32_t M, uint32_t N, uint32_t K, typename OutT, uint32_t DstStride = N>
    __aicore__ inline void MmadAsync(
        uint32_t idA, bool waitA, bool releaseA,
        uint32_t idB, bool waitB, bool releaseB,
        __gm__ OutT *cPtr)
    {
        const uint32_t s = curL0_;
        curL0_ ^= 1U;

        if (waitA) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idA);
        if (waitB) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idB);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
        LoadL1ToL0A<TransA, M, K>(s, idA);
        LoadL1ToL0B<TransB, K, N>(s, idB);
        if (releaseA) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idA);
        if (releaseB) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idB);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
        IssueMmad<M, N, K>(s, true, 3U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
        IssueFixpipe<OutT, M, N, DstStride>(s, cPtr);
    }

    // 2-Term Dual-L0 Accumulate: A1^T @ B1 + A2^T @ B2 (overlaps Term 2 L1->L0 load with Term 1 Mmad!)
    template <uint32_t M, uint32_t N, uint32_t K, typename OutT>
    __aicore__ inline void MmadCR2AccumAsync(
        uint32_t idA1, bool waitA1, bool releaseA1,
        uint32_t idB1, bool waitB1, bool releaseB1,
        uint32_t idA2, bool waitA2, bool releaseA2,
        uint32_t idB2, uint32_t evB2, bool waitB2, bool releaseB2,
        __gm__ OutT *outPtr)
    {
        const uint32_t s1 = curL0_;
        const uint32_t s2 = s1 ^ 1U;
        curL0_ = s2;

        if (waitA1) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idA1);
        if (waitB1) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idB1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s1);
        LoadL1ToL0A<true, M, K>(s1, idA1);
        LoadL1ToL0B<false, K, N>(s1, idB1);
        if (releaseA1) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idA1);
        if (releaseB1) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idB1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s1);
        IssueMmad<M, N, K>(s1, true, 2U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s1);

        if (waitA2) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idA2);
        if (waitB2) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evB2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s2);
        LoadL1ToL0A<true, M, K>(s2, idA2);
        LoadL1ToL0B<false, K, N>(s2, idB2);
        if (releaseA2) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idA2);
        if (releaseB2) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evB2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::MmadParams mma;
        mma.m = M; mma.n = N; mma.k = K;
        mma.unitFlag = 3U; mma.cmatrixInitVal = false; mma.cmatrixSource = false;
        AscendC::Mmad(l0c_[s1 * L0C_SLOT_ELEMS], l0a_[s2 * L0A_SLOT_ELEMS], l0b_[s2 * L0B_SLOT_ELEMS], mma);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s2);
        IssueFixpipe<OutT, M, N, N>(s1, outPtr);
    }

    // 2-Term Dual-L0 Accumulate for Pass 4 dQ: Gamma_q @ K + dO_sg @ S^T -> P4_D_AQ (eliminates AIV dOS load/cast/add!)
    __aicore__ inline void MmadP4DqFusedAsync(
        uint32_t idGq, uint32_t idK, bool waitK, bool releaseK,
        uint32_t idDos, uint32_t idS, __gm__ Bf16 *outPtr)
    {
        const uint32_t s1 = curL0_;
        const uint32_t s2 = s1 ^ 1U;
        curL0_ = s2;

        // Term 1 (s1): Gamma_q @ K (keep Gamma_q in L1 for MmadP4BAllAsync!)
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idGq);
        if (waitK) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idK);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s1);
        LoadL1ToL0A<false, BT, BT>(s1, idGq);
        LoadL1ToL0B<false, BT, KD>(s1, idK);
        if (releaseK) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idK);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s1);
        IssueMmad<BT, KD, BT>(s1, true, 2U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s1);

        // Term 2 (s2): dO_sg @ S^T accumulated directly into l0c_[s1]!
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idDos);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idS);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s2);
        LoadL1ToL0A<false, BT, VD>(s2, idDos);
        LoadL1ToL0B<true,  VD, KD>(s2, idS);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idDos);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idS);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::MmadParams mma2;
        mma2.m = BT; mma2.n = KD; mma2.k = VD;
        mma2.unitFlag = 3U; mma2.cmatrixInitVal = false; mma2.cmatrixSource = false;
        AscendC::Mmad(l0c_[s1 * L0C_SLOT_ELEMS], l0a_[s2 * L0A_SLOT_ELEMS], l0b_[s2 * L0B_SLOT_ELEMS], mma2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s2);
        IssueFixpipe<Bf16, BT, KD, KD>(s1, outPtr);
    }

    // 3-Term Dual-L0 Accumulate for Pass 4: Gamma_q^T @ Q + Gamma_kb^T @ K + Gamma_kb @ K
    // Ping-pongs L0A/L0B across Terms 1->2->3 AND reuses K in L0B[s2] for Term 3!
    __aicore__ inline void MmadP4BAllAsync(
        uint32_t idGq, uint32_t idQ, bool waitQ, bool releaseQ,
        uint32_t idGkb, uint32_t idK, bool waitK, bool releaseK,
        __gm__ Bf16 *outPtr)
    {
        const uint32_t s1 = curL0_;
        const uint32_t s2 = s1 ^ 1U;
        curL0_ = s2;

        // Term 1 (s1): Gamma_q^T @ Q (Gamma_q already waited in DqFused; release it now!)
        if (waitQ) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idQ);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s1);
        LoadL1ToL0A<true, BT, BT>(s1, idGq);
        LoadL1ToL0B<false, BT, KD>(s1, idQ);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idGq);
        if (releaseQ) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idQ);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s1);
        IssueMmad<BT, KD, BT>(s1, true, 2U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s1);

        // Term 2 (s2): Gamma_kb^T @ K (overlaps with Term 1 Mmad; keep K in L0B[s2] for Term 3!)
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idGkb);
        if (waitK) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idK);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s2);
        LoadL1ToL0A<true, BT, BT>(s2, idGkb);
        LoadL1ToL0B<false, BT, KD>(s2, idK);
        if (releaseK) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idK);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::MmadParams mma2;
        mma2.m = BT; mma2.n = KD; mma2.k = BT;
        mma2.unitFlag = 2U; mma2.cmatrixInitVal = false; mma2.cmatrixSource = false;
        AscendC::Mmad(l0c_[s1 * L0C_SLOT_ELEMS], l0a_[s2 * L0A_SLOT_ELEMS], l0b_[s2 * L0B_SLOT_ELEMS], mma2);

        // Term 3 (l0a_[s1], resident l0b_[s2]): Gamma_kb @ K (overlaps L0A[s1] load with Term 2 Mmad!)
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s1);
        LoadL1ToL0A<false, BT, BT>(s1, idGkb);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idGkb);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s1);
        AscendC::MmadParams mma3;
        mma3.m = BT; mma3.n = KD; mma3.k = BT;
        mma3.unitFlag = 3U; mma3.cmatrixInitVal = false; mma3.cmatrixSource = false;
        AscendC::Mmad(l0c_[s1 * L0C_SLOT_ELEMS], l0a_[s1 * L0A_SLOT_ELEMS], l0b_[s2 * L0B_SLOT_ELEMS], mma3);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s2);
        IssueFixpipe<Bf16, BT, KD, KD>(s1, outPtr);
    }

    // ---- PASS 0 + 1F-A: Double-Buffered K & WinA_bot Prefetch + Early PRPS_0 for pairCount==2 ----
    __aicore__ __attribute__((noinline)) void RunPass0And1FA(
        const SeqMeta &seq, uint64_t hk, uint64_t cBegin, uint32_t pairCount, uint32_t winLen,
        uint32_t dstBaseC = 0U, bool notifyPrps0 = true)
    {
        const uint32_t n0 = (winLen < 8U) ? winLen : 8U;
        if (n0 > 0U) {
            LoadKToL1(seq, hk, cBegin, 0U, 0U);
            for (uint32_t j = 0; j < n0; ++j) {
                const uint32_t p = j & 1U;
                if (j + 1U < n0) {
                    LoadKToL1(seq, hk, cBegin, j + 1U, p ^ 1U);
                }
                MmadAsync<false, true, BT, BT, KD, Bf16>(p, true, true, p, false, false, MiniKK(0U, j));
            }
        }
        NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_0);

        const bool earlyPrps0 = (pairCount == 2U) && notifyPrps0;
        uint32_t step = 0U;
        for (uint32_t c0 = 0; c0 < winLen; c0 += 8U) {
            const uint32_t blk = c0 >> 3;
            const uint32_t kkSlot = blk & 1U;
            const uint32_t cEnd = (c0 + 8U < winLen) ? (c0 + 8U) : winLen;

            if (c0 + 8U < winLen) {
                const uint32_t nxtSlot = kkSlot ^ 1U;
                const uint32_t nxtEnd = (c0 + 16U < winLen) ? (c0 + 16U) : winLen;
                LoadKToL1(seq, hk, cBegin, c0 + 8U, 0U);
                for (uint32_t c = c0 + 8U; c < nxtEnd; ++c) {
                    const uint32_t j = c - (c0 + 8U);
                    const uint32_t p = j & 1U;
                    if (c + 1U < nxtEnd) {
                        LoadKToL1(seq, hk, cBegin, c + 1U, p ^ 1U);
                    }
                    MmadAsync<false, true, BT, BT, KD, Bf16>(p, true, true, p, false, false, MiniKK(nxtSlot, j));
                }
                NotifyCross<PIPE_FIX>(nxtSlot == 0U ? FLAG_AIC_TO_AIV_0 : FLAG_AIC_TO_AIV_1);
            }

            for (uint32_t h = 0; h < pairCount; ++h) {
                WaitCross(FlagAivToAic(step & 1U));
                ++step;
                if (c0 < cEnd) {
                    const uint32_t gc0 = dstBaseC + c0;
                    LoadGmToL1<HBT, HBT>(LbotBf16(h, kkSlot, 0U), 0U);
                    LoadGmToL1<HBT, HBT, BT>(WinA(h, gc0), 2U);
                    LoadGmToL1<HBT, HBT, BT>(WinA(h, gc0) + HBT * BT + HBT, 6U);
                    for (uint32_t c = c0; c < cEnd; ++c) {
                        const uint32_t j = c - c0;
                        const uint32_t p = j & 1U;
                        const uint32_t np = p ^ 1U;
                        const uint32_t gc = dstBaseC + c;
                        if (c + 1U < cEnd) {
                            LoadGmToL1<HBT, HBT>(LbotBf16(h, kkSlot, j + 1U), np);
                            LoadGmToL1<HBT, HBT, BT>(WinA(h, gc + 1U), 2U + np);
                            LoadGmToL1<HBT, HBT, BT>(WinA(h, gc + 1U) + HBT * BT + HBT, 6U + np);
                        }
                        MmadToL1Async<false, false, HBT, HBT, HBT>(p, true, true, 2U + p, true, true, 4U + p, p);
                        MmadFromFixL1Async<false, false, false, HBT, HBT, HBT, Bf16, BT>(
                            6U + p, 4U + p, p, WinA(h, gc) + HBT * BT);
                    }
                }
            }
            // SPRINT V60: For pairCount==2, WinA[0..min(7,winLen-1)] are ready after c0==0!
            // AIV only consumes c=0..1 before waiting Cube's dS_0 (strictly after RunPass0And1FA completes!).
            if (earlyPrps0 && c0 == 0U) {
                NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_PRPS_0);
            }
        }
        Fence<AscendC::HardEvent::FIX_MTE2>();
        if (!earlyPrps0) {
            if (notifyPrps0) {
                NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_PRPS_0);
            } else {
                NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_PRPS_1);
            }
        }
    }

    // ---- SPRINT V51B: -W on l0c_[0] Overlapped 100% with Fixpipe(dS) on l0c_[1] + AIV S Update! ----
    // Preserves earliest possible NotifyCross(h), ZERO FIX_MTE1(-W) stall, ZERO blocking of dS!
    // L1Half layout:
    //   0..1:   -W ping-pong (h=0 -> 0 ev 2; h=1 -> 1 ev 3)
    //   6:      K(c) (ev 6); 7..8: -A_bg(sp, 0..1) (packed ev 7);
    //   16..17: WinA + 18..19: betaV (packed ev 0,1);
    //   20..23: WinS 32KiB x 2 (ev 2,3); 24..25: rK (ev 4,5);
    //   26..27: R ping-pong (MTE1_FIX/FIX_MTE1 0,1).
    __aicore__ inline void ComputeNegWOne(uint32_t h, bool waitEv, bool releaseEv)
    {
        const uint32_t fixEv = 2U + h;
        if (waitEv) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(7U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(6U);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0U);
        LoadL1HalfToL0A<false, BT, BT>(0U, 7U + h);
        LoadL1HalfToL0B<false, BT, KD>(0U, 6U);
        if (releaseEv) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(7U);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(6U);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0U);
        IssueMmad<BT, KD, BT>(0U, true, 3U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(fixEv);
        IssueFixpipeToL1Half<BT, KD>(0U, h, 3U);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(fixEv);
    }

    __aicore__ inline void LoadChunk1FBInputs(uint32_t c, uint32_t sp, bool loadAbg)
    {
        if (loadAbg) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(7U);
            AscendC::GlobalTensor<Bf16> g0, g1;
            g0.SetGlobalBuffer(P12AbgBf16(sp, 0U));
            g1.SetGlobalBuffer(P12AbgBf16(sp, 1U));
            AscendC::Nd2NzParams nAbg{1, BT, BT, 0, BT, BT, 1, 0};
            AscendC::DataCopy(l1_[7U * L1_HALF_ELEMS], g0, nAbg);
            AscendC::DataCopy(l1_[8U * L1_HALF_ELEMS], g1, nAbg);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(7U);
        }
        for (uint32_t h = 0; h < 2U; ++h) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(h);
            AscendC::GlobalTensor<Bf16> gA, gBv;
            gA.SetGlobalBuffer(WinA(h, c));
            gBv.SetGlobalBuffer(P12BvBf16(sp, h));
            AscendC::Nd2NzParams nA{1, BT, BT, 0, BT, BT, 1, 0};
            AscendC::Nd2NzParams nBv{1, BT, VD, 0, VD, BT, 1, 0};
            AscendC::DataCopy(l1_[(16U + h) * L1_HALF_ELEMS], gA, nA);
            AscendC::DataCopy(l1_[(18U + h) * L1_HALF_ELEMS], gBv, nBv);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(h);
            LoadGmToL1Half<BT, KD>(P12RkBf16(sp, h), 24U + h, 4U + h);
        }
    }

    __aicore__ __attribute__((noinline)) void RunFused1FBAndP2Pair2(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint64_t cBegin, uint32_t cStart, uint32_t mLen, uint32_t winLen,
        bool isFirstSeg, bool saveAllWinS, bool hasInitState)
    {
        (void)pairBegin;
        (void)winLen;
        if (mLen == 0U) return;
        const bool skipWS0 = (isFirstSeg && cStart == 0U && !hasInitState);

        // Prologue: prefetch K(cStart), wait 1FB(cStart), load chunk 0 inputs, precompute -W(0, h=0)!
        if (!skipWS0) {
            LoadKToL1Half(seq, hk, cBegin, cStart, 6U, 6U);
        } else if (mLen > 1U) {
            LoadKToL1Half(seq, hk, cBegin, cStart + 1U, 6U, 6U);
        }
        WaitCross(FLAG_AIV_TO_AIC_2);
        LoadChunk1FBInputs(cStart, 0U, !skipWS0);
        if (!skipWS0) {
            ComputeNegWOne(0U, true, false);
        }

        const uint32_t totalIt = mLen * 2U;
        for (uint32_t it = 0; it < totalIt; ++it) {
            const uint32_t j   = it >> 1;
            const uint32_t h   = it & 1U;
            const uint32_t c   = cStart + j;
            const uint32_t sp  = j & 1U;
            const uint32_t nsp = sp ^ 1U;
            const uint32_t cS  = saveAllWinS ? c : 0U;
            const bool skipWS  = (j == 0U && skipWS0);

            // Step 1: Wait AIV WinS(h) & overlap 32 KiB WinS MTE2 with Term 1 (WinA @ betaV)!
            WaitCross(FlagAivToAic(h));
            if (!skipWS) {
                LoadGmToL1Half<KD, VD>(WinS(h, cS), 20U + 2U * h, 2U + h);
            }

            // Step 2: Term 1: l0c_[0] = WinA(16+h) @ betaV(18+h) via l0a_[0], l0b_[0]
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(h);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0U);
            LoadL1HalfToL0A<false, BT, BT>(0U, 16U + h);
            LoadL1HalfToL0B<false, BT, VD>(0U, 18U + h);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(h);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0U);
            IssueMmad<BT, VD, BT>(0U, true, skipWS ? 3U : 2U);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0U);

            // Step 3: Term 2: l0c_[0] += -W(h) @ WinS(h) (-W(h) ALREADY in L1Half[h] -> ZERO FIX_MTE1 stall!)
            if (!skipWS) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(2U + h);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2U + h);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1U);
                LoadL1HalfToL0A<false, BT, KD>(1U, h);
                LoadL1HalfToL0B<false, KD, VD>(1U, 20U + 2U * h);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(2U + h);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2U + h);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1U);
                AscendC::MmadParams mma2;
                mma2.m = BT; mma2.n = VD; mma2.k = KD;
                mma2.unitFlag = 3U;
                mma2.cmatrixInitVal = false; mma2.cmatrixSource = false;
                AscendC::Mmad(l0c_[0], l0a_[L0A_SLOT_ELEMS], l0b_[L0B_SLOT_ELEMS], mma2);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1U);
            }

            // Step 4: SPRINT V54: Hardware unitFlag=2U/3U Dual-Fixpipe (ZERO M_FIX/FIX_M stalls!)
            if (saveAllWinS) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(h);
                IssueFixpipeToL1Half<BT, VD>(0U, 26U + h, 2U);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(h);
                IssueFixpipe<Bf16, BT, VD, VD>(0U, WinR(h, c), 3U);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(h);
                IssueFixpipeToL1Half<BT, VD>(0U, 26U + h, 3U);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(h);
            }

            // Step 5: Term 3: dS_h = rK(24+h)^T @ R(26+h) on l0c_[1] -> P12DsBf16(h) -> NotifyCross(h) IMMEDIATELY!
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(4U + h);
            LoadL1HalfToL0A<true, KD, BT>(0U, 24U + h);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(4U + h);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(h);
            LoadL1HalfToL0B<false, BT, VD>(0U, 26U + h);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(h);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0U);
            AscendC::MmadParams mma3;
            mma3.m = KD; mma3.n = VD; mma3.k = BT;
            mma3.unitFlag = 3U; mma3.cmatrixInitVal = true; mma3.cmatrixSource = false;
            AscendC::Mmad(l0c_[L0C_SLOT_ELEMS], l0a_[0], l0b_[0], mma3);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0U);
            IssueFixpipe<Bf16, KD, VD, VD>(1U, P12DsBf16(h), 3U);
            NotifyCross<PIPE_FIX>(FlagAicToAiv(h));

            // Step 6: Compute NEXT head's -W on l0c_[0] overlapped 100% with Fixpipe(dS_h) on l0c_[1] + AIV S update!
            if (h == 0U) {
                if (!skipWS) {
                    ComputeNegWOne(1U, false, true);
                    if (j + 1U < mLen) {
                        LoadKToL1Half(seq, hk, cBegin, c + 1U, 6U, 6U);
                    }
                }
            } else if (j + 1U < mLen) {
                WaitCross(FLAG_AIV_TO_AIC_2);
                LoadChunk1FBInputs(c + 1U, nsp, true);
                ComputeNegWOne(0U, true, false);
            }
        }
        Fence<AscendC::HardEvent::MTE1_FIX>();
        Fence<AscendC::HardEvent::FIX_MTE2>();
        curL0_ = 0U;
    }

    // ---- MINI-PASS 1F-B (<= 8 chunks): -W = (-A_bg) @ K DIRECTLY into L1Half[0..23] (ZERO MiniWM GM write/read!) ----
    __aicore__ __attribute__((noinline)) void RunMiniPass1FB(
        const SeqMeta &seq, uint64_t hk, uint64_t cBlkBegin, uint32_t pairCount, uint32_t mLen)
    {
        for (uint32_t j = 0; j < mLen; ++j) {
            const uint32_t evK = 6U + (j & 1U);
            const uint32_t hK  = 24U + (j & 1U);
            LoadKToL1Half(seq, hk, cBlkBegin, j, hK, evK);
            WaitCross(FlagAivToAic(2U + (j & 1U)));
            bool kWaited = false;
            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t p = (j * pairCount + h) & 1U;
                const bool isLastH = (h + 1U == pairCount);
                const uint32_t wHalf = j * pairCount + h;
                LoadGmToL1Half<BT, BT>(MiniD(h, j), 26U + p, p);
                MmadHalfToL1NoEvAsync<false, false, BT, KD, BT>(
                    26U + p, p, true, true, hK, evK, !kWaited, isLastH, wHalf);
                kWaited = true;
            }
        }
        Fence<AscendC::HardEvent::MTE1_MTE2>();
        Fence<AscendC::HardEvent::FIX_MTE1>();
    }

    // ---- MINI-PASS 2 (<= 8 chunks): Double-Buffered L1 (pairCount==2) + Overlapped rK L0A[0] Load! ----
    __aicore__ __attribute__((noinline)) void RunMiniPass2(
        uint32_t pairCount, uint32_t baseC, uint32_t c0, uint32_t mLen,
        bool isFirstBlockOfFirstSeg, bool saveAllWinS, bool hasInitState)
    {
        if (mLen == 0U) return;
        if (saveAllWinS) {
            Fence<AscendC::HardEvent::FIX_M>();
        }
        bool needFixM0 = false;

        if (pairCount == 2U) {
            // L1Half[0..15] = resident -W[j*2+h];
            // 16..17 = WinA (ev 0,1); 18..19 = MiniM (ev 2,3); 20..23 = WinS (ev 4,5);
            // 24..25 = MiniUP rK (ev 6,7); 26..27 = R ping-pong (FIX_MTE1/MTE1_FIX 0,1).
            const uint32_t totalIt = mLen * 2U;
            LoadGmToL1Half<BT, BT>(WinA(0U, baseC), 16U, 0U);
            LoadGmToL1Half<BT, VD>(MiniM(0U, 0U),   18U, 2U);

            for (uint32_t it = 0; it < totalIt; ++it) {
                const uint32_t j  = it >> 1;
                const uint32_t h  = it & 1U;
                const uint32_t p  = h;
                const uint32_t np = p ^ 1U;
                const uint32_t cS = saveAllWinS ? (c0 + j) : 0U;
                const bool skipWS = (j == 0U && isFirstBlockOfFirstSeg && !hasInitState);

                // Prefetch next (jN, hN)'s WinA + MiniM (+ MiniUP once jN > 0) overlapped with current head!
                if (it + 1U < totalIt) {
                    const uint32_t jN = (it + 1U) >> 1;
                    const uint32_t hN = (it + 1U) & 1U;
                    LoadGmToL1Half<BT, BT>(WinA(hN, baseC + jN), 16U + np, np);
                    LoadGmToL1Half<BT, VD>(MiniM(hN, jN),        18U + np, 2U + np);
                    if (jN > 0U) {
                        LoadGmToL1Half<BT, KD>(MiniUP(hN, jN), 24U + np, 6U + np);
                    }
                }

                // Wait AIV for WinS(h, cS) BEFORE Term 1 -> overlaps 32 KiB WinS MTE2 100% with Term 1 (WinA @ betaV)!
                WaitCross(FlagAivToAic(h));
                if (j == 0U) {
                    LoadGmToL1Half<BT, KD>(MiniUP(h, 0U), 24U + p, 6U + p);
                }
                if (!skipWS) {
                    LoadGmToL1Half<KD, VD>(WinS(h, cS), 20U + 2U * p, 4U + p);
                }

                // Term 1: l0c_[0] = WinA(16+p) @ MiniM(18+p) using l0a_[0], l0b_[0]
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2U + p);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0U);
                LoadL1HalfToL0A<false, BT, BT>(0U, 16U + p);
                LoadL1HalfToL0B<false, BT, VD>(0U, 18U + p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2U + p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0U);
                if (needFixM0) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0U); needFixM0 = false; }
                const uint8_t u1 = saveAllWinS ? 0U : (skipWS ? 3U : 2U);
                IssueMmad<BT, VD, BT>(0U, true, u1);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0U);

                if (!skipWS) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(4U + p);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1U);
                    LoadL1HalfToL0A<false, BT, KD>(1U, it);
                    LoadL1HalfToL0B<false, KD, VD>(1U, 20U + 2U * p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(4U + p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1U);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1U);
                    AscendC::MmadParams mma2;
                    mma2.m = BT; mma2.n = VD; mma2.k = KD;
                    mma2.unitFlag = saveAllWinS ? 0U : 3U;
                    mma2.cmatrixInitVal = false; mma2.cmatrixSource = false;
                    AscendC::Mmad(l0c_[0], l0a_[L0A_SLOT_ELEMS], l0b_[L0B_SLOT_ELEMS], mma2);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1U);
                }

                // Drain R -> L1Half[26+p] (and WinR ONLY if saveAllWinS!)
                if (saveAllWinS) {
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0U);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0U);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(p);
                    IssueFixpipeToL1Half<BT, VD>(0U, 26U + p, 0U);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(p);
                    IssueFixpipe<Bf16, BT, VD, VD>(0U, WinR(h, c0 + j), 0U);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0U);
                    needFixM0 = true;
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(p);
                    IssueFixpipeToL1Half<BT, VD>(0U, 26U + p, 3U);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(p);
                }

                // Term 3: dS = rK(24+p)^T @ R(26+p) -> P12_DS using FREE l0a_[0], l0b_[0] (overlaps rK L0A load with Fixpipe(R)!)
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(6U + p);
                LoadL1HalfToL0A<true, KD, BT>(0U, 24U + p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(6U + p);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(p);
                LoadL1HalfToL0B<false, BT, VD>(0U, 26U + p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0U);
                AscendC::MmadParams mma3;
                mma3.m = KD; mma3.n = VD; mma3.k = BT;
                mma3.unitFlag = 3U; mma3.cmatrixInitVal = true; mma3.cmatrixSource = false;
                AscendC::Mmad(l0c_[L0C_SLOT_ELEMS], l0a_[0], l0b_[0], mma3);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0U);
                IssueFixpipe<Bf16, KD, VD, VD>(1U, P12DsBf16(h), 3U);
                NotifyCross<PIPE_FIX>(FlagAicToAiv(h));
            }
            if (needFixM0) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0U);
            Fence<AscendC::HardEvent::MTE1_FIX>();
            Fence<AscendC::HardEvent::FIX_M>();
            Fence<AscendC::HardEvent::FIX_MTE2>();
            curL0_ = 0U;
            return;
        }

        for (uint32_t j = 0; j < mLen; ++j) {
            const uint32_t cA = baseC + j;
            const uint32_t cS = saveAllWinS ? (c0 + j) : 0U;
            const bool skipWS = (j == 0U && isFirstBlockOfFirstSeg && !hasInitState);

            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t p = h & 1U;
                const uint32_t wHalf = j * pairCount + h;
                LoadGmToL1Half<BT, BT>(WinA(h, cA), 24U, 0U);
                LoadGmToL1Half<BT, VD>(MiniM(h, j), 25U, 1U);
                // For j > 0, MiniUP(h, j) (hoisted rK) was already synced at j == 0; prefetch overlapped with A @ betaV!
                if (j > 0U) {
                    LoadGmToL1Half<BT, KD>(MiniUP(h, j), 27U, 3U);
                }

                // Term 1 of R: l0c_[0] = A(24) @ betaV(25)
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(1U);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0U);
                LoadL1HalfToL0A<false, BT, BT>(0U, 24U);
                LoadL1HalfToL0B<false, BT, VD>(0U, 25U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0U);
                if (needFixM0) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0U); needFixM0 = false; }
                const uint8_t u1 = skipWS ? 3U : 2U;
                IssueMmad<BT, VD, BT>(0U, true, u1);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0U);

                // Wait AIV for WinS(h, cS) (and MiniUP(h, 0..mLen-1) visibility on j == 0)! (-W is ALREADY in L1Half[wHalf]!)
                WaitCross(FlagAivToAic(h));
                if (j == 0U) {
                    LoadGmToL1Half<BT, KD>(MiniUP(h, 0U), 27U, 3U);
                }
                if (!skipWS) {
                    LoadGmToL1Half<KD, VD>(WinS(h, cS), 25U, 1U);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(1U);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1U);
                    LoadL1HalfToL0A<false, BT, KD>(1U, wHalf);
                    LoadL1HalfToL0B<false, KD, VD>(1U, 25U);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1U);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1U);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1U);
                    AscendC::MmadParams mma2;
                    mma2.m = BT; mma2.n = VD; mma2.k = KD;
                    mma2.unitFlag = 3U;
                    mma2.cmatrixInitVal = false; mma2.cmatrixSource = false;
                    AscendC::Mmad(l0c_[0], l0a_[L0A_SLOT_ELEMS], l0b_[L0B_SLOT_ELEMS], mma2);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1U);
                }

                // Drain R -> L1Half[28+p] (and WinR ONLY if saveAllWinS!) using unitFlag=2U/3U!
                if (saveAllWinS) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(p);
                    IssueFixpipeToL1Half<BT, VD>(0U, 28U + p, 2U);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(p);
                    IssueFixpipe<Bf16, BT, VD, VD>(0U, WinR(h, c0 + j), 3U);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(p);
                    IssueFixpipeToL1Half<BT, VD>(0U, 28U + p, 3U);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(p);
                }

                // Term 3: dS = rK(27)^T @ R(28+p) -> P12_DS (ALWAYS unitFlag=3U, ZERO M_FIX stall!)
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(3U);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(p);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1U);
                LoadL1HalfToL0A<true,  KD, BT>(1U, 27U);
                LoadL1HalfToL0B<false, BT, VD>(1U, 28U + p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(3U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1U);
                IssueMmad<KD, VD, BT>(1U, true, 3U);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1U);
                IssueFixpipe<Bf16, KD, VD, VD>(1U, P12DsBf16(h), 3U);
                NotifyCross<PIPE_FIX>(FlagAicToAiv(h));
            }
        }
        if (needFixM0) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0U);
        Fence<AscendC::HardEvent::MTE1_FIX>();
        Fence<AscendC::HardEvent::FIX_M>();
        Fence<AscendC::HardEvent::FIX_MTE2>();
        curL0_ = 0U;
    }

    // ---- MINI-PASS 0 + 1B (<= 8 chunks): Per-Chunk MiniQK Streaming + Resident K/Q[0..7]! ----
    __aicore__ __attribute__((noinline)) void RunMiniPass0And1B(
        const SeqMeta &seq, uint64_t hk, uint64_t cBegin, uint32_t cStart, uint32_t pairCount, uint32_t mLen)
    {
        // SPRINT V60: Double-buffered K+Q prefetch in Loop 1 + disjoint MiniUP(20+p) & per-head prefetch in Loop 2!
        if (mLen > 0U) {
            LoadKToL1Half(seq, hk, cBegin + cStart, 0U, 0U, 0U);
            LoadQToL1Half(seq, hk, cBegin + cStart, 0U, 8U, 2U);
        }
        for (uint32_t mc = 0; mc < mLen; ++mc) {
            const uint32_t p = mc & 1U;
            const uint32_t np = p ^ 1U;
            if (mc + 1U < mLen) {
                LoadKToL1Half(seq, hk, cBegin + cStart, mc + 1U, mc + 1U, np);
                LoadQToL1Half(seq, hk, cBegin + cStart, mc + 1U, 8U + mc + 1U, 2U + np);
            }
            MmadHalfAsync<false, true, BT, BT, KD, Bf16>(8U + mc, 2U + p, true, true, mc, p, true, false, MiniQK(mc));
            NotifyCross<PIPE_FIX>(FlagAicToAiv(p));
            MmadHalfAsync<false, true, BT, BT, KD, Bf16>(mc, p, false, true, mc, p, false, false, MiniKK(0U, mc));
        }

        // K[mc] is ALREADY resident in L1 half-slot `mc` -> ZERO strided LoadKToL1 in Loop 2!
        for (uint32_t mc = 0; mc < mLen; ++mc) {
            const uint32_t c = cStart + mc;
            WaitCross(FlagAivToAic(mc & 1U));
            if (pairCount > 0U) {
                const uint32_t p0 = (mc * pairCount) & 1U;
                LoadGmToL1Half<BT, BT>(MiniWM(0U, mc), 16U + p0, p0);
                LoadGmToL1Half<BT, BT>(WinA(0U, c),    18U + p0, 2U + p0);
                LoadGmToL1Half<BT, BT>(MiniUP(0U, mc), 20U + p0, 4U + p0);
            }
            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t p = (mc * pairCount + h) & 1U;
                const uint32_t np = p ^ 1U;
                if (h + 1U < pairCount) {
                    LoadGmToL1Half<BT, BT>(MiniWM(h + 1U, mc), 16U + np, np);
                    LoadGmToL1Half<BT, BT>(WinA(h + 1U, c),    18U + np, 2U + np);
                    LoadGmToL1Half<BT, BT>(MiniUP(h + 1U, mc), 20U + np, 4U + np);
                }
                MmadHalfAsync<false, false, BT, BT, BT, Bf16>(
                    16U + p, p, true, true, 18U + p, 2U + p, true, true, MiniWM(h, mc) + 4096U);
                // M_c = A_r^T @ K[mc] -> MiniM(h, mc)
                MmadHalfAsync<true, false, BT, KD, BT, Bf16>(
                    20U + p, 4U + p, true, true, mc, 0U, false, false, MiniM(h, mc));
            }
        }
        Fence<AscendC::HardEvent::FIX_MTE2>();
    }

    // ---- PASS 3 (<= 8 chunks): Dual-Fixpipe P_h -> L1Half[19+h] (ZERO FIX_MTE2 & MiniUP reload!) + Per-Head Interleaved dH_delta! ----
    // L1 half-slots (16 KiB each):
    //   0..7: K[0..7] (resident!), 8..15: Q[0..7] (resident!)
    //   16: Cq@A / MiniM (ev 0), 17..18: WinR / P_bg (ev 0/1)
    //   19..21: P_0..2 (written DIRECTLY from L0C via IssueFixpipeToL1Half, synced via FIX_MTE1/MTE1_FIX 2+h!)
    //   22..24: dO / dO_sg_0..2 (ev 2+h)
    //   25..30: dH_0..2 (32 KiB each, ev 1) -> reused as WinS_p0 (25..26) & WinS_p1 (27..28) in Stage 3 Loop 2!
    __aicore__ __attribute__((noinline)) void RunPass3(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint32_t pairCount,
        uint64_t cBegin, uint32_t cStart, uint32_t mLen, bool isLastMini, bool hasDht)
    {
        // SPRINT V54: Pure hardware unitFlag=2U/3U across ALL of RunPass3 (ZERO M_FIX/FIX_M stalls!)
        // Prefetch first chunk's dO(0) ONCE before loop; subsequent mc-1 dO(0) prefetched in Stage 3 Loop 2!
        LoadDOToL1Half(seq, hk * t_->groupSize + pairBegin, cBegin, cStart + mLen - 1U, 22U, 2U);
        for (int32_t mci = static_cast<int32_t>(mLen) - 1; mci >= 0; --mci) {
            const uint32_t mc = static_cast<uint32_t>(mci);
            const uint32_t c = cStart + mc;
            const bool hasDhIn = (mc + 1U < mLen) || !isLastMini || hasDht;

            // Stage 1: Hardware unitFlag=2U/3U Dual-Fixpipe P_h -> MiniUP(h, mc) + L1Half[19+h]
            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t s0 = curL0_;
                const uint32_t s1 = s0 ^ 1U;
                curL0_ = s1;

                LoadGmToL1Half<BT, BT>(MiniWM(h, mc) + 4096U, 16U, 0U);
                if (h + 1U < pairCount) {
                    const uint64_t hvN = hk * t_->groupSize + pairBegin + h + 1U;
                    LoadDOToL1Half(seq, hvN, cBegin, c, 22U + h + 1U, 2U + h + 1U);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2U + h);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s0);
                LoadL1HalfToL0A<true,  BT, BT>(s0, 16U);
                LoadL1HalfToL0B<false, BT, VD>(s0, 22U + h);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s0);
                IssueMmad<BT, VD, BT>(s0, true, hasDhIn ? 2U : 3U);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s0);

                if (hasDhIn) {
                    LoadGmToL1Half<BT, KD>(MiniM(h, mc), 16U, 0U);
                    const uint32_t dhWaitFlag = (pairCount == 2U && mc + 1U == mLen) ? (2U + h) : h;
                    WaitCross(FlagAivToAic(dhWaitFlag));
                    LoadGmToL1Half<KD, VD>(Slot2Bf16(h, Slot2Off64::DH_BF16), 25U + 2U * h, 1U);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0U);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(1U);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s1);
                    LoadL1HalfToL0A<false, BT, KD>(s1, 16U);
                    LoadL1HalfToL0B<false, KD, VD>(s1, 25U + 2U * h);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0U);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1U);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s1);
                    AscendC::MmadParams mma2;
                    mma2.m = BT; mma2.n = VD; mma2.k = KD;
                    mma2.unitFlag = 3U; mma2.cmatrixInitVal = false; mma2.cmatrixSource = false;
                    AscendC::Mmad(l0c_[s0 * L0C_SLOT_ELEMS], l0a_[s1 * L0A_SLOT_ELEMS], l0b_[s1 * L0B_SLOT_ELEMS], mma2);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s1);
                }
                if (h + 1U == pairCount) {
                    LoadGmToL1Half<BT, VD>(WinR(0U, c), 17U, 0U);
                }

                IssueFixpipe<Bf16, BT, VD, VD>(s0, MiniUP(h, mc), 2U);
                NotifyCross<PIPE_FIX>(FlagAicToAiv(h));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(2U + h);
                IssueFixpipeToL1Half<BT, VD>(s0, 19U + h, 3U);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(2U + h);
            }

            // Stage 2 + Stage 3-1 INTERLEAVED per head: PR_h, dOR_h, dH_delta(h) + NotifyCross(h), then RDH_h!
            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t p  = h & 1U;
                const uint32_t np = p ^ 1U;
                if (h + 1U < pairCount) {
                    LoadGmToL1Half<BT, VD>(WinR(h + 1U, c), 17U + np, np);
                }

                {
                    const uint32_t s = curL0_;
                    curL0_ ^= 1U;
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(2U + h);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(p);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
                    LoadL1HalfToL0A<false, BT, VD>(s, 19U + h);
                    LoadL1HalfToL0B<true,  VD, BT>(s, 17U + p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
                    IssueMmad<BT, BT, VD>(s, true, 3U);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
                    IssueFixpipe<Bf16, BT, BT, BT>(s, WinPRDOR(h, c), 3U);
                }
                {
                    const uint32_t s = curL0_;
                    curL0_ ^= 1U;
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
                    LoadL1HalfToL0A<false, BT, VD>(s, 22U + h);
                    LoadL1HalfToL0B<true,  VD, BT>(s, 17U + p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2U + h);
                    if (!hasDhIn) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
                    IssueMmad<BT, BT, VD>(s, true, 3U);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
                    IssueFixpipe<Bf16, BT, BT, BT>(s, WinPRDOR(h, c) + BT * BT, 3U);
                }

                // Immediately dispatch dH_delta(h) + NotifyCross(h) using FREE L1Half[16] (ev 6) while keeping WinR in 17+p!
                WaitCross(FlagAivToAic(h));
                LoadGmToL1Half<BT, VD>(Slot2Bf16(h, Slot2Off64::TMP_64V), 16U, 6U);
                LoadGmToL1Half<BT, VD>(MiniM(h, mc), 22U + h, 2U + h);
                MmadCR2AccumHalfAsync<KD, VD, BT, Bf16>(
                    mc, 16U, 6U,
                    8U + mc, 22U + h, 2U + h, false,
                    Slot2Bf16(h, Slot2Off64::DH_DELTA));
                NotifyCross<PIPE_FIX>(FlagAicToAiv(h));

                // Compute RDH_h = WinR(17+p) @ dH(25+2h)^T AFTER NotifyCross, overlapped 100% with AIV Step 3B(h)!
                if (hasDhIn) {
                    const uint32_t s = curL0_;
                    curL0_ ^= 1U;
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
                    LoadL1HalfToL0A<false, BT, VD>(s, 17U + p);
                    LoadL1HalfToL0B<true,  VD, KD>(s, 25U + 2U * h);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
                    IssueMmad<BT, KD, VD>(s, true, 3U);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
                    IssueFixpipe<Bf16, BT, KD, KD>(s, MiniWM(h, mc), 3U);
                }
                if (pairCount == 2U) {
                    LoadGmToL1Half<KD, VD>(WinS(h, c), 25U + 2U * h, h);
                }
            }

            // Stage 3 Loop 2: Hoisted PS_h & dOS_h hidden behind AIV Step 3B + Prep4BInPlace (double-buffered WinS prefetch!)
            if (pairCount != 2U) {
                LoadGmToL1Half<KD, VD>(WinS(0U, c), 25U, 0U);
            }
            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t p = h & 1U;
                const uint32_t np = p ^ 1U;
                const uint32_t winSHalf = 25U + 2U * p;
                if (pairCount != 2U && (h + 1U < pairCount)) {
                    LoadGmToL1Half<KD, VD>(WinS(h + 1U, c), 25U + 2U * np, np);
                }
                // PS_h = P_h(19+h) @ WinS(25+2p)^T -> MiniUP(h, mc)
                {
                    const uint32_t s = curL0_;
                    curL0_ ^= 1U;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(p);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
                    LoadL1HalfToL0A<false, BT, VD>(s, 19U + h);
                    LoadL1HalfToL0B<true,  VD, KD>(s, winSHalf);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(2U + h);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
                    IssueMmad<BT, KD, VD>(s, true, 3U);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
                    IssueFixpipe<Bf16, BT, KD, KD>(s, MiniUP(h, mc));
                }
                // dOS_h = dO_sg(22+h) @ WinS(25+2p)^T -> MiniM(h, mc)
                {
                    const uint32_t s = curL0_;
                    curL0_ ^= 1U;
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
                    LoadL1HalfToL0A<false, BT, VD>(s, 22U + h);
                    LoadL1HalfToL0B<true,  VD, KD>(s, winSHalf);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2U + h);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
                    IssueMmad<BT, KD, VD>(s, true, 3U);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
                    IssueFixpipe<Bf16, BT, KD, KD>(s, MiniM(h, mc));
                    // Immediately prefetch next chunk's cold HBM dO(0) overlapped with PS_1/dOS_1!
                    if (h == 0U && mc > 0U) {
                        LoadDOToL1Half(seq, hk * t_->groupSize + pairBegin, cBegin, c - 1U, 22U, 2U);
                    }
                }
            }
        }
    }

    // ---- PASS 4 (<= 8 chunks): Gamma_q/Gamma_kb precomputed in-place in WinPRDOR during Pass 3! ----
    __aicore__ inline void LoadStrided64x128ToL1HalfNoEv(
        __gm__ Bf16 *ptr, uint32_t validRows, uint32_t tokStride, uint32_t halfId, bool noL2 = false)
    {
        auto dst = l1_[halfId * L1_HALF_ELEMS];
        if (validRows < BT) {
            AscendC::InitConstValueParams<Bf16> zero{1, static_cast<uint16_t>((BT * KD) / FRAC), 0, Bf16(0)};
            AscendC::InitConstValue(dst, zero);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        if (validRows > 0U) {
            AscendC::GlobalTensor<Bf16> gmT;
            gmT.SetGlobalBuffer(ptr);
            if (noL2) gmT.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::Nd2NzParams nd2nz;
            nd2nz.ndNum = 1;
            nd2nz.nValue = static_cast<uint16_t>(validRows);
            nd2nz.dValue = KD;
            nd2nz.srcNdMatrixStride = 0;
            nd2nz.srcDValue = static_cast<uint16_t>(tokStride);
            nd2nz.dstNzC0Stride = BT;
            nd2nz.dstNzNStride = 1;
            nd2nz.dstNzMatrixStride = 0;
            AscendC::DataCopy(dst, gmT, nd2nz);
        }
    }

    __aicore__ __attribute__((noinline)) void RunPass4(
        const SeqMeta &seq, uint64_t hk, uint32_t pairCount, uint64_t cBegin, uint32_t cStart, uint32_t mLen,
        bool preloadKQ = false, uint32_t mcOff = 0U, uint32_t subLenIn = 0U)
    {
        const uint32_t subLen = (subLenIn > 0U) ? subLenIn : (mLen - mcOff);
        if (subLen == 0U) return;
        if (preloadKQ) {
            Fence<AscendC::HardEvent::MTE1_MTE2>();
            for (uint32_t j = 0; j < subLen; ++j) {
                const uint32_t mc = mcOff + j;
                const uint64_t chunkTok = (cBegin + cStart + mc) * BT;
                const uint32_t valid = (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
                const uint64_t offK = t_->kOffset + seq.batch * t_->kBatchStride +
                                      (seq.seqStart + chunkTok) * t_->kTokenStride + hk * t_->kHeadStride;
                const uint64_t offQ = t_->qOffset + seq.batch * t_->qBatchStride +
                                      (seq.seqStart + chunkTok) * t_->qTokenStride + hk * t_->qHeadStride;
                LoadStrided64x128ToL1HalfNoEv(kRaw_ + offK, valid, static_cast<uint32_t>(t_->kTokenStride), mc, disableL2Stream_);
                LoadStrided64x128ToL1HalfNoEv(qRaw_ + offQ, valid, static_cast<uint32_t>(t_->qTokenStride), 8U + mc, disableL2Stream_);
            }
            Fence<AscendC::HardEvent::MTE2_MTE1>();
        }
        // SPRINT V59/V71C: Reverse-order RunPass4 (mc = subLen-1 .. 0) uses dedicated FLAG_AIV_TO_AIC_2 for mc==0
        // (ZERO collision with FlagAivToAic(0/1) ping-pong sync for j>=2!).
        const bool rev = (!preloadKQ && mcOff == 0U && subLenIn == 0U);
        const uint32_t totalP4 = subLen * pairCount;
        const uint32_t mc0 = rev ? (subLen - 1U) : mcOff;
        if (!rev) {
            WaitCross(FLAG_AIV_TO_AIC_0);
        } else if (mc0 == 0U) {
            WaitCross(FLAG_AIV_TO_AIC_2);
        }
        LoadGmToL1Half<BT, BT>(WinPRDOR(0U, cStart + mc0),           16U, 0U);
        LoadGmToL1Half<BT, BT>(WinPRDOR(0U, cStart + mc0) + BT * BT, 17U, 1U);
        uint32_t j = 0U, h = 0U;
        for (uint32_t it = 0; it < totalP4; ++it) {
            const uint32_t mc    = rev ? (subLen - 1U - j) : (mcOff + j);
            const uint32_t s     = j & 1U;
            const uint32_t p     = it & 1U;
            const uint32_t np    = p ^ 1U;
            const uint32_t hGq   = 16U + p * 2U;
            const uint32_t hGkb  = 17U + p * 2U;
            const uint32_t evGq  = p * 2U;
            const uint32_t evGkb = p * 2U + 1U;

            if (h == 0U && j >= 2U) {
                WaitCross(FlagAivToAic(s));
            }
            if (rev && mc == 0U && h == 0U && j > 0U) {
                WaitCross(FLAG_AIV_TO_AIC_2);
                LoadGmToL1Half<BT, BT>(WinPRDOR(0U, cStart),           hGq,  evGq);
                LoadGmToL1Half<BT, BT>(WinPRDOR(0U, cStart) + BT * BT, hGkb, evGkb);
            }
            if (it + 1U < totalP4) {
                const uint32_t hN  = (h + 1U < pairCount) ? (h + 1U) : 0U;
                const uint32_t jN  = (h + 1U < pairCount) ? j : (j + 1U);
                const uint32_t mcN = rev ? (subLen - 1U - jN) : (mcOff + jN);
                if (!(rev && mcN == 0U && hN == 0U)) {
                    const uint32_t cN = cStart + mcN;
                    LoadGmToL1Half<BT, BT>(WinPRDOR(hN, cN),           16U + np * 2U, np * 2U);
                    LoadGmToL1Half<BT, BT>(WinPRDOR(hN, cN) + BT * BT, 17U + np * 2U, np * 2U + 1U);
                }
            }

            MmadHalfAsync<false, false, BT, KD, BT, Bf16>(
                hGq, evGq, true, false, mc, 0U, false, false,
                P4DirectBf16(s, h, Slot2Off64::P4_D_AQ));
            MmadP4BAllHalfAsync(hGq, evGq, 8U + mc, hGkb, evGkb, mc,
                                P4DirectBf16(s, h, Slot2Off64::P4_D_BQK));
            if (pairCount == 2U) {
                NotifyCross<PIPE_FIX>(FlagAicToAiv((h == 0U) ? s : (2U + s)));
            }
            if (++h == pairCount) {
                if (pairCount != 2U) {
                    NotifyCross<PIPE_FIX>(FlagAicToAiv(s));
                }
                h = 0U;
                ++j;
            }
        }
        // Ensure final L1[0..15] MTE1 reads complete before next mini-window overwrites K[0..7]/Q[0..7]!
        Fence<AscendC::HardEvent::MTE1_MTE2>();
    }

    // ---- COOP5x4 WORKER: Mini-Pass 1FB -> writes -W directly to BlkPW(coopB2_, h, coopBlkOff_ + j)! ----
    __aicore__ __attribute__((noinline)) void RunMiniPass1FBToGm(
        const SeqMeta &seq, uint64_t hk, uint64_t cBlkBegin, uint32_t pairCount, uint32_t mLen)
    {
        for (uint32_t j = 0; j < mLen; ++j) {
            const uint32_t evK = 6U + (j & 1U);
            const uint32_t hK  = 24U + (j & 1U);
            LoadKToL1Half(seq, hk, cBlkBegin, j, hK, evK);
            WaitCross(FlagAivToAic(2U + (j & 1U)));
            bool kWaited = false;
            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t p = (j * pairCount + h) & 1U;
                const bool isLastH = (h + 1U == pairCount);
                LoadGmToL1Half<BT, BT>(MiniD(h, j), 26U + p, p);
                MmadHalfAsync<false, false, BT, KD, BT, Bf16>(
                    26U + p, p, true, true, hK, evK, !kWaited, isLastH,
                    BlkPW(coopB2_, h, coopBlkOff_ + j));
                kWaited = true;
            }
        }
        Fence<AscendC::HardEvent::FIX_MTE2>();
    }

    // ---- COOP5x4 HEAD-OWNER: Dedicated Single-Head Pass 2 (double-buffered across chunks k & k+1!) ----
    __aicore__ __attribute__((noinline)) void RunP2SingleHead(
        uint32_t h, uint32_t blkStart, uint32_t blkLen, uint32_t b2,
        bool isFirstBlockOfFirstSeg, bool saveAllWinS, bool hasInitState)
    {
        if (blkLen == 0U) return;
        if (saveAllWinS) {
            Fence<AscendC::HardEvent::FIX_M>();
        }
        bool needFixM0 = false;

        // L1Half layout (single head, double-buffered across k & k+1, ALL 8 events 0..7 strictly disjoint!):
        //   0..1: WinA + 2..3: BlkDOBV betaV (shared ev 0,1);
        //   4..5: BlkPW -W (ev 2,3); 6..7: BlkRRK rK (ev 4,5);
        //   8..11: WinS (32 KiB x 2, ev 6,7); 12..13: R ping-pong (FIX_MTE1/MTE1_FIX 0,1).
        {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0U);
            AscendC::GlobalTensor<Bf16> gA, gB;
            gA.SetGlobalBuffer(WinA(h, blkStart));
            gB.SetGlobalBuffer(BlkDOBV(b2, h, 0U));
            AscendC::Nd2NzParams nA{1, BT, BT, 0, BT, BT, 1, 0};
            AscendC::Nd2NzParams nB{1, BT, VD, 0, VD, BT, 1, 0};
            AscendC::DataCopy(l1_[0U * L1_HALF_ELEMS], gA, nA);
            AscendC::DataCopy(l1_[2U * L1_HALF_ELEMS], gB, nB);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0U);
        }
        LoadGmToL1Half<BT, KD>(BlkPW(b2, h, 0U),  4U, 2U);
        LoadGmToL1Half<BT, KD>(BlkRRK(b2, h, 0U), 6U, 4U);

        for (uint32_t k = 0; k < blkLen; ++k) {
            const uint32_t p  = k & 1U;
            const uint32_t np = p ^ 1U;
            const uint32_t c  = blkStart + k;
            const uint32_t cS = saveAllWinS ? c : 0U;
            const bool skipWS = (isFirstBlockOfFirstSeg && c == 0U && !hasInitState);

            if (k + 1U < blkLen) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(np);
                AscendC::GlobalTensor<Bf16> gA, gB;
                gA.SetGlobalBuffer(WinA(h, c + 1U));
                gB.SetGlobalBuffer(BlkDOBV(b2, h, k + 1U));
                AscendC::Nd2NzParams nA{1, BT, BT, 0, BT, BT, 1, 0};
                AscendC::Nd2NzParams nB{1, BT, VD, 0, VD, BT, 1, 0};
                AscendC::DataCopy(l1_[np * L1_HALF_ELEMS],        gA, nA);
                AscendC::DataCopy(l1_[(2U + np) * L1_HALF_ELEMS], gB, nB);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(np);
                LoadGmToL1Half<BT, KD>(BlkPW(b2, h, k + 1U),  4U + np, 2U + np);
                LoadGmToL1Half<BT, KD>(BlkRRK(b2, h, k + 1U), 6U + np, 4U + np);
            }

            // Term 1: l0c_[0] = WinA(p) @ betaV(2+p) via l0a_[0], l0b_[0]
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(p);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0U);
            LoadL1HalfToL0A<false, BT, BT>(0U, p);
            LoadL1HalfToL0B<false, BT, VD>(0U, 2U + p);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(p);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0U);
            if (needFixM0) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0U); needFixM0 = false; }
            const uint8_t u1 = saveAllWinS ? 0U : (skipWS ? 3U : 2U);
            IssueMmad<BT, VD, BT>(0U, true, u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0U);

            // Wait AIV for WinS(h, cS) -> load into L1[8+2*p] (ev 6+p) and compute Term 2!
            WaitCross(FLAG_AIV_TO_AIC_0);
            if (!skipWS) {
                LoadGmToL1Half<KD, VD>(WinS(h, cS), 8U + 2U * p, 6U + p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2U + p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(6U + p);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1U);
                LoadL1HalfToL0A<false, BT, KD>(1U, 4U + p);
                LoadL1HalfToL0B<false, KD, VD>(1U, 8U + 2U * p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2U + p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(6U + p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1U);
                AscendC::MmadParams mma2;
                mma2.m = BT; mma2.n = VD; mma2.k = KD;
                mma2.unitFlag = saveAllWinS ? 0U : 3U;
                mma2.cmatrixInitVal = false; mma2.cmatrixSource = false;
                AscendC::Mmad(l0c_[0], l0a_[L0A_SLOT_ELEMS], l0b_[L0B_SLOT_ELEMS], mma2);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1U);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2U + p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2U + p);
            }

            if (saveAllWinS) {
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(p);
                IssueFixpipeToL1Half<BT, VD>(0U, 12U + p, 0U);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(p);
                IssueFixpipe<Bf16, BT, VD, VD>(0U, WinR(h, c), 0U);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0U);
                needFixM0 = true;
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(p);
                IssueFixpipeToL1Half<BT, VD>(0U, 12U + p, 3U);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(p);
            }

            // Term 3: dS = rK(6+p)^T @ R(12+p) -> P12DsBf16(0)
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(4U + p);
            LoadL1HalfToL0A<true, KD, BT>(0U, 6U + p);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(4U + p);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(p);
            LoadL1HalfToL0B<false, BT, VD>(0U, 12U + p);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(p);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0U);
            AscendC::MmadParams mma3;
            mma3.m = KD; mma3.n = VD; mma3.k = BT;
            mma3.unitFlag = 3U; mma3.cmatrixInitVal = true; mma3.cmatrixSource = false;
            AscendC::Mmad(l0c_[L0C_SLOT_ELEMS], l0a_[0], l0b_[0], mma3);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0U);
            IssueFixpipe<Bf16, KD, VD, VD>(1U, P12DsBf16(0U), 3U);
            NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_0);
        }
        if (needFixM0) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0U);
        Fence<AscendC::HardEvent::MTE1_FIX>();
        Fence<AscendC::HardEvent::FIX_M>();
        Fence<AscendC::HardEvent::FIX_MTE2>();
        curL0_ = 0U;
    }

    // ---- COOP5x4 HEAD-OWNER: Single-Head Sequential Pass 3 (P, PR, dOR, RDH, dH_delta ONLY — NO PS/dOS/P4!) ----
    __aicore__ __attribute__((noinline)) void RunP3SeqSingleHead(
        const SeqMeta &seq, uint64_t hk, uint32_t h, uint64_t cBegin,
        uint32_t blkStart, uint32_t blkLen, uint32_t b2, uint32_t winLen,
        bool isLastSeg, bool hasDht)
    {
        if (blkLen == 0U) return;
        Fence<AscendC::HardEvent::FIX_M>();
        bool needFixM[2] = {false, false};
        const uint64_t hv = hk * 2ULL + h;

        // L1Half layout (single head):
        //   0..1: K (ev 0,1); 2..3: Q (ev 2,3);
        //   4: CqA / M (ev 4); 5: dO / dO_sg (ev 5); 6: WinR / P_bg (ev 6);
        //   7: P (FIX_MTE1/MTE1_FIX 0); 8..9: dH (32 KiB, ev 7).
        for (int32_t ki = static_cast<int32_t>(blkLen) - 1; ki >= 0; --ki) {
            const uint32_t k = static_cast<uint32_t>(ki);
            const uint32_t c = blkStart + k;
            const uint32_t p = k & 1U;
            const bool hasDhIn = !(isLastSeg && (c + 1U == winLen)) || hasDht;
            const uint32_t s0 = curL0_;
            const uint32_t s1 = s0 ^ 1U;
            curL0_ = s1;

            // Prefetch K & Q overlapped with Stage 1!
            LoadKToL1Half(seq, hk, cBegin, c, p, p);
            LoadQToL1Half(seq, hk, cBegin, c, 2U + p, 2U + p);

            // Stage 1: P = CqA^T @ dO + M @ dH -> BlkPW(b2, h, k) + L1Half[7]
            LoadGmToL1Half<BT, BT>(BlkCqA(b2, h, k) + 4096U, 4U, 4U);
            LoadDOToL1Half(seq, hv, cBegin, c, 5U, 5U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(4U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(5U);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s0);
            LoadL1HalfToL0A<true,  BT, BT>(s0, 4U);
            LoadL1HalfToL0B<false, BT, VD>(s0, 5U);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(4U);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s0);
            if (needFixM[s0]) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s0); needFixM[s0] = false; }
            IssueMmad<BT, VD, BT>(s0, true, 0U);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s0);

            if (hasDhIn) {
                LoadGmToL1Half<BT, KD>(BlkM(b2, h, k), 4U, 4U);
                WaitCross(FLAG_AIV_TO_AIC_0);
                LoadGmToL1Half<KD, VD>(Slot2Bf16(0U, Slot2Off64::DH_BF16), 8U, 7U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(4U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(7U);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s1);
                LoadL1HalfToL0A<false, BT, KD>(s1, 4U);
                LoadL1HalfToL0B<false, KD, VD>(s1, 8U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(4U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s1);
                AscendC::MmadParams mma2;
                mma2.m = BT; mma2.n = VD; mma2.k = KD;
                mma2.unitFlag = 0U; mma2.cmatrixInitVal = false; mma2.cmatrixSource = false;
                AscendC::Mmad(l0c_[s0 * L0C_SLOT_ELEMS], l0a_[s1 * L0A_SLOT_ELEMS], l0b_[s1 * L0B_SLOT_ELEMS], mma2);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s1);
            }

            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s0);
            IssueFixpipe<Bf16, BT, VD, VD>(s0, BlkPW(b2, h, k), 0U);
            NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(0U);
            IssueFixpipeToL1Half<BT, VD>(s0, 7U, 0U);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(0U);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s0);
            needFixM[s0] = true;

            // Stage 2: PR -> WinR[0], dOR -> WinR[4096], RDH -> BlkRRK, dH_delta -> DH_DELTA!
            LoadGmToL1Half<BT, VD>(WinR(h, c), 6U, 6U);
            {
                const uint32_t s = curL0_; curL0_ ^= 1U;
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(6U);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
                LoadL1HalfToL0A<false, BT, VD>(s, 7U);
                LoadL1HalfToL0B<true,  VD, BT>(s, 6U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(0U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
                if (needFixM[s]) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s); needFixM[s] = false; }
                IssueMmad<BT, BT, VD>(s, true, 3U);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
                IssueFixpipe<Bf16, BT, BT, BT>(s, WinR(h, c), 3U);
            }
            {
                const uint32_t s = curL0_; curL0_ ^= 1U;
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
                LoadL1HalfToL0A<false, BT, VD>(s, 5U);
                LoadL1HalfToL0B<true,  VD, BT>(s, 6U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(5U);
                if (!hasDhIn) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(6U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
                if (needFixM[s]) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s); needFixM[s] = false; }
                IssueMmad<BT, BT, VD>(s, true, 3U);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
                IssueFixpipe<Bf16, BT, BT, BT>(s, WinR(h, c) + BT * BT, 3U);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s);
                needFixM[s] = true;
            }
            if (hasDhIn) {
                const uint32_t s = curL0_; curL0_ ^= 1U;
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
                LoadL1HalfToL0A<false, BT, VD>(s, 6U);
                LoadL1HalfToL0B<true,  VD, KD>(s, 8U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(6U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(7U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
                if (needFixM[s]) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s); needFixM[s] = false; }
                IssueMmad<BT, KD, VD>(s, true, 3U);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
                IssueFixpipe<Bf16, BT, KD, KD>(s, BlkRRK(b2, h, k), 3U);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s);
                needFixM[s] = true;
            }

            // dH_delta = K^T @ P_bg + Q^T @ dO_sg -> DH_DELTA + NotifyCross!
            WaitCross(FLAG_AIV_TO_AIC_0);
            LoadGmToL1Half<BT, VD>(Slot2Bf16(0U, Slot2Off64::TMP_64V), 6U, 6U);
            LoadGmToL1Half<BT, VD>(BlkDOBV(b2, h, k), 5U, 5U);
            {
                const uint32_t sa = curL0_;
                const uint32_t sb = sa ^ 1U;
                curL0_ = sb;
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(6U);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(sa);
                LoadL1HalfToL0A<true,  KD, BT>(sa, p);
                LoadL1HalfToL0B<false, BT, VD>(sa, 6U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(6U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(sa);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(sa);
                if (needFixM[sa]) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(sa); needFixM[sa] = false; }
                IssueMmad<KD, VD, BT>(sa, true, 2U);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(sa);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2U + p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(5U);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(sb);
                LoadL1HalfToL0A<true,  KD, BT>(sb, 2U + p);
                LoadL1HalfToL0B<false, BT, VD>(sb, 5U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2U + p);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(5U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(sb);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(sb);
                AscendC::MmadParams mma;
                mma.m = KD; mma.n = VD; mma.k = BT;
                mma.unitFlag = 3U; mma.cmatrixInitVal = false; mma.cmatrixSource = false;
                AscendC::Mmad(l0c_[sa * L0C_SLOT_ELEMS], l0a_[sb * L0A_SLOT_ELEMS], l0b_[sb * L0B_SLOT_ELEMS], mma);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(sb);
                IssueFixpipe<Bf16, KD, VD, VD>(sa, Slot2Bf16(0U, Slot2Off64::DH_DELTA));
                NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_0);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(sa);
                needFixM[sa] = true;
            }
        }
        for (uint32_t s = 0; s < 2U; ++s) {
            if (needFixM[s]) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s); needFixM[s] = false; }
        }
        Fence<AscendC::HardEvent::FIX_MTE2>();
    }

    // ---- COOP5x4 WORKER: Load K/Q ONCE -> PS & dOS in-place (overlapped w/ AIV Prep4B!) -> RunPass4! ----
    __aicore__ __attribute__((noinline)) void RunP3ParAndP4Cube(
        const SeqMeta &seq, uint64_t hk, uint64_t cBegin, uint32_t cStart, uint32_t mLen)
    {
        if (mLen == 0U) return;
        // Preload K[0..mLen-1] into L1[0..7] & Q[0..mLen-1] into L1[8..15] ONCE for RunPass4!
        Fence<AscendC::HardEvent::MTE1_MTE2>();
        for (uint32_t mc = 0; mc < mLen; ++mc) {
            const uint64_t chunkTok = (cBegin + cStart + mc) * BT;
            const uint32_t valid = (seq.seqLen - chunkTok < BT) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : BT;
            const uint64_t offK = t_->kOffset + seq.batch * t_->kBatchStride +
                                  (seq.seqStart + chunkTok) * t_->kTokenStride + hk * t_->kHeadStride;
            const uint64_t offQ = t_->qOffset + seq.batch * t_->qBatchStride +
                                  (seq.seqStart + chunkTok) * t_->qTokenStride + hk * t_->qHeadStride;
            LoadStrided64x128ToL1HalfNoEv(kRaw_ + offK, valid, static_cast<uint32_t>(t_->kTokenStride), mc, disableL2Stream_);
            LoadStrided64x128ToL1HalfNoEv(qRaw_ + offQ, valid, static_cast<uint32_t>(t_->qTokenStride), 8U + mc, disableL2Stream_);
        }
        Fence<AscendC::HardEvent::MTE2_MTE1>();

        // Compute PS_h -> BlkPW (in-place) and dOS_h -> BlkDOBV (in-place) using L1[16..27] (double-buffered WinS!)
        // Overlaps 100% with Worker AIV Prep4BInPlace!
        for (uint32_t mc = 0; mc < mLen; ++mc) {
            const uint32_t c = cStart + mc;
            const uint32_t k = coopBlkOff_ + mc;
            LoadGmToL1Half<KD, VD>(WinS(0U, c), 24U, 0U);
            LoadGmToL1Half<BT, VD>(BlkPW(coopB2_, 0U, k), 16U, 2U);
            LoadGmToL1Half<BT, VD>(BlkDOBV(coopB2_, 0U, k), 18U, 4U);
            for (uint32_t h = 0; h < 2U; ++h) {
                const uint32_t p = h;
                const uint32_t np = p ^ 1U;
                if (h == 0U) {
                    LoadGmToL1Half<KD, VD>(WinS(1U, c), 26U, 1U);
                    LoadGmToL1Half<BT, VD>(BlkPW(coopB2_, 1U, k), 17U, 3U);
                    LoadGmToL1Half<BT, VD>(BlkDOBV(coopB2_, 1U, k), 19U, 5U);
                }
                MmadHalfAsync<false, true, BT, KD, VD, Bf16>(
                    16U + p, 2U + p, true, true, 24U + 2U * p, p, true, false,
                    BlkPW(coopB2_, h, k));
                MmadHalfAsync<false, true, BT, KD, VD, Bf16>(
                    18U + p, 4U + p, true, true, 24U + 2U * p, p, false, true,
                    BlkDOBV(coopB2_, h, k));
                (void)np;
            }
        }
        Fence<AscendC::HardEvent::FIX_MTE2>();
        NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_0);

        // Immediately run existing RunPass4 with K & Q ALREADY resident in L1[0..15]!
        RunPass4(seq, hk, 2U, cBegin, cStart, mLen, false);
    }

    const FlashGdnGradTilingData *__restrict t_ = nullptr;
    GM_ADDR wsRaw_ = nullptr;
    __gm__ Bf16 *qRaw_ = nullptr;
    __gm__ Bf16 *kRaw_ = nullptr;
    __gm__ Bf16 *dORaw_ = nullptr;
    __gm__ int64_t *cuRaw_ = nullptr;
    uint64_t coreIdx_ = 0;
    CoreWorkspaceOffsets64 ws_{};
    uint64_t targetHeadsBase_ = 0;
    uint32_t aBank_ = 0;
    uint32_t mBank_ = 0;
    uint32_t coopMode_ = 0;
    uint32_t coopB2_ = 0;
    uint32_t coopB3_ = 0;
    uint32_t coopBlkOff_ = 0;
    uint32_t curL0_ = 0;
    bool disableL2Stream_ = false;
    bool disableL2DO_ = false;
    bool cacheWinA4K_ = false;

    AscendC::LocalTensor<Bf16>  l1_;
    AscendC::LocalTensor<Bf16>  l0a_;
    AscendC::LocalTensor<Bf16>  l0b_;
    AscendC::LocalTensor<float> l0c_;
};

} // namespace GDN::FlashBwd::Arch22

#endif // FLASH_GDN_GRAD_ARCH22_BT64_CUBE_H
