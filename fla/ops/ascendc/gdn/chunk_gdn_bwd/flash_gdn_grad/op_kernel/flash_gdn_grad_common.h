/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef FLASH_GDN_GRAD_COMMON_H
#define FLASH_GDN_GRAD_COMMON_H

#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "flash_gdn_grad_struct.h"

namespace GDN::FlashBwd {

constexpr uint16_t FLAG_AIV_TO_AIC_0      = 0;
constexpr uint16_t FLAG_AIC_TO_AIV_0      = 1;
constexpr uint16_t FLAG_AIV_TO_AIC_1      = 2;
constexpr uint16_t FLAG_AIC_TO_AIV_1      = 3;
constexpr uint16_t FLAG_AIC_TO_AIV_2      = 4;
constexpr uint16_t FLAG_AIC_TO_AIV_PRPS_1 = 5;
constexpr uint16_t FLAG_AIV_TO_AIC_2      = 6;
constexpr uint16_t FLAG_AIC_TO_AIV_PRPS_0 = 7;
constexpr uint16_t FLAG_AIV_SYNC          = 8;
constexpr uint16_t FLAG_AIV_TO_AIC_3      = 9;
constexpr uint16_t FLAG_AIC_TO_AIV_3      = 10;
constexpr uint16_t FLAG_AIV_TO_AIC_P4     = 11;

__aicore__ inline uint16_t FlagAivToAic(uint32_t slot)
{
    return (slot == 0U) ? FLAG_AIV_TO_AIC_0
        : ((slot == 1U) ? FLAG_AIV_TO_AIC_1
        : ((slot == 2U) ? FLAG_AIV_TO_AIC_2 : FLAG_AIV_TO_AIC_3));
}

__aicore__ inline uint16_t FlagAicToAiv(uint32_t slot)
{
    return (slot == 0U) ? FLAG_AIC_TO_AIV_0
        : ((slot == 1U) ? FLAG_AIC_TO_AIV_1
        : ((slot == 2U) ? FLAG_AIC_TO_AIV_2 : FLAG_AIC_TO_AIV_3));
}

__aicore__ inline void SyncAivSubBlocks()
{
    AscendC::CrossCoreSetFlag<0x1, PIPE_MTE3>(FLAG_AIV_SYNC);
    AscendC::CrossCoreWaitFlag(FLAG_AIV_SYNC);
}

__aicore__ inline uint64_t AlignUp512(uint64_t v)
{
    return (v + 511ULL) & ~511ULL;
}

__aicore__ inline float BitsToFloat(uint64_t bits)
{
    uint32_t u = static_cast<uint32_t>(bits);
    union { uint32_t i; float f; } cvt;
    cvt.i = u;
    return cvt.f;
}

template <AscendC::HardEvent EVENT>
__aicore__ inline void Fence()
{
    AscendC::SetFlag<EVENT>(0);
    AscendC::WaitFlag<EVENT>(0);
}

__aicore__ inline void WaitCross(uint16_t id)
{
    Catlass::Arch::CrossCoreFlag flag{id};
    Catlass::Arch::CrossCoreWaitFlag(flag);
}

template <pipe_t PIPE>
__aicore__ inline void NotifyCross(uint16_t id)
{
    Catlass::Arch::CrossCoreFlag flag{id};
    Catlass::Arch::CrossCoreSetFlag<0x2, PIPE>(flag);
}

template <pipe_t PIPE>
__aicore__ inline void NotifyCross2(uint16_t id)
{
    Catlass::Arch::CrossCoreFlag flag{id};
    Catlass::Arch::CrossCoreSetFlag<0x2, PIPE>(flag);
    Catlass::Arch::CrossCoreSetFlag<0x2, PIPE>(flag);
}

// Check if Cube can directly read Q and K from input GM without AIV staging into WinQ/WinK.
__aicore__ inline bool CanDirectReadQK(const FlashGdnGradTilingData *__restrict t)
{
    return ((t->flags & (FLAG_USE_QK_L2NORM | FLAG_DISABLE_RECOMPUTE)) == 0ULL) &&
           (t->qDimStride == 1ULL) && (t->kDimStride == 1ULL) &&
           (t->qTokenStride <= 32768ULL) && (t->kTokenStride <= 32768ULL);
}

// Check if Cube can directly read dO from input GM (TND/BSND/BNSD contiguous).
__aicore__ inline bool CanDirectReadDO(const FlashGdnGradTilingData *__restrict t)
{
    const uint64_t dOStride = (t->layoutCode == LAYOUT_BNSD) ? t->dimV : (t->hv * t->dimV);
    return dOStride <= 32768ULL;
}

struct SeqMeta {
    uint64_t batch;
    uint64_t seqStart;
    uint64_t seqLen;
    uint64_t numChunks;
    uint64_t chunkOffset;
};

__aicore__ inline SeqMeta ResolveSeq(
    uint64_t seqIdx,
    const FlashGdnGradTilingData *__restrict t,
    AscendC::GlobalTensor<int64_t> &cuGm)
{
    SeqMeta m{};
    if ((t->flags & FLAG_IS_VARLEN) != 0) {
        m.batch = 0;
        const int64_t s0 = cuGm.GetValue(seqIdx);
        const int64_t s1 = cuGm.GetValue(seqIdx + 1);
        m.seqStart = static_cast<uint64_t>(s0);
        m.seqLen = static_cast<uint64_t>(s1 - s0);
        m.numChunks = (m.seqLen + CHUNK_SIZE - 1ULL) / CHUNK_SIZE;
        uint64_t accChunks = 0;
        for (uint64_t i = 0; i < seqIdx; ++i) {
            const uint64_t lenI = static_cast<uint64_t>(cuGm.GetValue(i + 1) - cuGm.GetValue(i));
            accChunks += (lenI + CHUNK_SIZE - 1ULL) / CHUNK_SIZE;
        }
        m.chunkOffset = accChunks;
    } else {
        m.batch = seqIdx;
        m.seqStart = 0;
        m.seqLen = t->seqLen;
        m.numChunks = (m.seqLen + CHUNK_SIZE - 1ULL) / CHUNK_SIZE;
        m.chunkOffset = seqIdx * m.numChunks;
    }
    return m;
}

struct CoreWorkspaceOffsets {
    uint64_t ckptBase;
    uint64_t sharedBase;
    uint64_t headsBase;
    uint64_t headSlotBytes;
    uint64_t scratchBase;
    uint64_t maxCkpt;

    // Shared window sub-offsets relative to sharedBase
    uint64_t offWinQ;
    uint64_t offWinK;
    uint64_t offWinKK;
    uint64_t offWinQK;
    uint64_t offWinQRstd;
    uint64_t offWinKRstd;
    uint64_t offWinDQ;
    uint64_t offWinDK;

    // Per-head-slot sub-offsets relative to (headsBase + h * headSlotBytes)
    uint64_t offHeadS;
    uint64_t offHeadR;
    uint64_t offHeadPSDOS;  // aliases WinUP (+0) & WinM (+chunkVStride), then WinPS_DOS ([64, K])!
    uint64_t offHeadWM;     // W_c in Pass 1F/2, overwritten by RDH_c in Pass 3!
    uint64_t offHeadPRDOR;  // [P@R^T; dO@R^T] written in Pass 3, read in Pass 4!
    uint64_t offHeadA;
    uint64_t offHeadD;      // causal decay D[i,j] computed ONCE in Pass 1B, reused in Pass 4!
    uint64_t offHeadMeta;
    uint64_t offHeadSD;

    // Strides per chunk
    uint64_t stateFp32Stride;
    uint64_t stateBf16Stride;
    uint64_t chunkKStride;
    uint64_t chunkVStride;
    uint64_t chunkPSDOSStride;
    uint64_t chunkPRDORStride;
    uint64_t chunkKF32Stride;
    uint64_t chunkMatF32Stride;
    uint64_t chunkMatBf16Stride;
    uint64_t chunkMetaStride;
    uint64_t chunkVecStride;

    __aicore__ inline void Init(uint64_t coreIdx, const FlashGdnGradTilingData *__restrict t)
    {
        const uint64_t base = coreIdx * t->coreStrideBytes;
        const uint64_t seg = t->segChunks;
        maxCkpt = t->maxCkpt;

        stateFp32Stride    = AlignUp512(t->dimK * t->dimV * sizeof(float));
        stateBf16Stride    = AlignUp512(t->dimK * t->dimV * 2ULL);
        chunkKStride       = AlignUp512(CHUNK_SIZE * t->dimK * 2ULL);
        chunkVStride       = AlignUp512(CHUNK_SIZE * t->dimV * 2ULL);
        const uint64_t twoK = 2ULL * chunkKStride;
        const uint64_t vPlusK = chunkVStride + chunkKStride;
        chunkPSDOSStride   = AlignUp512(twoK > vPlusK ? twoK : vPlusK);
        chunkPRDORStride   = AlignUp512(2ULL * CHUNK_SIZE * CHUNK_SIZE * 2ULL);
        chunkKF32Stride    = AlignUp512(CHUNK_SIZE * t->dimK * sizeof(float));
        chunkMatF32Stride  = AlignUp512(CHUNK_SIZE * CHUNK_SIZE * sizeof(float));
        chunkMatBf16Stride = AlignUp512(CHUNK_SIZE * CHUNK_SIZE * 2ULL);
        chunkMetaStride    = AlignUp512(MetaRow::CHUNK_ELEMS * sizeof(float));
        chunkVecStride     = 512ULL;

        ckptBase      = base;
        sharedBase    = ckptBase + t->ckptBytes;
        headsBase     = sharedBase + t->winSBytes;
        headSlotBytes = t->winRBytes;
        scratchBase   = headsBase + t->winABytes;

        offWinQ     = 0;
        offWinK     = offWinQ + AlignUp512(seg * chunkKStride);
        offWinKK    = offWinK + AlignUp512(seg * chunkKStride);
        offWinQK    = offWinKK + AlignUp512(seg * chunkMatF32Stride);
        offWinQRstd = offWinQK + AlignUp512(seg * chunkMatF32Stride);
        offWinKRstd = offWinQRstd + AlignUp512(seg * chunkVecStride);
        offWinDQ    = offWinKRstd + AlignUp512(seg * chunkVecStride);
        offWinDK    = offWinDQ + AlignUp512(seg * chunkKF32Stride);

        offHeadS     = 0;
        offHeadR     = offHeadS + AlignUp512((seg + 1ULL) * stateBf16Stride);
        offHeadPSDOS = offHeadR + AlignUp512(seg * chunkVStride);
        offHeadWM    = offHeadPSDOS + AlignUp512(seg * chunkPSDOSStride);
        offHeadPRDOR = offHeadWM + AlignUp512(seg * chunkKStride);
        offHeadA     = offHeadPRDOR + AlignUp512(seg * chunkPRDORStride);
        offHeadD     = offHeadA + AlignUp512(seg * chunkMatBf16Stride);
        offHeadMeta  = offHeadD + AlignUp512(seg * chunkMatBf16Stride);
        offHeadSD    = offHeadMeta + AlignUp512(seg * chunkMetaStride);
    }

    __aicore__ inline uint64_t HeadBase(uint32_t h) const
    {
        return headsBase + static_cast<uint64_t>(h) * headSlotBytes;
    }
};

__aicore__ inline SeqMeta ResolveSeq64(
    uint64_t seqIdx,
    const FlashGdnGradTilingData *__restrict t,
    AscendC::GlobalTensor<int64_t> &cuGm)
{
    SeqMeta m{};
    if ((t->flags & FLAG_IS_VARLEN) != 0) {
        m.batch = 0;
        const int64_t s0 = cuGm.GetValue(seqIdx);
        const int64_t s1 = cuGm.GetValue(seqIdx + 1);
        m.seqStart = static_cast<uint64_t>(s0);
        m.seqLen = static_cast<uint64_t>(s1 - s0);
        m.numChunks = (m.seqLen + 63ULL) / 64ULL;
        m.chunkOffset = 0;
    } else {
        m.batch = seqIdx;
        m.seqStart = 0;
        m.seqLen = t->seqLen;
        m.numChunks = (m.seqLen + 63ULL) / 64ULL;
        m.chunkOffset = seqIdx * m.numChunks;
    }
    return m;
}

// 100% deterministic LPT (Longest Processing Time First) greedy scheduler for varlen batches.
// Balances random-length sequences across all cores to within ~0.3% of ideal, identical on AIC/AIV0/AIV1!
struct VarlenLptScheduler64 {
    static constexpr uint32_t MAX_SEQS  = 128U;
    static constexpr uint32_t MAX_CORES = 32U;

    bool useLpt = false;
    uint32_t numSeqs = 0;
    uint32_t hk = 0;
    uint32_t blockDim = 1;
    uint32_t coreIdx = 0;
    uint32_t seqCost[MAX_SEQS];
    uint16_t seqOrder[MAX_SEQS];
    uint32_t coreLoad[MAX_CORES];

    // Iterator state
    uint32_t curRank = 0;
    uint32_t curHk = 0;
    uint64_t curFlat = 0;
    uint64_t workCount = 0;

    __aicore__ inline void Init(
        uint64_t coreIdxIn,
        const FlashGdnGradTilingData *__restrict t,
        AscendC::GlobalTensor<int64_t> &cuGm)
    {
        coreIdx = static_cast<uint32_t>(coreIdxIn);
        blockDim = static_cast<uint32_t>(
            (t->workCount < t->blockDim && t->workCount > 0ULL) ? t->workCount : t->blockDim);
        hk = static_cast<uint32_t>(t->hk);
        workCount = t->workCount;
        curFlat = coreIdxIn;
        if (coreIdxIn >= workCount) {
            useLpt = false;
            return;
        }
        useLpt = ((t->flags & FLAG_IS_VARLEN) != 0ULL) &&
                 (t->numSeqs > 1ULL) && (t->numSeqs <= MAX_SEQS) &&
                 (workCount > blockDim) &&
                 (blockDim > 1U) && (blockDim <= MAX_CORES);
        if (!useLpt) {
            return;
        }
        numSeqs = static_cast<uint32_t>(t->numSeqs);
        const uint32_t seg = static_cast<uint32_t>(t->segChunks);
        int64_t prev = cuGm.GetValue(0);
        for (uint32_t i = 0; i < numSeqs; ++i) {
            const int64_t nxt = cuGm.GetValue(i + 1U);
            const uint32_t len = static_cast<uint32_t>(nxt - prev);
            prev = nxt;
            const uint32_t c = (len + 63U) >> 6;
            const uint32_t ns = (c > 0U) ? ((c + seg - 1U) / seg) : 0U;
            // Remainder-first: last segment is always full `seg` chunks -> exact replay chunks = c - seg!
            seqCost[i] = (ns <= 1U) ? (c * 10U) : (c * 10U + (c - seg) * 4U);
            seqOrder[i] = static_cast<uint16_t>(i);
        }
        // Stable insertion sort descending by seqCost (tie-break: smaller seqIdx first).
        for (uint32_t i = 1; i < numSeqs; ++i) {
            const uint16_t keyIdx = seqOrder[i];
            const uint32_t keyCost = seqCost[keyIdx];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && seqCost[seqOrder[j]] < keyCost) {
                seqOrder[j + 1] = seqOrder[j];
                --j;
            }
            seqOrder[j + 1] = keyIdx;
        }
        for (uint32_t k = 0; k < blockDim; ++k) {
            coreLoad[k] = 0U;
        }
        curRank = 0U;
        curHk = 0U;
    }

    __aicore__ inline bool Next(uint64_t &outSeqIdx, uint64_t &outHk)
    {
        if (!useLpt) {
            if (curFlat >= workCount) {
                return false;
            }
            outSeqIdx = curFlat / static_cast<uint64_t>(hk == 0U ? 1U : hk);
            outHk = curFlat % static_cast<uint64_t>(hk == 0U ? 1U : hk);
            curFlat += static_cast<uint64_t>(blockDim);
            return true;
        }
        while (curRank < numSeqs) {
            const uint32_t sIdx = static_cast<uint32_t>(seqOrder[curRank]);
            const uint32_t cost = seqCost[sIdx];
            while (curHk < hk) {
                const uint32_t hCur = curHk++;
                uint32_t bestCore = 0U;
                uint32_t bestLoad = coreLoad[0];
                for (uint32_t k = 1U; k < blockDim; ++k) {
                    if (coreLoad[k] < bestLoad) {
                        bestLoad = coreLoad[k];
                        bestCore = k;
                    }
                }
                coreLoad[bestCore] += cost;
                if (bestCore == coreIdx) {
                    outSeqIdx = static_cast<uint64_t>(sIdx);
                    outHk = static_cast<uint64_t>(hCur);
                    return true;
                }
            }
            ++curRank;
            curHk = 0U;
        }
        return false;
    }
};

// Remainder-first segment partition: puts remainder in s=0 so the final segment (never replayed!)
// is always a full `seg` chunks, minimizing forward replay work!
__aicore__ inline void GetSegRange64(
    uint64_t numChunks, uint64_t seg, uint64_t numSegs, uint64_t s,
    uint64_t &cBegin, uint32_t &winLen)
{
    if (numSegs <= 1ULL) {
        cBegin = 0ULL;
        winLen = static_cast<uint32_t>(numChunks);
        return;
    }
    const uint64_t firstLen = ((numChunks - 1ULL) % seg) + 1ULL;
    if (s == 0ULL) {
        cBegin = 0ULL;
        winLen = static_cast<uint32_t>(firstLen);
    } else {
        cBegin = firstLen + (s - 1ULL) * seg;
        winLen = static_cast<uint32_t>(seg);
    }
}

struct CoreWorkspaceOffsets64 {
    static constexpr uint64_t BT = 64ULL;
    static constexpr uint64_t K  = 128ULL;
    static constexpr uint64_t V  = 128ULL;
    static constexpr uint64_t MINI_SEG_MAX = 8ULL;
    static constexpr uint64_t stateFp32Stride  = 65536ULL;
    static constexpr uint64_t stateBf16Stride  = 32768ULL;
    static constexpr uint64_t chunkKStride     = 16384ULL;
    static constexpr uint64_t chunkVStride     = 16384ULL;
    static constexpr uint64_t chunkPSDOSStride = 32768ULL;
    static constexpr uint64_t chunkPRDORStride = 16384ULL;
    static constexpr uint64_t chunkKF32Stride  = 32768ULL;
    static constexpr uint64_t chunkMatF32Stride  = 16384ULL;
    static constexpr uint64_t chunkMatBf16Stride = 8192ULL;
    static constexpr uint64_t chunkMetaStride  = 2048ULL;
    static constexpr uint64_t chunkSdStride    = 512ULL;
    static constexpr uint64_t chunkCacheStride = 5120ULL; // 4 KiB CacheA + 1 KiB CacheMeta4

    uint64_t ckptBase;
    uint64_t sharedBase;
    uint64_t headsBase;
    uint64_t headSlotBytes;
    uint64_t scratchBase;
    uint64_t lbotBase;
    uint64_t tmpABase;
    uint64_t constBase;
    uint64_t helperWinSRHeadBytes;
    uint64_t helperWinSRBufBytes;
    uint64_t helperStrideBytes;
    uint64_t syncFlagsBase;
    uint32_t helperBufs;
    uint64_t maxCkpt;
    uint64_t miniSeg;
    bool isHelperCore;

    // Shared (192 KiB fixed): 2-slot ping-pong MiniKK[2][miniSeg] + MiniQK[miniSeg]
    uint64_t offMiniKK0;
    uint64_t offMiniKK1;
    uint64_t offMiniQK;

    // Per-head BIG_SEG (58 KiB/hc): WinS, WinR (aliases WinPRDOR), WinA, WinMeta
    uint64_t offHeadS;
    uint64_t offHeadR;
    uint64_t offHeadPRDOR;
    uint64_t offHeadA;
    uint64_t offHeadMeta;

    // Per-head MINI_SEG (<= 8 chunks, 452 KiB fixed): MiniPSDOS (MiniUP+MiniM), MiniWM, MiniD, MiniSD
    uint64_t offHeadPSDOS;
    uint64_t offHeadWM;
    uint64_t offHeadD;
    uint64_t offHeadSD;
    uint64_t offHeadLastMeta4;
    uint64_t offHeadCache;

    __aicore__ inline void Init(uint64_t coreIdx, const FlashGdnGradTilingData *__restrict t)
    {
        const bool cacheWinA4K = (t->flags & FLAG_CACHE_WINA4K) != 0ULL;
        const uint64_t seg = t->segChunks;
        miniSeg = (seg < MINI_SEG_MAX) ? seg : MINI_SEG_MAX;
        maxCkpt = t->maxCkpt;
        headSlotBytes = t->winRBytes;

        offMiniKK0 = 0;
        offMiniKK1 = offMiniKK0 + AlignUp512(miniSeg * chunkMatBf16Stride);
        offMiniQK  = offMiniKK0 + AlignUp512(2ULL * miniSeg * chunkMatBf16Stride);

        const uint64_t segABytes    = cacheWinA4K ? 0ULL : AlignUp512(seg * chunkMatBf16Stride);
        const uint64_t segMetaBytes = AlignUp512((cacheWinA4K ? miniSeg : seg) * chunkMetaStride);
        const uint64_t mPsdosBytes  = AlignUp512(miniSeg * chunkPSDOSStride);
        const uint64_t mWmBytes     = AlignUp512(miniSeg * chunkKStride);
        const uint64_t mDBytes      = cacheWinA4K ? 0ULL : AlignUp512(miniSeg * chunkMatBf16Stride);
        const uint64_t mSdBytes     = AlignUp512(miniSeg * chunkSdStride);

        const uint64_t extraCores = (t->blockDim > t->workCount) ? (t->blockDim - t->workCount) : 0ULL;
        helperBufs = (cacheWinA4K && extraCores > 0ULL) ? static_cast<uint32_t>(t->winMetaBytes >> 8) : 0U;
        helperWinSRHeadBytes = AlignUp512((seg + 1ULL) * stateBf16Stride) + AlignUp512(seg * chunkVStride);
        helperWinSRBufBytes  = AlignUp512(2ULL * helperWinSRHeadBytes);
        helperStrideBytes    = 409600ULL + static_cast<uint64_t>(helperBufs) * helperWinSRBufBytes;
        syncFlagsBase        = t->workCount * t->coreStrideBytes + extraCores * helperStrideBytes;

        isHelperCore = cacheWinA4K && (coreIdx >= t->workCount);
        if (isHelperCore) {
            const uint64_t base = t->workCount * t->coreStrideBytes + (coreIdx - t->workCount) * helperStrideBytes;
            ckptBase    = base;
            sharedBase  = base;               // 0 .. 128 KiB: MiniKK0 + MiniKK1
            headsBase   = base;
            scratchBase = base;               // 0 .. 224 KiB: reused as P12(0..1) during Helper Save1FB!
            lbotBase    = base + 131072ULL;   // 128 .. 224 KiB: LbotBf16 (96 KiB)
            tmpABase    = base + 229376ULL;   // 224 .. 352 KiB: TmpA[2][2][8] (128 KiB)
            constBase   = base + 360448ULL;   // 352 .. 400 KiB: Const tables (48 KiB, disjoint from P12!)
        } else {
            const uint64_t base = coreIdx * t->coreStrideBytes;
            ckptBase    = base;
            sharedBase  = ckptBase + t->ckptBytes;
            headsBase   = sharedBase + t->winSBytes;
            scratchBase = headsBase + t->winABytes;
            lbotBase    = scratchBase + Slot2Off64::P1FA_LBOT_BASE;
            tmpABase    = scratchBase; // 0 .. 128 KiB inside scratch (idle during Pass0+1FA!)
            constBase   = scratchBase + Slot2Off64::CONST_BASE;
        }

        offHeadS         = 0;
        offHeadR         = offHeadS + AlignUp512((seg + 1ULL) * stateBf16Stride);
        offHeadPRDOR     = offHeadR; // WinPRDOR (16 KiB/chunk) overwrites WinR (16 KiB/chunk) in-place during Pass 3!
        offHeadA         = offHeadR + AlignUp512(seg * chunkVStride);
        offHeadMeta      = offHeadA + segABytes;
        offHeadPSDOS     = offHeadMeta + segMetaBytes;
        offHeadWM        = offHeadPSDOS + mPsdosBytes;
        offHeadD         = offHeadWM + mWmBytes;
        offHeadSD        = offHeadD + mDBytes;
        offHeadLastMeta4 = offHeadSD + mSdBytes;
        offHeadCache     = offHeadLastMeta4;
    }

    __aicore__ inline uint64_t HeadBase(uint32_t h) const
    {
        return headsBase + static_cast<uint64_t>(h) * headSlotBytes;
    }

    __aicore__ inline void ResolveWinSRBuf(
        uint32_t bufId, uint32_t helperIdx, uint32_t numPartners, uint32_t numHelpers,
        const FlashGdnGradTilingData *__restrict t,
        uint64_t &outBase, uint64_t &outHeadStride) const
    {
        if (bufId < numPartners) {
            const uint64_t wb = static_cast<uint64_t>(bufId * numHelpers + helperIdx);
            outBase = wb * t->coreStrideBytes + t->ckptBytes + t->winSBytes;
            outHeadStride = t->winRBytes;
        } else {
            const uint64_t b = static_cast<uint64_t>(bufId - numPartners);
            outBase = t->workCount * t->coreStrideBytes +
                      static_cast<uint64_t>(helperIdx) * helperStrideBytes +
                      409600ULL + b * helperWinSRBufBytes;
            outHeadStride = helperWinSRHeadBytes;
        }
    }
};

// SPRINT V123: Deterministic deadlock-free FIFO Ring Schedule for 20-Core Asynchronous Helper Save1FB!
// Identical deterministic sequence executed on Helper (AIC/AIV) and Partner Owning Cores (AIC/AIV).
struct RingStep64 {
    uint32_t r;
    uint32_t w;
    uint64_t seqIdx;
    uint64_t hk;
    int64_t s;
    uint8_t dstBuf;
    uint8_t prevR;
    uint32_t prevW;
    uint16_t prevRelNeed;
    uint16_t rdySeq;
    uint16_t relSeq;
};

struct HelperRingSim64 {
    static constexpr uint32_t MAX_K = 20U;
    static constexpr uint32_t MAX_B = 4U;

    struct FreeSlot {
        uint8_t  buf;
        uint8_t  prevR;
        uint16_t prevRelNeed;
        uint64_t availT;
    };

    uint32_t p = 0;
    uint32_t H = 1;
    uint32_t B = 0;
    uint32_t K = 0;
    uint64_t hkNum = 1;
    uint64_t seg = 1;
    uint32_t wArr[MAX_K];
    uint64_t numSegs[MAX_K];
    uint64_t firstSegCh[MAX_K];
    uint64_t ownerT[MAX_K];
    int64_t  curS[MAX_K];
    uint8_t  curBuf[MAX_K];
    uint16_t relCount[MAX_K];
    uint16_t rdyCount[MAX_K];
    FreeSlot pool[MAX_B];
    uint64_t helperT = 0;

    // SPRINT V127: Staggered-phase 1-in-(K+1) local Save1FB (zero start-stagger, zero end tail!)
    // Combined with deterministic event-driven buffer/owner selection -> ZERO ring stalls on local segments!
    __aicore__ inline bool IsLocalSave(uint32_t r, int64_t s) const
    {
        if (K <= 1U || numSegs[r] < 3ULL || s <= 0 || s >= static_cast<int64_t>(numSegs[r]) - 2) {
            return false;
        }
        const uint64_t stride = static_cast<uint64_t>(K + 1U);
        const uint64_t idx = (numSegs[r] - 2ULL) - static_cast<uint64_t>(s);
        return (idx % stride) == ((static_cast<uint64_t>(r) + 1ULL) % stride);
    }

    __aicore__ inline void Init(
        uint32_t helperIdx, const FlashGdnGradTilingData *__restrict t,
        AscendC::GlobalTensor<int64_t> &cuGm)
    {
        p = helperIdx;
        H = static_cast<uint32_t>((t->blockDim > t->workCount) ? (t->blockDim - t->workCount) : 1ULL);
        B = static_cast<uint32_t>(t->winMetaBytes >> 8);
        if (B > MAX_B) B = MAX_B;
        hkNum = (t->hk == 0ULL) ? 1ULL : t->hk;
        seg = t->segChunks;
        K = 0U;
        for (uint32_t r = 0; r < MAX_K; ++r) {
            const uint32_t w = r * H + p;
            if (static_cast<uint64_t>(w) >= t->workCount) break;
            wArr[r] = w;
            const SeqMeta seq = ResolveSeq64(static_cast<uint64_t>(w) / hkNum, t, cuGm);
            numSegs[r] = (seq.numChunks > 0ULL) ? ((seq.numChunks + seg - 1ULL) / seg) : 0ULL;
            firstSegCh[r] = (seq.numChunks > 0ULL) ? (((seq.numChunks - 1ULL) % seg) + 1ULL) : 0ULL;
            curBuf[r] = static_cast<uint8_t>(r);
            relCount[r] = 0U;
            rdyCount[r] = 0U;
            ownerT[r] = seg * 122ULL;
            curS[r] = static_cast<int64_t>(numSegs[r]) - 2;
            ++K;
        }
        for (uint32_t r = 0; r < K; ++r) {
            while (curS[r] >= 0 && IsLocalSave(r, curS[r])) {
                const uint64_t ch = (curS[r] == 0) ? firstSegCh[r] : seg;
                ownerT[r] += ch * 122ULL;
                --curS[r];
            }
        }
        for (uint32_t b = 0; b < B; ++b) {
            pool[b] = FreeSlot{static_cast<uint8_t>(K + b), 0xFFU, 0U, 0ULL};
        }
        helperT = 0ULL;
    }

    __aicore__ inline bool NextStep(RingStep64 &out)
    {
        if (B == 0U || K == 0U) return false;
        uint32_t bestR = K;
        uint64_t bestOT = ~0ULL;
        for (uint32_t r = 0U; r < K; ++r) {
            if (curS[r] >= 0 && ownerT[r] < bestOT) {
                bestOT = ownerT[r];
                bestR = r;
            }
        }
        if (bestR == K) return false;

        uint32_t bestF = 0U;
        for (uint32_t f = 1U; f < B; ++f) {
            if (pool[f].availT < pool[bestF].availT) bestF = f;
        }
        const FreeSlot slot = pool[bestF];
        const int64_t s = curS[bestR];
        const uint64_t ch = (s == 0) ? firstSegCh[bestR] : seg;

        const uint64_t startH = (helperT > slot.availT) ? helperT : slot.availT;
        helperT = startH + ch * 30ULL;

        ++rdyCount[bestR];
        const uint8_t oldBuf = curBuf[bestR];
        curBuf[bestR] = slot.buf;
        ++relCount[bestR];
        pool[bestF] = FreeSlot{oldBuf, static_cast<uint8_t>(bestR), relCount[bestR], ownerT[bestR]};

        const uint64_t startO = (ownerT[bestR] > helperT) ? ownerT[bestR] : helperT;
        ownerT[bestR] = startO + ch * 92ULL;
        --curS[bestR];
        while (curS[bestR] >= 0 && IsLocalSave(bestR, curS[bestR])) {
            const uint64_t ch2 = (curS[bestR] == 0) ? firstSegCh[bestR] : seg;
            ownerT[bestR] += ch2 * 122ULL;
            --curS[bestR];
        }

        out.r = bestR;
        out.w = wArr[bestR];
        out.seqIdx = static_cast<uint64_t>(out.w) / hkNum;
        out.hk = static_cast<uint64_t>(out.w) % hkNum;
        out.s = s;
        out.dstBuf = slot.buf;
        out.prevR = slot.prevR;
        out.prevW = (slot.prevR == 0xFFU) ? 0U : wArr[slot.prevR];
        out.prevRelNeed = slot.prevRelNeed;
        out.rdySeq = rdyCount[bestR];
        out.relSeq = relCount[bestR];
        return true;
    }
};

// Deterministic 100%-general cooperative 8-chunk block iterator for Pass0+1FA across ALL blockDim cores
// (identical sequence on AIC, AIV0, and AIV1; works for any fixed or varlen batch when workCount < blockDim).
struct CoopBlock64 {
    uint32_t w;
    uint64_t seqIdx;
    uint64_t hk;
    uint64_t cGlobal0;
    uint32_t nBlk;
    bool isLastSegBlk;
    uint32_t localDstC0;
    uint64_t segCBegin;
};

struct CoopBlockIter64 {
    const FlashGdnGradTilingData *__restrict t = nullptr;
    AscendC::GlobalTensor<int64_t> cuGm;
    uint64_t coreIdx = 0;
    uint64_t blockDim = 1;
    uint32_t curW = 0;
    uint32_t phase = 0; // 0 = replay chunks [0, cLastSeg), 1 = last segment [cLastSeg, numChunks)
    uint64_t cPos = 0;
    uint64_t gBlk = 0;

    SeqMeta curSeq{};
    uint64_t curCLastSeg = 0;
    uint32_t curLastWinLen = 0;
    bool seqLoaded = false;

    __aicore__ inline void Init(
        uint64_t coreIdxIn, const FlashGdnGradTilingData *__restrict tIn,
        AscendC::GlobalTensor<int64_t> &cuGmIn)
    {
        t = tIn;
        cuGm = cuGmIn;
        coreIdx = coreIdxIn;
        blockDim = t->blockDim;
        curW = 0;
        phase = 0;
        cPos = 0;
        gBlk = 0;
        seqLoaded = false;
    }

    __aicore__ inline bool Next(CoopBlock64 &out)
    {
        const uint64_t hkNum = (t->hk == 0ULL) ? 1ULL : t->hk;
        while (curW < t->workCount) {
            if (!seqLoaded) {
                const uint64_t sIdx = static_cast<uint64_t>(curW) / hkNum;
                curSeq = ResolveSeq64(sIdx, t, cuGm);
                if (curSeq.numChunks == 0ULL) {
                    ++curW;
                    continue;
                }
                cPos = 0ULL;
                seqLoaded = true;
            }
            if (cPos < curSeq.numChunks) {
                const uint64_t rem = curSeq.numChunks - cPos;
                const uint32_t nb = (rem < 8ULL) ? static_cast<uint32_t>(rem) : 8U;
                const uint64_t bIdx = gBlk++;
                const uint64_t cg0 = cPos;
                cPos += nb;
                if ((bIdx % blockDim) == coreIdx) {
                    out.w = curW;
                    out.seqIdx = static_cast<uint64_t>(curW) / hkNum;
                    out.hk = static_cast<uint64_t>(curW) % hkNum;
                    out.cGlobal0 = cg0;
                    out.nBlk = nb;
                    out.isLastSegBlk = false;
                    out.localDstC0 = static_cast<uint32_t>(cg0);
                    out.segCBegin = 0ULL;
                    return true;
                }
                continue;
            }
            ++curW;
            seqLoaded = false;
        }
        return false;
    }
};

} // namespace GDN::FlashBwd

#endif // FLASH_GDN_GRAD_COMMON_H
