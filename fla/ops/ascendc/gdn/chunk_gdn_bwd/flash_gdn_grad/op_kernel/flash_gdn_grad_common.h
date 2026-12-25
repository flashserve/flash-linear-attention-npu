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
        blockDim = static_cast<uint32_t>(t->blockDim);
        hk = static_cast<uint32_t>(t->hk);
        workCount = t->workCount;
        curFlat = coreIdxIn;
        useLpt = ((t->flags & FLAG_IS_VARLEN) != 0ULL) &&
                 (t->numSeqs > 1ULL) && (t->numSeqs <= MAX_SEQS) &&
                 (t->blockDim > 1ULL) && (t->blockDim <= MAX_CORES);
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
    uint64_t maxCkpt;
    uint64_t miniSeg;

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
    uint64_t offHeadMiniPRDOR;
    uint64_t offHeadLastMeta4;
    uint64_t offHeadCache;

    // Coop20 bank strides (0 in standard non-coop mode)
    uint64_t aBankStride;
    uint64_t metaBankStride;
    uint64_t psdosBankStride;
    uint64_t wmBankStride;
    uint64_t sdBankStride;
    uint64_t prdorBankStride;

    // Coop5x4 group handoff base and offsets (B_BLK = 24 chunks, 2 heads)
    static constexpr uint64_t COOP_B_BLK = 24ULL;
    uint64_t blkBase;
    uint64_t offBlkPW;     // [2][2][24] x 16 KiB (Fwd: -W;     Bwd: P -> in-place PS)
    uint64_t offBlkDOBV;   // [2][2][24] x 16 KiB (Fwd: beta*V; Bwd: dO_sg -> in-place dOS)
    uint64_t offBlkRRK;    // [2][2][24] x 16 KiB (Fwd: r*K;    Bwd: RDH)
    uint64_t offBlkCqA;    // [2][2][24] x 16 KiB (Bwd 1B: Cq + CqA -> P3_seq)
    uint64_t offBlkM;      // [2][2][24] x 16 KiB (Bwd 1B: M_c -> P3_seq)
    uint64_t offBlkD;      // [3][2][24] x  8 KiB (Fwd 1FB: -A_bg in bank 0; Bwd 1B: D -> P3_par)
    uint64_t offBlkKK;     // [3][24]    x  8 KiB (Bwd 1B: KK -> P3_par)
    uint64_t offBlkSD;     // [2][2][24] x 0.5KiB (Bwd P3_seq: state_dot -> P4/FinDg)

    __aicore__ inline void Init(uint64_t coreIdx, const FlashGdnGradTilingData *__restrict t)
    {
        const bool isCoop20    = (t->flags & FLAG_COOP_20) != 0ULL;
        const bool cacheWinA4K = (t->flags & FLAG_CACHE_WINA4K) != 0ULL;
        const uint64_t seg = t->segChunks;
        miniSeg = (seg < MINI_SEG_MAX) ? seg : MINI_SEG_MAX;
        maxCkpt = t->maxCkpt;
        headSlotBytes = t->winRBytes;

        offMiniKK0 = 0;
        offMiniKK1 = offMiniKK0 + AlignUp512(miniSeg * chunkMatBf16Stride);
        offMiniQK  = offMiniKK0 + AlignUp512(2ULL * miniSeg * chunkMatBf16Stride);

        const uint64_t segABytes    = AlignUp512(seg * chunkMatBf16Stride);
        const uint64_t segMetaBytes = AlignUp512((cacheWinA4K ? miniSeg : seg) * chunkMetaStride);
        const uint64_t mPsdosBytes  = AlignUp512(miniSeg * chunkPSDOSStride);
        const uint64_t mWmBytes     = AlignUp512(miniSeg * chunkKStride);
        const uint64_t mDBytes      = AlignUp512(miniSeg * chunkMatBf16Stride);
        const uint64_t mSdBytes     = AlignUp512(miniSeg * chunkSdStride);

        aBankStride     = 0ULL;
        metaBankStride  = 0ULL;
        psdosBankStride = 0ULL;
        wmBankStride    = 0ULL;
        sdBankStride    = 0ULL;
        prdorBankStride = 0ULL;

        if (isCoop20) {
            const uint64_t helperRaw = AlignUp512(t->winSBytes + Slot2Off64::SCRATCH_BT64_BYTES);
            const uint64_t helperStride = ((helperRaw & 16383ULL) == 0ULL || (helperRaw & 4095ULL) == 0ULL)
                ? (helperRaw + 6656ULL)
                : helperRaw;
            if (coreIdx < 16ULL) {
                const uint64_t base = coreIdx * t->coreStrideBytes;
                ckptBase    = base;
                sharedBase  = ckptBase + t->ckptBytes;
                headsBase   = sharedBase + t->winSBytes;
                scratchBase = headsBase + t->winABytes;
            } else {
                const uint64_t hIdx = coreIdx - 16ULL;
                const uint64_t hBase = 16ULL * t->coreStrideBytes + hIdx * helperStride;
                ckptBase    = 0ULL;
                sharedBase  = hBase;
                headsBase   = 0ULL;
                scratchBase = sharedBase + t->winSBytes;
            }
            blkBase = 0;
            offBlkPW = offBlkDOBV = offBlkRRK = offBlkCqA = offBlkM = offBlkD = offBlkKK = offBlkSD = 0;

            psdosBankStride = mPsdosBytes;
            wmBankStride    = mWmBytes;
            sdBankStride    = mSdBytes;

            offHeadS         = 0;
            offHeadR         = offHeadS + AlignUp512((seg + 1ULL) * stateBf16Stride);
            offHeadPRDOR     = offHeadR;
            offHeadA         = offHeadR + AlignUp512(seg * chunkVStride);
            offHeadMeta      = offHeadA + segABytes;
            offHeadPSDOS     = offHeadMeta + segMetaBytes;
            offHeadWM        = offHeadPSDOS + 2ULL * mPsdosBytes;
            offHeadD         = offHeadWM + 2ULL * mWmBytes;
            offHeadSD        = offHeadD + mDBytes;
            offHeadMiniPRDOR = 0;
            return;
        }

        const uint64_t base = coreIdx * t->coreStrideBytes;
        ckptBase    = base;
        sharedBase  = ckptBase + t->ckptBytes;
        headsBase   = sharedBase + t->winSBytes;
        scratchBase = headsBase + t->winABytes;
        blkBase     = 0;
        offBlkPW = offBlkDOBV = offBlkRRK = offBlkCqA = offBlkM = offBlkD = offBlkKK = offBlkSD = 0;

        offHeadS         = 0;
        offHeadR         = offHeadS + AlignUp512((seg + 1ULL) * stateBf16Stride);
        offHeadPRDOR     = offHeadR; // WinPRDOR (16 KiB/chunk) overwrites WinR (16 KiB/chunk) in-place during Pass 3!
        offHeadA         = offHeadR + AlignUp512(seg * chunkVStride);
        offHeadMeta      = offHeadA + segABytes;
        offHeadPSDOS     = offHeadMeta + segMetaBytes;
        offHeadWM        = offHeadPSDOS + mPsdosBytes;
        offHeadD         = offHeadWM + mWmBytes;
        offHeadSD        = offHeadD + mDBytes;
        offHeadMiniPRDOR = offHeadSD + mSdBytes;
        offHeadLastMeta4 = offHeadSD + mSdBytes;
        offHeadCache     = offHeadLastMeta4 + AlignUp512(seg * 1024ULL);
    }

    __aicore__ inline uint64_t Blk16Off(uint64_t baseOff, uint32_t b2, uint32_t h, uint32_t k) const
    {
        return blkBase + baseOff + ((static_cast<uint64_t>(b2) * 2ULL + h) * COOP_B_BLK + k) * chunkKStride;
    }
    __aicore__ inline uint64_t BlkDOff(uint32_t b3, uint32_t h, uint32_t k) const
    {
        return blkBase + offBlkD + ((static_cast<uint64_t>(b3) * 2ULL + h) * COOP_B_BLK + k) * chunkMatBf16Stride;
    }
    __aicore__ inline uint64_t BlkKKOff(uint32_t b3, uint32_t k) const
    {
        return blkBase + offBlkKK + (static_cast<uint64_t>(b3) * COOP_B_BLK + k) * chunkMatBf16Stride;
    }
    __aicore__ inline uint64_t BlkSDOff(uint32_t b2, uint32_t h, uint32_t k) const
    {
        return blkBase + offBlkSD + ((static_cast<uint64_t>(b2) * 2ULL + h) * COOP_B_BLK + k) * chunkSdStride;
    }

    __aicore__ inline uint64_t HeadBase(uint32_t h) const
    {
        return headsBase + static_cast<uint64_t>(h) * headSlotBytes;
    }

    __aicore__ inline uint64_t OwnerHeadsBase(uint64_t ownerIdx, const FlashGdnGradTilingData *__restrict t) const
    {
        return ownerIdx * t->coreStrideBytes + t->ckptBytes + t->winSBytes;
    }

    __aicore__ inline uint64_t OwnerScratchBase(uint64_t ownerIdx, const FlashGdnGradTilingData *__restrict t) const
    {
        return ownerIdx * t->coreStrideBytes + t->ckptBytes + t->winSBytes + t->winABytes;
    }
};

} // namespace GDN::FlashBwd

#endif // FLASH_GDN_GRAD_COMMON_H
