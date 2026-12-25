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
                // Forward sweep across BIG_SEG segments (Continuous P0+1FA + Fused 1FB+P2!)
                for (uint64_t s = 0; s < numSegs; ++s) {
                    uint64_t cBegin = 0;
                    uint32_t winLen = 0;
                    GetSegRange64(seq.numChunks, seg, numSegs, s, cBegin, winLen);
                    const bool isLastSeg = (s + 1ULL == numSegs);
                    RunPass0And1FA(seq, hk, cBegin, pairCount, winLen);
                    if (pairCount == 2U) {
                        RunFused1FBAndP2Pair2(seq, hk, pairBegin, cBegin, 0U, winLen, winLen, (s == 0ULL), isLastSeg, hasInitState);
                    } else {
                        RunFused1FBAndP2General(seq, hk, pairCount, cBegin, 0U, winLen, (s == 0ULL), isLastSeg, hasInitState);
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
                            RunFused1FBAndP2General(seq, hk, pairCount, cBegin, 0U, winLen, (s == 0), true, hasInitState);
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
    __aicore__ inline __gm__ Bf16 *MiniKK(uint32_t kkSlot, uint32_t mc) const
    {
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
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadA + c * ws_.chunkMatBf16Stride);
    }
    __aicore__ inline __gm__ Bf16 *MiniUP(uint32_t h, uint32_t mc) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadPSDOS + mc * ws_.chunkPSDOSStride);
    }
    __aicore__ inline __gm__ Bf16 *MiniM(uint32_t h, uint32_t mc) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + HeadBase(h) + ws_.offHeadPSDOS + mc * ws_.chunkPSDOSStride + ws_.chunkVStride);
    }
    __aicore__ inline __gm__ Bf16 *MiniWM(uint32_t h, uint32_t mc) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + HeadBase(h) + ws_.offHeadWM + mc * ws_.chunkKStride);
    }
    __aicore__ inline __gm__ Bf16 *MiniD(uint32_t h, uint32_t mc) const
    {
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

    __aicore__ inline void MmadP4DqFusedHalfAsync(
        uint32_t halfGq, uint32_t evGq, uint32_t halfK,
        uint32_t halfDos, uint32_t evDos, uint32_t halfS, uint32_t evS,
        __gm__ Bf16 *outPtr)
    {
        const uint32_t s1 = curL0_;
        const uint32_t s2 = s1 ^ 1U;
        curL0_ = s2;

        // Term 1 (s1): Gamma_q @ K (keep evGq alive for MmadP4BAllHalfAsync!)
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evGq);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s1);
        LoadL1HalfToL0A<false, BT, BT>(s1, halfGq);
        LoadL1HalfToL0B<false, BT, KD>(s1, halfK);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s1);
        IssueMmad<BT, KD, BT>(s1, true, 2U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s1);

        // Term 2 (s2): dO_sg @ WinS^T accumulated directly into l0c_[s1] in FP32!
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evDos);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evS);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s2);
        LoadL1HalfToL0A<false, BT, VD>(s2, halfDos);
        LoadL1HalfToL0B<true,  VD, KD>(s2, halfS);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evDos);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evS);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s2);
        AscendC::MmadParams mma2;
        mma2.m = BT; mma2.n = KD; mma2.k = VD;
        mma2.unitFlag = 3U; mma2.cmatrixInitVal = false; mma2.cmatrixSource = false;
        AscendC::Mmad(l0c_[s1 * L0C_SLOT_ELEMS], l0a_[s2 * L0A_SLOT_ELEMS], l0b_[s2 * L0B_SLOT_ELEMS], mma2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s2);
        IssueFixpipe<Bf16, BT, KD, KD>(s1, outPtr);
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
    __aicore__ inline void ComputeNegWOne(uint32_t h, bool waitAbg, bool waitK, bool releaseAbg, bool releaseK)
    {
        const uint32_t fixEv = 2U + h;
        if (waitAbg) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(7U);
        if (waitK)   AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(6U);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0U);
        LoadL1HalfToL0A<false, BT, BT>(0U, 7U + h);
        LoadL1HalfToL0B<false, BT, KD>(0U, 6U);
        if (releaseAbg) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(7U);
        if (releaseK)   AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(6U);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0U);
        IssueMmad<BT, KD, BT>(0U, true, 3U);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(fixEv);
        IssueFixpipeToL1Half<BT, KD>(0U, h, 3U);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(fixEv);
    }

    __aicore__ inline void LoadChunk1FBHeadPair2(uint32_t c, uint32_t sp, uint32_t h, bool loadAbg)
    {
        if (loadAbg) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(7U);
            AscendC::GlobalTensor<Bf16> gAbg;
            gAbg.SetGlobalBuffer(P12AbgBf16(sp, h));
            AscendC::Nd2NzParams nAbg{1, BT, BT, 0, BT, BT, 1, 0};
            AscendC::DataCopy(l1_[(7U + h) * L1_HALF_ELEMS], gAbg, nAbg);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(7U);
        }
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

    __aicore__ __attribute__((noinline)) void RunFused1FBAndP2Pair2(
        const SeqMeta &seq, uint64_t hk, uint64_t pairBegin, uint64_t cBegin, uint32_t cStart, uint32_t mLen, uint32_t winLen,
        bool isFirstSeg, bool saveAllWinS, bool hasInitState)
    {
        (void)pairBegin;
        (void)winLen;
        if (mLen == 0U) return;
        const bool skipWS0 = (isFirstSeg && cStart == 0U && !hasInitState);

        // Prologue: prefetch K(cStart), wait 1FB(cStart), load h=0 -> launch -W_0 IMMEDIATELY -> overlap h=1 load!
        if (!skipWS0) {
            LoadKToL1Half(seq, hk, cBegin, cStart, 6U, 6U);
        } else if (mLen > 1U) {
            LoadKToL1Half(seq, hk, cBegin, cStart + 1U, 6U, 6U);
        }
        WaitCross(FLAG_AIV_TO_AIC_2);
        LoadChunk1FBHeadPair2(cStart, 0U, 0U, !skipWS0);
        if (!skipWS0) {
            ComputeNegWOne(0U, true, true, true, false);
        }
        LoadChunk1FBHeadPair2(cStart, 0U, 1U, !skipWS0);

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
                    ComputeNegWOne(1U, true, false, true, true);
                    if (j + 1U < mLen) {
                        LoadKToL1Half(seq, hk, cBegin, c + 1U, 6U, 6U);
                    }
                }
            } else if (j + 1U < mLen) {
                WaitCross(FLAG_AIV_TO_AIC_2);
                LoadChunk1FBHeadPair2(c + 1U, nsp, 0U, true);
                ComputeNegWOne(0U, true, true, true, false);
                LoadChunk1FBHeadPair2(c + 1U, nsp, 1U, true);
            }
        }
        Fence<AscendC::HardEvent::MTE1_FIX>();
        Fence<AscendC::HardEvent::FIX_MTE2>();
        curL0_ = 0U;
    }

    // ---- SPRINT V76: Fused 1FB+P2 General (pairCount == 1 or 3; ZERO MiniD/MiniM/MiniUP GM round-trips!) ----
    // L1Half layout (all 31 half-slots <= 32, all 8 MTE1_MTE2 events 0..7 + 5 FIX events 0..4 strictly disjoint!):
    //   0..2:   -W(0..2) (FIX_MTE1/MTE1_FIX 2..4);
    //   6:      K(c) (ev 6); 7..9: -A_bg(sp, 0..2) (packed ev 7);
    //   16..18: WinA(0..2) + 19..21: betaV(0..2) + 26..28: rK(0..2) (packed per head in ev 0..2!);
    //   22..25: WinS 32KiB ping-pong (ev 3, 4);
    //   29..30: R ping-pong (FIX_MTE1/MTE1_FIX 0, 1).
    __aicore__ inline void ComputeNegWGen(uint32_t h, bool waitEv, bool releaseEv)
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

    __aicore__ inline void LoadChunk1FBInputsGen(uint32_t c, uint32_t sp, uint32_t pairCount, bool loadAbg)
    {
        if (loadAbg) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(7U);
            AscendC::Nd2NzParams nAbg{1, BT, BT, 0, BT, BT, 1, 0};
            for (uint32_t h = 0; h < pairCount; ++h) {
                AscendC::GlobalTensor<Bf16> gAbg;
                gAbg.SetGlobalBuffer(P12AbgBf16(sp, h));
                AscendC::DataCopy(l1_[(7U + h) * L1_HALF_ELEMS], gAbg, nAbg);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(7U);
        }
        AscendC::Nd2NzParams nA{1, BT, BT, 0, BT, BT, 1, 0};
        AscendC::Nd2NzParams nBv{1, BT, VD, 0, VD, BT, 1, 0};
        AscendC::Nd2NzParams nRk{1, BT, KD, 0, KD, BT, 1, 0};
        for (uint32_t h = 0; h < pairCount; ++h) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(h);
            AscendC::GlobalTensor<Bf16> gA, gBv, gRk;
            gA.SetGlobalBuffer(WinA(h, c));
            gBv.SetGlobalBuffer(P12BvBf16(sp, h));
            gRk.SetGlobalBuffer(P12RkBf16(sp, h));
            AscendC::DataCopy(l1_[(16U + h) * L1_HALF_ELEMS], gA,  nA);
            AscendC::DataCopy(l1_[(19U + h) * L1_HALF_ELEMS], gBv, nBv);
            AscendC::DataCopy(l1_[(26U + h) * L1_HALF_ELEMS], gRk, nRk);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(h);
        }
    }

    __aicore__ __attribute__((noinline)) void RunFused1FBAndP2General(
        const SeqMeta &seq, uint64_t hk, uint32_t pairCount, uint64_t cBegin, uint32_t cStart, uint32_t mLen,
        bool isFirstSeg, bool saveAllWinS, bool hasInitState)
    {
        if (mLen == 0U) return;
        const bool skipWS0 = (isFirstSeg && cStart == 0U && !hasInitState);

        if (!skipWS0) {
            LoadKToL1Half(seq, hk, cBegin, cStart, 6U, 6U);
        } else if (mLen > 1U) {
            LoadKToL1Half(seq, hk, cBegin, cStart + 1U, 6U, 6U);
        }
        WaitCross(FLAG_AIV_TO_AIC_3);
        LoadChunk1FBInputsGen(cStart, 0U, pairCount, !skipWS0);
        if (!skipWS0) {
            ComputeNegWGen(0U, true, (pairCount == 1U));
            if (pairCount == 1U && mLen > 1U) {
                LoadKToL1Half(seq, hk, cBegin, cStart + 1U, 6U, 6U);
            }
        }

        for (uint32_t j = 0; j < mLen; ++j) {
            const uint32_t c   = cStart + j;
            const uint32_t sp  = j & 1U;
            const uint32_t nsp = sp ^ 1U;
            const uint32_t cS  = saveAllWinS ? c : 0U;
            const bool skipWS  = (j == 0U && skipWS0);

            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t p = h & 1U;

                // Step 1: Wait AIV WinS(h) & overlap 32 KiB WinS MTE2 with Term 1 (WinA @ betaV)!
                WaitCross(FlagAivToAic(h));
                if (!skipWS) {
                    LoadGmToL1Half<KD, VD>(WinS(h, cS), 22U + 2U * p, 3U + p);
                }

                // Step 2: Term 1: l0c_[0] = WinA(16+h) @ betaV(19+h) (keep ev h alive until Term 3 reads rK(26+h)!)
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(h);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0U);
                LoadL1HalfToL0A<false, BT, BT>(0U, 16U + h);
                LoadL1HalfToL0B<false, BT, VD>(0U, 19U + h);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0U);
                IssueMmad<BT, VD, BT>(0U, true, skipWS ? 3U : 2U);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0U);

                // Step 3: Term 2: l0c_[0] += -W(h) @ WinS(22+2p) (-W(h) ALREADY in L1Half[h] -> ZERO FIX_MTE1 stall!)
                if (!skipWS) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(2U + h);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(3U + p);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1U);
                    LoadL1HalfToL0A<false, BT, KD>(1U, h);
                    LoadL1HalfToL0B<false, KD, VD>(1U, 22U + 2U * p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(2U + h);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(3U + p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1U);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1U);
                    AscendC::MmadParams mma2;
                    mma2.m = BT; mma2.n = VD; mma2.k = KD;
                    mma2.unitFlag = 3U; mma2.cmatrixInitVal = false; mma2.cmatrixSource = false;
                    AscendC::Mmad(l0c_[0], l0a_[L0A_SLOT_ELEMS], l0b_[L0B_SLOT_ELEMS], mma2);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1U);
                }

                // Step 4: Dual-Fixpipe R -> L1Half[29+p] (+ WinR if saveAllWinS)
                if (saveAllWinS) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(p);
                    IssueFixpipeToL1Half<BT, VD>(0U, 29U + p, 2U);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(p);
                    IssueFixpipe<Bf16, BT, VD, VD>(0U, WinR(h, c), 3U);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(p);
                    IssueFixpipeToL1Half<BT, VD>(0U, 29U + p, 3U);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(p);
                }

                // Step 5: Term 3: dS_h = rK(26+h)^T @ R(29+p) -> P12DsBf16(h) -> NotifyCross(h) IMMEDIATELY!
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0U);
                LoadL1HalfToL0A<true, KD, BT>(0U, 26U + h);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(h);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(p);
                LoadL1HalfToL0B<false, BT, VD>(0U, 29U + p);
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

                // Step 6: Compute next head's -W on l0c_[0] overlapped 100% with Fixpipe(dS_h) on l0c_[1]!
                if (h + 1U < pairCount) {
                    if (!skipWS) {
                        const bool isLastH = (h + 2U == pairCount);
                        ComputeNegWGen(h + 1U, false, isLastH);
                        if (isLastH && (j + 1U < mLen)) {
                            LoadKToL1Half(seq, hk, cBegin, c + 1U, 6U, 6U);
                        }
                    }
                } else if (j + 1U < mLen) {
                    WaitCross(FLAG_AIV_TO_AIC_3);
                    LoadChunk1FBInputsGen(c + 1U, nsp, pairCount, true);
                    ComputeNegWGen(0U, true, (pairCount == 1U));
                    if (pairCount == 1U && (j + 2U < mLen)) {
                        LoadKToL1Half(seq, hk, cBegin, c + 2U, 6U, 6U);
                    }
                }
            }
        }
        Fence<AscendC::HardEvent::MTE1_FIX>();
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
                // SPRINT V77/V79: dOS_h fused into Pass 4 Cube dq_h -> release ev 2+h immediately & prefetch next chunk dO(0)!
                WaitCross(FlagAivToAic(h));
                LoadGmToL1Half<BT, VD>(Slot2Bf16(h, Slot2Off64::TMP_64V), 16U, 6U);
                LoadGmToL1Half<BT, VD>(MiniM(h, mc), 22U + h, 2U + h);
                MmadCR2AccumHalfAsync<KD, VD, BT, Bf16>(
                    mc, 16U, 6U,
                    8U + mc, 22U + h, 2U + h, true,
                    Slot2Bf16(h, Slot2Off64::DH_DELTA));
                NotifyCross<PIPE_FIX>(FlagAicToAiv(h));
                if (h == 0U && mc > 0U) {
                    LoadDOToL1Half(seq, hk * t_->groupSize + pairBegin, cBegin, c - 1U, 22U, 2U);
                }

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

            // Stage 3 Loop 2: Hoisted PS_h ONLY (dOS_h fused into RunPass4 dq_h!)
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
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
                    IssueMmad<BT, KD, VD>(s, true, 3U);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
                    IssueFixpipe<Bf16, BT, KD, KD>(s, MiniUP(h, mc));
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
        LoadGmToL1Half<BT, VD>(MiniM(0U, mc0),                       20U, 4U);
        LoadGmToL1Half<KD, VD>(WinS(0U, cStart + mc0),               22U, 6U);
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
                const uint32_t cN  = cStart + mcN;
                if (!(rev && mcN == 0U && hN == 0U)) {
                    LoadGmToL1Half<BT, BT>(WinPRDOR(hN, cN),           16U + np * 2U, np * 2U);
                    LoadGmToL1Half<BT, BT>(WinPRDOR(hN, cN) + BT * BT, 17U + np * 2U, np * 2U + 1U);
                }
                LoadGmToL1Half<BT, VD>(MiniM(hN, mcN), 20U + np,      4U + np);
                LoadGmToL1Half<KD, VD>(WinS(hN, cN),   22U + np * 2U, 6U + np);
            }

            // SPRINT V77/V79: Cube-fused dq_h = Gamma_q @ K + dO_sg @ WinS^T -> P4_D_AQ (FP32 L0C accum!)
            MmadP4DqFusedHalfAsync(hGq, evGq, mc,
                                   20U + p, 4U + p, 22U + p * 2U, 6U + p,
                                   P4DirectBf16(s, h, Slot2Off64::P4_D_AQ));
            MmadP4BAllHalfAsync(hGq, evGq, 8U + mc, hGkb, evGkb, mc,
                                P4DirectBf16(s, h, Slot2Off64::P4_D_BQK));
            // SPRINT V80: Per-head independent streaming for ALL pairCount=1,2,3 (h=0->s, h=1->2+s, h=2->PRPS_s)!
            if (h == 0U) {
                NotifyCross<PIPE_FIX>(FlagAicToAiv(s));
            } else if (h == 1U) {
                NotifyCross<PIPE_FIX>(FlagAicToAiv(2U + s));
            } else {
                NotifyCross<PIPE_FIX>((s == 0U) ? FLAG_AIC_TO_AIV_PRPS_0 : FLAG_AIC_TO_AIV_PRPS_1);
            }
            if (++h == pairCount) {
                h = 0U;
                ++j;
            }
        }
        // Ensure final L1[0..15] MTE1 reads complete before next mini-window overwrites K[0..7]/Q[0..7]!
        Fence<AscendC::HardEvent::MTE1_MTE2>();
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
