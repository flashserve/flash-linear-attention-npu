/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef FLASH_GDN_GRAD_ARCH22_CUBE_H
#define FLASH_GDN_GRAD_ARCH22_CUBE_H

#include "../flash_gdn_grad_common.h"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include <type_traits>

namespace GDN::FlashBwd::Arch22 {

class FlashGdnGradCube {
    using Arch = Catlass::Arch::AtlasA2;
    using Bf16 = bfloat16_t;

    template <class ALayout, class BLayout, class OutT>
    using CopyT = Catlass::Gemm::Tile::PackedTileCopyTla<
        Arch, Bf16, ALayout, Bf16, BLayout, OutT, Catlass::layout::RowMajor>;

    using RR_F32  = CopyT<Catlass::layout::RowMajor, Catlass::layout::RowMajor, float>;
    using RR_BF16 = CopyT<Catlass::layout::RowMajor, Catlass::layout::RowMajor, Bf16>;
    using RC_F32  = CopyT<Catlass::layout::RowMajor, Catlass::layout::ColumnMajor, float>;
    using RC_BF16 = CopyT<Catlass::layout::RowMajor, Catlass::layout::ColumnMajor, Bf16>;
    using CR_F32  = CopyT<Catlass::layout::ColumnMajor, Catlass::layout::RowMajor, float>;
    using CR_BF16 = CopyT<Catlass::layout::ColumnMajor, Catlass::layout::RowMajor, Bf16>;

    static_assert(std::is_same_v<typename RR_BF16::LayoutTagL1A, typename RR_BF16::LayoutTagL1B>,
                  "AtlasA2 RowMajor L1A and L1B must share identical zN layout");

    // 8 independent 32 KiB L1 slots (256 KiB of 512 KiB L1), each bound 1:1 to HardEvent ID 0..7!
    static constexpr uint32_t L1_SLOT_BYTES = 32 * 1024;
    static constexpr uint32_t L0A_STRIDE    = 32 * 1024;
    static constexpr uint32_t L0B_STRIDE    = 32 * 1024;
    static constexpr uint32_t L0C_STRIDE    = 64 * 1024;

    __aicore__ static constexpr uint32_t L1Off(uint32_t id) { return id * L1_SLOT_BYTES; }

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
        directQK_ = CanDirectReadQK(t_);
        directDO_ = CanDirectReadDO(t_);
        disableL2Stream_ = ((t_->flags & FLAG_IS_VARLEN) == 0ULL) && (t_->seqLen >= 8192ULL);
        curL0_ = 0U;
    }

    __aicore__ inline void Process()
    {
        Catlass::Arch::Resource<Arch> res;
        const bool kv128 = (t_->dimK == 128ULL && t_->dimV == 128ULL);
        const uint32_t K = static_cast<uint32_t>(t_->dimK);
        const uint32_t V = static_cast<uint32_t>(t_->dimV);
        const bool disableRecompute = (t_->flags & FLAG_DISABLE_RECOMPUTE) != 0;
        const bool hasAkk = (t_->flags & FLAG_HAS_AKK) != 0;
        const bool hasAqk = (t_->flags & FLAG_HAS_AQK) != 0;
        const bool hasInitState = (t_->flags & FLAG_HAS_INIT_STATE) != 0;
        const bool hasDht = (t_->flags & FLAG_HAS_DHT) != 0;
        const uint64_t G = t_->groupSize;
        const uint64_t seg = t_->segChunks;

        InitCubeEvents();

        AscendC::GlobalTensor<int64_t> cuGm;
        if ((t_->flags & FLAG_IS_VARLEN) != 0) {
            cuGm.SetGlobalBuffer(cuRaw_);
        }

        for (uint64_t work = coreIdx_; work < t_->workCount; work += t_->blockDim) {
            const uint64_t seqIdx = work / t_->hk;
            const uint64_t hk = work % t_->hk;
            const SeqMeta seq = ResolveSeq(seqIdx, t_, cuGm);
            if (seq.numChunks == 0) {
                continue;
            }
            const uint64_t numSegs = (seq.numChunks + seg - 1ULL) / seg;

            if (!disableRecompute) {
                if (numSegs == 1ULL) {
                    const uint32_t winLen = static_cast<uint32_t>(seq.numChunks);
                    DispatchPass0(kv128, res, seq, hk, 0ULL, K, winLen, true, true, hasAkk, hasAqk);
                    for (uint64_t pairBegin = 0; pairBegin < G; pairBegin += 2ULL) {
                        const uint32_t pairCount = (pairBegin + 1ULL < G) ? 2U : 1U;
                        DispatchPass1FBody(kv128, res, seq, hk, 0ULL, K, V, pairCount, winLen, true);
                        DispatchPass2(kv128, res, seq, hk, 0ULL, K, V, pairCount, winLen, true, true, hasInitState);
                        DispatchPass1B(kv128, res, seq, hk, pairBegin, pairCount, 0ULL, V, winLen);
                        DispatchPass3(kv128, res, seq, hk, 0ULL, K, V, pairCount, winLen, true, hasDht);
                        DispatchPass4(kv128, res, seq, hk, 0ULL, K, pairCount, winLen);
                    }
                } else {
                    for (uint64_t pairBegin = 0; pairBegin < G; pairBegin += 2ULL) {
                        const uint32_t pairCount = (pairBegin + 1ULL < G) ? 2U : 1U;
                        for (uint64_t s = 0; s < numSegs; ++s) {
                            const uint64_t cBegin = s * seg;
                            const uint32_t winLen = static_cast<uint32_t>(
                                (cBegin + seg < seq.numChunks) ? seg : (seq.numChunks - cBegin));
                            const bool isLastSeg = (s + 1ULL == numSegs);
                            DispatchPass0(kv128, res, seq, hk, cBegin, K, winLen, isLastSeg, true, hasAkk, hasAqk);
                            DispatchPass1FBody(kv128, res, seq, hk, cBegin, K, V, pairCount, winLen, isLastSeg);
                            DispatchPass2(kv128, res, seq, hk, cBegin, K, V, pairCount, winLen, (s == 0ULL), isLastSeg, hasInitState);
                        }
                        for (int64_t s = static_cast<int64_t>(numSegs) - 1; s >= 0; --s) {
                            const uint64_t cBegin = static_cast<uint64_t>(s) * seg;
                            const uint32_t winLen = static_cast<uint32_t>(
                                (cBegin + seg < seq.numChunks) ? seg : (seq.numChunks - cBegin));
                            const bool isLastSeg = (s + 1 == static_cast<int64_t>(numSegs));
                            if (!isLastSeg) {
                                DispatchPass0(kv128, res, seq, hk, cBegin, K, winLen, true, true, hasAkk, hasAqk);
                                DispatchPass1FBody(kv128, res, seq, hk, cBegin, K, V, pairCount, winLen, true);
                                DispatchPass2(kv128, res, seq, hk, cBegin, K, V, pairCount, winLen, (s == 0), true, hasInitState);
                            }
                            DispatchPass1B(kv128, res, seq, hk, pairBegin, pairCount, cBegin, V, winLen);
                            DispatchPass3(kv128, res, seq, hk, cBegin, K, V, pairCount, winLen, isLastSeg, hasDht);
                            DispatchPass4(kv128, res, seq, hk, cBegin, K, pairCount, winLen);
                        }
                    }
                }
            } else {
                for (uint64_t pairBegin = 0; pairBegin < G; pairBegin += 2ULL) {
                    const uint32_t pairCount = (pairBegin + 1ULL < G) ? 2U : 1U;
                    for (int64_t s = static_cast<int64_t>(numSegs) - 1; s >= 0; --s) {
                        const uint64_t cBegin = static_cast<uint64_t>(s) * seg;
                        const uint32_t winLen = static_cast<uint32_t>(
                            (cBegin + seg < seq.numChunks) ? seg : (seq.numChunks - cBegin));
                        const bool isLastSeg = (s + 1 == static_cast<int64_t>(numSegs));
                        DispatchPass0(kv128, res, seq, hk, cBegin, K, winLen, true, true, hasAkk, hasAqk);
                        RunPass1BNoRecomp(res, seq, hk, pairBegin, pairCount, cBegin, K, V, winLen);
                        DispatchPass3(kv128, res, seq, hk, cBegin, K, V, pairCount, winLen, isLastSeg, hasDht);
                        DispatchPass4(kv128, res, seq, hk, cBegin, K, pairCount, winLen);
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
        for (uint32_t e = 0; e < 8U; ++e) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(e);
        }
        for (uint32_t s = 0; s < 2U; ++s) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s);
        }
    }

    __aicore__ inline void DrainCubeEvents()
    {
        for (uint32_t e = 0; e < 8U; ++e) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(e);
        }
        for (uint32_t s = 0; s < 2U; ++s) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s);
        }
    }

    // ---- GM Workspace Pointers ----
    __aicore__ inline __gm__ Bf16 *Slot2Bf16(uint32_t slot, uint64_t off) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + slot * SCRATCH_SLOT2_BYTES + off);
    }
    __aicore__ inline __gm__ Bf16 *P4Bf16(uint32_t slot, uint32_t cSub, uint32_t h, uint64_t off) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.scratchBase + slot * SCRATCH_SLOT2_BYTES + (cSub * 2U + h) * Slot2Off::P4_HEAD_STRIDE + off);
    }
    __aicore__ inline __gm__ Bf16 *BatCqBf16(uint32_t idx) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + idx * 4096ULL);
    }
    __aicore__ inline __gm__ Bf16 *BatCqABf16(uint32_t idx) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.scratchBase + idx * 4096ULL + 2048ULL);
    }

    __aicore__ inline __gm__ Bf16 *WinQ(uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.sharedBase + ws_.offWinQ + c * ws_.chunkKStride);
    }
    __aicore__ inline __gm__ Bf16 *WinK(uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.sharedBase + ws_.offWinK + c * ws_.chunkKStride);
    }
    __aicore__ inline __gm__ float *WinKK(uint32_t c) const
    {
        return reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.sharedBase + ws_.offWinKK + c * ws_.chunkMatF32Stride);
    }
    __aicore__ inline __gm__ float *WinQK(uint32_t c) const
    {
        return reinterpret_cast<__gm__ float *>(wsRaw_ + ws_.sharedBase + ws_.offWinQK + c * ws_.chunkMatF32Stride);
    }

    __aicore__ inline __gm__ Bf16 *WinS(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadS + c * ws_.stateBf16Stride);
    }
    __aicore__ inline __gm__ Bf16 *WinR(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadR + c * ws_.chunkVStride);
    }
    __aicore__ inline __gm__ Bf16 *WinUP(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadPSDOS + c * ws_.chunkPSDOSStride);
    }
    __aicore__ inline __gm__ Bf16 *WinM(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(
            wsRaw_ + ws_.HeadBase(h) + ws_.offHeadPSDOS + c * ws_.chunkPSDOSStride + ws_.chunkVStride);
    }
    __aicore__ inline __gm__ Bf16 *WinPSDOS(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadPSDOS + c * ws_.chunkPSDOSStride);
    }
    __aicore__ inline __gm__ Bf16 *WinWM(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadWM + c * ws_.chunkKStride);
    }
    __aicore__ inline __gm__ Bf16 *WinPRDOR(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadPRDOR + c * ws_.chunkPRDORStride);
    }
    __aicore__ inline __gm__ Bf16 *WinA(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadA + c * ws_.chunkMatBf16Stride);
    }
    __aicore__ inline __gm__ Bf16 *WinD(uint32_t h, uint32_t c) const
    {
        return reinterpret_cast<__gm__ Bf16 *>(wsRaw_ + ws_.HeadBase(h) + ws_.offHeadD + c * ws_.chunkMatBf16Stride);
    }

    // ---- Async L1 Load Primitives (1:1 HardEvent ID per L1 slot!) ----
    __aicore__ inline void ZeroL1(Catlass::Arch::Resource<Arch> &res, uint32_t l1Id, uint32_t bytes) const
    {
        auto local = res.l1Buf.template GetBufferByByte<Bf16>(L1Off(l1Id));
        AscendC::InitConstValueParams<Bf16> zero{1, static_cast<uint16_t>(bytes / DMA_BLOCK_BYTES), 0, Bf16(0)};
        AscendC::InitConstValue(local, zero);
        AscendC::PipeBarrier<PIPE_MTE2>();
    }

    template <class LayoutTagGm, class LayoutTagL1>
    __aicore__ inline void LoadGmToL1A(
        Catlass::Arch::Resource<Arch> &res,
        __gm__ Bf16 *ptr, uint32_t rows, uint32_t cols, uint32_t l1Id)
    {
        using C = CopyT<LayoutTagGm, Catlass::layout::RowMajor, Bf16>;
        AscendC::GlobalTensor<Bf16> gmT;
        gmT.SetGlobalBuffer(ptr);
        auto gm = tla::MakeTensor(gmT, tla::MakeLayout<Bf16, LayoutTagGm>(rows, cols), Catlass::Arch::PositionGM{});
        auto l1 = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(l1Id)),
            tla::MakeLayout<Bf16, LayoutTagL1>(rows, cols), Catlass::Arch::PositionL1{});
        typename C::template CopyGmToL1A<decltype(gm)> cp;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1Id);
        cp(l1, gm);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1Id);
    }

    template <class LayoutTagGm, class LayoutTagL1>
    __aicore__ inline void LoadGmToL1B(
        Catlass::Arch::Resource<Arch> &res,
        __gm__ Bf16 *ptr, uint32_t rows, uint32_t cols, uint32_t l1Id)
    {
        using C = CopyT<Catlass::layout::RowMajor, LayoutTagGm, Bf16>;
        AscendC::GlobalTensor<Bf16> gmT;
        gmT.SetGlobalBuffer(ptr);
        auto gm = tla::MakeTensor(gmT, tla::MakeLayout<Bf16, LayoutTagGm>(rows, cols), Catlass::Arch::PositionGM{});
        auto l1 = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(l1Id)),
            tla::MakeLayout<Bf16, LayoutTagL1>(rows, cols), Catlass::Arch::PositionL1{});
        typename C::template CopyGmToL1B<decltype(gm)> cp;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1Id);
        cp(l1, gm);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1Id);
    }

    template <class LayoutTagGm, class LayoutTagL1>
    __aicore__ inline void LoadStridedGmToL1A(
        Catlass::Arch::Resource<Arch> &res,
        __gm__ Bf16 *ptr, uint32_t validTokens, uint32_t D, uint32_t tokStride, uint32_t l1Id, bool noL2)
    {
        using C = CopyT<LayoutTagGm, Catlass::layout::RowMajor, Bf16>;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1Id);
        if (validTokens < CHUNK_SIZE) {
            ZeroL1(res, l1Id, CHUNK_SIZE * D * sizeof(Bf16));
        }
        AscendC::GlobalTensor<Bf16> gmT;
        gmT.SetGlobalBuffer(ptr);
        if (noL2) {
            gmT.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (std::is_same_v<LayoutTagGm, Catlass::layout::RowMajor>) {
            auto gm = tla::MakeTensor(gmT, tla::MakeLayout<Bf16, Catlass::layout::RowMajor>(CHUNK_SIZE, tokStride), Catlass::Arch::PositionGM{});
            auto tile = tla::GetTile(gm, tla::MakeCoord(0U, 0U), tla::MakeShape(validTokens, D));
            auto l1 = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(l1Id)),
                tla::MakeLayout<Bf16, LayoutTagL1>(CHUNK_SIZE, D), Catlass::Arch::PositionL1{});
            typename C::template CopyGmToL1A<decltype(tile)> cp;
            cp(l1, tile);
        } else {
            auto gm = tla::MakeTensor(gmT, tla::MakeLayout<Bf16, Catlass::layout::ColumnMajor>(tokStride, CHUNK_SIZE), Catlass::Arch::PositionGM{});
            auto tile = tla::GetTile(gm, tla::MakeCoord(0U, 0U), tla::MakeShape(D, validTokens));
            auto l1 = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(l1Id)),
                tla::MakeLayout<Bf16, LayoutTagL1>(D, CHUNK_SIZE), Catlass::Arch::PositionL1{});
            typename C::template CopyGmToL1A<decltype(tile)> cp;
            cp(l1, tile);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1Id);
    }

    template <class LayoutTagGm, class LayoutTagL1>
    __aicore__ inline void LoadStridedGmToL1B(
        Catlass::Arch::Resource<Arch> &res,
        __gm__ Bf16 *ptr, uint32_t validTokens, uint32_t D, uint32_t tokStride, uint32_t l1Id, bool noL2)
    {
        using C = CopyT<Catlass::layout::RowMajor, LayoutTagGm, Bf16>;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1Id);
        if (validTokens < CHUNK_SIZE) {
            ZeroL1(res, l1Id, CHUNK_SIZE * D * sizeof(Bf16));
        }
        AscendC::GlobalTensor<Bf16> gmT;
        gmT.SetGlobalBuffer(ptr);
        if (noL2) {
            gmT.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (std::is_same_v<LayoutTagGm, Catlass::layout::RowMajor>) {
            auto gm = tla::MakeTensor(gmT, tla::MakeLayout<Bf16, Catlass::layout::RowMajor>(CHUNK_SIZE, tokStride), Catlass::Arch::PositionGM{});
            auto tile = tla::GetTile(gm, tla::MakeCoord(0U, 0U), tla::MakeShape(validTokens, D));
            auto l1 = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(l1Id)),
                tla::MakeLayout<Bf16, LayoutTagL1>(CHUNK_SIZE, D), Catlass::Arch::PositionL1{});
            typename C::template CopyGmToL1B<decltype(tile)> cp;
            cp(l1, tile);
        } else {
            auto gm = tla::MakeTensor(gmT, tla::MakeLayout<Bf16, Catlass::layout::ColumnMajor>(tokStride, CHUNK_SIZE), Catlass::Arch::PositionGM{});
            auto tile = tla::GetTile(gm, tla::MakeCoord(0U, 0U), tla::MakeShape(D, validTokens));
            auto l1 = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(l1Id)),
                tla::MakeLayout<Bf16, LayoutTagL1>(D, CHUNK_SIZE), Catlass::Arch::PositionL1{});
            typename C::template CopyGmToL1B<decltype(tile)> cp;
            cp(l1, tile);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1Id);
    }

    template <class LayoutTagGm, class LayoutTagL1>
    __aicore__ inline void LoadKToL1A(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk,
        uint64_t cBegin, uint32_t c, uint32_t K, uint32_t l1Id)
    {
        if (directQK_) {
            const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
            const uint32_t valid = (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
            const uint64_t off = t_->kOffset + seq.batch * t_->kBatchStride +
                                 (seq.seqStart + chunkTok) * t_->kTokenStride + hk * t_->kHeadStride;
            LoadStridedGmToL1A<LayoutTagGm, LayoutTagL1>(res, kRaw_ + off, valid, K, static_cast<uint32_t>(t_->kTokenStride), l1Id, disableL2Stream_);
        } else {
            if constexpr (std::is_same_v<LayoutTagGm, Catlass::layout::RowMajor>) {
                LoadGmToL1A<LayoutTagGm, LayoutTagL1>(res, WinK(c), CHUNK_SIZE, K, l1Id);
            } else {
                LoadGmToL1A<LayoutTagGm, LayoutTagL1>(res, WinK(c), K, CHUNK_SIZE, l1Id);
            }
        }
    }

    template <class LayoutTagGm, class LayoutTagL1>
    __aicore__ inline void LoadKToL1B(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk,
        uint64_t cBegin, uint32_t c, uint32_t K, uint32_t l1Id)
    {
        if (directQK_) {
            const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
            const uint32_t valid = (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
            const uint64_t off = t_->kOffset + seq.batch * t_->kBatchStride +
                                 (seq.seqStart + chunkTok) * t_->kTokenStride + hk * t_->kHeadStride;
            LoadStridedGmToL1B<LayoutTagGm, LayoutTagL1>(res, kRaw_ + off, valid, K, static_cast<uint32_t>(t_->kTokenStride), l1Id, disableL2Stream_);
        } else {
            if constexpr (std::is_same_v<LayoutTagGm, Catlass::layout::RowMajor>) {
                LoadGmToL1B<LayoutTagGm, LayoutTagL1>(res, WinK(c), CHUNK_SIZE, K, l1Id);
            } else {
                LoadGmToL1B<LayoutTagGm, LayoutTagL1>(res, WinK(c), K, CHUNK_SIZE, l1Id);
            }
        }
    }

    template <class LayoutTagGm, class LayoutTagL1>
    __aicore__ inline void LoadQToL1A(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk,
        uint64_t cBegin, uint32_t c, uint32_t K, uint32_t l1Id)
    {
        if (directQK_) {
            const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
            const uint32_t valid = (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
            const uint64_t off = t_->qOffset + seq.batch * t_->qBatchStride +
                                 (seq.seqStart + chunkTok) * t_->qTokenStride + hk * t_->qHeadStride;
            LoadStridedGmToL1A<LayoutTagGm, LayoutTagL1>(res, qRaw_ + off, valid, K, static_cast<uint32_t>(t_->qTokenStride), l1Id, disableL2Stream_);
        } else {
            if constexpr (std::is_same_v<LayoutTagGm, Catlass::layout::RowMajor>) {
                LoadGmToL1A<LayoutTagGm, LayoutTagL1>(res, WinQ(c), CHUNK_SIZE, K, l1Id);
            } else {
                LoadGmToL1A<LayoutTagGm, LayoutTagL1>(res, WinQ(c), K, CHUNK_SIZE, l1Id);
            }
        }
    }

    template <class LayoutTagGm, class LayoutTagL1>
    __aicore__ inline void LoadQToL1B(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk,
        uint64_t cBegin, uint32_t c, uint32_t K, uint32_t l1Id)
    {
        if (directQK_) {
            const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
            const uint32_t valid = (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
            const uint64_t off = t_->qOffset + seq.batch * t_->qBatchStride +
                                 (seq.seqStart + chunkTok) * t_->qTokenStride + hk * t_->qHeadStride;
            LoadStridedGmToL1B<LayoutTagGm, LayoutTagL1>(res, qRaw_ + off, valid, K, static_cast<uint32_t>(t_->qTokenStride), l1Id, disableL2Stream_);
        } else {
            if constexpr (std::is_same_v<LayoutTagGm, Catlass::layout::RowMajor>) {
                LoadGmToL1B<LayoutTagGm, LayoutTagL1>(res, WinQ(c), CHUNK_SIZE, K, l1Id);
            } else {
                LoadGmToL1B<LayoutTagGm, LayoutTagL1>(res, WinQ(c), K, CHUNK_SIZE, l1Id);
            }
        }
    }

    __aicore__ inline void LoadDOToL1B(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hv,
        uint64_t cBegin, uint32_t c, uint32_t V, uint32_t l1Id)
    {
        const uint64_t chunkTok = (cBegin + c) * CHUNK_SIZE;
        const uint32_t valid = (seq.seqLen - chunkTok < CHUNK_SIZE) ? static_cast<uint32_t>(seq.seqLen - chunkTok) : CHUNK_SIZE;
        if (t_->layoutCode == LAYOUT_BNSD) {
            const uint64_t off = ((seq.batch * t_->hv + hv) * t_->seqLen + seq.seqStart + chunkTok) * V;
            LoadStridedGmToL1B<Catlass::layout::RowMajor, typename CR_BF16::LayoutTagL1B>(res, dORaw_ + off, valid, V, V, l1Id, disableL2Stream_);
        } else {
            const uint64_t off = ((seq.batch * t_->seqLen + seq.seqStart + chunkTok) * t_->hv + hv) * V;
            LoadStridedGmToL1B<Catlass::layout::RowMajor, typename CR_BF16::LayoutTagL1B>(
                res, dORaw_ + off, valid, V, static_cast<uint32_t>(t_->hv * V), l1Id, disableL2Stream_);
        }
    }

    // ---- True Async Pipelined Mmad (MTE2 || MTE1 || M || FIX!) ----
    template <class C, typename OutT>
    __aicore__ inline void MmadAsync(
        Catlass::Arch::Resource<Arch> &res,
        uint32_t idA, bool waitA, bool releaseA,
        uint32_t idB, bool waitB, bool releaseB,
        __gm__ OutT *cPtr, uint32_t M, uint32_t N, uint32_t K)
    {
        const uint32_t s = curL0_;
        curL0_ ^= 1U;

        auto l1A = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(idA)),
            tla::MakeLayout<Bf16, typename C::LayoutTagL1A>(M, K), Catlass::Arch::PositionL1{});
        auto l1B = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(idB)),
            tla::MakeLayout<Bf16, typename C::LayoutTagL1B>(K, N), Catlass::Arch::PositionL1{});
        auto l0A = tla::MakeTensor(res.l0ABuf.template GetBufferByByte<Bf16>(s * L0A_STRIDE),
            tla::MakeLayout<Bf16, typename C::LayoutTagL0A>(M, K), Catlass::Arch::PositionL0A{});
        auto l0B = tla::MakeTensor(res.l0BBuf.template GetBufferByByte<Bf16>(s * L0B_STRIDE),
            tla::MakeLayout<Bf16, typename C::LayoutTagL0B>(K, N), Catlass::Arch::PositionL0B{});
        auto l0C = tla::MakeTensor(res.l0CBuf.template GetBufferByByte<float>(s * L0C_STRIDE),
            tla::MakeLayoutL0C(M, N), Catlass::Arch::PositionL0C{});

        AscendC::GlobalTensor<OutT> cGmT;
        cGmT.SetGlobalBuffer(cPtr);
        auto cGm = tla::MakeTensor(cGmT, tla::MakeLayout<OutT, Catlass::layout::RowMajor>(M, N), Catlass::Arch::PositionGM{});

        typename C::CopyL1ToL0A cpA;
        typename C::CopyL1ToL0B cpB;
        typename C::template CopyL0CToGm<decltype(cGm)> cpOut;
        Catlass::Gemm::Tile::TileMmadTla<Arch, Bf16, typename C::LayoutTagL1A> mma;

        if (waitA) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idA);
        if (waitB) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idB);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
        cpA(l0A, l1A);
        cpB(l0B, l1B);
        if (releaseA) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idA);
        if (releaseB) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idB);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s);
        mma(l0C, l0A, l0B, M, N, K, true, 0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s);
        cpOut(cGm, l0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s);
    }

    template <typename OutT>
    __aicore__ inline void MmadCR2AccumAsync(
        Catlass::Arch::Resource<Arch> &res,
        uint32_t idA1, bool waitA1, bool releaseA1,
        uint32_t idB1, bool waitB1, bool releaseB1,
        uint32_t idA2, bool waitA2, bool releaseA2,
        uint32_t idB2, bool waitB2, bool releaseB2,
        __gm__ OutT *outPtr, uint32_t M, uint32_t N, uint32_t K)
    {
        using C = CopyT<Catlass::layout::ColumnMajor, Catlass::layout::RowMajor, OutT>;
        const uint32_t s = curL0_;
        curL0_ ^= 1U;

        auto l1A1 = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(idA1)),
            tla::MakeLayout<Bf16, typename C::LayoutTagL1A>(M, K), Catlass::Arch::PositionL1{});
        auto l1B1 = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(idB1)),
            tla::MakeLayout<Bf16, typename C::LayoutTagL1B>(K, N), Catlass::Arch::PositionL1{});
        auto l1A2 = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(idA2)),
            tla::MakeLayout<Bf16, typename C::LayoutTagL1A>(M, K), Catlass::Arch::PositionL1{});
        auto l1B2 = tla::MakeTensor(res.l1Buf.template GetBufferByByte<Bf16>(L1Off(idB2)),
            tla::MakeLayout<Bf16, typename C::LayoutTagL1B>(K, N), Catlass::Arch::PositionL1{});
        auto l0A = tla::MakeTensor(res.l0ABuf.template GetBufferByByte<Bf16>(s * L0A_STRIDE),
            tla::MakeLayout<Bf16, typename C::LayoutTagL0A>(M, K), Catlass::Arch::PositionL0A{});
        auto l0B = tla::MakeTensor(res.l0BBuf.template GetBufferByByte<Bf16>(s * L0B_STRIDE),
            tla::MakeLayout<Bf16, typename C::LayoutTagL0B>(K, N), Catlass::Arch::PositionL0B{});
        auto l0C = tla::MakeTensor(res.l0CBuf.template GetBufferByByte<float>(s * L0C_STRIDE),
            tla::MakeLayoutL0C(M, N), Catlass::Arch::PositionL0C{});

        typename C::CopyL1ToL0A cpA;
        typename C::CopyL1ToL0B cpB;
        Catlass::Gemm::Tile::TileMmadTla<Arch, Bf16, typename C::LayoutTagL1A> mma;

        if (waitA1) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idA1);
        if (waitB1) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idB1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
        cpA(l0A, l1A1);
        cpB(l0B, l1B1);
        if (releaseA1) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idA1);
        if (releaseB1) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idB1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s);
        mma(l0C, l0A, l0B, M, N, K, true, 0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);

        if (waitA2) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idA2);
        if (waitB2) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(idB2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
        cpA(l0A, l1A2);
        cpB(l0B, l1B2);
        if (releaseA2) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idA2);
        if (releaseB2) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(idB2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(s);
        mma(l0C, l0A, l0B, M, N, K, false, 0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s);

        AscendC::GlobalTensor<OutT> outGmT;
        outGmT.SetGlobalBuffer(outPtr);
        auto outGm = tla::MakeTensor(outGmT, tla::MakeLayout<OutT, Catlass::layout::RowMajor>(M, N), Catlass::Arch::PositionGM{});
        typename C::template CopyL0CToGm<decltype(outGm)> cpOut;
        cpOut(outGm, l0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s);
    }

    // ---- Dispatch Wrappers (compile-time K=128, V=128 specialization, zero code bloat!) ----
    __aicore__ inline void DispatchPass0(
        bool kv128, Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t cBegin,
        uint32_t K, uint32_t winLen, bool needQ, bool needK, bool hasAkk, bool hasAqk)
    {
        if (kv128) RunPass0<true>(res, seq, hk, cBegin, 128U, winLen, needQ, needK, hasAkk, hasAqk);
        else       RunPass0<false>(res, seq, hk, cBegin, K, winLen, needQ, needK, hasAkk, hasAqk);
    }
    __aicore__ inline void DispatchPass1FBody(
        bool kv128, Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t cBegin,
        uint32_t K, uint32_t V, uint32_t pairCount, uint32_t winLen, bool needBwd)
    {
        if (kv128) RunPass1FBody<true>(res, seq, hk, cBegin, 128U, 128U, pairCount, winLen, needBwd);
        else       RunPass1FBody<false>(res, seq, hk, cBegin, K, V, pairCount, winLen, needBwd);
    }
    __aicore__ inline void DispatchPass2(
        bool kv128, Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t cBegin,
        uint32_t K, uint32_t V, uint32_t pairCount, uint32_t winLen, bool isFirstSeg, bool saveAllWinS, bool hasInitState)
    {
        if (kv128) RunPass2<true>(res, seq, hk, cBegin, 128U, 128U, pairCount, winLen, isFirstSeg, saveAllWinS, hasInitState);
        else       RunPass2<false>(res, seq, hk, cBegin, K, V, pairCount, winLen, isFirstSeg, saveAllWinS, hasInitState);
    }
    __aicore__ inline void DispatchPass1B(
        bool kv128, Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint32_t pairCount, uint64_t cBegin, uint32_t V, uint32_t winLen)
    {
        if (kv128) RunPass1B<true>(res, seq, hk, pairBegin, pairCount, cBegin, 128U, winLen);
        else       RunPass1B<false>(res, seq, hk, pairBegin, pairCount, cBegin, V, winLen);
    }
    __aicore__ inline void DispatchPass3(
        bool kv128, Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t cBegin,
        uint32_t K, uint32_t V, uint32_t pairCount, uint32_t winLen, bool isLastSeg, bool hasDht)
    {
        if (kv128) RunPass3<true>(res, seq, hk, cBegin, 128U, 128U, pairCount, winLen, isLastSeg, hasDht);
        else       RunPass3<false>(res, seq, hk, cBegin, K, V, pairCount, winLen, isLastSeg, hasDht);
    }
    __aicore__ inline void DispatchPass4(
        bool kv128, Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t cBegin,
        uint32_t K, uint32_t pairCount, uint32_t winLen)
    {
        if (kv128) RunPass4<true>(res, seq, hk, cBegin, 128U, pairCount, winLen);
        else       RunPass4<false>(res, seq, hk, cBegin, K, pairCount, winLen);
    }

    // ---- PASS 0: Fully Async Double-Buffered KK & QK ----
    template <bool KV128>
    __aicore__ __attribute__((noinline)) void RunPass0(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t cBegin,
        uint32_t kArg, uint32_t winLen, bool needQ, bool needK, bool hasAkk, bool hasAqk)
    {
        const uint32_t K = KV128 ? 128U : kArg;
        const bool doKK = needK && !hasAkk;
        const bool doQK = needQ && !hasAqk;
        if (!doKK && !doQK) {
            return;
        }
        for (uint32_t c = 0; c < winLen; ++c) {
            const uint32_t p = c & 1U;
            const uint32_t idKB = p;          // 0, 1
            const uint32_t idKA = 2U + p;     // 2, 3
            const uint32_t idQA = 4U + p;     // 4, 5
            if (!directQK_) {
                WaitCross(FlagAivToAic(p));
            }
            LoadKToL1B<Catlass::layout::ColumnMajor, typename RC_F32::LayoutTagL1B>(res, seq, hk, cBegin, c, K, idKB);
            if (doKK) LoadKToL1A<Catlass::layout::RowMajor, typename RC_F32::LayoutTagL1A>(res, seq, hk, cBegin, c, K, idKA);
            if (doQK) LoadQToL1A<Catlass::layout::RowMajor, typename RC_F32::LayoutTagL1A>(res, seq, hk, cBegin, c, K, idQA);
            if (doKK && doQK) {
                MmadAsync<RC_F32>(res, idKA, true, true, idKB, true, false, WinKK(c), CHUNK_SIZE, CHUNK_SIZE, K);
                MmadAsync<RC_F32>(res, idQA, true, true, idKB, false, true, WinQK(c), CHUNK_SIZE, CHUNK_SIZE, K);
            } else if (doKK) {
                MmadAsync<RC_F32>(res, idKA, true, true, idKB, true, true, WinKK(c), CHUNK_SIZE, CHUNK_SIZE, K);
            } else {
                MmadAsync<RC_F32>(res, idQA, true, true, idKB, true, true, WinQK(c), CHUNK_SIZE, CHUNK_SIZE, K);
            }
            if (!directQK_) {
                NotifyCross<PIPE_FIX>(FlagAicToAiv(p));
            }
        }
        if (directQK_) {
            NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_0);
        }
    }

    // ---- PASS 1F-B: Window-Decoupled Block-4 Async Stream (ZERO AIV waits mid-window!) ----
    // Reads beta*V from WinR(h, c), A_BG from WinD(h, c), A_R from WinPRDOR(h, c)!
    template <bool KV128>
    __aicore__ __attribute__((noinline)) void RunPass1FBody(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t cBegin,
        uint32_t kArg, uint32_t vArg, uint32_t pairCount, uint32_t winLen, bool needBwd)
    {
        const uint32_t K = KV128 ? 128U : kArg;
        const uint32_t V = KV128 ? 128U : vArg;
        uint32_t step = 0U;
        for (uint32_t c0 = 0; c0 < winLen; c0 += 4U) {
            const uint32_t blk = c0 >> 2;
            const uint32_t cEnd = (c0 + 4U < winLen) ? (c0 + 4U) : winLen;
            WaitCross(FlagAivToAic(blk & 1U));

            for (uint32_t c = c0; c < cEnd; ++c) {
                const uint32_t idK = 6U + (c & 1U); // K ping-pong across chunks (6, 7), shared across h=0,1!
                LoadKToL1B<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1B>(res, seq, hk, cBegin, c, K, idK);
                bool kWaited = false;

                for (uint32_t h = 0; h < pairCount; ++h) {
                    const uint32_t p = step & 1U;
                    ++step;
                    const uint32_t idA  = p;          // 0, 1 (A, then A_R)
                    const uint32_t idBV = 2U + p;     // 2, 3 (beta*V)
                    const uint32_t idBG = 4U + p;     // 4, 5 (A_BG)
                    const bool isLastH = (h + 1U == pairCount);

                    LoadGmToL1A<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1A>(res, WinA(h, c), CHUNK_SIZE, CHUNK_SIZE, idA);
                    LoadGmToL1B<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1B>(res, WinR(h, c), CHUNK_SIZE, V, idBV);
                    LoadGmToL1A<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1A>(res, WinD(h, c), CHUNK_SIZE, CHUNK_SIZE, idBG);

                    MmadAsync<RR_BF16>(res, idA, true, true, idBV, true, true, WinUP(h, c), CHUNK_SIZE, V, CHUNK_SIZE);
                    if (needBwd) {
                        // Reuse idA (already released!) to load A_R while W = A_BG @ K runs!
                        LoadGmToL1A<Catlass::layout::ColumnMajor, typename CR_BF16::LayoutTagL1A>(res, WinPRDOR(h, c), CHUNK_SIZE, CHUNK_SIZE, idA);
                        MmadAsync<RR_BF16>(res, idBG, true, true, idK, !kWaited, false, WinWM(h, c), CHUNK_SIZE, K, CHUNK_SIZE);
                        kWaited = true;
                        MmadAsync<CR_BF16>(res, idA, true, true, idK, false, isLastH, WinM(h, c), CHUNK_SIZE, K, CHUNK_SIZE);
                    } else {
                        MmadAsync<RR_BF16>(res, idBG, true, true, idK, !kWaited, isLastH, WinWM(h, c), CHUNK_SIZE, K, CHUNK_SIZE);
                        kWaited = true;
                    }
                }
            }
        }
        NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_0);
    }

    // ---- PASS 2: Async WY Forward Recurrence (BF16 dS Fixpipe!) ----
    template <bool KV128>
    __aicore__ __attribute__((noinline)) void RunPass2(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t cBegin,
        uint32_t kArg, uint32_t vArg, uint32_t pairCount, uint32_t winLen,
        bool isFirstSeg, bool saveAllWinS, bool hasInitState)
    {
        const uint32_t K = KV128 ? 128U : kArg;
        const uint32_t V = KV128 ? 128U : vArg;
        for (uint32_t c = 0; c < winLen; ++c) {
            const bool skipWS = (c == 0U && isFirstSeg && !hasInitState);
            const uint32_t sIdx = saveAllWinS ? c : 0U;

            if (!skipWS) {
                for (uint32_t h = 0; h < pairCount; ++h) {
                    const uint32_t idW = h;      // 0, 1
                    const uint32_t idS = 2U + h; // 2, 3
                    WaitCross(FlagAivToAic(h));
                    LoadGmToL1A<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1A>(res, WinWM(h, c), CHUNK_SIZE, K, idW);
                    LoadGmToL1B<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1B>(res, WinS(h, sIdx), K, V, idS);
                    MmadAsync<RR_BF16>(res, idW, true, true, idS, true, true, Slot2Bf16(h, Slot2Off::TMP_32V), CHUNK_SIZE, V, K);
                    NotifyCross<PIPE_FIX>(FlagAicToAiv(h));
                }
            }
            // Prefetch K immediately (overlaps with AIV Step 2A!)
            const uint32_t idK = 6U + (c & 1U);
            LoadKToL1A<Catlass::layout::ColumnMajor, typename CR_BF16::LayoutTagL1A>(res, seq, hk, cBegin, c, K, idK);
            for (uint32_t h = 0; h < pairCount; ++h) {
                const uint32_t idRS = 4U + h; // 4, 5
                WaitCross(FlagAivToAic(h));
                LoadGmToL1B<Catlass::layout::RowMajor, typename CR_BF16::LayoutTagL1B>(res, Slot2Bf16(h, Slot2Off::TMP_32V), CHUNK_SIZE, V, idRS);
                MmadAsync<CR_BF16>(res, idK, (h == 0U), (h + 1U == pairCount), idRS, true, true, Slot2Bf16(h, Slot2Off::DH_DELTA), K, V, CHUNK_SIZE);
                NotifyCross<PIPE_FIX>(FlagAicToAiv(h));
            }
        }
    }

    // ---- PASS 1B: Fully Async CqA = Cq@A + P_intra = CqA^T@dO ----
    template <bool KV128>
    __aicore__ __attribute__((noinline)) void RunPass1B(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint32_t pairCount, uint64_t cBegin, uint32_t vArg, uint32_t winLen)
    {
        const uint32_t V = KV128 ? 128U : vArg;
        const uint32_t total = pairCount * winLen;
        if (directDO_) {
            WaitCross(FLAG_AIV_TO_AIC_0);
            for (uint32_t i = 0; i < total; ++i) {
                const uint32_t p = i & 1U;
                const uint32_t c = (pairCount == 2U) ? (i >> 1) : i;
                const uint32_t h = (pairCount == 2U) ? (i & 1U) : 0U;
                LoadGmToL1A<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1A>(res, BatCqBf16(i), CHUNK_SIZE, CHUNK_SIZE, p);
                LoadGmToL1B<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1B>(res, WinA(h, c), CHUNK_SIZE, CHUNK_SIZE, 2U + p);
                MmadAsync<RR_BF16>(res, p, true, true, 2U + p, true, true, BatCqABf16(i), CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t i = 0; i < total; ++i) {
                const uint32_t p = i & 1U;
                const uint32_t c = (pairCount == 2U) ? (i >> 1) : i;
                const uint32_t h = (pairCount == 2U) ? (i & 1U) : 0U;
                const uint64_t hv = hk * t_->groupSize + pairBegin + h;
                LoadGmToL1A<Catlass::layout::ColumnMajor, typename CR_BF16::LayoutTagL1A>(res, BatCqABf16(i), CHUNK_SIZE, CHUNK_SIZE, p);
                LoadDOToL1B(res, seq, hv, cBegin, c, V, 2U + p);
                MmadAsync<CR_BF16>(res, p, true, true, 2U + p, true, true, WinUP(h, c), CHUNK_SIZE, V, CHUNK_SIZE);
            }
            NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_0);
        } else {
            for (uint32_t i = 0; i < total; ++i) {
                const uint32_t s = i & 1U;
                const uint32_t c = (pairCount == 2U) ? (i >> 1) : i;
                const uint32_t h = (pairCount == 2U) ? (i & 1U) : 0U;
                WaitCross(FlagAivToAic(s));
                LoadGmToL1A<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1A>(res, Slot2Bf16(s, Slot2Off::CQ_BF16), CHUNK_SIZE, CHUNK_SIZE, 0);
                LoadGmToL1B<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1B>(res, WinA(h, c), CHUNK_SIZE, CHUNK_SIZE, 1);
                LoadGmToL1B<Catlass::layout::RowMajor, typename CR_BF16::LayoutTagL1B>(res, Slot2Bf16(s, Slot2Off::TMP_32V), CHUNK_SIZE, V, 2);
                MmadAsync<RR_BF16>(res, 0, true, true, 1, true, true, Slot2Bf16(s, Slot2Off::CQA_BF16), CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE);
                AscendC::PipeBarrier<PIPE_ALL>();
                LoadGmToL1A<Catlass::layout::ColumnMajor, typename CR_BF16::LayoutTagL1A>(res, Slot2Bf16(s, Slot2Off::CQA_BF16), CHUNK_SIZE, CHUNK_SIZE, 0);
                MmadAsync<CR_BF16>(res, 0, true, true, 2, true, true, WinUP(h, c), CHUNK_SIZE, V, CHUNK_SIZE);
                NotifyCross<PIPE_FIX>(FlagAicToAiv(s));
            }
        }
    }

    // ---- PASS 1B (disable_recompute) ----
    __aicore__ __attribute__((noinline)) void RunPass1BNoRecomp(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t pairBegin,
        uint32_t pairCount, uint64_t cBegin, uint32_t K, uint32_t V, uint32_t winLen)
    {
        const uint32_t total = pairCount * winLen;
        for (uint32_t i = 0; i < total; ++i) {
            const uint32_t s = i & 1U;
            const uint32_t c = (pairCount == 2U) ? (i >> 1) : i;
            const uint32_t h = (pairCount == 2U) ? (i & 1U) : 0U;
            const uint64_t hv = hk * t_->groupSize + pairBegin + h;
            WaitCross(FlagAivToAic(s));

            LoadGmToL1A<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1A>(res, Slot2Bf16(s, Slot2Off::CQ_BF16), CHUNK_SIZE, CHUNK_SIZE, 0);
            LoadGmToL1B<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1B>(res, WinA(h, c), CHUNK_SIZE, CHUNK_SIZE, 1);
            LoadGmToL1A<Catlass::layout::ColumnMajor, typename CR_BF16::LayoutTagL1A>(res, Slot2Bf16(s, Slot2Off::A_R_BF16), CHUNK_SIZE, CHUNK_SIZE, 2);
            LoadGmToL1B<Catlass::layout::RowMajor, typename CR_BF16::LayoutTagL1B>(res, WinK(c), CHUNK_SIZE, K, 3);
            if (directDO_) {
                LoadDOToL1B(res, seq, hv, cBegin, c, V, 4);
            } else {
                LoadGmToL1B<Catlass::layout::RowMajor, typename CR_BF16::LayoutTagL1B>(res, Slot2Bf16(s, Slot2Off::TMP_32V), CHUNK_SIZE, V, 4);
            }
            MmadAsync<RR_BF16>(res, 0, true, true, 1, true, true, Slot2Bf16(s, Slot2Off::CQA_BF16), CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE);
            MmadAsync<CR_BF16>(res, 2, true, true, 3, true, true, WinM(h, c), CHUNK_SIZE, K, CHUNK_SIZE);
            AscendC::PipeBarrier<PIPE_ALL>();
            LoadGmToL1A<Catlass::layout::ColumnMajor, typename CR_BF16::LayoutTagL1A>(res, Slot2Bf16(s, Slot2Off::CQA_BF16), CHUNK_SIZE, CHUNK_SIZE, 0);
            MmadAsync<CR_BF16>(res, 0, true, true, 4, true, true, WinUP(h, c), CHUNK_SIZE, V, CHUNK_SIZE);
            NotifyCross<PIPE_FIX>(FlagAicToAiv(s));
        }
    }

    // ---- PASS 3: Async WY Backward + BF16 dH_delta + Early-Notify (overlaps RDH & PS_DOS/PR_DOR with AIV!) ----
    template <bool KV128>
    __aicore__ __attribute__((noinline)) void RunPass3(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t cBegin,
        uint32_t kArg, uint32_t vArg, uint32_t pairCount, uint32_t winLen, bool isLastSeg, bool hasDht)
    {
        const uint32_t K = KV128 ? 128U : kArg;
        const uint32_t V = KV128 ? 128U : vArg;
        for (int32_t ci = static_cast<int32_t>(winLen) - 1; ci >= 0; --ci) {
            const uint32_t c = static_cast<uint32_t>(ci);
            const bool hasDhIn = (c + 1U < winLen) || !isLastSeg || hasDht;

            if (hasDhIn) {
                for (uint32_t h = 0; h < pairCount; ++h) {
                    WaitCross(FlagAivToAic(h));
                    LoadGmToL1A<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1A>(res, WinM(h, c), CHUNK_SIZE, K, 0);
                    LoadGmToL1B<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1B>(res, Slot2Bf16(h, Slot2Off::DH_BF16), K, V, 1);
                    MmadAsync<RR_BF16>(res, 0, true, true, 1, true, true, Slot2Bf16(h, Slot2Off::TMP_32V), CHUNK_SIZE, V, K);
                    // Early-Notify: AIV Step 3A only needs MdH (TMP_32V), overlaps with RDH!
                    NotifyCross<PIPE_FIX>(FlagAicToAiv(h));

                    LoadGmToL1A<Catlass::layout::RowMajor, typename RC_BF16::LayoutTagL1A>(res, WinR(h, c), CHUNK_SIZE, V, 2);
                    LoadGmToL1B<Catlass::layout::ColumnMajor, typename RC_BF16::LayoutTagL1B>(res, Slot2Bf16(h, Slot2Off::DH_BF16), V, K, 3);
                    MmadAsync<RC_BF16>(res, 2, true, true, 3, true, true, WinWM(h, c), CHUNK_SIZE, K, V);
                }
            }

            // Prefetch K and Q into L1 slots 6, 7 while AIV runs Step 3A!
            LoadKToL1A<Catlass::layout::ColumnMajor, typename CR_BF16::LayoutTagL1A>(res, seq, hk, cBegin, c, K, 6);
            LoadQToL1A<Catlass::layout::ColumnMajor, typename CR_BF16::LayoutTagL1A>(res, seq, hk, cBegin, c, K, 7);

            for (uint32_t h = 0; h < pairCount; ++h) {
                const bool isFirstH = (h == 0U);
                const bool isLastH  = (h + 1U == pairCount);
                WaitCross(FlagAivToAic(h));

                LoadGmToL1B<Catlass::layout::RowMajor, typename CR_BF16::LayoutTagL1B>(res, Slot2Bf16(h, Slot2Off::TMP_32V), CHUNK_SIZE, V, 0);
                LoadGmToL1B<Catlass::layout::RowMajor, typename CR_BF16::LayoutTagL1B>(res, Slot2Bf16(h, Slot2Off::TMP_32V_B), CHUNK_SIZE, V, 1);
                MmadCR2AccumAsync<Bf16>(res, 6, isFirstH, isLastH, 0, true, true,
                                        7, isFirstH, isLastH, 1, true, true,
                                        Slot2Bf16(h, Slot2Off::DH_DELTA), K, V, CHUNK_SIZE);
                // Early-Notify: AIV Step 3B only needs DH_DELTA, overlaps 100% with PS_DOS & PR_DOR!
                NotifyCross<PIPE_FIX>(FlagAicToAiv(h));

                LoadGmToL1A<Catlass::layout::RowMajor, typename RC_BF16::LayoutTagL1A>(res, Slot2Bf16(h, Slot2Off::TMP_64V), 2 * CHUNK_SIZE, V, 2);
                LoadGmToL1B<Catlass::layout::ColumnMajor, typename RC_BF16::LayoutTagL1B>(res, WinS(h, c), V, K, 3);
                LoadGmToL1B<Catlass::layout::ColumnMajor, typename RC_BF16::LayoutTagL1B>(res, WinR(h, c), V, CHUNK_SIZE, 4);
                MmadAsync<RC_BF16>(res, 2, true, false, 3, true, true, WinPSDOS(h, c), 2 * CHUNK_SIZE, K, V);
                MmadAsync<RC_BF16>(res, 2, false, true, 4, true, true, WinPRDOR(h, c), 2 * CHUNK_SIZE, CHUNK_SIZE, V);
            }
        }
        // Final drain so all WinPSDOS / WinPRDOR / WinWM writes are visible before Pass 4!
        NotifyCross<PIPE_FIX>(FLAG_AIC_TO_AIV_0);
    }

    // ---- PASS 4: Async 2-Chunk x 2-Head Batched per Sync (K & Q loaded ONCE per chunk!) ----
    template <bool KV128>
    __aicore__ __attribute__((noinline)) void RunPass4(
        Catlass::Arch::Resource<Arch> &res, const SeqMeta &seq, uint64_t hk, uint64_t cBegin,
        uint32_t kArg, uint32_t pairCount, uint32_t winLen)
    {
        const uint32_t K = KV128 ? 128U : kArg;
        uint32_t step = 0U;
        for (uint32_t c0 = 0; c0 < winLen; c0 += 2U) {
            const uint32_t s = (c0 >> 1) & 1U;
            const uint32_t cnt = (c0 + 2U <= winLen) ? 2U : (winLen - c0);
            WaitCross(FlagAivToAic(s));

            for (uint32_t cSub = 0; cSub < cnt; ++cSub) {
                const uint32_t c = c0 + cSub;
                const uint32_t idK = 6U;
                const uint32_t idQ = 7U;
                LoadKToL1B<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1B>(res, seq, hk, cBegin, c, K, idK);
                LoadQToL1B<Catlass::layout::RowMajor, typename CR_BF16::LayoutTagL1B>(res, seq, hk, cBegin, c, K, idQ);

                for (uint32_t h = 0; h < pairCount; ++h) {
                    const uint32_t p = step & 1U;
                    ++step;
                    const uint32_t idGQK = p;       // 0, 1
                    const uint32_t idGQ  = 2U + p;  // 2, 3
                    const uint32_t idGKB = 4U + p;  // 4, 5
                    const bool isFirstH = (h == 0U);
                    const bool isLastH  = (h + 1U == pairCount);

                    LoadGmToL1A<Catlass::layout::RowMajor, typename RR_BF16::LayoutTagL1A>(
                        res, P4Bf16(s, cSub, h, Slot2Off::P4_GAMMA_QK), 2 * CHUNK_SIZE, CHUNK_SIZE, idGQK);
                    LoadGmToL1A<Catlass::layout::ColumnMajor, typename CR_BF16::LayoutTagL1A>(
                        res, P4Bf16(s, cSub, h, Slot2Off::P4_GAMMA_Q), CHUNK_SIZE, CHUNK_SIZE, idGQ);
                    LoadGmToL1A<Catlass::layout::ColumnMajor, typename CR_BF16::LayoutTagL1A>(
                        res, P4Bf16(s, cSub, h, Slot2Off::P4_GAMMA_KB), CHUNK_SIZE, CHUNK_SIZE, idGKB);

                    MmadAsync<RR_BF16>(res, idGQK, true, true, idK, isFirstH, false,
                                       P4Bf16(s, cSub, h, Slot2Off::P4_AQ_AK), 2 * CHUNK_SIZE, K, CHUNK_SIZE);
                    MmadCR2AccumAsync<Bf16>(res, idGQ, true, true, idQ, isFirstH, isLastH,
                                            idGKB, true, true, idK, false, isLastH,
                                            P4Bf16(s, cSub, h, Slot2Off::P4_BQK), CHUNK_SIZE, K, CHUNK_SIZE);
                }
            }
            NotifyCross<PIPE_FIX>(FlagAicToAiv(s));
        }
    }

    const FlashGdnGradTilingData *__restrict t_ = nullptr;
    GM_ADDR wsRaw_ = nullptr;
    __gm__ Bf16 *qRaw_ = nullptr;
    __gm__ Bf16 *kRaw_ = nullptr;
    __gm__ Bf16 *dORaw_ = nullptr;
    __gm__ int64_t *cuRaw_ = nullptr;
    uint64_t coreIdx_ = 0;
    CoreWorkspaceOffsets ws_{};
    uint32_t curL0_ = 0;
    bool directQK_ = false;
    bool directDO_ = false;
    bool disableL2Stream_ = false;
};

} // namespace GDN::FlashBwd::Arch22

#endif // FLASH_GDN_GRAD_ARCH22_CUBE_H
