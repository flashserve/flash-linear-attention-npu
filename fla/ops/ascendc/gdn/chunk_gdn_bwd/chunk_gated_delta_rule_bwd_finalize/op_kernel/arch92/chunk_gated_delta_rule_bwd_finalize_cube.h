#ifndef CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_ARCH92_CUBE_H
#define CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_ARCH92_CUBE_H

#include "chunk_gated_delta_rule_bwd_finalize_common.h"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/copy_l0c_to_l1.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/tensor.hpp"

namespace GDN::FinalizeArch92 {

template <typename DT>
class ChunkGatedDeltaRuleBwdFinalizeCube {
    using ArchTag = Catlass::Arch::Ascend960DT;
    using RM = Catlass::layout::RowMajor;
    using CM = Catlass::layout::ColumnMajor;
    using ZN = Catlass::layout::zN;
    using NZ = Catlass::layout::nZ;
    using Resource = Catlass::Arch::Resource<ArchTag>;
    template <typename A, typename B>
    using Copy = Catlass::Gemm::Tile::PackedTileCopyTla<ArchTag, DT, A, DT, B, DT, RM>;
    using TileCopyDau = Copy<RM, CM>;
    using TileCopyStateVFirst = Copy<RM, RM>;
    using TileCopyDw0 = Copy<RM, RM>;
    using TileCopyDvb = Copy<CM, RM>;
    using TileCopyStage9DkbT = Copy<CM, RM>;
    enum class Destination { UB, L1, GM };

public:
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR vNew, GM_ADDR dO, GM_ADDR du, GM_ADDR h, GM_ADDR dh, GM_ADDR a,
        GM_ADDR kbg, GM_ADDR vb, GM_ADDR dA0, GM_ADDR ds0Out,
        GM_ADDR dkbOut, GM_ADDR dkbTOut, GM_ADDR dsIn,
        GM_ADDR doGIn, GM_ADDR vDecayIn, GM_ADDR workspace,
        GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
        const ChunkGatedDeltaRuleBwdFinalizeTilingData *tiling)
    {
        q_ = q;
        k_ = k;
        vNew_ = vNew;
        do_ = dO;
        du_ = du;
        h_ = h;
        dh_ = dh;
        a_ = a;
        kbg_ = kbg;
        vb_ = vb;
        dA_ = dA0;
        dkb_ = dkbOut;
        dkbT_ = dkbTOut;
        ds_ = dsIn;
        doG_ = doGIn;
        vDecay_ = vDecayIn;
        kb_ = workspace;
        cu_ = cuSeqlens;
        indices_ = chunkIndices;
        tiling_ = tiling;
        core_ = AscendC::GetBlockIdx();
        cores_ = AscendC::GetBlockNum();
        stateChunks_ = tiling_->isVariable ? tiling_->totalChunkNum : tiling_->chunkNumForT;
    }

    __aicore__ inline void Process()
    {
        Resource resource;
        resource_ = &resource;
        // Resource drains its own TPipe before the event allocator is used.
        AscendC::TPipe events;
        pipe_ = &events;
        InitEvents();
        for (int64_t task = core_; task < tiling_->taskNum; task += cores_) {
            ChunkInfo chunk;
            GetChunkInfo(task / tiling_->headGroupNum, cu_, indices_, *tiling_, chunk);
            if (!chunk.valid) {
                continue;
            }
            const int64_t group = task % tiling_->headGroupNum;
            const int64_t windows = tiling_->headRatio > HEAD_COUNT ?
                (tiling_->headRatio + HEAD_COUNT - 1) / HEAD_COUNT : 1;
            for (int64_t window = 0; window < windows; ++window) {
                const int64_t hvBase = tiling_->headRatio > HEAD_COUNT ?
                    group * tiling_->headRatio + window * HEAD_COUNT : group * tiling_->taskGroupSize;
                const int64_t count = Min(static_cast<int64_t>(HEAD_COUNT),
                    tiling_->headRatio > HEAD_COUNT ?
                        tiling_->headRatio - window * HEAD_COUNT : tiling_->taskGroupSize);
                // Stage-major loops and matching head order on the single AIV.
                for (uint32_t r = 0; r < count; ++r) {
                    Stage1(chunk, hvBase + r, r);
                }
                for (uint32_t r = 0; r < count; ++r) {
                    Stage3(chunk, hvBase + r, r);
                    NotifyVector();
                }
                for (uint32_t r = 0; r < count; ++r) {
                    Stage5(chunk, hvBase + r, r);
                }
                for (uint32_t r = 0; r < count; ++r) {
                    Stage7(chunk, r);
                    NotifyVector();
                }
                for (uint32_t r = 0; r < count; ++r) {
                    Stage9(chunk, r);
                }
                for (uint32_t r = 0; r < count; ++r) {
                    Stage11(chunk, hvBase + r, r);
                    NotifyVector();
                }
                // dkBase slots overlap adjacent ds slots. Finish ALL S12 MTE3
                // readers before any S13 Fixpipe can write those UB addresses.
                for (uint32_t r = 0; r < count; ++r) {
                    WaitVector();
                }
                for (uint32_t r = 0; r < count; ++r) {
                    Stage13(chunk, hvBase + r, r);
                    NotifyVector();
                }
                // Consume S14 free on the same FIFO as the next window's S0 ready.
                WaitVector();
                ++windowSerial_;
            }
        }
        ReleaseEvents();
    }

private:
    template <AscendC::HardEvent E>
    __aicore__ inline void Allocate(AscendC::TEventID *ids, uint32_t count, bool free)
    {
        for (uint32_t i = 0; i < count; ++i) {
            ids[i] = pipe_->AllocEventID<E>();
            if (free) {
                AscendC::SetFlag<E>(ids[i]);
            }
        }
    }

    template <AscendC::HardEvent E>
    __aicore__ inline void Release(AscendC::TEventID *ids, uint32_t count, bool free)
    {
        for (uint32_t i = 0; i < count; ++i) {
            if (free) {
                AscendC::WaitFlag<E>(ids[i]);
            }
            pipe_->ReleaseEventID<E>(ids[i]);
        }
    }

    __aicore__ inline void InitEvents()
    {
        Allocate<AscendC::HardEvent::MTE1_MTE2>(residentFree_, 2 * HEAD_COUNT, true);
        Allocate<AscendC::HardEvent::MTE2_MTE1>(residentReady_, 2 * HEAD_COUNT, false);
        Allocate<AscendC::HardEvent::FIX_MTE1>(l1ResultReady_, HEAD_COUNT, false);
        Allocate<AscendC::HardEvent::M_MTE1>(aFree_, L0_SLOT_COUNT, true);
        Allocate<AscendC::HardEvent::M_MTE1>(bFree_, L0_SLOT_COUNT, true);
        Allocate<AscendC::HardEvent::MTE1_M>(operandReady_, L0_SLOT_COUNT, false);
        Allocate<AscendC::HardEvent::FIX_M>(cFree_, L0_SLOT_COUNT, true);
        Allocate<AscendC::HardEvent::M_FIX>(resultReady_, L0_SLOT_COUNT, false);
    }

    __aicore__ inline void ReleaseEvents()
    {
        Release<AscendC::HardEvent::MTE1_MTE2>(residentFree_, 2 * HEAD_COUNT, true);
        Release<AscendC::HardEvent::MTE2_MTE1>(residentReady_, 2 * HEAD_COUNT, false);
        Release<AscendC::HardEvent::FIX_MTE1>(l1ResultReady_, HEAD_COUNT, false);
        Release<AscendC::HardEvent::M_MTE1>(aFree_, L0_SLOT_COUNT, true);
        Release<AscendC::HardEvent::M_MTE1>(bFree_, L0_SLOT_COUNT, true);
        Release<AscendC::HardEvent::MTE1_M>(operandReady_, L0_SLOT_COUNT, false);
        Release<AscendC::HardEvent::FIX_M>(cFree_, L0_SLOT_COUNT, true);
        Release<AscendC::HardEvent::M_FIX>(resultReady_, L0_SLOT_COUNT, false);
    }

    __aicore__ inline void BeginInput(uint32_t event)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(residentFree_[event]);
    }

    __aicore__ inline void InputReady(uint32_t event)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(residentReady_[event]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(residentReady_[event]);
    }

    __aicore__ inline void EndInput(uint32_t event)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(residentFree_[event]);
    }

    template <typename Layout>
    __aicore__ inline auto L1View(uint32_t offset, uint32_t head, uint32_t stride,
                                 uint32_t rows, uint32_t cols)
    {
        return tla::MakeTensor(resource_->l1Buf.template GetBufferByByte<DT>(offset + head * stride),
            tla::MakeLayout<DT, Layout>(rows, cols), Catlass::Arch::PositionL1{});
    }

    template <typename Layout, typename TensorDst>
    __aicore__ inline void Load(const TensorDst &dst, GM_ADDR src, int64_t offset,
                               uint32_t rows, uint32_t cols, int64_t leading)
    {
        AscendC::GlobalTensor<DT> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(src) + offset);
        auto tensor = tla::MakeTensor(gm, tla::MakeLayoutFromTag(Layout(rows, cols, leading)),
                                     Catlass::Arch::PositionGM{});
        auto tile = tla::GetTile(tensor, tla::MakeCoord(0, 0), tla::MakeShape(rows, cols));
        Catlass::Gemm::Tile::TileCopyTla<ArchTag, decltype(tile), TensorDst>{}(dst, tile);
    }

    __aicore__ inline auto UbOutput(uint32_t offset, uint32_t head, uint32_t stride, uint32_t cols)
    {
        return tla::MakeTensor(resource_->ubBuf.template GetBufferByByte<DT>(offset + head * stride),
            tla::MakeLayout<DT, RM>(CHUNK_SIZE_64, cols), Catlass::Arch::PositionUB{});
    }

    __aicore__ inline auto GmOutput(GM_ADDR addr, uint32_t head)
    {
        AscendC::GlobalTensor<DT> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(addr) + WorkspaceOffset(head));
        return tla::MakeTensor(gm, tla::MakeLayout<DT, RM>(CHUNK_SIZE_64, K_SIZE_128),
                               Catlass::Arch::PositionGM{});
    }

    template <typename TileCopy, bool INIT = true, typename TensorA, typename TensorB, typename TensorC>
    __aicore__ inline void Mmad(const TensorA &a, const TensorB &b, const TensorC &c,
                                uint32_t slot, uint32_t m, uint32_t n, uint32_t k)
    {
        auto l0a = tla::MakeTensor(
            resource_->l0ABuf.template GetBufferByByte<DT>(slot * L0_A_BYTES),
            tla::MakeLayout<DT, typename TileCopy::LayoutTagL0A>(m, k), Catlass::Arch::PositionL0A{});
        auto l0b = tla::MakeTensor(
            resource_->l0BBuf.template GetBufferByByte<DT>(slot * L0_B_BYTES),
            tla::MakeLayout<DT, typename TileCopy::LayoutTagL0B>(k, n), Catlass::Arch::PositionL0B{});
        auto tileA = tla::GetTile(a, tla::MakeCoord(0, 0), tla::MakeShape(m, k));
        auto tileB = tla::GetTile(b, tla::MakeCoord(0, 0), tla::MakeShape(k, n));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(aFree_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bFree_[slot]);
        typename TileCopy::CopyL1ToL0A{}(l0a, tileA);
        typename TileCopy::CopyL1ToL0B{}(l0b, tileB);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(operandReady_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(operandReady_[slot]);
        if constexpr (INIT) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cFree_[slot]);
        }
        Catlass::Gemm::Tile::TileMmadTla<ArchTag, DT, typename TileCopy::LayoutTagL1A>{}(
            c, l0a, l0b, m, n, k, INIT, 0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(aFree_[slot]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bFree_[slot]);
    }

    template <Destination DEST, typename TensorDst, typename TensorC>
    __aicore__ inline void Emit(const TensorDst &dst, const TensorC &c, uint32_t slot,
                               uint32_t rows, uint32_t cols)
    {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(resultReady_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(resultReady_[slot]);
        // NZ intermediates include the aligned rows read back by MTE1.
        const uint32_t outputRows = DEST == Destination::L1 ? (rows + 15U) / 16U * 16U : rows;
        constexpr uint32_t colsPerBlock = UB_ALIGN_BYTES / sizeof(DT);
        const uint32_t outputCols = DEST == Destination::UB ?
            (cols + colsPerBlock - 1U) / colsPerBlock * colsPerBlock : cols;
        auto out = tla::GetTile(dst, tla::MakeCoord(0, 0), tla::MakeShape(outputRows, outputCols));
        if constexpr (DEST == Destination::UB) {
            Catlass::Gemm::Tile::CopyL0CToUBTla<ArchTag, TensorC, decltype(out)>{}(out, c, false, 0);
        } else if constexpr (DEST == Destination::L1) {
            Catlass::Gemm::Tile::CopyL0CToL1Tla<ArchTag, TensorC, decltype(out)>{}(out, c, 0);
        } else {
            Catlass::Gemm::Tile::CopyL0CToGmTla<ArchTag, TensorC, decltype(out)>{}(out, c, 0);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cFree_[slot]);
    }

    template <typename TileCopy, Destination DEST, typename TensorA, typename TensorB, typename TensorDst>
    __aicore__ inline void Gemm(const TensorA &a, const TensorB &b, const TensorDst &dst,
                               uint32_t rows, uint32_t cols, uint32_t k)
    {
        const uint32_t m = rows == 1 ? 16 : rows;
        const uint32_t slot = l0Slot_;
        l0Slot_ ^= 1U;
        auto c = tla::MakeTensor(
            resource_->l0CBuf.template GetBufferByByte<float>(slot * L0_C_BYTES),
            tla::MakeLayoutL0C(m, cols), Catlass::Arch::PositionL0C{});
        Mmad<TileCopy>(a, b, c, slot, m, cols, k);
        Emit<DEST>(dst, c, slot, rows, cols);
    }

    __aicore__ inline int64_t WorkspaceOffset(uint32_t r) const
    {
        return GetWorkspaceHeadOffset(core_, windowSerial_, r);
    }

    __aicore__ inline int64_t TokenOffset(const ChunkInfo &c, int64_t hv, uint32_t width) const
    {
        return ((c.bIdx * tiling_->HV + hv) * tiling_->T + c.tokenStart) * width;
    }

    __aicore__ inline int64_t QkOffset(const ChunkInfo &c, int64_t hk) const
    {
        return tiling_->layout == FinalizeLayout::BSND ?
            ((c.bIdx * tiling_->T + c.tokenStart) * tiling_->HK + hk) * K_SIZE_128 :
            ((c.bIdx * tiling_->HK + hk) * tiling_->T + c.tokenStart) * K_SIZE_128;
    }

    __aicore__ inline int64_t StateOffset(const ChunkInfo &c, int64_t hv) const
    {
        return ((c.bIdx * stateChunks_ + c.stateChunkIdx) * tiling_->HV + hv) * STATE_ELEMS;
    }

    __aicore__ inline void Stage1(const ChunkInfo &c, int64_t hv, uint32_t r)
    {
        auto du = L1View<ZN>(L1::DU, r, VECTOR_BYTES, CHUNK_SIZE_64, V_SIZE_128);
        auto vb = L1View<NZ>(L1::VB, r, VECTOR_BYTES, V_SIZE_128, CHUNK_SIZE_64);
        BeginInput(r);
        Load<RM>(du, du_, TokenOffset(c, hv, V_SIZE_128), c.chunkLen, V_SIZE_128, V_SIZE_128);
        if (tiling_->stateVFirst) {
            auto h = L1View<ZN>(L1::H, r, STATE_BYTES, V_SIZE_128, K_SIZE_128);
            Load<RM>(h, h_, StateOffset(c, hv), V_SIZE_128, K_SIZE_128, K_SIZE_128);
        } else {
            auto h = L1View<NZ>(L1::H, r, STATE_BYTES, V_SIZE_128, K_SIZE_128);
            Load<CM>(h, h_, StateOffset(c, hv), V_SIZE_128, K_SIZE_128, V_SIZE_128);
        }
        WaitVector();
        Load<CM>(vb, vb_, WorkspaceOffset(r), V_SIZE_128, c.chunkLen, V_SIZE_128);
        InputReady(r);
        Gemm<TileCopyDau, Destination::UB>(
            du, vb, UbOutput(UB::DAU, r, MATRIX_BYTES, CHUNK_SIZE_64), c.chunkLen, c.chunkLen, V_SIZE_128);
        NotifyVector();
        auto dw0 = L1View<ZN>(L1::DW0, r, VECTOR_BYTES, CHUNK_SIZE_64, K_SIZE_128);
        if (tiling_->stateVFirst) {
            auto h = L1View<ZN>(L1::H, r, STATE_BYTES, V_SIZE_128, K_SIZE_128);
            Gemm<TileCopyStateVFirst, Destination::L1>(du, h, dw0, c.chunkLen, K_SIZE_128, V_SIZE_128);
        } else {
            auto h = L1View<NZ>(L1::H, r, STATE_BYTES, V_SIZE_128, K_SIZE_128);
            Gemm<TileCopyDau, Destination::L1>(du, h, dw0, c.chunkLen, K_SIZE_128, V_SIZE_128);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(l1ResultReady_[r]);
        EndInput(r);
    }

    __aicore__ inline void Stage3(const ChunkInfo &c, int64_t hv, uint32_t r)
    {
        auto a = L1View<ZN>(L1::A, r, MATRIX_BYTES, CHUNK_SIZE_64, CHUNK_SIZE_64);
        auto kbg = L1View<NZ>(L1::KBG, r, VECTOR_BYTES, K_SIZE_128, CHUNK_SIZE_64);
        auto dw0 = L1View<ZN>(L1::DW0, r, VECTOR_BYTES, CHUNK_SIZE_64, K_SIZE_128);
        BeginInput(r);
        Load<RM>(a, a_, TokenOffset(c, hv, CHUNK_SIZE_64), c.chunkLen, c.chunkLen, CHUNK_SIZE_64);
        Load<CM>(kbg, kbg_, WorkspaceOffset(r), K_SIZE_128, c.chunkLen, K_SIZE_128);
        InputReady(r);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(l1ResultReady_[r]);
        Gemm<TileCopyDau, Destination::UB>(dw0, kbg,
            UbOutput(UB::KBG, r, VECTOR_BYTES, CHUNK_SIZE_64), c.chunkLen, c.chunkLen, K_SIZE_128);
        auto at = L1View<NZ>(L1::A, r, MATRIX_BYTES, CHUNK_SIZE_64, CHUNK_SIZE_64);
        auto du = L1View<ZN>(L1::DU, r, VECTOR_BYTES, CHUNK_SIZE_64, V_SIZE_128);
        Gemm<TileCopyDvb, Destination::UB>(at, du,
            UbOutput(UB::VB, r, VECTOR_BYTES, V_SIZE_128), c.chunkLen, V_SIZE_128, c.chunkLen);
        EndInput(r);
    }

    __aicore__ inline void Stage5(const ChunkInfo &c, int64_t hv, uint32_t r)
    {
        auto da = L1View<ZN>(L1::DA, r, MATRIX_BYTES, CHUNK_SIZE_64, CHUNK_SIZE_64);
        auto k = L1View<ZN>(L1::DU, r, VECTOR_BYTES, CHUNK_SIZE_64, K_SIZE_128);
        BeginInput(r);
        const int64_t leading = tiling_->layout == FinalizeLayout::BSND ? tiling_->HK * K_SIZE_128 : K_SIZE_128;
        Load<RM>(k, k_, QkOffset(c, hv / tiling_->headRatio), c.chunkLen, K_SIZE_128, leading);
        WaitVector();
        Load<RM>(da, dA_, WorkspaceOffset(r), c.chunkLen, c.chunkLen, CHUNK_SIZE_64);
        InputReady(r);
        auto at = L1View<NZ>(L1::A, r, MATRIX_BYTES, CHUNK_SIZE_64, CHUNK_SIZE_64);
        Gemm<TileCopyDau, Destination::L1>(da, at, da, c.chunkLen, c.chunkLen, c.chunkLen);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(l1ResultReady_[r]);
        auto kt = L1View<NZ>(L1::DU, r, VECTOR_BYTES, K_SIZE_128, CHUNK_SIZE_64);
        Gemm<TileCopyDau, Destination::UB>(k, kt,
            UbOutput(UB::KBG, r, MATRIX_BYTES, CHUNK_SIZE_64), c.chunkLen, c.chunkLen, K_SIZE_128);
        EndInput(r);
    }

    __aicore__ inline void Stage7(const ChunkInfo &c, uint32_t r)
    {
        auto at = L1View<NZ>(L1::A, r, MATRIX_BYTES, CHUNK_SIZE_64, CHUNK_SIZE_64);
        auto da1 = L1View<ZN>(L1::DA, r, MATRIX_BYTES, CHUNK_SIZE_64, CHUNK_SIZE_64);
        auto dw0 = L1View<ZN>(L1::DW0, r, VECTOR_BYTES, CHUNK_SIZE_64, K_SIZE_128);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(l1ResultReady_[r]);
        Gemm<TileCopyDvb, Destination::UB>(at, da1,
            UbOutput(UB::DA2, r, MATRIX_BYTES, CHUNK_SIZE_64), c.chunkLen, c.chunkLen, c.chunkLen);
        Gemm<TileCopyDvb, Destination::UB>(at, dw0,
            UbOutput(UB::DKBG0, r, VECTOR_BYTES, K_SIZE_128), c.chunkLen, K_SIZE_128, c.chunkLen);
    }

    __aicore__ inline void Stage9(const ChunkInfo &c, uint32_t r)
    {
        auto da = L1View<ZN>(L1::DA, r, MATRIX_BYTES, CHUNK_SIZE_64, CHUNK_SIZE_64);
        auto kb = L1View<ZN>(L1::VB, r, VECTOR_BYTES, CHUNK_SIZE_64, K_SIZE_128);
        BeginInput(r);
        WaitVector();
        Load<RM>(da, dA_, WorkspaceOffset(r), c.chunkLen, c.chunkLen, CHUNK_SIZE_64);
        Load<RM>(kb, kb_, WorkspaceOffset(r), c.chunkLen, K_SIZE_128, K_SIZE_128);
        InputReady(r);
        auto k = L1View<ZN>(L1::DU, r, VECTOR_BYTES, CHUNK_SIZE_64, K_SIZE_128);
        Gemm<TileCopyDw0, Destination::GM>(da, k, GmOutput(dkb_, r), c.chunkLen, K_SIZE_128, c.chunkLen);
        auto dat = L1View<NZ>(L1::DA, r, MATRIX_BYTES, CHUNK_SIZE_64, CHUNK_SIZE_64);
        Gemm<TileCopyStage9DkbT, Destination::GM>(dat, kb, GmOutput(dkbT_, r), c.chunkLen, K_SIZE_128, c.chunkLen);
        EndInput(r);
    }

    __aicore__ inline void Stage11(const ChunkInfo &c, int64_t hv, uint32_t r)
    {
        auto dO = L1View<ZN>(L1::A, r, VECTOR_BYTES, CHUNK_SIZE_64, V_SIZE_128);
        auto vn = L1View<NZ>(L1::KBG, r, VECTOR_BYTES, V_SIZE_128, CHUNK_SIZE_64);
        BeginInput(r);
        Load<RM>(dO, do_, TokenOffset(c, hv, V_SIZE_128), c.chunkLen, V_SIZE_128, V_SIZE_128);
        Load<CM>(vn, vNew_, TokenOffset(c, hv, V_SIZE_128), V_SIZE_128, c.chunkLen, V_SIZE_128);
        InputReady(r);
        Gemm<TileCopyDau, Destination::UB>(dO, vn,
            UbOutput(UB::DS, r, MATRIX_BYTES, CHUNK_SIZE_64), c.chunkLen, c.chunkLen, V_SIZE_128);
        // Keep this resident credit held until the last S13 MTE1 read. The next
        // window cannot overwrite h/k or any of their stage aliases early.
    }

    __aicore__ inline void Stage13(const ChunkInfo &c, int64_t hv, uint32_t r)
    {
        auto q = L1View<ZN>(L1::A, r, VECTOR_BYTES, CHUNK_SIZE_64, K_SIZE_128);
        auto ds = L1View<ZN>(L1::DA, r, MATRIX_BYTES, CHUNK_SIZE_64, CHUNK_SIZE_64);
        auto dog = L1View<ZN>(L1::KBG, r, VECTOR_BYTES, CHUNK_SIZE_64, V_SIZE_128);
        auto vd = L1View<ZN>(L1::VB, r, VECTOR_BYTES, CHUNK_SIZE_64, V_SIZE_128);
        BeginInput(HEAD_COUNT + r);
        const int64_t leading = tiling_->layout == FinalizeLayout::BSND ? tiling_->HK * K_SIZE_128 : K_SIZE_128;
        Load<RM>(q, q_, QkOffset(c, hv / tiling_->headRatio), c.chunkLen, K_SIZE_128, leading);
        Load<RM>(ds, ds_, WorkspaceOffset(r), c.chunkLen, c.chunkLen, CHUNK_SIZE_64);
        Load<RM>(dog, doG_, WorkspaceOffset(r), c.chunkLen, V_SIZE_128, V_SIZE_128);
        Load<RM>(vd, vDecay_, WorkspaceOffset(r), c.chunkLen, V_SIZE_128, V_SIZE_128);
        if (tiling_->stateVFirst) {
            auto dh = L1View<ZN>(L1::DH, r, STATE_BYTES, V_SIZE_128, K_SIZE_128);
            Load<RM>(dh, dh_, StateOffset(c, hv), V_SIZE_128, K_SIZE_128, K_SIZE_128);
        } else {
            auto dh = L1View<NZ>(L1::DH, r, STATE_BYTES, V_SIZE_128, K_SIZE_128);
            Load<CM>(dh, dh_, StateOffset(c, hv), V_SIZE_128, K_SIZE_128, V_SIZE_128);
        }
        InputReady(HEAD_COUNT + r);
        if (tiling_->stateVFirst) {
            auto h = L1View<ZN>(L1::H, r, STATE_BYTES, V_SIZE_128, K_SIZE_128);
            Dq<TileCopyStateVFirst>(c, r, dog, h, ds);
        } else {
            auto h = L1View<NZ>(L1::H, r, STATE_BYTES, V_SIZE_128, K_SIZE_128);
            Dq<TileCopyDau>(c, r, dog, h, ds);
        }
        auto dst = L1View<NZ>(L1::DA, r, MATRIX_BYTES, CHUNK_SIZE_64, CHUNK_SIZE_64);
        Gemm<TileCopyDvb, Destination::UB>(dst, q,
            UbOutput(UB::DK_INTRA, r, VECTOR_BYTES, K_SIZE_128), c.chunkLen, K_SIZE_128, c.chunkLen);
        if (tiling_->stateVFirst) {
            auto dh = L1View<ZN>(L1::DH, r, STATE_BYTES, V_SIZE_128, K_SIZE_128);
            Gemm<TileCopyStateVFirst, Destination::UB>(vd, dh,
                UbOutput(UB::DK_BASE, r, VECTOR_BYTES, K_SIZE_128), c.chunkLen, K_SIZE_128, V_SIZE_128);
        } else {
            auto dh = L1View<NZ>(L1::DH, r, STATE_BYTES, V_SIZE_128, K_SIZE_128);
            Gemm<TileCopyDau, Destination::UB>(vd, dh,
                UbOutput(UB::DK_BASE, r, VECTOR_BYTES, K_SIZE_128), c.chunkLen, K_SIZE_128, V_SIZE_128);
        }
        EndInput(HEAD_COUNT + r);
        EndInput(r);
    }

    template <typename StateCopy, typename TensorDoG, typename TensorH, typename TensorDs>
    __aicore__ inline void Dq(const ChunkInfo &c, uint32_t r, const TensorDoG &dog,
                             const TensorH &h, const TensorDs &ds)
    {
        auto k = L1View<ZN>(L1::DU, r, VECTOR_BYTES, CHUNK_SIZE_64, K_SIZE_128);
        auto dq = UbOutput(UB::DQ_HV, r, VECTOR_BYTES, K_SIZE_128);
        const uint32_t m = c.chunkLen == 1 ? 16 : c.chunkLen;
        const uint32_t slot = l0Slot_;
        l0Slot_ ^= 1U;
        auto l0c = tla::MakeTensor(
            resource_->l0CBuf.template GetBufferByByte<float>(slot * L0_C_BYTES),
            tla::MakeLayoutL0C(m, K_SIZE_128), Catlass::Arch::PositionL0C{});
        Mmad<StateCopy>(dog, h, l0c, slot, m, K_SIZE_128, V_SIZE_128);
        // Reload L0A/B after the first MMAD and keep L0C through both terms.
        Mmad<TileCopyDw0, false>(ds, k, l0c, slot, m, K_SIZE_128, c.chunkLen);
        Emit<Destination::UB>(dq, l0c, slot, c.chunkLen, K_SIZE_128);
    }

    // Match the A5 Cube slot strides while keeping three heads resident in L1 and UB.
    static constexpr uint32_t L0_SLOT_COUNT = 2;
    static constexpr uint32_t L0_A_BYTES = 32 * 1024;
    static constexpr uint32_t L0_B_BYTES = STATE_BYTES;
    static constexpr uint32_t L0_C_BYTES = 128 * 1024;
    static_assert(L0_SLOT_COUNT * L0_A_BYTES <= ArchTag::L0A_SIZE);
    static_assert(L0_SLOT_COUNT * L0_B_BYTES <= ArchTag::L0B_SIZE);
    static_assert(L0_SLOT_COUNT * L0_C_BYTES <= ArchTag::L0C_SIZE);
    static_assert(UB_TOTAL_BYTES <= ArchTag::UB_SIZE);
    static_assert(L1_TOTAL_BYTES <= ArchTag::L1_SIZE);
    Resource *resource_ = nullptr;
    AscendC::TPipe *pipe_ = nullptr;
    AscendC::TEventID residentFree_[2 * HEAD_COUNT];
    AscendC::TEventID residentReady_[2 * HEAD_COUNT];
    AscendC::TEventID l1ResultReady_[HEAD_COUNT];
    AscendC::TEventID aFree_[L0_SLOT_COUNT], bFree_[L0_SLOT_COUNT];
    AscendC::TEventID cFree_[L0_SLOT_COUNT], operandReady_[L0_SLOT_COUNT], resultReady_[L0_SLOT_COUNT];
    uint32_t l0Slot_ = 0;
    int64_t core_ = 0, cores_ = 1, stateChunks_ = 0, windowSerial_ = 0;
    GM_ADDR q_, k_, vNew_, do_, du_, h_, dh_, a_;
    GM_ADDR kbg_, vb_, dA_, dkb_, dkbT_, ds_, doG_, vDecay_, kb_, cu_, indices_;
    const ChunkGatedDeltaRuleBwdFinalizeTilingData *tiling_ = nullptr;
};

} // namespace GDN::FinalizeArch92

#endif
