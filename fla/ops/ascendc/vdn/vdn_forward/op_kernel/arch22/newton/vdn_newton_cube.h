// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_NEWTON_CUBE_H
#define VDN_NEWTON_CUBE_H

#include "../vdn_forward_struct.h"
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace VDN {

namespace Newton {
using namespace Catlass;

using MatrixType = Gemm::GemmType<float, layout::RowMajor>;
using Copies = Gemm::Tile::TileCopy<Arch::AtlasA2, MatrixType, MatrixType, MatrixType>;
using L1Layout = typename Copies::CopyL1ToL0A::LayoutSrc;
using L0ALayout = typename Copies::CopyL1ToL0A::LayoutDst;
using L0BLayout = typename Copies::CopyL1ToL0B::LayoutDst;
static_assert(std::is_same_v<L1Layout, typename Copies::CopyL1ToL0B::LayoutSrc>,
              "Resident X needs identical L1 source layout for both operand positions");

class ResidentGemmK32Pipeline {
private:
    static constexpr uint32_t K_TILE = 32;
    static constexpr uint32_t BANK_BYTES = D * K_TILE * sizeof(float);

public:
    CATLASS_DEVICE explicit ResidentGemmK32Pipeline(Arch::Resource<Arch::AtlasA2> &resource)
        : l0a_(resource.l0ABuf.template GetBufferByByte<float>(0)),
          l0b_(resource.l0BBuf.template GetBufferByByte<float>(0)),
          l0c_(resource.l0CBuf.template GetBufferByByte<float>(0))
    {
        static_assert(4 * BANK_BYTES <= Arch::AtlasA2::L0A_SIZE);
        static_assert(4 * BANK_BYTES <= Arch::AtlasA2::L0B_SIZE);
        static_assert(2 * MATRIX_BYTES <= Arch::AtlasA2::L0C_SIZE);
        AscendC::SetHF32Mode(false);
    }

    CATLASS_DEVICE void Prefetch(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src)
    {
        // Previous L1 readers are drained before any bank is overwritten.
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        copyGm_(dst, src, L1Layout::template MakeLayout<float>(D, D), layout::RowMajor{D, D});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
    }

    CATLASS_DEVICE void WaitPrefetch()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
    }

    CATLASS_DEVICE void Load(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src)
    {
        Prefetch(dst, src);
        WaitPrefetch();
    }

    CATLASS_DEVICE void Multiply(AscendC::LocalTensor<float> a, AscendC::LocalTensor<float> b,
                                 AscendC::GlobalTensor<float> output)
    {
        const auto l1Layout = L1Layout::template MakeLayout<float>(D, D);
        const auto aLayout = L0ALayout::template MakeLayout<float>(D, K_TILE);
        const auto bLayout = L0BLayout::template MakeLayout<float>(K_TILE, D);
        const auto cLayout = layout::zN::MakeLayoutInL0C(MakeCoord(D, D));
        // Publish the previous accumulator after all optional duplicate stores.
        if (issued_ != 0) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>((issued_ - 1) & 1);
        }
        const int accBank = issued_ & 1;
        auto accumulator = l0c_[accBank * ELEMENTS];
// Four independent K panels. Only wait when reusing the same L0 slot.
// Keep the FP32 MMAD chain in increasing K order in one accumulator.
#pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            const uint32_t k = slot * K_TILE;
            auto panelA = l0a_[slot * D * K_TILE];
            auto panelB = l0b_[slot * D * K_TILE];
            if (issued_ != 0) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
            }
            copyA_(panelA, a[l1Layout.GetOffset(MatrixCoord{0, k})], aLayout, l1Layout);
            copyB_(panelB, b[l1Layout.GetOffset(MatrixCoord{k, 0})], bLayout, l1Layout);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(slot);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(slot);
            if (slot == 0 && issued_ >= 2) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(accBank);
            }
            mad_(accumulator, panelA, panelB, D, D, K_TILE, slot == 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID4);
        copyOut_(output, accumulator, layout::RowMajor{D, D}, cLayout);
        ++issued_;
    }

    CATLASS_DEVICE ~ResidentGemmK32Pipeline()
    {
        if (issued_ == 0) {
            return;
        }
#pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
        }
        if (issued_ >= 2) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>((issued_ - 2) & 1);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE void PrefetchPair(AscendC::LocalTensor<float> a, AscendC::LocalTensor<float> b,
                                     AscendC::GlobalTensor<float> srcA, AscendC::GlobalTensor<float> srcB)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        const auto layoutL1 = L1Layout::template MakeLayout<float>(D, D);
        copyGm_(a, srcA, layoutL1, layout::RowMajor{D, D});
        copyGm_(b, srcB, layoutL1, layout::RowMajor{D, D});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
    }

    CATLASS_DEVICE void WaitPair()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
    }

    // The injection is the initial value for both directional scans.
    CATLASS_DEVICE void StoreAgain(AscendC::GlobalTensor<float> output)
    {
        copyOut_(output, l0c_[((issued_ - 1) & 1) * ELEMENTS], layout::RowMajor{D, D},
                 layout::zN::MakeLayoutInL0C(MakeCoord(D, D)));
    }

    // FIX has written this matrix and its previous L1 readers have retired.
    CATLASS_DEVICE void ReloadState(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src, int lane)
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(lane);
        copyGm_(dst, src, L1Layout::template MakeLayout<float>(D, D), layout::RowMajor{D, D});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(lane);
    }

    CATLASS_DEVICE void DrainStore()
    {
        // FIX -> MTE2 covers Xnext GM feedback, including the GM load itself.
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID4);
    }

private:
    AscendC::LocalTensor<float> l0a_, l0b_, l0c_;
    uint32_t issued_ = 0;
    typename Copies::CopyGmToL1A copyGm_;
    typename Copies::CopyL1ToL0A copyA_;
    typename Copies::CopyL1ToL0B copyB_;
    typename Copies::CopyL0CToGm copyOut_;
    Gemm::Tile::TileMmad<Arch::AtlasA2, MatrixType, MatrixType, void> mad_;
};

#if defined(__DAV_CUBE__)
// The correction operates on at most one 128 x 128 matrix per AIC.
__aicore__ inline void CorrectionProduct(GM_ADDR a, GM_ADDR b, GM_ADDR out, int count)
{
    using namespace AscendC;
    const int job = GetBlockIdx();
    if (job >= count) {
        return;
    }
    Arch::Resource<Arch::AtlasA2> resource;
    ResidentGemmK32Pipeline mm(resource);
    auto left = resource.l1Buf.template GetBufferByByte<float>(0);
    auto right = resource.l1Buf.template GetBufferByByte<float>(MATRIX_BYTES);
    GlobalTensor<float> ga, gb, gc;
    ga.SetGlobalBuffer((__gm__ float *)a);
    gb.SetGlobalBuffer((__gm__ float *)b);
    gc.SetGlobalBuffer((__gm__ float *)out);
    const int offset = job * ELEMENTS;
    mm.PrefetchPair(left, right, ga[offset], gb[offset]);
    mm.WaitPair();
    mm.Multiply(left, right, gc[offset]);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void StoreInjections(const ForwardContext &ctx)
{
    using namespace AscendC;
    constexpr int E = ELEMENTS;
    const int frames = ctx.frames, heads = ctx.heads;
    auto prefix = ctx.buffers[Prefix], suffix = ctx.buffers[Suffix];
    auto bgram = ctx.buffers[B32], inv = ctx.buffers[Inv];
    Catlass::Arch::Resource<Catlass::Arch::AtlasA2> resource;
    ResidentGemmK32Pipeline mm(resource);
    auto aa = resource.l1Buf.template GetBufferByByte<float>(0);
    auto bb = resource.l1Buf.template GetBufferByByte<float>(MATRIX_BYTES);
    AscendC::GlobalTensor<float> A, B, forward, reverse;
    A.SetGlobalBuffer((__gm__ float *)bgram);
    B.SetGlobalBuffer((__gm__ float *)inv);
    forward.SetGlobalBuffer((__gm__ float *)prefix + int64_t(heads) * E);
    reverse.SetGlobalBuffer((__gm__ float *)suffix);
    const int owner = GetBlockIdx(), workers = GetBlockNum(), total = frames * heads;
    const int64_t first = int64_t(owner) * E;
    if (owner < total) {
        mm.PrefetchPair(aa, bb, A[first], B[first]);
    }
    int bank = 0;
    for (int j = owner; j < total; j += workers) {
        const int64_t off = int64_t(j) * E;
        mm.WaitPair();
        if (j + workers < total) {
            const int64_t next = int64_t(j + workers) * E;
            mm.PrefetchPair(aa[(1 - bank) * 2 * E], bb[(1 - bank) * 2 * E], A[next], B[next]);
        }
        mm.Multiply(aa[bank * 2 * E], bb[bank * 2 * E], forward[off]);
        mm.StoreAgain(reverse[off]);
        bank = 1 - bank;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
} // namespace Newton

} // namespace VDN

#endif // VDN_NEWTON_CUBE_H
