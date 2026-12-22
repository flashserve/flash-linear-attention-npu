// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_SCAN_CUBE_H
#define VDN_SCAN_CUBE_H

#if defined(__DAV_C220_CUBE__)
#define MEMORY_BASE
#include <pto/pto-inst.hpp>
#undef MEMORY_BASE
#endif
#include "../vdn_forward_struct.h"
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace VDN {

#if defined(__DAV_C220_CUBE__)
namespace ScanOps {
template <uint32_t HeadDim>
__aicore__ inline void Scan(__gm__ float *transition, __gm__ float *prefix, __gm__ float *suffix,
                            const ScanTiling &tiling)
{
    using namespace pto;
    using Matrix = pto::GlobalTensor<float, pto::Shape<1, 1, 1, HeadDim, HeadDim>,
                                     pto::Stride<HeadDim * HeadDim, HeadDim * HeadDim, HeadDim * HeadDim, HeadDim, 1>,
                                     pto::Layout::ND>;
    using L1Matrix =
        pto::Tile<TileType::Mat, float, HeadDim, HeadDim, BLayout::ColMajor, HeadDim, HeadDim, SLayout::RowMajor>;
    AscendC::SetHF32Mode(false);
    L1Matrix state, matrix;
    TileLeft<float, HeadDim, HeadDim> lhs;
    TileRight<float, HeadDim, HeadDim> rhs;
    TileAcc<float, HeadDim, HeadDim> product;
    TASSIGN(state, 0);
    TASSIGN(matrix, HeadDim * HeadDim * sizeof(float));
    TASSIGN(lhs, 0);
    TASSIGN(rhs, 0);
    TASSIGN(product, 0);

    const int64_t stride = int64_t(tiling.heads) * HeadDim * HeadDim;
    // A bank slice has one writer. Its original contents are the injection
    // for this frame, so FIXPIPE can accumulate without another GM round-trip.
    for (int32_t job = AscendC::GetBlockIdx(); job < 2 * tiling.heads; job += AscendC::GetBlockNum()) {
        const bool reverse = job >= tiling.heads;
        const int64_t offset = int64_t(job % tiling.heads) * HeadDim * HeadDim;
        auto *bank = reverse ? suffix : prefix;
        for (int32_t i = 0; i < tiling.frames; ++i) {
            const int32_t frame = reverse ? tiling.frames - 1 - i : i;
            Matrix src(bank + (frame + int32_t(reverse)) * stride + offset);
            Matrix mat(transition + frame * stride + offset);
            Matrix dst(bank + (frame + 1 - int32_t(reverse)) * stride + offset);
            TLOAD(matrix, mat);
            TLOAD(state, src);
            pipe_barrier(PIPE_ALL);
            TMOV(lhs, state);
            TMOV(rhs, matrix);
            pipe_barrier(PIPE_ALL);
            TMATMUL(product, lhs, rhs);
            pipe_barrier(PIPE_ALL);
            AscendC::SetAtomicAdd<float>();
            TSTORE(dst, product);
            pipe_barrier(PIPE_ALL);
            AscendC::SetAtomicNone();
            pipe_barrier(PIPE_ALL);
        }
    }
}
} // namespace ScanOps
#endif

namespace Readout {
using namespace AscendC;

using namespace Catlass;
CATLASS_DEVICE void Project(GM_ADDR q, GM_ADDR state, GM_ADDR out, int matrices, int tokens)
{
    constexpr uint32_t D = 128;
    using A = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using B = Gemm::GemmType<bfloat16_t, layout::ColumnMajor>;
    using C = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Copy = Gemm::Tile::TileCopy<Arch::AtlasA2, A, B, C>;
    using Am = typename Copy::CopyL1ToL0A::LayoutSrc;
    using Bm = typename Copy::CopyL1ToL0B::LayoutSrc;
    using Al = typename Copy::CopyL1ToL0A::LayoutDst;
    using Bl = typename Copy::CopyL1ToL0B::LayoutDst;
    Arch::Resource<Arch::AtlasA2> resource;
    auto a = resource.l1Buf.template GetBufferByByte<bfloat16_t>(0);
    auto b = resource.l1Buf.template GetBufferByByte<bfloat16_t>(D * D * sizeof(bfloat16_t));
    auto left = resource.l0ABuf.template GetBufferByByte<bfloat16_t>(0);
    auto right = resource.l0BBuf.template GetBufferByByte<bfloat16_t>(0);
    auto acc = resource.l0CBuf.template GetBufferByByte<float>(0);
    typename Copy::CopyGmToL1A inA;
    typename Copy::CopyGmToL1B inB;
    typename Copy::CopyL1ToL0A loadA;
    typename Copy::CopyL1ToL0B loadB;
    typename Copy::CopyL0CToGm save;
    Gemm::Tile::TileMmad<Arch::AtlasA2, A, B, void> mm;
    AscendC::GlobalTensor<bfloat16_t> Q, S, Y;
    Q.SetGlobalBuffer((__gm__ bfloat16_t *)q);
    S.SetGlobalBuffer((__gm__ bfloat16_t *)state);
    Y.SetGlobalBuffer((__gm__ bfloat16_t *)out);
    AscendC::SetHF32Mode(false);
    const auto lb = Bm::template MakeLayout<bfloat16_t>(D, D);
    for (int job = AscendC::GetBlockIdx(); job < matrices; job += AscendC::GetBlockNum()) {
        inB(b, S[int64_t(job) * D * D], lb, layout::ColumnMajor{D, D});
        AscendC::PipeBarrier<PIPE_ALL>();
        loadB(right, b, Bl::template MakeLayout<bfloat16_t>(D, D), lb);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int start = 0; start < tokens; start += D) {
            const uint32_t m = tokens - start < D ? tokens - start : D;
            const auto la = Am::template MakeLayout<bfloat16_t>(m, D);
            const auto lc = layout::zN::MakeLayoutInL0C(MakeCoord(m, D));
            const auto offset = (int64_t(job) * tokens + start) * D;
            inA(a, Q[offset], la, layout::RowMajor{m, D});
            AscendC::PipeBarrier<PIPE_ALL>();
            loadA(left, a, Al::template MakeLayout<bfloat16_t>(m, D), la);
            AscendC::PipeBarrier<PIPE_ALL>();
            // A2 selects GEMV for m=1; the L0A input has normal fractal layout.
            mm(acc, left, right, m == 1 ? 16 : m, D, D, true, 0);
            AscendC::PipeBarrier<PIPE_ALL>();
            save(Y[offset], acc, layout::RowMajor{m, D}, lc);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}
} // namespace Readout

} // namespace VDN

#endif // VDN_SCAN_CUBE_H
