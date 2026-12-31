#pragma once

#include "catlass/gemm/tile/tile_copy.hpp"
#include "kernel_utils/block/block_mmad_pingpong_tla_multi.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Gdn2 {
template <uint32_t D>
__simd_vf__ inline void Sigmoid950(__ubuf__ float *dst, __ubuf__ float *src)
{
    namespace Reg = AscendC::MicroAPI;
    constexpr uint16_t lanes = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    static_assert(D % lanes == 0);
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> x, numerator, denominator;
    for (uint16_t i = 0; i < D / lanes; ++i) {
        Reg::LoadAlign(x, src + i * lanes);
        Reg::Abs(denominator, x, mask);
        Reg::Muls(denominator, denominator, -1.0f, mask);
        Reg::Exp(denominator, denominator, mask);
        Reg::Adds(denominator, denominator, 1.0f, mask);
        Reg::Mins(numerator, x, 0.0f, mask);
        Reg::Exp(numerator, numerator, mask);
        Reg::Div(numerator, numerator, denominator, mask);
        Reg::StoreAlign(dst + i * lanes, numerator, mask);
    }
}

template <class LA, class LB>
CATLASS_DEVICE void Gemm950(Catlass::Arch::Resource<Catlass::Arch::Ascend950> &resource,
                            AscendC::GlobalTensor<float> a, AscendC::GlobalTensor<float> b,
                            AscendC::GlobalTensor<float> c, uint32_t m, uint32_t n, uint32_t k,
                            uint32_t lda, uint32_t ldb, uint32_t ldc)
{
    using Target = Catlass::Arch::Ascend950;
    using Row = Catlass::layout::RowMajor;
    using Policy = Catlass::Gemm::MmadPingpongTlaMulti<Target, true, false>;
    using L1 = tla::Shape<tla::Int<64>, tla::Int<64>, tla::Int<64>>;
    using L0 = tla::Shape<tla::Int<64>, tla::Int<64>, tla::Int<32>>;
    using Copy = Catlass::Gemm::Tile::PackedTileCopyTla<Target, float, LA, float, LB, float, Row>;
    using Matmul = Catlass::Gemm::Block::BlockMmadTla<Policy, L1, L0, float, float, float, void, Copy>;
    Matmul mm(resource);
    mm.preSetFlags();
    auto ta = tla::MakeTensor(a, tla::MakeLayoutFromTag(LA(m, k, lda)), Catlass::Arch::PositionGM{});
    auto tb = tla::MakeTensor(b, tla::MakeLayoutFromTag(LB(k, n, ldb)), Catlass::Arch::PositionGM{});
    auto tc = tla::MakeTensor(c, tla::MakeLayoutFromTag(Row(m, n, ldc)), Catlass::Arch::PositionGM{});
    for (uint32_t i = 0; i < m; i += 64) {
        for (uint32_t j = 0; j < n; j += 64) {
            auto tileA = GetTile(ta, tla::MakeCoord(i, 0), tla::MakeShape(64, k));
            auto tileB = GetTile(tb, tla::MakeCoord(0, j), tla::MakeShape(k, 64));
            auto tileC = GetTile(tc, tla::MakeCoord(i, j), tla::MakeShape(64, 64));
            mm(tileA, tileB, tileC, Catlass::GemmCoord(64, 64, k));
        }
    }
    mm.finalWaitFlags();
}
} // namespace Gdn2
