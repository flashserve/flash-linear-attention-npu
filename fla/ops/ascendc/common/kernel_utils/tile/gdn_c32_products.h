/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#pragma once
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace GdnC32Math {
using namespace AscendC;
using GM = GlobalTensor<float>;
constexpr int BT = 32;
constexpr int N = BT * BT;
using Tag = Catlass::Arch::AtlasA2;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
// All products have shape 32 x 32. Transposition is encoded in the input
// layout so the K panel can be reused without a vector transpose.
class Products {
    TBuf<TPosition::A1> a1, b1;
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> c;

protected:
    template<class LA = Row, class LB = Row>
    __aicore__ inline void Dot(GM x, GM y, GM z)
    {
        using TC = Catlass::Gemm::Tile::PackedTileCopyTla<Tag, float, LA, float, LB, float, Row>;
        auto ag = tla::MakeTensor(x, tla::MakeLayoutFromTag(LA(BT, BT, BT)), Catlass::Arch::PositionGM{});
        auto bg = tla::MakeTensor(y, tla::MakeLayoutFromTag(LB(BT, BT, BT)), Catlass::Arch::PositionGM{});
        auto cg = tla::MakeTensor(z, tla::MakeLayoutFromTag(Row(BT, BT, BT)), Catlass::Arch::PositionGM{});
        auto al = tla::MakeTensor(a1.Get<float>(), tla::MakeLayout<float, typename TC::LayoutTagL1A>(BT, BT),
                                  Catlass::Arch::PositionL1{});
        auto bl = tla::MakeTensor(b1.Get<float>(), tla::MakeLayout<float, typename TC::LayoutTagL1B>(BT, BT),
                                  Catlass::Arch::PositionL1{});
        auto aa = tla::MakeTensor(a2.Get<float>(), tla::MakeLayout<float, typename TC::LayoutTagL0A>(BT, BT),
                                  Catlass::Arch::PositionL0A{});
        auto bb = tla::MakeTensor(b2.Get<float>(), tla::MakeLayout<float, typename TC::LayoutTagL0B>(BT, BT),
                                  Catlass::Arch::PositionL0B{});
        auto cc = tla::MakeTensor(c.Get<float>(), tla::MakeLayoutL0C(BT, BT), Catlass::Arch::PositionL0C{});
        typename TC::template CopyGmToL1A<decltype(ag)> copyA;
        typename TC::template CopyGmToL1B<decltype(bg)> copyB;
        typename TC::CopyL1ToL0A loadA;
        typename TC::CopyL1ToL0B loadB;
        typename TC::template CopyL0CToGm<decltype(cg)> store;
        Catlass::Gemm::Tile::TileMmadTla<Tag, float, typename TC::LayoutTagL1A> mm;
        copyA(al, ag);
        copyB(bl, bg);
        PipeBarrier<PIPE_ALL>();
        loadA(aa, al);
        loadB(bb, bl);
        PipeBarrier<PIPE_ALL>();
        constexpr uint32_t size = BT;
        mm(cc, aa, bb, size, size, size, true, uint8_t{3});
        PipeBarrier<PIPE_ALL>();
        store(cg, cc, 0b11);
        PipeBarrier<PIPE_ALL>();
    }
public:
    __aicore__ inline void Setup(TPipe &pipe)
    {
        SetHF32Mode(false);
        pipe.InitBuffer(a1, N*sizeof(float));
        pipe.InitBuffer(b1, N*sizeof(float));
        pipe.InitBuffer(a2, N*sizeof(float));
        pipe.InitBuffer(b2, N*sizeof(float));
        pipe.InitBuffer(c, N*sizeof(float));
    }
};
} // namespace GdnC32Math
