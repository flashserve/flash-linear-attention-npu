// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
namespace Gdn2Forward {
namespace V = AscendC;
struct PanelConfig {
    uint32_t heads;
    float lowerBound, scale;
};
constexpr uint32_t Panel = 16;
constexpr uint32_t ScoreRows = 2 * Panel;

constexpr uint32_t PeerOffset = 16;
constexpr uint32_t OperandReady = 1;
constexpr uint32_t OperandFree = 3;
constexpr uint32_t ScoreReady = 5;
constexpr uint32_t ScoreFree = 7;

__aicore__ inline uint32_t EventPhase(uint32_t panel)
{
    return (panel / 15) & 1;
}

__aicore__ inline uint32_t LeftElements(uint32_t width)
{
    return ScoreRows * width;
}
constexpr uint32_t PeerBytes = 56 * 1024;
constexpr uint32_t ResultOffset = 152 * 1024;

#if defined(__DAV_C310_VEC__)
template <V::HardEvent event>
__aicore__ inline void Complete()
{
    V::SetFlag<event>(0);
    V::WaitFlag<event>(0);
}
using FP = __ubuf__ float *;
using F = V::LocalTensor<float>;
using B = V::LocalTensor<bfloat16_t>;
__aicore__ inline FP Addr(F x)
{
    return reinterpret_cast<FP>(x.GetPhyAddr());
}
__aicore__ inline F Buf(uint32_t kb)
{
    return F(V::TPosition::VECCALC, kb * 1024, 16384);
}
__aicore__ inline B HalfBuf(uint32_t kb)
{
    return B(V::TPosition::VECCALC, kb * 1024, 8192);
}

// Independent decay coordinates for each half of K. Applied to the two
// operands, the center cancels in both QK/KK and the state projection.
__simd_vf__ inline void Factors(FP raw, FP g, FP bias, FP lhs, FP rhs, FP state, FP kt, FP gamma, uint32_t n,
                                float alpha, float bound)
{
    using namespace V::MicroAPI;
    MaskReg m = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t side = 0; side < 2; ++side) {
        uint32_t off = side * 64;
        RegTensor<float> p, shift, one, lower, center, last, decay;
        LoadAlign(shift, bias + off);
        Duplicate(one, 1.0f, m);
        Duplicate(lower, bound, m);
        Duplicate(p, 0.0f, m);
        for (uint16_t i = 0; i < n; ++i) {
            RegTensor<float> x;
            LoadAlign(x, g + off + i * 128);
            Add(x, x, shift, m);
            Muls(x, x, -alpha, m);
            Exp(x, x, m);
            Add(x, x, one, m);
            Div(x, lower, x, m);
            Add(p, p, x, m);
            StoreAlign(g + off + i * 128, p, m);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        LoadAlign(center, g + off + (n > 8 ? 7 : n - 1) * 128);
        LoadAlign(last, g + off + (n - 1) * 128);
        Exp(decay, last, m);
        StoreAlign(gamma + off, decay, m);
        for (uint16_t i = 0; i < n; ++i) {
            uint32_t ix = off + i * 128;
            RegTensor<float> q, k, b, x, a, r, tail;
            LoadAlign(q, raw + ix);
            LoadAlign(k, raw + 2048 + ix);
            LoadAlign(b, raw + 4096 + ix);
            LoadAlign(x, g + ix);
            Sub(a, x, center, m);
            Sub(r, center, x, m);
            Sub(tail, last, x, m);
            Exp(a, a, m);
            Exp(r, r, m);
            Exp(tail, tail, m);
            Mul(q, q, a, m);
            Mul(b, b, k, m);
            Mul(b, b, a, m);
            Mul(tail, k, tail, m);
            Mul(k, k, r, m);
            StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(lhs + off * 32 + (i) * 8, q, 32u, m);
            StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(lhs + off * 32 + (16 + i) * 8, b, 32u, m);
            StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(rhs + off * 80 + (64 + i) * 8, k, 80u, m);
            StoreAlign(kt + ix, tail, m);
        }
        Exp(center, center, m);
        for (uint16_t v = 0; v < 64; ++v) {
            RegTensor<float> x;
            LoadAlign(x, state + off + v * 128);
            Mul(x, x, center, m);
            StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(rhs + off * 80 + (v) * 8, x, 80u, m);
        }
    }
}

__simd_vf__ inline void Residual(FP z, FP score, FP y, FP out, uint32_t n, float scale)
{
    using namespace V::MicroAPI;
    MaskReg m = CreateMask<float, MaskPattern::ALL>();
    // Fully expanded causal substitution keeps all preceding Y rows in registers.
    // Tail rows never feed a valid row and are excluded from state and GM writes.
    RegTensor<float> r0;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r0, z + 0);
        LoadAlign(e, score + 1280);
        LoadAlign(o, score + 0);
        Sub(r0, r0, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 64);
        MulAddDst(o, a, r0, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 0, r0, m);
        StoreAlign(out + 0, o, m);
    }
    RegTensor<float> r1;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r1, z + 64);
        LoadAlign(e, score + 1360);
        LoadAlign(o, score + 80);
        Sub(r1, r1, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 144);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1424);
        Mul(prod, l, r0, m);
        Sub(r1, r1, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 145);
        MulAddDst(o, a, r1, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 64, r1, m);
        StoreAlign(out + 64, o, m);
    }
    RegTensor<float> r2;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r2, z + 128);
        LoadAlign(e, score + 1440);
        LoadAlign(o, score + 160);
        Sub(r2, r2, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 224);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1504);
        Mul(prod, l, r0, m);
        Sub(r2, r2, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 225);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1505);
        Mul(prod, l, r1, m);
        Sub(r2, r2, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 226);
        MulAddDst(o, a, r2, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 128, r2, m);
        StoreAlign(out + 128, o, m);
    }
    RegTensor<float> r3;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r3, z + 192);
        LoadAlign(e, score + 1520);
        LoadAlign(o, score + 240);
        Sub(r3, r3, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 304);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1584);
        Mul(prod, l, r0, m);
        Sub(r3, r3, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 305);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1585);
        Mul(prod, l, r1, m);
        Sub(r3, r3, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 306);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1586);
        Mul(prod, l, r2, m);
        Sub(r3, r3, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 307);
        MulAddDst(o, a, r3, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 192, r3, m);
        StoreAlign(out + 192, o, m);
    }
    RegTensor<float> r4;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r4, z + 256);
        LoadAlign(e, score + 1600);
        LoadAlign(o, score + 320);
        Sub(r4, r4, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 384);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1664);
        Mul(prod, l, r0, m);
        Sub(r4, r4, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 385);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1665);
        Mul(prod, l, r1, m);
        Sub(r4, r4, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 386);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1666);
        Mul(prod, l, r2, m);
        Sub(r4, r4, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 387);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1667);
        Mul(prod, l, r3, m);
        Sub(r4, r4, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 388);
        MulAddDst(o, a, r4, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 256, r4, m);
        StoreAlign(out + 256, o, m);
    }
    RegTensor<float> r5;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r5, z + 320);
        LoadAlign(e, score + 1680);
        LoadAlign(o, score + 400);
        Sub(r5, r5, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 464);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1744);
        Mul(prod, l, r0, m);
        Sub(r5, r5, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 465);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1745);
        Mul(prod, l, r1, m);
        Sub(r5, r5, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 466);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1746);
        Mul(prod, l, r2, m);
        Sub(r5, r5, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 467);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1747);
        Mul(prod, l, r3, m);
        Sub(r5, r5, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 468);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1748);
        Mul(prod, l, r4, m);
        Sub(r5, r5, prod, m);
        MulAddDst(o, a, r4, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 469);
        MulAddDst(o, a, r5, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 320, r5, m);
        StoreAlign(out + 320, o, m);
    }
    RegTensor<float> r6;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r6, z + 384);
        LoadAlign(e, score + 1760);
        LoadAlign(o, score + 480);
        Sub(r6, r6, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 544);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1824);
        Mul(prod, l, r0, m);
        Sub(r6, r6, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 545);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1825);
        Mul(prod, l, r1, m);
        Sub(r6, r6, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 546);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1826);
        Mul(prod, l, r2, m);
        Sub(r6, r6, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 547);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1827);
        Mul(prod, l, r3, m);
        Sub(r6, r6, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 548);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1828);
        Mul(prod, l, r4, m);
        Sub(r6, r6, prod, m);
        MulAddDst(o, a, r4, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 549);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1829);
        Mul(prod, l, r5, m);
        Sub(r6, r6, prod, m);
        MulAddDst(o, a, r5, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 550);
        MulAddDst(o, a, r6, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 384, r6, m);
        StoreAlign(out + 384, o, m);
    }
    RegTensor<float> r7;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r7, z + 448);
        LoadAlign(e, score + 1840);
        LoadAlign(o, score + 560);
        Sub(r7, r7, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 624);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1904);
        Mul(prod, l, r0, m);
        Sub(r7, r7, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 625);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1905);
        Mul(prod, l, r1, m);
        Sub(r7, r7, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 626);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1906);
        Mul(prod, l, r2, m);
        Sub(r7, r7, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 627);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1907);
        Mul(prod, l, r3, m);
        Sub(r7, r7, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 628);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1908);
        Mul(prod, l, r4, m);
        Sub(r7, r7, prod, m);
        MulAddDst(o, a, r4, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 629);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1909);
        Mul(prod, l, r5, m);
        Sub(r7, r7, prod, m);
        MulAddDst(o, a, r5, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 630);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1910);
        Mul(prod, l, r6, m);
        Sub(r7, r7, prod, m);
        MulAddDst(o, a, r6, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 631);
        MulAddDst(o, a, r7, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 448, r7, m);
        StoreAlign(out + 448, o, m);
    }
    RegTensor<float> r8;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r8, z + 512);
        LoadAlign(e, score + 1920);
        LoadAlign(o, score + 640);
        Sub(r8, r8, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 704);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1984);
        Mul(prod, l, r0, m);
        Sub(r8, r8, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 705);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1985);
        Mul(prod, l, r1, m);
        Sub(r8, r8, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 706);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1986);
        Mul(prod, l, r2, m);
        Sub(r8, r8, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 707);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1987);
        Mul(prod, l, r3, m);
        Sub(r8, r8, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 708);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1988);
        Mul(prod, l, r4, m);
        Sub(r8, r8, prod, m);
        MulAddDst(o, a, r4, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 709);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1989);
        Mul(prod, l, r5, m);
        Sub(r8, r8, prod, m);
        MulAddDst(o, a, r5, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 710);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1990);
        Mul(prod, l, r6, m);
        Sub(r8, r8, prod, m);
        MulAddDst(o, a, r6, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 711);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 1991);
        Mul(prod, l, r7, m);
        Sub(r8, r8, prod, m);
        MulAddDst(o, a, r7, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 712);
        MulAddDst(o, a, r8, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 512, r8, m);
        StoreAlign(out + 512, o, m);
    }
    RegTensor<float> r9;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r9, z + 576);
        LoadAlign(e, score + 2000);
        LoadAlign(o, score + 720);
        Sub(r9, r9, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 784);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2064);
        Mul(prod, l, r0, m);
        Sub(r9, r9, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 785);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2065);
        Mul(prod, l, r1, m);
        Sub(r9, r9, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 786);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2066);
        Mul(prod, l, r2, m);
        Sub(r9, r9, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 787);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2067);
        Mul(prod, l, r3, m);
        Sub(r9, r9, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 788);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2068);
        Mul(prod, l, r4, m);
        Sub(r9, r9, prod, m);
        MulAddDst(o, a, r4, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 789);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2069);
        Mul(prod, l, r5, m);
        Sub(r9, r9, prod, m);
        MulAddDst(o, a, r5, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 790);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2070);
        Mul(prod, l, r6, m);
        Sub(r9, r9, prod, m);
        MulAddDst(o, a, r6, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 791);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2071);
        Mul(prod, l, r7, m);
        Sub(r9, r9, prod, m);
        MulAddDst(o, a, r7, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 792);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2072);
        Mul(prod, l, r8, m);
        Sub(r9, r9, prod, m);
        MulAddDst(o, a, r8, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 793);
        MulAddDst(o, a, r9, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 576, r9, m);
        StoreAlign(out + 576, o, m);
    }
    RegTensor<float> r10;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r10, z + 640);
        LoadAlign(e, score + 2080);
        LoadAlign(o, score + 800);
        Sub(r10, r10, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 864);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2144);
        Mul(prod, l, r0, m);
        Sub(r10, r10, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 865);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2145);
        Mul(prod, l, r1, m);
        Sub(r10, r10, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 866);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2146);
        Mul(prod, l, r2, m);
        Sub(r10, r10, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 867);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2147);
        Mul(prod, l, r3, m);
        Sub(r10, r10, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 868);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2148);
        Mul(prod, l, r4, m);
        Sub(r10, r10, prod, m);
        MulAddDst(o, a, r4, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 869);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2149);
        Mul(prod, l, r5, m);
        Sub(r10, r10, prod, m);
        MulAddDst(o, a, r5, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 870);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2150);
        Mul(prod, l, r6, m);
        Sub(r10, r10, prod, m);
        MulAddDst(o, a, r6, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 871);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2151);
        Mul(prod, l, r7, m);
        Sub(r10, r10, prod, m);
        MulAddDst(o, a, r7, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 872);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2152);
        Mul(prod, l, r8, m);
        Sub(r10, r10, prod, m);
        MulAddDst(o, a, r8, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 873);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2153);
        Mul(prod, l, r9, m);
        Sub(r10, r10, prod, m);
        MulAddDst(o, a, r9, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 874);
        MulAddDst(o, a, r10, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 640, r10, m);
        StoreAlign(out + 640, o, m);
    }
    RegTensor<float> r11;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r11, z + 704);
        LoadAlign(e, score + 2160);
        LoadAlign(o, score + 880);
        Sub(r11, r11, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 944);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2224);
        Mul(prod, l, r0, m);
        Sub(r11, r11, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 945);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2225);
        Mul(prod, l, r1, m);
        Sub(r11, r11, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 946);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2226);
        Mul(prod, l, r2, m);
        Sub(r11, r11, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 947);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2227);
        Mul(prod, l, r3, m);
        Sub(r11, r11, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 948);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2228);
        Mul(prod, l, r4, m);
        Sub(r11, r11, prod, m);
        MulAddDst(o, a, r4, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 949);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2229);
        Mul(prod, l, r5, m);
        Sub(r11, r11, prod, m);
        MulAddDst(o, a, r5, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 950);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2230);
        Mul(prod, l, r6, m);
        Sub(r11, r11, prod, m);
        MulAddDst(o, a, r6, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 951);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2231);
        Mul(prod, l, r7, m);
        Sub(r11, r11, prod, m);
        MulAddDst(o, a, r7, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 952);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2232);
        Mul(prod, l, r8, m);
        Sub(r11, r11, prod, m);
        MulAddDst(o, a, r8, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 953);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2233);
        Mul(prod, l, r9, m);
        Sub(r11, r11, prod, m);
        MulAddDst(o, a, r9, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 954);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2234);
        Mul(prod, l, r10, m);
        Sub(r11, r11, prod, m);
        MulAddDst(o, a, r10, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 955);
        MulAddDst(o, a, r11, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 704, r11, m);
        StoreAlign(out + 704, o, m);
    }
    RegTensor<float> r12;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r12, z + 768);
        LoadAlign(e, score + 2240);
        LoadAlign(o, score + 960);
        Sub(r12, r12, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1024);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2304);
        Mul(prod, l, r0, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1025);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2305);
        Mul(prod, l, r1, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1026);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2306);
        Mul(prod, l, r2, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1027);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2307);
        Mul(prod, l, r3, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1028);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2308);
        Mul(prod, l, r4, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r4, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1029);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2309);
        Mul(prod, l, r5, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r5, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1030);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2310);
        Mul(prod, l, r6, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r6, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1031);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2311);
        Mul(prod, l, r7, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r7, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1032);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2312);
        Mul(prod, l, r8, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r8, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1033);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2313);
        Mul(prod, l, r9, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r9, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1034);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2314);
        Mul(prod, l, r10, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r10, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1035);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2315);
        Mul(prod, l, r11, m);
        Sub(r12, r12, prod, m);
        MulAddDst(o, a, r11, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1036);
        MulAddDst(o, a, r12, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 768, r12, m);
        StoreAlign(out + 768, o, m);
    }
    RegTensor<float> r13;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r13, z + 832);
        LoadAlign(e, score + 2320);
        LoadAlign(o, score + 1040);
        Sub(r13, r13, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1104);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2384);
        Mul(prod, l, r0, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1105);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2385);
        Mul(prod, l, r1, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1106);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2386);
        Mul(prod, l, r2, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1107);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2387);
        Mul(prod, l, r3, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1108);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2388);
        Mul(prod, l, r4, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r4, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1109);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2389);
        Mul(prod, l, r5, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r5, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1110);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2390);
        Mul(prod, l, r6, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r6, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1111);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2391);
        Mul(prod, l, r7, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r7, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1112);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2392);
        Mul(prod, l, r8, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r8, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1113);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2393);
        Mul(prod, l, r9, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r9, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1114);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2394);
        Mul(prod, l, r10, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r10, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1115);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2395);
        Mul(prod, l, r11, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r11, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1116);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2396);
        Mul(prod, l, r12, m);
        Sub(r13, r13, prod, m);
        MulAddDst(o, a, r12, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1117);
        MulAddDst(o, a, r13, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 832, r13, m);
        StoreAlign(out + 832, o, m);
    }
    RegTensor<float> r14;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r14, z + 896);
        LoadAlign(e, score + 2400);
        LoadAlign(o, score + 1120);
        Sub(r14, r14, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1184);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2464);
        Mul(prod, l, r0, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1185);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2465);
        Mul(prod, l, r1, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1186);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2466);
        Mul(prod, l, r2, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1187);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2467);
        Mul(prod, l, r3, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1188);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2468);
        Mul(prod, l, r4, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r4, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1189);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2469);
        Mul(prod, l, r5, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r5, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1190);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2470);
        Mul(prod, l, r6, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r6, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1191);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2471);
        Mul(prod, l, r7, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r7, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1192);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2472);
        Mul(prod, l, r8, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r8, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1193);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2473);
        Mul(prod, l, r9, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r9, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1194);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2474);
        Mul(prod, l, r10, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r10, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1195);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2475);
        Mul(prod, l, r11, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r11, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1196);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2476);
        Mul(prod, l, r12, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r12, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1197);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2477);
        Mul(prod, l, r13, m);
        Sub(r14, r14, prod, m);
        MulAddDst(o, a, r13, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1198);
        MulAddDst(o, a, r14, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 896, r14, m);
        StoreAlign(out + 896, o, m);
    }
    RegTensor<float> r15;
    {
        RegTensor<float> e, o, a, l, prod;
        LoadAlign(r15, z + 960);
        LoadAlign(e, score + 2480);
        LoadAlign(o, score + 1200);
        Sub(r15, r15, e, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1264);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2544);
        Mul(prod, l, r0, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r0, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1265);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2545);
        Mul(prod, l, r1, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r1, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1266);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2546);
        Mul(prod, l, r2, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r2, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1267);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2547);
        Mul(prod, l, r3, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r3, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1268);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2548);
        Mul(prod, l, r4, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r4, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1269);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2549);
        Mul(prod, l, r5, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r5, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1270);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2550);
        Mul(prod, l, r6, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r6, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1271);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2551);
        Mul(prod, l, r7, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r7, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1272);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2552);
        Mul(prod, l, r8, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r8, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1273);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2553);
        Mul(prod, l, r9, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r9, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1274);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2554);
        Mul(prod, l, r10, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r10, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1275);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2555);
        Mul(prod, l, r11, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r11, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1276);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2556);
        Mul(prod, l, r12, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r12, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1277);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2557);
        Mul(prod, l, r13, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r13, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1278);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, score + 2558);
        Mul(prod, l, r14, m);
        Sub(r15, r15, prod, m);
        MulAddDst(o, a, r14, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(a, score + 1279);
        MulAddDst(o, a, r15, m);
        Muls(o, o, scale, m);
        StoreAlign(y + 960, r15, m);
        StoreAlign(out + 960, o, m);
    }
}

__simd_vf__ inline void Update(FP state, FP gamma, FP kt, FP y, uint32_t n)
{
    using namespace V::MicroAPI;
    MaskReg m = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> d0, d1;
    LoadAlign(d0, gamma);
    LoadAlign(d1, gamma + 64);
    for (uint16_t v = 0; v < 64; v += 4) {
        RegTensor<float> s0, s1, s2, s3, s4, s5, s6, s7;
        auto p = state + v * 128;
        LoadAlign(s0, p + 0);
        Mul(s0, s0, d0, m);
        LoadAlign(s1, p + 64);
        Mul(s1, s1, d1, m);
        LoadAlign(s2, p + 128);
        Mul(s2, s2, d0, m);
        LoadAlign(s3, p + 192);
        Mul(s3, s3, d1, m);
        LoadAlign(s4, p + 256);
        Mul(s4, s4, d0, m);
        LoadAlign(s5, p + 320);
        Mul(s5, s5, d1, m);
        LoadAlign(s6, p + 384);
        Mul(s6, s6, d0, m);
        LoadAlign(s7, p + 448);
        Mul(s7, s7, d1, m);
        for (uint16_t i = 0; i < n; ++i) {
            RegTensor<float> a, b, y0, y1, y2, y3;
            LoadAlign(a, kt + i * 128);
            LoadAlign(b, kt + i * 128 + 64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(y0, y + i * 64 + v + 0);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(y1, y + i * 64 + v + 1);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(y2, y + i * 64 + v + 2);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(y3, y + i * 64 + v + 3);
            MulAddDst(s0, a, y0, m);
            MulAddDst(s1, b, y0, m);
            MulAddDst(s2, a, y1, m);
            MulAddDst(s3, b, y1, m);
            MulAddDst(s4, a, y2, m);
            MulAddDst(s5, b, y2, m);
            MulAddDst(s6, a, y3, m);
            MulAddDst(s7, b, y3, m);
        }
        StoreAlign(p + 0, s0, m);
        StoreAlign(p + 64, s1, m);
        StoreAlign(p + 128, s2, m);
        StoreAlign(p + 192, s3, m);
        StoreAlign(p + 256, s4, m);
        StoreAlign(p + 320, s5, m);
        StoreAlign(p + 384, s6, m);
        StoreAlign(p + 448, s7, m);
    }
}

class PanelVector {
public:
    using Main = bfloat16_t;
    using Gate = float;
    const PanelConfig &td;
    __aicore__ inline explicit PanelVector(const PanelConfig &config) : td(config)
    {
    }
    V::GlobalTensor<Main> qGlobal, kGlobal, vGlobal, eraseGlobal, writeGlobal;
    V::GlobalTensor<Gate> gGlobal;
    V::GlobalTensor<float> aLogGlobal, biasGlobal;
    __aicore__ inline void Bind(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR erase, GM_ADDR write, GM_ADDR aLog,
                                GM_ADDR dtBias)
    {
        qGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Main *>(q));
        kGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Main *>(k));
        vGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Main *>(v));
        gGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Gate *>(g));
        eraseGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Main *>(erase));
        writeGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Main *>(write));
        aLogGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog));
        biasGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBias));
    }
    __aicore__ inline static void VecDone()
    {
        V::PipeBarrier<PIPE_V>();
    }

    V::GlobalTensor<bfloat16_t> out, hs;
    V::GlobalTensor<float> ht;
    uint32_t seqNo = 0;
    __aicore__ inline void LoadWindow(uint64_t off, uint32_t col, uint32_t n)
    {
        V::DataCopyParams keyCopy(n, 8, (td.heads - 1) * 8, 0);
        V::DataCopyParams gateCopy(n, 16, (td.heads - 1) * 16, 0);
        V::DataCopyParams valCopy(n, 4, td.heads * 8 - 4, 0);
        V::DataCopy(HalfBuf(0), qGlobal[off], keyCopy);
        V::DataCopy(HalfBuf(4), kGlobal[off], keyCopy);
        V::DataCopy(HalfBuf(8), eraseGlobal[off], keyCopy);
        V::DataCopy(Buf(16), gGlobal[off], gateCopy);
        V::DataCopy(HalfBuf(12), vGlobal[off + col], valCopy);
        V::DataCopy(HalfBuf(14), writeGlobal[off + col], valCopy);
    }
    // The next projection uses an independent sequence-head. Its operand slot
    // can be released before its result is consumed, so only one FIX slot is needed.
    __aicore__ inline void Consume(uint32_t slot, uint64_t off, uint32_t n, uint32_t peer, uint32_t ticket)
    {
        const uint32_t phase = EventPhase(ticket);
        V::CrossCoreWaitFlag<4, PIPE_V>(ScoreReady + phase);
        V::VF_CALL<Residual>(Addr(Buf(220 + slot * 4)), Addr(Buf(152)), Addr(Buf(164)), Addr(Buf(168)), n, td.scale);
        V::CrossCoreSetFlag<4, PIPE_V>(ScoreFree + phase);
        VecDone();
        V::Cast(HalfBuf(172), Buf(168), V::RoundMode::CAST_RINT, 1024);
        Complete<V::HardEvent::V_MTE3>();
        V::DataCopy(out[off + peer * 64], HalfBuf(172), V::DataCopyParams(n, 4, 0, td.heads * 8 - 4));
        V::VF_CALL<Update>(Addr(Buf(slot ? 180 : 112)), Addr(Buf(177 + slot * 2)), Addr(Buf(slot ? 212 : 144)),
                           Addr(Buf(164)), n);
        Complete<V::HardEvent::MTE3_V>();
    }

    __aicore__ inline void Pair(uint32_t sh, uint32_t jump, uint32_t length, uint64_t begin, uint64_t base, bool packed,
                                bool saveState, bool saveChunks)
    {
        const uint32_t peer = V::GetSubBlockIdx();
        const uint32_t col = peer * 64;
        const uint32_t h = td.heads;
        const uint64_t first = (begin * h + sh % h) * 128;
        const uint64_t second = ((packed ? begin : uint64_t{(sh + jump) / h} * length) * h + (sh + jump) % h) * 128;
        const uint64_t stride = h * 128;
        const uint32_t steps = (length + 15) / 16 * 2;
        V::Duplicate(Buf(112), 0.0f, 8192);
        V::Duplicate(Buf(180), 0.0f, 8192);
        V::DataCopy(Buf(176), biasGlobal[(sh % h) * 128], 128);
        V::DataCopy(Buf(178), biasGlobal[((sh + jump) % h) * 128], 128);
        auto logs = Buf(174);
        V::Duplicate(logs, aLogGlobal.GetValue(sh % h), 8);
        V::Duplicate(logs[8], aLogGlobal.GetValue((sh + jump) % h), 8);
        VecDone();
        V::Mins(logs, logs, 88.f, 16);
        VecDone();
        V::Exp(logs, logs, 16);
        Complete<V::HardEvent::V_S>();
        float a0 = logs.GetValue(0);
        float a1 = logs.GetValue(8);
        LoadWindow(first, col, length < 16 ? length : 16);
        uint64_t lastOff = 0;
        uint32_t lastRows = 0;
        for (uint32_t j = 0; j < steps; ++j) {
            uint32_t slot = j & 1;
            uint32_t pos = j / 2 * 16;
            uint32_t n = length - pos < 16 ? length - pos : 16;
            uint64_t off = (slot ? second : first) + pos * stride;
            auto state = Buf(slot ? 180 : 112);
            if (saveChunks && pos % 64 == 0) {
                uint32_t id = sh + slot * jump;
                uint64_t chunk = (packed ? base : uint64_t{id / h} * ((length + 63) / 64)) + pos / 64;
                V::Cast(HalfBuf(228), state, V::RoundMode::CAST_RINT, 8192);
                Complete<V::HardEvent::V_MTE3>();
                V::DataCopy(hs[((chunk * h + id % h) * 128 + col) * 128], HalfBuf(228), 8192);
                Complete<V::HardEvent::MTE3_V>();
            }
            Complete<V::HardEvent::MTE2_V>();
            V::Cast(Buf(24), HalfBuf(0), V::RoundMode::CAST_NONE, 8192);
            VecDone();
            V::VF_CALL<Factors>(Addr(Buf(24)), Addr(Buf(16)), Addr(Buf(176 + slot * 2)), Addr(Buf(56)), Addr(Buf(72)),
                                Addr(state), Addr(Buf(slot ? 212 : 144)), Addr(Buf(177 + slot * 2)), n, slot ? a1 : a0,
                                td.lowerBound);
            const uint32_t phase = EventPhase(seqNo++);
            Complete<V::HardEvent::V_MTE3>();
            if (j + 1 < steps) {
                Complete<V::HardEvent::V_MTE2>();
                const uint32_t next = pos + slot * 16;
                LoadWindow((slot ? first : second) + next * stride, col, length - next < 16 ? length - next : 16);
            }
            V::DataCopy(F(V::TPosition::A1, peer * PeerBytes, 14336), Buf(56), 14336);
            V::CrossCoreSetFlag<4, PIPE_MTE3>(OperandReady + phase);
            V::Mul(Buf(220 + slot * 4), Buf(48), Buf(52), 1024);
            VecDone();
            V::CrossCoreWaitFlag<4, PIPE_MTE3>(OperandFree + phase);
            if (j)
                Consume(slot ^ 1, lastOff, lastRows, peer, seqNo - 2);
            else
                Complete<V::HardEvent::MTE3_V>();
            lastOff = off;
            lastRows = n;
        }
        Consume(1, lastOff, lastRows, peer, seqNo - 1);
        Complete<V::HardEvent::V_MTE2>();
        if (saveState) {
            Complete<V::HardEvent::V_MTE3>();
            V::DataCopy(ht[(uint64_t{sh} * 128 + col) * 128], Buf(112), 8192);
            V::DataCopy(ht[(uint64_t{sh + jump} * 128 + col) * 128], Buf(180), 8192);
            Complete<V::HardEvent::MTE3_V>();
        }
    }
    __aicore__ inline void Run(uint64_t sh, uint64_t start, uint64_t end, uint64_t base, bool saveState,
                               bool saveChunks)
    {
        uint32_t h = sh % td.heads;
        uint32_t peer = V::GetSubBlockIdx();
        uint32_t col = peer * 64;
        auto state = Buf(112);
        V::Duplicate(state, 0.0f, 8192);
        V::DataCopy(Buf(176), biasGlobal[h * 128], 128);
        float loga = aLogGlobal.GetValue(h);
        auto alphaBuf = Buf(178);
        V::Duplicate(alphaBuf, loga > 88.f ? 88.f : loga, 8);
        VecDone();
        V::Exp(alphaBuf, alphaBuf, 8);
        Complete<V::HardEvent::V_S>();
        float alpha = alphaBuf.GetValue(0);
        auto left = Buf(56);
        auto right = Buf(72);
        auto gamma = Buf(177);
        auto kt = Buf(144);
        auto score = Buf(152);
        auto y = Buf(164);
        auto o = Buf(168);
        auto cast = HalfBuf(172);
        if (start < end)
            LoadWindow((start * td.heads + h) * 128, col, end - start < 16 ? end - start : 16);
        for (uint64_t t = start; t < end; t += 16) {
            uint32_t n = end - t < 16 ? end - t : 16;
            uint64_t off = (t * td.heads + h) * 128;
            if (saveChunks && ((t - start) % 64 == 0)) {
                V::Cast(HalfBuf(180), state, V::RoundMode::CAST_RINT, 8192);
                Complete<V::HardEvent::V_MTE3>();
                V::DataCopy(hs[((base++ * td.heads + h) * 128 + col) * 128], HalfBuf(180), 8192);
                Complete<V::HardEvent::MTE3_V>();
            }
            Complete<V::HardEvent::MTE2_V>();
            V::Cast(Buf(24), HalfBuf(0), V::RoundMode::CAST_NONE, 8192);
            VecDone();
            V::VF_CALL<Factors>(Addr(Buf(24)), Addr(Buf(16)), Addr(Buf(176)), Addr(left), Addr(right), Addr(state),
                                Addr(kt), Addr(gamma), n, alpha, td.lowerBound);
            const uint32_t phase = EventPhase(seqNo++);
            Complete<V::HardEvent::V_MTE3>();
            if (t + 16 < end) {
                Complete<V::HardEvent::V_MTE2>();
                LoadWindow(off + 16 * td.heads * 128, col, end - t < 32 ? end - t - 16 : 16);
            }
            V::DataCopy(F(V::TPosition::A1, peer * PeerBytes, 14336), left, 14336);

            V::CrossCoreSetFlag<4, PIPE_MTE3>(OperandReady + phase);
            V::Mul(Buf(48), Buf(48), Buf(52), 1024);
            VecDone();
            V::CrossCoreWaitFlag<4, PIPE_MTE3>(OperandFree + phase);
            V::CrossCoreWaitFlag<4, PIPE_V>(ScoreReady + phase);
            V::VF_CALL<Residual>(Addr(Buf(48)), Addr(score), Addr(y), Addr(o), n, td.scale);
            V::CrossCoreSetFlag<4, PIPE_V>(ScoreFree + phase);
            VecDone();
            V::Cast(cast, o, V::RoundMode::CAST_RINT, 1024);
            Complete<V::HardEvent::V_MTE3>();
            V::DataCopy(out[off + col], cast, V::DataCopyParams(n, 4, 0, td.heads * 8 - 4));
            V::VF_CALL<Update>(Addr(state), Addr(gamma), Addr(kt), Addr(y), n);
            Complete<V::HardEvent::MTE3_V>();
        }
        Complete<V::HardEvent::V_MTE2>();
        if (saveState) {
            Complete<V::HardEvent::V_MTE3>();
            V::DataCopy(ht[(sh * 128 + col) * 128], state, 8192);
            Complete<V::HardEvent::MTE3_V>();
        }
    }
};
#endif
#if defined(__DAV_C310_CUBE__)
constexpr V::FixpipeConfig PanelUbCopy{V::CO2Layout::ROW_MAJOR, true};

class PanelCube {
public:
    __aicore__ inline explicit PanelCube(uint32_t width) : stride(width)
    {
    }

    __aicore__ inline void Submit(uint32_t peer)
    {
        const uint32_t flag = peer * PeerOffset;
        const uint32_t phase = EventPhase(submitted[peer]);
        V::CrossCoreWaitFlag<4, PIPE_MTE1>(OperandReady + flag + phase);
        auto lhs = V::LocalTensor<float>(V::TPosition::A1, peer * PeerBytes, LeftElements(stride));
        auto rhs = V::LocalTensor<float>(V::TPosition::A1, peer * PeerBytes + 16384, 80 * stride);
        auto a = V::LocalTensor<float>(V::TPosition::A2, 0, LeftElements(stride));
        auto b = V::LocalTensor<float>(V::TPosition::B2, 0, 80 * stride);
        auto c = V::LocalTensor<float>(V::TPosition::CO1, 0, ScoreRows * 80);

        V::LoadData2DParamsV2 load{};
        load.mStep = ScoreRows / 16;
        load.kStep = stride / 8;
        load.srcStride = ScoreRows / 16;
        load.dstStride = ScoreRows / 16;
        load.ifTranspose = false;
        V::LoadData(a, lhs, load);
        load.mStep = 80 / 16;
        load.srcStride = 80 / 16;
        load.dstStride = 80 / 16;
        V::LoadData(b, rhs, load);
        V::CrossCoreSetFlag<4, PIPE_MTE1>(OperandFree + flag + phase);

        V::SetFlag<V::HardEvent::MTE1_M>(0);
        V::WaitFlag<V::HardEvent::MTE1_M>(0);
        V::SetHF32Mode(false);
        V::MmadParams params{};
        params.m = ScoreRows;
        params.n = 80;
        params.k = stride;
        params.cmatrixInitVal = true;
        V::Mmad(c, a, b, params);

        if (occupied[peer]) {
            V::CrossCoreWaitFlag<4, PIPE_FIX>(ScoreFree + flag + EventPhase(submitted[peer] - 1));
        }
        V::SetFlag<V::HardEvent::M_FIX>(0);
        V::WaitFlag<V::HardEvent::M_FIX>(0);
        V::FixpipeParamsC310<V::CO2Layout::ROW_MAJOR> fix{};
        fix.nSize = 80;
        fix.mSize = ScoreRows;
        fix.srcStride = ScoreRows;
        fix.dstStride = 80;
        fix.quantPre = QuantMode_t::NoQuant;
        fix.subBlockId = peer;
        auto out = V::LocalTensor<float>(V::TPosition::VECCALC, ResultOffset, ScoreRows * 80);
        V::Fixpipe<float, float, PanelUbCopy>(out, c, fix);
        V::CrossCoreSetFlag<4, PIPE_FIX>(ScoreReady + flag + phase);

        V::SetFlag<V::HardEvent::FIX_M>(0);
        V::WaitFlag<V::HardEvent::FIX_M>(0);
        V::SetFlag<V::HardEvent::M_MTE1>(0);
        V::WaitFlag<V::HardEvent::M_MTE1>(0);
        occupied[peer] = true;
        ++submitted[peer];
    }

    __aicore__ inline void Drain()
    {
        for (uint32_t peer = 0; peer < 2; ++peer) {
            if (occupied[peer]) {
                V::CrossCoreWaitFlag<4, PIPE_FIX>(ScoreFree + peer * PeerOffset + EventPhase(submitted[peer] - 1));
                occupied[peer] = false;
            }
        }
    }

private:
    uint32_t stride;
    uint32_t submitted[2]{};
    bool occupied[2]{};
};
#endif

} // namespace Gdn2Forward

using namespace Gdn2Forward;
__aicore__ inline void Gdn2Panel(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR b, GM_ADDR w, GM_ADDR al,
                                 GM_ADDR bias, GM_ADDR cu, GM_ADDR out, GM_ADDR ht, GM_ADDR hs, uint32_t seq,
                                 uint32_t len, uint32_t heads, uint32_t groups, float scale, float bound)
{
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
    V::GlobalTensor<int64_t> ranges;
    if (cu)
        ranges.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cu));
#if defined(__DAV_C310_VEC__)
    PanelConfig td{};
    td.heads = heads;
    td.scale = scale;
    td.lowerBound = bound;
    PanelVector op(td);
    op.Bind(q, k, v, g, b, w, al, bias);
    op.out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));
    if (ht)
        op.ht.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ht));
    if (hs)
        op.hs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(hs));
    uint32_t id = V::GetBlockIdx() / V::GetSubBlockNum();
#else
    PanelCube op(128);
    uint32_t id = V::GetBlockIdx();
#endif
    const bool pairPacked = cu && heads % 2 == 0 && seq * heads >= groups * 2;
    const uint32_t tasks = pairPacked ? seq * heads / 2 : seq * heads;
    for (uint32_t task = id; task < tasks; task += groups) {
        const bool paired = pairPacked || (!cu && task + groups < tasks);
        const uint32_t sh = pairPacked ? 2 * task : task;
        uint32_t i = sh / heads;
        uint64_t start = cu ? ranges.GetValue(i) : uint64_t{i} * len;
        uint64_t end = cu ? ranges.GetValue(i + 1) : start + len;
        if (start == end)
            continue;
#if defined(__DAV_C310_VEC__)
        uint64_t base = uint64_t{i} * ((len + 63) / 64);
        if (cu && hs) {
            base = 0;
            for (uint32_t j = 0; j < i; ++j)
                base += (ranges.GetValue(j + 1) - ranges.GetValue(j) + 63) / 64;
        }
        if (paired) {
            op.Pair(sh, cu ? 1 : groups, end - start, start, base, cu != nullptr, ht != nullptr, hs != nullptr);
            if (!cu)
                task += groups;
            continue;
        }
        op.Run(sh, start, end, base, ht != nullptr, hs != nullptr);
#else
        for (uint64_t t = start; t < end; t += 16) {
            op.Submit(0);
            op.Submit(1);
            if (paired) {
                op.Submit(0);
                op.Submit(1);
            }
        }
        if (paired && !cu)
            task += groups;
#endif
    }
#if defined(__DAV_C310_CUBE__)
    op.Drain();
#endif
#endif
}
