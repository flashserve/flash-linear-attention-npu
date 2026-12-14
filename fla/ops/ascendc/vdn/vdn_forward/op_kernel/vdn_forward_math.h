// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_NPU_VDN_FORWARD_MATH_H
#define FLA_NPU_VDN_FORWARD_MATH_H

#include "kernel_operator.h"
#include "vdn_forward_newton.h"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace VdnMath {
using namespace AscendC;
using namespace Catlass;

#if defined(__DAV_CUBE__)
template <typename T, bool leftT, bool rightT>
__aicore__ inline void Matrix(GM_ADDR ap, GM_ADDR bp, GM_ADDR cp, int batch, int m, int n, int k)
{
    using LA = typename std::conditional<leftT, layout::ColumnMajor, layout::RowMajor>::type;
    using LB = typename std::conditional<rightT, layout::ColumnMajor, layout::RowMajor>::type;
    using A = Gemm::GemmType<T, LA>;
    using B = Gemm::GemmType<T, LB>;
    using C = Gemm::GemmType<T, layout::RowMajor>;
    using Copy = Gemm::Tile::TileCopy<Arch::AtlasA2, A, B, C>;
    using AM = typename Copy::CopyL1ToL0A::LayoutSrc;
    using BM = typename Copy::CopyL1ToL0B::LayoutSrc;
    using AL = typename Copy::CopyL1ToL0A::LayoutDst;
    using BL = typename Copy::CopyL1ToL0B::LayoutDst;
    Arch::Resource<Arch::AtlasA2> resource;
    auto a = resource.l1Buf.template GetBufferByByte<T>(0);
    auto b = resource.l1Buf.template GetBufferByByte<T>(65536);
    auto a0 = resource.l0ABuf.template GetBufferByByte<T>(0);
    auto b0 = resource.l0BBuf.template GetBufferByByte<T>(0);
    auto c0 = resource.l0CBuf.template GetBufferByByte<float>(0);
    typename Copy::CopyGmToL1A inA;
    typename Copy::CopyGmToL1B inB;
    typename Copy::CopyL1ToL0A loadA;
    typename Copy::CopyL1ToL0B loadB;
    typename Copy::CopyL0CToGm save;
    Gemm::Tile::TileMmad<Arch::AtlasA2, A, B, void> mm;
    AscendC::GlobalTensor<T> aG, bG, cG;
    aG.SetGlobalBuffer((__gm__ T *)ap);
    bG.SetGlobalBuffer((__gm__ T *)bp);
    cG.SetGlobalBuffer((__gm__ T *)cp);
    SetHF32Mode(false);
    const int mt = (m + 31) / 32, nt = (n + 63) / 64;
    for (int job = GetBlockIdx(); job < batch * mt * nt; job += GetBlockNum()) {
        const int j = job / (mt * nt), r = (job / nt % mt) * 32, col = (job % nt) * 64;
        const uint32_t rows = m - r < 32 ? m - r : 32, cols = n - col < 64 ? n - col : 64;
        for (int off = 0; off < k; off += 32) {
            const uint32_t count = k - off < 32 ? k - off : 32;
            auto la = AM::template MakeLayout<T>(rows, count);
            auto lb = BM::template MakeLayout<T>(count, cols);
            auto aoff = int64_t(j) * m * k + (leftT ? int64_t(off) * m + r : int64_t(r) * k + off);
            auto boff = int64_t(j) * n * k + (rightT ? int64_t(col) * k + off : int64_t(off) * n + col);
            inA(a, aG[aoff], la, LA{rows, count, leftT ? m : k});
            inB(b, bG[boff], lb, LB{count, cols, rightT ? k : n});
            PipeBarrier<PIPE_ALL>();
            loadA(a0, a, AL::template MakeLayout<T>(rows, count), la);
            loadB(b0, b, BL::template MakeLayout<T>(count, cols), lb);
            PipeBarrier<PIPE_ALL>();
            // Use the GEMM fractal layout even for a one-row tail on A2.
            mm(c0, a0, b0, rows == 1 ? 16 : rows, cols, count, off == 0, 0);
            PipeBarrier<PIPE_ALL>();
        }
        auto lc = layout::zN::MakeLayoutInL0C(MakeCoord(rows, cols));
        save(cG[(int64_t(j) * m + r) * n + col], c0, layout::RowMajor{rows, cols, n}, lc);
        PipeBarrier<PIPE_ALL>();
    }
}
template <typename T>
__aicore__ inline void Gram(GM_ADDR left, GM_ADDR right, GM_ADDR result, int batch, int tokens)
{
    Matrix<T, true, false>(left, right, result, batch, 128, 128, tokens);
}
#endif

#if defined(__DAV_VEC__)
// Each scale is a power of two. Keep the same exponent truncation as
// the scalar split, then broadcast one unit per row or per column.
template <bool rows>
__aicore__ inline void Scale(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src,
                             AscendC::LocalTensor<float> units, AscendC::LocalTensor<float> work)
{
    if constexpr (rows) {
        Brcb(work, units, 16, {1, 8});
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams p{1, 1, 0, 16, 16, 1};
        Mul(dst, src, work, 64, 128, p);
        Mul(dst[64], src[64], work, 64, 128, p);
    } else {
        BinaryRepeatParams p{1, 1, 1, 16, 16, 0};
        Mul(dst, src, units, 64, 128, p);
        Mul(dst[64], src[64], units[64], 64, 128, p);
    }
}

template <bool byRow>
__aicore__ inline void SplitMatrix(GM_ADDR input, GM_ADDR high, GM_ADDR low, int batch)
{
    constexpr int D = 128;
    constexpr int E = D * D;
    GlobalTensor<float> src, dstHi, dstLo;
    src.SetGlobalBuffer((__gm__ float *)input);
    dstHi.SetGlobalBuffer((__gm__ float *)high);
    dstLo.SetGlobalBuffer((__gm__ float *)low);
    LocalTensor<float> x(TPosition::VECCALC, 0, E);
    LocalTensor<float> hi(TPosition::VECCALC, E * sizeof(float), E);
    LocalTensor<float> tmp(TPosition::VECCALC, 2 * E * sizeof(float), 4 * D + E / 2);
    auto maxima = tmp;
    auto units = tmp[D];
    auto inverseUnits = tmp[2 * D];
    auto work = tmp[3 * D];
    for (int j = GetBlockIdx(); j < batch; j += GetBlockNum() * GetSubBlockNum()) {
        const int64_t off = int64_t(j) * E;
        DataCopy(x, src[off], E);
        PipeBarrier<PIPE_ALL>();
        // VdnVector::Init stores +M for RunFour. Split -M so the residual is I - M X.
        if constexpr (byRow) {
            Muls(x, x, -1.0f, E);
            PipeBarrier<PIPE_V>();
        }
        Abs(hi, x, E);
        PipeBarrier<PIPE_V>();
        if constexpr (byRow) {
            BinaryRepeatParams p{1, 1, 1, 8, 16, 16};
            Max(work, hi, hi[64], 64, 128, p);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(maxima, work, 64, 128, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            for (int span = E / 2; span > D; span /= 2) {
                Max(hi, hi, hi[span], span);
                PipeBarrier<PIPE_V>();
            }
            Max(maxima, hi, hi[D], D);
        }
        PipeBarrier<PIPE_V>();
        Maxs(maxima, maxima, 1.e-30f, D);
        PipeBarrier<PIPE_V>();
        auto e = maxima.ReinterpretCast<uint32_t>();
        auto a = units.ReinterpretCast<int32_t>(), b = inverseUnits.ReinterpretCast<int32_t>();
        ShiftRight(e, e, uint32_t(23), D);
        PipeBarrier<PIPE_V>();
        Adds(a, maxima.ReinterpretCast<int32_t>(), int32_t(-7), D);
        Duplicate(b, int32_t(254), D);
        PipeBarrier<PIPE_V>();
        Sub(b, b, a, D);
        PipeBarrier<PIPE_V>();
        ShiftLeft(units.ReinterpretCast<uint32_t>(), units.ReinterpretCast<uint32_t>(), uint32_t(23), D);
        ShiftLeft(inverseUnits.ReinterpretCast<uint32_t>(), inverseUnits.ReinterpretCast<uint32_t>(), uint32_t(23), D);
        PipeBarrier<PIPE_V>();
        Scale<byRow>(hi, x, inverseUnits, work);
        PipeBarrier<PIPE_V>();
        // Cast via signed int32 so the integer rounding is observable.
        Cast(hi.ReinterpretCast<int32_t>(), hi, RoundMode::CAST_RINT, E);
        PipeBarrier<PIPE_V>();
        Cast(hi, hi.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, E);
        PipeBarrier<PIPE_ALL>();
        Scale<byRow>(hi, hi, units, work);
        PipeBarrier<PIPE_V>();
        Sub(x, x, hi, E);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dstHi[off], hi, E);
        DataCopy(dstLo[off], x, E);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void Accumulate(GM_ADDR accum, GM_ADDR term, int batch, bool addEye)
{
    constexpr int D = 128;
    constexpr int E = D * D;
    GlobalTensor<float> y, x;
    y.SetGlobalBuffer((__gm__ float *)accum);
    x.SetGlobalBuffer((__gm__ float *)term);
    LocalTensor<float> a(TPosition::VECCALC, 0, E);
    LocalTensor<float> b(TPosition::VECCALC, E * sizeof(float), E);
    for (int j = GetBlockIdx(); j < batch; j += GetBlockNum() * GetSubBlockNum()) {
        const int64_t off = int64_t(j) * E;
        DataCopy(a, y[off], E);
        if (!addEye)
            DataCopy(b, x[off], E);
        PipeBarrier<PIPE_ALL>();
        if (addEye) {
            for (int d = 0; d < D; ++d)
                a.SetValue(d * (D + 1), a.GetValue(d * (D + 1)) + 1.f);
        } else {
            Add(a, a, b, E);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[off], a, E);
        PipeBarrier<PIPE_ALL>();
    }
}
#endif

#if defined(__DAV_CUBE__)
// The correction operates on at most one 128 x 128 matrix per AIC.
__aicore__ inline void CorrectionProduct(GM_ADDR a, GM_ADDR b, GM_ADDR out, int count)
{
    using namespace VdnNewton;
    const int job = GetBlockIdx();
    if (job >= count)
        return;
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
#endif

// Use the same six scratch matrices per AIC as RunFour. The caller's Newton
// solve has completed before entry. VdnVector::Init stores the positive system matrix.
// For video add dX to the estimate. For long text preserve both components
// for separate multiplication by the value Gram.
__aicore__ inline void Refine(GM_ADDR system, GM_ADDR estimate, GM_ADDR workspace, GM_ADDR deltaOut, int batch)
{
    constexpr int D = 128;
    constexpr int64_t bytes = D * D * sizeof(float);
    const int group = GetBlockNum();
    auto mh = workspace;
    auto ml = mh + group * bytes;
    auto xh = ml + group * bytes;
    auto xl = xh + group * bytes;
    auto residual = xl + group * bytes;
    auto temp = residual + group * bytes;
    SyncAll<false>();
    for (int first = 0; first < batch; first += group) {
        int n = batch - first < group ? batch - first : group;
        auto m = system + first * bytes;
        auto x = estimate + first * bytes;
#if defined(__DAV_VEC__)
        SplitMatrix<true>(m, mh, ml, n);
        SplitMatrix<false>(x, xh, xl, n);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        CorrectionProduct(mh, xh, residual, n);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        CorrectionProduct(mh, xl, temp, n);
#else
        Accumulate(residual, residual, n, true);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        Accumulate(residual, temp, n, false);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        CorrectionProduct(ml, x, temp, n);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        Accumulate(residual, temp, n, false);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        CorrectionProduct(x, residual, deltaOut ? deltaOut + first * bytes : temp, n);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        if (!deltaOut)
            Accumulate(x, temp, n, false);
#endif
        SyncAll<false>();
    }
}
} // namespace VdnMath

#endif // FLA_NPU_VDN_FORWARD_MATH_H
