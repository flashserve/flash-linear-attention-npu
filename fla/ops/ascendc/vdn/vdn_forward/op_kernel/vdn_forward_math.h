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
// Each job owns an output rectangle and accumulates the entire K dimension
// in FP32. Two L1 banks each stage up to four L0 steps.
// Independent release events let MTE2 start the next transfer as soon as
// MTE1 consumes a bank, without waiting for the product or the writeback.
template <typename T, bool leftT, bool rightT>
__aicore__ inline void Matrix(GM_ADDR ap, GM_ADDR bp, GM_ADDR cp, int batch, int m, int n, int k, bool ordered = false)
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
    constexpr int side = 128, kStep = 256 / sizeof(T), kPanel = 4 * kStep;
    constexpr int l1Size = side * kPanel, l0Size = side * kStep;
    static_assert(4 * l1Size * sizeof(T) <= Arch::AtlasA2::L1_SIZE);
    static_assert(2 * l0Size * sizeof(T) <= Arch::AtlasA2::L0A_SIZE);
    static_assert(2 * l0Size * sizeof(T) <= Arch::AtlasA2::L0B_SIZE);
    static_assert(2 * side * side * sizeof(float) <= Arch::AtlasA2::L0C_SIZE);

    Arch::Resource<Arch::AtlasA2> resource;
    auto a = resource.l1Buf.template GetBufferByByte<T>(0);
    auto b = resource.l1Buf.template GetBufferByByte<T>(2 * l1Size * sizeof(T));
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
    // Use whole Gram matrices when the batch fills the grid. Smaller
    // batches share a matrix across cores by splitting the output only.
    const int workers = GetBlockNum();
    // Split along N when a full and a half-width operand no longer
    // fit together in L1. FP32 can also divide M for more parallelism.
    const bool project = rightT && k > side;
    const bool stripe = leftT && sizeof(T) == 2 && 2 * batch < workers &&
                        int64_t(side + side / 2) * k * sizeof(T) > Arch::AtlasA2::L1_SIZE;
    const bool narrow = leftT && 4 * batch < workers && (sizeof(T) == 2 ? stripe : k > 2 * kPanel);
    const bool thirds = 3 * batch <= workers && 4 * batch > workers;
    int tileM = rightT ? (project ? 16 : 32) : (stripe || batch >= workers ? side : 64);
    int tileN = rightT ? (project ? 48 : 64) : tileM;
    int step = project ? side : (narrow || stripe ? kStep : kPanel);
    if (narrow) {
        tileN = sizeof(T) == 2 || 16 * batch <= workers ? 16 : 32;
        // If the final L0 step is a half tile, use equal-depth panels.
        // Doubling M and halving N keeps the same job count.
        constexpr int block = 32 / sizeof(T);
        const int alignedK = ((k + block - 1) / block) * block;
        if (tileN == 32 && alignedK % kStep == kStep / 2) {
            tileM = side;
            tileN = 16;
            step = kStep / 2;
        }
    } else if (stripe)
        tileN = thirds ? 48 : 32;
    const int chunks = (k - 1) / step + 1;
    const int mt = (m + tileM - 1) / tileM, nt = (n + tileN - 1) / tileN;
    const int jobs = batch * mt * nt;
    if (GetBlockIdx() >= jobs)
        return;
    for (int i = 0; i < 2; ++i) {
        SetFlag<HardEvent::MTE1_MTE2>(i);
        SetFlag<HardEvent::M_MTE1>(i);
        SetFlag<HardEvent::FIX_M>(i);
    }
    int panel = 0, slot = 0, bank = 0;
    for (int job = GetBlockIdx(); job < jobs; job += workers) {
        const int j = job / (mt * nt), r = (job / nt % mt) * tileM, col = (job % nt) * tileN;
        const uint32_t rows = m - r < tileM ? m - r : tileM;
        const uint32_t cols = n - col < tileN ? n - col : tileN;
        auto acc = c0[bank * side * side];
        // Neighboring rows or columns traverse K in opposite directions.
        // Pair origins are evenly spaced to avoid synchronized weight reads.
        const int groups = project ? mt : (stripe || narrow ? nt : 1);
        const int group = project ? r / tileM : col / tileN;
        const int pairs = groups < 2 ? 1 : groups / 2;
        const bool rotate = !ordered && groups >= 4 && groups <= workers && pairs <= chunks;
        const bool reverse = rotate && (group & 1);
        const int origin = rotate ? chunks / pairs * ((group / 2) % pairs) : 0;
        for (int i = 0; i < chunks; ++i) {
            const int index = origin + (reverse ? chunks - 1 - i : i);
            const int off = (index < chunks ? index : index - chunks) * step;
            const uint32_t count = k - off < step ? k - off : step;
            auto la = AM::template MakeLayout<T>(rows, count);
            auto lb = BM::template MakeLayout<T>(count, cols);
            auto aoff = int64_t(j) * m * k + (leftT ? int64_t(off) * m + r : int64_t(r) * k + off);
            auto boff = int64_t(j) * n * k + (rightT ? int64_t(col) * k + off : int64_t(off) * n + col);
            auto a1 = a[panel * l1Size], b1 = b[panel * l1Size];
            WaitFlag<HardEvent::MTE1_MTE2>(panel);
            inA(a1, aG[aoff], la, LA{rows, count, leftT ? m : k});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            inB(b1, bG[boff], lb, LB{count, cols, rightT ? k : n});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            for (uint32_t p = 0; p < count; p += kStep) {
                const uint32_t depth = count - p < kStep ? count - p : kStep;
                auto left = a0[slot * l0Size], right = b0[slot * l0Size];
                WaitFlag<HardEvent::M_MTE1>(slot);
                loadA(left, a1[la.GetOffset(MatrixCoord{0, p})], AL::template MakeLayout<T>(rows, depth), la);
                if (p == 0)
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                loadB(right, b1[lb.GetOffset(MatrixCoord{p, 0})], BL::template MakeLayout<T>(depth, cols), lb);
                if (p + kStep >= count)
                    SetFlag<HardEvent::MTE1_MTE2>(panel);
                SetFlag<HardEvent::MTE1_M>(slot);
                const bool first = i == 0 && p == 0;
                if (first)
                    WaitFlag<HardEvent::FIX_M>(bank);
                WaitFlag<HardEvent::MTE1_M>(slot);
                // Use a full GEMM fractal for the A2 single-row tail.
                mm(acc, left, right, rows == 1 ? 16 : rows, cols, depth, first, 0);
                SetFlag<HardEvent::M_MTE1>(slot);
                slot ^= 1;
            }
            panel ^= 1;
        }
        auto lc = layout::zN::MakeLayoutInL0C(MakeCoord(rows, cols));
        SetFlag<HardEvent::M_FIX>(bank);
        WaitFlag<HardEvent::M_FIX>(bank);
        save(cG[(int64_t(j) * m + r) * n + col], acc, layout::RowMajor{rows, cols, n}, lc);
        SetFlag<HardEvent::FIX_M>(bank);
        bank ^= 1;
    }
    for (int i = 0; i < 2; ++i) {
        WaitFlag<HardEvent::MTE1_MTE2>(i);
        WaitFlag<HardEvent::M_MTE1>(i);
        WaitFlag<HardEvent::FIX_M>(i);
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Gram(GM_ADDR left, GM_ADDR right, GM_ADDR result, int batch, int tokens, bool ordered = false)
{
    Matrix<T, true, false>(left, right, result, batch, 128, 128, tokens, ordered);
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
        // VdnNewton::Init stores +M for RunFour. Split -M so the residual is I - M X.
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
// solve has completed before entry. VdnNewton::Init stores the positive system matrix.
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
