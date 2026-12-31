// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_NEWTON_VECTOR_H
#define VDN_NEWTON_VECTOR_H

#include "../vdn_forward_struct.h"
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "catlass/arch/resource.hpp"

namespace VDN {

namespace Newton {
using namespace Catlass;

class VectorPhases {
public:
    CATLASS_DEVICE explicit VectorPhases(Arch::Resource<Arch::AtlasA2> &resource)
        : residentEye_(resource.ubBuf.template GetBufferByByte<float>(0)),
          input_(resource.ubBuf.template GetBufferByByte<float>(MATRIX_BYTES)),
          residual_(resource.ubBuf.template GetBufferByByte<float>(2 * MATRIX_BYTES))
    {
        static_assert(MATRIX_BYTES + 2 * MATRIX_BYTES <= Arch::AtlasA2::UB_SIZE,
                      "Resident eye plus two whole-matrix regions must fit the UB reservation");
    }

    // Reuse 2I for all Newton iterations in this solve.
    CATLASS_DEVICE void LoadEye(AscendC::GlobalTensor<float> eye)
    {
        AscendC::DataCopy(residentEye_, eye[0], ELEMENTS);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
    }

    CATLASS_DEVICE void UpdateResidual(AscendC::GlobalTensor<float> scratch)
    {
        const unsigned part = AscendC::GetSubBlockIdx() * TILE_ELEMENTS;
        AscendC::DataCopy(input_, scratch[part], TILE_ELEMENTS);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::Sub(residual_, residentEye_[part], input_, TILE_ELEMENTS);
        AscendC::PipeBarrier<PIPE_V>(); // R=r32(positive-two-eye - P)
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::DataCopy(scratch[part], residual_, TILE_ELEMENTS);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    AscendC::LocalTensor<float> residentEye_;
    AscendC::LocalTensor<float> input_, residual_;
};

#if defined(__DAV_VEC__)
using namespace AscendC;

// TransDataTo5HD reads 16 source rows and writes two 32-byte blocks per
// output row for FP32. Eight repeats cover all columns of a 64x64 quadrant.
__aicore__ inline void TransposeQuadrant(const LocalTensor<float> &dst, const LocalTensor<float> &src)
{
    constexpr uint32_t side = 64, rows = 16, block = 32 / sizeof(float);
    uint64_t srcList[rows], dstList[rows];
    const uint64_t srcBase = reinterpret_cast<uint64_t>(src.GetPhyAddr());
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
    TransDataTo5HDParams params{false, false, side / block, side, 1};
    for (uint32_t row = 0; row < side; row += rows) {
        for (uint32_t i = 0; i < rows; ++i) {
            srcList[i] = srcBase + (row + i) * side * sizeof(float);
            dstList[i] = dstBase + (row + (i / 2) * side + (i % 2) * block) * sizeof(float);
        }
        TransDataTo5HD<float>(dstList, srcList, params);
    }
}

// Workers assigned to one quadrant stride through matrices independently.
__aicore__ inline void InitQuadrant(int quadrant, int firstMatrix, int groups, GM_ADDR gram, GM_ADDR system,
                                    GM_ADDR first, GM_ADDR eye, int matrices, float twiceScale,
                                    float negativeScaleSquared)
{
    constexpr int dim = 128, side = dim / 2, elements = side * side;
    const int row = (quadrant / 2) * side;
    const int col = (quadrant % 2) * side;
    const int tile = row * dim + col, mirror = col * dim + row;
    const DataCopyParams load{side, side / 8, (dim - side) / 8, 0};
    const DataCopyParams store{side, side / 8, 0, (dim - side) / 8};
    GlobalTensor<float> input, output, initial, identity;
    input.SetGlobalBuffer((__gm__ float *)gram);
    output.SetGlobalBuffer((__gm__ float *)system);
    identity.SetGlobalBuffer((__gm__ float *)eye);
    if (first != nullptr) {
        initial.SetGlobalBuffer((__gm__ float *)first);
    }

    // UB: identity, scaled identity, shared transpose scratch and two pairs
    // of input/output tiles. A bank is reusable once both stores complete.
    LocalTensor<float> ub(TPosition::VECCALC, 0, 7 * elements);
    auto unit = ub, scaledUnit = ub[elements], transposed = ub[2 * elements];
    if (row == col) {
        DataCopy(unit, identity[tile], load);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    } else {
        Duplicate(unit, 0.f, elements);
        PipeBarrier<PIPE_V>();
    }
    if (first != nullptr) {
        Muls(scaledUnit, unit, twiceScale, elements);
    }

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    int bank = 0;
    for (int j = firstMatrix; j < matrices; j += groups) {
        const int64_t base = int64_t(j) * dim * dim;
        auto m = ub[(3 + 2 * bank) * elements];
        auto x = ub[(4 + 2 * bank) * elements];
        WaitFlag<HardEvent::MTE3_MTE2>(bank);
        DataCopy(m, input[base + tile], load);
        if (row != col) {
            DataCopy(x, input[base + mirror], load);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // M = (G + G^T) / 2 + I. Keep the two products for X1 separate
        // so each receives its own FP32 rounding before the addition.
        TransposeQuadrant(transposed, row == col ? m : x);
        PipeBarrier<PIPE_V>();
        Add(m, m, transposed, elements);
        PipeBarrier<PIPE_V>();
        Muls(m, m, 0.5f, elements);
        PipeBarrier<PIPE_V>();
        Add(m, m, unit, elements);
        PipeBarrier<PIPE_V>();
        if (first != nullptr) {
            Muls(x, m, negativeScaleSquared, elements);
            PipeBarrier<PIPE_V>();
            Add(x, scaledUnit, x, elements);
        }
        // Preserve the system matrix's signed-zero convention.
        Muls(m, m, -1.f, elements);
        PipeBarrier<PIPE_V>();
        Adds(m, m, 0.f, elements);
        PipeBarrier<PIPE_V>();
        Muls(m, m, -1.f, elements);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output[base + tile], m, store);
        if (first != nullptr) {
            DataCopy(initial[base + tile], x, store);
        }
        SetFlag<HardEvent::MTE3_MTE2>(bank);
        bank ^= 1;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void Init(GM_ADDR gram, GM_ADDR system, GM_ADDR first, GM_ADDR eye, int matrices, float twiceScale,
                            float negativeScaleSquared)
{
    const int worker = GetBlockIdx();
    const int workers = GetBlockNum() * GetSubBlockNum();
    const int firstMatrix = worker / 4;
    if (firstMatrix >= matrices) {
        return;
    }
    // Each full group owns four quadrants. With fewer than four AIVs a
    // worker finishes its first quadrant before reusing UB for the next.
    const int lanes = workers < 4 ? workers : 4;
    for (int q = worker % lanes; q < 4; q += lanes) {
        const int groups = (workers + lanes - 1 - q % lanes) / lanes;
        InitQuadrant(q, firstMatrix, groups, gram, system, first, eye, matrices, twiceScale, negativeScaleSquared);
    }
}

// The text solve sets its own initial iterate to textScale * I.
__aicore__ inline void InitText(ForwardContext ctx)
{
    Init(ctx.buffers[GramA], ctx.buffers[SystemMatrix], nullptr, ctx.buffers[Eye], ctx.heads, 0.f, 0.f);
}

__aicore__ inline void InitVideo(ForwardContext ctx)
{
    Init(ctx.buffers[GramA], ctx.buffers[SystemMatrix], ctx.buffers[First], ctx.buffers[Eye], ctx.frames * ctx.heads,
         ctx.twiceScale, ctx.negativeScaleSquared);
}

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
        // Newton::Init stores +M for RunFour. Split -M so the residual is I - M X.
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
        if (!addEye) {
            DataCopy(b, x[off], E);
        }
        PipeBarrier<PIPE_ALL>();
        if (addEye) {
            for (int d = 0; d < D; ++d) {
                a.SetValue(d * (D + 1), a.GetValue(d * (D + 1)) + 1.f);
            }
        } else {
            Add(a, a, b, E);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[off], a, E);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void StoreTransitions(const ForwardContext &ctx)
{
    constexpr int E = ELEMENTS;
    const int frames = ctx.frames, heads = ctx.heads;
    auto transition = ctx.buffers[Trans], alpha = ctx.buffers[Alpha], inv = ctx.buffers[Inv];
    AscendC::GlobalTensor<float> A, M, T;
    A.SetGlobalBuffer((__gm__ float *)alpha);
    M.SetGlobalBuffer((__gm__ float *)inv);
    T.SetGlobalBuffer((__gm__ float *)transition);
    AscendC::LocalTensor<float> ub(AscendC::TPosition::VECCALC, 0, 2 * E + 128);
    auto sc = ub[2 * E];
    // RunFour signals group completion after the owner stores its inverses.
    // Its two vector workers alternate matrices belonging to that same owner.
    const int cores = GetBlockNum();
    const int subblocks = GetSubBlockNum();
    const int owner = GetBlockIdx() / subblocks;
    const int first = owner + GetSubBlockIdx() * cores;
    for (int j = first; j < frames * heads; j += cores * subblocks) {
        int64_t off = int64_t(j) * E;
        DataCopy(ub, M[off], E);
        DataCopy(sc, A[j * 128], 128);
        PipeBarrier<PIPE_ALL>();
        for (int c = 0; c < 16; ++c) {
            Brcb(ub[E + c * 8], sc, 16, {16, 128});
        }
        PipeBarrier<PIPE_V>();
        Mul(ub, ub, ub[E], E);
        PipeBarrier<PIPE_ALL>();
        DataCopy(T[off], ub, E);
        PipeBarrier<PIPE_ALL>();
    }
}
#endif
} // namespace Newton

} // namespace VDN

#endif // VDN_NEWTON_VECTOR_H
