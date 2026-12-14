/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#pragma once
#include "vector.h"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace GdnC32Arch22::Training {
using Tile = LocalTensor<float>;
using GM = GlobalTensor<float>;
using Tag = Catlass::Arch::AtlasA2;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
constexpr int N = BT * BT;
enum Panel { QUERY, KEY, OLD, KKT, QKT, KH, QH0, INVERSE, RHS, SCORE, DELTA, LOCAL, WEIGHTED, UPDATE, COUNT };
static_assert(COUNT * N * sizeof(float) <= GDN_C32_FP32_SCRATCH_BYTES);

// All products have shape 32 x 32. Transposition is encoded in the input
// layout so the K panel can be reused without a vector transpose.
class Products {
    TBuf<TPosition::A1> a1, b1;
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> c;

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
    __aicore__ inline void Step(GM w)
    {
        CrossCoreWaitFlag(0);
        Dot<Row, Col>(w[KEY*N], w[KEY*N], w[KKT*N]);
        Dot<Row, Col>(w[QUERY*N], w[KEY*N], w[QKT*N]);
        CrossCoreSetFlag<0x2, PIPE_FIX>(1);
        Dot(w[KEY*N], w[OLD*N], w[KH*N]);
        Dot(w[QUERY*N], w[OLD*N], w[QH0*N]);
        CrossCoreSetFlag<0x2, PIPE_FIX>(2);
        CrossCoreWaitFlag(3);
        Dot(w[INVERSE*N], w[RHS*N], w[DELTA*N]);
        CrossCoreSetFlag<0x2, PIPE_FIX>(4);
        Dot(w[SCORE*N], w[DELTA*N], w[LOCAL*N]);
        CrossCoreWaitFlag(5);
        Dot<Col>(w[KEY*N], w[WEIGHTED*N], w[UPDATE*N]);
        CrossCoreSetFlag<0x2, PIPE_FIX>(6);
    }
};

class Recurrence {
    TBuf<TPosition::VECCALC> buf;
    Tile state, x, y, z, gate, beta, eg, decay;
    uint32_t lane;

    __aicore__ inline void Load(Tile dst, GM src, int rows)
    {
        Duplicate(dst, 0.0f, N);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst, src, rows*BT);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Scale(Tile dst, Tile factors, int rows)
    {
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < rows; ++i) {
            Muls(dst[i*BT], dst[i*BT], factors.GetValue(i), BT);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Coefficients(const Args &p, GM w, uint64_t at, int rows, bool save)
    {
        ReadRow(gate, View<float>(p.g)[at], rows);
        ReadRow(beta, View<float>(p.beta)[at], rows);
        PipeBarrier<PIPE_ALL>();
        float sum = 0.0f;
        for (int i = 0; i < BT; ++i) {
            if (i < rows) {
                sum += gate.GetValue(i);
            }
            gate.SetValue(i, sum);
        }
        PipeBarrier<PIPE_ALL>();
        if (!lane && save) {
            WriteRow(View<float>(p.gc)[at], gate, rows);
        }
        Exp(eg, gate, BT);
        Muls(decay, gate, -1.0f, BT);
        Duplicate(y, 0.0f, N);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < rows; ++i) {
            Adds(y[i*BT], decay, gate.GetValue(i), BT);
        }
        Adds(decay, decay, sum, BT);
        PipeBarrier<PIPE_V>();
        Exp(decay, decay, BT);
        Exp(y, y, N);
        CrossCoreWaitFlag(1);
        DataCopy(x, w[(lane ? QKT : KKT)*N], N);
        PipeBarrier<PIPE_ALL>();
        Mul(x, x, y, N);
        Duplicate(y, 0.0f, N);
        PipeBarrier<PIPE_ALL>();
        // Lane 0 solves the unit lower triangular system. Lane 1 forms
        // the causal score matrix, retaining the diagonal.
        for (int i = 0; i < rows; ++i) {
            if (lane) {
                Muls(y[i*BT], x[i*BT], 1.0f, i+1);
            } else {
                y.SetValue(i*BT+i, 1.0f);
                PipeBarrier<PIPE_ALL>();
                float factor = -beta.GetValue(i);
                for (int j = 0; j < i; ++j) {
                    Axpy(y[i*BT], y[j*BT], factor*x.GetValue(i*BT+j), BT);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(w[(lane ? SCORE : INVERSE)*N], y, N);
        if (!lane && save) {
            DataCopy(View<float>(p.a)[at*BT], y, rows*BT);
        }
        PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void Setup(TPipe &pipe)
    {
        lane = GetSubBlockIdx();
        pipe.InitBuffer(buf, (4*N + 4*BT)*sizeof(float));
        state = buf.Get<float>();
        x = state[N];
        y = x[N];
        z = y[N];
        gate = z[N];
        beta = gate[BT];
        eg = beta[BT];
        decay = eg[BT];
    }

    __aicore__ inline void Begin(const Args &p, const Meta &t, uint64_t task)
    {
        if (!lane) {
            if (t.hasInitial) {
                DataCopy(state, View<float>(p.init)[task*N], N);
            } else {
                Duplicate(state, 0.0f, N);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Step(const Args &p, const Meta &t, GM w, uint64_t at, uint64_t qAt,
                               uint64_t out, int rows)
    {
        Load(x, View<float>(lane ? p.q : p.k)[qAt*BT], rows);
        DataCopy(w[(lane ? QUERY : KEY)*N], x, N);
        if (!lane) {
            DataCopy(w[OLD*N], state, N);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
        Coefficients(p, w, at, rows, t.seqNum & 0x40000000U);
        CrossCoreWaitFlag(2);
        DataCopy(x, w[(lane ? QH0 : KH)*N], N);
        Scale(x, eg, rows);
        if (!lane) {
            Load(y, View<float>(p.v)[at*BT], rows);
            Sub(y, y, x, N);
            Scale(y, beta, rows);
            DataCopy(w[RHS*N], y, N);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(3);
        CrossCoreWaitFlag(4);
        if (lane) {
            DataCopy(y, w[DELTA*N], N);
            Scale(y, decay, rows);
            DataCopy(w[WEIGHTED*N], y, N);
        } else {
            Muls(state, state, eg.GetValue(rows-1), N);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(5);
        CrossCoreWaitFlag(6);
        DataCopy(y, w[(lane ? LOCAL : UPDATE)*N], N);
        PipeBarrier<PIPE_ALL>();
        if (lane) {
            Add(z, x, y, N);
            PipeBarrier<PIPE_V>();
            Muls(z, z, t.scale, N);
            PipeBarrier<PIPE_ALL>();
            for (int i = 0; i < rows; ++i) {
                DataCopy(View<float>(p.o)[(out + i*t.HV)*BT], z[i*BT], BT);
            }
        } else {
            Add(state, state, y, N);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Finish(const Args &p, uint64_t task)
    {
        if (!lane) {
            DataCopy(View<float>(p.ht)[task*N], state, N);
            PipeBarrier<PIPE_ALL>();
        }
    }
};

__aicore__ inline void Run(const Args &p, const Meta &t, GM_ADDR ws)
{
    TPipe pipe;
    Products cube;
    Recurrence vec;
    uint32_t core = GetBlockIdx();
    if ASCEND_IS_AIV {
        core /= GetSubBlockNum();
        vec.Setup(pipe);
    }
    if ASCEND_IS_AIC {
        cube.Setup(pipe);
    }
    GM w = View<float>(ws + core*GDN_C32_FP32_SCRATCH_BYTES);
    for (uint64_t task = core; task < static_cast<uint64_t>(t.B)*t.HV; task += t.coreNum) {
        if ASCEND_IS_AIV {
            vec.Begin(p, t, task);
        }
        for (uint64_t i = 0; i < t.T; i += BT) {
            if ASCEND_IS_AIC {
                cube.Step(w);
            }
            if ASCEND_IS_AIV {
                vec.Step(p, t, w, task*t.T+i, task/(t.HV/t.HK)*t.T+i, (task/t.HV*t.T+i)*t.HV+task%t.HV,
                         t.T-i < BT ? t.T-i : BT);
            }
        }
        if ASCEND_IS_AIV {
            vec.Finish(p, task);
        }
    }
}
} // namespace GdnC32Arch22::Training
