/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#pragma once
#include "cube.h"

namespace GdnC32Arch22 {
struct Args {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR g;
    GM_ADDR beta;
    GM_ADDR init;
    GM_ADDR cu;
    GM_ADDR o;
    GM_ADDR ht;
    GM_ADDR gc;
    GM_ADDR a;
    GM_ADDR qhat;
    GM_ADDR khat;
    GM_ADDR qr;
    GM_ADDR kr;
    GM_ADDR h;
    GM_ADDR be;
};

template<class T>
__aicore__ inline GlobalTensor<T> View(GM_ADDR addr)
{
    GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(addr));
    return t;
}

template<class T>
__aicore__ inline void ReadRow(LocalTensor<T> dst, GlobalTensor<T> src, int n)
{
    DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{};
    DataCopyPad(dst, src, p, pad);
}

template<class T>
__aicore__ inline void WriteRow(GlobalTensor<T> dst, LocalTensor<T> src, int n)
{
    DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    DataCopyPad(dst, src, p);
}

class Vector : public Exchange {
    // Each AIV owns half of H in FP32. Temporary regions are recycled at
    // stage boundaries, never across a pending GM transfer.
    TBuf<TPosition::VECCALC> storage;
    LocalTensor<float> state, x, y, z, gate, be, eg, decay, rs;
    LocalTensor<BF> narrow;
    uint32_t lane;
    int rows;

    __aicore__ inline void ToFloat(LocalTensor<float> dst, GlobalTensor<BF> src, int n, int capacity)
    {
        Duplicate(dst, 0.0f, capacity);
        DataCopy(narrow, src, n);
        PipeBarrier<PIPE_ALL>();
        Cast(dst, narrow, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Publish(GlobalTensor<BF> dst, LocalTensor<float> src, int n)
    {
        Cast(narrow, src, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst, narrow, n);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ScaleRows(LocalTensor<float> data, LocalTensor<float> factors, int count)
    {
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < count; ++i) {
            Muls(data[i * D], data[i * D], factors.GetValue(i), D);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Normalize(const Args &p, const Meta &t, uint64_t at, bool owner)
    {
        ToFloat(x, View<BF>(lane ? p.k : p.q)[at * D], rows * D, PANEL);
        Mul(y, x, x, PANEL);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(z, y, 64, PANEL / 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < BT; ++i) {
            rs.SetValue(i, z.GetValue(2*i) + z.GetValue(2*i+1) + 1e-6f);
        }
        PipeBarrier<PIPE_ALL>();
        Sqrt(rs, rs, BT);
        Duplicate(z, 1.0f, BT);
        PipeBarrier<PIPE_V>();
        Div(rs, z, rs, BT);
        ScaleRows(x, rs, BT);
        Publish(b[lane ? K : Q], x, PANEL);
        if (owner && t.isOutL2norm) {
            DataCopy(View<BF>(lane ? p.khat : p.qhat)[at * D], narrow, rows * D);
            WriteRow(View<float>(lane ? p.kr : p.qr)[at], rs, rows);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Gates(const Args &p, const Meta &t, uint64_t at)
    {
        ReadRow(gate, View<float>(p.g)[at], rows);
        ReadRow(narrow, View<BF>(p.beta)[at], rows);
        PipeBarrier<PIPE_ALL>();
        Cast(be, narrow, RoundMode::CAST_NONE, BT);
        PipeBarrier<PIPE_V>();
        Muls(be, be, -1.0f, BT);
        PipeBarrier<PIPE_V>();
        Exp(be, be, BT);
        PipeBarrier<PIPE_V>();
        Adds(be, be, 1.0f, BT);
        Duplicate(z, t.allowNegEigval ? 2.0f : 1.0f, BT);
        PipeBarrier<PIPE_V>();
        Div(be, z, be, BT);
        float sum = 0.0f;
        for (int i = 0; i < BT; ++i) {
            if (i < rows) {
                sum += gate.GetValue(i);
            }
            gate.SetValue(i, sum);
        }
        PipeBarrier<PIPE_ALL>();
        Exp(eg, gate, BT);
        Muls(decay, gate, -1.0f, BT);
        PipeBarrier<PIPE_V>();
        Adds(decay, decay, sum, BT);
        PipeBarrier<PIPE_V>();
        Exp(decay, decay, BT);
        PipeBarrier<PIPE_ALL>();
        if (!lane && (t.seqNum & 0x40000000U)) {
            WriteRow(View<float>(p.gc)[at], gate, rows);
        }
        if (!lane && (t.seqNum & 0x10000000U)) {
            WriteRow(View<float>(p.be)[at], be, rows);
        }
        if (lane) {
            ToFloat(x, b[K], PANEL, PANEL);
            Mul(rs, be, eg, BT);
            ScaleRows(x, rs, BT);
            Publish(b[KB], x, PANEL);
        } else {
            ToFloat(x, View<BF>(p.v)[at * D], rows * D, PANEL);
            ScaleRows(x, be, BT);
            Publish(b[VB], x, PANEL);
        }
    }

    __aicore__ inline void Coefficients(const Args &p, const Meta &t, uint64_t at)
    {
        DataCopy(x, f[lane ? QK : KK], SQUARE);
        Duplicate(y, 0.0f, SQUARE);
        PipeBarrier<PIPE_ALL>();
        Muls(z, gate, -1.0f, BT);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < rows; ++i) {
            const int valid = i + lane;
            if (valid > 0) {
                Adds(y[i*BT], z, gate.GetValue(i), valid);
            }
        }
        PipeBarrier<PIPE_V>();
        Exp(y, y, SQUARE);
        PipeBarrier<PIPE_V>();
        Mul(x, x, y, SQUARE);
        Duplicate(y, 0.0f, SQUARE);
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < rows; ++i) {
            if (lane) {
                Muls(y[i*BT], x[i*BT], 1.0f, i+1);
            } else {
                // Inverse of I + strictly lower L, computed in FP32.
                y.SetValue(i*BT+i, 1.0f);
                PipeBarrier<PIPE_ALL>();
                float factor = -be.GetValue(i);
                for (int j = 0; j < i; ++j) {
                    Axpy(y[i*BT], y[j*BT], factor * x.GetValue(i*BT+j), BT);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        Publish(b[lane ? ATTN : INV], y, SQUARE);
        if (!lane && (t.seqNum & 0x40000000U)) {
            DataCopyParams copy{static_cast<uint16_t>(rows), static_cast<uint16_t>(t.chunkSize / 16),
                                static_cast<uint16_t>((BT - t.chunkSize) / 16), 0};
            DataCopy(View<BF>(p.a)[at * t.chunkSize], narrow, copy);
            // The next independent tile can immediately reuse narrow for its input.
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Residual()
    {
        constexpr int count = PANEL / 2;
        int start = lane * count;
        ToFloat(x, b[U+start], count, count);
        DataCopy(y, f[WH+start], count);
        PipeBarrier<PIPE_ALL>();
        Sub(x, x, y, count);
        PipeBarrier<PIPE_V>();
        Publish(b[VN+start], x, count);
        ScaleRows(x, decay[lane * (BT/2)], BT/2);
        Publish(b[VD+start], x, count);
    }

    __aicore__ inline void Output(const Args &p, const Meta &t, uint64_t out)
    {
        int start = lane * (BT/2);
        if (start >= rows) {
            return;
        }
        int count = rows-start < BT/2 ? rows-start : BT/2;
        DataCopy(x, f[QH+start*D], PANEL/2);
        DataCopy(y, f[AV+start*D], PANEL/2);
        ScaleRows(x, eg[start], count);
        Add(z, x, y, count * D);
        PipeBarrier<PIPE_V>();
        Muls(z, z, t.scale, count*D);
        PipeBarrier<PIPE_V>();
        Cast(narrow, z, RoundMode::CAST_RINT, count*D);
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < count; ++i) {
            DataCopy(View<BF>(p.o)[(out + static_cast<uint64_t>(i+start)*t.HV)*D], narrow[i*D], D);
        }
        PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void Setup(TPipe &pipe)
    {
        lane = GetSubBlockIdx();
        pipe.InitBuffer(storage, 120*1024);
        state = storage.Get<float>();
        x = state[STATE/2];
        y = x[STATE/2];
        z = y[PANEL];
        gate = z[PANEL];
        be = gate[BT];
        eg = be[BT];
        decay = eg[BT];
        rs = decay[BT];
        narrow = storage.Get<BF>()[52*1024];
    }

    __aicore__ inline void Begin(const Args &p, const Meta &t, uint64_t task)
    {
        uint64_t offset = task*STATE + lane*STATE/2;
        if (!t.hasInitial) {
            Duplicate(state, 0.0f, STATE/2);
        } else if (t.initialFp32) {
            DataCopy(state, View<float>(p.init)[offset], STATE/2);
        } else {
            ToFloat(state, View<BF>(p.init)[offset], STATE/2, STATE/2);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Snapshot(const Args &p, const Meta &t, uint64_t snapshot)
    {
        Publish(b[H+lane*STATE/2], state, STATE/2);
        if (t.seqNum & 0x20000000U) {
            DataCopy(View<BF>(p.h)[snapshot*STATE + lane*STATE/2], narrow, STATE/2);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Prepare(const Args &p, const Meta &t, uint64_t at, uint64_t keyAt,
                                  int valid, bool owner, bool window)
    {
        rows = valid;
        Normalize(p, t, keyAt, owner);
        Gates(p, t, at);
        if (window && !lane) {
            DataCopy(f[EG], eg, BT);
            DataCopy(f[DECAY], decay, BT);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
        CrossCoreWaitFlag(1);
        Coefficients(p, t, at);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(2);
    }

    __aicore__ inline void Project(const Args &p, const Meta &t, uint64_t out, int valid)
    {
        rows = valid;
        DataCopy(eg, f[EG], BT);
        CrossCoreWaitFlag(5);
        Output(p, t, out);
    }

    template<bool Window>
    __aicore__ inline void Recur(const Args &p, const Meta &t, uint64_t out, int valid)
    {
        rows = valid;
        if constexpr (Window) {
            CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
            DataCopy(decay, f[DECAY], BT);
            DataCopy(eg, f[EG], BT);
        }
        CrossCoreWaitFlag(3);
        Residual();
        CrossCoreSetFlag<0x2, PIPE_MTE3>(4);
        if constexpr (!Window) {
            CrossCoreWaitFlag(5);
            Output(p, t, out);
        }
        CrossCoreWaitFlag(6);
        DataCopy(x, f[DH+lane*STATE/2], STATE/2);
        Muls(state, state, eg.GetValue(rows-1), STATE/2);
        PipeBarrier<PIPE_ALL>();
        Add(state, state, x, STATE/2);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Finish(const Args &p, const Meta &t, uint64_t task)
    {
        uint64_t offset = task*STATE + lane*STATE/2;
        if (t.finalFp32) {
            DataCopy(View<float>(p.ht)[offset], state, STATE/2);
        } else {
            Publish(View<BF>(p.ht)[offset], state, STATE/2);
        }
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace GdnC32Arch22
