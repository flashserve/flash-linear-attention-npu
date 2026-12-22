// Copyright (c) 2026 Tianjin University, Ltd.
// Licensed under the BSD 3-Clause License.
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "chunk_gdn_bwd_c32_struct.h"
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif
#include "kernel_utils/tile/gdn_c32_products.h"

namespace GdnBwd32 {
using namespace AscendC;
using namespace GdnC32Math;
using GdnC32Math::BT;
using Tile = LocalTensor<float>;
using Meta = ChunkGdnBwdC32Tiling;

enum Slot {
    Q, K, A, DO, DH, KH, RHS, FU, UPDATE, QK, KK, S, M, KDH, QH, DS, MU, STDO, DU, DY, DV, DM,
    EDO, EDV, Z, P, DQ1, DQ2, DK1, DK2, DK3, DK4, DK5, DH1, DH2, SU, END
};
static_assert(END + 2 <= GDN_BWD32_TILES);

struct Args {
    using Address = GM_ADDR;
    Address q, k, v, g, beta, a, dO, h0, dht, dq, dk, dv, db, dg, dh0;
};

__aicore__ inline GM View(GM_ADDR addr)
{
    GM t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(addr));
    return t;
}

// The cube receives one signal per vector pair and publishes only after FIX.
class Cube : public Products {
    __aicore__ inline void Ready()
    {
        CrossCoreSetFlag<0x2, PIPE_FIX>(1);
    }
public:
    // Prepare independent affine maps H' = F H + B and dH = F^T dH' + D.
    __aicore__ inline void Prepare(GM w, GM maps)
    {
        CrossCoreWaitFlag(0);
        Dot<Row, Col>(w[Q*N], w[K*N], w[QK*N]);
        Dot(w[A*N], w[RHS*N], w[KH*N]);
        Dot(w[A*N], w[DV*N], w[MU*N]);
        Dot<Col>(w[Q*N], w[EDO*N], w[DH1*N]);
        Ready();
        CrossCoreWaitFlag(0);
        Dot<Col>(w[S*N], w[DO*N], w[STDO*N]);
        Dot<Col>(w[A*N], w[STDO*N], w[DY*N]);
        Dot<Col>(w[FU*N], w[KH*N], w[UPDATE*N]);
        Dot<Col>(w[FU*N], w[MU*N], maps[N]);
        Ready();
        CrossCoreWaitFlag(0);
        Dot<Col>(w[RHS*N], w[DY*N], w[DH2*N]);
        Ready();
    }

    __aicore__ inline void Scan(GM w, GM f, GM src, bool backward)
    {
        if (backward) {
            Dot<Col>(f, src, w[UPDATE*N]);
        } else {
            Dot(f, src, w[UPDATE*N]);
        }
        Ready();
        CrossCoreWaitFlag(0);
    }

    __aicore__ inline void Replay(GM w, GM h, GM u)
    {
        CrossCoreWaitFlag(0);
        Dot(w[K*N], h, w[KH*N]);
        Ready();
        CrossCoreWaitFlag(0);
        Dot(w[A*N], w[RHS*N], u);
        Ready();
        CrossCoreWaitFlag(0);
        Dot<Col>(w[K*N], w[FU*N], w[UPDATE*N]);
        Ready();
    }

    __aicore__ inline void Reverse(GM w, GM h, GM u)
    {
        CrossCoreWaitFlag(0);
        Dot<Row, Col>(w[Q*N], w[K*N], w[QK*N]);
        Dot<Row, Col>(w[K*N], w[K*N], w[KK*N]);
        Ready();
        Dot(w[K*N], w[DH*N], w[KDH*N]);
        Dot(w[Q*N], h, w[QH*N]);
        Dot(w[K*N], h, w[KH*N]);
        Dot<Row, Col>(w[DO*N], u, w[DS*N]);
        CrossCoreWaitFlag(0);
        Dot(w[M*N], u, w[MU*N]);
        Dot<Col>(w[S*N], w[DO*N], w[STDO*N]);
        Dot(w[S*N], u, w[SU*N]);
        Ready();
        CrossCoreWaitFlag(0);
        Dot<Col>(w[A*N], w[DU*N], w[DY*N]);
        Ready();
        CrossCoreWaitFlag(0);
        Dot<Row, Col>(w[DV*N], u, w[DM*N]);
        Ready();
        CrossCoreWaitFlag(0);
        Dot<Row, Col>(w[EDO*N], h, w[DQ1*N]);
        Dot(w[Z*N], w[K*N], w[DQ2*N]);
        Dot<Row, Col>(w[FU*N], w[DH*N], w[DK1*N]);
        Dot<Row, Col>(w[EDV*N], h, w[DK2*N]);
        Dot<Col>(w[Z*N], w[Q*N], w[DK3*N]);
        Dot(w[P*N], w[K*N], w[DK4*N]);
        Dot<Col>(w[P*N], w[K*N], w[DK5*N]);
        Dot<Col>(w[Q*N], w[EDO*N], w[DH1*N]);
        Dot<Col>(w[K*N], w[EDV*N], w[DH2*N]);
        Ready();
    }
};

class Vector {
    TBuf<TPosition::VECCALC> storage;
    Tile history, state, dh, x, y, z, tmp, mask, v, dout, eg, decay, beta, prefix, sums, db, dg;
    uint32_t lane;
    int rows;
    uint32_t chunk;

    __aicore__ inline void Exchange()
    {
        CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
        CrossCoreWaitFlag(1);
    }

    __aicore__ inline void Load(Tile dst, GM src, int count = N)
    {
        PipeBarrier<PIPE_ALL>();
        if (count < N) {
            Duplicate(dst, 0.0f, N);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(dst, src, count);
        PipeBarrier<PIPE_ALL>();
    }

    // Public A is compact. Expand each row into the fixed 32-column Cube panel.
    __aicore__ inline void LoadInverse(const Args &p, uint64_t at)
    {
        if (chunk == BT) {
            Load(x, View(p.a)[at*BT], rows*BT);
            return;
        }
        PipeBarrier<PIPE_ALL>();
        Duplicate(x, 0.0f, N);
        PipeBarrier<PIPE_ALL>();
        DataCopyParams copy{static_cast<uint16_t>(rows), 2, 0, 2};
        DataCopy(x, View(p.a)[at*chunk], copy);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Save(GM dst, Tile src, int count = N)
    {
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst, src, count);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ReadRow(Tile dst, GM src)
    {
        Duplicate(dst, 0.0f, BT);
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams p{1, static_cast<uint32_t>(rows*sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{};
        DataCopyPad(dst, src, p, pad);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void WriteRow(GM dst, Tile src)
    {
        DataCopyExtParams p{1, static_cast<uint32_t>(rows*sizeof(float)), 0, 0, 0};
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(dst, src, p);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Scale(Tile data, Tile factors)
    {
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < rows; ++i) {
            Muls(data[i*BT], data[i*BT], factors.GetValue(i), BT);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Gates(const Args &p, uint64_t at)
    {
        ReadRow(prefix, View(p.g)[at]);
        ReadRow(beta, View(p.beta)[at]);
        Exp(eg, prefix, BT);
        Muls(decay, prefix, -1.0f, BT);
        PipeBarrier<PIPE_V>();
        Adds(decay, decay, prefix.GetValue(rows-1), BT);
        PipeBarrier<PIPE_V>();
        Exp(decay, decay, BT);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RowDot(Tile dst, Tile a, Tile b)
    {
        Mul(tmp, a, b, N);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, tmp, BT, BT, 1, 1, 4);
        PipeBarrier<PIPE_ALL>();
    }

    // Lane 0 reconstructs chunk boundary states, lane 1 stages K and scales U.
    __aicore__ inline void Replay(const Args &p, GM w, GM h, GM u, uint64_t at, uint64_t key)
    {
        Gates(p, at);
        if (!lane) {
            Save(h, state);
            LoadInverse(p, at);
            Save(w[A*N], x);
        } else {
            Load(x, View(p.k)[key*BT], rows*BT);
            Save(w[K*N], x);
        }
        Exchange();
        if (!lane) {
            Load(x, w[KH*N]);
            Scale(x, eg);
            Load(y, View(p.v)[at*BT], rows*BT);
            Sub(y, y, x, N);
            Scale(y, beta);
            Save(w[RHS*N], y);
        }
        Exchange();
        if (lane) {
            Load(x, u);
            Scale(x, decay);
            Save(w[FU*N], x);
        }
        Exchange();
        if (!lane) {
            Load(x, w[UPDATE*N]);
            Muls(state, state, eg.GetValue(rows-1), N);
            PipeBarrier<PIPE_V>();
            Add(state, state, x, N);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // Build R_ij = exp(c_i-c_j) only on the causal part. M excludes its diagonal.
    __aicore__ inline void Scores(GM w)
    {
        Muls(x, prefix, -1.0f, BT);
        Duplicate(y, 0.0f, N);
        Duplicate(mask, 0.0f, N);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < rows; ++i) {
            Adds(y[i*BT], x, prefix.GetValue(i), BT);
        }
        PipeBarrier<PIPE_V>();
        Exp(y, y, N);
        PipeBarrier<PIPE_V>();
        for (int i = lane; i < rows; ++i) {
            Muls(mask[i*BT], y[i*BT], 1.0f, i+1-lane);
        }
        Load(x, w[(lane ? KK : QK)*N]);
        Mul(x, x, mask, N);
        Save(w[(lane ? M : S)*N], x);
    }

    // Only used when the reverse sum loses most of its significant bits.
    // Rebuild H before each update from the same K and U as the Cube replay.
    // state and v are dead after the fast estimate, so reuse them for Q and K.
    __aicore__ inline void DirectGateGradient(GM w, GM h, GM u)
    {
        Load(v, w[K*N]);
        Load(state, w[Q*N]);
        Load(z, u);
        Load(history, h);
        for (int i = 0; i < rows; ++i) {
            const float factor = i == 0 ? eg.GetValue(0) : mask.GetValue(i*BT+i-1);
            db.SetValue(i, factor);
            if (i+1 == rows) {
                break;
            }
            for (int j = 0; j < BT; ++j) {
                Muls(y[j*BT], z[i*BT], v.GetValue(i*BT+j), BT);
            }
            Muls(history[(i+1)*N], history[i*N], factor, N);
            PipeBarrier<PIPE_V>();
            Add(history[(i+1)*N], history[(i+1)*N], y, N);
            PipeBarrier<PIPE_V>();
        }
        Muls(x, dh, 1.0f, N);
        PipeBarrier<PIPE_ALL>();
        for (int i = rows-1; i >= 0; --i) {
            // D = dH + q outer scaled_do. Reduce K^T D along the key axis.
            for (int j = 0; j < BT; ++j) {
                Muls(y[j*BT], dout[i*BT], state.GetValue(i*BT+j), BT);
            }
            PipeBarrier<PIPE_V>();
            Add(x, x, y, N);
            PipeBarrier<PIPE_V>();
            for (int j = 0; j < BT; ++j) {
                Muls(y[j*BT], x[j*BT], v.GetValue(i*BT+j), BT);
            }
            for (int n = N/2; n >= BT; n /= 2) {
                PipeBarrier<PIPE_V>();
                Add(y, y, y[n], n);
            }
            PipeBarrier<PIPE_V>();
            // dH_prev = exp(g) (I - beta K K^T) D. Project before scaling.
            const float b = beta.GetValue(i);
            for (int j = 0; j < BT; ++j) {
                Muls(z[j*BT], y, v.GetValue(i*BT+j), BT);
            }
            PipeBarrier<PIPE_V>();
            // Keep the small residual (1-beta) instead of rounding beta*D
            // before subtracting it from an almost identical D.
            if (b > 0.5f) {
                Sub(x, x, z, N);
                PipeBarrier<PIPE_V>();
                Muls(z, z, 1.0f-b, N);
                PipeBarrier<PIPE_V>();
                Add(x, x, z, N);
            } else {
                Muls(z, z, b, N);
                PipeBarrier<PIPE_V>();
                Sub(x, x, z, N);
            }
            PipeBarrier<PIPE_V>();
            Muls(x, x, db.GetValue(i), N);
            PipeBarrier<PIPE_V>();
            RowDot(sums, x, history[i*N]);
            float dot = 0.0f;
            for (int j = 0; j < BT; ++j) {
                dot += sums.GetValue(j);
            }
            dg.SetValue(i, dot);
        }
    }

    // dG_t = <dH_t,H_t> - <dV_t,V_t>. Including the output contribution
    // in dH_t gives a reverse prefix over <dO,O> - <dV,V>.
    __aicore__ inline void GateGradient(const Args &p, GM w, GM h, GM u, uint64_t at)
    {
        // Anchor the reverse sum to <H_end, dH_end> for this chunk.
        // Propagating cancellation error across all chunks biases early tokens.
        RowDot(sums, state, dh);
        float carry = 0.0f;
        for (int i = 0; i < BT; ++i) {
            carry += sums.GetValue(i);
        }
        Load(x, w[QH*N]);
        Scale(x, eg);
        Load(y, w[SU*N]);
        Add(x, x, y, N);
        PipeBarrier<PIPE_V>();
        RowDot(sums, x, dout);
        Load(x, w[DV*N]);
        RowDot(dg, x, v);
        float magnitude = carry < 0 ? -carry : carry;
        float result = 0.0f;
        for (int i = rows-1; i >= 0; --i) {
            const float out = sums.GetValue(i);
            const float value = dg.GetValue(i);
            magnitude += (out < 0 ? -out : out) + (value < 0 ? -value : value);
            carry += out - value;
            // The first subdiagonal is exp(g_i). A transition below the
            // normal FP32 range cannot reliably propagate a reverse sum.
            const float transition = i == 0 ? eg.GetValue(0) : mask.GetValue(i*BT+i-1);
            if (transition < 0x1p-126f) {
                carry = 0.0f;
            }
            result += carry < 0 ? -carry : carry;
            dg.SetValue(i, carry);
        }
        // A loss of ten bits leaves little margin for the FP32 reverse sum.
        if (result < magnitude * 0x1p-10f) {
            DirectGateGradient(w, h, u);
        }
        WriteRow(View(p.dg)[at], dg);
    }

    __aicore__ inline void Accumulate(GM src, bool subtract = false)
    {
        Load(y, src);
        if (subtract) {
            Sub(x, x, y, N);
        } else {
            Add(x, x, y, N);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Gradients(const Args &p, GM w, uint64_t key, bool first)
    {
        if (!lane) {
            Load(x, w[DQ1*N]);
            Accumulate(w[DQ2*N]);
        } else {
            Load(x, w[DK1*N]);
            Accumulate(w[DK2*N], true);
            Accumulate(w[DK3*N]);
            Accumulate(w[DK4*N]);
            Accumulate(w[DK5*N]);
        }
        // One core owns all V heads sharing this key. No atomic updates.
        GM dst = View(lane ? p.dk : p.dq)[key*BT];
        if (!first) {
            Load(y, dst, rows*BT);
            Add(x, x, y, N);
        }
        Save(dst, x, rows*BT);
        if (!lane) {
            Load(x, w[DH1*N]);
            Accumulate(w[DH2*N], true);
            Muls(dh, dh, eg.GetValue(rows-1), N);
            PipeBarrier<PIPE_V>();
            Add(dh, dh, x, N);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Reverse(const Args &p, const Meta &t, GM w, GM h, GM u,
                                  uint64_t at, uint64_t key, bool first)
    {
        Gates(p, at);
        Load(x, View(lane ? p.k : p.q)[key*BT], rows*BT);
        Save(w[(lane ? K : Q)*N], x);
        if (!lane) {
            Save(w[DH*N], dh);
            Load(dout, View(p.dO)[at*BT], rows*BT);
            Muls(dout, dout, t.scale, N);
            Save(w[DO*N], dout);
            Muls(x, dout, 1.0f, N);
            Scale(x, eg);
            Save(w[EDO*N], x);
        } else {
            LoadInverse(p, at);
            Save(w[A*N], x);
            Load(x, u);
            Scale(x, decay);
            Save(w[FU*N], x);
        }
        Load(v, View(p.v)[at*BT], rows*BT);
        Exchange();
        Scores(w);
        Exchange();
        if (!lane) {
            Load(x, w[KDH*N]);
            Scale(x, decay);
            Accumulate(w[STDO*N]);
            Save(w[DU*N], x);
        } else {
            Load(x, w[KH*N]);
            Scale(x, eg);
            Accumulate(w[MU*N]);
            Sub(z, v, x, N);
            PipeBarrier<PIPE_ALL>();
        }
        Exchange();
        if (lane) {
            Load(x, w[DY*N]);
            RowDot(db, x, z);
            WriteRow(View(p.db)[at], db);
            Scale(x, beta);
            Save(View(p.dv)[at*BT], x, rows*BT);
            Save(w[DV*N], x);
            Scale(x, eg);
            Save(w[EDV*N], x);
        }
        Exchange();
        Load(x, w[(lane ? DM : DS)*N]);
        Mul(x, x, mask, N);
        if (lane) {
            PipeBarrier<PIPE_V>();
            Muls(x, x, -1.0f, N);
        }
        Save(w[(lane ? P : Z)*N], x);
        if (!lane) {
            GateGradient(p, w, h, u, at);
        }
        Exchange();
        Gradients(p, w, key, first);
    }

public:
    __aicore__ inline void Setup(TPipe &pipe, uint32_t width)
    {
        chunk = width;
        lane = GetSubBlockIdx();
        // Up to 32 pre-update states. Total UB is 164.875 KiB for C32.
        pipe.InitBuffer(storage, ((9+width)*N + 7*BT)*sizeof(float));
        state = storage.Get<float>();
        dh = state[N];
        x = dh[N];
        y = x[N];
        z = y[N];
        tmp = z[N];
        mask = tmp[N];
        v = mask[N];
        dout = v[N];
        eg = dout[N];
        decay = eg[BT];
        beta = decay[BT];
        prefix = beta[BT];
        sums = prefix[BT];
        db = sums[BT];
        dg = db[BT];
        history = dg[BT];
    }

    __aicore__ inline void Prepare(const Args &p, const Meta &t, GM w, GM maps, uint64_t at)
    {
        rows = chunk;
        Gates(p, at);
        if (!lane) {
            Load(x, View(p.q)[at*BT], rows*BT);
            Save(w[Q*N], x);
            Load(x, View(p.dO)[at*BT], rows*BT);
            Muls(x, x, t.scale, N);
            Save(w[DO*N], x);
            Scale(x, eg);
            Save(w[EDO*N], x);
            Load(x, View(p.v)[at*BT], rows*BT);
            Scale(x, beta);
            Save(w[DV*N], x);
        } else {
            LoadInverse(p, at);
            Save(w[A*N], x);
            Load(x, View(p.k)[at*BT], rows*BT);
            Save(w[K*N], x);
            Load(y, View(p.k)[at*BT], rows*BT);
            Scale(y, decay);
            Save(w[FU*N], y);
            Scale(x, eg);
            Scale(x, beta);
            Save(w[RHS*N], x);
        }
        Exchange();
        if (!lane) {
            Scores(w);
        }
        Exchange();
        if (lane) {
            Load(x, w[UPDATE*N]);
            Muls(x, x, -1.0f, N);
            PipeBarrier<PIPE_ALL>();
            float factor = eg.GetValue(rows-1);
            for (int i = 0; i < BT; ++i) {
                int j = i*(BT+1);
                x.SetValue(j, x.GetValue(j)+factor);
            }
            Save(maps, x);
        }
        Exchange();
        if (!lane) {
            Load(x, w[DH1*N]);
            Accumulate(w[DH2*N], true);
            Save(maps[2*N], x);
        }
    }

    __aicore__ inline void Export(const Args &p, GM src, uint32_t head)
    {
        Load(x, src);
        Save(View(p.dh0)[head*N], x);
    }

    __aicore__ inline void Seed(GM dst, GM_ADDR src, uint32_t head, bool present)
    {
        if (!lane) {
            if (present) {
                Load(x, View(src)[head*N]);
            } else {
                Duplicate(x, 0.0f, N);
            }
            Save(dst, x);
        }
    }

    __aicore__ inline void Scan(GM w, GM bias, GM dst)
    {
        CrossCoreWaitFlag(1);
        if (!lane) {
            Load(x, w[UPDATE*N]);
            Accumulate(bias);
            Save(dst, x);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
    }

    __aicore__ inline void FinishTile(const Args &p, const Meta &t, GM w, GM h, GM nextDh, uint64_t at)
    {
        rows = chunk;
        if (!lane) {
            Load(state, h);
        }
        Replay(p, w, w[END*N], w[(END+1)*N], at, at);
        if (!lane) {
            Load(dh, nextDh);
        }
        Reverse(p, t, w, h, w[(END+1)*N], at, at, true);
    }

    __aicore__ inline void Run(const Args &p, const Meta &t, GM w, uint64_t head, uint64_t chunks)
    {
        const uint64_t at = head*t.tokens;
        const uint64_t key = (head/t.group)*t.tokens;
        if (!lane) {
            if (t.hasInitial) {
                Load(state, View(p.h0)[head*N]);
            } else {
                Duplicate(state, 0.0f, N);
                PipeBarrier<PIPE_ALL>();
            }
        }
        for (uint64_t c = 0; c < chunks; ++c) {
            uint64_t pos = c*chunk;
            rows = t.tokens-pos < chunk ? t.tokens-pos : chunk;
            uint64_t slot = (GDN_BWD32_TILES+2*c)*N;
            Replay(p, w, w[slot], w[slot+N], at+pos, key+pos);
        }
        if (!lane) {
            if (t.hasDht) {
                Load(dh, View(p.dht)[head*N]);
            } else {
                Duplicate(dh, 0.0f, N);
                PipeBarrier<PIPE_ALL>();
            }
        }
        for (uint64_t end = chunks; end > 0; --end) {
            uint64_t pos = (end-1)*chunk;
            rows = t.tokens-pos < chunk ? t.tokens-pos : chunk;
            uint64_t slot = (GDN_BWD32_TILES+2*(end-1))*N;
            if (!lane && end < chunks) {
                // The next chunk saved this boundary as its input state.
                Load(state, w[slot+2*N]);
            }
            Reverse(p, t, w, w[slot], w[slot+N], at+pos, key+pos, head%t.group == 0);
        }
        if (!lane && t.hasInitial) {
            Save(View(p.dh0)[head*N], dh);
        }
    }
};

__aicore__ inline void Run(const Args &p, const Meta &t, GM_ADDR workspace)
{
    TPipe pipe;
    Cube cube;
    Vector vec;
    uint32_t core = GetBlockIdx();
    if ASCEND_IS_AIV {
        core /= GetSubBlockNum();
        vec.Setup(pipe, t.chunkSize);
    }
    if ASCEND_IS_AIC {
        cube.Setup(pipe);
    }
    const uint64_t chunks = (static_cast<uint64_t>(t.tokens)+t.chunkSize-1)/t.chunkSize;
    if (t.cores > t.tasks) {
        // One boundary chain in each direction per head. All other work is tiled.
        GM w = View(workspace + core*GDN_BWD32_TILES*GDN_BWD32_TILE_BYTES);
        GM maps = View(workspace + t.cores*GDN_BWD32_TILES*GDN_BWD32_TILE_BYTES);
        GM states = maps[3*chunks*t.tasks*N];
        GM grads = states[(chunks+1)*t.tasks*N];
        if ASCEND_IS_AIV {
            if (core < t.tasks) {
                vec.Seed(states[core*(chunks+1)*N], p.h0, core, t.hasInitial);
                vec.Seed(grads[(core*(chunks+1)+chunks)*N], p.dht, core, t.hasDht);
            }
        }
        for (uint64_t i = core; i < chunks*t.tasks; i += t.cores) {
            if ASCEND_IS_AIC {
                cube.Prepare(w, maps[3*i*N]);
            }
            if ASCEND_IS_AIV {
                vec.Prepare(p, t, w, maps[3*i*N], i*t.chunkSize);
            }
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
        if (core < 2*t.tasks) {
            bool backward = core >= t.tasks;
            uint32_t head = core % t.tasks;
            GM chain = backward ? grads : states;
            for (uint64_t j = 0; j < chunks; ++j) {
                uint64_t c = backward ? chunks-1-j : j;
                uint64_t slot = head*(chunks+1)+c;
                GM f = maps[3*(head*chunks+c)*N];
                if ASCEND_IS_AIC {
                    cube.Scan(w, f, chain[(slot+backward)*N], backward);
                }
                if ASCEND_IS_AIV {
                    vec.Scan(w, f[(1+backward)*N], chain[(slot+!backward)*N]);
                }
            }
            if ASCEND_IS_AIV {
                if (backward && t.hasInitial && GetSubBlockIdx() == 0) {
                    vec.Export(p, chain[head*(chunks+1)*N], head);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
        for (uint64_t i = core; i < chunks*t.tasks; i += t.cores) {
            uint64_t slot = i+i/chunks;
            if ASCEND_IS_AIC {
                cube.Replay(w, w[END*N], w[(END+1)*N]);
                cube.Reverse(w, states[slot*N], w[(END+1)*N]);
            }
            if ASCEND_IS_AIV {
                vec.FinishTile(p, t, w, states[slot*N], grads[(slot+1)*N], i*t.chunkSize);
            }
        }
        return;
    }
    GM w = View(workspace + core*(GDN_BWD32_TILES + 2*chunks)*GDN_BWD32_TILE_BYTES);
    for (uint64_t task = core; task < t.tasks; task += t.cores) {
        for (uint32_t g = 0; g < t.group; ++g) {
            if ASCEND_IS_AIC {
                for (uint64_t c = 0; c < chunks; ++c) {
                    uint64_t slot = (GDN_BWD32_TILES+2*c)*N;
                    cube.Replay(w, w[slot], w[slot+N]);
                }
                for (uint64_t end = chunks; end > 0; --end) {
                    uint64_t slot = (GDN_BWD32_TILES+2*(end-1))*N;
                    cube.Reverse(w, w[slot], w[slot+N]);
                }
            }
            if ASCEND_IS_AIV {
                vec.Run(p, t, w, task*t.group+g, chunks);
            }
        }
    }
}
} // namespace GdnBwd32

extern "C" __global__ __aicore__ void chunk_gdn_bwd_c32(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR a, GM_ADDR d_o,
    GM_ADDR h0, GM_ADDR dht, GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dbeta,
    GM_ADDR dg, GM_ADDR dh0, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(ChunkGdnBwdC32Tiling);
    GET_TILING_DATA_WITH_STRUCT(ChunkGdnBwdC32Tiling, meta, tiling);
    GdnBwd32::Run({q, k, v, g, beta, a, d_o, h0, dht, dq, dk, dv, dbeta, dg, dh0},
                  meta, AscendC::GetUserWorkspace(workspace));
}
