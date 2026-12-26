// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "kernel_operator.h"
#include "kda_param_grad_tiling_key.h"

namespace {
using namespace AscendC;
constexpr uint32_t D = 128;
constexpr uint32_t STATE = D * D;
constexpr uint32_t WIDTH = 64;
constexpr uint32_t GROUP = 16;
constexpr uint32_t MACRO = GROUP * GROUP;

// A = exp(g) S, r = v - k^T A, S_next = A + k (beta r)^T.
// For the reverse step retain A and the unscaled r for the two parameter reductions.
template <bool REVERSE>
__simd_vf__ inline void Project(__ubuf__ float *state, __ubuf__ float *key, __ubuf__ float *value,
                               __ubuf__ float *gate, __ubuf__ float *bias, __ubuf__ float *alpha,
                               __ubuf__ float *beta, __ubuf__ float *decay, __ubuf__ float *deriv,
                               float lower)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> a, s, tmp, one, x, z;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(a, alpha);
    Exp(a, a, mask);
    Duplicate(one, 1.0f, mask);
    for (uint16_t j = 0; j < 2; ++j) {
        LoadAlign(x, gate + j * WIDTH);
        LoadAlign(tmp, bias + j * WIDTH);
        Add(x, x, tmp, mask);
        Mul(tmp, x, a, mask);
        Muls(tmp, tmp, -1.0f, mask);
        Exp(tmp, tmp, mask);
        Adds(tmp, tmp, 1.0f, mask);
        Div(s, one, tmp, mask);
        Muls(tmp, s, lower, mask);
        Exp(z, tmp, mask);
        StoreAlign(decay + j * WIDTH, z, mask);
        if constexpr (REVERSE) {
            Sub(s, one, s, mask);
            Mul(s, s, tmp, mask);
            Mul(s, s, a, mask);
            StoreAlign(deriv + j * WIDTH, s, mask);
            StoreAlign(gate + j * WIDTH, x, mask);
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<float> row, k, b, sum, prod, r;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(b, beta);
    for (uint16_t col = 0; col < 2; ++col) {
        Duplicate(sum, 0.0f, mask);
        for (uint16_t i = 0; i < D; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(z, decay + i);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(k, key + i);
            LoadAlign(row, state + i * D + col * WIDTH);
            Mul(row, row, z, mask);
            StoreAlign(state + i * D + col * WIDTH, row, mask);
            Mul(prod, k, row, mask);
            Add(sum, sum, prod, mask);
        }
        LoadAlign(r, value + col * WIDTH);
        Sub(r, r, sum, mask);
        if constexpr (REVERSE) {
            StoreAlign(value + col * WIDTH, r, mask);
        } else {
            Mul(r, r, b, mask);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            for (uint16_t i = 0; i < D; ++i) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(k, key + i);
                LoadAlign(row, state + i * D + col * WIDTH);
                Mul(prod, k, r, mask);
                Add(row, row, prod, mask);
                StoreAlign(state + i * D + col * WIDTH, row, mask);
            }
        }
    }
}

// D = dS_next + scale q dO^T, p = k^T D. dBeta = r^T p,
// dA = D - beta k p^T, dLogDecay = rowsum(A * dA).
__simd_vf__ inline void Differentiate(__ubuf__ float *state, __ubuf__ float *adj,
                                      __ubuf__ float *key, __ubuf__ float *r, __ubuf__ float *query,
                                      __ubuf__ float *dout, __ubuf__ float *beta, __ubuf__ float *decay,
                                      __ubuf__ float *dlog, float scale)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> dot, k, q, grad, a, dy, s0, s1, b, partial, db, prod, z, proj0, proj1;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(b, beta);
    Duplicate(db, 0.0f, mask);
    for (uint16_t c = 0; c < 2; ++c) {
        Duplicate(dot, 0.0f, mask);
        LoadAlign(dy, dout + c * WIDTH);
        Muls(dy, dy, scale, mask);
        for (uint16_t i = 0; i < D; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(q, query + i);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(k, key + i);
            LoadAlign(grad, adj + i * D + c * WIDTH);
            Mul(prod, q, dy, mask);
            Add(grad, grad, prod, mask);
            StoreAlign(adj + i * D + c * WIDTH, grad, mask);
            Mul(prod, grad, k, mask);
            Add(dot, dot, prod, mask);
        }
        LoadAlign(a, r + c * WIDTH);
        Mul(prod, a, dot, mask);
        Add(db, db, prod, mask);
        Mul(prod, b, dot, mask);
        StoreAlign(r + c * WIDTH, prod, mask);
    }
    ReduceSum(partial, db, mask);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(beta, partial, mask);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LoadAlign(proj0, r);
    LoadAlign(proj1, r + WIDTH);
    for (uint16_t i = 0; i < D; ++i) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(k, key + i);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(z, decay + i);
        LoadAlign(grad, adj + i * D);
        LoadAlign(a, state + i * D);
        Mul(prod, k, proj0, mask);
        Sub(grad, grad, prod, mask);
        Mul(s0, grad, a, mask);
        Mul(grad, grad, z, mask);
        StoreAlign(adj + i * D, grad, mask);
        LoadAlign(grad, adj + i * D + WIDTH);
        LoadAlign(a, state + i * D + WIDTH);
        Mul(prod, k, proj1, mask);
        Sub(grad, grad, prod, mask);
        Mul(s1, grad, a, mask);
        Mul(grad, grad, z, mask);
        StoreAlign(adj + i * D + WIDTH, grad, mask);
        Add(prod, s0, s1, mask);
        ReduceSum(partial, prod, mask);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dlog + i, partial, mask);
    }
}

__simd_vf__ inline void GateGrad(__ubuf__ float *g, __ubuf__ float *deriv, __ubuf__ float *dlog,
                                __ubuf__ float *biasSum, __ubuf__ float *aSum)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> x, y, d, value;
    for (uint16_t c = 0; c < 2; ++c) {
        const uint16_t col = c * WIDTH;
        LoadAlign(x, g + col);
        LoadAlign(y, deriv + col);
        LoadAlign(d, dlog + col);
        Mul(d, d, y, mask);
        StoreAlign(g + col, d, mask);
        LoadAlign(value, biasSum + col);
        Add(value, value, d, mask);
        StoreAlign(biasSum + col, value, mask);
        LoadAlign(value, aSum + col);
        Mul(d, d, x, mask);
        Add(value, value, d, mask);
        StoreAlign(aSum + col, value, mask);
    }
}

// Along k the ungated transition I - beta * k k^T has eigenvalue
// 1 - beta * ||k||^2. A magnitude above one can amplify cache rounding.
__simd_vf__ inline void Expansion(__ubuf__ float *keys, __ubuf__ float *betas,
                                 __ubuf__ float *result, uint16_t count)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> lo, hi, norm, b, gain, peak;
    Duplicate(peak, 0.0f, mask);
    for (uint16_t i = 0; i < count; ++i) {
        LoadAlign(lo, keys + i * D);
        LoadAlign(hi, keys + i * D + WIDTH);
        Mul(lo, lo, lo, mask);
        Mul(hi, hi, hi, mask);
        Add(lo, lo, hi, mask);
        ReduceSum(norm, lo, mask);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(b, betas + i * 8);
        Mul(gain, norm, b, mask);
        Adds(gain, gain, -1.0f, mask);
        Abs(gain, gain, mask);
        Max(peak, peak, gain, mask);
    }
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(result, peak, mask);
}

template <bool PACKED>
class ParamGrad {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    GlobalTensor<bfloat16_t> q, k, v, dout;
    GlobalTensor<float> beta, gate, alpha, bias, db, dg, da, dbias, snapshots;
    GlobalTensor<int64_t> cu;
    LocalTensor<float> state, adj, key, value, query, grad, g, a, b, offset, decay, deriv, dlog, sumA, sumBias;
    LocalTensor<bfloat16_t> raw;
    KdaParamGradTiling t;
    int64_t h, batch;

    template <HardEvent E>
    __aicore__ inline void Sync()
    {
        auto id = pipe.FetchEventID<E>();
        SetFlag<E>(id);
        WaitFlag<E>(id);
    }

    __aicore__ inline __ubuf__ float *Ptr(LocalTensor<float> x)
    {
        return reinterpret_cast<__ubuf__ float *>(x.GetPhyAddr());
    }

    __aicore__ inline void Save(int64_t slot)
    {
        Sync<HardEvent::V_MTE3>();
        DataCopy(snapshots[slot * STATE], state, STATE);
        Sync<HardEvent::MTE3_V>();
        Sync<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void Restore(int64_t slot)
    {
        Sync<HardEvent::V_MTE2>();
        DataCopy(state, snapshots[slot * STATE], STATE);
        Sync<HardEvent::MTE2_V>();
    }

    __aicore__ inline void Scalar(LocalTensor<float> dst, GlobalTensor<float> src)
    {
        DataCopyPad(dst, src, DataCopyExtParams{1, 4, 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
    }

    // The checkpoint buffers are idle during the read-only stability check.
    // DataCopyPad places each token's scalar beta in a separate 32-byte slot.
    __aicore__ inline bool NeedsReplay()
    {
        const int64_t batches = PACKED ? 1 : t.sequences;
        for (int64_t n = 0; n < batches; ++n) {
            for (int64_t pos = 0; pos < t.tokens; pos += WIDTH) {
                const uint16_t count = t.tokens - pos < WIDTH ? t.tokens - pos : WIDTH;
                const int64_t row = (n * t.tokens + pos) * t.heads + h;
                const int64_t idx = t.qkTokenMajor ? row : (n * t.heads + h) * t.tokens + pos;
                const uint32_t gap = t.heads - 1;
                Sync<HardEvent::V_MTE2>();
                DataCopyPad(raw, k[idx * D], DataCopyExtParams{count, D * 2, t.qkTokenMajor ? gap * D * 2 : 0, 0, 0},
                            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(adj, beta[row], DataCopyExtParams{count, 4, gap * 4, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();
                Cast(state, raw, RoundMode::CAST_NONE, count * D);
                PipeBarrier<PIPE_V>();
                Expansion(Ptr(state), Ptr(adj), Ptr(dlog), count);
                Sync<HardEvent::V_S>();
                const float peak = dlog.GetValue(0);
                Sync<HardEvent::S_V>();
                if (peak > 1.0f) {
                    return true;
                }
            }
        }
        return false;
    }

    template <bool REVERSE>
    __aicore__ inline void Step(int64_t pos)
    {
        const int64_t row = (batch * t.tokens + pos) * t.heads + h;
        const int64_t headRow = (batch * t.heads + h) * t.tokens + pos;
        const int64_t qkBase = (t.qkTokenMajor ? row : headRow) * D;
        Sync<HardEvent::V_MTE2>();
        DataCopy(raw, k[qkBase], D);
        DataCopy(raw[D], v[(t.vTokenMajor ? row : headRow) * D], D);
        DataCopy(g, gate[row * D], D);
        Scalar(b, beta[row]);
        if constexpr (REVERSE) {
            DataCopy(raw[2 * D], q[qkBase], D);
            DataCopy(raw[3 * D], dout[row * D], D);
        }
        Sync<HardEvent::MTE2_V>();
        Cast(key, raw, RoundMode::CAST_NONE, REVERSE ? 4 * D : 2 * D);
        PipeBarrier<PIPE_V>();
        Project<REVERSE>(Ptr(state), Ptr(key), Ptr(value), Ptr(g), Ptr(offset), Ptr(a),
                         Ptr(b), Ptr(decay), Ptr(deriv), t.lower);
        PipeBarrier<PIPE_V>();
        if constexpr (REVERSE) {
            Differentiate(Ptr(state), Ptr(adj), Ptr(key), Ptr(value), Ptr(query), Ptr(grad),
                          Ptr(b), Ptr(decay), Ptr(dlog), t.scale);
            PipeBarrier<PIPE_V>();
            GateGrad(Ptr(g), Ptr(deriv), Ptr(dlog), Ptr(sumBias), Ptr(sumA));
            Sync<HardEvent::V_MTE3>();
            DataCopyPad(db[row], b, DataCopyExtParams{1, 4, 0, 0, 0});
            DataCopy(dg[row * D], g, D);
            Sync<HardEvent::MTE3_MTE2>();
            Sync<HardEvent::MTE3_V>();
        }
    }

    // A two-level checkpoint tree bounds per-core scratch to one matrix per
    // 256 tokens plus two 16-matrix windows. No inverse decay is needed.
    __aicore__ inline void Sequence(int64_t first, int64_t end)
    {
        const int64_t outer = (end - first + MACRO - 1) / MACRO;
        Duplicate(state, 0.0f, STATE);
        Duplicate(adj, 0.0f, STATE);
        PipeBarrier<PIPE_V>();
        for (int64_t m = 1; m < outer; ++m) {
            const int64_t next = first + m * MACRO;
            for (int64_t i = next - MACRO; i < next; ++i) {
                Step<false>(i);
            }
            Save(m - 1);
        }
        const int64_t inner = t.slots - 2 * GROUP;
        for (int64_t m = outer; m > 0; --m) {
            const int64_t left = first + (m - 1) * MACRO;
            const int64_t right = end < left + MACRO ? end : left + MACRO;
            if (m > 1) {
                Restore(m - 2);
            } else {
                Duplicate(state, 0.0f, STATE);
            }
            const int64_t blocks = (right - left + GROUP - 1) / GROUP;
            for (int64_t j = 0; j < blocks; ++j) {
                Save(inner + j);
                if (j + 1 < blocks) {
                    for (int64_t i = 0; i < GROUP; ++i) {
                        Step<false>(left + j * GROUP + i);
                    }
                }
            }
            for (int64_t j = blocks; j > 0; --j) {
                const int64_t start = left + (j - 1) * GROUP;
                const int64_t count = right - start < GROUP ? right - start : GROUP;
                Restore(inner + j - 1);
                for (int64_t i = 0; i + 1 < count; ++i) {
                    Step<false>(start + i);
                    Save(inner + GROUP + i);
                }
                for (int64_t i = count; i > 0; --i) {
                    Restore(i > 1 ? inner + GROUP + i - 2 : inner + j - 1);
                    Step<true>(start + i - 1);
                }
            }
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR qIn, GM_ADDR kIn, GM_ADDR vIn, GM_ADDR doIn, GM_ADDR betaIn,
                               GM_ADDR rawG, GM_ADDR aLog, GM_ADDR biasIn, GM_ADDR seq, GM_ADDR dbOut,
                               GM_ADDR dgOut, GM_ADDR daOut, GM_ADDR biasOut, GM_ADDR scratch,
                               const KdaParamGradTiling &data)
    {
        t = data;
        q.SetGlobalBuffer((__gm__ bfloat16_t *)qIn);
        k.SetGlobalBuffer((__gm__ bfloat16_t *)kIn);
        v.SetGlobalBuffer((__gm__ bfloat16_t *)vIn);
        dout.SetGlobalBuffer((__gm__ bfloat16_t *)doIn);
        beta.SetGlobalBuffer((__gm__ float *)betaIn);
        gate.SetGlobalBuffer((__gm__ float *)rawG);
        alpha.SetGlobalBuffer((__gm__ float *)aLog);
        bias.SetGlobalBuffer((__gm__ float *)biasIn);
        cu.SetGlobalBuffer((__gm__ int64_t *)seq);
        db.SetGlobalBuffer((__gm__ float *)dbOut);
        dg.SetGlobalBuffer((__gm__ float *)dgOut);
        da.SetGlobalBuffer((__gm__ float *)daOut);
        dbias.SetGlobalBuffer((__gm__ float *)biasOut);
        snapshots.SetGlobalBuffer((__gm__ float *)scratch + GetBlockIdx() * t.slots * STATE);
        pipe.InitBuffer(buf, 160 * 1024);
        state = buf.Get<float>();
        adj = state[STATE];
        key = adj[STATE];
        value = key[D];
        query = value[D];
        grad = query[D];
        g = grad[D];
        a = g[D];
        b = a[D];
        offset = b[D];
        decay = offset[D];
        deriv = decay[D];
        dlog = deriv[D];
        sumA = dlog[D];
        sumBias = sumA[D];
        raw = sumBias[D].ReinterpretCast<bfloat16_t>();
        for (h = GetBlockIdx(); h < t.heads; h += GetBlockNum()) {
            if (!NeedsReplay()) {
                continue; // Finalize already wrote all four in-place gradients.
            }
            Sync<HardEvent::V_MTE2>();
            Scalar(a, alpha[h]);
            DataCopy(offset, bias[h * D], D);
            Sync<HardEvent::MTE2_V>();
            Duplicate(sumA, 0.0f, 2 * D);
            for (int64_t n = 0; n < t.sequences; ++n) {
                batch = PACKED ? 0 : n;
                const int64_t first = PACKED ? cu.GetValue(n) : 0;
                const int64_t end = PACKED ? cu.GetValue(n + 1) : t.tokens;
                Sequence(first, end);
            }
            PipeBarrier<PIPE_V>();
            ReduceSum(a, sumA, dlog, D);
            Sync<HardEvent::V_MTE3>();
            DataCopyPad(da[h], a, DataCopyExtParams{1, 4, 0, 0, 0});
            DataCopy(dbias[h * D], sumBias, D);
            Sync<HardEvent::MTE3_MTE2>();
            Sync<HardEvent::MTE3_V>();
        }
    }
};
} // namespace

template <bool PACKED>
__global__ __aicore__ void kda_param_grad(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR d_o,
                                         GM_ADDR beta, GM_ADDR g, GM_ADDR a_log, GM_ADDR bias,
                                         GM_ADDR dbIn, GM_ADDR dgIn, GM_ADDR daIn, GM_ADDR dbiasIn,
                                         GM_ADDR cu, GM_ADDR db, GM_ADDR dg, GM_ADDR da, GM_ADDR dbias,
                                         GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(KdaParamGradTiling);
    GET_TILING_DATA_WITH_STRUCT(KdaParamGradTiling, data, tiling);
    ParamGrad<PACKED> grad;
    grad.Run(q, k, v, d_o, beta, g, a_log, bias, cu, db, dg, da, dbias, GetUserWorkspace(workspace), data);
}
