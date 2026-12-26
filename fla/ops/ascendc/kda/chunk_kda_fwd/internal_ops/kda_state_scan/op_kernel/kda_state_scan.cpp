// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "kernel_operator.h"
#include "kda_state_scan_tiling_key.h"

namespace {
using namespace AscendC;
constexpr uint32_t STRIP = 64;
constexpr uint32_t TILE = 16;

// S' = exp(g) S, S = S' + k beta (v - k^T S'). Each AIV owns a disjoint
// value strip. No saved BF16 intermediates participate in this recurrence.
template <uint16_t D>
__simd_vf__ inline void UpdateState(__ubuf__ float *state, __ubuf__ float *k, __ubuf__ float *v,
                                    __ubuf__ float *gate, __ubuf__ float *beta, uint16_t rows,
                                    float logBase, float epsilon, float sigmoidScale, uint16_t normalize, uint16_t sigmoid)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> one, key, row, acc, factor, product, residual, coeff, sum;
    Duplicate(one, 1.0f, mask);
    for (uint16_t r = 0; r < rows; ++r) {
        if (normalize) {
            RegTensor<float> part;
            Duplicate(sum, 0.0f, mask);
            for (uint16_t i = 0; i < D / STRIP; ++i) {
                LoadAlign(key, k + r * D + i * STRIP);
                Mul(product, key, key, mask);
                ReduceSum(part, product, mask);
                Add(sum, sum, part, mask);
            }
            Duplicate(factor, sum, mask);
            Adds(factor, factor, epsilon, mask);
            Sqrt(factor, factor, mask);
            Div(factor, one, factor, mask);
            for (uint16_t i = 0; i < D / STRIP; ++i) {
                LoadAlign(key, k + r * D + i * STRIP);
                Mul(key, key, factor, mask);
                StoreAlign(k + r * D + i * STRIP, key, mask);
            }
        }
        // The row preceding the tile is zero at chunk boundaries.
        for (uint16_t i = 0; i < D / STRIP; ++i) {
            RegTensor<float> prev, cur;
            LoadAlign(prev, gate + r * D + i * STRIP);
            LoadAlign(cur, gate + (r + 1) * D + i * STRIP);
            Sub(factor, cur, prev, mask);
            Muls(factor, factor, logBase, mask);
            Exp(factor, factor, mask);
            StoreAlign(gate + (TILE + 1) * D + i * STRIP, factor, mask);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        Duplicate(acc, 0.0f, mask);
        for (uint16_t i = 0; i < D; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, gate + (TILE + 1) * D + i);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(key, k + r * D + i);
            LoadAlign(row, state + i * STRIP);
            Mul(row, row, factor, mask);
            Mul(product, key, row, mask);
            Add(acc, acc, product, mask);
            StoreAlign(state + i * STRIP, row, mask);
        }
        LoadAlign(residual, v + r * STRIP);
        Sub(residual, residual, acc, mask);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, beta + r);
        if (sigmoid) {
            Muls(coeff, coeff, -1.0f, mask);
            Exp(coeff, coeff, mask);
            Adds(coeff, coeff, 1.0f, mask);
            Div(coeff, one, coeff, mask);
            Muls(coeff, coeff, sigmoidScale, mask);
        }
        Mul(residual, residual, coeff, mask);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t i = 0; i < D; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(key, k + r * D + i);
            LoadAlign(row, state + i * STRIP);
            Mul(product, key, residual, mask);
            Add(row, row, product, mask);
            StoreAlign(state + i * STRIP, row, mask);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
}

template <class T, uint16_t D>
class StateScan {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;

    template <HardEvent E>
    __aicore__ inline void Sync()
    {
        auto id = pipe.FetchEventID<E>();
        SetFlag<E>(id);
        WaitFlag<E>(id);
    }

    __aicore__ inline __ubuf__ float *Ptr(LocalTensor<float> t)
    {
        return reinterpret_cast<__ubuf__ float *>(t.GetPhyAddr());
    }

public:
    __aicore__ inline void Run(GM_ADDR key, GM_ADDR value, GM_ADDR cum, GM_ADDR b, GM_ADDR init,
                              GM_ADDR seq, GM_ADDR out, const KdaStateScanTiling &t)
    {
        GlobalTensor<T> k, v;
        GlobalTensor<float> gk, beta, initial, result;
        GlobalTensor<int64_t> cu;
        k.SetGlobalBuffer((__gm__ T *)key);
        v.SetGlobalBuffer((__gm__ T *)value);
        gk.SetGlobalBuffer((__gm__ float *)cum);
        beta.SetGlobalBuffer((__gm__ float *)b);
        initial.SetGlobalBuffer((__gm__ float *)init);
        result.SetGlobalBuffer((__gm__ float *)out);
        cu.SetGlobalBuffer((__gm__ int64_t *)seq);
        pipe.InitBuffer(buf, 80 * 1024);
        auto state = buf.Get<float>();
        auto keys = state[D * STRIP];
        auto values = keys[TILE * D];
        auto gates = values[TILE * STRIP];
        auto betas = gates[(TILE + 2) * D];
        auto rawK = betas[TILE].template ReinterpretCast<T>();
        auto rawV = rawK[TILE * D];
        constexpr uint16_t gap = (D - STRIP) / 8;
        for (int64_t task = GetBlockIdx(); task < t.sequences * t.heads * (D / STRIP); task += GetBlockNum()) {
            const int64_t plane = task / (D / STRIP);
            const int64_t col = task % (D / STRIP) * STRIP;
            const int64_t n = plane / t.heads;
            const int64_t head = plane % t.heads;
            const int64_t first = t.packed ? cu.GetValue(n) : 0;
            const int64_t end = t.packed ? cu.GetValue(n + 1) : t.tokens;
            const int64_t batch = t.packed ? 0 : n;
            const int64_t kh = head / (t.heads / t.keyHeads);
            const int64_t offset = plane * D * D + col;
            if (t.hasInitial) {
                DataCopy(state, initial[offset], DataCopyParams{D, STRIP / 8, gap, 0});
                Sync<HardEvent::MTE2_V>();
            } else {
                Duplicate(state, 0.0f, D * STRIP);
            }
            for (int64_t pos = first; pos < end; pos += TILE) {
                uint16_t rows = end - pos < TILE ? end - pos : TILE;
                const int64_t token = (batch * t.heads + head) * t.tokens + pos;
                const int64_t ki = t.tokenMajor ? (batch * t.tokens + pos) * t.keyHeads + kh
                                               : (batch * t.keyHeads + kh) * t.tokens + pos;
                const int64_t vi = t.tokenMajor ? (batch * t.tokens + pos) * t.heads + head : token;
                const uint16_t kGap = (t.tokenMajor ? (t.keyHeads - 1) * D : 0) / 16;
                const uint16_t vGap = ((t.tokenMajor ? t.heads : 1) * D - STRIP) / 16;
                Sync<HardEvent::V_MTE2>();
                DataCopy(rawK, k[ki * D], DataCopyParams{rows, D / 16, kGap, 0});
                DataCopy(rawV, v[vi * D + col], DataCopyParams{rows, STRIP / 16, vGap, 0});
                if ((pos - first) % t.chunk == 0) {
                    Duplicate(gates, 0.0f, D);
                    DataCopy(gates[D], gk[token * D], rows * D);
                } else {
                    DataCopy(gates, gk[(token - 1) * D], (rows + 1) * D);
                }
                DataCopyPad(betas, beta[token], DataCopyExtParams{1, static_cast<uint32_t>(rows * 4), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();
                Cast(keys, rawK, RoundMode::CAST_NONE, rows * D);
                Cast(values, rawV, RoundMode::CAST_NONE, rows * STRIP);
                PipeBarrier<PIPE_V>();
                UpdateState<D>(Ptr(state), Ptr(keys), Ptr(values), Ptr(gates), Ptr(betas),
                               rows, t.logBase, t.epsilon, t.sigmoidScale, t.normalize, t.sigmoidScale != 0.0f);
            }
            Sync<HardEvent::V_MTE3>();
            DataCopy(result[offset], state, DataCopyParams{D, STRIP / 8, 0, gap});
            Sync<HardEvent::MTE3_MTE2>();
            Sync<HardEvent::MTE3_V>();
        }
    }
};
} // namespace

template <bool WIDE>
__global__ __aicore__ void kda_state_scan(GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR beta,
                                         GM_ADDR initial, GM_ADDR cu, GM_ADDR state,
                                         GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(KdaStateScanTiling);
    GET_TILING_DATA_WITH_STRUCT(KdaStateScanTiling, data, tiling);
    StateScan<DTYPE_K, WIDE ? 128 : 64> scan;
    scan.Run(k, v, gk, beta, initial, cu, state, data);
}
