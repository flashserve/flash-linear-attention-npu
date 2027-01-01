#include "kernel_operator.h"
#include "kda_bwd_scan_tiling_key.h"

namespace {
using namespace AscendC;
constexpr uint32_t DIM = 128;
constexpr uint32_t CHUNK = 64;
constexpr uint32_t COLS = 64;
constexpr uint32_t STATE = DIM * COLS;
constexpr uint32_t TILE = CHUNK * COLS;

// For each value strip the scan is independent. The only low precision
// conversion is the pair of BF16 planes exported for Finalize's split GEMMs.
template <bool TRANSPOSE>
__simd_vf__ inline void ScanProduct(__ubuf__ float *y, __ubuf__ float *a, __ubuf__ float *x,
                                   uint16_t m, uint16_t k, uint16_t stride, float factor)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> coeff, acc, row, product;
    for (uint16_t i = 0; i < m; ++i) {
        Duplicate(acc, 0.0f, mask);
        for (uint16_t j = 0; j < k; ++j) {
            uint32_t index = TRANSPOSE ? j * stride + i : i * stride + j;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, a + index);
            LoadAlign(row, x + j * COLS);
            Mul(product, row, coeff, mask);
            Add(acc, acc, product, mask);
        }
        Muls(acc, acc, factor, mask);
        LoadAlign(row, y + i * COLS);
        Add(row, row, acc, mask);
        StoreAlign(y + i * COLS, row, mask);
    }
}

__simd_vf__ inline void ScanDecay(__ubuf__ float *state, __ubuf__ float *gate)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> coeff, value;
    for (uint16_t i = 0; i < DIM; ++i) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, gate + i);
        Muls(coeff, coeff, 0.6931471805599453f, mask);
        Exp(coeff, coeff, mask);
        LoadAlign(value, state + i * COLS);
        Mul(value, value, coeff, mask);
        StoreAlign(state + i * COLS, value, mask);
    }
}

template <bool VARIABLE>
class Scan {
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    GlobalTensor<bfloat16_t> qg, kg, w, aqk, dout, dh, dv;
    GlobalTensor<float> gate;
    GlobalTensor<int64_t> cu;
    LocalTensor<float> state, value, grad, weight, last;
    LocalTensor<bfloat16_t> raw;

    template <HardEvent EVENT>
    __aicore__ inline void Sync()
    {
        auto id = pipe.FetchEventID<EVENT>();
        SetFlag<EVENT>(id);
        WaitFlag<EVENT>(id);
    }

    __aicore__ inline void Load(LocalTensor<float> dst, GlobalTensor<bfloat16_t> src,
                               uint32_t rows, uint32_t cols, uint32_t stride)
    {
        Sync<HardEvent::V_MTE2>();
        DataCopy(raw, src, DataCopyParams{static_cast<uint16_t>(rows), static_cast<uint16_t>(cols / 16),
                                          static_cast<uint16_t>((stride - cols) / 16), 0});
        Sync<HardEvent::MTE2_V>();
        Cast(dst, raw, RoundMode::CAST_NONE, rows * cols);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Store(GlobalTensor<bfloat16_t> dst, LocalTensor<float> src,
                                uint32_t rows, int64_t plane)
    {
        const uint32_t count = rows * COLS;
        const DataCopyParams copy{static_cast<uint16_t>(rows), 4, 0, 4};
        Cast(raw, src, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Cast(weight, raw, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Sub(weight, src, weight, count);
        PipeBarrier<PIPE_V>();
        Cast(raw[STATE], weight, RoundMode::CAST_RINT, count);
        Sync<HardEvent::V_MTE3>();
        DataCopy(dst, raw, copy);
        DataCopy(dst[plane], raw[STATE], copy);
        Sync<HardEvent::MTE3_MTE2>();
        Sync<HardEvent::MTE3_V>();
    }

    __aicore__ inline __ubuf__ float *Ptr(LocalTensor<float> x)
    {
        return reinterpret_cast<__ubuf__ float *>(x.GetPhyAddr());
    }

public:
    __aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR wt, GM_ADDR a, GM_ADDR d, GM_ADDR g,
                              GM_ADDR seq, GM_ADDR h, GM_ADDR v, const KdaBwdScanTiling &t)
    {
        qg.SetGlobalBuffer((__gm__ bfloat16_t *)q);
        kg.SetGlobalBuffer((__gm__ bfloat16_t *)k);
        w.SetGlobalBuffer((__gm__ bfloat16_t *)wt);
        aqk.SetGlobalBuffer((__gm__ bfloat16_t *)a);
        dout.SetGlobalBuffer((__gm__ bfloat16_t *)d);
        gate.SetGlobalBuffer((__gm__ float *)g);
        cu.SetGlobalBuffer((__gm__ int64_t *)seq);
        dh.SetGlobalBuffer((__gm__ bfloat16_t *)h);
        dv.SetGlobalBuffer((__gm__ bfloat16_t *)v);
        pipe.InitBuffer(scratch, 129 * 1024);
        state = scratch.Get<float>();
        value = state[STATE];
        grad = value[TILE];
        weight = grad[TILE];
        raw = weight[STATE].ReinterpretCast<bfloat16_t>();
        last = state[4 * STATE];
        const int64_t statePlane = t.batch * t.chunks * t.heads * DIM * DIM;
        const int64_t tokenPlane = t.batch * t.heads * t.tokens * DIM;
        for (int64_t task = GetBlockIdx(); task < t.sequences * t.heads * 2; task += GetBlockNum()) {
            const int64_t head = task / 2 % t.heads;
            const int64_t col = task % 2 * COLS;
            const int64_t b = task / (2 * t.heads);
            const int64_t begin = VARIABLE ? cu.GetValue(b) : 0;
            const int64_t end = VARIABLE ? cu.GetValue(b + 1) : t.tokens;
            const int64_t batch = VARIABLE ? 0 : b;
            int64_t base = batch * t.chunks;
            if constexpr (VARIABLE) {
                for (int64_t j = 0; j < b; ++j) {
                    base += (cu.GetValue(j + 1) - cu.GetValue(j) + CHUNK - 1) / CHUNK;
                }
            }
            Duplicate(state, 0.0f, STATE);
            PipeBarrier<PIPE_V>();
            for (int64_t chunk = (end - begin + CHUNK - 1) / CHUNK; chunk > 0; --chunk) {
                const int64_t pos = begin + (chunk - 1) * CHUNK;
                const uint32_t rows = end - pos < CHUNK ? end - pos : CHUNK;
                const int64_t token = (batch * t.heads + head) * t.tokens + pos;
                const int64_t output = ((base + chunk - 1) * t.heads + head) * DIM * DIM;
                Store(dh[output + col], state, DIM, statePlane);
                Load(grad, dout[((batch * t.tokens + pos) * t.heads + head) * DIM + col], rows, COLS,
                     t.heads * DIM);
                Load(weight, aqk[token * CHUNK], rows, CHUNK, CHUNK);
                Duplicate(value, 0.0f, rows * COLS);
                PipeBarrier<PIPE_V>();
                ScanProduct<true>(Ptr(value), Ptr(weight), Ptr(grad), rows, rows, CHUNK, 1.0f);
                PipeBarrier<PIPE_V>();
                Load(weight, kg[token * DIM], rows, DIM, DIM);
                ScanProduct<false>(Ptr(value), Ptr(weight), Ptr(state), rows, DIM, DIM, 1.0f);
                PipeBarrier<PIPE_V>();
                Store(dv[token * DIM + col], value, rows, tokenPlane);
                if (chunk == 1) {
                    break; // V2 does not expose dh0.
                }
                Sync<HardEvent::V_MTE2>();
                DataCopy(last, gate[(token + rows - 1) * DIM], DIM);
                Sync<HardEvent::MTE2_V>();
                ScanDecay(Ptr(state), Ptr(last));
                PipeBarrier<PIPE_V>();
                Load(weight, qg[token * DIM], rows, DIM, DIM);
                ScanProduct<true>(Ptr(state), Ptr(weight), Ptr(grad), DIM, rows, DIM, t.scale);
                PipeBarrier<PIPE_V>();
                Load(weight, w[token * DIM], rows, DIM, DIM);
                ScanProduct<true>(Ptr(state), Ptr(weight), Ptr(value), DIM, rows, DIM, -1.0f);
                PipeBarrier<PIPE_V>();
            }
        }
    }
};
} // namespace

template <bool IS_VARIABLE>
__global__ __aicore__ void kda_bwd_scan(GM_ADDR qg, GM_ADDR kg, GM_ADDR w, GM_ADDR aqk, GM_ADDR d_o,
                                       GM_ADDR gk, GM_ADDR cu_seqlens, GM_ADDR dh, GM_ADDR dv_scan,
                                       GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(KdaBwdScanTiling);
    GET_TILING_DATA_WITH_STRUCT(KdaBwdScanTiling, data, tiling);
    Scan<IS_VARIABLE> scan;
    scan.Run(qg, kg, w, aqk, d_o, gk, cu_seqlens, dh, dv_scan, data);
}
