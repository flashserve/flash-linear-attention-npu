#include "kernel_operator.h"
#include "mega_kda_verify_core_tiling_data.h"

namespace {
using namespace AscendC;
constexpr uint32_t D = 128, Rows = 16, Tiles = D / Rows;

// Each vector core keeps sixteen independent value rows in UB for one request and head.
template<class State>
class VerifyTile {
public:
    __aicore__ inline void Init(GM_ADDR qPtr, GM_ADDR kPtr, GM_ADDR decayPtr, GM_ADDR betaPtr,
        GM_ADDR vPtr, GM_ADDR statePtr, GM_ADDR startsPtr, GM_ADDR pagesPtr, GM_ADDR uPtr,
        GM_ADDR yPtr, MegaKdaVerifyCoreTiling dims)
    {
        d = dims;
        q.SetGlobalBuffer((__gm__ float *)qPtr);
        k.SetGlobalBuffer((__gm__ float *)kPtr);
        decay.SetGlobalBuffer((__gm__ float *)decayPtr);
        beta.SetGlobalBuffer((__gm__ float *)betaPtr);
        v.SetGlobalBuffer((__gm__ bfloat16_t *)vPtr);
        state.SetGlobalBuffer((__gm__ State *)statePtr);
        starts.SetGlobalBuffer((__gm__ int32_t *)startsPtr);
        pages.SetGlobalBuffer((__gm__ int32_t *)pagesPtr);
        u.SetGlobalBuffer((__gm__ float *)uPtr);
        y.SetGlobalBuffer((__gm__ bfloat16_t *)yPtr);
        pipe.InitBuffer(memory, (Rows * D * 3 + 8 * D) * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        auto buf = memory.Get<float>();
        auto h = buf;
        auto staging = buf[Rows * D].template ReinterpretCast<bfloat16_t>();
        auto scratch = buf[2 * Rows * D];
        auto qv = buf[3 * Rows * D], kv = qv[D], dv = kv[D], temp = dv[D];
        auto corr = temp[D], prod = corr[D], row = prod[D];
        auto bytes = row[D].template ReinterpretCast<bfloat16_t>();
        BinaryRepeatParams decayParams(1, 1, 1, 16, 16, 0);
        BinaryRepeatParams outerParams(1, 0, 1, 16, 1, 0);
        for (uint32_t tile = GetBlockIdx(); tile < d.batch * d.heads * Tiles; tile += GetBlockNum()) {
            uint32_t b = tile / (d.heads * Tiles), head = tile / Tiles % d.heads, v0 = tile % Tiles * Rows;
            int32_t beg = starts.GetValue(b), end = starts.GetValue(b + 1), page = pages.GetValue(b);
            if (beg < 0 || end <= beg || uint32_t(end) > d.tokens) continue;
            bool live = page > 0 && uint32_t(page) < d.slots;
            if (live) {
                auto offset = ((uint64_t(page) * d.heads + head) * D + v0) * D;
                if constexpr (IsSameType<State, float>::value) {
                    DataCopy(h, state[offset], Rows * D);
                } else {
                    DataCopy(staging, state[offset], Rows * D);
                    PipeBarrier<PIPE_ALL>();
                    Cast(h, staging, RoundMode::CAST_NONE, Rows * D);
                }
            }
            for (int32_t token = beg; token < end; ++token) {
                uint64_t th = uint64_t(token) * d.heads + head, off = th * D;
                if (live) {
                    DataCopy(qv, q[off], D);
                    DataCopy(kv, k[off], D);
                    DataCopy(dv, decay[off], D);
                    DataCopy(bytes, v[off + v0], Rows);
                    PipeBarrier<PIPE_ALL>();
                    Cast(row, bytes, RoundMode::CAST_NONE, Rows);
                    for (uint32_t half = 0; half < D; half += 64) {
                        Mul(h[half], h[half], dv[half], 64, Rows, decayParams);
                    }
                    Dot(prod, h, kv, scratch, temp);
                    Sub(corr, row, prod, Rows);
                    Muls(corr, corr, beta.GetValue(th), Rows);
                    Brcb(temp, corr, Rows / 8, BrcbRepeatParams(1, 8));
                    for (uint32_t half = 0; half < D; half += 64) {
                        MulAddDst(h[half], temp, kv[half], 64, Rows, outerParams);
                    }
                    Dot(prod, h, qv, scratch, temp);
                } else {
                    Duplicate(corr, 0.0f, Rows);
                    Duplicate(prod, 0.0f, Rows);
                }
                Cast(bytes, prod, RoundMode::CAST_RINT, Rows);
                PipeBarrier<PIPE_ALL>();
                DataCopy(u[off + v0], corr, Rows);
                DataCopy(y[off + v0], bytes, Rows);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    __aicore__ inline void Dot(LocalTensor<float> dst, LocalTensor<float> h, LocalTensor<float> x,
                               LocalTensor<float> scratch, LocalTensor<float> tmp)
    {
        BinaryRepeatParams params(1, 1, 1, 8, 16, 0);
        Mul(scratch, h, x, 64, Rows, params);
        MulAddDst(scratch, h[64], x[64], 64, Rows, params);
        ReduceDataBlock<ReduceType::SUM>(tmp, scratch, 64, Rows, 1, 1, 8);
        ReduceDataBlock<ReduceType::SUM>(dst, tmp, 64, Rows / 8, 1, 1, 8);
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> memory;
    GlobalTensor<float> q, k, decay, beta, u;
    GlobalTensor<bfloat16_t> v, y;
    GlobalTensor<State> state;
    GlobalTensor<int32_t> starts, pages;
    MegaKdaVerifyCoreTiling d;
};
}
extern "C" __global__ __aicore__ void mega_kda_verify_core(GM_ADDR q, GM_ADDR k, GM_ADDR decay,
    GM_ADDR beta, GM_ADDR v, GM_ADDR state, GM_ADDR starts, GM_ADDR pages, GM_ADDR u, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MegaKdaVerifyCoreTiling);
    GET_TILING_DATA_WITH_STRUCT(MegaKdaVerifyCoreTiling, dims, tiling);
    if (TILING_KEY_IS(1)) {
        VerifyTile<bfloat16_t> op;
        op.Init(q, k, decay, beta, v, state, starts, pages, u, y, dims);
        op.Process();
    } else if (TILING_KEY_IS(0)) {
        VerifyTile<float> op;
        op.Init(q, k, decay, beta, v, state, starts, pages, u, y, dims);
        op.Process();
    }
}
