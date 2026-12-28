// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "metadata.h"
#include "state_channel.h"
#include "prepare/arch22/chunk_kda_fwd_prepare_vector.h"
#include "prepare/arch22/chunk_kda_fwd_prepare_cube.h"

namespace FlashKdaCp {
using namespace AscendC;
using KdaPrepare::Arch22::Gm;

constexpr int K = 128;
constexpr int BT = 64;
constexpr int TILE = BT * K;
constexpr int HALF_H = K * K / 2;
constexpr int HALF_X = TILE / 2;
constexpr int LANE_BYTES = STATE_BYTES / 2 + 2 * LINE_BYTES;


// Cache only the Prepare outputs. All recurrent steps share one state workspace.
template<int Tiles>
struct TileCache {
    uint8_t prepare[KdaPrepare::Arch22::GroupBytes];
    // C0 uses the full Prepare ABI. Batched paths consume only the
    // last valid row of the accumulated gate in each chunk.
#ifdef FLA_CP_OVERLAP_SCAN
    // Full Qg rows use output storage. Reserve the second head prefix in the saved space.
    static constexpr int Capacity = Tiles == 1 ? 1 : Tiles + 32;
    float gk[Tiles == 1 ? TILE : Capacity * K];
    bfloat16_t w[TILE * Capacity], u[TILE * Capacity], kg[TILE * Capacity], qg[TILE], aqk[BT * BT * Capacity];
#else
    float gk[Tiles == 1 ? TILE : Tiles * K];
    bfloat16_t w[TILE * Tiles], u[TILE * Tiles], kg[TILE * Tiles], qg[TILE * Tiles], aqk[BT * BT * Tiles];
#endif
    bfloat16_t shadow[K * K], x[TILE];
    float product[TILE], delta[K * K];
};

using Scratch = TileCache<1>;

template<class T>
__aicore__ inline GM_ADDR Bytes(__gm__ T* p)
{
    return reinterpret_cast<GM_ADDR>(p);
}

template<HardEvent Event>
__aicore__ inline void Fence(TPipe& pipe)
{
    const auto id = pipe.AllocEventID<Event>();
    SetFlag<Event>(id);
    WaitFlag<Event>(id);
    pipe.ReleaseEventID<Event>(id);
}

// L1 left and right occupy 32 KiB each. Each call retires both L0 inputs.
// A product is either consumed once by Fixpipe or retained in L0C for accumulation.
template<int Rows, int Depth, bool Transpose = false>
__aicore__ inline void Multiply(TPipe& pipe, GM_ADDR lhs, GM_ADDR rhs, bool init = true)
{
    LocalTensor<bfloat16_t> l(TPosition::A1, 0, 16384);
    LocalTensor<bfloat16_t> r(TPosition::A1, 32768, 16384);
    LocalTensor<bfloat16_t> a(TPosition::A2, 0, 16384);
    LocalTensor<bfloat16_t> b(TPosition::B2, 0, 16384);
    Nd2NzParams cp{};
    cp.ndNum = cp.dstNzNStride = 1;
    cp.nValue = cp.dstNzC0Stride = Transpose ? Depth : Rows;
    cp.dValue = cp.srcDValue = Transpose ? Rows : Depth;
    DataCopy(l, Gm<bfloat16_t>(lhs), cp);
    cp.nValue = cp.dstNzC0Stride = Depth;
    cp.dValue = cp.srcDValue = K;
    DataCopy(r, Gm<bfloat16_t>(rhs), cp);
    Fence<HardEvent::MTE2_MTE1>(pipe);
    LoadData2DParams la{};
    if constexpr (Transpose) {
        la.ifTranspose = true;
        la.repeatTimes = Rows * Depth / 256;
        la.srcStride = 1;
        LoadData(a, l, la);
    } else {
        la.repeatTimes = Depth / 16;
        la.srcStride = Rows / 16;
        for (int i = 0; i < Rows; i += 16) {
            LoadData(a[i * Depth], l[i * 16], la);
        }
    }
    LoadData3DParamsV2<bfloat16_t> lb{};
    lb.l1H = 1;
    lb.l1W = lb.mExtension = Depth;
    lb.channelSize = lb.kExtension = K;
    lb.strideW = lb.strideH = lb.filterW = lb.filterH = 1;
    lb.dilationFilterW = lb.dilationFilterH = 1;
    lb.enTranspose = true;
    LoadData(b, r, lb);
    Fence<HardEvent::MTE1_MTE2>(pipe);
    Fence<HardEvent::MTE1_M>(pipe);
    MmadParams mm{};
    mm.m = Rows;
    mm.k = Depth;
    mm.n = K;
    mm.cmatrixInitVal = init;
    Mmad(LocalTensor<float>(TPosition::CO1, 0, 16384), a, b, mm);
    Fence<HardEvent::M_MTE1>(pipe);
}

template<class T, int Rows>
__aicore__ inline void Store(TPipe& pipe, GM_ADDR dst, int valid, int stride = K)
{
    Fence<HardEvent::M_FIX>(pipe);
    auto p = FixpipeParamsV220(K, valid, Rows, stride, false);
    p.quantPre = sizeof(T) == 4 ? QuantMode_t::NoQuant : QuantMode_t::F322BF16;
    Fixpipe<T, float, CFG_ROW_MAJOR>(Gm<T>(dst), LocalTensor<float>(TPosition::CO1, 0, 16384), p);
    Fence<HardEvent::FIX_M>(pipe);
}

template<bool Output = true, int Tiles>
__aicore__ inline void CubeStep(__gm__ TileCache<Tiles>& s, GM_ADDR out, int valid, int stride, int tile = 0)
{
    TPipe pipe;
    CrossCoreWaitFlag<2, PIPE_MTE2>(0);
    Multiply<BT, K>(pipe, Bytes(s.w + tile * TILE), Bytes(s.shadow));
    Store<float, BT>(pipe, Bytes(s.product), BT);
    CrossCoreSetFlag<2, PIPE_FIX>(1);
    CrossCoreWaitFlag<2, PIPE_MTE2>(2);
    Multiply<K, BT, true>(pipe, Bytes(s.kg + tile * TILE), Bytes(s.x));
    Store<float, K>(pipe, Bytes(s.delta), K);
    if constexpr (Output) {
        Multiply<BT, K>(pipe, Bytes(s.qg + tile * TILE), Bytes(s.shadow));
        Multiply<BT, BT>(pipe, Bytes(s.aqk + tile * BT * BT), Bytes(s.x), false);
        Store<bfloat16_t, BT>(pipe, out, valid, stride);
    }
    CrossCoreSetFlag<2, PIPE_FIX>(3);
}

template<int Tiles>
__aicore__ inline void VectorStep(__gm__ TileCache<Tiles>& s, GM_ADDR h, int valid, GM_ADDR entry, GM_ADDR tail,
                                  int tile = 0)
{
    TPipe pipe;
    const uint32_t lane = GetSubBlockIdx();
    const uint32_t row = lane * HALF_H;
    const uint32_t token = lane * HALF_X;
    LocalTensor<float> state(TPosition::VECCALC, 0, HALF_H);
    LocalTensor<float> work(TPosition::VECCALC, 32768, HALF_H);
    LocalTensor<float> residual(TPosition::VECCALC, 65536, HALF_X);
    LocalTensor<bfloat16_t> tmp(TPosition::VECCALC, 81920, HALF_H);
    LocalTensor<float> decay(TPosition::VECCALC, 98304, K / 2);
    DataCopy(state, Gm<float>(h)[row], HALF_H);
    DataCopy(decay, Gm<float>(Bytes(s.gk + tile * TILE))[(valid - 1) * K + lane * K / 2], K / 2);
    Fence<HardEvent::MTE2_V>(pipe);
    if (entry) {
        Fence<HardEvent::MTE2_MTE3>(pipe);
        DataCopy(Gm<float>(entry)[row], state, HALF_H);
        Fence<HardEvent::MTE3_V>(pipe);
    }
    Cast(tmp, state, RoundMode::CAST_RINT, HALF_H);
    Fence<HardEvent::V_MTE3>(pipe);
    DataCopy(Gm<bfloat16_t>(Bytes(s.shadow))[row], tmp, HALF_H);
    CrossCoreSetFlag<2, PIPE_MTE3>(0);
    Fence<HardEvent::MTE3_MTE2>(pipe);
    DataCopy(tmp, Gm<bfloat16_t>(Bytes(s.u + tile * TILE))[token], HALF_X);
    CrossCoreWaitFlag<2, PIPE_MTE2>(1);
    DataCopy(work, Gm<float>(Bytes(s.product))[token], HALF_X);
    Fence<HardEvent::MTE2_V>(pipe);
    Cast(residual, tmp, RoundMode::CAST_NONE, HALF_X);
    PipeBarrier<PIPE_V>();
    Sub(residual, residual, work, HALF_X);
    PipeBarrier<PIPE_V>();
    Cast(tmp, residual, RoundMode::CAST_RINT, HALF_X);
    if (valid < BT) {
        const int start = lane * BT / 2;
        const int count = valid <= start ? 0 : (valid - start < BT / 2 ? valid - start : BT / 2);
        if (count < BT / 2) {
            PipeBarrier<PIPE_V>();
            Duplicate(tmp[count * K], bfloat16_t(0), HALF_X - count * K);
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<bfloat16_t>(Bytes(s.kg + tile * TILE))[token + count * K], tmp[count * K], HALF_X - count * K);
        }
    }
    Fence<HardEvent::V_MTE3>(pipe);
    DataCopy(Gm<bfloat16_t>(Bytes(s.x))[token], tmp, HALF_X);
    CrossCoreSetFlag<2, PIPE_MTE3>(2);
    Exp(decay, decay, K / 2);
    Fence<HardEvent::V_S>(pipe);
    for (int i = 0; i < K / 2; ++i) {
        Muls(state[i * K], state[i * K], decay.GetValue(i), K);
    }
    Fence<HardEvent::V_MTE2>(pipe);
    CrossCoreWaitFlag<2, PIPE_MTE2>(3);
    DataCopy(work, Gm<float>(Bytes(s.delta))[row], HALF_H);
    Fence<HardEvent::MTE2_V>(pipe);
    PipeBarrier<PIPE_V>();
    Add(state, state, work, HALF_H);
    Fence<HardEvent::V_MTE3>(pipe);
    DataCopy(Gm<float>(h)[row], state, HALF_H);
    if (tail) {
        DataCopy(Gm<float>(tail)[row], state, HALF_H);
    }
    Fence<HardEvent::MTE3_MTE2>(pipe);
    Fence<HardEvent::MTE3_V>(pipe);
}

template<class Cache>
__aicore__ inline void Bind(KdaPrepare::PrepareKernelArgs& a, __gm__ Cache& s, int valid)
{
    a.workspace = Bytes(s.prepare);
    a.gk = Bytes(s.gk);
    a.w = Bytes(s.w);
    a.u = Bytes(s.u);
    a.qgScaled = Bytes(s.qg);
    a.kg = Bytes(s.kg);
    a.aqk = Bytes(s.aqk);
    auto& t = a.tiling;
    t.batch = t.seqNum = t.totalChunks = t.usedCoreNum = 1;
    t.headsPerPartition = t.qkHeadNum = t.valueHeadNum = 1;
    t.seqLen = valid;
    t.normMode = t.betaMode = 1;
    t.gateMode = 2;
    t.useExp2 = false;
    t.scale = 0.08838834764831845F;
}

} // namespace FlashKdaCp
