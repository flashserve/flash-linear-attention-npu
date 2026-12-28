// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "flashgdn_features.h"

#if defined(__DAV_C220_VEC__)
namespace FlashGdn::Features {
namespace InputStage {
using namespace AscendC;

template <class T>
__aicore__ inline LocalTensor<T> Ub(uint32_t offset, uint32_t count)
{
    return LocalTensor<T>(TPosition::VECCALC, offset, count);
}

template <class T>
__aicore__ inline GlobalTensor<T> Gm(GM_ADDR ptr)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr));
    return tensor;
}

template <HardEvent Event>
__aicore__ inline void Fence()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

// 两侧行距均以元素计。GM 只传有效字节，UB 侧按 32B 补齐后再跳过整块。
template <bool Store, class T>
__aicore__ inline void CopyRows(GlobalTensor<T> gm, LocalTensor<T> ub, uint32_t rows, uint32_t cols,
                                uint64_t gmStride, uint32_t ubStride)
{
    constexpr uint32_t block = 32 / sizeof(T);
    const uint32_t padded = (cols + block - 1) / block * block;
    const uint32_t localGap = (ubStride - padded) / block;
    const uint64_t gap = (gmStride - cols) * sizeof(T);
    const bool contiguous = gap == 0 && cols == ubStride;
    const uint32_t bytes = (contiguous ? rows : 1) * cols * sizeof(T);
    const bool split = gap > UINT32_MAX;
    const uint16_t blocks = split || contiguous ? 1 : static_cast<uint16_t>(rows);
    const uint32_t gmGap = split ? 0 : static_cast<uint32_t>(gap);
    for (uint32_t i = 0; i < rows; i += split ? 1 : rows) {
        if constexpr (Store) {
            const DataCopyExtParams copy{blocks, bytes, localGap, gmGap, 0};
            DataCopyPad(gm[i * gmStride], ub[i * ubStride], copy);
        } else {
            const DataCopyExtParams copy{blocks, bytes, gmGap, localGap, 0};
            const DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(padded - cols), 0};
            DataCopyPad(ub[i * ubStride], gm[i * gmStride], copy, pad);
        }
    }
}

// 每个任务独占一个物理 (batch, key head, token tile)，不按 GVA 的 value head 重算。
// Q/K 的搬入、写回区和 rstd 各自独立；两个 kind 顺序复用 FP32 计算区。
constexpr uint32_t kRows = 64;
constexpr uint32_t kElements = kRows * 128;
constexpr uint32_t kRawBytes = kElements * sizeof(bfloat16_t);
constexpr uint32_t kFp = 2 * kRawBytes;
constexpr uint32_t kSquare = kFp + kElements * sizeof(float);
constexpr uint32_t kPair = kSquare + kElements * sizeof(float);
constexpr uint32_t kBroadcast = kPair + kRows * 64 * sizeof(float);
constexpr uint32_t kRstd = kBroadcast + kRows * 8 * sizeof(float);
constexpr uint32_t kOnes = kRstd + 2 * kRows * sizeof(float);
constexpr uint32_t kNormEnd = kOnes + kRows * sizeof(float);
static_assert(kNormEnd == 117504);

__aicore__ inline void Normalize(LocalTensor<bfloat16_t> raw, LocalTensor<float> rstd, uint32_t rows)
{
    auto fp = Ub<float>(kFp, kElements);
    auto square = Ub<float>(kSquare, kElements);
    auto pair = Ub<float>(kPair, kRows * 64);
    auto broadcast = Ub<float>(kBroadcast, kRows * 8);
    const uint8_t repeat = static_cast<uint8_t>(rows);
    Cast(fp, raw, RoundMode::CAST_NONE, rows * 128);
    PipeBarrier<PIPE_V>();
    Mul(square, fp, fp, rows * 128);
    PipeBarrier<PIPE_V>();
    // 与 arch22 相同的归约树和舍入点：先折叠两个 64，再按行求和、开方、取倒数。
    Add(pair, square, square[64], 64, repeat, {1, 1, 1, 8, 16, 16});
    Duplicate(rstd, 0.0f, kRows); // Brcb 的尾组也读取 8 个值。
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    WholeReduceSum(rstd, pair, 64, repeat, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Adds(rstd, rstd, 1e-6f, rows);
    PipeBarrier<PIPE_V>();
    Sqrt(rstd, rstd, rows);
    PipeBarrier<PIPE_V>();
    Div(rstd, Ub<float>(kOnes, kRows), rstd, rows);
    PipeBarrier<PIPE_V>();
    Brcb(broadcast, rstd, static_cast<uint8_t>((rows + 7) / 8), {1, 8});
    PipeBarrier<PIPE_V>();
    Mul(fp, fp, broadcast, 64, repeat, {1, 1, 0, 16, 16, 1});
    PipeBarrier<PIPE_V>();
    Mul(fp[64], fp[64], broadcast, 64, repeat, {1, 1, 0, 16, 16, 1});
    PipeBarrier<PIPE_V>();
    Cast(raw, fp, RoundMode::CAST_RINT, rows * 128);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void PrepareQk(const __gm__ FlashGdnFwdTilingData &t, const Buffers &x, uint64_t workers)
{
    const uint64_t tiles = (t.tokens + kRows - 1) / kRows;
    const uint64_t heads = t.keyHeads;
    Duplicate(Ub<float>(kOnes, kRows), 1.0f, kRows);
    PipeBarrier<PIPE_V>();
    for (uint64_t task = GetBlockIdx(); task < t.batch * tiles * heads; task += workers) {
        const uint64_t batch = task / heads / tiles;
        const uint64_t head = task % heads;
        const uint64_t row = task / heads % tiles * kRows;
        const uint32_t rows = static_cast<uint32_t>(t.tokens - row < kRows ? t.tokens - row : kRows);
        const uint64_t bth = (batch * t.tokens + row) * heads + head;
        const uint64_t bht = (batch * heads + head) * t.tokens + row;
        // 上次 MTE3 仍可能读 raw / rstd。V 对 raw 的最后一次写已在 V_MTE3 前结束。
        Fence<HardEvent::MTE3_MTE2>();
        Fence<HardEvent::MTE3_V>();
        for (uint32_t kind = 0; kind < 2; ++kind) {
            const bool tokenMajor = (t.tokenMajorMask & (1U << kind)) != 0;
            auto src = Gm<bfloat16_t>(kind == 0 ? x.q : x.k);
            auto raw = Ub<bfloat16_t>(kind * kRawBytes, kElements);
            CopyRows<false>(src[(tokenMajor ? bth : bht) * 128], raw, rows, 128, tokenMajor ? heads * 128 : 128, 128);
        }
        Fence<HardEvent::MTE2_V>();
        for (uint32_t kind = 0; kind < 2; ++kind) {
            auto raw = Ub<bfloat16_t>(kind * kRawBytes, kElements);
            auto rstd = Ub<float>(kRstd + kind * kRows * sizeof(float), kRows);
            Normalize(raw, rstd, rows);
            Fence<HardEvent::V_MTE3>();
            auto hat = Gm<bfloat16_t>(kind == 0 ? x.qHat : x.kHat);
            CopyRows<true>(hat[bth * 128], raw, rows, 128, heads * 128, 128);
            if (t.features & kKeep) {
                auto dst = Gm<float>(kind == 0 ? x.qRstd : x.kRstd);
                CopyRows<true>(dst[bht], rstd, 1, rows, rows, kRows);
            }
        }
    }
}

// 门控独占另一段 UB。每行 8 个 value head，最后一组不足 8 个时只写有效列。
constexpr uint32_t kGateRows = 128;
constexpr uint32_t kHeads = 8;
constexpr uint32_t kCount = kGateRows * kHeads;
constexpr uint32_t kTileBytes = kCount * sizeof(float);
constexpr uint32_t kRawG = kNormEnd, kRawBeta = kRawG + kTileBytes;
constexpr uint32_t kG = kRawBeta + kTileBytes, kBeta = kG + kTileBytes;
constexpr uint32_t kIndex = kBeta + kTileBytes;
constexpr uint32_t kWork0 = kIndex + kTileBytes, kWork1 = kWork0 + kTileBytes;
constexpr uint32_t kNegA = kWork1 + kTileBytes, kBiasOffset = kNegA + 32;
static_assert(kNormEnd % 32 == 0 && kBiasOffset + 32 <= 192 * 1024);

// BHT 输入才需转置；indices[t,h] = (h * 128 + t) * sizeof(float)，每个 AIV 只构造一次。
__aicore__ inline void InitIndices()
{
    auto tokens = Ub<int32_t>(kWork0, kGateRows);
    auto heads = Ub<int32_t>(kWork1, kHeads);
    auto index = Ub<int32_t>(kIndex, kCount);
    CreateVecIndex(tokens, int32_t{0}, kGateRows);
    CreateVecIndex(heads, int32_t{0}, kHeads);
    PipeBarrier<PIPE_V>();
    Muls(tokens, tokens, int32_t{sizeof(float)}, kGateRows);
    Muls(heads, heads, int32_t{kGateRows * sizeof(float)}, kHeads);
    PipeBarrier<PIPE_V>();
    Brcb(index.template ReinterpretCast<float>(), tokens.template ReinterpretCast<float>(), 16, {1, 8});
    PipeBarrier<PIPE_V>();
    Add(index, index, heads, 8, 128, {1, 1, 1, 1, 1, 0});
    PipeBarrier<PIPE_V>();
}

struct GateTile {
    uint64_t bth, bht, head;
    uint32_t rows, heads;

    __aicore__ inline void Load(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR ptr, bool tokenMajor,
                               uint32_t rawOffset, uint32_t offset) const
    {
        auto src = Gm<float>(ptr);
        if (tokenMajor) {
            CopyRows<false>(src[bth], Ub<float>(offset, kCount), rows, heads, t.valueHeads, kHeads);
        } else {
            auto raw = Ub<float>(rawOffset, kCount);
            if (heads < kHeads) Duplicate(raw[heads * kGateRows], 0.0f, (kHeads - heads) * kGateRows);
            CopyRows<false>(src[bht], raw, heads, rows, t.tokens, kGateRows);
        }
    }

    __aicore__ inline void Store(GM_ADDR ptr, LocalTensor<float> src, uint64_t stride) const
    {
        CopyRows<true>(Gm<float>(ptr)[bth], src, rows, heads, stride, kHeads);
    }
};

__aicore__ inline void ActivateGate(LocalTensor<float> g, uint32_t rows)
{
    auto negA = Ub<float>(kNegA, kHeads);
    auto bias = Ub<float>(kBiasOffset, kHeads);
    auto softplus = Ub<float>(kWork0, kCount);
    auto positive = Ub<float>(kWork1, kCount);
    const uint32_t count = rows * kHeads;
    const uint8_t repeat = static_cast<uint8_t>(rows);
    Exp(negA, negA, kHeads);
    Add(g, g, bias, 8, repeat, {1, 1, 1, 1, 1, 0});
    PipeBarrier<PIPE_V>();
    Muls(negA, negA, -1.0f, kHeads);
    // softplus(z) = max(z, 0) + ln(1 + exp(-abs(z)))，不直接对正的大 z 求指数。
    Abs(softplus, g, count);
    Maxs(positive, g, 0.0f, count);
    PipeBarrier<PIPE_V>();
    Muls(softplus, softplus, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(softplus, softplus, count);
    PipeBarrier<PIPE_V>();
    Adds(softplus, softplus, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Ln(softplus, softplus, count);
    PipeBarrier<PIPE_V>();
    Add(softplus, softplus, positive, count);
    PipeBarrier<PIPE_V>();
    Mul(g, softplus, negA, 8, repeat, {1, 1, 1, 1, 1, 0});
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ActivateBeta(LocalTensor<float> beta, uint32_t count, bool allowNeg)
{
    auto one = Ub<float>(kWork0, kCount);
    Duplicate(one, 1.0f, count);
    Muls(beta, beta, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(beta, beta, count);
    PipeBarrier<PIPE_V>();
    Adds(beta, beta, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Div(beta, one, beta, count);
    PipeBarrier<PIPE_V>();
    if (allowNeg) {
        Muls(beta, beta, 2.0f, count);
        PipeBarrier<PIPE_V>();
    }
}

// 同 Stream32 的树形前缀，按公开 chunk 大小重置。只轮换两个临时槽，保留逐 token 的 gEff。
__aicore__ inline LocalTensor<float> Prefix(LocalTensor<float> g, uint32_t count)
{
    auto src = g;
    uint32_t offset = kWork0;
    for (uint32_t shift = kHeads; ; shift *= 2) {
        auto dst = Ub<float>(offset, kCount);
        Adds(dst, src, 0.0f, shift);
        if (shift < count) Add(dst[shift], src[shift], src, count - shift);
        PipeBarrier<PIPE_V>();
        if (2 * shift >= count) return dst;
        src = dst;
        offset = offset == kWork0 ? kWork1 : kWork0;
    }
}

__aicore__ inline void PrepareTile(const __gm__ FlashGdnFwdTilingData &t, const Buffers &x, const GateTile &tile)
{
    const bool gate = t.features & kGate;
    const bool keep = t.features & kKeep;
    const bool sigmoid = t.features & kSigmoid;
    const bool gBth = t.tokenMajorMask & 8;
    const bool betaBth = t.tokenMajorMask & 16;
    // 关闭上个 task 的 MTE3 读者（g/beta/prefix）及 V 读者（raw/参数），再发本轮搬入。
    Fence<HardEvent::MTE3_MTE2>();
    Fence<HardEvent::MTE3_V>();
    Fence<HardEvent::V_MTE2>();
    if (gate || keep) tile.Load(t, x.g, gBth, kRawG, kG);
    if (sigmoid) tile.Load(t, x.beta, betaBth, kRawBeta, kBeta);
    if (gate) {
        CopyRows<false>(Gm<float>(x.aLog)[tile.head], Ub<float>(kNegA, kHeads), 1, tile.heads, tile.heads, kHeads);
        auto bias = Ub<float>(kBiasOffset, kHeads);
        if (t.features & kBias) {
            CopyRows<false>(Gm<float>(x.dtBias)[tile.head], bias, 1, tile.heads, tile.heads, kHeads);
        } else {
            Duplicate(bias, 0.0f, kHeads);
        }
    }
    PipeBarrier<PIPE_V>();
    Fence<HardEvent::MTE2_V>();
    auto g = Ub<float>(kG, kCount);
    auto beta = Ub<float>(kBeta, kCount);
    const uint32_t count = tile.rows * kHeads;
    auto index = Ub<uint32_t>(kIndex, kCount);
    if ((gate || keep) && !gBth) Gather(g, Ub<float>(kRawG, kCount), index, 0, count);
    if (sigmoid && !betaBth) Gather(beta, Ub<float>(kRawBeta, kCount), index, 0, count);
    PipeBarrier<PIPE_V>();
    if (sigmoid) ActivateBeta(beta, count, t.features & kAllowNeg);
    if (gate) ActivateGate(g, tile.rows);
    Fence<HardEvent::V_MTE3>();
    if (gate) tile.Store(x.gEff, g, t.valueHeads);
    if (sigmoid) tile.Store(x.betaEff, beta, t.valueHeads);
    if (keep) {
        auto prefix = Prefix(g, count);
        Fence<HardEvent::V_MTE3>();
        tile.Store(x.gCumsum, prefix, t.valueHeads);
    }
}

__aicore__ inline void PrepareGates(const __gm__ FlashGdnFwdTilingData &t, const Buffers &x, uint64_t workers)
{
    if (((t.features & (kGate | kKeep)) && !(t.tokenMajorMask & 8)) ||
        ((t.features & kSigmoid) && !(t.tokenMajorMask & 16))) InitIndices();
    const uint64_t groups = (t.valueHeads + kHeads - 1) / kHeads;
    const bool packed = t.isVarlen && (t.features & kKeep);
    const uint64_t chunk = (t.features & kKeep) ? t.chunkSize : kGateRows;
    // 纯逐点激活不依赖 CU。packed 前缀以内部 32 行描述符定位，空序列没有描述符。
    // 每份任务检查相邻的 1/2/4 项，避免 grid-stride 与公开块长共因子导致部分核一直空闲。
    const uint64_t span = packed ? chunk / 32 : 1;
    const uint64_t blocks = packed ? t.prepareTiling.nt : (t.tokens + chunk - 1) / chunk;
    const uint64_t tiles = (blocks + span - 1) / span;
    GlobalTensor<int64_t> cu, indices;
    if (packed) {
        cu = Gm<int64_t>(x.cu);
        indices = Gm<int64_t>(x.indices);
    }
    for (uint64_t task = GetBlockIdx(); task < t.batch * tiles * groups; task += workers) {
        const uint64_t batch = task / groups / tiles;
        const uint64_t first = task / groups % tiles * span;
        const uint64_t head = task % groups * kHeads;
        const uint32_t heads = static_cast<uint32_t>(t.valueHeads - head < kHeads ? t.valueHeads - head : kHeads);
        for (uint64_t i = first; i < first + span && i < blocks; ++i) {
            uint64_t row = i * chunk;
            uint64_t end = t.tokens;
            if (packed) {
                const uint64_t local = indices.GetValue(2 * i + 1);
                if (local % span != 0) continue;
                const uint64_t seq = indices.GetValue(2 * i);
                row = cu.GetValue(seq) + local * 32;
                end = cu.GetValue(seq + 1);
            }
            const uint32_t rows = static_cast<uint32_t>(end - row < chunk ? end - row : chunk);
            GateTile tile{(batch * t.tokens + row) * t.valueHeads + head,
                          (batch * t.valueHeads + head) * t.tokens + row, head, rows, heads};
            PrepareTile(t, x, tile);
        }
    }
}
} // namespace InputStage

__aicore__ inline void PrepareInputs(const __gm__ FlashGdnFwdTilingData &t, const Buffers &x)
{
    const uint64_t workers = static_cast<uint64_t>(AscendC::GetBlockNum()) * AscendC::GetSubBlockNum();
    if (t.features & kNorm) InputStage::PrepareQk(t, x, workers);
    if (t.features & (kGate | kKeep | kSigmoid)) InputStage::PrepareGates(t, x, workers);
    AscendC::PipeBarrier<PIPE_ALL>(); // 外层 SyncAll 后才能用 Stream32 覆盖 UB 并消费结果。
}
} // namespace FlashGdn::Features
#endif
