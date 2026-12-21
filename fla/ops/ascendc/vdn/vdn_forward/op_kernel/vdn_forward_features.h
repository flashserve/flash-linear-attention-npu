// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_NPU_VDN_FORWARD_FEATURES_H
#define FLA_NPU_VDN_FORWARD_FEATURES_H

#include "vdn_forward_buffers.h"
#include "vdn_forward_cube_conv.h"
#include "vdn_forward_math.h"
#include "vdn_forward_vector.h"

using namespace VdnBuffer;

struct Addresses {
    GM_ADDR p[BufferCount];
    int f, h, bridgePanel, steps, conv, seed;
    GM_ADDR extra[8];
    int alphaBf16;
    int textStride[6];
    int width, length, textSteps;
    float textScale;
    int tokens, span, left;
    float twiceScale, negativeScaleSquared;
};
namespace Front {
using namespace AscendC;
constexpr int D = 128;
#if defined(__DAV_VEC__)
// Build the two gather tables once per launch, distributed over the AIVs.
// The panel barrier after SeedBanks makes the indices visible to every AIV.
__aicore__ inline void InitGatherOffsets(GM_ADDR dst)
{
    constexpr int chunk = 128;
    GlobalTensor<uint32_t> table;
    table.SetGlobalBuffer((__gm__ uint32_t *)dst);
    LocalTensor<uint32_t> ub(TPosition::VECCALC, 0, chunk);
    for (int start = GetBlockIdx() * chunk; start < GATHER_COUNT; start += GetBlockNum() * GetSubBlockNum() * chunk) {
        const int count = start + chunk <= GATHER_COUNT ? chunk : GATHER_COUNT - start;
        for (int i = 0; i < count; ++i) {
            const int idx = start + i;
            uint32_t offset;
            if (idx < 6400) {
                // Expand a depthwise 5x5 filter into diagonal 16x16 blocks.
                const int lane = (idx / 16) % 16;
                offset = lane == idx % 16 ? 2 * (lane * 25 + idx / 256) : 800;
            } else if (idx < 6480) {
                offset = 2 * ((idx % 16) * 5 + (idx - 6400) / 16);
            } else {
                const int pos = idx - 6480;
                const int group = pos / 512, row = pos / 16 % 32;
                offset = 2 * ((row * 16 + group) * 16 + pos % 16);
            }
            ub.SetValue(i, offset);
        }
        // Only the scalar producer and the outgoing DMA share this buffer.
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(table[start], ub, count);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
    // SeedBanks reuses UB offset zero on both the vector and MTE2 pipelines.
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

__aicore__ inline void Pack(GM_ADDR src, GM_ADDR packed, GM_ADDR tables, int frames, int heads, int S)
{
    constexpr int tokens = 32, groups = 16, lanes = 16, elems = tokens * groups * lanes;
    AscendC::GlobalTensor<uint16_t> input, output;
    AscendC::GlobalTensor<uint32_t> offsets;
    input.SetGlobalBuffer((__gm__ uint16_t *)src);
    output.SetGlobalBuffer((__gm__ uint16_t *)packed);
    offsets.SetGlobalBuffer((__gm__ uint32_t *)(tables + 6480 * 4));
    AscendC::LocalTensor<uint16_t> u(AscendC::TPosition::VECCALC, 0, 2 * elems);
    AscendC::LocalTensor<uint32_t> index(AscendC::TPosition::VECCALC, 2 * elems * sizeof(uint16_t), elems);
    DataCopy(index, offsets, elems);
    PipeBarrier<PIPE_ALL>();
    int c1 = heads * 8, panels = (c1 + groups - 1) / groups, rows = (S + tokens - 1) / tokens;
    for (int job = GetBlockIdx(); job < frames * rows * panels; job += GetBlockNum() * GetSubBlockNum()) {
        int f = job / (rows * panels), t = job / panels % rows * tokens, c = job % panels * groups;
        uint16_t nr = S - t < tokens ? S - t : tokens, nc = c1 - c < groups ? c1 - c : groups;
        DataCopy(u, input[((int64_t(f) * S + t) * c1 + c) * lanes], {nr, nc, uint16_t(c1 - nc), uint16_t(groups - nc)});
        PipeBarrier<PIPE_ALL>();
        Gather(u[elems], u, index, 0, nc * tokens * lanes);
        PipeBarrier<PIPE_ALL>();
        // One strided store for all channel groups. The 5HD path bounds
        // the pitch by the two L1 input planes.
        DataCopy(output[((int64_t(f) * c1 + c) * S + t) * lanes], u[elems],
                 {nc, nr, uint16_t(tokens - nr), uint16_t(S - nr)});
        PipeBarrier<PIPE_ALL>();
    }
}
__aicore__ inline void Unpack(GM_ADDR src, GM_ADDR dst, int f, int h, int S)
{
    AscendC::GlobalTensor<bfloat16_t> a, b;
    a.SetGlobalBuffer((__gm__ bfloat16_t *)src);
    b.SetGlobalBuffer((__gm__ bfloat16_t *)dst);
    // 512 tokens x 128 BF16 fit in 128 KiB, independent of the grid.
    constexpr int chunk = 512;
    AscendC::LocalTensor<bfloat16_t> ub(AscendC::TPosition::VECCALC, 0, chunk * D);
    for (int j = GetBlockIdx(); j < f * h; j += GetBlockNum() * GetSubBlockNum()) {
        for (int t = 0; t < S; t += chunk) {
            const int n = S - t < chunk ? S - t : chunk;
            for (int z = 0; z < 8; ++z)
                DataCopy(ub[z * 16], a[((int64_t(j) * 8 + z) * S + t) * 16], {uint16_t(n), 1, 0, 7});
            PipeBarrier<PIPE_ALL>();
            DataCopy(b[(int64_t(j) * S + t) * D], ub, n * D);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
__aicore__ inline void PackWeights(GM_ADDR sp, GM_ADDR tm, GM_ADDR filter, GM_ADDR weights, GM_ADDR lut, int h)
{
    AscendC::GlobalTensor<uint16_t> a, t, b, u;
    a.SetGlobalBuffer((__gm__ uint16_t *)sp);
    t.SetGlobalBuffer((__gm__ uint16_t *)tm);
    b.SetGlobalBuffer((__gm__ uint16_t *)filter);
    u.SetGlobalBuffer((__gm__ uint16_t *)weights);
    AscendC::LocalTensor<uint16_t> buf(AscendC::TPosition::VECCALC, 0, 8000);
    auto m = buf[6400], x = buf[6816], o = buf[6896];
    AscendC::LocalTensor<uint32_t> indices(AscendC::TPosition::VECCALC, 32768, 6480);
    AscendC::GlobalTensor<uint32_t> offsets;
    offsets.SetGlobalBuffer((__gm__ uint32_t *)lut);
    DataCopy(indices, offsets, 6480);
    Duplicate(m[400], uint16_t(0), 16);
    PipeBarrier<PIPE_ALL>();
    for (int j = GetBlockIdx(); j < h * 8; j += GetBlockNum() * GetSubBlockNum()) {
        DataCopy(m, a[j * 400], 400);
        DataCopy(x, t[j * 80], 80);
        PipeBarrier<PIPE_ALL>();
        Gather(buf, m, indices, 0, 6400);
        Gather(o, x, indices[6400], 0, 80);
        PipeBarrier<PIPE_ALL>();
        DataCopy(b[j * 6400], buf, 6400);
        for (int k = 0; k < 5; ++k)
            DataCopy(u[k * h * 128 + j * 16], o[k * 16], 16);
        PipeBarrier<PIPE_ALL>();
    }
}
__aicore__ inline void SeedBanks(Addresses g, bool eyesOnly = false)
{
    AscendC::LocalTensor<float> ub(AscendC::TPosition::VECCALC, 0, 16384);
    AscendC::GlobalTensor<float> eye, p, s, init;
    eye.SetGlobalBuffer((__gm__ float *)g.p[Eye]);
    p.SetGlobalBuffer((__gm__ float *)g.p[Prefix]);
    s.SetGlobalBuffer((__gm__ float *)g.p[Suffix]);
    init.SetGlobalBuffer((__gm__ float *)g.p[Seed]);
    if (GetBlockIdx() == 0) {
        Duplicate(ub, 0.f, 16384);
        PipeBarrier<PIPE_ALL>();
        for (int d = 0; d < 128; ++d)
            ub.SetValue(d * 129, 1.f);
        PipeBarrier<PIPE_ALL>();
        DataCopy(eye, ub, 16384);
        PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<float> twoEye;
        twoEye.SetGlobalBuffer((__gm__ float *)g.p[TwoEye]);
        Muls(ub, ub, 2.0f, 16384);
        PipeBarrier<PIPE_ALL>();
        DataCopy(twoEye, ub, 16384);
        PipeBarrier<PIPE_ALL>();
    }
    if (eyesOnly)
        return;
    for (int j = GetBlockIdx(); j < g.h; j += GetBlockNum() * GetSubBlockNum()) {
        if (g.seed)
            DataCopy(ub, init[j * 16384], 16384);
        else
            Duplicate(ub, 0.f, 16384);
        PipeBarrier<PIPE_ALL>();
        DataCopy(p[j * 16384], ub, 16384);
        DataCopy(s[(int64_t(g.f) * g.h + j) * 16384], ub, 16384);
        PipeBarrier<PIPE_ALL>();
    }
}
__aicore__ inline void CastKeys(Addresses g, int tokens)
{
    AscendC::LocalTensor<float> vals(AscendC::TPosition::VECCALC, 0, 4096);
    auto factors = vals[4096], scales = vals[8192];
    auto bf = vals[8256].ReinterpretCast<bfloat16_t>();
    auto bt = bf[4096];
    AscendC::GlobalTensor<bfloat16_t> k, b;
    k.SetGlobalBuffer((__gm__ bfloat16_t *)g.p[Key]);
    b.SetGlobalBuffer((__gm__ bfloat16_t *)g.p[Beta]);
    AscendC::GlobalTensor<float> x, w;
    x.SetGlobalBuffer((__gm__ float *)g.p[K32]);
    w.SetGlobalBuffer((__gm__ float *)g.p[WK32]);
    auto repeated = vals[11008];
    int rows = g.f * g.h * tokens;
    for (int j = GetBlockIdx(); j < (rows + 31) / 32; j += GetBlockNum() * GetSubBlockNum()) {
        int r = 32 * j;
        int n = rows - r < 32 ? rows - r : 32;
        DataCopy(bf, k[int64_t(r) * 128], n * 128);
        DataCopyPad(bt, b[r], {1, uint32_t(2 * n), 0, 0, 0}, {true, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(vals, bf, AscendC::RoundMode::CAST_NONE, n * 128);
        Cast(scales, bt, AscendC::RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        // Expand each scalar to one 32-byte block. Each Mul reuses that
        // block eight times and advances one block per token.
        Brcb(repeated, scales, (n + 7) / 8, {1, 8});
        PipeBarrier<PIPE_ALL>();
        DataCopy(x[int64_t(r) * 128], vals, n * 128);
        Mul(factors, vals, repeated, 64, n, {1, 1, 0, 16, 16, 1});
        Mul(factors[64], vals[64], repeated, 64, n, {1, 1, 0, 16, 16, 1});
        PipeBarrier<PIPE_ALL>();
        DataCopy(w[int64_t(r) * 128], factors, n * 128);
        PipeBarrier<PIPE_ALL>();
    }
}
__aicore__ inline void CastB(Addresses g)
{
    AscendC::GlobalTensor<bfloat16_t> src;
    AscendC::GlobalTensor<float> dst;
    src.SetGlobalBuffer((__gm__ bfloat16_t *)g.p[B16]);
    dst.SetGlobalBuffer((__gm__ float *)g.p[B32]);
    AscendC::LocalTensor<float> v(AscendC::TPosition::VECCALC, 0, 8192);
    auto b = v[8192].ReinterpretCast<bfloat16_t>();
    for (int j = GetBlockIdx(); j < g.f * g.h * 2; j += GetBlockNum() * GetSubBlockNum()) {
        int64_t off = int64_t(j) * 8192;
        DataCopy(b, src[off], 8192);
        PipeBarrier<PIPE_ALL>();
        Cast(v, b, AscendC::RoundMode::CAST_NONE, 8192);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[off], v, 8192);
        PipeBarrier<PIPE_ALL>();
    }
}
#endif
#if defined(__DAV_VEC__)
// The text solve sets its own initial iterate to textScale * I.
__aicore__ inline void InitText(Addresses g)
{
    VdnNewton::Init(g.p[GramA], g.p[SystemMatrix], nullptr, g.p[Eye], g.h, 0.f, 0.f);
}
__aicore__ inline void InitVideo(Addresses g)
{
    VdnNewton::Init(g.p[GramA], g.p[SystemMatrix], g.p[First], g.p[Eye], g.f * g.h, g.twiceScale,
                    g.negativeScaleSquared);
}
__aicore__ inline void PackProjection(Addresses g, bool value, GM_ADDR packed, GM_ADDR filter)
{
    PackWeights(g.p[value ? Vsp : Ksp], g.p[value ? Vtm : Ktm], filter, g.p[value ? VTime : KTime], g.p[ConvOffsets],
                g.h);
    Pack(g.p[value ? V : K], packed, g.p[ConvOffsets], g.span, g.h, g.tokens);
}
__aicore__ inline void Temporal(Addresses g, bool value, int first, int count)
{
    const int64_t row = int64_t(first) * g.h * g.tokens;
    const int64_t offset = row * D * sizeof(bfloat16_t);
    if (value)
        VdnVector::Transform<true, true>(g.p[Panel], g.p[Value] + offset, g.p[Beta] + row * sizeof(bfloat16_t),
                                         g.p[VTime], count, g.h, g.tokens, first + g.left, g.span);
    else
        VdnVector::Transform<true, false>(g.p[Panel], g.p[Key] + offset, nullptr, g.p[KTime], count, g.h, g.tokens,
                                          first + g.left, g.span);
}
__aicore__ inline void QueryFeatures(Addresses g, int first, int count)
{
    if (!count)
        return;
    const int64_t bytes = int64_t(first) * g.h * g.tokens * D * sizeof(bfloat16_t);
    VdnVector::Transform<false, false>(g.p[Q] + bytes, g.p[Query] + bytes, nullptr, nullptr, count, g.h, g.tokens);
}
#endif
#if defined(__DAV_CUBE__)
__aicore__ inline void Spatial(Addresses g, GM_ADDR packed, GM_ADDR filter, int height, int width, int first, int count)
{
    const int64_t bytes = int64_t(first) * g.h * g.tokens * D * sizeof(bfloat16_t);
    VdnCubeConv::Spatial((__gm__ bfloat16_t *)(packed + bytes), (__gm__ bfloat16_t *)filter,
                         (__gm__ bfloat16_t *)(g.p[ConvOut] + bytes), count, g.h, height, width);
}
__aicore__ inline void GramAProduct(Addresses g)
{
    VdnMath::Gram<float>(g.p[WK32], g.p[K32], g.p[GramA], g.f * g.h, g.tokens);
}
__aicore__ inline void GramBProduct(Addresses g)
{
    VdnMath::Gram<bfloat16_t>(g.p[Value], g.p[Key], g.p[B16], g.f * g.h, g.tokens);
}
#endif
// Split space-time work at a whole AIC frame group. A complete window
// becomes consumable as soon as its final right neighbour is published.
__aicore__ inline void ConvPipeline(Addresses g, int height, int width)
{
    const int groups = (GetBlockNum() + 3) / 4;
    const int half = ((g.span / 2 + groups / 2) / groups) * groups;
    const int split = half > 0 && half < g.span ? half : g.span;
    const int ready = split == g.span ? g.f : split - g.left - 2;
    const int keys = ready < 0 ? 0 : (ready < g.f ? ready : g.f);
    const int values = keys < (g.f + 7) / 8 ? keys : (g.f + 7) / 8;
    auto packedV = g.p[Query], filterV = g.p[B32];
#if defined(__DAV_VEC__)
    PackProjection(g, false, g.p[Packed], g.p[Filter]);
#endif
    SyncAll<false>();
    for (int wave = 0; wave < 5; ++wave) {
#if defined(__DAV_CUBE__)
        if (wave < 4) {
            const bool value = wave >= 2, back = wave % 2;
            const int count = back ? g.span - split : split;
            if (count)
                Spatial(g, value ? packedV : g.p[Packed], value ? filterV : g.p[Filter], height, width,
                        back ? split : 0, count);
        } else
            GramAProduct(g);
#else
        if (wave == 0)
            PackProjection(g, true, packedV, filterV);
        else {
            const bool back = (wave - 1) % 2, value = wave > 2;
            const int first = back ? split : 0, count = back ? g.span - split : split;
            const int64_t bytes = int64_t(first) * g.h * g.tokens * D * 2;
            if (count)
                Unpack(g.p[ConvOut] + bytes, g.p[Panel] + bytes, count, g.h, g.tokens);
            SyncAll<true>();
            const int early = value ? values : keys;
            const int start = back ? early : 0, n = back ? g.f - early : early;
            if (n)
                Temporal(g, value, start, n);
            if (wave == 3)
                CastKeys(g, g.tokens);
        }
#endif
        SyncAll<false>();
    }
}
} // namespace Front

#endif // FLA_NPU_VDN_FORWARD_FEATURES_H
