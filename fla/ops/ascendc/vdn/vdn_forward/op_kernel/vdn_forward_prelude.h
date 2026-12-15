// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_NPU_VDN_FORWARD_PRELUDE_H
#define FLA_NPU_VDN_FORWARD_PRELUDE_H

#include "vdn_forward_features.h"
namespace Prelude {
using namespace AscendC;
// Convert directly into video scratch. These operands are dead before text or video Gram A starts.
__aicore__ inline void CastAlphaInputs(Addresses &g)
{
    if (!g.alphaBf16)
        return;
    const int sizes[5] = {g.f * g.width, 128 * g.width, g.h * 128 * 128, g.h * 128, g.h};
    int64_t offset = 0;
    for (int i = 0; i < 5; ++i) {
        if (!(g.alphaBf16 & (1 << i)))
            continue;
        GM_ADDR dst = g.p[K32] + offset * sizeof(float);
#if defined(__DAV_VEC__)
        constexpr int chunk = 2048;
        AscendC::LocalTensor<bfloat16_t> buffer(AscendC::TPosition::VECCALC, 0, chunk);
        AscendC::LocalTensor<float> result(AscendC::TPosition::VECCALC, chunk * 2, chunk);
        AscendC::GlobalTensor<bfloat16_t> source;
        AscendC::GlobalTensor<float> converted;
        source.SetGlobalBuffer((__gm__ bfloat16_t *)g.extra[i]);
        converted.SetGlobalBuffer((__gm__ float *)dst);
        for (int first = GetBlockIdx() * chunk; first < sizes[i]; first += GetBlockNum() * GetSubBlockNum() * chunk) {
            const uint32_t count = sizes[i] - first < chunk ? sizes[i] - first : chunk;
            DataCopyPad(buffer, source[first], {1, count * 2, 0, 0, 0}, {false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            Cast(result, buffer, AscendC::RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(converted[first], result, {1, count * 4, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
#endif
        g.extra[i] = dst;
        offset += (sizes[i] + 7) / 8 * 8;
    }
    SyncAll<false>();
}
#if defined(__DAV_VEC__)
__aicore__ inline GM_ADDR PackText(Addresses g, int input, int stride, GM_ADDR workspace)
{
    const int rowStride = g.textStride[stride], headStride = g.textStride[stride + 1];
    if (rowStride == g.h * 128 && headStride == 128)
        return g.extra[input];
    AscendC::GlobalTensor<uint16_t> source, dest;
    source.SetGlobalBuffer((__gm__ uint16_t *)g.extra[input]);
    dest.SetGlobalBuffer((__gm__ uint16_t *)workspace);
    AscendC::LocalTensor<uint16_t> ub(AscendC::TPosition::VECCALC, 0, 32 * 128);
    const int tiles = (g.length + 31) / 32;
    for (int job = GetBlockIdx(); job < g.h * tiles; job += GetBlockNum() * GetSubBlockNum()) {
        const int head = job / tiles, first = (job % tiles) * 32;
        const uint16_t rows = g.length - first < 32 ? g.length - first : 32;
        DataCopyExtParams read{rows, 256, uint32_t(rowStride - 128) * 2, 0, 0};
        DataCopyPad(ub, source[int64_t(first) * rowStride + head * headStride], read, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams write{rows, 256, 0, uint32_t(g.h - 1) * 256, 0};
        DataCopyPad(dest[(int64_t(first) * g.h + head) * 128], ub, write);
        PipeBarrier<PIPE_ALL>();
    }
    return workspace;
}
__aicore__ inline GM_ADDR PackBeta(Addresses g)
{
    const int headStride = g.textStride[4], rowStride = g.textStride[5];
    if (headStride == g.length && rowStride == 1)
        return g.extra[7];
    AscendC::GlobalTensor<uint16_t> src, dst;
    src.SetGlobalBuffer((__gm__ uint16_t *)g.extra[7]);
    dst.SetGlobalBuffer((__gm__ uint16_t *)g.p[Packed]);
    AscendC::LocalTensor<uint16_t> ub(AscendC::TPosition::VECCALC, 0, 64 * 16);
    const int tiles = (g.length + 63) / 64;
    for (int job = GetBlockIdx(); job < g.h * tiles; job += GetBlockNum() * GetSubBlockNum()) {
        const int head = job / tiles, first = (job % tiles) * 64;
        const uint16_t rows = g.length - first < 64 ? g.length - first : 64;
        DataCopyExtParams read{rows, 2, uint32_t(rowStride - 1) * 2, 0, 0};
        DataCopyPad(ub, src[int64_t(head) * headStride + int64_t(first) * rowStride], read, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        for (int i = 1; i < rows; ++i)
            ub.SetValue(i, ub.GetValue(16 * i));
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(dst[int64_t(head) * g.length + first], ub, {1, uint32_t(rows) * 2, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
    return g.p[Packed];
}
__aicore__ inline void Gate(Addresses g, GM_ADDR delta)
{
    AscendC::GlobalTensor<float> x, bias, scale, result;
    x.SetGlobalBuffer((__gm__ float *)delta);
    bias.SetGlobalBuffer((__gm__ float *)g.extra[3]);
    scale.SetGlobalBuffer((__gm__ float *)g.extra[4]);
    result.SetGlobalBuffer((__gm__ float *)g.p[Alpha]);
    AscendC::LocalTensor<float> v(AscendC::TPosition::VECCALC, 0, 128 * 5);
    AscendC::LocalTensor<uint8_t> roundedOne(AscendC::TPosition::VECCALC, 4096, 32);
    AscendC::LocalTensor<uint8_t> aboveThreshold(AscendC::TPosition::VECCALC, 4128, 32);
    for (int j = GetBlockIdx(); j < g.f * g.h; j += GetBlockNum() * GetSubBlockNum()) {
        int h = j % g.h;
        DataCopy(v, x[j * 128], 128);
        DataCopy(v[128], bias[h * 128], 128);
        Duplicate(v[256], scale.GetValue(h), 128);
        PipeBarrier<PIPE_ALL>();
        Add(v, v, v[128], 128);
        Exp(v[256], v[256], 128);
        PipeBarrier<PIPE_V>();
        Exp(v[512], v, 128);
        PipeBarrier<PIPE_V>();
        Adds(v[384], v[512], 1.f, 128);
        PipeBarrier<PIPE_V>();
        CompareScalar(roundedOne, v[384], 1.f, CMPMODE::EQ, 128);
        CompareScalar(aboveThreshold, v, 20.f, CMPMODE::GT, 128);
        PipeBarrier<PIPE_V>();
        Adds(v[128], v[384], -1.f, 128);
        PipeBarrier<PIPE_V>();
        Div(v[128], v[512], v[128], 128);
        PipeBarrier<PIPE_V>();
        Ln(v[384], v[384], 128);
        PipeBarrier<PIPE_V>();
        Mul(v[384], v[384], v[128], 128);
        PipeBarrier<PIPE_ALL>();
        Select(v[384], roundedOne, v[512], v[384], SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
        PipeBarrier<PIPE_V>();
        Select(v[384], aboveThreshold, v, v[384], SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
        PipeBarrier<PIPE_V>();
        Mul(v, v[384], v[256], 128);
        PipeBarrier<PIPE_V>();
        Muls(v, v, -1.f, 128);
        PipeBarrier<PIPE_V>();
        Exp(v, v, 128);
        PipeBarrier<PIPE_ALL>();
        DataCopy(result[j * 128], v, 128);
        PipeBarrier<PIPE_ALL>();
    }
}
#endif
__aicore__ inline void Run(Addresses g)
{
    const int capacity = g.length ? int(int64_t(g.span) * g.h * g.tokens / g.length) : 0;
    const bool refine = g.length > 4096;
    // Use one ascending K order for the entire frontend when refinement
    // is needed or the text heads do not fit in a single panel.
    const bool ordered = refine || (g.length && capacity < g.h);
    CastAlphaInputs(g);
#if defined(__DAV_CUBE__)
    VdnMath::Matrix<float, false, true>(g.extra[0], g.extra[1], g.p[Trans], 1, g.f, 128, g.width, ordered);
#endif
    SyncAll<false>();
#if defined(__DAV_CUBE__)
    VdnMath::Matrix<float, false, true>(g.p[Trans], g.extra[2], g.p[Prefix], 1, g.f, g.h * 128, 128, ordered);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Gate(g, g.p[Prefix]);
#endif
    SyncAll<false>();
    // Pack beta once for all heads. Unlike K and V, the scalar gate array
    // fits in Packed even when a single text sequence exceeds a video panel.
#if defined(__DAV_VEC__)
    auto beta = g.length ? PackBeta(g) : g.extra[7];
    PipeBarrier<PIPE_ALL>();
#endif
    const int heads = capacity > 0 ? capacity : 1;
    for (int head = 0; g.length && head < g.h; head += heads) {
        Addresses t = g;
        t.h = g.h - head < heads ? g.h - head : heads;
        t.f = 1;
        t.extra[5] += int64_t(head) * g.textStride[1] * 2;
        t.extra[6] += int64_t(head) * g.textStride[3] * 2;
#if defined(__DAV_VEC__)
        const auto k = PackText(t, 5, 0, t.p[Query]);
        const auto v = PackText(t, 6, 2, t.p[WK32]);
        t.p[Beta] = beta + int64_t(head) * g.length * 2;
        SyncAll<true>();
        VdnVector::ProjectedKV(k, v, t.p[Beta], t.p[Key], t.p[Value], 1, t.h, t.length);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        Front::CastKeys(t, t.length);
#else
        VdnMath::Gram<bfloat16_t>(t.p[Value], t.p[Key], t.p[B16], t.h, t.length, ordered);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        VdnMath::Gram<float>(t.p[WK32], t.p[K32], t.p[GramA], t.h, t.length, ordered);
#else
        Front::CastB(t);
        Front::SeedBanks(t, true);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        Front::InitText(t);
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        for (int i = GetBlockIdx(); i < t.h; i += GetBlockNum() * GetSubBlockNum()) {
            GlobalTensor<float> eye, x;
            eye.SetGlobalBuffer((__gm__ float *)t.p[Eye]);
            x.SetGlobalBuffer((__gm__ float *)t.p[First]);
            LocalTensor<float> u(TPosition::VECCALC, 0, 16384);
            DataCopy(u, eye, 16384);
            PipeBarrier<PIPE_ALL>();
            Muls(u, u, t.textScale, 16384);
            PipeBarrier<PIPE_ALL>();
            DataCopy(x[i * 16384], u, 16384);
            PipeBarrier<PIPE_ALL>();
        }
#endif
        SyncAll<false>();
        VdnNewton::Params p{t.p[SystemMatrix], t.p[First],    t.p[TwoEye],          t.p[Work],
                            t.p[Inv],          (uint32_t)t.h, (uint32_t)t.textSteps};
        VdnNewton::RunFour(p);
        SyncAll<false>();
        if (refine)
            VdnMath::Refine(t.p[SystemMatrix], t.p[Inv], t.p[Work], t.p[GramA], t.h);
#if defined(__DAV_CUBE__)
        VdnMath::Matrix<float, false, false>(t.p[B32], t.p[Inv], t.p[Trans], t.h, 128, 128, 128);
        if (refine)
            VdnMath::Matrix<float, false, false>(t.p[B32], t.p[GramA], t.p[First], t.h, 128, 128, 128);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        GlobalTensor<float> hi, lo, dest;
        hi.SetGlobalBuffer((__gm__ float *)t.p[Trans]);
        lo.SetGlobalBuffer((__gm__ float *)t.p[First]);
        dest.SetGlobalBuffer((__gm__ float *)g.p[Seed] + head * 16384);
        LocalTensor<float> u(TPosition::VECCALC, 0, 2048);
        for (int off = GetBlockIdx() * 1024; off < t.h * 16384; off += GetBlockNum() * GetSubBlockNum() * 1024) {
            DataCopy(u, hi[off], 1024);
            PipeBarrier<PIPE_ALL>();
            if (refine) {
                DataCopy(u[1024], lo[off], 1024);
                PipeBarrier<PIPE_ALL>();
                Add(u, u, u[1024], 1024);
                PipeBarrier<PIPE_V>();
            }
            Muls(u, u, 0.5f, 1024);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dest[off], u, 1024);
            PipeBarrier<PIPE_ALL>();
        }
#endif
        SyncAll<false>();
    }
}
} // namespace Prelude

#endif // FLA_NPU_VDN_FORWARD_PRELUDE_H
