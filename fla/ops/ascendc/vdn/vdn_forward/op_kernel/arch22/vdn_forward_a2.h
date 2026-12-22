// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FORWARD_A2_H
#define VDN_FORWARD_A2_H

#include "vdn_forward_scan.h"
#include "vdn_forward_cube.h"
#include "vdn_forward_vector.h"

namespace VDN {

namespace Features {
using namespace AscendC;
// Split space-time work at a whole AIC frame group. A complete window
// becomes consumable as soon as its final right neighbour is published.
__aicore__ inline void ConvPipeline(ForwardContext ctx, int height, int width)
{
    const int groups = (GetBlockNum() + 3) / 4;
    const int half = ((ctx.spanFrames / 2 + groups / 2) / groups) * groups;
    const int split = half > 0 && half < ctx.spanFrames ? half : ctx.spanFrames;
    const int ready = split == ctx.spanFrames ? ctx.frames : split - ctx.leftHalo - 2;
    const int keys = ready < 0 ? 0 : (ready < ctx.frames ? ready : ctx.frames);
    const int values = keys < (ctx.frames + 7) / 8 ? keys : (ctx.frames + 7) / 8;
    auto packedV = ctx.buffers[Query], filterV = ctx.buffers[B32];
#if defined(__DAV_VEC__)
    PackProjection(ctx, false, ctx.buffers[Packed], ctx.buffers[Filter]);
#endif
    SyncAll<false>();
    for (int wave = 0; wave < 5; ++wave) {
#if defined(__DAV_CUBE__)
        if (wave < 4) {
            const bool value = wave >= 2, back = wave % 2;
            const int count = back ? ctx.spanFrames - split : split;
            if (count) {
                Spatial(ctx, value ? packedV : ctx.buffers[Packed], value ? filterV : ctx.buffers[Filter], height,
                        width, back ? split : 0, count);
            }
        } else {
            GramAProduct(ctx);
        }
#else
        if (wave == 0) {
            PackProjection(ctx, true, packedV, filterV);
        } else {
            const bool back = (wave - 1) % 2, value = wave > 2;
            const int first = back ? split : 0, count = back ? ctx.spanFrames - split : split;
            const int64_t bytes = int64_t(first) * ctx.heads * ctx.tokens * D * 2;
            if (count) {
                Unpack(ctx.buffers[ConvOut] + bytes, ctx.buffers[Panel] + bytes, count, ctx.heads, ctx.tokens);
            }
            SyncAll<true>();
            const int early = value ? values : keys;
            const int start = back ? early : 0, n = back ? ctx.frames - early : early;
            if (n) {
                Temporal(ctx, value, start, n);
            }
            if (wave == 3) {
                CastKeys(ctx, ctx.tokens);
            }
        }
#endif
        SyncAll<false>();
    }
}
} // namespace Features

namespace Projection {
using namespace AscendC;

// Convert directly into video scratch. These operands are dead before text or video Gram A starts.
__aicore__ inline void CastAlphaInputs(ForwardContext &ctx)
{
    if (!ctx.alphaBf16) {
        return;
    }
    const int sizes[PROJECTION_COUNT] = {ctx.frames * ctx.meanWidth, 128 * ctx.meanWidth, ctx.heads * 128 * 128,
                                         ctx.heads * 128, ctx.heads};
    int64_t offset = 0;
    for (int i = 0; i < PROJECTION_COUNT; ++i) {
        if (!(ctx.alphaBf16 & (1 << i))) {
            continue;
        }
        GM_ADDR dst = ctx.buffers[K32] + offset * sizeof(float);
#if defined(__DAV_VEC__)
        constexpr int chunk = 2048;
        AscendC::LocalTensor<bfloat16_t> buffer(AscendC::TPosition::VECCALC, 0, chunk);
        AscendC::LocalTensor<float> result(AscendC::TPosition::VECCALC, chunk * 2, chunk);
        AscendC::GlobalTensor<bfloat16_t> source;
        AscendC::GlobalTensor<float> converted;
        source.SetGlobalBuffer((__gm__ bfloat16_t *)ctx.projection[i]);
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
        ctx.projection[i] = dst;
        offset += (sizes[i] + 7) / 8 * 8;
    }
    SyncAll<false>();
}
#if defined(__DAV_VEC__)
__aicore__ inline GM_ADDR PackText(ForwardContext ctx, GM_ADDR input, int stride, GM_ADDR workspace)
{
    const int rowStride = ctx.textStride[stride], headStride = ctx.textStride[stride + 1];
    if (rowStride == ctx.heads * 128 && headStride == 128) {
        return input;
    }
    AscendC::GlobalTensor<uint16_t> source, dest;
    source.SetGlobalBuffer((__gm__ uint16_t *)input);
    dest.SetGlobalBuffer((__gm__ uint16_t *)workspace);
    AscendC::LocalTensor<uint16_t> ub(AscendC::TPosition::VECCALC, 0, 32 * 128);
    const int tiles = (ctx.textLength + 31) / 32;
    for (int job = GetBlockIdx(); job < ctx.heads * tiles; job += GetBlockNum() * GetSubBlockNum()) {
        const int head = job / tiles, first = (job % tiles) * 32;
        const uint16_t rows = ctx.textLength - first < 32 ? ctx.textLength - first : 32;
        DataCopyExtParams read{rows, 256, uint32_t(rowStride - 128) * 2, 0, 0};
        DataCopyPad(ub, source[int64_t(first) * rowStride + head * headStride], read, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams write{rows, 256, 0, uint32_t(ctx.heads - 1) * 256, 0};
        DataCopyPad(dest[(int64_t(first) * ctx.heads + head) * 128], ub, write);
        PipeBarrier<PIPE_ALL>();
    }
    return workspace;
}

__aicore__ inline GM_ADDR PackBeta(ForwardContext ctx)
{
    const int headStride = ctx.textStride[4], rowStride = ctx.textStride[5];
    if (headStride == ctx.textLength && rowStride == 1) {
        return ctx.textBeta;
    }
    AscendC::GlobalTensor<uint16_t> src, dst;
    src.SetGlobalBuffer((__gm__ uint16_t *)ctx.textBeta);
    dst.SetGlobalBuffer((__gm__ uint16_t *)ctx.buffers[Packed]);
    AscendC::LocalTensor<uint16_t> ub(AscendC::TPosition::VECCALC, 0, 64 * 16);
    const int tiles = (ctx.textLength + 63) / 64;
    for (int job = GetBlockIdx(); job < ctx.heads * tiles; job += GetBlockNum() * GetSubBlockNum()) {
        const int head = job / tiles, first = (job % tiles) * 64;
        const uint16_t rows = ctx.textLength - first < 64 ? ctx.textLength - first : 64;
        DataCopyExtParams read{rows, 2, uint32_t(rowStride - 1) * 2, 0, 0};
        DataCopyPad(ub, src[int64_t(head) * headStride + int64_t(first) * rowStride], read, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        for (int i = 1; i < rows; ++i) {
            ub.SetValue(i, ub.GetValue(16 * i));
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(dst[int64_t(head) * ctx.textLength + first], ub, {1, uint32_t(rows) * 2, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
    return ctx.buffers[Packed];
}

__aicore__ inline void Gate(ForwardContext ctx, GM_ADDR delta)
{
    AscendC::GlobalTensor<float> x, bias, scale, result;
    x.SetGlobalBuffer((__gm__ float *)delta);
    bias.SetGlobalBuffer((__gm__ float *)ctx.projection[DT_BIAS]);
    scale.SetGlobalBuffer((__gm__ float *)ctx.projection[A_LOG]);
    result.SetGlobalBuffer((__gm__ float *)ctx.buffers[Alpha]);
    AscendC::LocalTensor<float> v(AscendC::TPosition::VECCALC, 0, 128 * 5);
    AscendC::LocalTensor<uint8_t> roundedOne(AscendC::TPosition::VECCALC, 4096, 32);
    AscendC::LocalTensor<uint8_t> aboveThreshold(AscendC::TPosition::VECCALC, 4128, 32);
    for (int j = GetBlockIdx(); j < ctx.frames * ctx.heads; j += GetBlockNum() * GetSubBlockNum()) {
        int h = j % ctx.heads;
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
__aicore__ inline void Run(ForwardContext ctx)
{
    const int capacity = ctx.textLength ? int(int64_t(ctx.spanFrames) * ctx.heads * ctx.tokens / ctx.textLength) : 0;
    const bool refine = ctx.textLength > 4096;
    // Use one ascending K order for the entire frontend when refinement
    // is needed or the text heads do not fit in a single panel.
    const bool ordered = refine || (ctx.textLength && capacity < ctx.heads);
    CastAlphaInputs(ctx);
#if defined(__DAV_CUBE__)
    MatrixOps::Matrix<float, false, true>(ctx.projection[FRAME_MEAN], ctx.projection[DOWN_WEIGHT], ctx.buffers[Trans],
                                          1, ctx.frames, 128, ctx.meanWidth, ordered);
#endif
    SyncAll<false>();
#if defined(__DAV_CUBE__)
    MatrixOps::Matrix<float, false, true>(ctx.buffers[Trans], ctx.projection[UP_WEIGHT], ctx.buffers[Prefix], 1,
                                          ctx.frames, ctx.heads * 128, 128, ordered);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Gate(ctx, ctx.buffers[Prefix]);
#endif
    SyncAll<false>();
    // Pack beta once for all heads. Unlike K and V, the scalar gate array
    // fits in Packed even when a single text sequence exceeds a video panel.
#if defined(__DAV_VEC__)
    auto beta = ctx.textLength ? PackBeta(ctx) : ctx.textBeta;
    PipeBarrier<PIPE_ALL>();
#endif
    const int heads = capacity > 0 ? capacity : 1;
    for (int head = 0; ctx.textLength && head < ctx.heads; head += heads) {
        ForwardContext block = ctx;
        block.heads = ctx.heads - head < heads ? ctx.heads - head : heads;
        block.frames = 1;
        block.textK += int64_t(head) * ctx.textStride[1] * 2;
        block.textV += int64_t(head) * ctx.textStride[3] * 2;
#if defined(__DAV_VEC__)
        const auto k = PackText(block, block.textK, 0, block.buffers[Query]);
        const auto v = PackText(block, block.textV, 2, block.buffers[WK32]);
        block.buffers[Beta] = beta + int64_t(head) * ctx.textLength * 2;
        SyncAll<true>();
        VectorOps::ProjectedKV(k, v, block.buffers[Beta], block.buffers[Key], block.buffers[Value], 1, block.heads,
                               block.textLength);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        Features::CastKeys(block, block.textLength);
#else
        MatrixOps::Gram<bfloat16_t>(block.buffers[Value], block.buffers[Key], block.buffers[B16], block.heads,
                                    block.textLength, ordered);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        MatrixOps::Gram<float>(block.buffers[WK32], block.buffers[K32], block.buffers[GramA], block.heads,
                               block.textLength, ordered);
#else
        Features::CastB(block);
        Features::SeedBanks(block, true);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        Features::InitText(block);
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        for (int i = GetBlockIdx(); i < block.heads; i += GetBlockNum() * GetSubBlockNum()) {
            GlobalTensor<float> eye, x;
            eye.SetGlobalBuffer((__gm__ float *)block.buffers[Eye]);
            x.SetGlobalBuffer((__gm__ float *)block.buffers[First]);
            LocalTensor<float> u(TPosition::VECCALC, 0, 16384);
            DataCopy(u, eye, 16384);
            PipeBarrier<PIPE_ALL>();
            Muls(u, u, block.textScale, 16384);
            PipeBarrier<PIPE_ALL>();
            DataCopy(x[i * 16384], u, 16384);
            PipeBarrier<PIPE_ALL>();
        }
#endif
        SyncAll<false>();
        Newton::Params p{block.buffers[SystemMatrix], block.buffers[First], block.buffers[TwoEye],
                         block.buffers[Work],         block.buffers[Inv],   (uint32_t)block.heads,
                         (uint32_t)block.textSteps};
        Newton::RunFour(p);
        SyncAll<false>();
        if (refine) {
            MatrixOps::Refine(block.buffers[SystemMatrix], block.buffers[Inv], block.buffers[Work],
                              block.buffers[GramA], block.heads);
        }
#if defined(__DAV_CUBE__)
        MatrixOps::Matrix<float, false, false>(block.buffers[B32], block.buffers[Inv], block.buffers[Trans],
                                               block.heads, 128, 128, 128);
        if (refine) {
            MatrixOps::Matrix<float, false, false>(block.buffers[B32], block.buffers[GramA], block.buffers[First],
                                                   block.heads, 128, 128, 128);
        }
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        GlobalTensor<float> hi, lo, dest;
        hi.SetGlobalBuffer((__gm__ float *)block.buffers[Trans]);
        lo.SetGlobalBuffer((__gm__ float *)block.buffers[First]);
        dest.SetGlobalBuffer((__gm__ float *)ctx.buffers[Seed] + head * 16384);
        LocalTensor<float> u(TPosition::VECCALC, 0, 2048);
        for (int off = GetBlockIdx() * 1024; off < block.heads * 16384;
             off += GetBlockNum() * GetSubBlockNum() * 1024) {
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
} // namespace Projection

namespace Schedule {
using namespace AscendC;

// The Cube convolution overlaps temporal filtering and Gram A construction.
// Publish Gram B before the vector workers convert it to FP32.
__aicore__ inline void CubeConvFeatures(ForwardContext ctx, int height, int width, bool keepQuery)
{
    Features::ConvPipeline(ctx, height, width);
#if defined(__DAV_CUBE__)
    Features::GramBProduct(ctx);
#else
    if (keepQuery) {
        Features::QueryFeatures(ctx, 0, ctx.frames / 2);
    }
    Features::InitVideo(ctx);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Features::CastB(ctx);
#endif
    SyncAll<false>();
}

// Vector convolution and already projected K/V share the same Gram pipeline.
__aicore__ inline void VectorFeatures(ForwardContext ctx, int height, int width, bool keepQuery)
{
#if defined(__DAV_VEC__)
    if (ctx.useConv) {
        for (int value = 0; value < 2; ++value) {
            SpatialVector::Prepare(ctx, value, height, width);
            SyncAll<true>();
            Features::Temporal(ctx, value, 0, ctx.frames);
            SyncAll<true>();
        }
    } else {
        VectorOps::ProjectedKV(ctx.buffers[K], ctx.buffers[V], ctx.buffers[Beta], ctx.buffers[Key], ctx.buffers[Value],
                               ctx.frames, ctx.heads, ctx.tokens);
    }
#endif
    // Gram B consumes the BF16 keys while the vector cores make FP32 keys for Gram A.
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Features::CastKeys(ctx, ctx.tokens);
#else
    Features::GramBProduct(ctx);
#endif
    SyncAll<false>();
#if defined(__DAV_CUBE__)
    Features::GramAProduct(ctx);
#else
    if (keepQuery) {
        Features::QueryFeatures(ctx, 0, ctx.frames / 2);
    }
    Features::CastB(ctx);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Features::InitVideo(ctx);
#endif
    SyncAll<false>();
}

__aicore__ inline void ReadoutPanels(ForwardContext ctx, bool keepQuery)
{
    // Reuse dead Gram and feature buffers for the two readout banks.
    const int panel = ctx.bridgePanel;
    for (int i = 0; i <= (ctx.frames + panel - 1) / panel; ++i) {
#if defined(__DAV_VEC__)
        const int first = i * panel;
#else
        const int first = (i - 1) * panel;
#endif
        if (first >= 0 && first < ctx.frames) {
            const int count = ctx.frames - first < panel ? ctx.frames - first : panel;
            const int64_t feature = int64_t(first) * ctx.heads * ctx.tokens * Features::D * sizeof(bfloat16_t);
            const bool bank = (first / panel) & 1;
            auto state = ctx.buffers[bank ? B16 : State];
            auto query = keepQuery ? ctx.buffers[Query] + feature : ctx.buffers[bank ? Key : Value];
#if defined(__DAV_VEC__)
            Readout::Panel bt{ctx.frames, ctx.heads, first, count};
            Readout::Gather(ctx.buffers[Prefix], ctx.buffers[Suffix], ctx.buffers[Bounds], ctx.buffers[Logs], state,
                            bt);
            if (!keepQuery) {
                PipeBarrier<PIPE_ALL>();
                VectorOps::Transform<false, false>(ctx.buffers[Q] + feature, query, nullptr, nullptr, count, ctx.heads,
                                                   ctx.tokens);
            }
#else
            Readout::Project(query, state, ctx.buffers[Y] + feature, count * ctx.heads, ctx.tokens);
#endif
        }
        if (i * panel < ctx.frames) {
            SyncAll<false>();
        }
    }
}

template <int HeadDim>
__aicore__ inline void RunVdnForward(ForwardContext ctx, int height, int width, int tile)
{
    // Compute frame decay and the text seed before reusing their scratch for video.
    Projection::Run(ctx);
#if defined(__DAV_VEC__)
    if (ctx.buffers[ConvOffsets] != nullptr) {
        Features::InitGatherOffsets(ctx.buffers[ConvOffsets]);
    }
    Features::SeedBanks(ctx);
#endif
    SyncAll<false>();

    // A single panel can retain the normalized queries through the scan.
    const bool keepQuery = tile == ctx.frames;
    for (int first = 0; first < ctx.frames; first += tile) {
        ForwardContext block = FramePanel(ctx, first, tile);
        if (ctx.buffers[ConvOffsets] != nullptr) {
            CubeConvFeatures(block, height, width, keepQuery);
        } else {
            VectorFeatures(block, height, width, keepQuery);
        }
        ScanOps::FactorTile(block);
    }
#if defined(__DAV_CUBE__)
    // Scan both directions while AIV prepares decay prefixes and queries.
    ScanTiling scan{ctx.frames, ctx.heads};
    ScanOps::Scan<HeadDim>((__gm__ float *)ctx.buffers[Trans], (__gm__ float *)ctx.buffers[Prefix],
                           (__gm__ float *)ctx.buffers[Suffix], scan);
#else
    if (keepQuery) {
        Features::QueryFeatures(ctx, ctx.frames / 2, ctx.frames - ctx.frames / 2);
    }
    ScanOps::LogPrefix(ctx);
#endif
    SyncAll<false>();
    ReadoutPanels(ctx, keepQuery);
}
} // namespace Schedule

template <int HEAD_DIM, typename TilingData>
__aicore__ inline void A2ForwardDispatch(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR bounds,
                                         GM_ADDR frameMean, GM_ADDR downWeight, GM_ADDR upWeight, GM_ADDR dtBias,
                                         GM_ADDR aLog, GM_ADDR textK, GM_ADDR textV, GM_ADDR textBeta, GM_ADDR kSpatial,
                                         GM_ADDR kTemporal, GM_ADDR vSpatial, GM_ADDR vTemporal, GM_ADDR out,
                                         GM_ADDR workspace, const TilingData &tilingData)
{
    ForwardContext ctx{};
    ctx.buffers[Q] = q;
    ctx.buffers[K] = k;
    ctx.buffers[V] = v;
    ctx.buffers[Beta] = beta;
    ctx.buffers[Bounds] = bounds;
    ctx.buffers[Ksp] = kSpatial;
    ctx.buffers[Ktm] = kTemporal;
    ctx.buffers[Vsp] = vSpatial;
    ctx.buffers[Vtm] = vTemporal;
    ctx.buffers[Y] = out;
    ctx.projection[FRAME_MEAN] = frameMean;
    ctx.projection[DOWN_WEIGHT] = downWeight;
    ctx.projection[UP_WEIGHT] = upWeight;
    ctx.projection[DT_BIAS] = dtBias;
    ctx.projection[A_LOG] = aLog;
    ctx.textK = textK;
    ctx.textV = textV;
    ctx.textBeta = textBeta;
    InitWorkspace(ctx, workspace, tilingData);
    Schedule::RunVdnForward<HEAD_DIM>(ctx, tilingData.gridH, tilingData.gridW, tilingData.tile);
}

} // namespace VDN

#endif // VDN_FORWARD_A2_H
