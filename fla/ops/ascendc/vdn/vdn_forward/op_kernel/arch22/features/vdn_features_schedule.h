// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FEATURES_SCHEDULE_H
#define VDN_FEATURES_SCHEDULE_H

#include "vdn_features_cube.h"
#include "vdn_features_vector.h"
#include "../newton/vdn_newton_schedule.h"

namespace VDN {

namespace Projection {
using namespace AscendC;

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
        Newton::InitText(block);
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        InitTextIterate(block);
#endif
        SyncAll<false>();
        Newton::Params p{block.buffers[SystemMatrix], block.buffers[First], block.buffers[TwoEye],
                         block.buffers[Work],         block.buffers[Inv],   (uint32_t)block.heads,
                         (uint32_t)block.textSteps};
        Newton::RunFour(p);
        SyncAll<false>();
        if (refine) {
            Newton::Refine(block.buffers[SystemMatrix], block.buffers[Inv], block.buffers[Work], block.buffers[GramA],
                           block.heads);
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
        StoreTextSeed(block, head, refine);
#endif
        SyncAll<false>();
    }
}
} // namespace Projection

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

// The Cube convolution overlaps temporal filtering and Gram A construction.
// Publish Gram B before the vector workers convert it to FP32.
__aicore__ inline void CubeConvFeatures(ForwardContext ctx, int height, int width, bool keepQuery)
{
    ConvPipeline(ctx, height, width);
#if defined(__DAV_CUBE__)
    GramBProduct(ctx);
#else
    if (keepQuery) {
        QueryFeatures(ctx, 0, ctx.frames / 2);
    }
    Newton::InitVideo(ctx);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    CastB(ctx);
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
            Temporal(ctx, value, 0, ctx.frames);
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
    CastKeys(ctx, ctx.tokens);
#else
    GramBProduct(ctx);
#endif
    SyncAll<false>();
#if defined(__DAV_CUBE__)
    GramAProduct(ctx);
#else
    if (keepQuery) {
        QueryFeatures(ctx, 0, ctx.frames / 2);
    }
    CastB(ctx);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Newton::InitVideo(ctx);
#endif
    SyncAll<false>();
}
} // namespace Features

} // namespace VDN

#endif // VDN_FEATURES_SCHEDULE_H
