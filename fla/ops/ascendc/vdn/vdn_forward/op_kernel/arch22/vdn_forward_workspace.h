// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FORWARD_WORKSPACE_H
#define VDN_FORWARD_WORKSPACE_H

#include "kernel_operator.h"
#include "../vdn_forward_struct.h"

namespace VDN {

using namespace VdnBuffer;

namespace Features {
constexpr int D = 128;
} // namespace Features

enum ProjectionInput {
    FRAME_MEAN,
    DOWN_WEIGHT,
    UP_WEIGHT,
    DT_BIAS,
    A_LOG,
    PROJECTION_COUNT
};

// The same context represents a complete video, a frame panel or a batch of text heads.
// Only the panel-local pointers and extents change during the forward pass.
struct ForwardContext {
    GM_ADDR buffers[BufferCount];
    int frames, heads, bridgePanel, newtonSteps;
    int useConv, hasSeed;
    GM_ADDR projection[PROJECTION_COUNT];
    GM_ADDR textK;
    GM_ADDR textV;
    GM_ADDR textBeta;
    int alphaBf16;
    int textStride[6];
    int meanWidth, textLength, textSteps;
    float textScale;
    int tokens, spanFrames, leftHalo;
    float twiceScale, negativeScaleSquared;
};

template <typename TilingData>
__aicore__ inline void InitWorkspace(ForwardContext &ctx, GM_ADDR scratch, const TilingData &td)
{
    for (int i = Alpha; i < BufferCount; ++i) {
        ctx.buffers[i] = scratch + td.offsets[i - Alpha];
    }
    if (!td.cubeConv) {
        ctx.buffers[ConvOffsets] = nullptr;
    }
    ctx.frames = td.frames;
    ctx.heads = td.heads;
    ctx.bridgePanel = td.bridgePanel;
    ctx.newtonSteps = td.steps;
    ctx.useConv = td.conv;
    ctx.hasSeed = td.length > 0;
    ctx.meanWidth = td.width;
    ctx.textLength = td.length;
    ctx.textSteps = td.textSteps;
    ctx.textScale = td.textScale;
    for (int i = 0; i < 6; ++i) {
        ctx.textStride[i] = td.textStride[i];
    }
    ctx.alphaBf16 = td.alphaBf16;
    ctx.tokens = td.gridH * td.gridW;
    ctx.spanFrames = td.tile;
    ctx.twiceScale = td.twiceScale;
    ctx.negativeScaleSquared = td.negativeScaleSquared;
}

// Clip the convolution halo to the video. Only K/V read neighbouring frames.
// All state writes start at the first valid frame of this panel.
__aicore__ inline ForwardContext FramePanel(const ForwardContext &ctx, int first, int tile)
{
    constexpr int64_t headDim = 128;
    constexpr int64_t featureBytes = headDim * sizeof(bfloat16_t);
    constexpr int64_t stateBytes = headDim * headDim * sizeof(float);
    ForwardContext block = ctx;
    block.frames = ctx.frames - first < tile ? ctx.frames - first : tile;
    const int left = ctx.useConv && first > 0 ? (first > 2 ? first - 2 : 0) : first;
    const int last = first + block.frames + (ctx.useConv ? 2 : 0);
    block.spanFrames = (last < ctx.frames ? last : ctx.frames) - left;
    block.leftHalo = first - left;
    const int64_t input = int64_t(left) * ctx.heads * ctx.tokens * featureBytes;
    const int64_t job = int64_t(first) * ctx.heads;
    block.buffers[K] += input;
    block.buffers[V] += input;
    block.buffers[Beta] += job * ctx.tokens * sizeof(bfloat16_t);
    block.buffers[Alpha] += job * headDim * sizeof(float);
    block.buffers[Trans] += job * stateBytes;
    block.buffers[Prefix] += job * stateBytes;
    block.buffers[Suffix] += job * stateBytes;
    return block;
}

} // namespace VDN

#endif // VDN_FORWARD_WORKSPACE_H
