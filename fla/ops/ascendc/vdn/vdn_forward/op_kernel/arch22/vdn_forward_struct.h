// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FORWARD_A2_STRUCT_H
#define VDN_FORWARD_A2_STRUCT_H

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

namespace Newton {
constexpr uint32_t D = 128;
constexpr uint32_t ELEMENTS = D * D;
constexpr uint32_t MATRIX_BYTES = ELEMENTS * sizeof(float);
constexpr uint32_t TILE_ROWS = 64;
constexpr uint32_t TILE_ELEMENTS = TILE_ROWS * D;

struct Params {
    GM_ADDR m;
    GM_ADDR x;
    GM_ADDR eye;
    GM_ADDR workspace;
    GM_ADDR output;
    uint32_t matrices, iterations;
};
} // namespace Newton

struct ScanTiling {
    int32_t frames;
    int32_t heads;
};

namespace Readout {
constexpr int32_t HEAD_DIM = 128;
constexpr int32_t TILE_ROWS = 64;
struct Panel {
    int64_t frames;
    int64_t heads;
    int64_t start;
    int64_t count;
};
} // namespace Readout

} // namespace VDN

#endif // VDN_FORWARD_A2_STRUCT_H
