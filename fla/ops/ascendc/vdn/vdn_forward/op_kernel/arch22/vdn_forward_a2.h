// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FORWARD_A2_H
#define VDN_FORWARD_A2_H

#include "vdn_forward_workspace.h"
#include "scan/vdn_scan_schedule.h"
#include "newton/vdn_newton_schedule.h"
#include "features/vdn_features_schedule.h"

namespace VDN {

namespace Schedule {
using namespace AscendC;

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
            Features::CubeConvFeatures(block, height, width, keepQuery);
        } else {
            Features::VectorFeatures(block, height, width, keepQuery);
        }
        Newton::FactorTile(block);
    }
    ScanOps::Run<HeadDim>(ctx, keepQuery);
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
