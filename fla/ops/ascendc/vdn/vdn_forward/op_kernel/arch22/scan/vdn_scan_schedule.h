// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_SCAN_SCHEDULE_H
#define VDN_SCAN_SCHEDULE_H

#include "vdn_scan_cube.h"
#include "vdn_scan_vector.h"
#include "../features/vdn_features_vector.h"

namespace VDN {

namespace Readout {
using namespace AscendC;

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
            Panel bt{ctx.frames, ctx.heads, first, count};
            Gather(ctx.buffers[Prefix], ctx.buffers[Suffix], ctx.buffers[Bounds], ctx.buffers[Logs], state, bt);
            if (!keepQuery) {
                PipeBarrier<PIPE_ALL>();
                VectorOps::Transform<false, false>(ctx.buffers[Q] + feature, query, nullptr, nullptr, count, ctx.heads,
                                                   ctx.tokens);
            }
#else
            Project(query, state, ctx.buffers[Y] + feature, count * ctx.heads, ctx.tokens);
#endif
        }
        if (i * panel < ctx.frames) {
            SyncAll<false>();
        }
    }
}
} // namespace Readout

namespace ScanOps {
using namespace AscendC;

template <int HeadDim>
__aicore__ inline void Run(ForwardContext ctx, bool keepQuery)
{
#if defined(__DAV_CUBE__)
    // Scan both directions while AIV prepares decay prefixes and queries.
    ScanTiling scan{ctx.frames, ctx.heads};
    Scan<HeadDim>((__gm__ float *)ctx.buffers[Trans], (__gm__ float *)ctx.buffers[Prefix],
                  (__gm__ float *)ctx.buffers[Suffix], scan);
#else
    if (keepQuery) {
        Features::QueryFeatures(ctx, ctx.frames / 2, ctx.frames - ctx.frames / 2);
    }
    LogPrefix(ctx);
#endif
    SyncAll<false>();
    Readout::ReadoutPanels(ctx, keepQuery);
}
} // namespace ScanOps

} // namespace VDN

#endif // VDN_SCAN_SCHEDULE_H
