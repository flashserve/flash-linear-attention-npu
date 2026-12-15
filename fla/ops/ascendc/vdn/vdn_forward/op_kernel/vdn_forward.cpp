// SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"
#include "vdn_forward_scan.h"
#include <acl/acl.h>
#include "vdn_forward_readout.h"
#include "vdn_forward_prelude.h"
#include "vdn_forward_vector_conv.h"

using namespace AscendC;

__aicore__ inline void PanelFeatures(Addresses g, int height, int width, bool keepQuery)
{
    // Keep the double-buffered 5HD path within the 910B L1 budget.
    const bool cube = g.conv && g.p[ConvOffsets] != nullptr;
    if (cube) {
        Front::ConvPipeline(g, height, width);
#if defined(__DAV_CUBE__)
        Front::GramBProduct(g);
#else
        if (keepQuery)
            Front::QueryFeatures(g, 0, g.f / 2);
        Front::InitVideo(g);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        Front::CastB(g);
#endif
        SyncAll<false>();
        return;
    }
#if defined(__DAV_VEC__)
    if (g.conv) {
        for (int v = 0; v < 2; ++v) {
            VdnVectorConv::Prepare(g, v, height, width);
            SyncAll<true>();
            Front::Temporal(g, v, 0, g.f);
            SyncAll<true>();
        }
    } else
        VdnVector::ProjectedKV(g.p[K], g.p[V], g.p[Beta], g.p[Key], g.p[Value], g.f, g.h, g.tokens);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Front::CastKeys(g, g.tokens);
#else
    Front::GramBProduct(g);
#endif
    SyncAll<false>();
#if defined(__DAV_CUBE__)
    Front::GramAProduct(g);
#else
    if (keepQuery)
        Front::QueryFeatures(g, 0, g.f / 2);
    Front::CastB(g);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Front::InitVideo(g);
#endif
    SyncAll<false>();
}

__global__ __aicore__ __mix__(1, 2) void VdnUnified(Addresses g, int height, int width, int tile)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    Prelude::Run(g);
#if defined(__DAV_VEC__)
    Front::SeedBanks(g);
#endif
    SyncAll<false>();
    const bool keepQuery = tile == g.f;
    for (int first = 0; first < g.f; first += tile) {
        Addresses t = g;
        t.f = g.f - first < tile ? g.f - first : tile;
        const int left = g.conv && first > 0 ? (first > 2 ? first - 2 : 0) : first;
        const int last = first + t.f + (g.conv ? 2 : 0);
        t.span = (last < g.f ? last : g.f) - left;
        t.left = first - left;
        const int64_t input = int64_t(left) * g.h * g.tokens * 256;
        const int64_t job = int64_t(first) * g.h;
        t.p[K] += input;
        t.p[V] += input;
        t.p[Beta] += job * g.tokens * 2;
        t.p[Alpha] += job * 128 * 4;
        t.p[Trans] += job * 16384 * 4;
        t.p[Prefix] += job * 16384 * 4;
        t.p[Suffix] += job * 16384 * 4;
        PanelFeatures(t, height, width, keepQuery);
        Vdn::FactorTile(t);
    }
#if defined(__DAV_CUBE__)
    VdnScanTilingData scan{g.f, g.h};
    Vdn::Scan<128>((__gm__ float *)g.p[Trans], (__gm__ float *)g.p[Prefix], (__gm__ float *)g.p[Suffix], scan);
#else
    if (keepQuery)
        Front::QueryFeatures(g, g.f / 2, g.f - g.f / 2);
    Vdn::LogPrefix(g);
#endif
    SyncAll<false>();
    // Reuse dead Gram and feature buffers for the two readout banks.
    const int panel = g.bridgePanel;
    for (int i = 0; i <= (g.f + panel - 1) / panel; ++i) {
#if defined(__DAV_VEC__)
        const int first = i * panel;
#else
        const int first = (i - 1) * panel;
#endif
        if (first >= 0 && first < g.f) {
            const int count = g.f - first < panel ? g.f - first : panel;
            const int64_t feature = int64_t(first) * g.h * g.tokens * 256;
            const bool bank = (first / panel) & 1;
            auto state = g.p[bank ? B16 : State];
            auto query = keepQuery ? g.p[Query] + feature : g.p[bank ? Key : Value];
#if defined(__DAV_VEC__)
            VdnReadout::Panel bt{g.f, g.h, first, count};
            VdnReadout::Gather(g.p[Prefix], g.p[Suffix], g.p[Bounds], g.p[Logs], state, bt);
            if (!keepQuery) {
                PipeBarrier<PIPE_ALL>();
                VdnVector::Transform<false, false>(g.p[Q] + feature, query, nullptr, nullptr, count, g.h, g.tokens);
            }
#else
            VdnReadout::Project(query, state, g.p[Y] + feature, count * g.h, g.tokens);
#endif
        }
        if (i * panel < g.f)
            SyncAll<false>();
    }
}
extern "C" void vdn_dynamic_forward(void **buf, void **ext, int f, int h, int tile, int steps, int conv, int seed,
                                    int gh, int gw, float twiceScale, float negativeScaleSquared, int width, int length,
                                    int textSteps, float textScale, aclrtStream stream, int cores, const int *strides,
                                    int alphaBf16)
{
    Addresses g{};
    for (int i = 0; i < BufferCount; ++i)
        g.p[i] = static_cast<uint8_t *>(buf[i]);
    g.f = f;
    g.h = h;
    g.steps = steps;
    g.conv = conv;
    g.seed = seed;
    g.width = width;
    g.length = length;
    g.textSteps = textSteps;
    g.textScale = textScale;

    for (int i = 0; i < 8; ++i)
        g.extra[i] = static_cast<uint8_t *>(ext[i]);
    for (int i = 0; i < 6; ++i)
        g.textStride[i] = strides[i];
    g.alphaBf16 = alphaBf16;
    g.tokens = gh * gw;
    g.span = tile;
    g.left = 0;
    g.twiceScale = twiceScale;
    g.negativeScaleSquared = negativeScaleSquared;
    // Shorter panels let readout start sooner when there are fewer head
    // jobs per frame. Larger head counts amortize the panel barriers.
    const int panels = h <= 8 ? 4 : 2;
    const int rows = 4 * ((f + 2 * panels) / (4 * panels));
    g.bridgePanel = rows < 1 ? 1 : (rows < tile ? rows : tile);
    VdnUnified<<<cores, nullptr, stream>>>(g, gh, gw, tile);
}
