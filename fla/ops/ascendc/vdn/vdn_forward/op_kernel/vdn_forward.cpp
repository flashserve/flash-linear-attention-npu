// SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"
#include "vdn_forward_scan.h"
#include <acl/acl.h>
#include "vdn_forward_bridge.h"
#include "vdn_forward_readout.h"
#include "vdn_forward_newton.h"
#include "vdn_forward_features.h"
#include "vdn_forward_prelude.h"
#include "vdn_forward_transition.h"
#include "vdn_forward_vector_conv.h"

using namespace AscendC;

__aicore__ inline void DynamicPrelude(Addresses g)
{
    Prelude::CastAlphaInputs(g);
#if defined(__DAV_CUBE__)
    VdnMath::Matrix<float, false, true>(g.extra[0], g.extra[1], g.p[Trans], 1, g.f, 128, g.width);
#endif
    SyncAll<false>();
#if defined(__DAV_CUBE__)
    VdnMath::Matrix<float, false, true>(g.p[Trans], g.extra[2], g.p[Prefix], 1, g.f, g.h * 128, 128);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Prelude::Gate(g, g.p[Prefix]);
#endif
    SyncAll<false>();
    // Pack beta once for all heads. Unlike K and V, the scalar gate array
    // fits in Packed even when a single text sequence exceeds a video panel.
#if defined(__DAV_VEC__)
    Addresses text = g;
    text.p[Y] = g.p[Packed];
    auto beta = g.length ? Prelude::PackBeta(text) : g.extra[7];
    PipeBarrier<PIPE_ALL>();
#endif
    const int capacity = g.length ? int(int64_t(g.span) * g.h * g.tokens / g.length) : 0;
    const int heads = capacity > 0 ? capacity : 1;
    for (int head = 0; g.length && head < g.h; head += heads) {
        Addresses t = g;
        t.h = g.h - head < heads ? g.h - head : heads;
        t.f = 1;
        t.extra[5] += int64_t(head) * g.textStride[1] * 2;
        t.extra[6] += int64_t(head) * g.textStride[3] * 2;
#if defined(__DAV_VEC__)
        const auto k = Prelude::PackText(t, 5, 0, t.p[Query]);
        const auto v = Prelude::PackText(t, 6, 2, t.p[WK32]);
        t.p[Beta] = beta + int64_t(head) * g.length * 2;
        SyncAll<true>();
        VdnKV(0, nullptr, nullptr, k, v, t.p[Beta], t.p[Key], t.p[Value], 1, t.h, t.length,
              GetBlockNum() * GetSubBlockNum(), 1, 1, GetBlockIdx());
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        Front::CastKeys(t, t.length);
#else
        VdnMath::Gram<bfloat16_t>(t.p[Value], t.p[Key], t.p[B16], t.h, t.length);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        VdnMath::Gram<float>(t.p[WK32], t.p[K32], t.p[GramA], t.h, t.length);
#else
        Front::CastB(t);
        t.seed = 0;
        Front::SeedBanks(t);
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
        if (t.length > 4096)
            VdnMath::Refine(t.p[SystemMatrix], t.p[Inv], t.p[Work], t.p[GramA], t.h);
#if defined(__DAV_CUBE__)
        VdnMath::Matrix<float, false, false>(t.p[B32], t.p[Inv], t.p[Trans], t.h, 128, 128, 128);
        if (t.length > 4096)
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
            if (t.length > 4096) {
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

__aicore__ inline void PanelFeatures(Addresses g, int height, int width, bool keepQuery)
{
    // L1 reserves two 16-channel input planes and two filter tiles.
    const bool cube = g.conv && int64_t(g.tokens) * 64 + 2 * 25 * 16 * 16 * 2 <= 512 * 1024;
    if (cube) {
        Front::ConvPipeline(g);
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
    const int workers = GetBlockNum() * GetSubBlockNum();
    if (g.conv) {
        for (int v = 0; v < 2; ++v) {
            VdnVectorConv::Prepare(g, v, g.tokens, height, width, 0, g.span);
            SyncAll<true>();
            Front::Temporal(g, v, 0, g.f);
            SyncAll<true>();
        }
    } else
        VdnKV(0, nullptr, nullptr, g.p[K], g.p[V], g.p[Beta], g.p[Key], g.p[Value], g.f, g.h, g.tokens, workers, 1, 1,
              GetBlockIdx());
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
    if (g.extra[8]) {
        Prelude::CastAlphaInputs(g);
        Prelude::Run(g);
    } else
        DynamicPrelude(g);
    if (!g.extra[8] || !g.length) {
#if defined(__DAV_VEC__)
        Front::SeedBanks(g);
#endif
        SyncAll<false>();
    }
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
        if (t.f != tile) {
            t.p[GramAT] += 256;
            t.p[GramBT] += 256;
        }
        PanelFeatures(t, height, width, keepQuery);
        FactorTile(t);
    }
#if defined(__DAV_CUBE__)
    VdnScanTilingData scan{g.f, g.h};
    Vdn::Scan<128>((__gm__ float *)g.p[Trans], (__gm__ float *)g.p[Prefix], (__gm__ float *)g.p[Suffix], scan);
#else
    if (keepQuery)
        Front::QueryFeatures(g, g.f / 2, g.f - g.f / 2);
    LogPrefix(g);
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
            VdnBridgeKernel::VdnBridgeTilingData bt{g.f, g.h, first, count};
            VdnBridgeKernel::Gather<bfloat16_t>(g.p[Prefix], g.p[Suffix], g.p[Bounds], g.p[Logs], state, bt);
            if (!keepQuery) {
                PipeBarrier<PIPE_ALL>();
                VdnQuery(0, nullptr, nullptr, g.p[Q] + feature, query, count, g.h, g.tokens,
                         GetBlockNum() * GetSubBlockNum(), 1, 1, GetBlockIdx());
            }
#else
            VdnReadout::Project<bfloat16_t>(query, state, g.p[Y] + feature, count * g.h, g.tokens);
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
        g.p[i] = (GM_ADDR)buf[i];
    g.f = f;
    g.h = h;
    g.steps = steps;
    g.conv = conv;
    g.seed = seed;
    g.width = width;
    g.length = length;
    g.textSteps = textSteps;
    g.textScale = textScale;

    for (int i = 0; i < 11; ++i)
        g.extra[i] = (GM_ADDR)ext[i];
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
