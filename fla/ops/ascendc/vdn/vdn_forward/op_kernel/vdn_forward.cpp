// SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "vdn_forward_tiling_key.h"
#include "vdn_forward_scan.h"
#include "vdn_forward_readout.h"
#include "vdn_forward_prelude.h"
#include "vdn_forward_vector_conv.h"

using namespace AscendC;

// The Cube convolution overlaps temporal filtering and Gram A construction.
// Publish Gram B before the vector workers convert it to FP32.
__aicore__ inline void CubeConvFeatures(Addresses g, int height, int width, bool keepQuery)
{
    Front::ConvPipeline(g, height, width);
#if defined(__DAV_CUBE__)
    Front::GramBProduct(g);
#else
    if (keepQuery) {
        Front::QueryFeatures(g, 0, g.f / 2);
    }
    Front::InitVideo(g);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Front::CastB(g);
#endif
    SyncAll<false>();
}

// Vector convolution and already projected K/V share the same Gram pipeline.
__aicore__ inline void VectorFeatures(Addresses g, int height, int width, bool keepQuery)
{
#if defined(__DAV_VEC__)
    if (g.conv) {
        for (int value = 0; value < 2; ++value) {
            VdnVectorConv::Prepare(g, value, height, width);
            SyncAll<true>();
            Front::Temporal(g, value, 0, g.f);
            SyncAll<true>();
        }
    } else {
        VdnVector::ProjectedKV(g.p[K], g.p[V], g.p[Beta], g.p[Key], g.p[Value], g.f, g.h, g.tokens);
    }
#endif
    // Gram B consumes the BF16 keys while the vector cores make FP32 keys for Gram A.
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
    if (keepQuery) {
        Front::QueryFeatures(g, 0, g.f / 2);
    }
    Front::CastB(g);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Front::InitVideo(g);
#endif
    SyncAll<false>();
}

template <int HeadDim>
__aicore__ inline void RunVdnForward(Addresses g, int height, int width, int tile)
{
    Prelude::Run(g);
#if defined(__DAV_VEC__)
    if (g.p[ConvOffsets] != nullptr) {
        Front::InitGatherOffsets(g.p[ConvOffsets]);
    }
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
        if (g.p[ConvOffsets] != nullptr) {
            CubeConvFeatures(t, height, width, keepQuery);
        } else {
            VectorFeatures(t, height, width, keepQuery);
        }
        Vdn::FactorTile(t);
    }
#if defined(__DAV_CUBE__)
    VdnScanTilingData scan{g.f, g.h};
    Vdn::Scan<HeadDim>((__gm__ float *)g.p[Trans], (__gm__ float *)g.p[Prefix], (__gm__ float *)g.p[Suffix], scan);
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

template <int HEAD_DIM>
__global__ __aicore__ void vdn_forward(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR bounds, GM_ADDR frameMean,
                                       GM_ADDR downWeight, GM_ADDR upWeight, GM_ADDR dtBias, GM_ADDR aLog,
                                       GM_ADDR textK, GM_ADDR textV, GM_ADDR textBeta, GM_ADDR kSpatial,
                                       GM_ADDR kTemporal, GM_ADDR vSpatial, GM_ADDR vTemporal, GM_ADDR out,
                                       GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(td, tiling);
    GM_ADDR scratch = AscendC::GetUserWorkspace(workspace);
    Addresses g{};
    g.p[Q] = q;
    g.p[K] = k;
    g.p[V] = v;
    g.p[Beta] = beta;
    g.p[Bounds] = bounds;
    g.p[Ksp] = kSpatial;
    g.p[Ktm] = kTemporal;
    g.p[Vsp] = vSpatial;
    g.p[Vtm] = vTemporal;
    g.p[Y] = out;
    for (int i = Alpha; i < BufferCount; ++i) {
        g.p[i] = scratch + td.offsets[i - Alpha];
    }
    if (!td.cubeConv) {
        g.p[ConvOffsets] = nullptr;
    }
    g.extra[0] = frameMean;
    g.extra[1] = downWeight;
    g.extra[2] = upWeight;
    g.extra[3] = dtBias;
    g.extra[4] = aLog;
    g.extra[5] = textK;
    g.extra[6] = textV;
    g.extra[7] = textBeta;
    g.f = td.frames;
    g.h = td.heads;
    g.bridgePanel = td.bridgePanel;
    g.steps = td.steps;
    g.conv = td.conv;
    g.seed = td.length > 0;
    g.width = td.width;
    g.length = td.length;
    g.textSteps = td.textSteps;
    g.textScale = td.textScale;
    for (int i = 0; i < 6; ++i) {
        g.textStride[i] = td.textStride[i];
    }
    g.alphaBf16 = td.alphaBf16;
    g.tokens = td.gridH * td.gridW;
    g.span = td.tile;
    g.twiceScale = td.twiceScale;
    g.negativeScaleSquared = td.negativeScaleSquared;
    RunVdnForward<HEAD_DIM>(g, td.gridH, td.gridW, td.tile);
}
