// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_NPU_VDN_FORWARD_VECTOR_CONV_H
#define FLA_NPU_VDN_FORWARD_VECTOR_CONV_H

#include "vdn_forward_features.h"

// Spatial depthwise 5x5, token-major input to head-major BF16 panel.
// All temporary tiles are per AIV, independent of the height and width.
namespace VdnVectorConv {
using namespace AscendC;

#if defined(__DAV_VEC__)
__aicore__ inline void Prepare(Addresses g, bool value, int tokens, int height, int width, int firstFrame = 0,
                               int frameCount = -1)
{
    constexpr int dim = 128;
    constexpr int tile = 64;
    constexpr int elements = tile * dim;
    constexpr int haloElements = (tile + 4) * dim;
    constexpr int taps = 25;
    const int workers = GetBlockNum() * GetSubBlockNum();
    const int worker = GetBlockIdx();
    GlobalTensor<bfloat16_t> input, panel;
    GlobalTensor<uint16_t> spatialWeight, temporalWeight, temporalPacked;
    input.SetGlobalBuffer((__gm__ bfloat16_t *)g.p[value ? V : K]);
    panel.SetGlobalBuffer((__gm__ bfloat16_t *)g.p[Panel]);
    spatialWeight.SetGlobalBuffer((__gm__ uint16_t *)g.p[value ? Vsp : Ksp]);
    temporalWeight.SetGlobalBuffer((__gm__ uint16_t *)g.p[value ? Vtm : Ktm]);
    temporalPacked.SetGlobalBuffer((__gm__ uint16_t *)g.p[value ? VTime : KTime]);

    LocalTensor<uint16_t> ordered(TPosition::VECCALC, 0, taps * dim);
    LocalTensor<float> weights(TPosition::VECCALC, 6400, taps * dim);
    LocalTensor<bfloat16_t> bf(TPosition::VECCALC, 19200, haloElements);
    LocalTensor<float> input32(TPosition::VECCALC, 19200 + haloElements * 2, haloElements);
    LocalTensor<float> product(TPosition::VECCALC, 19200 + haloElements * 6, elements);
    LocalTensor<float> sum(TPosition::VECCALC, 19200 + haloElements * 6 + elements * 4, elements);

    // One channel per 32-byte UB block. Matching padded reads and writes
    // transpose channel-major filters without scalar or indirect UB accesses.
    GlobalTensor<uint16_t> packed;
    packed.SetGlobalBuffer((__gm__ uint16_t *)g.p[GramA]);
    for (int job = worker; job < g.h * (taps + 5); job += workers) {
        const int head = job / (taps + 5);
        const int k = job % (taps + 5);
        const bool temporal = k >= taps;
        const int kernel = temporal ? 5 : taps;
        const int tap = temporal ? k - taps : k;
        auto source = temporal ? temporalWeight : spatialWeight;
        auto destination = temporal ? temporalPacked : packed;
        const int target = temporal ? tap * g.h + head : head * taps + tap;
        DataCopyExtParams read{dim, 2, uint32_t((kernel - 1) * 2), 0, 0};
        DataCopyPad(ordered, source[head * dim * kernel + tap], read, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(destination[target * dim], ordered, {dim, 2, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
    SyncAll<true>();

    const int tilesInRow = (width - 1) / tile + 1;
    const int64_t tilesInFrame = int64_t(tilesInRow) * height;
    if (frameCount < 0)
        frameCount = g.f - firstFrame;
    const int64_t jobs = int64_t(frameCount) * g.h * tilesInFrame;
    int loadedHead = -1;
    for (int64_t job = worker; job < jobs; job += workers) {
        const int64_t frameJob = job / tilesInFrame;
        const int head = frameJob / frameCount;
        const int localFrame = frameJob % frameCount;
        const int frame = firstFrame + localFrame;
        const int64_t frameHead = int64_t(localFrame) * g.h + head;
        const int y = (job % tilesInFrame) / tilesInRow;
        const int x = (job % tilesInRow) * tile;
        const int n = width - x < tile ? width - x : tile;
        if (loadedHead != head) {
            DataCopy(ordered, packed[head * taps * dim], taps * dim);
            PipeBarrier<PIPE_ALL>();
            Cast(weights, ordered.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, dim * taps);
            PipeBarrier<PIPE_ALL>();
            loadedHead = head;
        }
        Duplicate(sum, 0.f, n * dim);
        PipeBarrier<PIPE_V>();
        for (int ky = 0; ky < 5; ++ky) {
            const int yy = y + ky - 2;
            if (yy < 0 || yy >= height)
                continue;
            // Load the horizontal halo once for all five taps of this filter row.
            const int begin = x > 2 ? x - 2 : 0;
            const int end = width - x - n > 2 ? x + n + 2 : width;
            const uint16_t span = end - begin;
            const int64_t row = (int64_t(frame) * tokens + int64_t(yy) * width + begin) * g.h + head;
            DataCopyParams read{span, dim / 16, uint16_t((g.h - 1) * dim / 16), 0};
            DataCopy(bf, input[row * dim], read);
            PipeBarrier<PIPE_ALL>();
            Cast(input32, bf, RoundMode::CAST_NONE, span * dim);
            PipeBarrier<PIPE_V>();
            for (int kx = 0; kx < 5; ++kx) {
                const int xx = x + kx - 2;
                const int first = xx < 0 ? -xx : 0;
                const int last = n < width - xx ? n : width - xx;
                if (last <= first)
                    continue;
                const uint8_t count = last - first;
                const int src = (xx + first - begin) * dim;
                const int tap = (ky * 5 + kx) * dim;
                BinaryRepeatParams br{1, 1, 1, 16, 16, 0};
                Mul(product, input32[src], weights[tap], 64, count, br);
                Mul(product[64], input32[src + 64], weights[tap + 64], 64, count, br);
                PipeBarrier<PIPE_V>();
                Add(sum[first * dim], sum[first * dim], product, count * dim);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
        }
        Cast(bf, sum, RoundMode::CAST_RINT, n * dim);
        PipeBarrier<PIPE_ALL>();
        const int64_t out = (frameHead * tokens + int64_t(y) * width + x) * dim;
        DataCopy(panel[out], bf, n * dim);
        PipeBarrier<PIPE_ALL>();
    }
}
#endif
} // namespace VdnVectorConv

#endif // FLA_NPU_VDN_FORWARD_VECTOR_CONV_H
