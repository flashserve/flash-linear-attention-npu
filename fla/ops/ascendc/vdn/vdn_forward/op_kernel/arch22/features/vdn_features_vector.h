// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FEATURES_VECTOR_H
#define VDN_FEATURES_VECTOR_H

#include "../vdn_forward_struct.h"

namespace VDN {

#if defined(__DAV_VEC__)
namespace VectorOps {
using namespace AscendC;
constexpr int Width = 128;
constexpr int Taps = 5;

// Each temporal product and each partial sum are stored at BF16 precision
// by the model. Round explicitly without writing an intermediate to GM.
__aicore__ inline void RoundBf16(LocalTensor<float> x, LocalTensor<bfloat16_t> scratch, int size)
{
    Cast(scratch, x, RoundMode::CAST_RINT, size);
    PipeBarrier<PIPE_V>();
    Cast(x, scratch, RoundMode::CAST_NONE, size);
    PipeBarrier<PIPE_V>();
}

// Round the FP32 bit pattern to the nearest even BF16 value. The carry
// is computed before truncation, including for non-finite bit patterns.
__aicore__ inline void RoundBits(LocalTensor<float> x, LocalTensor<float> work, int size)
{
    auto data = x.ReinterpretCast<uint32_t>();
    auto bit = work.ReinterpretCast<uint32_t>();
    ShiftLeft(bit, data, uint32_t(15), size);
    PipeBarrier<PIPE_V>();
    ShiftRight(bit, bit, uint32_t(31), size);
    Adds(x.ReinterpretCast<int32_t>(), x.ReinterpretCast<int32_t>(), int32_t(32767), size);
    PipeBarrier<PIPE_V>();
    Add(x.ReinterpretCast<int32_t>(), x.ReinterpretCast<int32_t>(), work.ReinterpretCast<int32_t>(), size);
    PipeBarrier<PIPE_V>();
    ShiftRight(data, data, uint32_t(16), size);
    PipeBarrier<PIPE_V>();
    ShiftLeft(data, data, uint32_t(16), size);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void Activate(LocalTensor<float> x, LocalTensor<float> tmp, int size)
{
    Muls(tmp, x, -1.0f, size);
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, size);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, size);
    PipeBarrier<PIPE_V>();
    Div(x, x, tmp, size);
    PipeBarrier<PIPE_V>();
    RoundBits(x, tmp, size);
}

// Scale one row by a single gate, or divide by its L2 norm. Each 32-byte
// broadcast block is shared by the low and high halves of that row.
template <bool Gate>
__aicore__ inline void Scale(LocalTensor<float> x, LocalTensor<float> scalars, LocalTensor<float> expanded, int rows)
{
    Brcb(expanded, scalars, (rows + 7) / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams step{1, 1, 0, 16, 16, 1};
    if constexpr (Gate) {
        Mul(x, x, expanded, 64, rows, step);
        Mul(x[64], x[64], expanded, 64, rows, step);
    } else {
        Div(x, x, expanded, 64, rows, step);
        Div(x[64], x[64], expanded, 64, rows, step);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void Normalize(LocalTensor<float> x, LocalTensor<float> tmp, LocalTensor<float> norm,
                                 LocalTensor<bfloat16_t> scratch, int rows)
{
    Mul(tmp, x, x, rows * Width);
    PipeBarrier<PIPE_V>();
    Add(tmp, tmp, tmp[64], 64, rows, {1, 1, 1, 16, 16, 16});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(norm, tmp, 64, rows, 1, 1, 16);
    PipeBarrier<PIPE_V>();
    Sqrt(norm, norm, rows);
    PipeBarrier<PIPE_V>();
    RoundBits(norm, tmp, rows);
    // 1e-6 rounded to BF16, matching the dtype of the denominator.
    constexpr float epsilon = 0x1.0cp-20f;
    auto finiteNorm = scratch.ReinterpretCast<uint8_t>();
    Compare(finiteNorm, norm, norm, CMPMODE::EQ, 64);
    Maxs(tmp, norm, epsilon, rows);
    PipeBarrier<PIPE_V>();
    Select(norm, finiteNorm, tmp, epsilon, SELMODE::VSEL_TENSOR_SCALAR_MODE, rows);
    PipeBarrier<PIPE_V>();
    Scale<false>(x, norm, tmp, rows);
}

template <int Rows>
__aicore__ inline void Convolve(LocalTensor<float> sum, LocalTensor<float> product, LocalTensor<float> weights,
                                LocalTensor<bfloat16_t> input, LocalTensor<bfloat16_t> scratch, int rows, int firstTap,
                                int endTap)
{
    const int n = rows * Width;
    for (int tap = 0; tap < Taps; ++tap) {
        auto term = tap == 0 ? sum : product;
        if (tap >= firstTap && tap < endTap) {
            Cast(term, input[tap * Rows * Width], RoundMode::CAST_NONE, n);
        } else {
            Duplicate(term, 0.f, n);
        }
        PipeBarrier<PIPE_V>();
        Mul(term, term, weights[tap * Width], 64, rows, {1, 1, 1, 16, 16, 0});
        Mul(term[64], term[64], weights[tap * Width + 64], 64, rows, {1, 1, 1, 16, 16, 0});
        PipeBarrier<PIPE_V>();
        RoundBf16(term, scratch, n);
        if (tap != 0) {
            Add(sum, sum, term, n);
            PipeBarrier<PIPE_V>();
            RoundBf16(sum, scratch, n);
        }
    }
}

// Read projected [F,S,H,D] or the spatial panel [span,H,S,D]. Each job
// owns one consecutive range of tokens in a single (frame,head) pair.
// firstFrame is relative to the spatial panel, including its left halo.
// Destination and beta already point to the first frame of this wave.
template <bool Temporal, bool Gate>
__aicore__ inline void Transform(GM_ADDR source, GM_ADDR destination, GM_ADDR beta, GM_ADDR filter, int frames,
                                 int heads, int tokens, int firstFrame = 0, int span = 0)
{
    constexpr int Rows = Temporal ? 32 : 64;
    constexpr int Tile = Rows * Width;
    constexpr int InputSize = (Temporal ? Taps * Tile + Taps * Width : Tile) + Rows;
    constexpr int OutputBase = 2 * InputSize;
    constexpr int ScratchBase = OutputBase + 2 * Tile;
    constexpr int FloatBase = (ScratchBase + Tile) * sizeof(bfloat16_t);
    constexpr int FloatCount = 2 * Tile + 64 + (Temporal ? Taps * Width : 0);
    static_assert(FloatBase + FloatCount * sizeof(float) <= 192 * 1024);
    LocalTensor<bfloat16_t> buf(TPosition::VECCALC, 0, ScratchBase + Tile);
    LocalTensor<float> x(TPosition::VECCALC, FloatBase, FloatCount);
    auto tmp = x[Tile], scales = x[2 * Tile];
    auto scratch = buf[ScratchBase];
    GlobalTensor<bfloat16_t> src, dst, gates, kernel;
    src.SetGlobalBuffer((__gm__ bfloat16_t *)source);
    dst.SetGlobalBuffer((__gm__ bfloat16_t *)destination);
    if constexpr (Gate) {
        gates.SetGlobalBuffer((__gm__ bfloat16_t *)beta);
    }
    if constexpr (Temporal) {
        kernel.SetGlobalBuffer((__gm__ bfloat16_t *)filter);
    }

    const int workers = GetBlockNum() * GetSubBlockNum();
    const int tiles = (tokens + Rows - 1) / Rows;
    const int jobs = frames * heads * tiles;
    PipeBarrier<PIPE_ALL>();
    int bank = 0;
    for (int job = GetBlockIdx(); job < jobs; job += workers) {
        const int fh = job / tiles;
        const int h = fh % heads;
        const int f = fh / heads;
        const int start = (job % tiles) * Rows;
        const int rows = tokens - start < Rows ? tokens - start : Rows;
        const int64_t row = int64_t(fh) * tokens + start;
        auto in = buf[bank * InputSize];
        auto out = buf[OutputBase + bank * Tile];
        auto gate = in[InputSize - Rows];
        const int center = firstFrame + f;
        const int firstTap = center < 2 ? 2 - center : 0;
        const int endTap = center + 2 < span ? Taps : span - center + 2;
        if (job >= 2 * workers) {
            WaitFlag<HardEvent::V_MTE2>(bank);
        }
        if constexpr (Temporal) {
            const int64_t pitch = int64_t(heads) * tokens * Width;
            const int64_t from = int64_t(center - 2 + firstTap) * pitch + (int64_t(h) * tokens + start) * Width;
            const uint32_t len = rows * Width * sizeof(bfloat16_t);
            // An extended copy uses a byte pitch, including when the frame
            // stride no longer fits the 16-bit block stride of DataCopy.
            DataCopyExtParams load{uint16_t(endTap - firstTap), len, uint32_t(pitch * 2 - len),
                                   uint32_t((Rows - rows) * Width / 16), 0};
            DataCopyPad(in[firstTap * Tile], src[from], load, {false, 0, 0, 0});
            DataCopy(in[Taps * Tile], kernel[h * Width], {Taps, Width / 16, uint16_t((heads - 1) * Width / 16), 0});
        } else {
            const int64_t from = ((int64_t(f) * tokens + start) * heads + h) * Width;
            DataCopy(in, src[from], {uint16_t(rows), Width / 16, uint16_t((heads - 1) * Width / 16), 0});
        }
        if constexpr (Gate) {
            DataCopyPad(gate, gates[row], {1, uint32_t(2 * rows), 0, 0, 0}, {false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(bank);
        WaitFlag<HardEvent::MTE2_V>(bank);

        if constexpr (Gate) {
            Cast(scales, gate, RoundMode::CAST_NONE, rows);
        }
        if constexpr (Temporal) {
            auto weights = x[2 * Tile + 64];
            Cast(weights, in[Taps * Tile], RoundMode::CAST_NONE, Taps * Width);
            PipeBarrier<PIPE_V>();
            Convolve<Rows>(x, tmp, weights, in, scratch, rows, firstTap, endTap);
        } else {
            Cast(x, in, RoundMode::CAST_NONE, rows * Width);
            PipeBarrier<PIPE_V>();
        }
        if (job + 2 * workers < jobs) {
            SetFlag<HardEvent::V_MTE2>(bank);
        }
        Activate(x, tmp, rows * Width);
        if constexpr (Gate) {
            if constexpr (!Temporal) {
                RoundBits(scales, tmp, rows);
            }
            Scale<true>(x, scales, tmp, rows);
        } else {
            Normalize(x, tmp, scales, scratch, rows);
        }

        if (job >= 2 * workers) {
            WaitFlag<HardEvent::MTE3_V>(bank);
        }
        Cast(out, x, RoundMode::CAST_RINT, rows * Width);
        SetFlag<HardEvent::V_MTE3>(bank);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::V_MTE3>(bank);
        DataCopy(dst[row * Width], out, rows * Width);
        if (job + 2 * workers < jobs) {
            SetFlag<HardEvent::MTE3_V>(bank);
        }
        bank ^= 1;
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ProjectedKV(GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR key, GM_ADDR value, int frames,
                                   int heads, int tokens)
{
    Transform<false, false>(k, key, nullptr, nullptr, frames, heads, tokens);
    Transform<false, true>(v, value, beta, nullptr, frames, heads, tokens);
}
} // namespace VectorOps
#endif

// Spatial depthwise 5x5, token-major input to head-major BF16 panel.
// All temporary tiles are per AIV, independent of the height and width.
namespace SpatialVector {
using namespace AscendC;

#if defined(__DAV_VEC__)
__aicore__ inline void Prepare(ForwardContext ctx, bool value, int height, int width)
{
    const int tokens = ctx.tokens;
    const int frameCount = ctx.spanFrames;
    constexpr int dim = 128;
    constexpr int tile = 64;
    constexpr int elements = tile * dim;
    constexpr int haloElements = (tile + 4) * dim;
    constexpr int taps = 25;
    const int workers = GetBlockNum() * GetSubBlockNum();
    const int worker = GetBlockIdx();
    GlobalTensor<bfloat16_t> input, panel;
    GlobalTensor<uint16_t> spatialWeight, temporalWeight, temporalPacked;
    input.SetGlobalBuffer((__gm__ bfloat16_t *)ctx.buffers[value ? V : K]);
    panel.SetGlobalBuffer((__gm__ bfloat16_t *)ctx.buffers[Panel]);
    spatialWeight.SetGlobalBuffer((__gm__ uint16_t *)ctx.buffers[value ? Vsp : Ksp]);
    temporalWeight.SetGlobalBuffer((__gm__ uint16_t *)ctx.buffers[value ? Vtm : Ktm]);
    temporalPacked.SetGlobalBuffer((__gm__ uint16_t *)ctx.buffers[value ? VTime : KTime]);

    LocalTensor<uint16_t> ordered(TPosition::VECCALC, 0, taps * dim);
    LocalTensor<float> weights(TPosition::VECCALC, 6400, taps * dim);
    LocalTensor<bfloat16_t> bf(TPosition::VECCALC, 19200, haloElements);
    LocalTensor<float> input32(TPosition::VECCALC, 19200 + haloElements * 2, haloElements);
    LocalTensor<float> product(TPosition::VECCALC, 19200 + haloElements * 6, elements);
    LocalTensor<float> sum(TPosition::VECCALC, 19200 + haloElements * 6 + elements * 4, elements);

    // One channel per 32-byte UB block. Matching padded reads and writes
    // transpose channel-major filters without scalar or indirect UB accesses.
    GlobalTensor<uint16_t> packed;
    packed.SetGlobalBuffer((__gm__ uint16_t *)ctx.buffers[GramA]);
    for (int job = worker; job < ctx.heads * (taps + 5); job += workers) {
        const int head = job / (taps + 5);
        const int k = job % (taps + 5);
        const bool temporal = k >= taps;
        const int kernel = temporal ? 5 : taps;
        const int tap = temporal ? k - taps : k;
        auto source = temporal ? temporalWeight : spatialWeight;
        auto destination = temporal ? temporalPacked : packed;
        const int target = temporal ? tap * ctx.heads + head : head * taps + tap;
        DataCopyExtParams read{dim, 2, uint32_t((kernel - 1) * 2), 0, 0};
        DataCopyPad(ordered, source[head * dim * kernel + tap], read, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(destination[target * dim], ordered, {dim, 2, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
    SyncAll<true>();

    const int tilesInRow = (width - 1) / tile + 1;
    const int64_t tilesInFrame = int64_t(tilesInRow) * height;
    const int64_t jobs = int64_t(frameCount) * ctx.heads * tilesInFrame;
    int loadedHead = -1;
    for (int64_t job = worker; job < jobs; job += workers) {
        const int64_t frameJob = job / tilesInFrame;
        const int head = frameJob / frameCount;
        const int frame = frameJob % frameCount;
        const int64_t frameHead = int64_t(frame) * ctx.heads + head;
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
            if (yy < 0 || yy >= height) {
                continue;
            }
            // Load the horizontal halo once for all five taps of this filter row.
            const int begin = x > 2 ? x - 2 : 0;
            const int end = width - x - n > 2 ? x + n + 2 : width;
            const uint16_t span = end - begin;
            const int64_t row = (int64_t(frame) * tokens + int64_t(yy) * width + begin) * ctx.heads + head;
            DataCopyParams read{span, dim / 16, uint16_t((ctx.heads - 1) * dim / 16), 0};
            DataCopy(bf, input[row * dim], read);
            PipeBarrier<PIPE_ALL>();
            Cast(input32, bf, RoundMode::CAST_NONE, span * dim);
            PipeBarrier<PIPE_V>();
            for (int kx = 0; kx < 5; ++kx) {
                const int xx = x + kx - 2;
                const int first = xx < 0 ? -xx : 0;
                const int last = n < width - xx ? n : width - xx;
                if (last <= first) {
                    continue;
                }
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
} // namespace SpatialVector

namespace Features {
using namespace AscendC;
#if defined(__DAV_VEC__)
// Build the two gather tables once per launch, distributed over the AIVs.
// The panel barrier after SeedBanks makes the indices visible to every AIV.
__aicore__ inline void InitGatherOffsets(GM_ADDR dst)
{
    constexpr int chunk = 128;
    GlobalTensor<uint32_t> table;
    table.SetGlobalBuffer((__gm__ uint32_t *)dst);
    LocalTensor<uint32_t> ub(TPosition::VECCALC, 0, chunk);
    for (int start = GetBlockIdx() * chunk; start < GATHER_COUNT; start += GetBlockNum() * GetSubBlockNum() * chunk) {
        const int count = start + chunk <= GATHER_COUNT ? chunk : GATHER_COUNT - start;
        for (int i = 0; i < count; ++i) {
            const int idx = start + i;
            uint32_t offset;
            if (idx < 6400) {
                // Expand a depthwise 5x5 filter into diagonal 16x16 blocks.
                const int lane = (idx / 16) % 16;
                offset = lane == idx % 16 ? 2 * (lane * 25 + idx / 256) : 800;
            } else if (idx < 6480) {
                offset = 2 * ((idx % 16) * 5 + (idx - 6400) / 16);
            } else {
                const int pos = idx - 6480;
                const int group = pos / 512, row = pos / 16 % 32;
                offset = 2 * ((row * 16 + group) * 16 + pos % 16);
            }
            ub.SetValue(i, offset);
        }
        // Only the scalar producer and the outgoing DMA share this buffer.
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(table[start], ub, count);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
    // SeedBanks reuses UB offset zero on both the vector and MTE2 pipelines.
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

__aicore__ inline void Pack(GM_ADDR src, GM_ADDR packed, GM_ADDR tables, int frames, int heads, int S)
{
    constexpr int tokens = 32, groups = 16, lanes = 16, elems = tokens * groups * lanes;
    AscendC::GlobalTensor<uint16_t> input, output;
    AscendC::GlobalTensor<uint32_t> offsets;
    input.SetGlobalBuffer((__gm__ uint16_t *)src);
    output.SetGlobalBuffer((__gm__ uint16_t *)packed);
    offsets.SetGlobalBuffer((__gm__ uint32_t *)(tables + 6480 * 4));
    AscendC::LocalTensor<uint16_t> u(AscendC::TPosition::VECCALC, 0, 2 * elems);
    AscendC::LocalTensor<uint32_t> index(AscendC::TPosition::VECCALC, 2 * elems * sizeof(uint16_t), elems);
    DataCopy(index, offsets, elems);
    PipeBarrier<PIPE_ALL>();
    int c1 = heads * 8, panels = (c1 + groups - 1) / groups, rows = (S + tokens - 1) / tokens;
    for (int job = GetBlockIdx(); job < frames * rows * panels; job += GetBlockNum() * GetSubBlockNum()) {
        int f = job / (rows * panels), t = job / panels % rows * tokens, c = job % panels * groups;
        uint16_t nr = S - t < tokens ? S - t : tokens, nc = c1 - c < groups ? c1 - c : groups;
        DataCopy(u, input[((int64_t(f) * S + t) * c1 + c) * lanes], {nr, nc, uint16_t(c1 - nc), uint16_t(groups - nc)});
        PipeBarrier<PIPE_ALL>();
        Gather(u[elems], u, index, 0, nc * tokens * lanes);
        PipeBarrier<PIPE_ALL>();
        // One strided store for all channel groups. The 5HD path bounds
        // the pitch by the two L1 input planes.
        DataCopy(output[((int64_t(f) * c1 + c) * S + t) * lanes], u[elems],
                 {nc, nr, uint16_t(tokens - nr), uint16_t(S - nr)});
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void Unpack(GM_ADDR src, GM_ADDR dst, int f, int h, int S)
{
    AscendC::GlobalTensor<bfloat16_t> a, b;
    a.SetGlobalBuffer((__gm__ bfloat16_t *)src);
    b.SetGlobalBuffer((__gm__ bfloat16_t *)dst);
    // 512 tokens x 128 BF16 fit in 128 KiB, independent of the grid.
    constexpr int chunk = 512;
    AscendC::LocalTensor<bfloat16_t> ub(AscendC::TPosition::VECCALC, 0, chunk * D);
    for (int j = GetBlockIdx(); j < f * h; j += GetBlockNum() * GetSubBlockNum()) {
        for (int t = 0; t < S; t += chunk) {
            const int n = S - t < chunk ? S - t : chunk;
            for (int z = 0; z < 8; ++z) {
                DataCopy(ub[z * 16], a[((int64_t(j) * 8 + z) * S + t) * 16], {uint16_t(n), 1, 0, 7});
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(b[(int64_t(j) * S + t) * D], ub, n * D);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

__aicore__ inline void PackWeights(GM_ADDR sp, GM_ADDR tm, GM_ADDR filter, GM_ADDR weights, GM_ADDR lut, int h)
{
    AscendC::GlobalTensor<uint16_t> a, t, b, u;
    a.SetGlobalBuffer((__gm__ uint16_t *)sp);
    t.SetGlobalBuffer((__gm__ uint16_t *)tm);
    b.SetGlobalBuffer((__gm__ uint16_t *)filter);
    u.SetGlobalBuffer((__gm__ uint16_t *)weights);
    AscendC::LocalTensor<uint16_t> buf(AscendC::TPosition::VECCALC, 0, 8000);
    auto m = buf[6400], x = buf[6816], o = buf[6896];
    AscendC::LocalTensor<uint32_t> indices(AscendC::TPosition::VECCALC, 32768, 6480);
    AscendC::GlobalTensor<uint32_t> offsets;
    offsets.SetGlobalBuffer((__gm__ uint32_t *)lut);
    DataCopy(indices, offsets, 6480);
    Duplicate(m[400], uint16_t(0), 16);
    PipeBarrier<PIPE_ALL>();
    for (int j = GetBlockIdx(); j < h * 8; j += GetBlockNum() * GetSubBlockNum()) {
        DataCopy(m, a[j * 400], 400);
        DataCopy(x, t[j * 80], 80);
        PipeBarrier<PIPE_ALL>();
        Gather(buf, m, indices, 0, 6400);
        Gather(o, x, indices[6400], 0, 80);
        PipeBarrier<PIPE_ALL>();
        DataCopy(b[j * 6400], buf, 6400);
        for (int k = 0; k < 5; ++k) {
            DataCopy(u[k * h * 128 + j * 16], o[k * 16], 16);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void SeedBanks(ForwardContext ctx, bool eyesOnly = false)
{
    AscendC::LocalTensor<float> ub(AscendC::TPosition::VECCALC, 0, 16384);
    AscendC::GlobalTensor<float> eye, p, s, init;
    eye.SetGlobalBuffer((__gm__ float *)ctx.buffers[Eye]);
    p.SetGlobalBuffer((__gm__ float *)ctx.buffers[Prefix]);
    s.SetGlobalBuffer((__gm__ float *)ctx.buffers[Suffix]);
    init.SetGlobalBuffer((__gm__ float *)ctx.buffers[Seed]);
    if (GetBlockIdx() == 0) {
        Duplicate(ub, 0.f, 16384);
        PipeBarrier<PIPE_ALL>();
        for (int d = 0; d < 128; ++d) {
            ub.SetValue(d * 129, 1.f);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(eye, ub, 16384);
        PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<float> twoEye;
        twoEye.SetGlobalBuffer((__gm__ float *)ctx.buffers[TwoEye]);
        Muls(ub, ub, 2.0f, 16384);
        PipeBarrier<PIPE_ALL>();
        DataCopy(twoEye, ub, 16384);
        PipeBarrier<PIPE_ALL>();
    }
    if (eyesOnly) {
        return;
    }
    for (int j = GetBlockIdx(); j < ctx.heads; j += GetBlockNum() * GetSubBlockNum()) {
        if (ctx.hasSeed) {
            DataCopy(ub, init[j * 16384], 16384);
        } else {
            Duplicate(ub, 0.f, 16384);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(p[j * 16384], ub, 16384);
        DataCopy(s[(int64_t(ctx.frames) * ctx.heads + j) * 16384], ub, 16384);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void CastKeys(ForwardContext ctx, int tokens)
{
    AscendC::LocalTensor<float> vals(AscendC::TPosition::VECCALC, 0, 4096);
    auto factors = vals[4096], scales = vals[8192];
    auto bf = vals[8256].ReinterpretCast<bfloat16_t>();
    auto bt = bf[4096];
    AscendC::GlobalTensor<bfloat16_t> k, b;
    k.SetGlobalBuffer((__gm__ bfloat16_t *)ctx.buffers[Key]);
    b.SetGlobalBuffer((__gm__ bfloat16_t *)ctx.buffers[Beta]);
    AscendC::GlobalTensor<float> x, w;
    x.SetGlobalBuffer((__gm__ float *)ctx.buffers[K32]);
    w.SetGlobalBuffer((__gm__ float *)ctx.buffers[WK32]);
    auto repeated = vals[11008];
    int rows = ctx.frames * ctx.heads * tokens;
    for (int j = GetBlockIdx(); j < (rows + 31) / 32; j += GetBlockNum() * GetSubBlockNum()) {
        int r = 32 * j;
        int n = rows - r < 32 ? rows - r : 32;
        DataCopy(bf, k[int64_t(r) * 128], n * 128);
        DataCopyPad(bt, b[r], {1, uint32_t(2 * n), 0, 0, 0}, {true, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(vals, bf, AscendC::RoundMode::CAST_NONE, n * 128);
        Cast(scales, bt, AscendC::RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        // Expand each scalar to one 32-byte block. Each Mul reuses that
        // block eight times and advances one block per token.
        Brcb(repeated, scales, (n + 7) / 8, {1, 8});
        PipeBarrier<PIPE_ALL>();
        DataCopy(x[int64_t(r) * 128], vals, n * 128);
        Mul(factors, vals, repeated, 64, n, {1, 1, 0, 16, 16, 1});
        Mul(factors[64], vals[64], repeated, 64, n, {1, 1, 0, 16, 16, 1});
        PipeBarrier<PIPE_ALL>();
        DataCopy(w[int64_t(r) * 128], factors, n * 128);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void CastB(ForwardContext ctx)
{
    AscendC::GlobalTensor<bfloat16_t> src;
    AscendC::GlobalTensor<float> dst;
    src.SetGlobalBuffer((__gm__ bfloat16_t *)ctx.buffers[B16]);
    dst.SetGlobalBuffer((__gm__ float *)ctx.buffers[B32]);
    AscendC::LocalTensor<float> v(AscendC::TPosition::VECCALC, 0, 8192);
    auto b = v[8192].ReinterpretCast<bfloat16_t>();
    for (int j = GetBlockIdx(); j < ctx.frames * ctx.heads * 2; j += GetBlockNum() * GetSubBlockNum()) {
        int64_t off = int64_t(j) * 8192;
        DataCopy(b, src[off], 8192);
        PipeBarrier<PIPE_ALL>();
        Cast(v, b, AscendC::RoundMode::CAST_NONE, 8192);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[off], v, 8192);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void PackProjection(ForwardContext ctx, bool value, GM_ADDR packed, GM_ADDR filter)
{
    PackWeights(ctx.buffers[value ? Vsp : Ksp], ctx.buffers[value ? Vtm : Ktm], filter,
                ctx.buffers[value ? VTime : KTime], ctx.buffers[ConvOffsets], ctx.heads);
    Pack(ctx.buffers[value ? V : K], packed, ctx.buffers[ConvOffsets], ctx.spanFrames, ctx.heads, ctx.tokens);
}

__aicore__ inline void Temporal(ForwardContext ctx, bool value, int first, int count)
{
    const int64_t row = int64_t(first) * ctx.heads * ctx.tokens;
    const int64_t offset = row * D * sizeof(bfloat16_t);
    if (value) {
        VectorOps::Transform<true, true>(ctx.buffers[Panel], ctx.buffers[Value] + offset,
                                         ctx.buffers[Beta] + row * sizeof(bfloat16_t), ctx.buffers[VTime], count,
                                         ctx.heads, ctx.tokens, first + ctx.leftHalo, ctx.spanFrames);
    } else {
        VectorOps::Transform<true, false>(ctx.buffers[Panel], ctx.buffers[Key] + offset, nullptr, ctx.buffers[KTime],
                                          count, ctx.heads, ctx.tokens, first + ctx.leftHalo, ctx.spanFrames);
    }
}

__aicore__ inline void QueryFeatures(ForwardContext ctx, int first, int count)
{
    if (!count) {
        return;
    }
    const int64_t bytes = int64_t(first) * ctx.heads * ctx.tokens * D * sizeof(bfloat16_t);
    VectorOps::Transform<false, false>(ctx.buffers[Q] + bytes, ctx.buffers[Query] + bytes, nullptr, nullptr, count,
                                       ctx.heads, ctx.tokens);
}
#endif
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

__aicore__ inline void InitTextIterate(const ForwardContext &block)
{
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
}

__aicore__ inline void StoreTextSeed(const ForwardContext &block, int head, bool refine)
{
    GlobalTensor<float> hi, lo, dest;
    hi.SetGlobalBuffer((__gm__ float *)block.buffers[Trans]);
    lo.SetGlobalBuffer((__gm__ float *)block.buffers[First]);
    dest.SetGlobalBuffer((__gm__ float *)block.buffers[Seed] + head * 16384);
    LocalTensor<float> u(TPosition::VECCALC, 0, 2048);
    for (int off = GetBlockIdx() * 1024; off < block.heads * 16384; off += GetBlockNum() * GetSubBlockNum() * 1024) {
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
}
#endif
} // namespace Projection

} // namespace VDN

#endif // VDN_FEATURES_VECTOR_H
