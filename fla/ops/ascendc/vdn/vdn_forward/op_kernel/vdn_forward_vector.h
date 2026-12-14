// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_NPU_VDN_FORWARD_VECTOR_H
#define FLA_NPU_VDN_FORWARD_VECTOR_H

#include "kernel_operator.h"

#if defined(__DAV_VEC__)
namespace VdnVector {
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
        if (tap >= firstTap && tap < endTap)
            Cast(term, input[tap * Rows * Width], RoundMode::CAST_NONE, n);
        else
            Duplicate(term, 0.f, n);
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
    if constexpr (Gate)
        gates.SetGlobalBuffer((__gm__ bfloat16_t *)beta);
    if constexpr (Temporal)
        kernel.SetGlobalBuffer((__gm__ bfloat16_t *)filter);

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
        if (job >= 2 * workers)
            WaitFlag<HardEvent::V_MTE2>(bank);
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
        if constexpr (Gate)
            DataCopyPad(gate, gates[row], {1, uint32_t(2 * rows), 0, 0, 0}, {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(bank);
        WaitFlag<HardEvent::MTE2_V>(bank);

        if constexpr (Gate)
            Cast(scales, gate, RoundMode::CAST_NONE, rows);
        if constexpr (Temporal) {
            auto weights = x[2 * Tile + 64];
            Cast(weights, in[Taps * Tile], RoundMode::CAST_NONE, Taps * Width);
            PipeBarrier<PIPE_V>();
            Convolve<Rows>(x, tmp, weights, in, scratch, rows, firstTap, endTap);
        } else {
            Cast(x, in, RoundMode::CAST_NONE, rows * Width);
            PipeBarrier<PIPE_V>();
        }
        if (job + 2 * workers < jobs)
            SetFlag<HardEvent::V_MTE2>(bank);
        Activate(x, tmp, rows * Width);
        if constexpr (Gate) {
            if constexpr (!Temporal)
                RoundBits(scales, tmp, rows);
            Scale<true>(x, scales, tmp, rows);
        } else
            Normalize(x, tmp, scales, scratch, rows);

        if (job >= 2 * workers)
            WaitFlag<HardEvent::MTE3_V>(bank);
        Cast(out, x, RoundMode::CAST_RINT, rows * Width);
        SetFlag<HardEvent::V_MTE3>(bank);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::V_MTE3>(bank);
        DataCopy(dst[row * Width], out, rows * Width);
        if (job + 2 * workers < jobs)
            SetFlag<HardEvent::MTE3_V>(bank);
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
} // namespace VdnVector
#endif
#endif // FLA_NPU_VDN_FORWARD_VECTOR_H
