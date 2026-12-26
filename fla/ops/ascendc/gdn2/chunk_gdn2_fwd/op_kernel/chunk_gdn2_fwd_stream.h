// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
#if defined(__DAV_C310_VEC__)
#include "arch35/chunk_gdn2_fwd_stream_vf.h"
#endif
namespace Gdn2Forward {
using namespace AscendC;
namespace recurrent {
// Each AIV owns all K rows of its V stripe. Nothing is spilled between
// tokens. The two matrix buffers hold at most 8192 FP32 elements each.
using Vec = LocalTensor<float>;
template <class T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR ptr)
{
    GlobalTensor<T> x;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr));
    return x;
}
__aicore__ inline Vec Buffer(int kb)
{
    return Vec(TPosition::VECCALC, kb * 1024, 8192);
}
__aicore__ inline void Sync()
{
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void Fence()
{
    PipeBarrier<PIPE_V>();
}

template <class T>
__aicore__ inline void Read(Vec dst, GM_ADDR ptr, uint64_t offset, uint32_t cols, uint32_t pitch, uint32_t rows = 1,
                            uint32_t skip = 0)
{
    constexpr uint32_t bytes = sizeof(T);
    uint32_t blocks = (cols * bytes + 31) / 32;
    DataCopyExtParams dma{uint16_t(rows), cols * bytes, skip * bytes, pitch * bytes / 32 - blocks, 0};
    DataCopyPadExtParams<T> pad{true, 0, uint8_t(blocks * 32 / bytes - cols), 0};
    DataCopyPad(dst.ReinterpretCast<T>(), Global<T>(ptr)[offset], dma, pad);
}
template <class T>
__aicore__ inline void Convert(Vec dst, Vec src, uint32_t size)
{
    if constexpr (sizeof(T) != 4)
        Cast(dst, src.ReinterpretCast<T>(), RoundMode::CAST_NONE, size);
}
template <class T>
__aicore__ inline void Write(Vec src, GM_ADDR ptr, uint64_t offset, uint32_t cols, uint32_t pitch, uint32_t rows = 1,
                             uint32_t skip = 0)
{
    constexpr uint32_t bytes = sizeof(T);
    DataCopyExtParams dma{uint16_t(rows), cols * bytes, pitch * bytes / 32 - (cols * bytes + 31) / 32, skip * bytes, 0};
    auto data = src.ReinterpretCast<T>();
    if constexpr (bytes == 2) {
        data = Buffer(96).ReinterpretCast<T>();
        Cast(data, src, RoundMode::CAST_RINT, pitch * rows);
    }
    Sync();
    DataCopyPad(Global<T>(ptr)[offset], data, dma);
    Sync();
}
// Generate transposed byte offsets once, doubling the initialized rows.
__aicore__ inline void Offsets(uint32_t rows, uint32_t cols)
{
    auto idx = Buffer(64).ReinterpretCast<int32_t>();
    CreateVecIndex(idx, int32_t(0), 8);
    Fence();
    Muls(idx, idx, int32_t(rows * 4), 8);
    Fence();
    for (uint32_t j = 8; j < cols; j *= 2) {
        Adds(idx[j], idx, int32_t(j * rows * 4), j < cols - j ? j : cols - j);
        Fence();
    }
    for (uint32_t i = 1; i < rows; i *= 2) {
        Adds(idx[i * cols], idx, int32_t(i * 4), cols * (i < rows - i ? i : rows - i));
        Fence();
    }
}
__aicore__ inline void Transpose(Vec dst, Vec src, uint32_t count)
{
    Gather(dst, src, Buffer(64).ReinterpretCast<uint32_t>(), 0, count);
    Fence();
}
template <class T>
__aicore__ inline void Save(GM_ADDR ptr, uint64_t base, uint32_t col, uint32_t width, uint32_t tile, uint32_t k,
                            uint32_t rows, uint32_t v, bool vk)
{
    if (vk) {
        Transpose(Buffer(32), Buffer(0), rows * tile);
        Write<T>(Buffer(32), ptr, base + uint64_t(col) * k, k, rows, width);
    } else
        Write<T>(Buffer(0), ptr, base + col, width, tile, k, v - width);
}
__aicore__ inline void NormalizeRows(Vec x, uint32_t rows)
{
    Vec z = Buffer(132), sum = Buffer(133), factor = Buffer(134);
    Mul(z, x, x, rows);
    Fence();
    Duplicate(factor, 0.f, 8);
    Fence();
    for (uint32_t i = 0; i < rows; i += 64) {
        WholeReduceSum(factor[i / 64], z[i], rows - i < 64 ? rows - i : 64, 1, 1, 1, 8);
    }
    Fence();
    WholeReduceSum(sum, factor, 8, 1, 1, 1, 8);
    Fence();
    Adds(sum, sum, 1.e-6f, 8);
    Fence();
    Sqrt(sum, sum, 8);
    Fence();
    Brcb(factor, sum, 1, BrcbRepeatParams{1, 8});
    Fence();
    Div(x, x, factor, 8, rows / 8, BinaryRepeatParams{1, 1, 1, 1, 1, 0});
    Fence();
}
__aicore__ inline void Logistic(Vec x, uint32_t count, float scale = 1.f)
{
    Vec one = Buffer(132);
    Muls(x, x, -scale, count);
    Duplicate(one, 1.f, count);
    Fence();
    Exp(x, x, count);
    Fence();
    Adds(x, x, 1.f, count);
    Fence();
    Div(x, one, x, count);
    Fence();
}
template <class TD>
__aicore__ inline void Activate(const TD &td, uint32_t rows, float alpha)
{
    Vec q = Buffer(120), k = Buffer(121), b = Buffer(122), g = Buffer(123), w = Buffer(125);
    if (td.flags & Normalize) {
        NormalizeRows(q, rows);
        NormalizeRows(k, rows);
    }
    if (td.flags & BWSigmoid) {
        Logistic(b, rows);
        Logistic(w, td.tile);
        if (td.flags & NegativeEigenvalue) {
            Muls(b, b, 2.f, rows);
            Fence();
        }
    }
    if (td.flags & RawGate) {
        if (td.flags & HasDtBias) {
            Add(g, g, Buffer(126), rows);
            Fence();
        }
        if (td.flags & BoundedGate) {
            Logistic(g, rows, alpha);
            Muls(g, g, td.lower, rows);
        } else {
            // Compute log(softplus(x)) + A_log. In the negative tail
            // softplus(x) ~ exp(x), so even x=-1000,A_log=1000 is finite.
            // Correct the rounding of 1+exp(-abs(x)) before taking its log.
            Vec y = Buffer(132), onePlus = Buffer(133), delta = Buffer(134), tail = Buffer(135);
            Maxs(y, g, -16.f, rows);
            Fence();
            Sub(tail, g, y, rows);
            Maxs(g, y, 0.f, rows);
            Fence();
            Abs(y, y, rows);
            Fence();
            Muls(y, y, -1.f, rows);
            Fence();
            Exp(y, y, rows);
            Fence();
            Adds(onePlus, y, 1.f, rows);
            Fence();
            Adds(delta, onePlus, -1.f, rows);
            Fence();
            Sub(delta, y, delta, rows);
            Fence();
            Div(delta, delta, onePlus, rows);
            Fence();
            Ln(onePlus, onePlus, rows);
            Fence();
            Add(g, g, onePlus, rows);
            Fence();
            Add(g, g, delta, rows);
            Fence();
            Ln(g, g, rows);
            Adds(tail, tail, alpha, rows);
            Fence();
            Add(g, g, tail, rows);
            Fence();
            Exp(g, g, rows);
            Fence();
            Muls(g, g, -1.f, rows);
        }
        Fence();
    }
    Exp(g, g, rows);
    Mul(b, b, k, rows);
    Mul(w, w, Buffer(124), td.tile);
    Fence();
}
// Vectorize the outer product across V. Repeat stride 0 reuses one
// broadcast K coefficient across the entire stripe.
template <bool update>
__aicore__ inline void Product(Vec dst, Vec matrix, Vec x, uint32_t rows, uint32_t tile)
{
    Vec coeff = Buffer(136);
    Brcb(coeff, x, rows / 8, BrcbRepeatParams{1, 8});
    Fence();
    uint8_t stride = tile / 8;
    for (uint32_t i = 0; i < rows; i += 128) {
        uint32_t n = rows - i < 128 ? rows - i : 128;
        if constexpr (update)
            MulAddDst(dst[i * tile], coeff[i * 8], matrix, tile, n, BinaryRepeatParams{1, 0, 1, stride, 1, 0});
        else
            Mul(dst[i * tile], matrix[i * tile], coeff[i * 8], tile, n, BinaryRepeatParams{1, 1, 0, stride, stride, 1});
    }
    Fence();
}
__aicore__ inline void Project(Vec x, uint32_t rows, uint32_t tile)
{
    Vec tmp = Buffer(32);
    Product<false>(tmp, Buffer(0), x, rows, tile);
    while (rows > 1) {
        uint32_t halfRows = (rows + 1) / 2;
        Add(tmp, tmp, tmp[halfRows * tile], (rows - halfRows) * tile);
        Fence();
        rows = halfRows;
    }
}
template <class T, class G, class TD>
__aicore__ inline void Step(const TD &td, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR b, GM_ADDR w, GM_ADDR out,
                            uint64_t token, uint32_t col, uint32_t width, uint32_t rows, float alpha)
{
    uint32_t tile = td.tile, key = td.keyWidth;
    uint64_t x = token * key, y = token * td.valueWidth + col;
    // FP32 gates are loaded in-place. Clear an uncovered half-block
    // before reusing the previous token's exponentiated values.
    if constexpr (sizeof(G) == 4) {
        if (rows - key >= 8) {
            Duplicate(Buffer(123)[rows - 8], 0.f, 8);
            Sync();
        }
    }
    Read<T>(Buffer(sizeof(T) == 4 ? 120 : 144), q, x, key, rows);
    Read<T>(Buffer(sizeof(T) == 4 ? 121 : 145), k, x, key, rows);
    Read<T>(Buffer(sizeof(T) == 4 ? 122 : 146), b, x, key, rows);
    Read<G>(Buffer(sizeof(G) == 4 ? 123 : 147), g, x, key, rows);
    Read<T>(Buffer(sizeof(T) == 4 ? 124 : 148), v, y, width, tile);
    Read<T>(Buffer(sizeof(T) == 4 ? 125 : 149), w, y, width, tile);
    Sync();
    Convert<T>(Buffer(120), Buffer(144), rows);
    Convert<T>(Buffer(121), Buffer(145), rows);
    Convert<T>(Buffer(122), Buffer(146), rows);
    Convert<G>(Buffer(123), Buffer(147), rows);
    Convert<T>(Buffer(124), Buffer(148), tile);
    Convert<T>(Buffer(125), Buffer(149), tile);
    Fence();
    Activate(td, rows, alpha);
    Product<false>(Buffer(0), Buffer(0), Buffer(123), rows, tile);
    Project(Buffer(122), rows, tile);
    Sub(Buffer(125), Buffer(125), Buffer(32), tile);
    Fence();
    Product<true>(Buffer(0), Buffer(125), Buffer(121), rows, tile);
    Project(Buffer(120), rows, tile);
    Muls(Buffer(32), Buffer(32), td.scale, tile);
    Fence();
    Write<T>(Buffer(32), out, y, width, tile);
}
#if defined(__DAV_C310_VEC__)
template <class T, class G, class TD>
__aicore__ inline void Batch(const TD &td, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR b, GM_ADDR w,
                             GM_ADDR out, uint64_t token, uint32_t col, uint32_t width, uint32_t count, float alpha)
{
    uint32_t rows = td.keyWidth, tile = td.tile;
    uint64_t x = token * rows, y = token * td.valueWidth + col;
    uint32_t skip = (td.heads - 1) * rows, gap = td.heads * td.valueWidth - width;
    Read<T>(Buffer(sizeof(T) == 4 ? 128 : 32), q, x, rows, rows, count, skip);
    Read<T>(Buffer(sizeof(T) == 4 ? 144 : 40), k, x, rows, rows, count, skip);
    Read<T>(Buffer(sizeof(T) == 4 ? 160 : 48), b, x, rows, rows, count, skip);
    Read<G>(Buffer(sizeof(G) == 4 ? 176 : 56), g, x, rows, rows, count, skip);
    Read<T>(Buffer(sizeof(T) == 4 ? 192 : 96), v, y, width, tile, count, gap);
    Read<T>(Buffer(sizeof(T) == 4 ? 208 : 104), w, y, width, tile, count, gap);
    Sync();
    Convert<T>(Buffer(128), Buffer(32), rows * count);
    Convert<T>(Buffer(144), Buffer(40), rows * count);
    Convert<T>(Buffer(160), Buffer(48), rows * count);
    Convert<G>(Buffer(176), Buffer(56), rows * count);
    Convert<T>(Buffer(192), Buffer(96), tile * count);
    Convert<T>(Buffer(208), Buffer(104), tile * count);
    Fence();
    AscendC::VF_CALL<ActivatePanel>(Addr(Buffer(128)), Addr(Buffer(126)), Addr(Buffer(116)), rows, tile, count,
                                    td.flags, alpha, td.lower);
    Fence();
    AscendC::VF_CALL<RecurrentPanel>(Addr(Buffer(0)), Addr(Buffer(128)), Addr(Buffer(112)), rows, tile, td.scale,
                                     count);
    Fence();
    Write<T>(Buffer(112), out, y, width, tile, count, gap);
}
#endif
} // namespace recurrent
template <class T, class G, class TD>
__aicore__ inline void Stream(const TD &td, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR b, GM_ADDR w,
                              GM_ADDR initial, GM_ADDR al, GM_ADDR bias, GM_ADDR cu, GM_ADDR out, GM_ADDR ht,
                              GM_ADDR hs)
{
    using namespace recurrent;
    uint32_t key = td.keyWidth, val = td.valueWidth, tile = td.tile, rows = (key + 15) / 16 * 16;
    uint32_t stripes = (val - 1) / tile + 1;
    bool vk = td.flags & StateVFirst;
    uint64_t size = uint64_t(key) * val;
    Duplicate(Buffer(144), 0.f, 6 * 256);
    Duplicate(Buffer(120), 0.f, 6 * 256);
    Duplicate(Buffer(126), 0.f, 256);
    Sync();
    for (uint64_t job = GetBlockIdx(); job < uint64_t(td.sequences) * td.heads * stripes; job += td.groups * 2) {
        uint32_t sh = job / stripes, seq = sh / td.heads, head = sh % td.heads, col = (job % stripes) * tile;
        uint32_t width = val - col < tile ? val - col : tile;
        uint64_t start = cu ? Global<int64_t>(cu).GetValue(seq) : uint64_t(seq) * td.length;
        uint64_t end = cu ? Global<int64_t>(cu).GetValue(seq + 1) : start + td.length;
        uint64_t chunk = uint64_t(seq) * ((uint64_t(td.length) + td.chunk - 1) / td.chunk);
        if (cu && hs) {
            chunk = 0;
            for (uint32_t i = 0; i < seq; ++i)
                chunk +=
                    (Global<int64_t>(cu).GetValue(i + 1) - Global<int64_t>(cu).GetValue(i) + td.chunk - 1) / td.chunk;
        }
        Duplicate(Buffer(0), 0.f, rows * tile);
        Sync();
        if (td.flags & HasInitialState) {
            if (vk) {
                Duplicate(Buffer(32), 0.f, rows * tile);
                Sync();
                Read<float>(Buffer(32), initial, size * sh + uint64_t(col) * key, key, rows, width);
                Offsets(rows, tile);
                Sync();
                Transpose(Buffer(0), Buffer(32), rows * tile);
            } else {
                Read<float>(Buffer(0), initial, size * sh + col, width, tile, key, val - width);
                Sync();
            }
        }
        if (vk && (ht || hs))
            Offsets(tile, rows);
        if (td.flags & HasDtBias)
            Read<float>(Buffer(126), bias, uint64_t(head) * key, key, rows);
        float alpha = 1.f;
        if (td.flags & HasALog) {
            alpha = Global<float>(al).GetValue(head);
            if (td.flags & BoundedGate) {
                Duplicate(Buffer(127), alpha > 88.f ? 88.f : alpha, 8);
                Fence();
                Exp(Buffer(127), Buffer(127), 8);
                Sync();
                alpha = Buffer(127).GetValue(0);
            }
        }
        Sync();
        for (uint64_t t = start; t < end; ++t) {
            if (hs && (t - start) % td.chunk == 0) {
                uint64_t base = (chunk++ * td.heads + head) * size;
                if (td.flags & TrainingCache)
                    Save<float>(hs, base, col, width, tile, key, rows, val, vk);
                else
                    Save<T>(hs, base, col, width, tile, key, rows, val, vk);
            }
#if defined(__DAV_C310_VEC__)
            if (rows == key && td.heads <= UINT32_MAX / 4 / key && td.heads <= UINT32_MAX / 4 / val) {
                uint32_t count = end - t > 16 ? 16 : end - t;
                Batch<T, G>(td, q, k, v, g, b, w, out, t * td.heads + head, col, width, count, alpha);
                t += count - 1;
                continue;
            }
#endif
            Step<T, G>(td, q, k, v, g, b, w, out, t * td.heads + head, col, width, rows, alpha);
        }
        if (ht)
            Save<float>(ht, sh * size, col, width, tile, key, rows, val, vk);
    }
}
} // namespace Gdn2Forward
