// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "../inplace_gdn_recoverssm_commit_compact_fused_tiling.h"

namespace GdnCommit {
using namespace AscendC;
constexpr uint32_t ROWS = 64;
constexpr uint32_t DIM = 128;
constexpr uint32_t TILE = ROWS * DIM;
constexpr uint32_t WINDOW = 4096;

struct Plan {
    int32_t src, dst, n, boundary, r, m;
    bool snapshot;
};

__aicore__ inline int32_t Read(GM_ADDR a, uint32_t i)
{
    return reinterpret_cast<__gm__ int32_t *>(a)[i];
}

__aicore__ inline bool Valid(int32_t id, const GdnCommitTiling &p)
{
    return id > p.nullId && static_cast<uint32_t>(id) < p.blocks;
}

// Both reads precede either write. Increasing offsets preserve unread data
// when a long window is shifted left in the source block itself.
__aicore__ inline void Compact(const GdnCommitTiling &p, const Plan &a, uint32_t part,
                              GlobalTensor<uint16_t> &conv, LocalTensor<uint16_t> scratch)
{
    uint32_t parts = 2 * p.heads;
    uint32_t begin = static_cast<uint64_t>(p.channels) * part / parts;
    uint32_t end = static_cast<uint64_t>(p.channels) * (part + 1) / parts;
    uint32_t history = p.width - p.tokens + 1;
    for (uint32_t d = begin; d < end;) {
        uint32_t pitch = history > WINDOW ? WINDOW : (history + 15) / 16 * 16;
        uint32_t count = WINDOW / pitch;
        if (count > end - d) count = end - d;
        const uint64_t block = static_cast<uint64_t>(p.channels) * p.width;
        const uint64_t base = static_cast<uint64_t>(d) * p.width;
        for (uint32_t pos = 0; pos < history;) {
            uint32_t size = history - pos > WINDOW ? WINDOW : history - pos;
            uint32_t gap = count == 1 ? 0 : (p.width - size) * 2;
            DataCopyExtParams read{static_cast<uint16_t>(count), size * 2, gap, 0, 0};
            DataCopyExtParams write{static_cast<uint16_t>(count), size * 2, 0, gap, 0};
            DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
            uint64_t from = a.src * block + base + pos;
            DataCopyPad(scratch, conv[from + a.n - 1], read, pad);
            if (a.snapshot) DataCopyPad(scratch[WINDOW], conv[from + a.r - 1], read, pad);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(conv[a.dst * block + base + pos], scratch, write);
            if (a.snapshot) DataCopyPad(conv[a.boundary * block + base + pos], scratch[WINDOW], write);
            PipeBarrier<PIPE_ALL>();
            pos += size;
        }
        d += count;
    }
}

template<class T>
__aicore__ inline void Store(GlobalTensor<T> &state, uint64_t offset, LocalTensor<float> h,
                            LocalTensor<bfloat16_t> tmp)
{
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) == 2) {
        Cast(tmp, h, RoundMode::CAST_RINT, TILE);
        PipeBarrier<PIPE_ALL>();
        DataCopy(state[offset], tmp, TILE);
    } else {
        PipeBarrier<PIPE_ALL>();
        DataCopy(state[offset], h, TILE);
    }
    PipeBarrier<PIPE_ALL>();
}

// The A2 multiply-add rounds the product before addition. Split each FP32
// correction into an 8-bit significand and its residual. Both partial products
// with a BF16 key fit in FP32. Recover the lost product bits, then use TwoSum
// to retain the rounding error of the state addition before the final round.
__aicore__ inline void ReplayStep(LocalTensor<float> h, LocalTensor<float> c,
                                  LocalTensor<float> k, LocalTensor<float> scratch)
{
    constexpr int halfRows = ROWS / 2;
    constexpr int elements = halfRows * DIM;
    auto hi = scratch[512];
    auto lo = scratch[576];
    auto rounded = scratch[640].ReinterpretCast<bfloat16_t>();
    Cast(rounded, c, RoundMode::CAST_RINT, ROWS);
    PipeBarrier<PIPE_V>();
    Cast(hi, rounded, RoundMode::CAST_NONE, ROWS);
    PipeBarrier<PIPE_V>();
    Sub(lo, c, hi, ROWS);
    PipeBarrier<PIPE_V>();
    auto bcHigh = scratch[704];
    auto bcLow = scratch[1216];
    Brcb(scratch, c, ROWS / 8, {1, 8});
    Brcb(bcHigh, hi, ROWS / 8, {1, 8});
    Brcb(bcLow, lo, ROWS / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    auto product = scratch[2048];
    auto residue = product[elements];
    auto sum = residue[elements];
    auto delta = sum[elements];
    auto rest = delta[elements];
    BinaryRepeatParams outer{1, 0, 1, 16, 1, 0};
    for (int row = 0; row < ROWS; row += halfRows) {
        auto x = h[row * DIM];
        for (int col = 0; col < DIM; col += 64) {
            Mul(product[col], scratch[row * 8], k[col], 64, halfRows, outer);
            Mul(residue[col], bcHigh[row * 8], k[col], 64, halfRows, outer);
        }
        PipeBarrier<PIPE_V>();
        Sub(residue, residue, product, elements);
        Add(sum, x, product, elements);
        PipeBarrier<PIPE_V>();
        for (int col = 0; col < DIM; col += 64)
            MulAddDst<float, float>(residue[col], bcLow[row * 8], k[col], 64, halfRows, outer);
        Sub(delta, sum, x, elements);
        PipeBarrier<PIPE_V>();
        Sub(rest, sum, delta, elements);
        Sub(product, product, delta, elements);
        PipeBarrier<PIPE_V>();
        Sub(rest, x, rest, elements);
        PipeBarrier<PIPE_V>();
        Add(rest, rest, product, elements);
        PipeBarrier<PIPE_V>();
        Add(rest, rest, residue, elements);
        PipeBarrier<PIPE_V>();
        Add(x, sum, rest, elements);
        PipeBarrier<PIPE_V>();
    }
}

template<class T>
__aicore__ inline void Process(const GdnCommitTiling &p, GM_ADDR convAddr, GM_ADDR stateAddr,
    GM_ADDR corrAddr, GM_ADDR keyAddr, GM_ADDR decayAddr, GM_ADDR src, GM_ADDR dst, GM_ADDR length,
    GM_ADDR boundary, GM_ADDR recovery, GM_ADDR boundaryLength)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(work, 160 * 1024);
    auto h = work.Get<float>();
    auto tmp = work.Get<bfloat16_t>()[16384];    // 32 KiB
    auto corr = h[12288];                        // 48 KiB
    auto kb = tmp[12288];                        // 56 KiB
    auto k = h[15360];                           // 60 KiB
    auto db = tmp[18432];                        // 68 KiB
    auto decay = h[17424];
    auto scratch = h[18432];                     // 72..160 KiB, reused for windows
    auto windows = work.Get<uint16_t>()[40960];  // 80 KiB
    ListTensorDesc convList(convAddr), stateList(stateAddr), corrList(corrAddr);
    ListTensorDesc keyList(keyAddr), decayList(decayAddr);
    uint32_t core = GetBlockIdx();
    uint32_t q = p.tasks / GetBlockNum();
    uint32_t rem = p.tasks % GetBlockNum();
    uint32_t first = core * q + (core < rem ? core : rem);
    uint32_t last = first + q + (core < rem);
    for (uint32_t task = first; task < last; ++task) {
        uint32_t part = task % (2 * p.heads);
        uint32_t row = (part % 2) * ROWS;
        uint32_t head = part / 2;
        uint32_t b = task / (2 * p.heads) % p.batch;
        uint32_t l = task / (2 * p.heads * p.batch);
        Plan a{Read(src, b), Read(dst, b), Read(length, b), 0, 0, 0, false};
        if (!Valid(a.src, p) || !Valid(a.dst, p) || a.n <= 0 || static_cast<uint32_t>(a.n) > p.tokens)
            continue;
        if (p.align) {
            a.boundary = Read(boundary, b);
            a.r = Read(recovery, b);
            a.m = p.hasBoundaryLength ? Read(boundaryLength, b) : a.r;
            a.snapshot = Valid(a.boundary, p) && a.boundary != a.dst &&
                         a.r > 0 && a.r <= a.n && a.m > 0 && a.m <= a.n;
        }
        GlobalTensor<T> state;
        GlobalTensor<float> c;
        GlobalTensor<bfloat16_t> keys, gates;
        GlobalTensor<uint16_t> conv;
        state.SetGlobalBuffer(stateList.GetDataPtr<T>(l));
        conv.SetGlobalBuffer(convList.GetDataPtr<uint16_t>(l));
        uint64_t record = static_cast<uint64_t>(a.src) * p.heads + head;
        uint64_t token = record * p.tokens;
        c.SetGlobalBuffer(corrList.GetDataPtr<float>(l) + token * DIM);
        keys.SetGlobalBuffer(keyList.GetDataPtr<bfloat16_t>(l) + token * DIM);
        gates.SetGlobalBuffer(decayList.GetDataPtr<bfloat16_t>(l) + token);
        uint64_t offset = (record * DIM + row) * DIM;
        if constexpr (sizeof(T) == 2) DataCopy(tmp, state[offset], TILE);
        else DataCopy(h, state[offset], TILE);
        DataCopy(corr, c, a.n * DIM);
        DataCopy(kb, keys, a.n * DIM);
        DataCopyPad(db, gates, DataCopyExtParams{1, static_cast<uint32_t>(a.n * 2), 0, 0, 0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(decay, db, RoundMode::CAST_NONE, a.n);
        Cast(k, kb, RoundMode::CAST_NONE, a.n * DIM);
        if constexpr (sizeof(T) == 2) Cast(h, tmp, RoundMode::CAST_NONE, TILE);
        PipeBarrier<PIPE_ALL>();
        uint64_t blockSize = static_cast<uint64_t>(p.heads) * DIM * DIM;
        uint64_t inBlock = (head * DIM + row) * DIM;
        for (int32_t t = 0; t < a.n; ++t) {
            Muls(h, h, decay.GetValue(t), TILE);
            PipeBarrier<PIPE_V>();
            ReplayStep(h, corr[t * DIM + row], k[t * DIM], scratch);
            if (a.snapshot && t + 1 == a.m)
                Store(state, a.boundary * blockSize + inBlock, h, tmp);
        }
        Store(state, a.dst * blockSize + inBlock, h, tmp);
        Compact(p, a, part, conv, windows);
    }
}

__aicore__ inline void Run(const GdnCommitTiling &p, GM_ADDR conv, GM_ADDR state, GM_ADDR corr,
    GM_ADDR key, GM_ADDR decay, GM_ADDR src, GM_ADDR dst, GM_ADDR length, GM_ADDR boundary,
    GM_ADDR recovery, GM_ADDR boundaryLength)
{
    if (p.bf16) Process<bfloat16_t>(p, conv, state, corr, key, decay, src, dst, length, boundary, recovery, boundaryLength);
    else Process<float>(p, conv, state, corr, key, decay, src, dst, length, boundary, recovery, boundaryLength);
}
} // namespace GdnCommit
