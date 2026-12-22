// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_SCAN_VECTOR_H
#define VDN_SCAN_VECTOR_H

#include "../vdn_forward_struct.h"

namespace VDN {

namespace ScanOps {
using namespace AscendC;

#if defined(__DAV_VEC__)
__aicore__ inline void LogPrefix(ForwardContext ctx)
{
    int frames = ctx.frames, heads = ctx.heads;
    auto alpha = ctx.buffers[Alpha], intermediates = ctx.buffers[LogsTmp], logs = ctx.buffers[Logs];
    {
        constexpr uint32_t D = 128;
        constexpr uint32_t vectorTile = 1024;
        const unsigned worker = GetBlockIdx(), workers = GetBlockNum() * GetSubBlockNum();
        const int64_t n = int64_t(frames) * heads * D;
        AscendC::GlobalTensor<float> input, clip, logv, prefixSum, bank;
        input.SetGlobalBuffer((__gm__ float *)alpha);
        clip.SetGlobalBuffer((__gm__ float *)intermediates);
        logv.SetGlobalBuffer((__gm__ float *)intermediates + n);
        prefixSum.SetGlobalBuffer((__gm__ float *)intermediates + 2 * n);
        bank.SetGlobalBuffer((__gm__ float *)logs);
        AscendC::LocalTensor<float> local(AscendC::TPosition::VECCALC, 0, vectorTile * 3);
        for (int pass = 0; pass < 2; ++pass) {
            auto src = pass ? clip : input;
            auto dst = pass ? logv : clip;
            for (int64_t off = int64_t(worker) * vectorTile; off < n; off += workers * vectorTile) {
                const uint32_t len = n - off < vectorTile ? n - off : vectorTile;
                DataCopy(local, src[off], len);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (pass) {
                    Ln(local[vectorTile], local, len);
                } else {
                    Maxs(local[vectorTile], local, 1.e-12f, len);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(dst[off], local[vectorTile], len);
                PipeBarrier<PIPE_ALL>();
            }
            SyncAll<true>();
        }
        // Each lane retains the same group partition and FP32 addition order as the device cumsum.
        constexpr uint32_t lanes = 32;
        for (unsigned j = worker; j < heads * (D / lanes); j += workers) {
            unsigned channel = j * lanes;
            auto sum = local, partial = local[lanes];
            auto rows = local[4 * lanes];
            // A reduced core quota may leave too many frames per worker.
            // Bound each group by the space remaining after the scratch rows.
            constexpr unsigned maxRows = (vectorTile * 3 - 4 * lanes) / lanes;
            const unsigned minGroups = (frames + maxRows - 1) / maxRows;
            const unsigned target = workers < minGroups ? minGroups : workers;
            const unsigned groups = frames < target ? frames : target;
            Duplicate(sum, 0.f, lanes);
            for (int ctx = 0; ctx < groups; ++ctx) {
                int size = frames / groups + (ctx < frames % groups);
                int first = ctx * (frames / groups) + (ctx < frames % groups ? ctx : frames % groups);
                DataCopyParams load{(uint16_t)size, (uint16_t)(lanes / 8), (uint16_t)((heads * D - lanes) / 8), 0};
                DataCopy(rows, logv[int64_t(first) * heads * D + channel], load);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Duplicate(partial, 0.f, lanes);
                PipeBarrier<PIPE_V>();
                for (int pos = 0; pos < size; ++pos) {
                    Add(partial, partial, rows[pos * lanes], lanes);
                    PipeBarrier<PIPE_V>();
                    Add(rows[pos * lanes], sum, partial, lanes);
                    PipeBarrier<PIPE_V>();
                }
                Add(sum, sum, partial, lanes);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyParams save{(uint16_t)size, (uint16_t)(lanes / 8), 0, (uint16_t)((heads * D - lanes) / 8)};
                DataCopy(prefixSum[int64_t(first) * heads * D + channel], rows, save);
                PipeBarrier<PIPE_ALL>();
            }
        }
        SyncAll<true>();
        for (int64_t off = int64_t(worker) * vectorTile; off < n + heads * D; off += workers * vectorTile) {
            const uint32_t len = (n + heads * D - off) < vectorTile ? (n + heads * D - off) : vectorTile;
            const uint32_t zeros = off >= heads * D ? 0 : ((heads * D - off) < len ? (heads * D - off) : len);
            if (zeros) {
                Duplicate(local, 0.f, zeros);
                PipeBarrier<PIPE_ALL>();
            }
            if (len > zeros) {
                DataCopy(local[zeros], prefixSum[off + zeros - heads * D], len - zeros);
                PipeBarrier<PIPE_ALL>();
            }
            DataCopy(bank[off], local, len);
            PipeBarrier<PIPE_ALL>();
        }
        SyncAll<true>();
    }
}
#endif
} // namespace ScanOps

namespace Readout {
using namespace AscendC;

__aicore__ inline void Gather(GM_ADDR prefix, GM_ADDR suffix, GM_ADDR bounds, GM_ADDR logs, GM_ADDR out,
                              const Panel &tile)
{
    constexpr int32_t elements = TILE_ROWS * HEAD_DIM;
    constexpr int32_t fp32Lanes = 64;
    TPipe pipe;
    TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, (2 * elements + 4 * HEAD_DIM) * sizeof(float) + elements * sizeof(bfloat16_t));
    auto prefixTile = buf.Get<float>();
    auto suffixTile = prefixTile[elements];
    auto leftBoundary = prefixTile[2 * elements];
    auto rightBoundary = leftBoundary[HEAD_DIM];
    auto leftWeight = rightBoundary[HEAD_DIM];
    auto rightWeight = leftWeight[HEAD_DIM];
    auto converted = rightWeight[HEAD_DIM].template ReinterpretCast<bfloat16_t>();

    AscendC::GlobalTensor<float> prefixBank, suffixBank, logBank;
    AscendC::GlobalTensor<bfloat16_t> output;
    AscendC::GlobalTensor<int64_t> indices;
    prefixBank.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(prefix));
    suffixBank.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(suffix));
    logBank.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(logs));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(bounds));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));

    const int64_t frameStride = tile.heads * HEAD_DIM * HEAD_DIM;
    const int64_t jobs = tile.count * tile.heads;
    BinaryRepeatParams broadcast{1, 1, 1, 16, 16, 0};
    for (int64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum() * GetSubBlockNum()) {
        const int64_t frame = tile.start + job / tile.heads;
        const int64_t head = job % tile.heads;
        const int64_t lo = indices.GetValue(2 * frame);
        const int64_t hi = indices.GetValue(2 * frame + 1);
        // Direct device calls can supply unchecked indices. Limit reads to the two state banks.
        const int64_t before = lo < 0 ? 0 : (lo > frame ? frame : lo);
        const int64_t after = (hi < frame ? frame : (hi >= tile.frames ? tile.frames - 1 : hi)) + 1;
        DataCopy(leftBoundary, logBank[(before * tile.heads + head) * HEAD_DIM], HEAD_DIM);
        DataCopy(rightBoundary, logBank[(after * tile.heads + head) * HEAD_DIM], HEAD_DIM);
        DataCopy(leftWeight, logBank[((frame + 1) * tile.heads + head) * HEAD_DIM], HEAD_DIM);
        DataCopy(rightWeight, logBank[(frame * tile.heads + head) * HEAD_DIM], HEAD_DIM);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Sub(leftWeight, leftWeight, leftBoundary, HEAD_DIM);
        Sub(rightWeight, rightBoundary, rightWeight, HEAD_DIM);
        PipeBarrier<PIPE_V>();
        Exp(leftWeight, leftWeight, HEAD_DIM);
        Exp(rightWeight, rightWeight, HEAD_DIM);
        PipeBarrier<PIPE_V>();
        for (int32_t row = 0; row < HEAD_DIM; row += TILE_ROWS) {
            const int64_t offset = head * HEAD_DIM * HEAD_DIM + row * HEAD_DIM;
            DataCopy(prefixTile, prefixBank[before * frameStride + offset], elements);
            DataCopy(suffixTile, suffixBank[after * frameStride + offset], elements);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            for (int32_t lane = 0; lane < HEAD_DIM; lane += fp32Lanes) {
                Mul(prefixTile[lane], prefixTile[lane], leftWeight[lane], fp32Lanes, TILE_ROWS, broadcast);
                Mul(suffixTile[lane], suffixTile[lane], rightWeight[lane], fp32Lanes, TILE_ROWS, broadcast);
            }
            PipeBarrier<PIPE_V>();
            Add(prefixTile, prefixTile, suffixTile, elements);
            PipeBarrier<PIPE_V>();
            Cast(converted, prefixTile, AscendC::RoundMode::CAST_RINT, elements);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            const int64_t outOffset = job * HEAD_DIM * HEAD_DIM + row * HEAD_DIM;
            DataCopy(output[outOffset], converted, elements);
            // Both DMA buffers and the cast scratch are reused by the next row tile.
            PipeBarrier<PIPE_ALL>();
        }
    }
}
} // namespace Readout

} // namespace VDN

#endif // VDN_SCAN_VECTOR_H
