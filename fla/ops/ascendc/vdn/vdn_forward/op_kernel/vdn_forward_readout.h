// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_NPU_VDN_FORWARD_READOUT_H
#define FLA_NPU_VDN_FORWARD_READOUT_H

#include "kernel_operator.h"
#include <cstdint>
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace VdnReadout {

constexpr int32_t HEAD_DIM = 128;
constexpr int32_t TILE_ROWS = 64;
struct Panel {
    int64_t frames;
    int64_t heads;
    int64_t start;
    int64_t count;
};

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

using namespace Catlass;
CATLASS_DEVICE void Project(GM_ADDR q, GM_ADDR state, GM_ADDR out, int matrices, int tokens)
{
    constexpr uint32_t D = 128;
    using A = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using B = Gemm::GemmType<bfloat16_t, layout::ColumnMajor>;
    using C = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Copy = Gemm::Tile::TileCopy<Arch::AtlasA2, A, B, C>;
    using Am = typename Copy::CopyL1ToL0A::LayoutSrc;
    using Bm = typename Copy::CopyL1ToL0B::LayoutSrc;
    using Al = typename Copy::CopyL1ToL0A::LayoutDst;
    using Bl = typename Copy::CopyL1ToL0B::LayoutDst;
    Arch::Resource<Arch::AtlasA2> resource;
    auto a = resource.l1Buf.template GetBufferByByte<bfloat16_t>(0);
    auto b = resource.l1Buf.template GetBufferByByte<bfloat16_t>(D * D * sizeof(bfloat16_t));
    auto left = resource.l0ABuf.template GetBufferByByte<bfloat16_t>(0);
    auto right = resource.l0BBuf.template GetBufferByByte<bfloat16_t>(0);
    auto acc = resource.l0CBuf.template GetBufferByByte<float>(0);
    typename Copy::CopyGmToL1A inA;
    typename Copy::CopyGmToL1B inB;
    typename Copy::CopyL1ToL0A loadA;
    typename Copy::CopyL1ToL0B loadB;
    typename Copy::CopyL0CToGm save;
    Gemm::Tile::TileMmad<Arch::AtlasA2, A, B, void> mm;
    AscendC::GlobalTensor<bfloat16_t> Q, S, Y;
    Q.SetGlobalBuffer((__gm__ bfloat16_t *)q);
    S.SetGlobalBuffer((__gm__ bfloat16_t *)state);
    Y.SetGlobalBuffer((__gm__ bfloat16_t *)out);
    AscendC::SetHF32Mode(false);
    const auto lb = Bm::template MakeLayout<bfloat16_t>(D, D);
    for (int job = AscendC::GetBlockIdx(); job < matrices; job += AscendC::GetBlockNum()) {
        inB(b, S[int64_t(job) * D * D], lb, layout::ColumnMajor{D, D});
        AscendC::PipeBarrier<PIPE_ALL>();
        loadB(right, b, Bl::template MakeLayout<bfloat16_t>(D, D), lb);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int start = 0; start < tokens; start += D) {
            const uint32_t m = tokens - start < D ? tokens - start : D;
            const auto la = Am::template MakeLayout<bfloat16_t>(m, D);
            const auto lc = layout::zN::MakeLayoutInL0C(MakeCoord(m, D));
            const auto offset = (int64_t(job) * tokens + start) * D;
            inA(a, Q[offset], la, layout::RowMajor{m, D});
            AscendC::PipeBarrier<PIPE_ALL>();
            loadA(left, a, Al::template MakeLayout<bfloat16_t>(m, D), la);
            AscendC::PipeBarrier<PIPE_ALL>();
            // A2 selects GEMV for m=1; the L0A input has normal fractal layout.
            mm(acc, left, right, m == 1 ? 16 : m, D, D, true, 0);
            AscendC::PipeBarrier<PIPE_ALL>();
            save(Y[offset], acc, layout::RowMajor{m, D}, lc);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}
} // namespace VdnReadout

#endif // FLA_NPU_VDN_FORWARD_READOUT_H
