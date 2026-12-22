// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FORWARD_SCAN_H
#define VDN_FORWARD_SCAN_H

#if defined(__DAV_C220_CUBE__)
#define MEMORY_BASE
#include <pto/pto-inst.hpp>
#undef MEMORY_BASE
#endif
#include "vdn_forward_newton.h"

namespace VDN {

struct ScanTiling {
    int32_t frames;
    int32_t heads;
};

#if defined(__DAV_C220_CUBE__)
namespace ScanOps {
template <uint32_t HeadDim>
__aicore__ inline void Scan(__gm__ float *transition, __gm__ float *prefix, __gm__ float *suffix,
                            const ScanTiling &tiling)
{
    using namespace pto;
    using Matrix = pto::GlobalTensor<float, pto::Shape<1, 1, 1, HeadDim, HeadDim>,
                                     pto::Stride<HeadDim * HeadDim, HeadDim * HeadDim, HeadDim * HeadDim, HeadDim, 1>,
                                     pto::Layout::ND>;
    using L1Matrix =
        pto::Tile<TileType::Mat, float, HeadDim, HeadDim, BLayout::ColMajor, HeadDim, HeadDim, SLayout::RowMajor>;
    AscendC::SetHF32Mode(false);
    L1Matrix state, matrix;
    TileLeft<float, HeadDim, HeadDim> lhs;
    TileRight<float, HeadDim, HeadDim> rhs;
    TileAcc<float, HeadDim, HeadDim> product;
    TASSIGN(state, 0);
    TASSIGN(matrix, HeadDim * HeadDim * sizeof(float));
    TASSIGN(lhs, 0);
    TASSIGN(rhs, 0);
    TASSIGN(product, 0);

    const int64_t stride = int64_t(tiling.heads) * HeadDim * HeadDim;
    // A bank slice has one writer. Its original contents are the injection
    // for this frame, so FIXPIPE can accumulate without another GM round-trip.
    for (int32_t job = AscendC::GetBlockIdx(); job < 2 * tiling.heads; job += AscendC::GetBlockNum()) {
        const bool reverse = job >= tiling.heads;
        const int64_t offset = int64_t(job % tiling.heads) * HeadDim * HeadDim;
        auto *bank = reverse ? suffix : prefix;
        for (int32_t i = 0; i < tiling.frames; ++i) {
            const int32_t frame = reverse ? tiling.frames - 1 - i : i;
            Matrix src(bank + (frame + int32_t(reverse)) * stride + offset);
            Matrix mat(transition + frame * stride + offset);
            Matrix dst(bank + (frame + 1 - int32_t(reverse)) * stride + offset);
            TLOAD(matrix, mat);
            TLOAD(state, src);
            pipe_barrier(PIPE_ALL);
            TMOV(lhs, state);
            TMOV(rhs, matrix);
            pipe_barrier(PIPE_ALL);
            TMATMUL(product, lhs, rhs);
            pipe_barrier(PIPE_ALL);
            AscendC::SetAtomicAdd<float>();
            TSTORE(dst, product);
            pipe_barrier(PIPE_ALL);
            AscendC::SetAtomicNone();
            pipe_barrier(PIPE_ALL);
        }
    }
}
} // namespace ScanOps
#endif

namespace ScanOps {
using namespace AscendC;

__aicore__ inline void FactorTile(ForwardContext ctx)
{
    auto transition = ctx.buffers[Trans], prefix = ctx.buffers[Prefix], suffix = ctx.buffers[Suffix];
    auto alpha = ctx.buffers[Alpha];
    auto systemMatrix = ctx.buffers[SystemMatrix], x = ctx.buffers[First], bgram = ctx.buffers[B32];
    auto inv = ctx.buffers[Inv], eye2 = ctx.buffers[TwoEye], workspace = ctx.buffers[Work];
    const int frames = ctx.frames, heads = ctx.heads;
    constexpr int E = 128 * 128;
    Newton::Params np{systemMatrix,
                      x,
                      eye2,
                      workspace,
                      inv,
                      static_cast<uint32_t>(frames * heads),
                      static_cast<uint32_t>(ctx.newtonSteps)};
    Newton::RunFour(np);
    if (ctx.tokens > 1024) {
        SyncAll<false>();
        MatrixOps::Refine(systemMatrix, inv, workspace, nullptr, frames * heads);
    }
#if defined(__DAV_CUBE__)
    {
        using namespace Newton;
        Catlass::Arch::Resource<Catlass::Arch::AtlasA2> resource;
        ResidentGemmK32Pipeline mm(resource);
        auto aa = resource.l1Buf.template GetBufferByByte<float>(0);
        auto bb = resource.l1Buf.template GetBufferByByte<float>(MATRIX_BYTES);
        AscendC::GlobalTensor<float> A, B, forward, reverse;
        A.SetGlobalBuffer((__gm__ float *)bgram);
        B.SetGlobalBuffer((__gm__ float *)inv);
        forward.SetGlobalBuffer((__gm__ float *)prefix + int64_t(heads) * E);
        reverse.SetGlobalBuffer((__gm__ float *)suffix);
        const int owner = GetBlockIdx(), workers = GetBlockNum(), total = frames * heads;
        const int64_t first = int64_t(owner) * E;
        if (owner < total) {
            mm.PrefetchPair(aa, bb, A[first], B[first]);
        }
        int bank = 0;
        for (int j = owner; j < total; j += workers) {
            const int64_t off = int64_t(j) * E;
            mm.WaitPair();
            if (j + workers < total) {
                const int64_t next = int64_t(j + workers) * E;
                mm.PrefetchPair(aa[(1 - bank) * 2 * E], bb[(1 - bank) * 2 * E], A[next], B[next]);
            }
            mm.Multiply(aa[bank * 2 * E], bb[bank * 2 * E], forward[off]);
            mm.StoreAgain(reverse[off]);
            bank = 1 - bank;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif

#if defined(__DAV_VEC__)
    {
        AscendC::GlobalTensor<float> A, M, T;
        A.SetGlobalBuffer((__gm__ float *)alpha);
        M.SetGlobalBuffer((__gm__ float *)inv);
        T.SetGlobalBuffer((__gm__ float *)transition);
        AscendC::LocalTensor<float> ub(AscendC::TPosition::VECCALC, 0, 2 * E + 128);
        auto sc = ub[2 * E];
        // RunFour signals group completion after the owner stores its inverses.
        // Its two vector workers alternate matrices belonging to that same owner.
        const int cores = GetBlockNum();
        const int subblocks = GetSubBlockNum();
        const int owner = GetBlockIdx() / subblocks;
        const int first = owner + GetSubBlockIdx() * cores;
        for (int j = first; j < frames * heads; j += cores * subblocks) {
            int64_t off = int64_t(j) * E;
            DataCopy(ub, M[off], E);
            DataCopy(sc, A[j * 128], 128);
            PipeBarrier<PIPE_ALL>();
            for (int c = 0; c < 16; ++c) {
                Brcb(ub[E + c * 8], sc, 16, {16, 128});
            }
            PipeBarrier<PIPE_V>();
            Mul(ub, ub, ub[E], E);
            PipeBarrier<PIPE_ALL>();
            DataCopy(T[off], ub, E);
            PipeBarrier<PIPE_ALL>();
        }
    }
#endif
    SyncAll<false>();
}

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
} // namespace Readout

} // namespace VDN

#endif // VDN_FORWARD_SCAN_H
