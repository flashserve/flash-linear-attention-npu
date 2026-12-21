// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_NPU_VDN_FORWARD_SCAN_H
#define FLA_NPU_VDN_FORWARD_SCAN_H

#include "kernel_operator.h"
#include <cstdint>

struct VdnScanTilingData {
    int32_t frames;
    int32_t heads;
};

#if defined(__DAV_C220_CUBE__)
#define MEMORY_BASE
#include <pto/pto-inst.hpp>
#undef MEMORY_BASE

namespace Vdn {
template <uint32_t HeadDim>
__aicore__ inline void Scan(__gm__ float *transition, __gm__ float *prefix, __gm__ float *suffix,
                            const VdnScanTilingData &tiling)
{
    using namespace pto;
    using Matrix = pto::GlobalTensor<float, pto::Shape<1, 1, 1, HeadDim, HeadDim>,
                                     pto::Stride<HeadDim * HeadDim, HeadDim * HeadDim, HeadDim * HeadDim, HeadDim, 1>,
                                     pto::Layout::ND>;
    using L1Matrix =
        Tile<TileType::Mat, float, HeadDim, HeadDim, BLayout::ColMajor, HeadDim, HeadDim, SLayout::RowMajor>;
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
} // namespace Vdn
#endif

#include "vdn_forward_features.h"

namespace Vdn {
using namespace AscendC;

__aicore__ inline void FactorTile(Addresses g)
{
    auto transition = g.p[Trans], prefix = g.p[Prefix], suffix = g.p[Suffix];
    auto alpha = g.p[Alpha];
    auto systemMatrix = g.p[SystemMatrix], x = g.p[First], bgram = g.p[B32];
    auto inv = g.p[Inv], eye2 = g.p[TwoEye], workspace = g.p[Work];
    const int frames = g.f, heads = g.h;
    constexpr int E = 128 * 128;
    VdnNewton::Params np{
        systemMatrix, x, eye2, workspace, inv, static_cast<uint32_t>(frames * heads), static_cast<uint32_t>(g.steps)};
    VdnNewton::RunFour(np);
    if (g.tokens > 1024) {
        SyncAll<false>();
        VdnMath::Refine(systemMatrix, inv, workspace, nullptr, frames * heads);
    }
#if defined(__DAV_CUBE__)
    {
        using namespace VdnNewton;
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
        if (owner < total)
            mm.PrefetchPair(aa, bb, A[first], B[first]);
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
            for (int c = 0; c < 16; ++c)
                Brcb(ub[E + c * 8], sc, 16, {16, 128});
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
__aicore__ inline void LogPrefix(Addresses g)
{
    int frames = g.f, heads = g.h;
    auto alpha = g.p[Alpha], intermediates = g.p[LogsTmp], logs = g.p[Logs];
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
                if (pass)
                    Ln(local[vectorTile], local, len);
                else
                    Maxs(local[vectorTile], local, 1.e-12f, len);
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
            for (int g = 0; g < groups; ++g) {
                int size = frames / groups + (g < frames % groups);
                int first = g * (frames / groups) + (g < frames % groups ? g : frames % groups);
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

} // namespace Vdn
#endif // FLA_NPU_VDN_FORWARD_SCAN_H
