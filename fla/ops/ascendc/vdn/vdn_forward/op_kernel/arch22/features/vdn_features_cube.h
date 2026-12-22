// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FEATURES_CUBE_H
#define VDN_FEATURES_CUBE_H

#include "../vdn_forward_struct.h"
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace VDN {

#if defined(__DAV_CUBE__)
namespace SpatialCube {
constexpr int Channels = 16;
constexpr int Taps = 25;
constexpr int Rows = 512;
constexpr int StepK = 32;
constexpr int PlaneBank = 256 * 1024 / sizeof(bfloat16_t);
constexpr int FilterBank = 16 * 1024 / sizeof(bfloat16_t);
constexpr int PatchBank = Rows * StepK;
constexpr int ResultBank = Rows * Channels;
static_assert(2 * PatchBank * sizeof(bfloat16_t) <= 64 * 1024);
static_assert(Taps * Channels * Channels <= FilterBank);

// A plane holds all spatial positions of a single 16-channel group.
// Load3D emits a pair of 5x5 taps per K step in the diagonal filter's
// order. Always issue a whole 16-row fractal, even for the last pixel.
__aicore__ inline void ConvolvePlane(__cbuf__ bfloat16_t *plane, __cb__ bfloat16_t *filter, __gm__ bfloat16_t *out,
                                     int tokens, int &nextPatch, int &nextResult)
{
    auto *patches = (__ca__ bfloat16_t *)get_imm(0);
    auto *results = (__cc__ float *)get_imm(0);
    for (int start = 0; start < tokens; start += Rows) {
        const int valid = tokens - start < Rows ? tokens - start : Rows;
        const int m = (valid + 15) & ~15;
        const int bank = nextResult;
        auto *acc = results + bank * ResultBank;
        wait_flag(PIPE_FIX, PIPE_M, bank);
        for (int k = 0; k < Taps * Channels; k += StepK) {
            const int n = Taps * Channels - k < StepK ? Taps * Channels - k : StepK;
            auto *patch = patches + nextPatch * PatchBank;
            wait_flag(PIPE_M, PIPE_MTE1, nextPatch);
            img2colv2_cbuf_to_ca((__ca__ half *)patch, (__cbuf__ half *)plane, n, m, k, start, 1, 1, 5, 5, 1, 1, 0, 0,
                                 0, 0, Channels);
            set_flag(PIPE_MTE1, PIPE_M, nextPatch);
            wait_flag(PIPE_MTE1, PIPE_M, nextPatch);
            mad(acc, patch, filter + k * Channels, m, n, Channels, 0, 0, 0, k == 0);
            if (m < 160) {
                pipe_barrier(PIPE_M);
            }
            set_flag(PIPE_M, PIPE_MTE1, nextPatch);
            nextPatch ^= 1;
        }
        set_flag(PIPE_M, PIPE_FIX, bank);
        wait_flag(PIPE_M, PIPE_FIX, bank);
        copy_matrix_cc_to_gm(out + start * Channels, acc, 0, Channels, valid, tokens, m, 0, F322BF16, 0, 0, 0);
        set_flag(PIPE_FIX, PIPE_M, bank);
        nextResult ^= 1;
    }
}

// Each channel partition strides through frames with the workers assigned to it.
// The last, partial group contributes only to the partitions it actually owns.
__aicore__ inline void Spatial(__gm__ bfloat16_t *input, __gm__ bfloat16_t *filter, __gm__ bfloat16_t *output,
                               int count, int heads, int height, int width)
{
    const int tokens = height * width;
    const int groups = heads * 8;
    const int id = AscendC::GetBlockIdx();
    const int cores = AscendC::GetBlockNum();
    const int partitions = cores < 4 ? cores : 4;
    const int lane = id % partitions;
    const int frameGroups = (cores + partitions - 1 - lane) / partitions;
    const int frameStart = id / partitions;
    if (frameStart >= count) {
        return;
    }
    auto *planes = (__cbuf__ bfloat16_t *)get_imm(0);
    auto *filters = (__cb__ bfloat16_t *)get_imm(0);
    // Two pixels on each side. Extra bottom padding covers unused rows
    // of the last M fractal, including a one-column feature map.
    set_padding(0);
    set_l1_3d_size(0);
    set_fmatrix(uint64_t(width) | (uint64_t(height) << 16) | (uint64_t(2) << 32) | (uint64_t(2) << 40) |
                (uint64_t(2) << 48) | (uint64_t(17) << 56));
    for (int i = 0; i < 2; ++i) {
        set_flag(PIPE_M, PIPE_MTE2, i);
        set_flag(PIPE_MTE1, PIPE_MTE2, i);
        set_flag(PIPE_M, PIPE_MTE1, i);
        set_flag(PIPE_FIX, PIPE_M, i);
    }
    int nextFilter = 0, nextPlane = 0, nextPatch = 0, nextResult = 0;
    for (int group = lane; group < groups; group += partitions) {
        auto *weights = filters + nextFilter * FilterBank;
        wait_flag(PIPE_M, PIPE_MTE2, nextFilter);
        load_gm_to_cb(weights, filter + group * Taps * Channels * Channels, 0, Taps, 1, 0, 0, inc);
        set_flag(PIPE_MTE2, PIPE_M, nextFilter);
        wait_flag(PIPE_MTE2, PIPE_M, nextFilter);
        for (int frame = frameStart; frame < count; frame += frameGroups) {
            const int64_t offset = (int64_t(frame) * groups + group) * tokens * Channels;
            auto *plane = planes + nextPlane * PlaneBank;
            wait_flag(PIPE_MTE1, PIPE_MTE2, nextPlane);
            copy_gm_to_cbuf(plane, input + offset, 0, 1, tokens, 0, 0, PAD_NONE);
            set_flag(PIPE_MTE2, PIPE_MTE1, nextPlane);
            wait_flag(PIPE_MTE2, PIPE_MTE1, nextPlane);
            ConvolvePlane(plane, weights, output + offset, tokens, nextPatch, nextResult);
            set_flag(PIPE_MTE1, PIPE_MTE2, nextPlane);
            nextPlane ^= 1;
        }
        set_flag(PIPE_M, PIPE_MTE2, nextFilter);
        nextFilter ^= 1;
    }
    for (int i = 0; i < 2; ++i) {
        wait_flag(PIPE_M, PIPE_MTE2, i);
        wait_flag(PIPE_MTE1, PIPE_MTE2, i);
        wait_flag(PIPE_M, PIPE_MTE1, i);
        wait_flag(PIPE_FIX, PIPE_M, i);
    }
    pipe_barrier(PIPE_ALL);
}
} // namespace SpatialCube
#endif

namespace MatrixOps {
using namespace AscendC;
using namespace Catlass;

#if defined(__DAV_CUBE__)
// Each job owns an output rectangle and accumulates the entire K dimension
// in FP32. Two L1 banks each stage up to four L0 steps.
// Independent release events let MTE2 start the next transfer as soon as
// MTE1 consumes a bank, without waiting for the product or the writeback.
template <typename T, bool leftT, bool rightT>
__aicore__ inline void Matrix(GM_ADDR ap, GM_ADDR bp, GM_ADDR cp, int batch, int m, int n, int k, bool ordered = false)
{
    using LA = typename std::conditional<leftT, layout::ColumnMajor, layout::RowMajor>::type;
    using LB = typename std::conditional<rightT, layout::ColumnMajor, layout::RowMajor>::type;
    using A = Gemm::GemmType<T, LA>;
    using B = Gemm::GemmType<T, LB>;
    using C = Gemm::GemmType<T, layout::RowMajor>;
    using Copy = Gemm::Tile::TileCopy<Arch::AtlasA2, A, B, C>;
    using AM = typename Copy::CopyL1ToL0A::LayoutSrc;
    using BM = typename Copy::CopyL1ToL0B::LayoutSrc;
    using AL = typename Copy::CopyL1ToL0A::LayoutDst;
    using BL = typename Copy::CopyL1ToL0B::LayoutDst;
    constexpr int side = 128, kStep = 256 / sizeof(T), kPanel = 4 * kStep;
    constexpr int l1Size = side * kPanel, l0Size = side * kStep;
    static_assert(4 * l1Size * sizeof(T) <= Arch::AtlasA2::L1_SIZE);
    static_assert(2 * l0Size * sizeof(T) <= Arch::AtlasA2::L0A_SIZE);
    static_assert(2 * l0Size * sizeof(T) <= Arch::AtlasA2::L0B_SIZE);
    static_assert(2 * side * side * sizeof(float) <= Arch::AtlasA2::L0C_SIZE);

    Arch::Resource<Arch::AtlasA2> resource;
    auto a = resource.l1Buf.template GetBufferByByte<T>(0);
    auto b = resource.l1Buf.template GetBufferByByte<T>(2 * l1Size * sizeof(T));
    auto a0 = resource.l0ABuf.template GetBufferByByte<T>(0);
    auto b0 = resource.l0BBuf.template GetBufferByByte<T>(0);
    auto c0 = resource.l0CBuf.template GetBufferByByte<float>(0);
    typename Copy::CopyGmToL1A inA;
    typename Copy::CopyGmToL1B inB;
    typename Copy::CopyL1ToL0A loadA;
    typename Copy::CopyL1ToL0B loadB;
    typename Copy::CopyL0CToGm save;
    Gemm::Tile::TileMmad<Arch::AtlasA2, A, B, void> mm;
    AscendC::GlobalTensor<T> aG, bG, cG;
    aG.SetGlobalBuffer((__gm__ T *)ap);
    bG.SetGlobalBuffer((__gm__ T *)bp);
    cG.SetGlobalBuffer((__gm__ T *)cp);
    SetHF32Mode(false);
    // Use whole Gram matrices when the batch fills the grid. Smaller
    // batches share a matrix across cores by splitting the output only.
    const int workers = GetBlockNum();
    // Split along N when a full and a half-width operand no longer
    // fit together in L1. FP32 can also divide M for more parallelism.
    const bool project = rightT && k > side;
    const bool stripe = leftT && sizeof(T) == 2 && 2 * batch < workers &&
                        int64_t(side + side / 2) * k * sizeof(T) > Arch::AtlasA2::L1_SIZE;
    const bool narrow = leftT && 4 * batch < workers && (sizeof(T) == 2 ? stripe : k > 2 * kPanel);
    const bool thirds = 3 * batch <= workers && 4 * batch > workers;
    int tileM = rightT ? (project ? 16 : 32) : (stripe || batch >= workers ? side : 64);
    int tileN = rightT ? (project ? 48 : 64) : tileM;
    int step = project ? side : (narrow || stripe ? kStep : kPanel);
    if (narrow) {
        tileN = sizeof(T) == 2 || 16 * batch <= workers ? 16 : 32;
        // If the final L0 step is a half tile, use equal-depth panels.
        // Doubling M and halving N keeps the same job count.
        constexpr int block = 32 / sizeof(T);
        const int alignedK = ((k + block - 1) / block) * block;
        if (tileN == 32 && alignedK % kStep == kStep / 2) {
            tileM = side;
            tileN = 16;
            step = kStep / 2;
        }
    } else if (stripe) {
        tileN = thirds ? 48 : 32;
    }
    const int chunks = (k - 1) / step + 1;
    const int mt = (m + tileM - 1) / tileM, nt = (n + tileN - 1) / tileN;
    const int jobs = batch * mt * nt;
    if (GetBlockIdx() >= jobs) {
        return;
    }
    for (int i = 0; i < 2; ++i) {
        SetFlag<HardEvent::MTE1_MTE2>(i);
        SetFlag<HardEvent::M_MTE1>(i);
        SetFlag<HardEvent::FIX_M>(i);
    }
    int panel = 0, slot = 0, bank = 0;
    for (int job = GetBlockIdx(); job < jobs; job += workers) {
        const int j = job / (mt * nt), r = (job / nt % mt) * tileM, col = (job % nt) * tileN;
        const uint32_t rows = m - r < tileM ? m - r : tileM;
        const uint32_t cols = n - col < tileN ? n - col : tileN;
        auto acc = c0[bank * side * side];
        // Neighboring rows or columns traverse K in opposite directions.
        // Pair origins are evenly spaced to avoid synchronized weight reads.
        const int groups = project ? mt : (stripe || narrow ? nt : 1);
        const int group = project ? r / tileM : col / tileN;
        const int pairs = groups < 2 ? 1 : groups / 2;
        const bool rotate = !ordered && groups >= 4 && groups <= workers && pairs <= chunks;
        const bool reverse = rotate && (group & 1);
        const int origin = rotate ? chunks / pairs * ((group / 2) % pairs) : 0;
        for (int i = 0; i < chunks; ++i) {
            const int index = origin + (reverse ? chunks - 1 - i : i);
            const int off = (index < chunks ? index : index - chunks) * step;
            const uint32_t count = k - off < step ? k - off : step;
            auto la = AM::template MakeLayout<T>(rows, count);
            auto lb = BM::template MakeLayout<T>(count, cols);
            auto aoff = int64_t(j) * m * k + (leftT ? int64_t(off) * m + r : int64_t(r) * k + off);
            auto boff = int64_t(j) * n * k + (rightT ? int64_t(col) * k + off : int64_t(off) * n + col);
            auto a1 = a[panel * l1Size], b1 = b[panel * l1Size];
            WaitFlag<HardEvent::MTE1_MTE2>(panel);
            inA(a1, aG[aoff], la, LA{rows, count, leftT ? m : k});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            inB(b1, bG[boff], lb, LB{count, cols, rightT ? k : n});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            for (uint32_t p = 0; p < count; p += kStep) {
                const uint32_t depth = count - p < kStep ? count - p : kStep;
                auto left = a0[slot * l0Size], right = b0[slot * l0Size];
                WaitFlag<HardEvent::M_MTE1>(slot);
                loadA(left, a1[la.GetOffset(MatrixCoord{0, p})], AL::template MakeLayout<T>(rows, depth), la);
                if (p == 0) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }
                loadB(right, b1[lb.GetOffset(MatrixCoord{p, 0})], BL::template MakeLayout<T>(depth, cols), lb);
                if (p + kStep >= count) {
                    SetFlag<HardEvent::MTE1_MTE2>(panel);
                }
                SetFlag<HardEvent::MTE1_M>(slot);
                const bool first = i == 0 && p == 0;
                if (first) {
                    WaitFlag<HardEvent::FIX_M>(bank);
                }
                WaitFlag<HardEvent::MTE1_M>(slot);
                // Use a full GEMM fractal for the A2 single-row tail.
                mm(acc, left, right, rows == 1 ? 16 : rows, cols, depth, first, 0);
                SetFlag<HardEvent::M_MTE1>(slot);
                slot ^= 1;
            }
            panel ^= 1;
        }
        auto lc = layout::zN::MakeLayoutInL0C(MakeCoord(rows, cols));
        SetFlag<HardEvent::M_FIX>(bank);
        WaitFlag<HardEvent::M_FIX>(bank);
        save(cG[(int64_t(j) * m + r) * n + col], acc, layout::RowMajor{rows, cols, n}, lc);
        SetFlag<HardEvent::FIX_M>(bank);
        bank ^= 1;
    }
    for (int i = 0; i < 2; ++i) {
        WaitFlag<HardEvent::MTE1_MTE2>(i);
        WaitFlag<HardEvent::M_MTE1>(i);
        WaitFlag<HardEvent::FIX_M>(i);
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Gram(GM_ADDR left, GM_ADDR right, GM_ADDR result, int batch, int tokens, bool ordered = false)
{
    Matrix<T, true, false>(left, right, result, batch, 128, 128, tokens, ordered);
}
#endif
} // namespace MatrixOps

namespace Features {
#if defined(__DAV_CUBE__)
__aicore__ inline void Spatial(ForwardContext ctx, GM_ADDR packed, GM_ADDR filter, int height, int width, int first,
                               int count)
{
    const int64_t bytes = int64_t(first) * ctx.heads * ctx.tokens * D * sizeof(bfloat16_t);
    SpatialCube::Spatial((__gm__ bfloat16_t *)(packed + bytes), (__gm__ bfloat16_t *)filter,
                         (__gm__ bfloat16_t *)(ctx.buffers[ConvOut] + bytes), count, ctx.heads, height, width);
}

__aicore__ inline void GramAProduct(ForwardContext ctx)
{
    MatrixOps::Gram<float>(ctx.buffers[WK32], ctx.buffers[K32], ctx.buffers[GramA], ctx.frames * ctx.heads, ctx.tokens);
}

__aicore__ inline void GramBProduct(ForwardContext ctx)
{
    MatrixOps::Gram<bfloat16_t>(ctx.buffers[Value], ctx.buffers[Key], ctx.buffers[B16], ctx.frames * ctx.heads,
                                ctx.tokens);
}
#endif
} // namespace Features

} // namespace VDN

#endif // VDN_FEATURES_CUBE_H
