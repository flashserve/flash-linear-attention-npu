// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FORWARD_NEWTON_H
#define VDN_FORWARD_NEWTON_H

#include "vdn_forward_workspace.h"
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace VDN {

namespace Newton {
using namespace Catlass;
constexpr uint32_t D = 128;
constexpr uint32_t ELEMENTS = D * D;
constexpr uint32_t MATRIX_BYTES = ELEMENTS * sizeof(float);
constexpr uint32_t TILE_ROWS = 64;
constexpr uint32_t TILE_ELEMENTS = TILE_ROWS * D;
using MatrixType = Gemm::GemmType<float, layout::RowMajor>;
using Copies = Gemm::Tile::TileCopy<Arch::AtlasA2, MatrixType, MatrixType, MatrixType>;
using L1Layout = typename Copies::CopyL1ToL0A::LayoutSrc;
using L0ALayout = typename Copies::CopyL1ToL0A::LayoutDst;
using L0BLayout = typename Copies::CopyL1ToL0B::LayoutDst;
static_assert(std::is_same_v<L1Layout, typename Copies::CopyL1ToL0B::LayoutSrc>,
              "Resident X needs identical L1 source layout for both operand positions");

class ResidentGemmK32Pipeline {
private:
    static constexpr uint32_t K_TILE = 32;
    static constexpr uint32_t BANK_BYTES = D * K_TILE * sizeof(float);

public:
    CATLASS_DEVICE explicit ResidentGemmK32Pipeline(Arch::Resource<Arch::AtlasA2> &resource)
        : l0a_(resource.l0ABuf.template GetBufferByByte<float>(0)),
          l0b_(resource.l0BBuf.template GetBufferByByte<float>(0)),
          l0c_(resource.l0CBuf.template GetBufferByByte<float>(0))
    {
        static_assert(4 * BANK_BYTES <= Arch::AtlasA2::L0A_SIZE);
        static_assert(4 * BANK_BYTES <= Arch::AtlasA2::L0B_SIZE);
        static_assert(2 * MATRIX_BYTES <= Arch::AtlasA2::L0C_SIZE);
        AscendC::SetHF32Mode(false);
    }

    CATLASS_DEVICE void Prefetch(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src)
    {
        // Previous L1 readers are drained before any bank is overwritten.
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        copyGm_(dst, src, L1Layout::template MakeLayout<float>(D, D), layout::RowMajor{D, D});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
    }

    CATLASS_DEVICE void WaitPrefetch()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
    }

    CATLASS_DEVICE void Load(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src)
    {
        Prefetch(dst, src);
        WaitPrefetch();
    }

    CATLASS_DEVICE void Multiply(AscendC::LocalTensor<float> a, AscendC::LocalTensor<float> b,
                                 AscendC::GlobalTensor<float> output)
    {
        const auto l1Layout = L1Layout::template MakeLayout<float>(D, D);
        const auto aLayout = L0ALayout::template MakeLayout<float>(D, K_TILE);
        const auto bLayout = L0BLayout::template MakeLayout<float>(K_TILE, D);
        const auto cLayout = layout::zN::MakeLayoutInL0C(MakeCoord(D, D));
        // Publish the previous accumulator after all optional duplicate stores.
        if (issued_ != 0) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>((issued_ - 1) & 1);
        }
        const int accBank = issued_ & 1;
        auto accumulator = l0c_[accBank * ELEMENTS];
// Four independent K panels. Only wait when reusing the same L0 slot.
// Keep the FP32 MMAD chain in increasing K order in one accumulator.
#pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            const uint32_t k = slot * K_TILE;
            auto panelA = l0a_[slot * D * K_TILE];
            auto panelB = l0b_[slot * D * K_TILE];
            if (issued_ != 0) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
            }
            copyA_(panelA, a[l1Layout.GetOffset(MatrixCoord{0, k})], aLayout, l1Layout);
            copyB_(panelB, b[l1Layout.GetOffset(MatrixCoord{k, 0})], bLayout, l1Layout);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(slot);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(slot);
            if (slot == 0 && issued_ >= 2) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(accBank);
            }
            mad_(accumulator, panelA, panelB, D, D, K_TILE, slot == 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID4);
        copyOut_(output, accumulator, layout::RowMajor{D, D}, cLayout);
        ++issued_;
    }

    CATLASS_DEVICE ~ResidentGemmK32Pipeline()
    {
        if (issued_ == 0) {
            return;
        }
#pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
        }
        if (issued_ >= 2) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>((issued_ - 2) & 1);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE void PrefetchPair(AscendC::LocalTensor<float> a, AscendC::LocalTensor<float> b,
                                     AscendC::GlobalTensor<float> srcA, AscendC::GlobalTensor<float> srcB)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        const auto layoutL1 = L1Layout::template MakeLayout<float>(D, D);
        copyGm_(a, srcA, layoutL1, layout::RowMajor{D, D});
        copyGm_(b, srcB, layoutL1, layout::RowMajor{D, D});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
    }

    CATLASS_DEVICE void WaitPair()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
    }

    // The injection is the initial value for both directional scans.
    CATLASS_DEVICE void StoreAgain(AscendC::GlobalTensor<float> output)
    {
        copyOut_(output, l0c_[((issued_ - 1) & 1) * ELEMENTS], layout::RowMajor{D, D},
                 layout::zN::MakeLayoutInL0C(MakeCoord(D, D)));
    }

    // FIX has written this matrix and its previous L1 readers have retired.
    CATLASS_DEVICE void ReloadState(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src, int lane)
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(lane);
        copyGm_(dst, src, L1Layout::template MakeLayout<float>(D, D), layout::RowMajor{D, D});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(lane);
    }

    CATLASS_DEVICE void DrainStore()
    {
        // FIX -> MTE2 covers Xnext GM feedback, including the GM load itself.
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID4);
    }

private:
    AscendC::LocalTensor<float> l0a_, l0b_, l0c_;
    uint32_t issued_ = 0;
    typename Copies::CopyGmToL1A copyGm_;
    typename Copies::CopyL1ToL0A copyA_;
    typename Copies::CopyL1ToL0B copyB_;
    typename Copies::CopyL0CToGm copyOut_;
    Gemm::Tile::TileMmad<Arch::AtlasA2, MatrixType, MatrixType, void> mad_;
};

class VectorPhases {
public:
    CATLASS_DEVICE explicit VectorPhases(Arch::Resource<Arch::AtlasA2> &resource)
        : residentEye_(resource.ubBuf.template GetBufferByByte<float>(0)),
          input_(resource.ubBuf.template GetBufferByByte<float>(MATRIX_BYTES)),
          residual_(resource.ubBuf.template GetBufferByByte<float>(2 * MATRIX_BYTES))
    {
        static_assert(MATRIX_BYTES + 2 * MATRIX_BYTES <= Arch::AtlasA2::UB_SIZE,
                      "Resident eye plus two whole-matrix regions must fit the UB reservation");
    }

    // Reuse 2I for all Newton iterations in this solve.
    CATLASS_DEVICE void LoadEye(AscendC::GlobalTensor<float> eye)
    {
        AscendC::DataCopy(residentEye_, eye[0], ELEMENTS);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
    }

    CATLASS_DEVICE void UpdateResidual(AscendC::GlobalTensor<float> scratch)
    {
        const unsigned part = AscendC::GetSubBlockIdx() * TILE_ELEMENTS;
        AscendC::DataCopy(input_, scratch[part], TILE_ELEMENTS);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::Sub(residual_, residentEye_[part], input_, TILE_ELEMENTS);
        AscendC::PipeBarrier<PIPE_V>(); // R=r32(positive-two-eye - P)
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::DataCopy(scratch[part], residual_, TILE_ELEMENTS);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    AscendC::LocalTensor<float> residentEye_;
    AscendC::LocalTensor<float> input_, residual_;
};

struct Params {
    GM_ADDR m;
    GM_ADDR x;
    GM_ADDR eye;
    GM_ADDR workspace;
    GM_ADDR output;
    uint32_t matrices, iterations;
};

// Four independent Newton solves share six GM scratch matrices per core.
// Each vector worker consumes its half of P before publishing R at the same address.
__aicore__ inline void RunFour(Params p)
{
    constexpr uint16_t groupDone = 8;
    const uint32_t workers = AscendC::GetBlockNum();
#if defined(__DAV_CUBE__)
    const uint32_t owner = AscendC::GetBlockIdx();
#else
    const uint32_t owner = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
#endif
    AscendC::GlobalTensor<float> scratch;
    scratch.SetGlobalBuffer((__gm__ float *)p.workspace + int64_t(owner) * 6 * ELEMENTS);
    Arch::Resource<Arch::AtlasA2> resource;
#if defined(__DAV_CUBE__)
    ResidentGemmK32Pipeline mm(resource);
    AscendC::GlobalTensor<float> matrix, initial, state;
    matrix.SetGlobalBuffer((__gm__ float *)p.m);
    initial.SetGlobalBuffer((__gm__ float *)p.x);
    state.SetGlobalBuffer((__gm__ float *)p.output);
    auto l1 = resource.l1Buf.template GetBufferByByte<float>(0);
    static_assert(8 * MATRIX_BYTES <= Arch::AtlasA2::L1_SIZE);
#else
    VectorPhases vec(resource);
    AscendC::GlobalTensor<float> eye;
    eye.SetGlobalBuffer((__gm__ float *)p.eye);
    vec.LoadEye(eye);
#endif
    for (uint32_t first = owner; first < p.matrices; first += 4 * workers) {
        const uint32_t available = 1 + (p.matrices - 1 - first) / workers;
        const uint32_t count = available < 4 ? available : 4;
#if defined(__DAV_CUBE__)
        // L1 banks 0..2 retain M, 3..6 retain X. Bank 7 alternates between M3 and R.
        for (uint32_t lane = 0; lane < count; ++lane) {
            if (lane < 3) {
                mm.Load(l1[lane * ELEMENTS], matrix[int64_t(first + lane * workers) * ELEMENTS]);
            }
        }
        for (uint32_t lane = 0; lane < count; ++lane) {
            const int64_t off = int64_t(first + lane * workers) * ELEMENTS;
            mm.Load(l1[(3 + lane) * ELEMENTS], initial[off]);
        }
        for (uint32_t it = 0; it < p.iterations; ++it) {
            if (count == 4) {
                mm.Prefetch(l1[7 * ELEMENTS], matrix[int64_t(first + 3 * workers) * ELEMENTS]);
            }
            for (uint32_t lane = 0; lane < count; ++lane) {
                if (it) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(lane);
                }
                if (lane == 3) {
                    mm.WaitPrefetch();
                }
                const int mb = lane == 3 ? 7 : lane;
                mm.Multiply(l1[mb * ELEMENTS], l1[(3 + lane) * ELEMENTS], scratch[lane * ELEMENTS]);
                // Independent P and R tokens per lane. Reuse only after its consumer has run.
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(lane);
            }
            const bool feedback = it + 1 < p.iterations;
            for (uint32_t lane = 0; lane < count; ++lane) {
                const int64_t off = int64_t(first + lane * workers) * ELEMENTS;
                AscendC::CrossCoreWaitFlag<2>(4 + lane);
                mm.Load(l1[7 * ELEMENTS], scratch[lane * ELEMENTS]);
                // Prioritize the current R transfer; reload the previous X during this multiply.
                if (feedback && lane > 0) {
                    mm.ReloadState(l1[(2 + lane) * ELEMENTS], state[off - int64_t(workers) * ELEMENTS], lane - 1);
                }
                mm.Multiply(l1[(3 + lane) * ELEMENTS], l1[7 * ELEMENTS], state[off]);
                if (feedback) {
                    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(lane);
                }
            }
            if (feedback) {
                const uint32_t last = count - 1;
                mm.ReloadState(l1[(3 + last) * ELEMENTS], state[int64_t(first + last * workers) * ELEMENTS], last);
            } else {
                mm.DrainStore();
            }
        }
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(groupDone);
#else
        for (uint32_t it = 0; it < p.iterations; ++it) {
            for (uint32_t lane = 0; lane < count; ++lane) {
                auto residual = scratch[lane * ELEMENTS];
                AscendC::CrossCoreWaitFlag<2>(lane);
                vec.UpdateResidual(residual);
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(4 + lane);
            }
        }
        AscendC::CrossCoreWaitFlag<2>(groupDone);
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace Newton

#if defined(__DAV_VEC__)
namespace Newton {
using namespace AscendC;

// TransDataTo5HD reads 16 source rows and writes two 32-byte blocks per
// output row for FP32. Eight repeats cover all columns of a 64x64 quadrant.
__aicore__ inline void TransposeQuadrant(const LocalTensor<float> &dst, const LocalTensor<float> &src)
{
    constexpr uint32_t side = 64, rows = 16, block = 32 / sizeof(float);
    uint64_t srcList[rows], dstList[rows];
    const uint64_t srcBase = reinterpret_cast<uint64_t>(src.GetPhyAddr());
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
    TransDataTo5HDParams params{false, false, side / block, side, 1};
    for (uint32_t row = 0; row < side; row += rows) {
        for (uint32_t i = 0; i < rows; ++i) {
            srcList[i] = srcBase + (row + i) * side * sizeof(float);
            dstList[i] = dstBase + (row + (i / 2) * side + (i % 2) * block) * sizeof(float);
        }
        TransDataTo5HD<float>(dstList, srcList, params);
    }
}

// Workers assigned to one quadrant stride through matrices independently.
__aicore__ inline void InitQuadrant(int quadrant, int firstMatrix, int groups, GM_ADDR gram, GM_ADDR system,
                                    GM_ADDR first, GM_ADDR eye, int matrices, float twiceScale,
                                    float negativeScaleSquared)
{
    constexpr int dim = 128, side = dim / 2, elements = side * side;
    const int row = (quadrant / 2) * side;
    const int col = (quadrant % 2) * side;
    const int tile = row * dim + col, mirror = col * dim + row;
    const DataCopyParams load{side, side / 8, (dim - side) / 8, 0};
    const DataCopyParams store{side, side / 8, 0, (dim - side) / 8};
    GlobalTensor<float> input, output, initial, identity;
    input.SetGlobalBuffer((__gm__ float *)gram);
    output.SetGlobalBuffer((__gm__ float *)system);
    identity.SetGlobalBuffer((__gm__ float *)eye);
    if (first != nullptr) {
        initial.SetGlobalBuffer((__gm__ float *)first);
    }

    // UB: identity, scaled identity, shared transpose scratch and two pairs
    // of input/output tiles. A bank is reusable once both stores complete.
    LocalTensor<float> ub(TPosition::VECCALC, 0, 7 * elements);
    auto unit = ub, scaledUnit = ub[elements], transposed = ub[2 * elements];
    if (row == col) {
        DataCopy(unit, identity[tile], load);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    } else {
        Duplicate(unit, 0.f, elements);
        PipeBarrier<PIPE_V>();
    }
    if (first != nullptr) {
        Muls(scaledUnit, unit, twiceScale, elements);
    }

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    int bank = 0;
    for (int j = firstMatrix; j < matrices; j += groups) {
        const int64_t base = int64_t(j) * dim * dim;
        auto m = ub[(3 + 2 * bank) * elements];
        auto x = ub[(4 + 2 * bank) * elements];
        WaitFlag<HardEvent::MTE3_MTE2>(bank);
        DataCopy(m, input[base + tile], load);
        if (row != col) {
            DataCopy(x, input[base + mirror], load);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // M = (G + G^T) / 2 + I. Keep the two products for X1 separate
        // so each receives its own FP32 rounding before the addition.
        TransposeQuadrant(transposed, row == col ? m : x);
        PipeBarrier<PIPE_V>();
        Add(m, m, transposed, elements);
        PipeBarrier<PIPE_V>();
        Muls(m, m, 0.5f, elements);
        PipeBarrier<PIPE_V>();
        Add(m, m, unit, elements);
        PipeBarrier<PIPE_V>();
        if (first != nullptr) {
            Muls(x, m, negativeScaleSquared, elements);
            PipeBarrier<PIPE_V>();
            Add(x, scaledUnit, x, elements);
        }
        // Preserve the system matrix's signed-zero convention.
        Muls(m, m, -1.f, elements);
        PipeBarrier<PIPE_V>();
        Adds(m, m, 0.f, elements);
        PipeBarrier<PIPE_V>();
        Muls(m, m, -1.f, elements);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output[base + tile], m, store);
        if (first != nullptr) {
            DataCopy(initial[base + tile], x, store);
        }
        SetFlag<HardEvent::MTE3_MTE2>(bank);
        bank ^= 1;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void Init(GM_ADDR gram, GM_ADDR system, GM_ADDR first, GM_ADDR eye, int matrices, float twiceScale,
                            float negativeScaleSquared)
{
    const int worker = GetBlockIdx();
    const int workers = GetBlockNum() * GetSubBlockNum();
    const int firstMatrix = worker / 4;
    if (firstMatrix >= matrices) {
        return;
    }
    // Each full group owns four quadrants. With fewer than four AIVs a
    // worker finishes its first quadrant before reusing UB for the next.
    const int lanes = workers < 4 ? workers : 4;
    for (int q = worker % lanes; q < 4; q += lanes) {
        const int groups = (workers + lanes - 1 - q % lanes) / lanes;
        InitQuadrant(q, firstMatrix, groups, gram, system, first, eye, matrices, twiceScale, negativeScaleSquared);
    }
}
} // namespace Newton
#endif

namespace MatrixOps {
using namespace AscendC;
using namespace Catlass;

#if defined(__DAV_VEC__)
// Each scale is a power of two. Keep the same exponent truncation as
// the scalar split, then broadcast one unit per row or per column.
template <bool rows>
__aicore__ inline void Scale(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src,
                             AscendC::LocalTensor<float> units, AscendC::LocalTensor<float> work)
{
    if constexpr (rows) {
        Brcb(work, units, 16, {1, 8});
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams p{1, 1, 0, 16, 16, 1};
        Mul(dst, src, work, 64, 128, p);
        Mul(dst[64], src[64], work, 64, 128, p);
    } else {
        BinaryRepeatParams p{1, 1, 1, 16, 16, 0};
        Mul(dst, src, units, 64, 128, p);
        Mul(dst[64], src[64], units[64], 64, 128, p);
    }
}

template <bool byRow>
__aicore__ inline void SplitMatrix(GM_ADDR input, GM_ADDR high, GM_ADDR low, int batch)
{
    constexpr int D = 128;
    constexpr int E = D * D;
    GlobalTensor<float> src, dstHi, dstLo;
    src.SetGlobalBuffer((__gm__ float *)input);
    dstHi.SetGlobalBuffer((__gm__ float *)high);
    dstLo.SetGlobalBuffer((__gm__ float *)low);
    LocalTensor<float> x(TPosition::VECCALC, 0, E);
    LocalTensor<float> hi(TPosition::VECCALC, E * sizeof(float), E);
    LocalTensor<float> tmp(TPosition::VECCALC, 2 * E * sizeof(float), 4 * D + E / 2);
    auto maxima = tmp;
    auto units = tmp[D];
    auto inverseUnits = tmp[2 * D];
    auto work = tmp[3 * D];
    for (int j = GetBlockIdx(); j < batch; j += GetBlockNum() * GetSubBlockNum()) {
        const int64_t off = int64_t(j) * E;
        DataCopy(x, src[off], E);
        PipeBarrier<PIPE_ALL>();
        // Newton::Init stores +M for RunFour. Split -M so the residual is I - M X.
        if constexpr (byRow) {
            Muls(x, x, -1.0f, E);
            PipeBarrier<PIPE_V>();
        }
        Abs(hi, x, E);
        PipeBarrier<PIPE_V>();
        if constexpr (byRow) {
            BinaryRepeatParams p{1, 1, 1, 8, 16, 16};
            Max(work, hi, hi[64], 64, 128, p);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(maxima, work, 64, 128, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            for (int span = E / 2; span > D; span /= 2) {
                Max(hi, hi, hi[span], span);
                PipeBarrier<PIPE_V>();
            }
            Max(maxima, hi, hi[D], D);
        }
        PipeBarrier<PIPE_V>();
        Maxs(maxima, maxima, 1.e-30f, D);
        PipeBarrier<PIPE_V>();
        auto e = maxima.ReinterpretCast<uint32_t>();
        auto a = units.ReinterpretCast<int32_t>(), b = inverseUnits.ReinterpretCast<int32_t>();
        ShiftRight(e, e, uint32_t(23), D);
        PipeBarrier<PIPE_V>();
        Adds(a, maxima.ReinterpretCast<int32_t>(), int32_t(-7), D);
        Duplicate(b, int32_t(254), D);
        PipeBarrier<PIPE_V>();
        Sub(b, b, a, D);
        PipeBarrier<PIPE_V>();
        ShiftLeft(units.ReinterpretCast<uint32_t>(), units.ReinterpretCast<uint32_t>(), uint32_t(23), D);
        ShiftLeft(inverseUnits.ReinterpretCast<uint32_t>(), inverseUnits.ReinterpretCast<uint32_t>(), uint32_t(23), D);
        PipeBarrier<PIPE_V>();
        Scale<byRow>(hi, x, inverseUnits, work);
        PipeBarrier<PIPE_V>();
        // Cast via signed int32 so the integer rounding is observable.
        Cast(hi.ReinterpretCast<int32_t>(), hi, RoundMode::CAST_RINT, E);
        PipeBarrier<PIPE_V>();
        Cast(hi, hi.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, E);
        PipeBarrier<PIPE_ALL>();
        Scale<byRow>(hi, hi, units, work);
        PipeBarrier<PIPE_V>();
        Sub(x, x, hi, E);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dstHi[off], hi, E);
        DataCopy(dstLo[off], x, E);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void Accumulate(GM_ADDR accum, GM_ADDR term, int batch, bool addEye)
{
    constexpr int D = 128;
    constexpr int E = D * D;
    GlobalTensor<float> y, x;
    y.SetGlobalBuffer((__gm__ float *)accum);
    x.SetGlobalBuffer((__gm__ float *)term);
    LocalTensor<float> a(TPosition::VECCALC, 0, E);
    LocalTensor<float> b(TPosition::VECCALC, E * sizeof(float), E);
    for (int j = GetBlockIdx(); j < batch; j += GetBlockNum() * GetSubBlockNum()) {
        const int64_t off = int64_t(j) * E;
        DataCopy(a, y[off], E);
        if (!addEye) {
            DataCopy(b, x[off], E);
        }
        PipeBarrier<PIPE_ALL>();
        if (addEye) {
            for (int d = 0; d < D; ++d) {
                a.SetValue(d * (D + 1), a.GetValue(d * (D + 1)) + 1.f);
            }
        } else {
            Add(a, a, b, E);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[off], a, E);
        PipeBarrier<PIPE_ALL>();
    }
}
#endif

#if defined(__DAV_CUBE__)
// The correction operates on at most one 128 x 128 matrix per AIC.
__aicore__ inline void CorrectionProduct(GM_ADDR a, GM_ADDR b, GM_ADDR out, int count)
{
    using namespace Newton;
    const int job = GetBlockIdx();
    if (job >= count) {
        return;
    }
    Arch::Resource<Arch::AtlasA2> resource;
    ResidentGemmK32Pipeline mm(resource);
    auto left = resource.l1Buf.template GetBufferByByte<float>(0);
    auto right = resource.l1Buf.template GetBufferByByte<float>(MATRIX_BYTES);
    GlobalTensor<float> ga, gb, gc;
    ga.SetGlobalBuffer((__gm__ float *)a);
    gb.SetGlobalBuffer((__gm__ float *)b);
    gc.SetGlobalBuffer((__gm__ float *)out);
    const int offset = job * ELEMENTS;
    mm.PrefetchPair(left, right, ga[offset], gb[offset]);
    mm.WaitPair();
    mm.Multiply(left, right, gc[offset]);
    PipeBarrier<PIPE_ALL>();
}
#endif

// Use the same six scratch matrices per AIC as RunFour. The caller's Newton
// solve has completed before entry. Newton::Init stores the positive system matrix.
// For video add dX to the estimate. For long text preserve both components
// for separate multiplication by the value Gram.
__aicore__ inline void Refine(GM_ADDR system, GM_ADDR estimate, GM_ADDR workspace, GM_ADDR deltaOut, int batch)
{
    constexpr int D = 128;
    constexpr int64_t bytes = D * D * sizeof(float);
    const int group = GetBlockNum();
    auto mh = workspace;
    auto ml = mh + group * bytes;
    auto xh = ml + group * bytes;
    auto xl = xh + group * bytes;
    auto residual = xl + group * bytes;
    auto temp = residual + group * bytes;
    SyncAll<false>();
    for (int first = 0; first < batch; first += group) {
        int n = batch - first < group ? batch - first : group;
        auto m = system + first * bytes;
        auto x = estimate + first * bytes;
#if defined(__DAV_VEC__)
        SplitMatrix<true>(m, mh, ml, n);
        SplitMatrix<false>(x, xh, xl, n);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        CorrectionProduct(mh, xh, residual, n);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        CorrectionProduct(mh, xl, temp, n);
#else
        Accumulate(residual, residual, n, true);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        Accumulate(residual, temp, n, false);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        CorrectionProduct(ml, x, temp, n);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        Accumulate(residual, temp, n, false);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        CorrectionProduct(x, residual, deltaOut ? deltaOut + first * bytes : temp, n);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        if (!deltaOut) {
            Accumulate(x, temp, n, false);
        }
#endif
        SyncAll<false>();
    }
}
} // namespace MatrixOps

} // namespace VDN

#endif // VDN_FORWARD_NEWTON_H
