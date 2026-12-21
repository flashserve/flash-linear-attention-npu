// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_CHUNK_GDN2_FWD_SCORE_H
#define FLA_CHUNK_GDN2_FWD_SCORE_H

#include "kernel_operator.h"

#if defined(__DAV_C310_VEC__)
#include "catlass/epilogue/tile/copy_ub_to_l1_tla.hpp"
#include "chunk_gdn2_fwd_prepare.h"
#endif

namespace Gdn2Forward {
namespace V = AscendC;

#if defined(GDN2_TRACE)
// Dedicated 64-byte records. Only the first group writes, one line per
// (panel, peer, engine). Trace builds never supply benchmark timings.
constexpr uint32_t TraceBytes = 65536;
__aicore__ inline void Stamp(GM_ADDR trace, uint32_t round, uint32_t peer, uint32_t slot)
{
    if (round >= 256) { return; }
#if defined(__DAV_C310_VEC__)
    if (V::GetBlockIdx() / V::GetSubBlockNum() != 0) { return; }
    constexpr uint32_t engine = 1;
#else
    if (V::GetBlockIdx() != 0) { return; }
    constexpr uint32_t engine = 0;
#endif
    V::PipeBarrier<PIPE_ALL>();
    auto ptr = reinterpret_cast<volatile __gm__ int64_t*>(trace);
    ptr[8 * (round * 4 + peer * 2 + engine) + slot] = V::GetSystemCycle();
}
#endif
__aicore__ inline bool CubeDiagonal(const TilingData& td)
{
    return (td.flags & RawGate) && (td.flags & BoundedGate) && td.lowerBound >= -5.0f && td.lowerBound < 0;
}
constexpr uint32_t Panel = 16;
constexpr uint32_t ScoreRows = 2 * Panel;
constexpr uint32_t ScoreUbOffset = 208 * 1024;
constexpr uint32_t PeerOffset = 16;
constexpr uint32_t OperandReady = 1;
constexpr uint32_t OperandFree = 3;
constexpr uint32_t ScoreReady = 5;
constexpr uint32_t ScoreFree = 7;

__aicore__ inline uint32_t EventPhase(uint32_t panel)
{
    return (panel / 15) & 1;
}

__aicore__ inline uint32_t LeftElements(uint32_t width)
{
    return ScoreRows * width;
}

__aicore__ inline uint32_t RightElements(uint32_t width)
{
    return Panel * width;
}

__aicore__ inline uint32_t LeftL1(uint32_t width, uint32_t peer)
{
    return peer * (LeftElements(width) + RightElements(width)) * sizeof(float);
}

__aicore__ inline uint32_t RightL1(uint32_t width, uint32_t peer)
{
    return LeftL1(width, peer) + LeftElements(width) * sizeof(float);
}

struct ScorePanel {
    uint64_t row;
    uint32_t i;
    uint32_t j;
    uint32_t rows;
    uint32_t head;
};

#if defined(__DAV_C310_VEC__)
template <typename Main, typename Gate>
class ScoreVector : public Prepare<Main, Gate> {
public:
    __aicore__ inline explicit ScoreVector(const TilingData& tiling)
        : Prepare<Main, Gate>(tiling), peer(V::GetSubBlockIdx())
    {
    }

    __aicore__ inline void Submit(const ChunkLocation& chunk, uint32_t i0, uint32_t j0, GM_ADDR observations)
    {
        auto left = this->prefix;
        const uint32_t offset = (this->td.chunkSize * this->stride + LeftElements(this->stride)) * sizeof(float);
        auto right = V::LocalTensor<float>(V::TPosition::VECCALC, offset, RightElements(this->stride));
        const uint32_t rows = chunk.valid - i0 < Panel ? chunk.valid - i0 : Panel;
        MakeOperands(chunk, i0, j0, rows, left, right);
        if (pending) {
            V::CrossCoreWaitFlag<4, PIPE_MTE3>(OperandFree + EventPhase(submitted - 1));
        }
        Complete<V::HardEvent::V_MTE3>();
        auto leftDst = V::LocalTensor<float>(V::TPosition::A1, LeftL1(this->stride, peer),
                                             LeftElements(this->stride));
        auto rightDst = V::LocalTensor<float>(V::TPosition::A1, RightL1(this->stride, peer),
                                              RightElements(this->stride));
        Upload(leftDst, left, ScoreRows, this->stride);
        Upload(rightDst, right, Panel, this->stride);
        V::CrossCoreSetFlag<4, PIPE_MTE3>(OperandReady + EventPhase(submitted));
        Complete<V::HardEvent::MTE3_V>();
        if (pending) {
            ReadScore(observations, EventPhase(submitted - 1));
        }
        ++submitted;
        pending = true;
        previous = {chunk.row, i0, j0, rows, chunk.head};
    }

    __aicore__ inline void Drain(GM_ADDR observations)
    {
        if (!pending) {
            return;
        }
        const uint32_t phase = EventPhase(submitted - 1);
        V::CrossCoreWaitFlag<4, PIPE_MTE3>(OperandFree + phase);
        ReadScore(observations, phase);
        pending = false;
    }

protected:
    __aicore__ inline static void Upload(V::LocalTensor<float> dst, V::LocalTensor<float> src,
                                         uint32_t rows, uint32_t width)
    {
        const auto ndLayout = tla::MakeLayout<float, Catlass::layout::RowMajor>(rows, width);
        const auto nzLayout = tla::MakeLayout<float, Catlass::layout::zN>(rows, width);
        auto nd = tla::MakeTensor(src, ndLayout, Catlass::Arch::PositionUB{});
        auto nz = tla::MakeTensor(dst, nzLayout, Catlass::Arch::PositionL1{});
        Catlass::Epilogue::Tile::CopyUb2L1Tla<Catlass::Arch::Ascend950, decltype(nd), decltype(nz)> mover;
        mover(nz, nd);
    }

    __aicore__ inline void MakeOperands(const ChunkLocation& chunk, uint32_t i0, uint32_t j0,
                                         uint32_t rows, V::LocalTensor<float> left, V::LocalTensor<float> right)
    {
        const uint32_t width = this->stride;
        auto logFactor = this->Row(6);
        auto factor = this->Row(7);
        auto q = this->Row(1);
        auto key = this->Row(2);
        auto b = this->Row(3);
        const uint32_t boundary = j0 + Panel - 1;
        V::Duplicate(left, 0.0f, ScoreRows * width);
        V::Duplicate(logFactor, 0.0f, width);
        this->VecDone();

        // Both factors are computed from disjoint intervals. No inverse gate
        // is needed for legal log decays, including saturated resets.
        for (uint32_t i = boundary + 1; i < i0; ++i) {
            V::Add(logFactor, logFactor, this->steps[i * width], width);
            this->VecDone();
        }
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t row = i0 + i;
            const uint64_t address = ((chunk.row + row) * this->td.heads + chunk.head) * this->td.keyWidth;
            this->Load(q, this->qGlobal, address, this->td.keyWidth);
            this->Load(key, this->kGlobal, address, this->td.keyWidth);
            if (this->Has(Normalize)) {
                this->NormalizeRow(q);
                this->NormalizeRow(key);
            }
            this->Load(b, this->eraseGlobal, address, this->td.keyWidth);
            if (this->Has(BWSigmoid)) {
                this->Sigmoid(b, this->Row(4), width);
                if (this->Has(NegativeEigenvalue)) {
                    V::Muls(b, b, 2.0f, width);
                    this->VecDone();
                }
            }
            V::Add(logFactor, logFactor, this->steps[row * width], width);
            V::Mul(b, b, key, width);
            this->VecDone();
            V::Exp(factor, logFactor, width);
            this->VecDone();
            V::Mul(left[i * width], q, factor, width);
            V::Mul(left[(Panel + i) * width], b, factor, width);
            this->VecDone();
        }

        V::Duplicate(logFactor, 0.0f, width);
        this->VecDone();
        for (uint32_t reversed = 0; reversed < Panel; ++reversed) {
            const uint32_t row = boundary - reversed;
            const uint64_t address = ((chunk.row + row) * this->td.heads + chunk.head) * this->td.keyWidth;
            this->Load(key, this->kGlobal, address, this->td.keyWidth);
            if (this->Has(Normalize)) {
                this->NormalizeRow(key);
            }
            V::Exp(factor, logFactor, width);
            this->VecDone();
            V::Mul(right[(row - j0) * width], key, factor, width);
            V::Add(logFactor, logFactor, this->steps[row * width], width);
            this->VecDone();
        }
    }

    __aicore__ inline void ReadScore(GM_ADDR observations, uint32_t phase)
    {
        V::CrossCoreWaitFlag<4, PIPE_MTE3>(ScoreReady + phase);
        V::LocalTensor<float> score(V::TPosition::VECCALC, ScoreUbOffset, ScoreRows * Panel);
        V::GlobalTensor<float> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(observations));
        const uint64_t start = this->td.tokenCapacity * this->td.heads *
            (4 * this->td.keyWidth + this->td.valueWidth);
        const uint64_t matrixSize = this->td.tokenCapacity * this->td.heads * this->td.chunkSize;
        const uint64_t rowOffset = ((previous.row + previous.i) * this->td.heads + previous.head) *
            this->td.chunkSize + previous.j;
        const V::DataCopyExtParams copy(previous.rows, Panel * sizeof(float), 0,
            (this->td.heads * this->td.chunkSize - Panel) * sizeof(float), 0);
        V::DataCopyPad(output[start + rowOffset], score, copy);
        V::DataCopyPad(output[start + matrixSize + rowOffset], score[Panel * Panel], copy);
        V::CrossCoreSetFlag<4, PIPE_MTE3>(ScoreFree + phase);
    }

    uint32_t peer;
    uint32_t submitted = 0;
    bool pending = false;
    ScorePanel previous{};
};
#endif

#if defined(__DAV_C310_CUBE__)
constexpr V::FixpipeConfig ScoreUbCopy{V::CO2Layout::ROW_MAJOR, true};

class ScoreCube {
public:
    __aicore__ inline explicit ScoreCube(uint32_t width) : stride(width) {}

#if defined(GDN2_TRACE)
    GM_ADDR trace;
#endif
    __aicore__ inline void Submit(uint32_t peer)
    {
        const uint32_t flag = peer * PeerOffset;
        const uint32_t phase = EventPhase(submitted[peer]);
        V::CrossCoreWaitFlag<4, PIPE_MTE1>(OperandReady + flag + phase);
#if defined(GDN2_TRACE)
        Stamp(trace, submitted[peer], peer, 0);
#endif
        auto lhs = V::LocalTensor<float>(V::TPosition::A1, LeftL1(stride, peer), LeftElements(stride));
        auto rhs = V::LocalTensor<float>(V::TPosition::A1, RightL1(stride, peer), RightElements(stride));
        auto a = V::LocalTensor<float>(V::TPosition::A2, 0, LeftElements(stride));
        auto b = V::LocalTensor<float>(V::TPosition::B2, 0, RightElements(stride));
        auto c = V::LocalTensor<float>(V::TPosition::CO1, 0, ScoreRows * Panel);

        V::LoadData2DParamsV2 load{};
        load.mStep = ScoreRows / 16;
        load.kStep = stride / 8;
        load.srcStride = ScoreRows / 16;
        load.dstStride = ScoreRows / 16;
        load.ifTranspose = false;
        V::LoadData(a, lhs, load);
        load.mStep = Panel / 16;
        load.srcStride = Panel / 16;
        load.dstStride = Panel / 16;
        V::LoadData(b, rhs, load);
        V::CrossCoreSetFlag<4, PIPE_MTE1>(OperandFree + flag + phase);

        V::SetFlag<V::HardEvent::MTE1_M>(0);
        V::WaitFlag<V::HardEvent::MTE1_M>(0);
        V::SetHF32Mode(false);
        V::MmadParams params{};
        params.m = ScoreRows;
        params.n = Panel;
        params.k = stride;
        params.cmatrixInitVal = true;
#if defined(GDN2_TRACE)
        Stamp(trace, submitted[peer], peer, 1);
#endif
        V::Mmad(c, a, b, params);

#if defined(GDN2_TRACE)
        Stamp(trace, submitted[peer], peer, 2);
#endif
        if (occupied[peer]) {
            V::CrossCoreWaitFlag<4, PIPE_FIX>(ScoreFree + flag + EventPhase(submitted[peer] - 1));
        }
        V::SetFlag<V::HardEvent::M_FIX>(0);
        V::WaitFlag<V::HardEvent::M_FIX>(0);
        V::FixpipeParamsC310<V::CO2Layout::ROW_MAJOR> fix{};
        fix.nSize = Panel;
        fix.mSize = ScoreRows;
        fix.srcStride = ScoreRows;
        fix.dstStride = Panel;
        fix.quantPre = QuantMode_t::NoQuant;
        fix.subBlockId = peer;
        auto out = V::LocalTensor<float>(V::TPosition::VECCALC, ScoreUbOffset, ScoreRows * Panel);
        V::Fixpipe<float, float, ScoreUbCopy>(out, c, fix);
#if defined(GDN2_TRACE)
        Stamp(trace, submitted[peer], peer, 3);
#endif
        V::CrossCoreSetFlag<4, PIPE_FIX>(ScoreReady + flag + phase);

        V::SetFlag<V::HardEvent::FIX_M>(0);
        V::WaitFlag<V::HardEvent::FIX_M>(0);
        V::SetFlag<V::HardEvent::M_MTE1>(0);
        V::WaitFlag<V::HardEvent::M_MTE1>(0);
        occupied[peer] = true;
        ++submitted[peer];
    }

    __aicore__ inline void Drain()
    {
        for (uint32_t peer = 0; peer < 2; ++peer) {
            if (occupied[peer]) {
                V::CrossCoreWaitFlag<4, PIPE_FIX>(ScoreFree + peer * PeerOffset + EventPhase(submitted[peer] - 1));
                occupied[peer] = false;
            }
        }
    }

private:
    uint32_t stride;
    uint32_t submitted[2]{};
    bool occupied[2]{};
};
#endif

} // namespace Gdn2Forward
#endif
