// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chunk32_scores.h"

namespace KcpPrepareArch22 {
using namespace KcpScoresArch22;

constexpr uint32_t kFeature = kChunk32 * kDim;
constexpr uint32_t kSquare = kChunk32 * kChunk32;
constexpr uint32_t kLeaf = kBand * kBand;
constexpr uint32_t kPrepareLaneBytes =
    kLaneBytes + (2 * kSquare + 2 * kLeaf + 4 * kFeature) * sizeof(bfloat16_t) + kDim * sizeof(float);
constexpr uint32_t kPrepareGroupBytes = 2 * kBanks * kPrepareLaneBytes;
constexpr uint16_t kLeavesReady = 4;
constexpr uint16_t kWyReady = 6;

struct Prepared {
    GM_ADDR inverse;
    GM_ADDR minusL10;
    GM_ADDR x10;
    GM_ADDR w;
    GM_ADDR u;
    GM_ADDR kbar;
    GM_ADDR qbar;
    GM_ADDR aqk;
    GM_ADDR decay;
};

__aicore__ inline Prepared GetPrepared(const Lane& lane)
{
    GM_ADDR inverse = lane.raw + 2 * kRawBand * sizeof(float);
    GM_ADDR minusL10 = inverse + kSquare * sizeof(bfloat16_t);
    GM_ADDR x10 = minusL10 + kLeaf * sizeof(bfloat16_t);
    GM_ADDR w = x10 + kLeaf * sizeof(bfloat16_t);
    GM_ADDR u = w + kFeature * sizeof(bfloat16_t);
    GM_ADDR kbar = u + kFeature * sizeof(bfloat16_t);
    GM_ADDR qbar = kbar + kFeature * sizeof(bfloat16_t);
    GM_ADDR aqk = qbar + kFeature * sizeof(bfloat16_t);
    GM_ADDR decay = aqk + kSquare * sizeof(bfloat16_t);
    return {inverse, minusL10, x10, w, u, kbar, qbar, aqk, decay};
}

class PrepareVector {
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(inverse_, kSquare * sizeof(float));
        pipe.InitBuffer(fp_, (4 * kDim + KcpPreprocess::kBetaStride) * sizeof(float));
        pipe.InitBuffer(bf_, kDim * sizeof(bfloat16_t));
    }

    template<bool Forward = true>
    __aicore__ inline void Run(const Lane& lane, const Prepared& dst, GM_ADDR v, uint32_t rows, float scale,
                              uint64_t vRowStride = kDim, uint64_t vFeatureStride = 1, GM_ADDR qg = nullptr,
                              bool relativeScores = false)
    {
        auto inverse = inverse_.Get<float>();
        auto work = fp_.Get<float>();
        auto prefix = work[kDim];
        auto last = work[2 * kDim];
        auto factor = work[3 * kDim];
        auto beta = work[4 * kDim];
        auto bf = bf_.Get<bfloat16_t>();
        auto gate = Gm<float>(lane.g);
        auto scores = Gm<float>(lane.raw);
        auto inputBeta = Gm<float>(lane.beta);
        auto keys = Gm<bfloat16_t>(lane.k);
        auto queries = Gm<bfloat16_t>(lane.q);
        auto values = Gm<bfloat16_t>(v);
        Duplicate(inverse, 0.0f, kSquare);
        DataCopy(last, gate[(rows - 1) * kDim], kDim);
        PipeBarrier<PIPE_ALL>();
        Exp2(factor, last);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Gm<float>(dst.decay), factor, kDim);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t band = row / kBand;
            const uint32_t offset = band * kRawBand + (row % kBand) * kChunk32;
            DataCopy(work, scores[offset + kBand * kChunk32], kChunk32);
            DataCopy(beta, inputBeta[row * KcpPreprocess::kBetaStride], KcpPreprocess::kBetaStride);
            PipeBarrier<PIPE_ALL>();
            const float betaValue = beta.GetValue(0);
            Muls(work, work, -betaValue, kChunk32);
            auto invRow = inverse[row * kChunk32];
            PipeBarrier<PIPE_ALL>();
            invRow.SetValue(row, 1.0f);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t col = band * kBand; col < row; ++col) {
                Axpy(invRow, inverse[col * kChunk32], work.GetValue(col), kChunk32);
                PipeBarrier<PIPE_V>();
            }
            if (band != 0) {
                Store(dst.minusL10, (row - kBand) * kBand, work, kBand);
            }
            Store(dst.inverse, row * kChunk32, invRow, kChunk32);

            if constexpr (Forward) {
                DataCopy(work, scores[offset], kChunk32);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t col = row + 1; col < kChunk32; ++col) {
                    work.SetValue(col, 0.0f);
                }
                PipeBarrier<PIPE_ALL>();
                Muls(work, work, scale, kChunk32);
                Store(dst.aqk, row * kChunk32, work, kChunk32);
            }

            const uint32_t feature = row * kDim;
            DataCopy(prefix, gate[feature], kDim);
            DataCopy(bf, keys[feature], kDim);
            PipeBarrier<PIPE_ALL>();
            if (!relativeScores) {
                Sub(factor, last, prefix, kDim);
                Cast(work, bf, RoundMode::CAST_NONE, kDim);
                PipeBarrier<PIPE_V>();
                Exp2(factor, factor);
                Mul(work, work, factor, kDim);
                Store(dst.kbar, feature, work, kDim);
                DataCopy(bf, keys[feature], kDim);
                PipeBarrier<PIPE_ALL>();
            }
            Cast(work, bf, RoundMode::CAST_NONE, kDim);
            Exp2(factor, prefix);
            Mul(work, work, factor, kDim);
            PipeBarrier<PIPE_V>();
            Muls(work, work, betaValue, kDim);
            Store(dst.w, feature, work, kDim);
            if constexpr (Forward) {
                DataCopy(bf, queries[feature], kDim);
                PipeBarrier<PIPE_ALL>();
                Cast(work, bf, RoundMode::CAST_NONE, kDim);
                PipeBarrier<PIPE_V>();
                Mul(work, work, factor, kDim);
                PipeBarrier<PIPE_V>();
                Muls(work, work, scale, kDim);
                if (qg != nullptr) {
                    Store(qg, feature, work, kDim);
                }
                Store(dst.qbar, feature, work, kDim);
            }
            KcpPreprocess::ReadFeature(bf, values, row * vRowStride, vFeatureStride, kDim);
            PipeBarrier<PIPE_ALL>();
            Cast(work, bf, RoundMode::CAST_NONE, kDim);
            PipeBarrier<PIPE_V>();
            Muls(work, work, betaValue, kDim);
            Store(dst.u, feature, work, kDim);
        }

        if (relativeScores) {
            auto steps = Gm<float>(lane.payload);
            Duplicate(prefix, 0.0f, kDim);
            PipeBarrier<PIPE_ALL>();
            // Build the outgoing K factor from the exclusive suffix directly.
            // Subtracting two large negative prefixes can erase a small suffix.
            for (uint32_t row = rows; row-- > 0;) {
                const uint32_t feature = row * kDim;
                DataCopy(bf, keys[feature], kDim);
                PipeBarrier<PIPE_ALL>();
                Cast(work, bf, RoundMode::CAST_NONE, kDim);
                Exp2(factor, prefix);
                Mul(work, work, factor, kDim);
                Store(dst.kbar, feature, work, kDim);
                if (row != 0) {
                    DataCopy(work, steps[feature], kDim);
                    PipeBarrier<PIPE_ALL>();
                    Add(prefix, prefix, work, kDim);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        Duplicate(bf.ReinterpretCast<uint16_t>(), uint16_t{0}, kDim);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t row = rows; row < kChunk32; ++row) {
            const uint32_t feature = row * kDim;
            DataCopy(Gm<bfloat16_t>(dst.w)[feature], bf, kDim);
            DataCopy(Gm<bfloat16_t>(dst.u)[feature], bf, kDim);
            DataCopy(Gm<bfloat16_t>(dst.kbar)[feature], bf, kDim);
            DataCopy(Gm<bfloat16_t>(dst.inverse)[row * kChunk32], bf, kChunk32);
            if constexpr (Forward) {
                DataCopy(Gm<bfloat16_t>(dst.qbar)[feature], bf, kDim);
                DataCopy(Gm<bfloat16_t>(dst.aqk)[row * kChunk32], bf, kChunk32);
            }
            if (row >= kBand) {
                DataCopy(Gm<bfloat16_t>(dst.minusL10)[(row - kBand) * kBand], bf, kBand);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void Exp2(LocalTensor<float> dst, LocalTensor<float> src)
    {
        Muls(dst, src, 0.6931471805599453f, kDim);
        PipeBarrier<PIPE_V>();
        Exp(dst, dst, kDim);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Store(GM_ADDR dst, uint32_t offset, LocalTensor<float> src, uint32_t count)
    {
        auto bf = bf_.Get<bfloat16_t>();
        PipeBarrier<PIPE_V>();
        Cast(bf, src, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Gm<bfloat16_t>(dst)[offset], bf, count);
        PipeBarrier<PIPE_ALL>();
    }

    TBuf<TPosition::VECCALC> inverse_, fp_, bf_;
};

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
class PrepareGemm {
public:
    __aicore__ inline void Init(TPipe& pipe) { gemm_.Init(pipe); }

    template<uint16_t Rows, uint16_t Cols, uint16_t Inner, class Out = bfloat16_t>
    __aicore__ inline void Run(GM_ADDR dst, GM_ADDR lhs, GM_ADDR rhs,
        uint16_t lhsStride = Inner, uint16_t rhsStride = Cols, uint16_t dstStride = Cols)
    {
        gemm_.template Run<Rows, Cols, Inner, bfloat16_t, Out>(lhs, rhs, dst, lhsStride, rhsStride, dstStride);
    }

private:
    KcpState::ChunkGemmTiles<32, 32, bfloat16_t> gemm_;
};
#else
class PrepareGemm {
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        constexpr uint32_t operandBytes = kFeature * sizeof(bfloat16_t);
        pipe.InitBuffer(a1_, operandBytes);
        pipe.InitBuffer(b1_, operandBytes);
        pipe.InitBuffer(a2_, operandBytes);
        pipe.InitBuffer(b2_, operandBytes);
        pipe.InitBuffer(c_, kFeature * sizeof(float));
    }

    template<uint16_t Rows, uint16_t Cols, uint16_t Inner, class Out = bfloat16_t>
    __aicore__ inline void Run(GM_ADDR dst, GM_ADDR lhs, GM_ADDR rhs,
        uint16_t lhsStride = Inner, uint16_t rhsStride = Cols, uint16_t dstStride = Cols)
    {
        static_assert(Rows * Inner <= kFeature && Inner * Cols <= kFeature && Rows * Cols <= kFeature);
        auto a1 = a1_.Get<bfloat16_t>();
        auto b1 = b1_.Get<bfloat16_t>();
        auto a2 = a2_.Get<bfloat16_t>();
        auto b2 = b2_.Get<bfloat16_t>();
        auto result = c_.Get<float>();
        CopyNz(a1, lhs, Rows, Inner, lhsStride);
        CopyNz(b1, rhs, Inner, Cols, rhsStride);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadData2DParams loadA{};
        loadA.repeatTimes = Inner / kBand;
        loadA.srcStride = Rows / kBand;
        for (uint32_t row = 0; row < Rows; row += kBand) {
            LoadData(a2[row * Inner], a1[row * kBand], loadA);
        }
        LoadData3DParamsV2<bfloat16_t> loadB{};
        loadB.l1H = 1;
        loadB.l1W = Inner;
        loadB.channelSize = Cols;
        loadB.kExtension = Cols;
        loadB.mExtension = Inner;
        loadB.strideW = loadB.strideH = 1;
        loadB.filterW = loadB.filterH = 1;
        loadB.dilationFilterW = loadB.dilationFilterH = 1;
        loadB.enTranspose = true;
        LoadData(b2, b1, loadB);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        MmadParams mm{};
        mm.m = Rows;
        mm.n = Cols;
        mm.k = Inner;
        mm.cmatrixInitVal = true;
        Mmad(result, a2, b2, mm);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        auto fix = FixpipeParamsV220(Cols, Rows, Rows, dstStride, false);
        if constexpr (sizeof(Out) == sizeof(float)) {
            fix.quantPre = QuantMode_t::NoQuant;
        } else {
            fix.quantPre = QuantMode_t::F322BF16;
        }
        Fixpipe<Out, float, CFG_ROW_MAJOR>(Gm<Out>(dst), result, fix);
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void CopyNz(LocalTensor<bfloat16_t> dst, GM_ADDR src,
        uint16_t rows, uint16_t cols, uint16_t stride)
    {
        Nd2NzParams copy{};
        copy.ndNum = 1;
        copy.nValue = rows;
        copy.dValue = cols;
        copy.srcDValue = stride;
        copy.dstNzC0Stride = rows;
        copy.dstNzNStride = 1;
        DataCopy(dst, Gm<bfloat16_t>(src), copy);
    }

    TBuf<TPosition::A1> a1_;
    TBuf<TPosition::B1> b1_;
    TBuf<TPosition::A2> a2_;
    TBuf<TPosition::B2> b2_;
    TBuf<TPosition::CO1> c_;
};

#endif

template<bool Forward = true>
class PrepareCube {
public:
    static constexpr uint32_t kLaneStride = kPrepareLaneBytes;
    static constexpr bool kForward = Forward;

    __aicore__ inline void Init(TPipe& pipe)
    {
        gemm_.Init(pipe);
    }

    __aicore__ inline void Run(GM_ADDR workspace, uint32_t owner, uint32_t bank, uint32_t token, uint32_t end)
    {
        WaitForVectors(kLeavesReady + bank);
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const uint32_t rows = ActiveRows(token + lane * kChunk32, end);
            if (rows != 0) {
                Compute(GetPrepared(GetLane(workspace, owner, bank, lane, kLaneStride)), rows);
            }
        }
        PublishCube(kWyReady + bank);
    }

private:
    __aicore__ inline void Compute(const Prepared& slot, uint32_t rows)
    {
        if (rows > kBand) {
            GM_ADDR r11 = slot.inverse + (kBand * kChunk32 + kBand) * sizeof(bfloat16_t);
            GM_ADDR r10 = slot.inverse + kBand * kChunk32 * sizeof(bfloat16_t);
            gemm_.Run<kBand, kBand, kBand>(slot.x10, slot.minusL10, slot.inverse, kBand, kChunk32);
            gemm_.Run<kBand, kBand, kBand>(r10, r11, slot.x10, kChunk32, kBand, kChunk32);
        }
        gemm_.Run<kChunk32, kDim, kChunk32>(slot.w, slot.inverse, slot.w);
        gemm_.Run<kChunk32, kDim, kChunk32>(slot.u, slot.inverse, slot.u);
    }

    PrepareGemm gemm_;
};
} // namespace KcpPrepareArch22
