// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chunk_preprocess.h"

namespace KcpScoresArch22 {
using namespace AscendC;
using KcpPreprocess::kChunk32;
using KcpPreprocess::kDim;

constexpr uint32_t kBand = 16;
constexpr uint32_t kPair = 2 * kChunk32;
constexpr uint32_t kBanks = 2;
constexpr uint32_t kPanel = kBand * kDim * sizeof(bfloat16_t);
constexpr uint32_t kRawBand = 2 * kBand * kChunk32;
constexpr uint32_t kPrepareBytes =
    kChunk32 * (2 * kDim * sizeof(bfloat16_t) + (kDim + KcpPreprocess::kBetaStride) * sizeof(float));
constexpr uint32_t kPayloadBytes = 7 * kPanel;
constexpr uint32_t kLaneBytes = kPrepareBytes + kPayloadBytes + 2 * kRawBand * sizeof(float);
constexpr uint32_t kGroupBytes = 2 * kBanks * kLaneBytes;
constexpr uint16_t kFactorsReady = 0;
constexpr uint16_t kScoresReady = 2;

struct Lane {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR g;
    GM_ADDR beta;
    GM_ADDR payload;
    GM_ADDR raw;
};

struct Input {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR g;
    GM_ADDR beta;
    GM_ADDR aLog;
    GM_ADDR bias;
    uint32_t gateFlags = 3;
    const uint64_t (*strides)[3] = nullptr;
    float lowerBound = -5.0f;
};

struct WorkRange {
    GM_ADDR offsets;
    uint32_t tokens;
    uint32_t heads;
    uint32_t groups;
    uint32_t firstTask;
    uint32_t endTask;
    uint32_t firstGroup = 0;
};

__aicore__ inline WorkRange DiagnosticWork(GM_ADDR metadata)
{
    const auto* meta = reinterpret_cast<__gm__ const int32_t*>(metadata);
    return {metadata + 4 * sizeof(int32_t), static_cast<uint32_t>(meta[0]), static_cast<uint32_t>(meta[1]),
            static_cast<uint32_t>(meta[3]), 0, static_cast<uint32_t>(meta[2] * meta[1]), 0};
}

__aicore__ inline Lane GetLane(GM_ADDR workspace, uint32_t owner, uint32_t bank, uint32_t lane,
    uint32_t laneBytes = kLaneBytes)
{
    constexpr uint32_t normalized = kChunk32 * kDim * sizeof(bfloat16_t);
    constexpr uint32_t gate = kChunk32 * kDim * sizeof(float);
    GM_ADDR base = workspace + ((owner * kBanks + bank) * 2 + lane) * laneBytes;
    return {base, base + normalized, base + 2 * normalized, base + 2 * normalized + gate,
            base + kPrepareBytes, base + kPrepareBytes + kPayloadBytes};
}

template<class T>
__aicore__ inline GlobalTensor<T> Gm(GM_ADDR addr)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(addr));
    return tensor;
}

__aicore__ inline uint32_t ActiveRows(uint32_t token, uint32_t end)
{
    if (token >= end) {
        return 0;
    }
    const uint32_t remaining = end - token;
    return remaining < kChunk32 ? remaining : kChunk32;
}

class VectorScores {
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(fp_, 4 * kDim * sizeof(float));
        pipe.InitBuffer(bf_, (kChunk32 + 1) * kDim * sizeof(bfloat16_t));
    }

    template<bool Forward = true>
    __aicore__ inline void Prepare(const Lane& slot, uint32_t rows)
    {
        for (uint32_t first = 0; first < rows; first += kBand) {
            const uint32_t band = first / kBand;
            const uint32_t last = first + kBand < rows ? first + kBand : rows;
            const uint32_t anchor = (first + last) / 2;
            GM_ADDR payload = slot.payload + 3 * band * kPanel;
            if constexpr (Forward) {
                WriteFactor(payload, slot.q, slot.g, anchor, first, last - first, kBand, false);
            }
            WriteFactor(payload + kPanel, slot.k, slot.g, anchor, first, last - first, kBand, false);
            WriteFactor(payload + 2 * kPanel, slot.k, slot.g, anchor, 0, last, first + kBand, true);
        }
    }

    __aicore__ inline void CopyMasked(const Lane& slot, GM_ADDR qk, GM_ADDR kk, uint64_t base, uint32_t rows)
    {
        auto raw = Gm<float>(slot.raw);
        auto qkOut = Gm<float>(qk);
        auto kkOut = Gm<float>(kk);
        auto queries = fp_.Get<float>();
        auto keys = queries[kChunk32];
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t offset = (row / kBand) * kRawBand + (row % kBand) * kChunk32;
            DataCopy(queries, raw[offset], kChunk32);
            DataCopy(keys, raw[offset + kBand * kChunk32], kChunk32);
            PipeBarrier<PIPE_ALL>();
            keys.SetValue(row, 0.0f);
            for (uint32_t col = row + 1; col < kChunk32; ++col) {
                queries.SetValue(col, 0.0f);
                keys.SetValue(col, 0.0f);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(qkOut[(base + row) * kChunk32], queries, kChunk32);
            DataCopy(kkOut[(base + row) * kChunk32], keys, kChunk32);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    __aicore__ inline void WriteFactor(GM_ADDR dst, GM_ADDR operand, GM_ADDR gate, uint32_t anchor,
        uint32_t first, uint32_t rows, uint32_t padded, bool right)
    {
        auto source = Gm<bfloat16_t>(operand);
        auto gates = Gm<float>(gate);
        auto factor = fp_.Get<float>();
        auto value = factor[kDim];
        auto current = factor[2 * kDim];
        auto origin = factor[3 * kDim];
        auto packed = bf_.Get<bfloat16_t>();
        auto input = packed[kChunk32 * kDim];
        DataCopy(origin, gates[anchor * kDim], kDim);
        Duplicate(packed.ReinterpretCast<uint16_t>(), uint16_t{0}, padded * kDim);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t offset = (first + row) * kDim;
            DataCopy(input, source[offset], kDim);
            DataCopy(current, gates[offset], kDim);
            PipeBarrier<PIPE_ALL>();
            if (right) {
                Sub(factor, origin, current, kDim);
            } else {
                Sub(factor, current, origin, kDim);
            }
            Cast(value, input, RoundMode::CAST_NONE, kDim);
            PipeBarrier<PIPE_V>();
            Muls(factor, factor, 0.6931471805599453f, kDim);
            PipeBarrier<PIPE_V>();
            Exp(factor, factor, kDim);
            PipeBarrier<PIPE_V>();
            Mul(value, value, factor, kDim);
            PipeBarrier<PIPE_V>();
            Cast(packed[row * kDim], value, RoundMode::CAST_RINT, kDim);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(Gm<bfloat16_t>(dst), packed, padded * kDim);
        PipeBarrier<PIPE_ALL>();
    }

    TBuf<TPosition::VECCALC> fp_, bf_;
};

class CubeScores {
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(a1_, 2 * kPanel);
        pipe.InitBuffer(b1_, 2 * kPanel);
        pipe.InitBuffer(a2_, 2 * kPanel);
        pipe.InitBuffer(b2_, 2 * kPanel);
        pipe.InitBuffer(c_, kRawBand * sizeof(float));
    }

    template<bool Forward>
    __aicore__ inline void Run(const Lane& slot, uint32_t rows)
    {
        constexpr uint32_t matrixRows = Forward ? 2 * kBand : kBand;
        for (uint32_t first = 0; first < rows; first += kBand) {
            const uint32_t band = first / kBand;
            const uint32_t columns = first + kBand;
            GM_ADDR input = slot.payload + 3 * band * kPanel;
            auto a1 = a1_.Get<bfloat16_t>();
            auto b1 = b1_.Get<bfloat16_t>();
            auto a2 = a2_.Get<bfloat16_t>();
            auto b2 = b2_.Get<bfloat16_t>();
            auto result = c_.Get<float>();
            CopyNz(a1, input + (Forward ? 0 : kPanel), matrixRows);
            CopyNz(b1, input + 2 * kPanel, columns);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            LoadData2DParams loadA{};
            loadA.repeatTimes = kDim / kBand;
            loadA.srcStride = matrixRows / kBand;
            LoadData(a2, a1, loadA);
            if constexpr (Forward) {
                LoadData(a2[(kDim / kBand) * kBand * kBand], a1[kBand * kBand], loadA);
            }
            LoadData2DParams loadB{};
            loadB.repeatTimes = (kDim / kBand) * (columns / kBand);
            loadB.srcStride = 1;
            LoadData(b2, b1, loadB);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mm{};
            mm.m = matrixRows;
            mm.n = columns;
            mm.k = kDim;
            mm.cmatrixInitVal = true;
            Mmad(result, a2, b2, mm);
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            auto fix = FixpipeParamsV220(columns, matrixRows, matrixRows, kChunk32, false);
            fix.quantPre = QuantMode_t::NoQuant;
            const uint32_t offset = band * kRawBand + (Forward ? 0 : kBand * kChunk32);
            Fixpipe<float, float, CFG_ROW_MAJOR>(Gm<float>(slot.raw)[offset], result, fix);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    __aicore__ inline void CopyNz(LocalTensor<bfloat16_t> dst, GM_ADDR src, uint32_t rows)
    {
        Nd2NzParams copy{};
        copy.ndNum = 1;
        copy.nValue = rows;
        copy.dValue = kDim;
        copy.srcDValue = kDim;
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

struct VectorTaskHooks {
    __aicore__ inline void Begin(uint32_t, uint32_t) {}
    __aicore__ inline void End(uint32_t) {}
};

struct CaptureScores : VectorTaskHooks {
    static constexpr uint32_t kLaneStride = kLaneBytes;
    static constexpr bool kForward = true;
    GM_ADDR qk;
    GM_ADDR kk;

    __aicore__ inline CaptureScores(GM_ADDR qk, GM_ADDR kk) : qk(qk), kk(kk) {}
    __aicore__ inline void Init(TPipe&) {}

    __aicore__ inline void Run(VectorScores& score, GM_ADDR workspace, uint32_t owner, uint32_t lane,
        uint32_t bank, uint32_t start, uint32_t end, uint64_t headBase)
    {
        const uint32_t token = start + lane * kChunk32;
        score.CopyMasked(GetLane(workspace, owner, bank, lane), qk, kk, headBase + token, ActiveRows(token, end));
    }
};

struct ScoresOnly {
    static constexpr uint32_t kLaneStride = kLaneBytes;
    static constexpr bool kForward = true;

    __aicore__ inline void Init(TPipe&) {}
    __aicore__ inline void Run(GM_ADDR, uint32_t, uint32_t, uint32_t, uint32_t) {}
};

template<class Consumer>
__aicore__ inline void FinishPair(
    VectorScores& score, Consumer& consumer, GM_ADDR workspace,
    uint32_t owner, uint32_t lane, uint32_t pair, uint32_t first, uint32_t end, uint64_t headBase)
{
    const uint32_t bank = pair % kBanks;
    CrossCoreWaitFlag<2, PIPE_MTE2>(kScoresReady + bank);
    consumer.Run(score, workspace, owner, lane, bank, first + pair * kPair, end, headBase);
}

template<class Consumer>
__aicore__ inline void RunVector(const Input& input, const WorkRange& work, GM_ADDR workspace, Consumer& consumer)
{
    const auto* offsets = reinterpret_cast<__gm__ const int32_t*>(work.offsets);
    const uint32_t owner = GetBlockIdx() / GetSubBlockNum() - work.firstGroup, lane = GetSubBlockIdx();
    TPipe pipe;
    KcpPreprocess::Stage0 prep;
    VectorScores score;
    prep.Init(pipe);
    score.Init(pipe);
    consumer.Init(pipe);
    for (uint32_t task = work.firstTask + owner; task < work.endTask; task += work.groups) {
        const uint32_t head = task % work.heads, segment = task / work.heads;
        const uint64_t headBase = static_cast<uint64_t>(head) * work.tokens;
        const uint32_t first = offsets[segment], end = offsets[segment + 1];
        const uint32_t pairs = (end - first + kPair - 1) / kPair;
        consumer.Begin(owner, task);
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            if (pair >= kBanks) {
                FinishPair(score, consumer, workspace, owner, lane, pair - kBanks, first, end, headBase);
            }
            const uint32_t bank = pair % kBanks;
            const uint32_t token = first + pair * kPair + lane * kChunk32;
            const uint32_t rows = ActiveRows(token, end);
            if (rows != 0) {
                const auto slot = GetLane(workspace, owner, bank, lane, Consumer::kLaneStride);
                prep.Bind({input.q, input.k, input.g, input.beta, input.aLog, input.bias,
                           slot.q, slot.k, slot.g, slot.beta}, Consumer::kForward, input.gateFlags, input.lowerBound);
                using KcpPreprocess::ResolveRows;
                prep.PrepareRows<true>(
                    ResolveRows(input.strides, 0, head, token, work.tokens, kDim),
                    ResolveRows(input.strides, 1, head, token, work.tokens, kDim),
                    ResolveRows(input.strides, 3, head, token, work.tokens, kDim),
                    ResolveRows(input.strides, 4, head, token, work.tokens, 1),
                    0, rows, head, lane, Consumer::kForward);
                score.Prepare<Consumer::kForward>(slot, rows);
            }
            CrossCoreSetFlag<2, PIPE_MTE3>(kFactorsReady + bank);
        }
        for (uint32_t pair = pairs > kBanks ? pairs - kBanks : 0; pair < pairs; ++pair) {
            FinishPair(score, consumer, workspace, owner, lane, pair, first, end, headBase);
        }
        consumer.End(task);
    }
}

template<class Consumer>
__aicore__ inline void RunCube(const WorkRange& work, GM_ADDR workspace, Consumer& consumer)
{
    const auto* offsets = reinterpret_cast<__gm__ const int32_t*>(work.offsets);
    const uint32_t owner = GetBlockIdx() - work.firstGroup;
    TPipe pipe;
    CubeScores score;
    score.Init(pipe);
    consumer.Init(pipe);
    for (uint32_t task = work.firstTask + owner; task < work.endTask; task += work.groups) {
        const uint32_t segment = task / work.heads;
        const uint32_t first = offsets[segment], end = offsets[segment + 1];
        for (uint32_t token = first, pair = 0; token < end; token += kPair, ++pair) {
            const uint32_t bank = pair % kBanks;
            CrossCoreWaitFlag<2, PIPE_MTE2>(kFactorsReady + bank);
            for (uint32_t lane = 0; lane < 2; ++lane) {
                score.Run<Consumer::kForward>(GetLane(workspace, owner, bank, lane, Consumer::kLaneStride),
                                             ActiveRows(token + lane * kChunk32, end));
            }
            CrossCoreSetFlag<2, PIPE_FIX>(kScoresReady + bank);
            consumer.Run(workspace, owner, bank, token, end);
        }
    }
}
} // namespace KcpScoresArch22
