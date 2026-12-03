// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include "chunk32_bwd_local.h"

namespace KcpReverse32 {

struct ReplayInputs {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR gate;
    GM_ADDR alpha;
    GM_ADDR bias;
    float scale;
    float lower;
    bool fp32Gate;
};

struct ReplayOutputs {
    GM_ADDR gk;
    GM_ADDR w;
    GM_ADDR qg;
    GM_ADDR kg;
    GM_ADDR z;
    GM_ADDR h;
};

#if defined(__DAV_C310_VEC__)
namespace Replay {
using namespace LocalGrad;

constexpr uint32_t kScalar = 8 * kPanelBytes;
constexpr uint32_t kBetaRows = kScalar + 32;
constexpr uint32_t kBiasCols = kBetaRows + kChunk * sizeof(float);

template<typename Gate>
__aicore__ inline void Factors(const ReplayInputs& raw, const Inputs& io, const ReplayOutputs& out,
    const Scratch& tmp, uint64_t token, uint32_t head, uint16_t rows, uint32_t lane)
{
    const uint32_t col = lane * kColumns;
    const uint64_t bf16 = token * kDim * sizeof(bfloat16_t);
    LoadPanel<Gate>(0, raw.gate + token * kDim * sizeof(Gate), rows, col);
    LoadPanel<bfloat16_t>(kPanelBytes, raw.q + bf16, rows, col);
    LoadPanel<bfloat16_t>(2 * kPanelBytes, raw.k + bf16, rows, col);
    auto betaRows = Local<float>(kBetaRows, kChunk);
    auto biasCols = Local<float>(kBiasCols, kColumns);
    LoadScalars(Local<float>(kScalar, kGradAlphaLane), raw.alpha + head * sizeof(float), 1);
    LoadScalars(betaRows, io.betaEff + token * sizeof(float), rows);
    if (raw.bias) {
        DataCopy(biasCols, Gm<float>(raw.bias)[head * kDim + col], kColumns);
    } else {
        Duplicate(biasCols, 0.0f, kColumns);
    }
    PipeBarrier<PIPE_ALL>();
    auto* gate = UbFloat(0);
    auto* q = UbFloat(kPanelBytes);
    auto* k = UbFloat(2 * kPanelBytes);
    auto* wrhs = UbFloat(4 * kPanelBytes);
    auto* kplus = UbFloat(5 * kPanelBytes);
    auto* kg = UbFloat(6 * kPanelBytes);
    auto* beta = UbFloat(kBetaRows);
    auto* bias = UbFloat(kBiasCols);
    auto* aLog = UbFloat(kScalar);
    __VEC_SCOPE__ {
        using namespace AscendC::MicroAPI;
        auto mask = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> alpha, intercept, one, prefix, zeros;
        DataCopy<float, LoadDist::DIST_BRC_B32>(alpha, aLog);
        Exp(alpha, alpha, mask);
        DataCopy(intercept, bias);
        Duplicate(prefix, 0.0f, mask);
        Duplicate(zeros, 0.0f, mask);
        Duplicate(one, 1.0f, mask);
        for (uint16_t row = 0; row < rows; ++row) {
            const uint32_t at = row * kColumns;
            RegTensor<float> g, b, key, query, decay;
            DataCopy(g, gate + at);
            Add(g, g, intercept, mask);
            Mul(g, g, alpha, mask);
            Muls(g, g, -1.0f, mask);
            Exp(g, g, mask);
            Add(g, g, one, mask);
            Div(g, one, g, mask);
            Muls(g, g, raw.lower, mask);
            Add(prefix, prefix, g, mask);
            DataCopy(gate + at, prefix, mask);
            Exp(decay, prefix, mask);
            DataCopy<float, LoadDist::DIST_BRC_B32>(b, beta + row);
            DataCopy(key, k + at);
            Mul(key, key, decay, mask);
            DataCopy(kplus + at, key, mask);
            Mul(key, key, b, mask);
            DataCopy(wrhs + at, key, mask);
            DataCopy(query, q + at);
            Mul(query, query, decay, mask);
            Muls(query, query, raw.scale, mask);
            DataCopy(q + at, query, mask);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t row = 0; row < rows; ++row) {
            const uint32_t at = row * kColumns;
            RegTensor<float> g, key;
            DataCopy(g, gate + at);
            Sub(g, prefix, g, mask);
            Exp(g, g, mask);
            DataCopy(key, k + at);
            Mul(key, key, g, mask);
            DataCopy(kg + at, key, mask);
        }
        for (uint16_t row = rows; row < kChunk; ++row) {
            const uint32_t at = row * kColumns;
            DataCopy(wrhs + at, zeros, mask);
            DataCopy(kplus + at, zeros, mask);
        }
    }
    PipeBarrier<PIPE_ALL>();
    StorePanel<float>(out.gk + token * kDim * sizeof(float), 0, rows, col);
    StorePanel<bfloat16_t>(out.qg + bf16, kPanelBytes, rows, col);
    PipeBarrier<PIPE_ALL>();
    StorePanel<bfloat16_t>(out.kg + bf16, 6 * kPanelBytes, rows, col);
    PipeBarrier<PIPE_ALL>();
    StorePanel<bfloat16_t>(tmp.qgT, 4 * kPanelBytes, kChunk, col);
    PipeBarrier<PIPE_ALL>();
    StorePanel<bfloat16_t>(tmp.kg, 5 * kPanelBytes, kChunk, col);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void PackValueRhs(const Scratch& tmp, GM_ADDR v, GM_ADDR betaEff, uint16_t valid, uint32_t lane)
{
    constexpr uint32_t elems = kTile * kDim;
    auto rhs = Local<bfloat16_t>(kBf16Hi, elems);
    Duplicate(rhs.ReinterpretCast<uint16_t>(), uint16_t{0}, elems);
    PipeBarrier<PIPE_ALL>();
    const uint32_t offset = lane * elems;
    if (valid) {
        constexpr uint32_t rowBufferBytes = elems * sizeof(bfloat16_t);
        constexpr uint32_t betaOffset = kBf16Hi + 3 * rowBufferBytes;
        auto raw = Local<bfloat16_t>(kBf16Hi + rowBufferBytes, elems);
        auto score = Local<bfloat16_t>(kBf16Hi + 2 * rowBufferBytes, elems);
        auto beta32 = Local<float>(betaOffset, kTile);
        auto beta16 = Local<bfloat16_t>(betaOffset + kTile * sizeof(float), kTile);
        DataCopy(raw, Gm<bfloat16_t>(v), valid * kDim);
        DataCopy(score, Gm<bfloat16_t>(tmp.dz)[offset], valid * kDim);
        LoadScalars(beta32, betaEff, valid);
        PipeBarrier<PIPE_ALL>();
        Cast(beta16, beta32, RoundMode::CAST_RINT, kTile);
        Cast(Local<float>(kFloat0, elems), raw, RoundMode::CAST_NONE, valid * kDim);
        Cast(Local<float>(kFloat1, elems), score, RoundMode::CAST_NONE, valid * kDim);
        PipeBarrier<PIPE_V>();
        Cast(beta32, beta16, RoundMode::CAST_NONE, kTile);
        PipeBarrier<PIPE_V>();
        auto* value = UbFloat(kFloat0);
        auto* projected = UbFloat(kFloat1);
        auto* beta = reinterpret_cast<__ubuf__ float*>(beta32.GetPhyAddr());
        __VEC_SCOPE__ {
            using namespace AscendC::MicroAPI;
            auto mask = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t row = 0; row < valid; ++row) {
                RegTensor<float> betaRow;
                DataCopy<float, LoadDist::DIST_BRC_B32>(betaRow, beta + row);
                for (uint16_t col = 0; col < kDim; col += kColumns) {
                    const uint32_t at = row * kDim + col;
                    RegTensor<float> vRow, kState;
                    DataCopy(vRow, value + at);
                    DataCopy(kState, projected + at);
                    Sub(vRow, vRow, kState, mask);
                    Mul(vRow, vRow, betaRow, mask);
                    DataCopy(value + at, vRow, mask);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        Cast(rhs, Local<float>(kFloat0, elems), RoundMode::CAST_RINT, valid * kDim);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(Gm<bfloat16_t>(tmp.kg)[offset], rhs, elems);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void StoreChunkRows(GM_ADDR output, GM_ADDR source, uint16_t valid)
{
    if (valid == 0) {
        return;
    }
    const uint32_t elems = valid * kDim;
    auto buffer = Local<bfloat16_t>(kFloat0, elems);
    DataCopy(buffer, Gm<bfloat16_t>(source), elems);
    PipeBarrier<PIPE_ALL>();
    DataCopy(Gm<bfloat16_t>(output), buffer, elems);
    PipeBarrier<PIPE_ALL>();
}
} // namespace Replay

__aicore__ inline void Reconstruct(const SegmentHead& task, const Scratch& tmp, const ReplayInputs& raw,
    const Inputs& io, const ReplayOutputs& out, GM_ADDR initial, GM_ADDR state, uint32_t lane)
{
    constexpr uint32_t halfBytes = kHalfStateElems * sizeof(float);
    constexpr uint32_t halfBf16 = kHalfStateElems * sizeof(bfloat16_t);
    GM_ADDR halfState = state + lane * halfBytes;
    InitState(halfState, initial ? initial + lane * halfBytes : nullptr);
    const uint32_t firstRow = lane * kTile;
    for (uint32_t first = task.begin, chunk = 0; first < task.end; first += kChunk, ++chunk) {
        const uint16_t rows = task.end - first < kChunk ? task.end - first : kChunk;
        const uint16_t valid = rows > firstRow ? (rows - firstRow < kTile ? rows - firstRow : kTile) : 0;
        const uint64_t token = uint64_t{task.head} * task.tokens + first;
        const uint64_t localToken = token + (valid ? firstRow : 0);
        const uint64_t valueOffset = localToken * kDim * sizeof(bfloat16_t);
        if (raw.fp32Gate) {
            Replay::Factors<float>(raw, io, out, tmp, token, task.head, rows, lane);
        } else {
            Replay::Factors<bfloat16_t>(raw, io, out, tmp, token, task.head, rows, lane);
        }
        PackRows<kChunk>(tmp.akkT + firstRow * kChunk * sizeof(bfloat16_t),
                        io.akk + localToken * kChunk * sizeof(bfloat16_t), valid, kChunk);
        auto entry = Local<float>(kFloat0, kHalfStateElems);
        auto shadow = Local<bfloat16_t>(kBf16Hi, kHalfStateElems);
        DataCopy(entry, Gm<float>(halfState), kHalfStateElems);
        PipeBarrier<PIPE_ALL>();
        Cast(shadow, entry, RoundMode::CAST_RINT, kHalfStateElems);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Gm<bfloat16_t>(tmp.stateHi + lane * halfBf16), shadow, kHalfStateElems);
        DataCopy(Gm<bfloat16_t>(out.h + uint64_t{chunk} * task.heads * kStateBytes + lane * halfBf16),
                 shadow, kHalfStateElems);
        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<4, PIPE_MTE3>(kPacked);
        CrossCoreWaitFlag<4, PIPE_MTE2>(kDzReady);
        const uint32_t halfTileBytes = firstRow * kDim * sizeof(bfloat16_t);
        Replay::StoreChunkRows(out.w + valueOffset, tmp.wT + halfTileBytes, valid);
        Replay::PackValueRhs(tmp, raw.v + valueOffset, io.betaEff + localToken * sizeof(float), valid, lane);
        PackTranspose<kDim>(tmp.dzHi, out.kg + valueOffset, valid, firstRow);
        CrossCoreSetFlag<4, PIPE_MTE3>(kDzSplit);
        CrossCoreWaitFlag<4, PIPE_MTE2>(kNextReady);
        Replay::StoreChunkRows(out.z + valueOffset, tmp.dO + halfTileBytes, valid);
        const uint64_t tail = (token + rows - 1) * kDim + lane * LocalGrad::kColumns;
        // Forward casts the entry to BF16 before both the projection and the
        // decayed-state update. Use the same entry for these two consumers.
        CombineState<bfloat16_t>(halfState, tmp.stateHi + lane * halfBf16, tmp.next + lane * halfBytes,
                                 out.gk + tail * sizeof(float));
    }
}
#endif
} // namespace KcpReverse32
