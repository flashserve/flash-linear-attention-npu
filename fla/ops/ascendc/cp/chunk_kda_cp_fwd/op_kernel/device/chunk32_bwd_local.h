// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "chunk32_bwd_state.h"

namespace KcpReverse32 {

struct LocalGradInputs {
    GM_ADDR qHat;
    GM_ADDR kHat;
    GM_ADDR qRstd;
    GM_ADDR kRstd;
    GM_ADDR qg;
    GM_ADDR kg;
    GM_ADDR gk;
    GM_ADDR v;
    GM_ADDR gate;
    GM_ADDR betaEff;
    GM_ADDR aLog;
    GM_ADDR bias;
};

struct LocalGradOutputs {
    GM_ADDR dQuery;
    GM_ADDR dKey;
    GM_ADDR dGate;
    GM_ADDR dBeta;
    GM_ADDR dAlphaPart; // Two aligned scalar slots, one per AIV.
    GM_ADDR dBiasPart;  // Optional contiguous 128-element reduction.
};

struct LocalGradExchange {
    GM_ADDR dQueryHat;
    GM_ADDR dKeyHat;
    GM_ADDR dBetaPart;
};

constexpr uint32_t kGradExchangeBytes = 2 * kChunk * (kDim + 1) * sizeof(float);
constexpr uint32_t kGradAlphaLane = 8;
constexpr uint32_t kGradPartialFloats = 2 * kGradAlphaLane + kDim;
constexpr uint16_t kGradProductsReady = 9; // AIC -> AIV
constexpr uint16_t kGradColumnsReady = 6; // AIV -> AIC
constexpr uint16_t kGradRowsReady = 12; // AIC -> AIV

__aicore__ inline LocalGradExchange GetLocalGradExchange(GM_ADDR memory)
{
    constexpr uint32_t matrixBytes = kChunkElems * sizeof(float);
    return {memory, memory + matrixBytes, memory + 2 * matrixBytes};
}

#if defined(__DAV_C310_VEC__)
namespace LocalGrad {
constexpr uint16_t kColumns = kDim / 2;
constexpr uint32_t kPanelElems = kChunk * kColumns;
constexpr uint32_t kPanelBytes = kPanelElems * sizeof(float);
constexpr uint32_t kTileBytes = kChunk * kChunk * sizeof(float);
constexpr uint32_t kMatrixQk = 14 * kPanelBytes;
constexpr uint32_t kMatrixKk = kMatrixQk + kTileBytes;
constexpr uint32_t kCopyBf16 = kMatrixKk + kTileBytes;
constexpr uint32_t kSmall = kCopyBf16 + kPanelElems * sizeof(bfloat16_t);
constexpr uint32_t kGateTail = kSmall;
constexpr uint32_t kBias = kGateTail + kColumns * sizeof(float);
constexpr uint32_t kDBias = kBias + kColumns * sizeof(float);
constexpr uint32_t kBeta = kDBias + kColumns * sizeof(float);
constexpr uint32_t kDBeta = kBeta + kChunk * sizeof(float);
constexpr uint32_t kAlpha = kDBeta + kChunk * sizeof(float);
constexpr uint32_t kDAlpha = kAlpha + kGradAlphaLane * sizeof(float);
static_assert(kDAlpha + kGradAlphaLane * sizeof(float) <= 128 * 1024);

constexpr uint16_t kRowsPerLane = kChunk / 2;
constexpr uint32_t kNormHat = 0;
constexpr uint32_t kNormGrad = kPanelBytes;
constexpr uint32_t kNormBf16 = 2 * kPanelBytes;
constexpr uint32_t kNormRstd = kNormBf16 + kPanelElems * sizeof(bfloat16_t);
constexpr uint32_t kNormDot = kNormRstd + kRowsPerLane * sizeof(float);
constexpr uint32_t kBetaLeft = 0;
constexpr uint32_t kBetaRight = kBetaLeft + kRowsPerLane * sizeof(float);
constexpr uint32_t kBetaEff = kBetaRight + kRowsPerLane * sizeof(float);
constexpr uint32_t kBetaCast = kBetaEff + kRowsPerLane * sizeof(float);

struct Panel {
    __ubuf__ float* qHat;
    __ubuf__ float* kHat;
    __ubuf__ float* qg;
    __ubuf__ float* kg;
    __ubuf__ float* gk;
    __ubuf__ float* v;
    __ubuf__ float* gate;
    __ubuf__ float* dQg;
    __ubuf__ float* dKg;
    __ubuf__ float* dKeyRhs;
    __ubuf__ float* negRhs;
    __ubuf__ float* dQueryHat;
    __ubuf__ float* dKeyHat;
    __ubuf__ float* dGate;
};

__aicore__ inline __ubuf__ float* UbFloat(uint32_t bytes)
{
    return reinterpret_cast<__ubuf__ float*>(Local<float>(bytes, 1).GetPhyAddr());
}

template<typename T>
__aicore__ inline void LoadPanel(uint32_t ub, GM_ADDR gm, uint16_t rows, uint32_t column)
{
    constexpr uint16_t blocks = kColumns * sizeof(T) / 32;
    auto source = Gm<T>(gm)[column];
    if constexpr (sizeof(T) == sizeof(float)) {
        DataCopy(Local<T>(ub, kPanelElems), source, DataCopyParams{rows, blocks, blocks, 0});
    } else {
        auto bf16 = Local<T>(kCopyBf16, kPanelElems);
        DataCopy(bf16, source, DataCopyParams{rows, blocks, blocks, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(Local<float>(ub, kPanelElems), bf16, RoundMode::CAST_NONE, rows * kColumns);
        // The next panel's MTE2 load can overwrite this shared BF16 slot.
        PipeBarrier<PIPE_ALL>();
    }
}

template<typename T>
__aicore__ inline void StorePanel(GM_ADDR gm, uint32_t ub, uint16_t rows, uint32_t column)
{
    constexpr uint16_t blocks = kColumns * sizeof(T) / 32;
    auto dest = Gm<T>(gm)[column];
    auto source = Local<float>(ub, kPanelElems);
    if constexpr (sizeof(T) == sizeof(float)) {
        DataCopy(dest, source, DataCopyParams{rows, blocks, 0, blocks});
    } else {
        auto bf16 = Local<T>(kCopyBf16, kPanelElems);
        Cast(bf16, source, RoundMode::CAST_RINT, rows * kColumns);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dest, bf16, DataCopyParams{rows, blocks, 0, blocks});
    }
}

template<typename T>
__aicore__ inline void LoadScalars(LocalTensor<T> dest, GM_ADDR gm, uint32_t count)
{
    DataCopyPad(dest, Gm<T>(gm), DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0},
                DataCopyPadExtParams<T>{false, 0, 0, 0});
}

template<typename T>
__aicore__ inline void StoreScalars(GM_ADDR gm, LocalTensor<T> src, uint16_t count)
{
    DataCopyPad(Gm<T>(gm), src, DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0});
}

__aicore__ inline void PrepareStateGateGrad(GM_ADDR h, GM_ADDR dh, uint32_t column, bool fp32Entry)
{
    constexpr uint32_t elems = kDim * kColumns;
    constexpr uint32_t dhUb = elems * sizeof(float);
    constexpr uint32_t bf16Ub = 2 * dhUb;
    auto state = Local<float>(0, elems);
    auto adjoint = Local<float>(dhUb, elems);
    auto bf16 = Local<bfloat16_t>(bf16Ub, elems);
    if (fp32Entry) {
        DataCopy(state, Gm<float>(h)[column * kDim], elems);
    } else {
        DataCopy(bf16, Gm<bfloat16_t>(h)[column * kDim], elems);
    }
    DataCopy(adjoint, Gm<float>(dh)[column * kDim], elems);
    PipeBarrier<PIPE_ALL>();
    if (!fp32Entry) {
        Cast(state, bf16, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
    }
    auto* hUb = UbFloat(0);
    auto* gradUb = UbFloat(dhUb);
    auto* terminal = UbFloat(kGateTail);
    __VEC_SCOPE__ {
        using namespace AscendC::MicroAPI;
        auto mask = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t r = 0; r < kColumns; ++r) {
            const uint32_t at = r * kDim;
            RegTensor<float> h0, h1, d0, d1, sum;
            DataCopy(h0, hUb + at);
            DataCopy(h1, hUb + at + kColumns);
            DataCopy(d0, gradUb + at);
            DataCopy(d1, gradUb + at + kColumns);
            Mul(h0, h0, d0, mask);
            Mul(h1, h1, d1, mask);
            Add(h0, h0, h1, mask);
            ReduceSum(sum, h0, mask);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(terminal + r, sum, mask);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;

// Derivatives of inclusive QK and strict KKT scores for a row's left operands.
__simd_callee__ inline void AccumulateRow(RegTensor<float>& dq, RegTensor<float>& dk, RegTensor<float>& dg,
    RegTensor<float>& db, RegTensor<float>& qi, RegTensor<float>& ki, RegTensor<float>& gi,
    RegTensor<float>& beta, const Panel& p, __ubuf__ float* da, __ubuf__ float* dl,
    uint16_t i, float scale, MaskReg& mask)
{
    using namespace AscendC::MicroAPI;
    const uint32_t scores = i * kChunk;
    for (uint16_t j = 0; j <= i; ++j) {
        const uint32_t at = j * kColumns;
        RegTensor<float> decayedKey, decay, qk, kk, term;
        DataCopy(decayedKey, p.kHat + at);
        DataCopy(decay, p.gk + at);
        Sub(decay, gi, decay, mask);
        Exp(decay, decay, mask);
        Mul(decayedKey, decayedKey, decay, mask);
        DataCopy<float, LoadDist::DIST_BRC_B32>(qk, da + scores + j);
        Muls(qk, qk, scale, mask);
        Mul(term, qk, decayedKey, mask);
        Add(dq, dq, term, mask);
        if (j < i) {
            Mul(term, term, qi, mask);
            Add(dg, dg, term, mask);
            DataCopy<float, LoadDist::DIST_BRC_B32>(kk, dl + scores + j);
            Mul(term, kk, decayedKey, mask);
            Mul(kk, term, ki, mask);
            Add(db, db, kk, mask);
            Mul(term, term, beta, mask);
            Add(dk, dk, term, mask);
            Mul(term, term, ki, mask);
            Add(dg, dg, term, mask);
        }
    }
}

// Derivatives from all rows whose right operand is the current K row.
__simd_callee__ inline void AccumulateColumn(RegTensor<float>& dk, RegTensor<float>& dg,
    RegTensor<float>& ki, RegTensor<float>& gi, const Panel& p, __ubuf__ float* da, __ubuf__ float* dl,
    __ubuf__ float* beta, uint16_t i, uint16_t rows, float scale, MaskReg& mask)
{
    using namespace AscendC::MicroAPI;
    for (uint16_t j = i; j < rows; ++j) {
        const uint32_t at = j * kColumns;
        const uint32_t score = j * kChunk + i;
        RegTensor<float> decay, term, qj, kj, kk, factor;
        DataCopy(qj, p.qHat + at);
        DataCopy<float, LoadDist::DIST_BRC_B32>(factor, da + score);
        Muls(factor, factor, scale, mask);
        Mul(term, qj, factor, mask);
        if (j != i) {
            DataCopy(kj, p.kHat + at);
            DataCopy<float, LoadDist::DIST_BRC_B32>(kk, dl + score);
            DataCopy<float, LoadDist::DIST_BRC_B32>(factor, beta + j);
            Mul(kk, kk, factor, mask);
            Mul(kj, kj, kk, mask);
            Add(term, term, kj, mask);
        }
        DataCopy(decay, p.gk + at);
        Sub(decay, decay, gi, mask);
        Exp(decay, decay, mask);
        Mul(term, term, decay, mask);
        Add(dk, dk, term, mask);
        if (j != i) {
            Mul(term, term, ki, mask);
            Sub(dg, dg, term, mask);
        }
    }
}

template<typename GateT>
__aicore__ inline void Accumulate(const LocalGradInputs& in, const LocalGradOutputs& out,
    const LocalGradProducts& cube, const LocalGradExchange& exchange, GM_ADDR h, GM_ADDR dh,
    GM_ADDR negRhs, uint16_t rows, float scale, float lowerBound, uint32_t lane, bool fp32Entry = false)
{
    const uint32_t column = lane * kColumns;
    PrepareStateGateGrad(h, dh, column, fp32Entry);
    LoadPanel<bfloat16_t>(0, in.qHat, rows, column);
    LoadPanel<bfloat16_t>(kPanelBytes, in.kHat, rows, column);
    LoadPanel<bfloat16_t>(2 * kPanelBytes, in.qg, rows, column);
    LoadPanel<bfloat16_t>(3 * kPanelBytes, in.kg, rows, column);
    LoadPanel<float>(4 * kPanelBytes, in.gk, rows, column);
    LoadPanel<bfloat16_t>(5 * kPanelBytes, in.v, rows, column);
    LoadPanel<GateT>(6 * kPanelBytes, in.gate, rows, column);
    LoadPanel<float>(7 * kPanelBytes, cube.dQg, rows, column);
    LoadPanel<float>(8 * kPanelBytes, cube.dKg, rows, column);
    LoadPanel<float>(9 * kPanelBytes, cube.dKeyRhs, rows, column);
    LoadPanel<float>(10 * kPanelBytes, negRhs, rows, column);
    DataCopy(Local<float>(kMatrixQk, kChunk * kChunk), Gm<float>(cube.dAqk), kChunk * kChunk);
    DataCopy(Local<float>(kMatrixKk, kChunk * kChunk), Gm<float>(cube.dTriangular), kChunk * kChunk);
    LoadScalars(Local<float>(kBeta, kChunk), in.betaEff, rows);
    LoadScalars(Local<float>(kAlpha, kGradAlphaLane), in.aLog, 1);
    auto bias = Local<float>(kBias, kColumns);
    if (in.bias != nullptr) {
        DataCopy(bias, Gm<float>(in.bias)[column], kColumns);
    } else {
        Duplicate(bias, 0.0f, kColumns);
    }
    PipeBarrier<PIPE_ALL>();

    const Panel p{UbFloat(0), UbFloat(kPanelBytes), UbFloat(2 * kPanelBytes), UbFloat(3 * kPanelBytes),
        UbFloat(4 * kPanelBytes), UbFloat(5 * kPanelBytes), UbFloat(6 * kPanelBytes), UbFloat(7 * kPanelBytes),
        UbFloat(8 * kPanelBytes), UbFloat(9 * kPanelBytes), UbFloat(10 * kPanelBytes), UbFloat(11 * kPanelBytes),
        UbFloat(12 * kPanelBytes), UbFloat(13 * kPanelBytes)};
    auto* da = UbFloat(kMatrixQk);
    auto* dl = UbFloat(kMatrixKk);
    auto* stateGate = UbFloat(kGateTail);
    auto* beta = UbFloat(kBeta);
    auto* dBeta = UbFloat(kDBeta);
    auto* biasUb = UbFloat(kBias);
    auto* dBias = UbFloat(kDBias);
    auto* alpha = UbFloat(kAlpha);
    auto* dAlpha = UbFloat(kDAlpha);
    __VEC_SCOPE__ {
        using namespace AscendC::MicroAPI;
        auto mask = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> glast, gateCarry, a, b, aGrad, bGrad, one;
        DataCopy(glast, p.gk + (rows - 1) * kColumns);
        DataCopy(gateCarry, stateGate);
        Exp(a, glast, mask);
        Mul(gateCarry, gateCarry, a, mask);
        for (uint16_t r = 0; r < rows; ++r) {
            RegTensor<float> kg, dkg;
            DataCopy(kg, p.kg + r * kColumns);
            DataCopy(dkg, p.dKg + r * kColumns);
            Mul(kg, kg, dkg, mask);
            Add(gateCarry, gateCarry, kg, mask);
        }
        DataCopy<float, LoadDist::DIST_BRC_B32>(a, alpha);
        Exp(a, a, mask);
        DataCopy(b, biasUb);
        Duplicate(aGrad, 0.0f, mask);
        Duplicate(bGrad, 0.0f, mask);
        Duplicate(one, 1.0f, mask);
        for (uint16_t iter = rows; iter > 0; --iter) {
            const uint16_t i = iter - 1;
            const uint32_t at = i * kColumns;
            RegTensor<float> qi, ki, gi, bi, keyFromStart, fromStart, term;
            RegTensor<float> dq, dk, dg, db, dkg, dbRhs;
            DataCopy(qi, p.qHat + at);
            DataCopy(ki, p.kHat + at);
            DataCopy(gi, p.gk + at);
            DataCopy<float, LoadDist::DIST_BRC_B32>(bi, beta + i);
            Exp(fromStart, gi, mask);
            Mul(keyFromStart, ki, fromStart, mask);
            DataCopy(dbRhs, p.dKeyRhs + at);
            Mul(db, dbRhs, keyFromStart, mask);
            DataCopy(term, p.v + at);
            DataCopy(dq, p.negRhs + at);
            Mul(term, term, dq, mask);
            Sub(db, db, term, mask);

            DataCopy(dq, p.dQg + at);
            DataCopy(term, p.qg + at);
            Mul(dg, dq, term, mask);
            Mul(dq, dq, fromStart, mask);
            Muls(dq, dq, scale, mask);
            Mul(dbRhs, dbRhs, bi, mask);
            Mul(term, dbRhs, keyFromStart, mask);
            Add(dg, dg, term, mask);
            Mul(dk, dbRhs, fromStart, mask);
            DataCopy(dkg, p.dKg + at);
            DataCopy(term, p.kg + at);
            Mul(term, term, dkg, mask);
            Sub(dg, dg, term, mask);
            Sub(term, glast, gi, mask);
            Exp(term, term, mask);
            Mul(term, term, dkg, mask);
            Add(dk, dk, term, mask);

            AccumulateRow(dq, dk, dg, db, qi, ki, gi, bi, p, da, dl, i, scale, mask);
            AccumulateColumn(dk, dg, ki, gi, p, da, dl, beta, i, rows, scale, mask);
            DataCopy(p.dQueryHat + at, dq, mask);
            DataCopy(p.dKeyHat + at, dk, mask);
            ReduceSum(term, db, mask);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dBeta + i, term, mask);

            Add(gateCarry, gateCarry, dg, mask);
            DataCopy(dg, p.gate + at);
            Add(dg, dg, b, mask);
            RegTensor<float> sigmoid;
            Mul(sigmoid, dg, a, mask);
            Muls(sigmoid, sigmoid, -1.0f, mask);
            Exp(sigmoid, sigmoid, mask);
            Adds(sigmoid, sigmoid, 1.0f, mask);
            Div(sigmoid, one, sigmoid, mask);
            Sub(term, one, sigmoid, mask);
            Mul(term, term, sigmoid, mask);
            Mul(term, term, gateCarry, mask);
            Mul(term, term, a, mask);
            Muls(term, term, lowerBound, mask);
            DataCopy(p.dGate + at, term, mask);
            Add(bGrad, bGrad, term, mask);
            Mul(term, term, dg, mask);
            Add(aGrad, aGrad, term, mask);
        }
        DataCopy(dBias, bGrad, mask);
        ReduceSum(aGrad, aGrad, mask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dAlpha, aGrad, mask);
    }
    PipeBarrier<PIPE_ALL>();
    StorePanel<float>(exchange.dQueryHat, 11 * kPanelBytes, rows, column);
    StorePanel<float>(exchange.dKeyHat, 12 * kPanelBytes, rows, column);
    StorePanel<GateT>(out.dGate, 13 * kPanelBytes, rows, column);
    StoreScalars(exchange.dBetaPart + lane * kChunk * sizeof(float), Local<float>(kDBeta, kChunk), rows);
    StoreScalars(out.dAlphaPart + lane * kGradAlphaLane * sizeof(float), Local<float>(kDAlpha, kGradAlphaLane), 1);
    if (out.dBiasPart != nullptr) {
        DataCopy(Gm<float>(out.dBiasPart)[column], Local<float>(kDBias, kColumns), kColumns);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FinishNormalizedRows(
    GM_ADDR hat, GM_ADDR grad, GM_ADDR rstd, GM_ADDR result, uint16_t count)
{
    const uint32_t items = count * kDim;
    auto half = Local<bfloat16_t>(kNormBf16, kPanelElems);
    auto normalized = Local<float>(kNormHat, kPanelElems);
    auto adjoint = Local<float>(kNormGrad, kPanelElems);
    DataCopy(half, Gm<bfloat16_t>(hat), items);
    DataCopy(adjoint, Gm<float>(grad), items);
    LoadScalars(Local<float>(kNormRstd, kRowsPerLane), rstd, count);
    PipeBarrier<PIPE_ALL>();
    Cast(normalized, half, RoundMode::CAST_NONE, items);
    PipeBarrier<PIPE_V>();

    auto* h = UbFloat(kNormHat);
    auto* d = UbFloat(kNormGrad);
    auto* inverse = UbFloat(kNormRstd);
    auto* dot = UbFloat(kNormDot);
    __VEC_SCOPE__ {
        using namespace AscendC::MicroAPI;
        auto mask = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t row = 0; row < count; ++row) {
            const uint32_t at = row * kDim;
            RegTensor<float> h0, h1, d0, d1;
            DataCopy(h0, h + at);
            DataCopy(h1, h + at + kColumns);
            DataCopy(d0, d + at);
            DataCopy(d1, d + at + kColumns);
            Mul(d0, d0, h0, mask);
            Mul(d1, d1, h1, mask);
            Add(d0, d0, d1, mask);
            ReduceSum(d0, d0, mask);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dot + row, d0, mask);
        }
    }
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__ {
        using namespace AscendC::MicroAPI;
        auto mask = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t row = 0; row < count; ++row) {
            const uint32_t at = row * kDim;
            RegTensor<float> projection, inv, h0, h1, d0, d1;
            DataCopy<float, LoadDist::DIST_BRC_B32>(projection, dot + row);
            DataCopy<float, LoadDist::DIST_BRC_B32>(inv, inverse + row);
            DataCopy(h0, h + at);
            DataCopy(h1, h + at + kColumns);
            DataCopy(d0, d + at);
            DataCopy(d1, d + at + kColumns);
            Mul(h0, h0, projection, mask);
            Mul(h1, h1, projection, mask);
            Sub(d0, d0, h0, mask);
            Sub(d1, d1, h1, mask);
            Mul(d0, d0, inv, mask);
            Mul(d1, d1, inv, mask);
            DataCopy(d + at, d0, mask);
            DataCopy(d + at + kColumns, d1, mask);
        }
    }
    PipeBarrier<PIPE_V>();
    Cast(half, adjoint, RoundMode::CAST_RINT, items);
    PipeBarrier<PIPE_ALL>();
    DataCopy(Gm<bfloat16_t>(result), half, items);
    PipeBarrier<PIPE_ALL>();
}

template<typename BetaT>
__aicore__ inline void FinishBetaRows(
    GM_ADDR betaEff, GM_ADDR betaParts, GM_ADDR result, uint16_t first, uint16_t count)
{
    constexpr uint32_t laneBytes = kChunk * sizeof(float);
    const uint32_t offset = first * sizeof(float);
    auto left = Local<float>(kBetaLeft, kRowsPerLane);
    auto right = Local<float>(kBetaRight, kRowsPerLane);
    auto beta = Local<float>(kBetaEff, kRowsPerLane);
    LoadScalars(left, betaParts + offset, count);
    LoadScalars(right, betaParts + laneBytes + offset, count);
    LoadScalars(beta, betaEff + offset, count);
    PipeBarrier<PIPE_ALL>();
    Add(left, left, right, count);
    PipeBarrier<PIPE_V>();
    Muls(right, beta, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Adds(right, right, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Mul(left, left, beta, count);
    PipeBarrier<PIPE_V>();
    Mul(left, left, right, count);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(BetaT) == sizeof(float)) {
        PipeBarrier<PIPE_ALL>();
        StoreScalars(result + first * sizeof(BetaT), left, count);
    } else {
        auto cast = Local<BetaT>(kBetaCast, kRowsPerLane);
        Cast(cast, left, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_ALL>();
        StoreScalars(result + first * sizeof(BetaT), cast, count);
    }
    PipeBarrier<PIPE_ALL>();
}

template<typename BetaT>
__aicore__ inline void FinishRows(const LocalGradInputs& in, const LocalGradOutputs& out,
    const LocalGradExchange& exchange, uint16_t rows, uint32_t lane)
{
    const uint16_t first = lane * kRowsPerLane;
    if (first >= rows) {
        return;
    }
    const uint16_t remaining = rows - first;
    const uint16_t count = remaining < kRowsPerLane ? remaining : kRowsPerLane;
    const uint32_t hatOffset = first * kDim * sizeof(bfloat16_t);
    const uint32_t gradOffset = first * kDim * sizeof(float);
    const uint32_t rstdOffset = first * sizeof(float);
    FinishNormalizedRows(in.qHat + hatOffset, exchange.dQueryHat + gradOffset, in.qRstd + rstdOffset,
                         out.dQuery + hatOffset, count);
    FinishNormalizedRows(in.kHat + hatOffset, exchange.dKeyHat + gradOffset, in.kRstd + rstdOffset,
                         out.dKey + hatOffset, count);
    FinishBetaRows<BetaT>(in.betaEff, exchange.dBetaPart, out.dBeta, first, count);
}
} // namespace LocalGrad
#endif

// Attach the local gradient epilogue to the reverse state sweep. h/z are
// from the real forward, and terminalAdjoint is read before ApplyDecay
// updates it to the next iteration's state.
struct ChunkGradient {
    LocalGradScratch work;
    LocalGradExchange columns;
    LocalGradInputs inputs;
    LocalGradOutputs outputs;
    GM_ADDR h;
    GM_ADDR z;
    float scale;
    float lowerBound;
    bool fp32Gate;
    bool fp32Beta;
    uint32_t stateStride = 1;
    GM_ADDR reduction = nullptr;
    GM_ADDR preciseEntry = nullptr;
    GM_ADDR initial = nullptr;

#if defined(__DAV_C310_CUBE__)
    __aicore__ inline void Exchange(Worker& worker, const Scratch& tmp, uint32_t chunk) const
    {
        if (preciseEntry && chunk != 0) {
            CrossCoreWaitFlag<4, PIPE_MTE2>(kGradOperandsReady);
            CrossCoreWaitFlag<4, PIPE_MTE2>(kGradOperandsReady + 16);
            worker.ForwardEntryUpdate(tmp, preciseEntry);
            CrossCoreSetFlag<4, PIPE_FIX>(kGradProductsReady);
            CrossCoreSetFlag<4, PIPE_FIX>(kGradProductsReady + 16);
        }
        CrossCoreWaitFlag<4, PIPE_MTE2>(kGradOperandsReady);
        CrossCoreWaitFlag<4, PIPE_MTE2>(kGradOperandsReady + 16);
        worker.ComputeLocalGradProducts(work.operands, work.products);
        CrossCoreSetFlag<4, PIPE_FIX>(kGradProductsReady);
        CrossCoreSetFlag<4, PIPE_FIX>(kGradProductsReady + 16);
        CrossCoreWaitFlag<4, PIPE_MTE2>(kGradColumnsReady);
        CrossCoreWaitFlag<4, PIPE_MTE2>(kGradColumnsReady + 16);
        // The row readers need both AIV column stores. Order the FIX
        // notification after the MTE2 waits even though Cube has no GM load here.
        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<4, PIPE_FIX>(kGradRowsReady);
        CrossCoreSetFlag<4, PIPE_FIX>(kGradRowsReady + 16);
    }
#elif defined(__DAV_C310_VEC__)
    __aicore__ inline void Finish(const Scratch& tmp, GM_ADDR terminalAdjoint, uint32_t first,
                                  uint32_t chunk, uint16_t rows, uint32_t lane) const
    {
        const uint64_t bf16Offset = uint64_t{first} * kDim * sizeof(bfloat16_t);
        const uint64_t floatOffset = uint64_t{first} * kDim * sizeof(float);
        const uint64_t gateOffset = fp32Gate ? floatOffset : bf16Offset;
        const uint64_t rowOffset = uint64_t{first} * sizeof(float);
        const uint64_t betaOffset = uint64_t{first} * (fp32Beta ? sizeof(float) : sizeof(bfloat16_t));
        GM_ADDR entry = h + uint64_t{chunk} * stateStride * kStateBytes;
        if (preciseEntry) {
            PrepareEntry(tmp, first, chunk, lane);
            entry = preciseEntry;
        }
        const uint64_t partial = reduction ? 0 : chunk;
        GM_ADDR bias = outputs.dBiasPart ? outputs.dBiasPart + partial * kDim * sizeof(float) : nullptr;
        const LocalGradInputs in{inputs.qHat + bf16Offset, inputs.kHat + bf16Offset, inputs.qRstd + rowOffset,
            inputs.kRstd + rowOffset, inputs.qg + bf16Offset, inputs.kg + bf16Offset, inputs.gk + floatOffset,
            inputs.v + bf16Offset, inputs.gate + gateOffset, inputs.betaEff + rowOffset, inputs.aLog, inputs.bias};
        const LocalGradOutputs out{outputs.dQuery + bf16Offset, outputs.dKey + bf16Offset,
            outputs.dGate + gateOffset, outputs.dBeta + betaOffset,
            outputs.dAlphaPart + partial * 2 * kGradAlphaLane * sizeof(float), bias};
        PackLocalGradOperands(work.operands, entry, z + bf16Offset, tmp.stateHi, tmp.stateLo,
                              tmp.negInputGrad, rows, lane);
        CrossCoreSetFlag<4, PIPE_MTE3>(kGradOperandsReady);
        CrossCoreWaitFlag<4, PIPE_MTE2>(kGradProductsReady);
        if (fp32Gate) {
            LocalGrad::Accumulate<float>(
                in, out, work.products, columns, entry, terminalAdjoint, tmp.negInputGrad, rows, scale, lowerBound,
                lane, preciseEntry != nullptr);
        } else {
            LocalGrad::Accumulate<bfloat16_t>(
                in, out, work.products, columns, entry, terminalAdjoint, tmp.negInputGrad, rows, scale, lowerBound,
                lane, preciseEntry != nullptr);
        }
        CrossCoreSetFlag<4, PIPE_MTE3>(kGradColumnsReady);
        CrossCoreWaitFlag<4, PIPE_MTE2>(kGradRowsReady);
        if (fp32Beta) {
            LocalGrad::FinishRows<float>(in, out, columns, rows, lane);
        } else {
            LocalGrad::FinishRows<bfloat16_t>(in, out, columns, rows, lane);
        }
        if (reduction) {
            AccumulatePart(out, lane);
        }
    }

private:
    __aicore__ inline void PrepareEntry(const Scratch& tmp, uint32_t first, uint32_t chunk, uint32_t lane) const
    {
        GM_ADDR entry = preciseEntry + lane * kHalfStateBytes;
        GM_ADDR initialHalf = initial ? initial + lane * kHalfStateBytes : nullptr;
        if (chunk == 0) {
            InitState(entry, initialHalf);
            return;
        }

        const uint32_t row = lane * kTile;
        const uint64_t prevTokenOffset = uint64_t{first - kChunk + row} * kDim * sizeof(bfloat16_t);
        PackTranspose<kDim>(tmp.wT, inputs.kg + prevTokenOffset, kTile, row);
        PackRows<kDim>(tmp.kg + row * kDim * sizeof(bfloat16_t), z + prevTokenOffset, kTile, kDim);
        CrossCoreSetFlag<4, PIPE_MTE3>(kGradOperandsReady);
        CrossCoreWaitFlag<4, PIPE_MTE2>(kGradProductsReady);

        GM_ADDR gate = inputs.gk + (uint64_t{first - 1} * kDim + lane * kDim / 2) * sizeof(float);
        if (chunk == 1) {
            CombineState<float>(entry, initialHalf, entry, gate);
        } else {
            GM_ADDR previous = h + uint64_t{chunk - 1} * stateStride * kStateBytes +
                               lane * kHalfStateElems * sizeof(bfloat16_t);
            CombineState<bfloat16_t>(entry, previous, entry, gate);
        }
    }

    __aicore__ inline void AccumulatePart(const LocalGradOutputs& out, uint32_t lane) const
    {
        constexpr uint32_t columnsPerLane = kDim / 2;
        const uint32_t alphaOffset = lane * kGradAlphaLane;
        const uint32_t biasOffset = 2 * kGradAlphaLane + lane * columnsPerLane;
        auto partial = Local<float>(0, columnsPerLane);
        auto total = Local<float>(columnsPerLane * sizeof(float), columnsPerLane);
        auto alpha = Gm<float>(reduction)[alphaOffset];
        DataCopy(total, alpha, kGradAlphaLane);
        LocalGrad::LoadScalars(partial, out.dAlphaPart + alphaOffset * sizeof(float), 1);
        PipeBarrier<PIPE_ALL>();
        total.SetValue(0, total.GetValue(0) + partial.GetValue(0));
        PipeBarrier<PIPE_ALL>();
        DataCopy(alpha, total, kGradAlphaLane);
        PipeBarrier<PIPE_ALL>();
        if (out.dBiasPart) {
            auto bias = Gm<float>(reduction)[biasOffset];
            DataCopy(total, bias, columnsPerLane);
            DataCopy(partial, Gm<float>(out.dBiasPart)[lane * columnsPerLane], columnsPerLane);
            PipeBarrier<PIPE_ALL>();
            Add(total, total, partial, columnsPerLane);
            PipeBarrier<PIPE_ALL>();
            DataCopy(bias, total, columnsPerLane);
            PipeBarrier<PIPE_ALL>();
        }
    }
#endif
};
} // namespace KcpReverse32
