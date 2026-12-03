// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "chunk_gemm.h"

namespace KcpReverse32 {
using namespace AscendC;
constexpr uint16_t kChunk = 32;
constexpr uint16_t kDim = 128;
constexpr uint16_t kTile = 16;
constexpr uint32_t kChunkElems = kChunk * kDim;
constexpr uint32_t kStateElems = kDim * kDim;

struct Inputs {
    GM_ADDR aqk;
    GM_ADDR qg;
    GM_ADDR kg;
    GM_ADDR w;
    GM_ADDR gk;
    GM_ADDR dOutput;
    GM_ADDR akk;
    GM_ADDR betaEff;
};

struct SegmentHead {
    uint32_t begin;
    uint32_t end;
    uint32_t head;
    uint32_t heads;
    uint32_t tokens;
};

// The local gradient path consumes the actual forward H and Z. The
// WY products share the negative right-hand-side gradient -Akk^T * dZ.
struct LocalGradOperands {
    GM_ADDR dOutput;
    GM_ADDR stateT;
    GM_ADDR correctedValue;
    GM_ADDR correctedValueT;
    GM_ADDR dStateTHi;
    GM_ADDR dStateTLo;
    GM_ADDR negRhsHi;
    GM_ADDR negRhsLo;
    GM_ADDR stateTLo = nullptr;
};

struct LocalGradProducts {
    GM_ADDR dQg;
    GM_ADDR dKg;
    GM_ADDR dKeyRhs;
    GM_ADDR dTriangular;
    GM_ADDR dAqk;
};

struct Scratch {
    GM_ADDR aqkT;
    GM_ADDR kg;
    GM_ADDR qgT;
    GM_ADDR wT;
    GM_ADDR dO;
    GM_ADDR stateHi;
    GM_ADDR stateLo;
    GM_ADDR dzHi;
    GM_ADDR dzLo;
    GM_ADDR dz;
    GM_ADDR next;
    GM_ADDR akkT;
    GM_ADDR negInputGrad;
};

constexpr uint32_t kAqkBytes = kChunk * kChunk * sizeof(bfloat16_t);
constexpr uint32_t kChunkBytes = kChunkElems * sizeof(bfloat16_t);
constexpr uint32_t kStateBytes = kStateElems * sizeof(bfloat16_t);
constexpr uint32_t kScratchBytes = 2 * kAqkBytes + 10 * kChunkBytes + 4 * kStateBytes;
constexpr uint32_t kLocalGradBytes = 3 * kStateBytes + 10 * kChunkBytes + 4 * kAqkBytes;

struct LocalGradScratch {
    LocalGradOperands operands;
    LocalGradProducts products;
};

__aicore__ inline LocalGradScratch GetLocalGradScratch(GM_ADDR memory, GM_ADDR dOutput)
{
    GM_ADDR stateT = memory;
    GM_ADDR dStateTHi = stateT + kStateBytes;
    GM_ADDR dStateTLo = dStateTHi + kStateBytes;
    GM_ADDR z = dStateTLo + kStateBytes;
    GM_ADDR negRhsHi = z + 2 * kChunkBytes;
    GM_ADDR dQg = negRhsHi + 2 * kChunkBytes;
    GM_ADDR dTriangular = dQg + 6 * kChunkBytes;
    return {{dOutput, stateT, z, z + kChunkBytes, dStateTHi, dStateTLo, negRhsHi, negRhsHi + kChunkBytes},
            {dQg, dQg + 2 * kChunkBytes, dQg + 4 * kChunkBytes, dTriangular, dTriangular + 2 * kAqkBytes}};
}

__aicore__ inline Scratch GetScratch(GM_ADDR memory)
{
    GM_ADDR tile = memory + kAqkBytes;
    GM_ADDR state = tile + 4 * kChunkBytes;
    GM_ADDR dz = state + 2 * kStateBytes;
    GM_ADDR next = dz + 4 * kChunkBytes;
    GM_ADDR akkT = next + 2 * kStateBytes;
    return {memory, tile, tile + kChunkBytes, tile + 2 * kChunkBytes, tile + 3 * kChunkBytes,
            state, state + kStateBytes, dz, dz + kChunkBytes,
            dz + 2 * kChunkBytes, next, akkT, akkT + kAqkBytes};
}

// Directional IDs are separate from the intra-block chunk32 forward stages.
constexpr uint16_t kPacked = 2;   // AIV -> AIC
constexpr uint16_t kDzSplit = 3;  // AIV -> AIC
constexpr uint16_t kDzReady = 8;  // AIC -> AIV
constexpr uint16_t kNextReady = 11; // AIC -> AIV
constexpr uint16_t kGradOperandsReady = 5; // AIV -> AIC

struct NoChunkGradient {
    template<typename WorkerT>
    __aicore__ inline void Exchange(WorkerT&, const Scratch&, uint32_t) const {}
    __aicore__ inline void Finish(const Scratch&, GM_ADDR, uint32_t, uint32_t, uint16_t, uint32_t) const {}
};

#if defined(__DAV_C310_CUBE__)
class Worker {
public:
    __aicore__ inline void Init(AscendC::TPipe& pipe)
    {
        gemm_.Init(pipe);
    }

    __aicore__ inline void ComputeLocalGradProducts(const LocalGradOperands& in, const LocalGradProducts& out)
    {
        if (in.stateTLo) {
            gemm_.ComputeFull<kChunk, kDim, kDim>(in.dOutput, in.stateT);
            gemm_.AccumulateFull<kChunk, kDim, kDim>(in.dOutput, in.stateTLo);
            gemm_.StoreFull<kChunk, kDim>(out.dQg);
        } else {
            gemm_.Run<kChunk, kDim, kDim>(in.dOutput, in.stateT, out.dQg);
        }
        gemm_.ComputeFull<kChunk, kDim, kDim>(in.correctedValue, in.dStateTHi);
        gemm_.AccumulateFull<kChunk, kDim, kDim>(in.correctedValue, in.dStateTLo);
        gemm_.StoreFull<kChunk, kDim>(out.dKg);

        gemm_.ComputeFull<kChunk, kDim, kDim>(in.negRhsHi, in.stateT);
        gemm_.AccumulateFull<kChunk, kDim, kDim>(in.negRhsLo, in.stateT);
        if (in.stateTLo) {
            gemm_.AccumulateFull<kChunk, kDim, kDim>(in.negRhsHi, in.stateTLo);
            gemm_.AccumulateFull<kChunk, kDim, kDim>(in.negRhsLo, in.stateTLo);
        }
        gemm_.StoreFull<kChunk, kDim>(out.dKeyRhs);
        gemm_.ComputeFull<kChunk, kChunk, kDim>(in.negRhsHi, in.correctedValueT);
        gemm_.AccumulateFull<kChunk, kChunk, kDim>(in.negRhsLo, in.correctedValueT);
        gemm_.StoreFull<kChunk, kChunk>(out.dTriangular);
        gemm_.Run<kChunk, kChunk, kDim>(in.dOutput, in.correctedValueT, out.dAqk);
    }

    __aicore__ inline void ForwardEntryUpdate(const Scratch& tmp, GM_ADDR output)
    {
        gemm_.Run<kDim, kDim, kChunk>(tmp.wT, tmp.kg, output);
    }

    __aicore__ inline void Reconstruct(const SegmentHead& task, const Scratch& tmp)
    {
        for (uint32_t first = task.begin; first < task.end; first += kChunk) {
            WaitLanes<kPacked>();
            gemm_.Run<kChunk, kDim, kChunk, bfloat16_t, bfloat16_t>(tmp.akkT, tmp.qgT, tmp.wT);
            // Match the forward boundary: round Kplus @ H before applying beta.
            gemm_.Run<kChunk, kDim, kDim, bfloat16_t, bfloat16_t>(tmp.kg, tmp.stateHi, tmp.dz);
            SignalLanes<kDzReady>();
            WaitLanes<kDzSplit>();
            gemm_.Run<kChunk, kDim, kChunk, bfloat16_t, bfloat16_t>(tmp.akkT, tmp.kg, tmp.dO);
            gemm_.Run<kDim, kDim, kChunk>(tmp.dzHi, tmp.dO, tmp.next);
            SignalLanes<kNextReady>();
        }
    }

    template<typename ChunkGradient = NoChunkGradient>
    __aicore__ inline void Run(const SegmentHead& task, const Scratch& tmp, bool writeValueGrad,
                              bool linearOnly = false, const ChunkGradient& gradient = {})
    {
        for (uint32_t chunk = (task.end - task.begin + kChunk - 1) / kChunk; chunk != 0; --chunk) {
            WaitLanes<kPacked>();
            if (linearOnly) {
                gemm_.ComputeFull<kChunk, kDim, kDim>(tmp.kg, tmp.stateHi);
            } else {
                gemm_.ComputeFull<kChunk, kDim, kChunk>(tmp.aqkT, tmp.dO);
                gemm_.AccumulateFull<kChunk, kDim, kDim>(tmp.kg, tmp.stateHi);
            }
            gemm_.AccumulateFull<kChunk, kDim, kDim>(tmp.kg, tmp.stateLo);
            gemm_.StoreFull<kChunk, kDim>(tmp.dz);
            SignalLanes<kDzReady>();

            WaitLanes<kDzSplit>();
            if (writeValueGrad) {
                gemm_.ComputeFull<kChunk, kDim, kChunk>(tmp.akkT, tmp.dzHi);
                gemm_.AccumulateFull<kChunk, kDim, kChunk>(tmp.akkT, tmp.dzLo);
                gemm_.StoreFull<kChunk, kDim>(tmp.negInputGrad);
            }
            // AIV packs the negative of dZ, so every product can use the same accumulator.
            if (linearOnly) {
                gemm_.ComputeFull<kDim, kDim, kChunk>(tmp.wT, tmp.dzHi);
            } else {
                gemm_.ComputeFull<kDim, kDim, kChunk>(tmp.qgT, tmp.dO);
                gemm_.AccumulateFull<kDim, kDim, kChunk>(tmp.wT, tmp.dzHi);
            }
            gemm_.AccumulateFull<kDim, kDim, kChunk>(tmp.wT, tmp.dzLo);
            gemm_.StoreFull<kDim, kDim>(tmp.next);
            SignalLanes<kNextReady>();
            gradient.Exchange(*this, tmp, chunk - 1);
        }
    }

private:
    template<uint16_t Flag>
    __aicore__ inline void WaitLanes()
    {
        CrossCoreWaitFlag<4, PIPE_MTE2>(Flag);
        CrossCoreWaitFlag<4, PIPE_MTE2>(Flag + 16);
    }

    template<uint16_t Flag>
    __aicore__ inline void SignalLanes()
    {
        CrossCoreSetFlag<4, PIPE_FIX>(Flag);
        CrossCoreSetFlag<4, PIPE_FIX>(Flag + 16);
    }

    KcpState::ChunkGemmTiles<kDim, kDim, bfloat16_t> gemm_;
};
#elif defined(__DAV_C310_VEC__)
template<typename T>
__aicore__ inline GlobalTensor<T> Gm(GM_ADDR address)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    return tensor;
}

template<typename T>
__aicore__ inline LocalTensor<T> Local(uint32_t offset, uint32_t elements)
{
    return LocalTensor<T>(TPosition::VECCALC, offset, elements);
}

constexpr uint32_t kHalfStateElems = kStateElems / 2;
constexpr uint32_t kHalfStateBytes = kHalfStateElems * sizeof(float);
constexpr uint32_t kFloat0 = 0;
constexpr uint32_t kFloat1 = kHalfStateBytes;
constexpr uint32_t kBf16Hi = 2 * kHalfStateBytes;
constexpr uint32_t kBf16Lo = kBf16Hi + kHalfStateElems * sizeof(bfloat16_t);
constexpr uint32_t kDecay = kBf16Lo + kHalfStateElems * sizeof(bfloat16_t);

template<uint16_t Columns>
__aicore__ inline void PackRows(GM_ADDR dst, GM_ADDR src, uint16_t valid, uint16_t stride)
{
    auto local = Local<bfloat16_t>(kFloat0, kTile * Columns);
    if (valid < kTile) {
        Duplicate(local.ReinterpretCast<uint16_t>(), uint16_t{0}, kTile * Columns);
        PipeBarrier<PIPE_ALL>();
    }
    if (valid != 0) {
        DataCopy(local, Gm<bfloat16_t>(src), DataCopyParams{
            valid, Columns / kTile, static_cast<uint16_t>((stride - Columns) / kTile), 0});
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(Gm<bfloat16_t>(dst), local, kTile * Columns);
    PipeBarrier<PIPE_ALL>();
}

template<uint16_t Columns, uint16_t Rows = kChunk>
__aicore__ inline void PackTranspose(GM_ADDR dst, GM_ADDR src, uint16_t valid, uint32_t row)
{
    auto input = Local<uint16_t>(kFloat0, kTile * kTile);
    auto output = Local<uint16_t>(kFloat1, kTile * kTile);
    const auto from = Gm<uint16_t>(src);
    const auto to = Gm<uint16_t>(dst)[row];
    for (uint16_t column = 0; column < Columns; column += kTile) {
        if (valid < kTile) {
            Duplicate(input, uint16_t{0}, kTile * kTile);
            PipeBarrier<PIPE_ALL>();
        }
        if (valid != 0) {
            DataCopy(input, from[column], DataCopyParams{
                valid, 1, Columns / kTile - 1, 0});
        }
        PipeBarrier<PIPE_ALL>();
        Transpose(output, input);
        PipeBarrier<PIPE_ALL>();
        DataCopy(to[column * Rows], output, DataCopyParams{kTile, 1, 0, Rows / kTile - 1});
        PipeBarrier<PIPE_ALL>();
    }
}

template<bool Negate>
__aicore__ inline void Split(GM_ADDR source, GM_ADDR high, GM_ADDR low, uint32_t elems)
{
    auto value = Local<float>(kFloat0, elems);
    auto residual = Local<float>(kFloat1, elems);
    auto hi = Local<bfloat16_t>(kBf16Hi, elems);
    auto lo = Local<bfloat16_t>(kBf16Lo, elems);
    DataCopy(value, Gm<float>(source), elems);
    PipeBarrier<PIPE_ALL>();
    if constexpr (Negate) {
        Muls(value, value, -1.0f, elems);
        PipeBarrier<PIPE_V>();
    }
    Cast(hi, value, RoundMode::CAST_RINT, elems);
    PipeBarrier<PIPE_V>();
    Cast(residual, hi, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();
    Sub(residual, value, residual, elems);
    PipeBarrier<PIPE_V>();
    Cast(lo, residual, RoundMode::CAST_RINT, elems);
    PipeBarrier<PIPE_ALL>();
    DataCopy(Gm<bfloat16_t>(high), hi, elems);
    DataCopy(Gm<bfloat16_t>(low), lo, elems);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void PackLocalGradOperands(const LocalGradOperands& dst, GM_ADDR h, GM_ADDR z,
                                           GM_ADDR dStateHi, GM_ADDR dStateLo, GM_ADDR negRhs,
                                           uint16_t rows, uint32_t lane)
{
    const auto first = static_cast<uint16_t>(lane * kTile);
    const auto available = rows > first ? rows - first : 0;
    const auto valid = static_cast<uint16_t>(available < kTile ? available : kTile);
    const uint32_t chunkOffset = first * kDim * sizeof(bfloat16_t);
    GM_ADDR zRows = z + (valid != 0 ? chunkOffset : 0);
    PackRows<kDim>(dst.correctedValue + chunkOffset, zRows, valid, kDim);
    PackTranspose<kDim>(dst.correctedValueT, zRows, valid, first);
    for (uint32_t row = lane * kDim / 2; row < (lane + 1) * kDim / 2; row += kTile) {
        const uint32_t bytes = row * kDim * sizeof(bfloat16_t);
        PackTranspose<kDim, kDim>(dst.dStateTHi, dStateHi + bytes, kTile, row);
        PackTranspose<kDim, kDim>(dst.dStateTLo, dStateLo + bytes, kTile, row);
    }
    if (dst.stateTLo) {
        const uint32_t halfBf16Bytes = kHalfStateElems * sizeof(bfloat16_t);
        // Both adjoint planes have been transposed. Their row-major slots can now
        // stage the high and residual BF16 planes of the forward entry state.
        Split<false>(h + lane * kHalfStateBytes, dStateHi + lane * halfBf16Bytes,
                     dStateLo + lane * halfBf16Bytes, kHalfStateElems);
    }
    for (uint32_t row = lane * kDim / 2; row < (lane + 1) * kDim / 2; row += kTile) {
        const uint32_t bytes = row * kDim * sizeof(bfloat16_t);
        PackTranspose<kDim, kDim>(dst.stateT, (dst.stateTLo ? dStateHi : h) + bytes, kTile, row);
        if (dst.stateTLo) {
            PackTranspose<kDim, kDim>(dst.stateTLo, dStateLo + bytes, kTile, row);
        }
    }
    Split<false>(negRhs + first * kDim * sizeof(float), dst.negRhsHi + chunkOffset,
                 dst.negRhsLo + chunkOffset, kTile * kDim);
}

__aicore__ inline void InitState(GM_ADDR state, GM_ADDR tail, int32_t identityLane = -1)
{
    auto tile = Local<float>(kFloat0, kHalfStateElems);
    if (tail != nullptr) {
        DataCopy(tile, Gm<float>(tail), kHalfStateElems);
    } else {
        Duplicate(tile, 0.0f, kHalfStateElems);
        if (identityLane >= 0) {
            PipeBarrier<PIPE_ALL>();
            for (uint32_t row = 0; row < kDim / 2; ++row) {
                tile.SetValue(row * kDim + identityLane * (kDim / 2) + row, 1.0f);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(Gm<float>(state), tile, kHalfStateElems);
    PipeBarrier<PIPE_ALL>();
}

template<typename StateT>
__aicore__ inline void CombineState(GM_ADDR output, GM_ADDR state, GM_ADDR next, GM_ADDR gate)
{
    auto inOut = Local<float>(kFloat0, kHalfStateElems);
    auto sum = Local<float>(kFloat1, kHalfStateElems);
    auto decay = Local<float>(kDecay, kDim / 2);
    if (state == nullptr) {
        Duplicate(inOut, 0.0f, kHalfStateElems);
    } else if constexpr (sizeof(StateT) == sizeof(float)) {
        DataCopy(inOut, Gm<float>(state), kHalfStateElems);
    } else {
        auto bf16 = Local<bfloat16_t>(kBf16Hi, kHalfStateElems);
        DataCopy(bf16, Gm<bfloat16_t>(state), kHalfStateElems);
        PipeBarrier<PIPE_ALL>();
        Cast(inOut, bf16, RoundMode::CAST_NONE, kHalfStateElems);
    }
    DataCopy(sum, Gm<float>(next), kHalfStateElems);
    DataCopy(decay, Gm<float>(gate), kDim / 2);
    PipeBarrier<PIPE_ALL>();
    auto* s = reinterpret_cast<__ubuf__ float*>(inOut.GetPhyAddr());
    auto* delta = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
    auto* g = reinterpret_cast<__ubuf__ float*>(decay.GetPhyAddr());
    __VEC_SCOPE__ {
        using namespace AscendC::MicroAPI;
        auto mask = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t row = 0; row < static_cast<uint16_t>(kDim / 2); ++row) {
            RegTensor<float> factor;
            DataCopy<float, LoadDist::DIST_BRC_B32>(factor, g + row);
            Exp(factor, factor, mask);
            for (uint16_t part = 0; part < 2; ++part) {
                RegTensor<float> current, contribution;
                const uint32_t at = row * kDim + part * kDim / 2;
                DataCopy(current, s + at);
                DataCopy(contribution, delta + at);
                Mul(current, current, factor, mask);
                Add(current, current, contribution, mask);
                DataCopy(s + at, current, mask);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(Gm<float>(output), inOut, kHalfStateElems);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ApplyDecay(GM_ADDR state, GM_ADDR next, GM_ADDR gate)
{
    CombineState<float>(state, state, next, gate);
}

__aicore__ inline void StoreValueGrad(GM_ADDR dst, GM_ADDR negGrad, GM_ADDR beta, uint16_t rows)
{
    if (rows == 0) {
        return;
    }
    const uint32_t elems = rows * kDim;
    auto grad = Local<float>(kFloat0, elems);
    auto scale = Local<float>(kDecay, kTile);
    auto output = Local<bfloat16_t>(kBf16Hi, elems);
    DataCopy(grad, Gm<float>(negGrad), elems);
    DataCopyPad(scale, Gm<float>(beta), DataCopyExtParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
    PipeBarrier<PIPE_ALL>();
    auto* values = reinterpret_cast<__ubuf__ float*>(grad.GetPhyAddr());
    auto* betaEff = reinterpret_cast<__ubuf__ float*>(scale.GetPhyAddr());
    __VEC_SCOPE__ {
        using namespace AscendC::MicroAPI;
        auto mask = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t row = 0; row < rows; ++row) {
            RegTensor<float> factor;
            DataCopy<float, LoadDist::DIST_BRC_B32>(factor, betaEff + row);
            Muls(factor, factor, -1.0f, mask);
            for (uint16_t part = 0; part < 2; ++part) {
                const uint32_t at = row * kDim + part * kDim / 2;
                RegTensor<float> x;
                DataCopy(x, values + at);
                Mul(x, x, factor, mask);
                DataCopy(values + at, x, mask);
            }
        }
    }
    PipeBarrier<PIPE_V>();
    Cast(output, grad, RoundMode::CAST_RINT, elems);
    PipeBarrier<PIPE_ALL>();
    DataCopy(Gm<bfloat16_t>(dst), output, elems);
    PipeBarrier<PIPE_ALL>();
}

template<typename ChunkGradient = NoChunkGradient>
__aicore__ inline void Run(const Inputs& io, const SegmentHead& task, const Scratch& tmp, GM_ADDR tail,
                          GM_ADDR result, GM_ADDR dValue, uint32_t lane, bool linearOnly = false,
                          const ChunkGradient& gradient = {})
{
    constexpr uint32_t halfChunk = kTile * kDim;
    const uint32_t stateOffset = lane * kHalfStateElems;
    GM_ADDR state = result + stateOffset * sizeof(float);
    InitState(state, tail ? tail + stateOffset * sizeof(float) : nullptr, linearOnly ? static_cast<int32_t>(lane) : -1);
    const uint64_t headBase = static_cast<uint64_t>(task.head) * task.tokens;
    for (uint32_t chunk = (task.end - task.begin + kChunk - 1) / kChunk; chunk != 0; --chunk) {
        const uint32_t first = task.begin + (chunk - 1) * kChunk;
        const uint32_t remaining = task.end - first;
        const uint32_t rows = remaining < kChunk ? remaining : kChunk;
        const uint32_t laneStart = lane * kTile;
        const uint32_t available = rows > laneStart ? rows - laneStart : 0;
        const auto valid = static_cast<uint16_t>(available < kTile ? available : kTile);
        // Empty AIV halves use a valid source address and zero-fill without a load.
        const uint32_t token = first + (valid != 0 ? laneStart : 0);
        const uint64_t offset = headBase + token;
        const uint64_t vectorBytes = offset * kDim * sizeof(bfloat16_t);
        const uint64_t outputOffset = (static_cast<uint64_t>(token) * task.heads + task.head) * kDim;
        const uint32_t halfChunkBytes = lane * halfChunk * sizeof(bfloat16_t);
        if (!linearOnly) {
            PackRows<kDim>(tmp.dO + halfChunkBytes, io.dOutput + outputOffset * sizeof(bfloat16_t),
                           valid, static_cast<uint16_t>(task.heads * kDim));
            PackTranspose<kChunk>(tmp.aqkT, io.aqk + offset * kChunk * sizeof(bfloat16_t), valid, laneStart);
            PackTranspose<kDim>(tmp.qgT, io.qg + vectorBytes, valid, laneStart);
        }
        PackRows<kDim>(tmp.kg + halfChunkBytes, io.kg + vectorBytes, valid, kDim);
        PackTranspose<kDim>(tmp.wT, io.w + vectorBytes, valid, laneStart);
        if (dValue != nullptr) {
            PackTranspose<kChunk>(tmp.akkT, io.akk + offset * kChunk * sizeof(bfloat16_t), valid, laneStart);
        }
        Split<false>(state, tmp.stateHi + stateOffset * sizeof(bfloat16_t),
                     tmp.stateLo + stateOffset * sizeof(bfloat16_t), kHalfStateElems);
        CrossCoreSetFlag<4, PIPE_MTE3>(kPacked);

        CrossCoreWaitFlag<4, PIPE_MTE2>(kDzReady);
        Split<true>(tmp.dz + lane * halfChunk * sizeof(float), tmp.dzHi + halfChunkBytes,
                    tmp.dzLo + halfChunkBytes, halfChunk);
        CrossCoreSetFlag<4, PIPE_MTE3>(kDzSplit);

        CrossCoreWaitFlag<4, PIPE_MTE2>(kNextReady);
        if (dValue != nullptr) {
            StoreValueGrad(dValue + vectorBytes, tmp.negInputGrad + lane * halfChunk * sizeof(float),
                           io.betaEff + offset * sizeof(float), valid);
        }
        gradient.Finish(tmp, result, first - task.begin, chunk - 1, rows, lane);
        const uint64_t gateOffset = (headBase + first + rows - 1) * kDim + lane * (kDim / 2);
        ApplyDecay(state, tmp.next + stateOffset * sizeof(float), io.gk + gateOffset * sizeof(float));
    }
}
#endif
} // namespace KcpReverse32
