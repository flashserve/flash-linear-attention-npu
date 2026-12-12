// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "../forward_exchange.h"

namespace KcpShmem::Arch35 {
constexpr uint32_t kGuardTile = 16384;
constexpr uint32_t kGuardLine = 64;
constexpr uint32_t kGuardLanes = 2 * (kForwardA5ComputeGroups + 1);
constexpr uint32_t kGuardBytes = (2 * kGuardLanes) * kGuardLine;
constexpr uint16_t kGuardDone = 13;
static_assert(2 * kState <= kPrefixWorker - kGuardBytes);

__aicore__ inline bool GuardInputIsPacked(const GatherForward& p, uint32_t input, uint32_t width)
{
    if (p.inputStrides == nullptr) {
        return true;
    }
    const auto* stride = p.inputStrides[input];
    return (width == 1 || stride[2] == 1) &&
        ((stride[0] == uint64_t{p.tokens} * width && stride[1] == width) ||
         (stride[0] == width && stride[1] == uint64_t{p.heads} * width));
}

#if defined(__DAV_C310_VEC__)
enum class GuardSign : uint8_t { Either, Negative, Positive };

template<class UInt, GuardSign Sign>
__simd_vf__ inline void TestGuardTile(__ubuf__ UInt* input, __ubuf__ UInt* result, uint32_t size)
{
    using namespace AscendC::MicroAPI;
    constexpr UInt signBit = UInt{1} << (sizeof(UInt) * 8 - 1);
    constexpr uint32_t elements = 256 / sizeof(UInt);
    MaskReg all = CreateMask<UInt, MaskPattern::ALL>();
    RegTensor<UInt> sign, largest, largestSigned, magnitudeMask;
    Duplicate(sign, signBit, all);
    Duplicate(magnitudeMask, static_cast<UInt>(signBit - 1), all);
    Duplicate(largest, UInt{0}, all);
    if constexpr (Sign != GuardSign::Either) {
        Duplicate(largestSigned, UInt{0}, all);
    }
    for (uint32_t offset = 0; offset < size; offset += elements) {
        RegTensor<UInt> raw, magnitude;
        LoadAlign(raw, input + offset);
        And(magnitude, raw, magnitudeMask, all);
        Max(largest, largest, magnitude, all);
        if constexpr (Sign != GuardSign::Either) {
            // With the required sign encoded as zero, signBit plus a nonzero
            // magnitude rejects the opposite sign, allowing both signed zeros.
            if constexpr (Sign == GuardSign::Negative) {
                Xor(raw, raw, sign, all);
            }
            Max(largestSigned, largestSigned, raw, all);
        }
    }
    ReduceMax(largest, largest, all);
    StoreAlign(result, largest, all);
    if constexpr (Sign != GuardSign::Either) {
        ReduceMax(largestSigned, largestSigned, all);
        StoreAlign(result + elements, largestSigned, all);
    }
}

template<class UInt, GuardSign Sign>
__aicore__ inline bool GuardPackedTensor(GM_ADDR base, uint64_t size, uint32_t lane, uint32_t lanes)
{
    // The sign-cleared IEEE magnitude is ordered by its unsigned encoding.
    // NaN and infinity have magnitude encodings beyond both upper bounds.
    // Each reciprocal factor spans at most 16 gate steps, so exp(16 * 5) fits in BF16.
    constexpr UInt limit = [] {
        if constexpr (sizeof(UInt) == 4) {
            return Sign == GuardSign::Negative ? UInt{0x40a00000} : UInt{0x3f800000};
        } else {
            return Sign == GuardSign::Negative ? UInt{0x40a0} : UInt{0x3f80};
        }
    }();
    constexpr UInt signBit = UInt{1} << (sizeof(UInt) * 8 - 1);
    constexpr uint32_t elements = 256 / sizeof(UInt);
    GlobalTensor<UInt> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ UInt*>(base));
    LocalTensor<UInt> tile(TPosition::VECCALC, 0, kGuardTile);
    LocalTensor<UInt> maxima(TPosition::VECCALC, kGuardTile * sizeof(UInt), 2 * elements);
    for (uint64_t first = uint64_t{lane} * kGuardTile; first < size; first += uint64_t{lanes} * kGuardTile) {
        const uint64_t remaining = size - first;
        const uint32_t count = remaining < kGuardTile ? remaining : kGuardTile;
        const uint32_t padded = (count + elements - 1) / elements * elements;
        if (padded == count) {
            DataCopy(tile, global[first], count);
        } else {
            Duplicate(tile.template ReinterpretCast<uint16_t>(), uint16_t{0}, padded * sizeof(UInt) / sizeof(uint16_t));
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(tile, global[first], DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(UInt)), 0, 0, 0},
                        DataCopyPadExtParams<UInt>{true, 0, 0, UInt{0}});
        }
        PipeBarrier<PIPE_ALL>();
        TestGuardTile<UInt, Sign>(reinterpret_cast<__ubuf__ UInt*>(tile.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ UInt*>(maxima.GetPhyAddr()), padded);
        PipeBarrier<PIPE_ALL>();
        if (maxima.GetValue(0) > limit) {
            return false;
        }
        if constexpr (Sign != GuardSign::Either) {
            if (maxima.GetValue(elements) > signBit) {
                return false;
            }
        }
    }
    return true;
}

__aicore__ inline bool CheckGuardPart(const GatherForward& p, uint32_t lane, uint32_t lanes)
{
    const uint64_t rows = uint64_t{p.heads} * p.tokens;
    const uint64_t values = rows * 128;
    return ((p.gateFlags & 1) ? GuardPackedTensor<uint32_t, GuardSign::Negative>(p.gate, values, lane, lanes) :
                               GuardPackedTensor<uint16_t, GuardSign::Negative>(p.gate, values, lane, lanes)) &&
        GuardPackedTensor<uint16_t, GuardSign::Either>(p.q, values, lane, lanes) &&
        GuardPackedTensor<uint16_t, GuardSign::Either>(p.k, values, lane, lanes) &&
        ((p.gateFlags & 2) ? GuardPackedTensor<uint32_t, GuardSign::Positive>(p.beta, rows, lane, lanes) :
                            GuardPackedTensor<uint16_t, GuardSign::Positive>(p.beta, rows, lane, lanes));
}
#endif

__aicore__ inline bool AllowPrecomputedWindow(const GatherForward& p)
{
    // The vector range check requires a dense physical layout.
    if (!p.relativeScores || p.useGateInKernel || p.useBetaSigmoid || p.useQkL2Norm ||
        p.alpha != nullptr || p.bias != nullptr || p.queryScale < 0.0f || p.queryScale > 1.0f ||
        !GuardInputIsPacked(p, 0, 128) || !GuardInputIsPacked(p, 1, 128) ||
        !GuardInputIsPacked(p, 3, 128) || !GuardInputIsPacked(p, 4, 1)) {
        return false;
    }
    GM_ADDR board = p.arena + p.window.scratch + kPrefixWorker - kGuardBytes;
    GM_ADDR result = board + kGuardLanes * kGuardLine;
#if defined(__DAV_C310_CUBE__)
    CrossCoreWaitFlag<4, PIPE_MTE2>(kGuardDone);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kGuardDone + 16);
    // The wait is issued on MTE2. Drain it before a scalar GM read.
    PipeBarrier<PIPE_ALL>();
    const auto lane = GetBlockIdx() * 2;
    return ReadGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(result + lane * kGuardLine)) == 1;
#else
    const uint32_t lane = GetBlockIdx();
    const bool localDirect = p.exchangeMode == kExchangeDirect && p.firstSource == p.rank && p.postNumRanks == 0;
    const uint32_t lanes = 2 * (p.exchangeMode == kExchangeNone || localDirect ? p.workers : p.controlWorker + 1);
    const bool part = CheckGuardPart(p, lane, lanes);
    Mark(board + lane * kGuardLine, part);
    SyncAll<true>();
    GlobalTensor<uint32_t> published;
    published.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(board));
    constexpr uint32_t words = kGuardLine / sizeof(uint32_t);
    LocalTensor<uint32_t> marks(TPosition::VECCALC, 0, kGuardLanes * words);
    DataCopy(marks, published, lanes * words);
    PipeBarrier<PIPE_ALL>();
    uint32_t valid = 1;
    for (uint32_t i = 0; i < lanes; ++i) {
        valid &= marks.GetValue(i * words);
    }
    Mark(result + lane * kGuardLine, valid);
    CrossCoreSetFlag<4, PIPE_MTE3>(kGuardDone);
    return valid == 1;
#endif
}
} // namespace KcpShmem::Arch35
