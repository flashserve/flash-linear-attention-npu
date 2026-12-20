/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once
#include <cstddef>
#include <cstdint>

namespace FlashKdaFwdArch22 {

constexpr uint32_t kChunk = 64U;
constexpr uint32_t kHeadDim = 128U;
constexpr uint32_t kKiB = 1024U;

// Layout enum
constexpr uint32_t kLayoutBSND = 0U;
constexpr uint32_t kLayoutBNSD = 1U;
constexpr uint32_t kLayoutTND = 2U;
constexpr uint32_t kLayoutNTD = 3U;

// OutputMask bits
constexpr uint32_t kOutBitAttn = 1U << 0;
constexpr uint32_t kOutBitFinalState = 1U << 1;
constexpr uint32_t kOutBitChunkStates = 1U << 2;
constexpr uint32_t kOutBitAqk = 1U << 3;
constexpr uint32_t kOutBitAkk = 1U << 4;
constexpr uint32_t kOutBitW = 1U << 5;
constexpr uint32_t kOutBitU = 1U << 6;
constexpr uint32_t kOutBitQg = 1U << 7;
constexpr uint32_t kOutBitKg = 1U << 8;
constexpr uint32_t kOutBitVNew = 1U << 9;
constexpr uint32_t kOutBitGCumsum = 1U << 10;
constexpr uint32_t kOutBitQNorm = 1U << 11;
constexpr uint32_t kOutBitQRstd = 1U << 12;
constexpr uint32_t kOutBitKNorm = 1U << 13;
constexpr uint32_t kOutBitKRstd = 1U << 14;
constexpr uint32_t kOutBitBetaAct = 1U << 15;

constexpr uint32_t kBackwardCacheMask = kOutBitAqk | kOutBitAkk | kOutBitW | kOutBitU | kOutBitQg | kOutBitKg |
                                        kOutBitVNew | kOutBitGCumsum | kOutBitQNorm | kOutBitQRstd | kOutBitKNorm |
                                        kOutBitKRstd | kOutBitBetaAct;

// Task flags
constexpr uint32_t kTaskFlagShareQk = 1U << 0;
constexpr uint32_t kTaskFlagDual = 1U << 1;

constexpr uint32_t kInvalidHead = 0xFFFFFFFFU;

// Each record describes one or two value heads of the same sequence.
struct FlashKdaFwdTask {
    uint32_t seqId;
    uint32_t tokStart;
    uint32_t seqLen;
    uint32_t chunkBase;
    uint32_t hk;
    uint32_t hv0;
    uint32_t hv1;   // kInvalidHead if single-stream task
    uint32_t flags; // kTaskFlagShareQk | kTaskFlagDual
};
static_assert(sizeof(FlashKdaFwdTask) == 32, "FlashKdaFwdTask must be 32 bytes");

// Per-slot workspace. Two streams use two alternating waves of two chunks.
// A core owns eight 516 KiB slots.
constexpr uint32_t kWsQNormOff = 0 * kKiB;   // [64, 128] BF16 = 16 KiB
constexpr uint32_t kWsKNormOff = 16 * kKiB;  // [64, 128] BF16 = 16 KiB
constexpr uint32_t kWsQDiagOff = 32 * kKiB;  // [4, 16, 128] BF16 = 16 KiB (midpoint-shifted diag Q)
constexpr uint32_t kWsKDiagLOff = 48 * kKiB; // [4, 16, 128] BF16 = 16 KiB (midpoint-shifted diag K left)
constexpr uint32_t kWsKDiagROff = 64 * kKiB; // [4, 16, 128] BF16 = 16 KiB (midpoint-shifted diag K right)
constexpr uint32_t kWsQTopOff = 80 * kKiB;   // [4, 16, 128] BF16 = 16 KiB (off-diag left Q)
constexpr uint32_t kWsKTopOff = 96 * kKiB;   // [4, 16, 128] BF16 = 16 KiB (off-diag left K)
constexpr uint32_t kWsKOffOff =
    112 * kKiB; // [6, 16, 128] BF16 = 24 KiB (6 bridged off-diag K_bot: (1,0),(2,0),(2,1),(3,0),(3,1),(3,2))
constexpr uint32_t kWsQgOff = 136 * kKiB;           // [64, 128] BF16 = 16 KiB
constexpr uint32_t kWsKgOff = 152 * kKiB;           // [64, 128] BF16 = 16 KiB
constexpr uint32_t kWsKbgOff = 168 * kKiB;          // [64, 128] BF16 = 16 KiB
constexpr uint32_t kWsVbOff = 184 * kKiB;           // [64, 128] BF16 = 16 KiB
constexpr uint32_t kWsAqkF32Off = 200 * kKiB;       // [64, 64] FP32 = 16 KiB
constexpr uint32_t kWsAkkRawF32Off = 216 * kKiB;    // [64, 64] FP32 = 16 KiB
constexpr uint32_t kWsAqkBf16Off = 232 * kKiB;      // [64, 64] BF16 =  8 KiB
constexpr uint32_t kWsAkkStageBf16Off = 240 * kKiB; // [64, 64] BF16 signed triangular factors
constexpr uint32_t kWsAkkBf16Off = 248 * kKiB;      // BF16 packed diagonal [64,16], pair [32,16], corner [32,32]
constexpr uint32_t kWsWBf16Off = 256 * kKiB;        // [64, 128] BF16 = 16 KiB
constexpr uint32_t kWsUF32Off = 272 * kKiB;         // [64, 128] FP32 = 32 KiB
constexpr uint32_t kWsWhF32Off = 304 * kKiB;        // [64, 128] FP32 = 32 KiB
constexpr uint32_t kWsQgHF32Off = 336 * kKiB;       // [64, 128] FP32 = 32 KiB
constexpr uint32_t kWsVNewBf16Off = 368 * kKiB;     // [64, 128] BF16 = 16 KiB
constexpr uint32_t kWsOIntraF32Off = 384 * kKiB;    // [64, 128] FP32 = 32 KiB
constexpr uint32_t kWsDeltaHF32Off = 416 * kKiB;    // [128, 128] FP32 = 64 KiB
constexpr uint32_t kWsHBf16Off = 480 * kKiB;        // [128, 128] BF16 = 32 KiB
constexpr uint32_t kWsEye16Off = 512 * kKiB;        // [16, 16] BF16 identity matrix = 512 B
constexpr uint32_t kWsSlotBytes = 516 * kKiB;       // 528,384 B per slot (512B aligned)
constexpr uint32_t kBatchW = 4U;                    // Two waves of two chunks per stream.
constexpr uint32_t kWsCoreBytes = 2U * kBatchW * kWsSlotBytes; // 4128 KiB/core
static_assert(kWsEye16Off + 16U * 16U * sizeof(uint16_t) <= kWsSlotBytes);
static_assert(kWsSlotBytes % 512U == 0U);

// Intra-MixBlock CrossCoreSetFlag/WaitFlag IDs (mode=2, strictly within 0..8)
// Pass 1 (Pre-H, flags 0..4) and Pass 2 (Recurrent-H, flags 5..8) are disjoint
constexpr uint16_t kFlagNormDone = 0U; // AIV -> AIC
constexpr uint16_t kFlagNormGo = 1U;   // AIC -> AIV
constexpr uint16_t kFlagP1S0a = 2U;    // AIV -> AIC
constexpr uint16_t kFlagP1S1 = 3U;     // AIC -> AIV
constexpr uint16_t kFlagP1S2 = 4U;     // AIV -> AIC
// Pass 2 (opposite directions on DAV_2201 FFTS use separate hardware counters)
constexpr uint16_t kFlagP2S3Ready0 = 5U; // AIC -> AIV (slot 0)
constexpr uint16_t kFlagP2S4Ready0 = 5U; // AIV -> AIC (slot 0)
constexpr uint16_t kFlagP2S5Ready0 = 6U; // AIC -> AIV (slot 0)
constexpr uint16_t kFlagP2HReady0 = 6U;  // AIV -> AIC (slot 0 H_bf16 ready)
constexpr uint16_t kFlagP2S3Ready1 = 7U; // AIC -> AIV (slot 1)
constexpr uint16_t kFlagP2S4Ready1 = 7U; // AIV -> AIC (slot 1)
constexpr uint16_t kFlagP2S5Ready1 = 8U; // AIC -> AIV (slot 1)
constexpr uint16_t kFlagP2HReady1 = 8U;  // AIV -> AIC (slot 1 H_bf16 ready)

struct FlashKdaFwdTiling {
    uint32_t S;
    uint32_t T;
    uint32_t HK;
    uint32_t HV;
    uint32_t G;
    uint32_t layout;
    uint32_t blockDim;
    uint32_t outputMask;

    uint32_t gIsFp32;
    uint32_t betaIsFp32;
    uint32_t useQkL2norm;
    uint32_t useGate;
    uint32_t useBetaSigmoid;
    uint32_t allowNegEigval;
    uint32_t hasInitialState;
    uint32_t hasDtBias;
    uint32_t stateVFirst;

    float scale;
    float epsilon;
    float lowerBound;

    uint64_t qStrideB;
    uint64_t qStrideT;
    uint64_t qStrideH;

    uint64_t kStrideB;
    uint64_t kStrideT;
    uint64_t kStrideH;

    uint64_t vStrideB;
    uint64_t vStrideT;
    uint64_t vStrideH;

    uint32_t initStateIsFp32;
    uint32_t finalStateIsFp32;
};

// Only the fixed header is loaded into registers. The per-core ranges and
// active task records are read directly from the tiling buffer in GM.
constexpr uint32_t kMaxCores = 24U;
constexpr uint32_t kMaxTasks = 1000U;
struct FlashKdaFwdTilingData {
    FlashKdaFwdTiling header;
    uint32_t coreRanges[kMaxCores + 1];
    FlashKdaFwdTask tasks[kMaxTasks];
};
static_assert(sizeof(FlashKdaFwdTilingData) <= 32U * kKiB);
} // namespace FlashKdaFwdArch22
