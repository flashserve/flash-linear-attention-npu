/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once
#include <cstddef>
#include <cstdint>

namespace FlashKdaFwdArch22 {

constexpr uint32_t kChunk = 32U;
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

// Per-slot workspace for Chunk-32. Two streams x 5 ring slots = 10 slots/core (4-chunk lookahead).
// Each slot is 256 KiB (512B aligned) => 2.5 MiB/core (50 MiB on 20 AICs, 60 MiB on 24 AICs).
// Score factors:
//   GateKey=0 (safe_gate): [QScore(8K), KScorePlus(8K)] contiguous [64, 128] @ 0 KiB; KScoreMinus(8K) @ 16 KiB
//   GateKey=1 (general):   QDiag(8K)@0K, KDiagL(8K)@8K, KDiagR(8K)@16K, QTop16(4K)@24K, KTop16(4K)@28K, KOff16(4K)@32K
constexpr uint32_t kWsQScoreOff = 0 * kKiB;       // [32, 128] BF16 =  8 KiB
constexpr uint32_t kWsKScorePlusOff = 8 * kKiB;   // [32, 128] BF16 =  8 KiB
constexpr uint32_t kWsKScoreMinusOff = 16 * kKiB; // [32, 128] BF16 =  8 KiB
constexpr uint32_t kWsQTopOff = 24 * kKiB;        // [16, 128] BF16 =  4 KiB (GateKey=1)
constexpr uint32_t kWsKTopOff = 28 * kKiB;        // [16, 128] BF16 =  4 KiB (GateKey=1)
constexpr uint32_t kWsKOffOff = 32 * kKiB;        // [16, 128] BF16 =  4 KiB (GateKey=1)
constexpr uint32_t kWsQgOff = 36 * kKiB;          // [32, 128] BF16 =  8 KiB
constexpr uint32_t kWsKgOff = 44 * kKiB;          // [32, 128] BF16 =  8 KiB
constexpr uint32_t kWsKbgOff = 52 * kKiB;         // [32, 128] BF16 =  8 KiB
constexpr uint32_t kWsVbOff = 60 * kKiB;          // [32, 128] BF16 =  8 KiB
constexpr uint32_t kWsScoreF32Off = 68 * kKiB;    // [64,  32] FP32 =  8 KiB (rows 0..31 Aqk, rows 32..63 AkkRaw)
constexpr uint32_t kWsAqkBf16Off = 76 * kKiB;     // [32,  32] BF16 =  2 KiB
constexpr uint32_t kWsAkkBf16Off = 78 * kKiB;     // [32,  32] BF16 =  2 KiB (M if invMode==1, else exact FP32 Akk_inv)
constexpr uint32_t kWsP1Bf16Off = 80 * kKiB;      // [32,  32] BF16 =  2 KiB (SaveKey=0: P1 = I + M for AIC C_Inv)
constexpr uint32_t kWsInvModeOff = 82 * kKiB;     // 32B aligned uint32 (SaveKey=0: 1=AIC C_Inv, 0=AIV FP32 exact)
constexpr uint32_t kWsWBf16Off = 80 * kKiB;       // [32, 128] BF16 =  8 KiB (SaveKey=1 only)
constexpr uint32_t kWsUF32Off = 88 * kKiB;        // [32, 128] FP32 = 16 KiB (SaveKey=1)
constexpr uint32_t kWsWhF32Off = 104 * kKiB;      // [32, 128] FP32 = 16 KiB (SaveKey=1)
constexpr uint32_t kWsQgHF32Off = 120 * kKiB;     // [32, 128] FP32 = 16 KiB (SaveKey=1)
constexpr uint32_t kWsVNewBf16Off = 136 * kKiB;   // [32, 128] BF16 =  8 KiB (SaveKey=1)
constexpr uint32_t kWsOIntraF32Off = 144 * kKiB;  // [32, 128] FP32 = 16 KiB (SaveKey=1)
constexpr uint32_t kWsDeltaHF32Off = 160 * kKiB;  // [128,128] FP32 = 64 KiB
constexpr uint32_t kWsHBf16Off = 224 * kKiB;      // [128,128] BF16 = 32 KiB
constexpr uint32_t kWsSlotBytes = 256 * kKiB;     // 262,144 B per slot (512B aligned)
constexpr uint32_t kBatchW = 5U;                  // 5-slot ring per stream for zero-wait 4-chunk lookahead
constexpr uint32_t kBatchMask = 3U;               // 4-slot mask for SaveKey=1 / short-seq fallback loops (< kBatchW)
constexpr uint32_t kWsEye16Off = 2U * kBatchW * kWsSlotBytes; // 512 B per-core BF16 I_16 constant for AIC C_Inv
constexpr uint32_t kWsCoreBytes = kWsEye16Off + 512U;
static_assert(kWsHBf16Off + 32U * kKiB == kWsSlotBytes);
static_assert(kWsSlotBytes % 512U == 0U);
static_assert(kWsCoreBytes % 512U == 0U);

// Path B (Small-B*H multi-core producer-consumer + 2D dynamic (P_time, vBands) with FP32 state) workspace layout:
//   [0, flagsBytes)                        : Zero-initialized 128B-aligned epoch flags (DAV_2201 st_dev requires
//   addr%128 < 32!) [flagsBytes, + numSegs*16*84 KiB)      : Shared ring slots (exact same offsets 0..80 KiB as Path
//   A!) [consOff, + consumerAic*256 KiB)       : Per-consumer private deltaH(64K) + H_bf16(32K) + H_spec/repair(96K) +
//   H_end(64K)
constexpr uint32_t kMaxCores = 64U;
constexpr uint32_t kSmallMaxSegs = 64U;      // Up to kMaxCores virtual (stream, time_seg) segments
constexpr uint32_t kSmallWarmupChunks = 32U; // 1024-token warm-up for speculative time-split segments
constexpr uint32_t kSmallSlots = 16U;
constexpr uint32_t kSmallSlotMask = kSmallSlots - 1U;
constexpr uint32_t kSmallSlotBytes = 84U * kKiB;    // Covers kWsQScoreOff(0K)..kWsAkkBf16Off+2K(80K)
constexpr uint32_t kSmallConsDeltaHOff = 0U;        // [128, vCols] FP32 <= 64 KiB
constexpr uint32_t kSmallConsHBf16Off = 64U * kKiB; // [128, vCols] BF16 <= 32 KiB
constexpr uint32_t kSmallConsHSpecOff =
    96U * kKiB; // [128, vCols] FP32 <= 64 KiB (reused as 84K repair slot if needed!)
constexpr uint32_t kSmallConsVoteOff =
    184U * kKiB; // 128B-aligned Phase 2 AIV1 repair vote flag (inside unused [180,192)K!)
constexpr uint32_t kSmallConsEye16Off =
    185U * kKiB; // 512B-aligned BF16 I_16 identity matrix constant for Path B Consumer AIC C_Inv
constexpr uint32_t kSmallConsHEndOff = 192U * kKiB; // [128, vCols] FP32 <= 64 KiB
constexpr uint32_t kSmallConsBytes = 256U * kKiB;
constexpr uint32_t kSmallSlotFlagStride =
    1536U; // 128B-aligned: factor(0), score(128), solve(256), free[0..7](384..1280)
constexpr uint32_t kSmallConsFlagStride = 512U;  // 128B-aligned: delta(0), h(128), exactDone(256), repairCmd(384)
constexpr uint32_t kSmallSegFlagLast = 1U << 0;  // Segment owns final_state export
constexpr uint32_t kSmallSegFlagFirst = 1U << 1; // Segment reads initial_state
static_assert(kSmallSlotBytes % 512U == 0U);
static_assert(kSmallSlotFlagStride % 128U == 0U);
static_assert(kSmallConsFlagStride % 128U == 0U);
static_assert(kSmallConsHSpecOff + kSmallSlotBytes <= kSmallConsVoteOff);
static_assert(kSmallConsEye16Off + 512U <= kSmallConsHEndOff);
static_assert(kSmallConsHEndOff + 64U * kKiB == kSmallConsBytes);

#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
__aicore__ inline uint32_t SmallConsFlagBase(uint32_t numSegs)
#else
inline uint32_t SmallConsFlagBase(uint32_t numSegs)
#endif
{
    return numSegs * kSmallSlots * kSmallSlotFlagStride;
}

#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
__aicore__ inline uint32_t SmallFlagsBytes(uint32_t numSegs, uint32_t consumerAic)
#else
inline uint32_t SmallFlagsBytes(uint32_t numSegs, uint32_t consumerAic)
#endif
{
    const uint32_t raw = SmallConsFlagBase(numSegs) + consumerAic * kSmallConsFlagStride;
    return (raw + 511U) & ~511U;
}

// Intra-MixBlock CrossCoreSetFlag/WaitFlag IDs (mode=2, strictly within 0..8)
constexpr uint16_t kFlagP1S0a = 0U;         // AIV -> AIC (S0 factors ready)
constexpr uint16_t kFlagP1S1 = 1U;          // AIC -> AIV (S1 scoreF32 ready)
constexpr uint16_t kFlagP1S2 = 2U;          // AIV -> AIC (S2 Aqk/Akk ready)
constexpr uint16_t kFlagP2HReady = 3U;      // AIV -> AIC (H_bf16 ready for next chunk)
constexpr uint16_t kFlagP2DeltaReady = 4U;  // AIC -> AIV (deltaH_f32 ready; in SaveKey=1 S5 ready)
constexpr uint16_t kFlagP2S3Ready = 5U;     // AIC -> AIV (SaveKey=1: w, u, wH ready)
constexpr uint16_t kFlagP2S4Ready = 6U;     // AIV -> AIC (SaveKey=1: v_new ready)
constexpr uint16_t kFlagP2Delta1Ready = 5U; // AIC -> AIV (SaveKey=0 Dual: Stream 1 deltaH_f32 ready)
constexpr uint16_t kFlagP2H1Ready = 6U;     // AIV -> AIC (SaveKey=0 Dual: Stream 1 H_bf16 ready)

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

    // Path B (SMALL_BH == 1) 2D dynamic (P_time, vBands) schedule parameters
    uint32_t smallBhStreams;     // Number of virtual (stream, time_seg) segments
    uint32_t smallBhVBands;      // V-band split in {1, 2, 4, 8} (vCols in {128, 64, 32, 16})
    uint32_t smallBhConsumerAic; // numSegs * vBands
    uint32_t smallBhScoreAic;    // activeAic - consumerAic (>= 1)
    uint32_t smallBhMaxChunks;   // Max runChunks across virtual segments
    uint32_t smallBhTimeSplit;   // 1 if any stream uses P_time >= 2 (enables exact FP32 verify/repair)
    uint32_t smallBhTwoAivCons;  // 1 = 2-AIV Consumer w/ hardware CrossCoreSetFlag<2>, 0 = 1-AIV Consumer
};

constexpr uint32_t kMaxTasks = 1000U;
struct FlashKdaFwdTilingData {
    FlashKdaFwdTiling header;
    uint32_t coreRanges[kMaxCores + 1];
    FlashKdaFwdTask tasks[kMaxTasks];
};
static_assert(sizeof(FlashKdaFwdTilingData) <= 32U * kKiB);
} // namespace FlashKdaFwdArch22
