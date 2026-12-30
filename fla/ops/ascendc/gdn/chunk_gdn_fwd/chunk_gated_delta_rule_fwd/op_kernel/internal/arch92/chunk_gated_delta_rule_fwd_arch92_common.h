/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Native Ascend960DT (arch92, MIX_AIC_1_1) on-chip buffer layouts,
 * HardEvent IDs (strictly 0..5), and CrossCore flag maps (0x4 / 0x0 only).
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_ARCH92_COMMON_H
#define CHUNK_GATED_DELTA_RULE_FWD_ARCH92_COMMON_H

#include <cstdint>
#include "kernel_operator.h"
#include "../arch35/chunk_gated_delta_rule_fwd_arch35_struct.h"

namespace ChunkGatedDeltaRuleFwdArch92 {
using namespace AscendC;
using FusedTilingData = ChunkGatedDeltaRuleFwdChunk64::FusedTilingData;

constexpr uint32_t kRingChunks = ChunkGatedDeltaRuleFwdChunk64::kRingChunks;
constexpr int kDim = 128;
constexpr int kHalfDim = kDim / 2;
constexpr int64_t kStateElems = kDim * kDim;
constexpr int64_t kChunk = 64;
constexpr uint32_t kHalfRows = kChunk / 2;
constexpr int64_t kChunkElems = kChunk * kDim;
constexpr int64_t kMatrixElems = kChunk * kChunk;
constexpr float kL2NormEps = 1e-6f;
constexpr float kExpSafeLimit = 80.0f;
constexpr uint32_t kKiB = 1024;

// Ascend960DT (arch92) usable UB budget: 376 KiB (leaving 8 KiB top headroom of 384 KiB).
constexpr uint32_t kUbBudget = 376 * kKiB;
constexpr uint32_t kL1Budget = AscendC::TOTAL_L1_SIZE;
constexpr uint32_t kL0ABudget = AscendC::TOTAL_L0A_SIZE;
constexpr uint32_t kL0BBudget = AscendC::TOTAL_L0B_SIZE;
constexpr uint32_t kL0CBudget = AscendC::TOTAL_L0C_SIZE;

enum class BufferType : uint32_t {
    ASCEND_UB,
    ASCEND_CB,
    ASCEND_L0A,
    ASCEND_L0B,
    ASCEND_L0C,
    ASCEND_MAX
};

struct OnChipBuffer {
    template <typename T>
    using Tensor = AscendC::LocalTensor<T>;

    __aicore__ inline OnChipBuffer()
    {
        constexpr uint32_t bufferSize[(uint32_t)BufferType::ASCEND_MAX] = {
            kUbBudget, kL1Budget, kL0ABudget, kL0BBudget, kL0CBudget};
        buffer_[(uint32_t)BufferType::ASCEND_UB] =
            Tensor<uint8_t>(AscendC::TPosition::VECIN, 0, bufferSize[(uint32_t)BufferType::ASCEND_UB]);
        buffer_[(uint32_t)BufferType::ASCEND_CB] =
            Tensor<uint8_t>(AscendC::TPosition::A1, 0, bufferSize[(uint32_t)BufferType::ASCEND_CB]);
        buffer_[(uint32_t)BufferType::ASCEND_L0A] =
            Tensor<uint8_t>(AscendC::TPosition::A2, 0, bufferSize[(uint32_t)BufferType::ASCEND_L0A]);
        buffer_[(uint32_t)BufferType::ASCEND_L0B] =
            Tensor<uint8_t>(AscendC::TPosition::B2, 0, bufferSize[(uint32_t)BufferType::ASCEND_L0B]);
        buffer_[(uint32_t)BufferType::ASCEND_L0C] =
            Tensor<uint8_t>(AscendC::TPosition::CO1, 0, bufferSize[(uint32_t)BufferType::ASCEND_L0C]);
    }

    template <BufferType bufferType, typename Dtype = float>
    __aicore__ inline Tensor<Dtype> GetBuffer(const uint32_t offset) const
    {
        return buffer_[(uint32_t)bufferType][offset].template ReinterpretCast<Dtype>();
    }

private:
    AscendC::LocalTensor<uint8_t> buffer_[(uint32_t)BufferType::ASCEND_MAX];
};

struct ChainLoc {
    uint32_t matrixBase;
    uint32_t normBase;
    int64_t batch;
    int64_t seq;
    int64_t hv;
    int64_t kh;
    int64_t chunkBase;
    int64_t chunks;
    int64_t tokenBegin;
    int64_t tokenEnd;
    int64_t tailRows;
};

struct ChunkWindow {
    int64_t tokenStart;
    int64_t rows;
};

// ---------------- Producer UB Map (248 KiB <= 376 KiB) ----------------
constexpr uint32_t kPUbInputSlotBytes = 16 * kKiB;
constexpr uint32_t kPUbK = 0;
constexpr uint32_t kPUbQ = kPUbK + 2 * kPUbInputSlotBytes;
constexpr uint32_t kPUbKHat = kPUbQ + 2 * kPUbInputSlotBytes;
constexpr uint32_t kPUbQHat = kPUbKHat + 2 * kPUbInputSlotBytes;
constexpr uint32_t kPUbKkt = kPUbQHat + 2 * kPUbInputSlotBytes;
constexpr uint32_t kPUbKktBytes = 16 * kKiB;
constexpr uint32_t kPUbQk = kPUbKkt + kPUbKktBytes;
constexpr uint32_t kPUbQkBytes = 16 * kKiB;
constexpr uint32_t kPUbRatio = kPUbQk + kPUbQkBytes;
constexpr uint32_t kPUbRatioSlotBytes = 16 * kKiB;
constexpr uint32_t kPUbGates = kPUbRatio + 2 * kPUbRatioSlotBytes;
constexpr uint32_t kPUbGateSlotBytes = 2 * kKiB;
constexpr uint32_t kPUbShift = kPUbGates + 3 * kPUbGateSlotBytes;
constexpr uint32_t kPUbScratch = kPUbShift + 6 * 64 * sizeof(uint32_t);
constexpr uint32_t kPUbCumsumExport = kPUbScratch + 64 * sizeof(float);
constexpr uint32_t kPUbEnd = kPUbShift + 2 * kKiB;
static_assert(kPUbCumsumExport + 64 * sizeof(float) <= kPUbEnd);
constexpr uint32_t kPUbEye = kPUbEnd;
constexpr uint32_t kPUbOut = kPUbEye + 16 * kKiB;
constexpr uint32_t kPUbOutSlotBytes = 16 * kKiB;
constexpr uint32_t kPUbEndFinal = kPUbOut + 2 * kPUbOutSlotBytes;
static_assert(kPUbEndFinal <= kUbBudget);

// ---------------- Producer L1 Map (96 KiB <= 512 KiB) ----------------
// Single-chunk cadence on MIX_AIC_1_1 needs 3 K slots and 3 Q slots (chunk % 3).
constexpr uint32_t kPL1SlotBytes = 16 * kKiB;
constexpr uint32_t kPL1SlotCount = 3;
constexpr uint32_t kPL1K = 0;
constexpr uint32_t kPL1QHat = kPL1K + kPL1SlotCount * kPL1SlotBytes;
constexpr uint32_t kPL1End = kPL1QHat + kPL1SlotCount * kPL1SlotBytes;
static_assert(kPL1End <= kL1Budget);

// ---------------- Consumer UB Map (374 KiB <= 376 KiB) ----------------
// Single AIV owns all 64 chunk rows and all 128x128 state rows with zero aliasing.
constexpr uint32_t kCUbStateF = 0;                                   // 64 KiB: [128, 128] FP32
constexpr uint32_t kCUbStateB = kCUbStateF + 64 * kKiB;              // 32 KiB: [128, 128] BF16 NZ (2x16 KiB)
constexpr uint32_t kCUbD = kCUbStateB + 32 * kKiB;                   // 64 KiB: [128, 64]x2 FP32 (aliases InitB)
constexpr uint32_t kCUbP = kCUbD + 64 * kKiB;                        // 2 KiB: decay[0..1] + scratch
constexpr uint32_t kCUbGates = kCUbP + 2 * kKiB;                     // 6 KiB: 3x2 KiB gate/beta/energy slots
constexpr uint32_t kCUbGateSlotBytes = 2 * kKiB;
constexpr uint32_t kCUbShift = kCUbGates + 3 * kCUbGateSlotBytes;    // 2 KiB: scan shift indices
constexpr uint32_t kCUbZero = kCUbShift + 2 * kKiB;                  // 4 KiB: 32x64 BF16 zero pad for tail T
constexpr uint32_t kCUbHExport = kCUbZero + 4 * kKiB;                // 8 KiB: 64x64 BF16 ND strip for WriteH
constexpr uint32_t kCUbHExportBytes = 8 * kKiB;
constexpr uint32_t kCUbOS = kCUbHExport + kCUbHExportBytes;          // 16 KiB: QExp [64, 128] BF16 NZ
constexpr uint32_t kCUbQHat = kCUbOS + 16 * kKiB;                    // 16 KiB: Q slot 0 [64, 128] BF16 NZ
constexpr uint32_t kCUbQ = kCUbQHat + 16 * kKiB;                     // 16 KiB: Q slot 1 [64, 128] BF16 NZ
constexpr uint32_t kCUbKHat = kCUbQ + 16 * kKiB;                     // 16 KiB: K slot 0 [64, 128] BF16 NZ
constexpr uint32_t kCUbK = kCUbKHat + 16 * kKiB;                     // 16 KiB: K slot 1 [64, 128] BF16 NZ
constexpr uint32_t kCUbW = kCUbK + 16 * kKiB;                        // 16 KiB: Kbg [64, 128] BF16 NZ
constexpr uint32_t kCUbU = kCUbW + 16 * kKiB;                        // 16 KiB: Vb [64, 128] BF16 NZ
constexpr uint32_t kCUbV = kCUbU + 16 * kKiB;                        // 32 KiB: V double-buffer [64, 128]x2 BF16
constexpr uint32_t kCUbVSlotBytes = 16 * kKiB;
constexpr uint32_t kCUbVNew = kCUbV + 2 * kCUbVSlotBytes;            // 16 KiB: v_new [64, 64]x2 BF16
constexpr uint32_t kCUbRight = kCUbVNew + 16 * kKiB;                 // 16 KiB: right [64, 64]x2 BF16 NZ
constexpr uint32_t kCUbO = kCUbRight + 16 * kKiB;                    // 16 KiB: O [64, 128] BF16 ND
constexpr uint32_t kCUbEndFinal = kCUbO + 16 * kKiB;                 // 374 KiB
static_assert(kCUbShift + 6 * 64 * sizeof(uint32_t) <= kCUbZero);
static_assert(kCUbEndFinal <= kUbBudget);

// ---------------- Consumer L1 Map (272 KiB <= 512 KiB) ----------------
constexpr uint32_t kCL1Slot16 = 16 * kKiB;
constexpr uint32_t kCL1W = 0;
constexpr uint32_t kCL1U = 32 * kKiB;
constexpr uint32_t kCL1QExp = 80 * kKiB;
constexpr uint32_t kCL1K = 112 * kKiB;
constexpr uint32_t kCL1H0 = 144 * kKiB;
constexpr uint32_t kCL1H1 = 176 * kKiB;
constexpr uint32_t kCL1VNew = 208 * kKiB;
constexpr uint32_t kCL1Right = 224 * kKiB;
constexpr uint32_t kCL1APrime = 240 * kKiB;
constexpr uint32_t kCL1APrimeSlotBytes = 8 * kKiB;
constexpr uint32_t kCL1T = 256 * kKiB;
constexpr uint32_t kCL1TSlotBytes = 8 * kKiB;
constexpr uint32_t kCL1End = kCL1T + 2 * kCL1TSlotBytes;
static_assert(kCL1End <= kL1Budget);

// ---------------- Dual-Consumer (DUAL_CONSUMER=1) Consumer UB Map (262 KiB <= 376 KiB) ----------------
// Each Consumer owns half of V (64 cols when !stateVFirst, or 64 rows when stateVFirst).
// Double-buffered ubO_[2] allows Cube O_h to overlap completely with AIV Right64NzVF.
constexpr uint32_t kCSvUbStateF = 0;                                   // 32 KiB: [128, 64] or [64, 128] FP32
constexpr uint32_t kCSvUbStateB = kCSvUbStateF + 32 * kKiB;            // 16 KiB: [128, 64] or [64, 128] BF16 NZ
constexpr uint32_t kCSvUbD = kCSvUbStateB + 16 * kKiB;                 // 32 KiB: D_h FP32 (aliases 16 KiB InitB)
constexpr uint32_t kCSvUbP = kCSvUbD + 32 * kKiB;                      // 2 KiB: decay[0..1] + scratch
constexpr uint32_t kCSvUbGates = kCSvUbP + 2 * kKiB;                   // 6 KiB: 3x2 KiB gate/beta/energy slots
constexpr uint32_t kCSvUbShift = kCSvUbGates + 3 * kCUbGateSlotBytes;  // 2 KiB: scan shift indices
constexpr uint32_t kCSvUbZero = kCSvUbShift + 2 * kKiB;                // 4 KiB: 32x64 BF16 zero pad for tail T
constexpr uint32_t kCSvUbHExport = kCSvUbZero + 4 * kKiB;              // 16 KiB: [64, 128] or [64, 64] H export
constexpr uint32_t kCSvUbOS = kCSvUbHExport + 16 * kKiB;               // 16 KiB: QExp [64, 128] BF16 NZ
constexpr uint32_t kCSvUbQHat = kCSvUbOS + 16 * kKiB;                  // 16 KiB: Q slot 0 [64, 128]
constexpr uint32_t kCSvUbQ = kCSvUbQHat + 16 * kKiB;                   // 16 KiB: Q slot 1 [64, 128]
constexpr uint32_t kCSvUbKHat = kCSvUbQ + 16 * kKiB;                   // 16 KiB: K slot 0 [64, 128]
constexpr uint32_t kCSvUbK = kCSvUbKHat + 16 * kKiB;                   // 16 KiB: K slot 1 [64, 128]
constexpr uint32_t kCSvUbW = kCSvUbK + 16 * kKiB;                      // 16 KiB: Kbg [64, 128]
constexpr uint32_t kCSvUbU = kCSvUbW + 16 * kKiB;                      // 8 KiB: Vb_h [64, 64] BF16 NZ
constexpr uint32_t kCSvUbV = kCSvUbU + 8 * kKiB;                       // 16 KiB: 2x8 KiB V_h [64, 64] BF16 ND
constexpr uint32_t kCSvUbVSlotBytes = 8 * kKiB;
constexpr uint32_t kCSvUbVNew = kCSvUbV + 2 * kCSvUbVSlotBytes;        // 8 KiB: VNew_h [64, 64] BF16 ND
constexpr uint32_t kCSvUbRight = kCSvUbVNew + 8 * kKiB;                // 8 KiB: Right_h [64, 64] BF16 NZ
constexpr uint32_t kCSvUbO = kCSvUbRight + 8 * kKiB;                   // 16 KiB: 2x8 KiB double-buffered O_h
constexpr uint32_t kCSvUbOSlotBytes = 8 * kKiB;
constexpr uint32_t kCSvUbEndFinal = kCSvUbO + 2 * kCSvUbOSlotBytes;    // 262 KiB
static_assert(kCSvUbShift + 6 * 64 * sizeof(uint32_t) <= kCSvUbZero);
static_assert(kCSvUbEndFinal <= kUbBudget);

// ---------------- Dual-Consumer (DUAL_CONSUMER=1) Consumer L1 Map (192 KiB <= 512 KiB) ----------------
constexpr uint32_t kCSvL1Slot8 = 8 * kKiB;
constexpr uint32_t kCSvL1W = 0;                                        // 32 KiB: 2x16 KiB
constexpr uint32_t kCSvL1U = kCSvL1W + 2 * kCL1Slot16;                 // 16 KiB: 2x8 KiB
constexpr uint32_t kCSvL1QExp = kCSvL1U + 2 * kCSvL1Slot8;             // 32 KiB: 2x16 KiB
constexpr uint32_t kCSvL1K = kCSvL1QExp + 2 * kCL1Slot16;              // 32 KiB: 2x16 KiB
constexpr uint32_t kCSvL1H0 = kCSvL1K + 2 * kCL1Slot16;                // 16 KiB: S_h slot 0
constexpr uint32_t kCSvL1H1 = kCSvL1H0 + kCL1Slot16;                   // 16 KiB: S_h slot 1
constexpr uint32_t kCSvL1VNew = kCSvL1H1 + kCL1Slot16;                 // 8 KiB: VNew_h
constexpr uint32_t kCSvL1Right = kCSvL1VNew + kCSvL1Slot8;             // 8 KiB: Right_h
constexpr uint32_t kCSvL1APrime = kCSvL1Right + kCSvL1Slot8;           // 16 KiB: 2x8 KiB
constexpr uint32_t kCSvL1T = kCSvL1APrime + 2 * kCL1APrimeSlotBytes;   // 16 KiB: 2x8 KiB
constexpr uint32_t kCSvL1End = kCSvL1T + 2 * kCL1TSlotBytes;           // 192 KiB
static_assert(kCSvL1End <= kL1Budget);

// ---------------- L0A / L0B / L0C Maps ----------------
constexpr uint32_t kL0Bank0 = 0;
constexpr uint32_t kL0Bank1 = 32 * kKiB;
constexpr uint32_t kL0APrimeOffset = static_cast<uint32_t>(kChunk * kDim);
static_assert(kL0Bank1 + kL0APrimeOffset * sizeof(bfloat16_t) + kMatrixElems * sizeof(bfloat16_t) <= kL0ABudget);

constexpr uint32_t kL0BSlotBytes = 16 * kKiB;
constexpr uint32_t kL0B0 = 0;
constexpr uint32_t kL0B1 = kL0BSlotBytes;
constexpr uint32_t kL0B2 = 2 * kL0BSlotBytes;
constexpr uint32_t kL0B3 = 3 * kL0BSlotBytes;
static_assert(kL0B3 + kL0BSlotBytes <= kL0BBudget);

constexpr uint32_t kL0C0 = 0;
constexpr uint32_t kL0C1 = 32 * kKiB;
constexpr uint32_t kL0C2 = 96 * kKiB;
constexpr uint32_t kL0CQS0 = 128 * kKiB;
constexpr uint32_t kL0CQS1 = 160 * kKiB;
static_assert(kL0C2 - kL0C1 >= 64 * kKiB);
static_assert(kL0CQS1 + 32 * kKiB <= kL0CBudget);

// ---------------- Cross-Core Flag IDs (0..15; mode 0x4 & 0x0 only) ----------------
// Global all-AIC mode-0 channels (Producer AIC <-> Consumer AIC)
constexpr uint16_t kChunk64BarrierFlagIds[2] = {7, 12};
constexpr uint16_t kChunk64APrimeBarrierFlagIds[2] = {13, 14};

// Global all-AIV mode-0 channels (Producer AIV <-> Consumer AIV)
constexpr uint16_t kChunk64NormalizedKFlagIds[2] = {10, 11};
constexpr uint16_t kChunk64NormalizedQFlagIds[2] = {14, 15};
constexpr uint16_t kChunk64WaveBarrier = 13;

// Producer local 1:1 mode-4 channels (disjoint from all Producer mode-0 IDs!)
constexpr uint16_t kProdKkt = 1;
constexpr uint16_t kProdTDoneFlag = 2;
constexpr uint16_t kProdADoneFlag = 4;
constexpr uint16_t kProdQK = 5;
constexpr uint16_t kProdK = 8;
constexpr uint16_t kProdQ = 9;

// Consumer local 1:1 mode-4 channels (avoid flag 1 reserved by continuous GM->L1 DataCopy)
constexpr uint16_t kConsS1 = 0;
constexpr uint16_t kConsRight = 2;
constexpr uint16_t kConsW = 3;
constexpr uint16_t kConsD = 4;
constexpr uint16_t kConsD1 = kConsD;
constexpr uint16_t kConsOL = 5;
constexpr uint16_t kConsP = 6;
constexpr uint16_t kConsQExp = 7;
constexpr uint16_t kConsRight1 = 8;
constexpr uint16_t kConsP1 = 9;
constexpr uint16_t kConsS = 10;
constexpr uint16_t kConsU = 11;
constexpr uint16_t kConsTailT = 12;
constexpr uint16_t kConsWaveReadDone = 3; // Only used at wave boundary after chain drain

// ---------------- HardEvent IDs (ALL STRICTLY IN 0..5 FOR ARCH92) ----------------
// Cube L0C release FIX_M events: 0..5
constexpr int32_t kL0CReleaseEventCount = 6;
constexpr int32_t kL0CReleaseEventIds[kL0CReleaseEventCount] = {0, 1, 2, 3, 4, 5};

// Producer AIV MTE3_V events: 0..1 (input L1), 2..3 (output GM), 4 (ExportKHat sync)
constexpr int32_t kProdInputMte3EventBase = 0;
constexpr int32_t kProdOutputMte3EventBase = 2;
constexpr int32_t kProdExportKHatMte3VEvent = 4;

// Producer AIV MTE3_MTE2 events: 0..1 (Q/K export), 2..4 (gate export), 5 (wave release)
constexpr int32_t kProdExportReleaseEventIds[2] = {0, 1};
constexpr int32_t kProdGateExportReleaseEventIds[3] = {2, 3, 4};

// Consumer AIV MTE2_V events (strictly 0..5):
//   0, 1: V ping/pong
//   2:    Gate/beta
//   3:    Normalized K (single-chunk cadence)
//   4:    Normalized Q (single-chunk cadence)
//   5:    Initial state (prologue only)
constexpr int32_t kConsVEventIds[2] = {0, 1};
constexpr int32_t kConsGateEvent = 2;
constexpr int32_t kConsKEvent = 3;
constexpr int32_t kConsQEvent = 4;
constexpr int32_t kConsInitStateEvent = 5;

// Consumer AIV MTE3_V events (strictly 0..5):
//   0: H export (WriteH)
//   1: ubOSB, 2: ubW, 3: ubU, 4: ubRight, 5: ubStateB
constexpr int32_t kConsHExportMte3VEvent = 0;

// Consumer AIV V_MTE2 events (strictly 0..4):
//   0: sync zero-pad, 1..2: V release, 3..4: Q release
constexpr int32_t kConsVReleaseEventIds[2] = {1, 2};
constexpr int32_t kConsQReleaseEventIds[2] = {3, 4};

// Consumer AIC MTE1_MTE2 events (strictly 0..3):
//   0..1: T slots, 2..3: APrime slots
constexpr int32_t kConsAPrimeReleaseEventIds[2] = {2, 3};

} // namespace ChunkGatedDeltaRuleFwdArch92

#endif // CHUNK_GATED_DELTA_RULE_FWD_ARCH92_COMMON_H
