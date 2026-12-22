/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Shared on-chip buffers and chunk64 sparse contracts, layouts and helpers.
 * Concrete Vector/Cube math and Producer/Consumer schedules stay in arch35.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_GDN_COMMON_H
#define CHUNK_GATED_DELTA_RULE_FWD_GDN_COMMON_H

#include <cstdint>
#include "kernel_operator.h"
#include "arch35/chunk_gated_delta_rule_fwd_arch35_struct.h"

namespace GdnFwdCommon {

// Shared by coefficient generation, chunk32 and chunk64. Offsets are in bytes.
struct HardwareInfo {
    static uint32_t const l1Size = AscendC::TOTAL_L1_SIZE;
    static uint32_t const l0ASize = AscendC::TOTAL_L0A_SIZE;
    static uint32_t const l0BSize = AscendC::TOTAL_L0B_SIZE;
    static uint32_t const l0CSize = AscendC::TOTAL_L0C_SIZE;
    static uint32_t const ubSize = AscendC::GetUBSizeInBytes();
};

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

public:
    __aicore__ inline OnChipBuffer()
    {
        constexpr uint32_t bufferSize[(uint32_t)BufferType::ASCEND_MAX] = {
            HardwareInfo::ubSize, HardwareInfo::l1Size, HardwareInfo::l0ASize,
            HardwareInfo::l0BSize, HardwareInfo::l0CSize};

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

// Fused forward uses 128-wide heads for both chunk sizes.
constexpr int kDim = 128;
constexpr int kHalfDim = kDim / 2;
constexpr int64_t kStateElems = kDim * kDim;
constexpr float kL2NormEps = 1e-6f;
constexpr float kExpSafeLimit = 80.0f;
constexpr uint32_t kKiB = 1024;
constexpr uint16_t kAiv1FlagOffset = 16;
constexpr AscendC::FixpipeConfig kFixUbNz2Nd = {AscendC::CO2Layout::ROW_MAJOR, true};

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

} // namespace GdnFwdCommon

namespace ChunkGatedDeltaRuleFwdChunk64 {
using namespace AscendC;
using namespace GdnFwdCommon;

constexpr int64_t kChunk = 64;
constexpr uint32_t kHalfRows = kChunk / 2;
constexpr int64_t kChunkElems = kChunk * kDim;
constexpr int64_t kMatrixElems = kChunk * kChunk;

// Producer/Consumer absolute memory maps and capacity assertions.
constexpr uint32_t kUbBudget = HardwareInfo::ubSize;

// Each AIV owns one full 64-row chunk per pair iteration.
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
// Three gate slots cover the current inverse, next preprocess and the load issued for the following preprocess.
constexpr uint32_t kPUbGateSlotBytes = 2 * kKiB;
constexpr uint32_t kPUbShift = kPUbGates + 3 * kPUbGateSlotBytes;
constexpr uint32_t kPUbScratch = kPUbShift + 6 * 64 * sizeof(uint32_t);
// Keep the optional public-cumsum conversion separate from GateRatioSafe's scalar scratch.
constexpr uint32_t kPUbCumsumExport = kPUbScratch + 64 * sizeof(float);
constexpr uint32_t kPUbEnd = kPUbShift + 2 * kKiB;
static_assert(kPUbCumsumExport + 64 * sizeof(float) <= kPUbEnd);
constexpr uint32_t kPUbEye = kPUbEnd;
// T and APrime own a private pair-parity region instead of borrowing the dead halves of the normalized K slot.
constexpr uint32_t kPUbOut = kPUbEye + 16 * kKiB;
constexpr uint32_t kPUbOutSlotBytes = 16 * kKiB;
constexpr uint32_t kPUbEndFinal = kPUbOut + 2 * kPUbOutSlotBytes;
static_assert(kPUbEndFinal <= kUbBudget);

// Six full-chunk K/Q L1 slots: each lane of a pair owns a private slot so the odd AIV's upload never overwrites the even chunk still feeding KKT/QK.
constexpr uint32_t kPL1SlotBytes = 16 * kKiB;
constexpr uint32_t kPL1SlotCount = 6;
constexpr uint32_t kPL1K = 0;
constexpr uint32_t kPL1QHat = kPL1K + kPL1SlotCount * kPL1SlotBytes;
constexpr uint32_t kPL1QSlotBytes = kPL1SlotBytes;
constexpr uint32_t kPL1End = kPL1QHat + kPL1SlotCount * kPL1QSlotBytes;
static_assert(kPL1End <= HardwareInfo::l1Size);

// Consumer UB, per AIV.
constexpr uint32_t kCUbStateF = 0;
constexpr uint32_t kCUbStateB = 32 * kKiB;
constexpr uint32_t kCUbD = 48 * kKiB;
constexpr uint32_t kCUbP = 80 * kKiB;
constexpr uint32_t kCUbOS = 96 * kKiB;
constexpr uint32_t kCUbQHat = 112 * kKiB;
constexpr uint32_t kCUbKHat = 120 * kKiB;
constexpr uint32_t kCUbU = 128 * kKiB;
// v_new uses this UB only for right generation; O uses a separate L0C->L1 Fixpipe.
constexpr uint32_t kCUbVNew = 136 * kKiB;
constexpr uint32_t kCUbRight = 144 * kKiB;
constexpr uint32_t kCUbW = 152 * kKiB;
constexpr uint32_t kCUbQ = 160 * kKiB;
constexpr uint32_t kCUbK = 168 * kKiB;
constexpr uint32_t kCUbZero = 176 * kKiB;
constexpr uint32_t kCUbO = 180 * kKiB;
constexpr uint32_t kCUbGates = 188 * kKiB;
constexpr uint32_t kCUbGateSlotBytes = 2 * kKiB;
constexpr uint32_t kCUbShift = kCUbGates + 3 * kCUbGateSlotBytes;
// V is double-buffered by chunk parity: iteration i issues the chunk i+2 load while ComputeNextVb consumes the chunk i+1 buffer.
constexpr uint32_t kCUbV = 200 * kKiB;
constexpr uint32_t kCUbVSlotBytes = 8 * kKiB;
static_assert(kCUbShift + 6 * 64 * sizeof(uint32_t) <= kCUbV);
constexpr uint32_t kCUbEnd = kCUbV + 2 * kCUbVSlotBytes;
// Optional public h export uses one 64x64 BF16 ND half-tile per conversion.
constexpr uint32_t kCUbHExport = kCUbEnd;
constexpr uint32_t kCUbHExportBytes = 8 * kKiB;
constexpr uint32_t kCUbEndFinal = kCUbHExport + kCUbHExportBytes;
static_assert(kCUbEndFinal <= kUbBudget);

// Consumer L1 uses chunk-parity slots for values whose next-chunk upload can overlap the current Cube consumer.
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
// T keeps one slot per pair lane: the even chunk loads both tiles back-to-back after a single pair-granular mode-0 join, like the normalized K/Q loads.
constexpr uint32_t kCL1T = 256 * kKiB;
constexpr uint32_t kCL1TSlotBytes = 8 * kKiB;
constexpr uint32_t kCL1End = kCL1T + 2 * kCL1TSlotBytes;
static_assert(kCL1End <= HardwareInfo::l1Size);

// QExp and APrime coexist, so the QS operand load never waits for the T@Vb mmad and never invalidates APrime.
constexpr uint32_t kL0Bank0 = 0;
constexpr uint32_t kL0Bank1 = 32 * kKiB;
constexpr uint32_t kL0APrimeOffset = static_cast<uint32_t>(kChunk * kDim); // elements inside bank1

// L0B: four 16 KiB slots so the T@W / T@Vb operands (W, Vb), the two H halves (consumed by both QS and W@S) and the D operands never share a slot.
constexpr uint32_t kL0BSlotBytes = 16 * kKiB;
constexpr uint32_t kL0B0 = 0;                  // W (T@W B), then dB (D-C1 B)
constexpr uint32_t kL0B1 = kL0BSlotBytes;      // Vb (T@Vb B), then dB2 (D-C2 B)
constexpr uint32_t kL0B2 = 2 * kL0BSlotBytes;  // H first half (QS C1, W@S C1)
constexpr uint32_t kL0B3 = 3 * kL0BSlotBytes;  // H second half (QS C2, W@S C2), then vNew
static_assert(kL0B3 + kL0BSlotBytes <= HardwareInfo::l0BSize);

// QS/O keep one 32 KiB accumulator per chunk parity so QS never waits for the previous chunk's O Fixpipe.
constexpr uint32_t kL0C0 = 0;                // T@Vb + W@S accumulator (32 KiB)
constexpr uint32_t kL0C1 = 32 * kKiB;        // D halves (2 x 32 KiB)
constexpr uint32_t kL0C2 = 96 * kKiB;        // T@W scratch (32 KiB)
constexpr uint32_t kL0CQS0 = 128 * kKiB;     // QS/O accumulator, even chunks
constexpr uint32_t kL0CQS1 = 160 * kKiB;     // QS/O accumulator, odd chunks
static_assert(kL0C2 - kL0C1 >= 64 * kKiB);   // D keeps two 128x64 panels
static_assert(kL0CQS1 + 32 * kKiB <= HardwareInfo::l0CSize);

// Cross-core generation IDs and synchronization primitives.

// AIC mode-0 T/APrime channels.
constexpr uint16_t kChunk64BarrierFlagIds[2] = {7, 12};
constexpr uint16_t kChunk64APrimeBarrierFlagIds[2] = {13, 14};
// Producer-internal mode-2 pair-completion flags: each AIV sets after its UB->GM store of the pair's lane, so one AIC wait covers both lanes.
constexpr uint16_t kProdTPairDoneFlag = 2;
constexpr uint16_t kProdAPairDoneFlag = 4;
// AIV mode-0 normalized K/Q readiness channels, indexed by pair parity.
constexpr uint16_t kChunk64NormalizedKFlagIds[2] = {10, 11};
constexpr uint16_t kChunk64NormalizedQFlagIds[2] = {14, 15};

// Wave reuse: Consumer AIC -> its two AIVs (mode 2), then all AIVs (mode 0).
constexpr uint16_t kConsWaveReadDone = 3;
constexpr uint16_t kChunk64WaveBarrier = 13;

// Independent L0C accumulator release event IDs.
constexpr int32_t kL0CReleaseEventCount = 6;
constexpr int32_t kL0CReleaseEventIds[kL0CReleaseEventCount] = {0, 1, 2, 3, 4, 5};

// Producer synchronization IDs and L1 slot mapping.
constexpr uint16_t kProdKkt = 1;
constexpr uint16_t kProdK = 8;
constexpr uint16_t kProdQ = 9;
constexpr uint16_t kProdQK = 10;
constexpr int32_t kProdInputMte3EventBase = 0;
constexpr int32_t kProdOutputMte3EventBase = 2;
// One MTE3->MTE2 release per raw-input parity slot.
constexpr int32_t kProdExportReleaseEventIds[2] = {0, 1};
// Gate exports use independent modulo-3 releases on MTE3->MTE2.
constexpr int32_t kProdGateExportReleaseEventIds[3] = {2, 3, 4};

// Each pair lane owns a private L1 K/Q slot: the odd AIV's upload must never overwrite the even chunk still feeding KKT/QK.

// Consumer readiness, release and panel-synchronization IDs.
constexpr uint16_t kConsRight = 2;
constexpr uint16_t kConsW = 3;
constexpr uint16_t kConsD = 4;
constexpr uint16_t kConsOL = 5;
constexpr uint16_t kConsP = 6; // Continuous GM->L1 DataCopy reserves mode-4 flags 1/17.
constexpr uint16_t kConsD1 = kConsD; // Ordered C1/C2 generations share one mode-4 channel.
constexpr uint16_t kConsRight1 = 8;
constexpr uint16_t kConsP1 = 9;
constexpr uint16_t kConsS = 10;
constexpr uint16_t kConsU = 11;
// Tail T padding is cleared by both AIVs before the even-lane AIC loads the pair's T tiles.
constexpr uint16_t kConsTailT = 12;
constexpr uint16_t kConsS1 = 0;
constexpr uint16_t kConsQExp = 7; // Continuous GM->L1 DataCopy reserves mode-4 flags 1/17.
// V ready events per parity slot; K uses 0/1, initial state 2, Q 4/5.
constexpr int32_t kConsVEventIds[2] = {3, 6};
// Gate/beta readiness gets a dedicated event: a blanket publish would cover every prior MTE2 transfer (V, normalized K/Q), not just the gate loads.
constexpr int32_t kConsGateEvent = 7;
// Each parity slot owns an ID: consecutive SetFlag on one pipe+ID without an intervening wait is undefined behavior, and the chain tail's last two releases would land back-to-back on a single shared ID.
constexpr int32_t kConsVReleaseEventIds[2] = {1, 2};
// V->MTE2 release guarding each normalized-Q UB slot (ubQHat_/ubQ_) against the chunk+2 load.
constexpr int32_t kConsQReleaseEventIds[2] = {3, 4};
// MTE1->MTE2 releases guarding l1APrime_ against the next pair's GM loads.
constexpr int32_t kConsAPrimeReleaseEventIds[2] = {2, 3};

} // namespace ChunkGatedDeltaRuleFwdChunk64

#endif // CHUNK_GATED_DELTA_RULE_FWD_GDN_COMMON_H
