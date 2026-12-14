// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>
namespace KdaPrepare::Arch22 {
constexpr uint32_t Rows=64, Dim=128;
constexpr uint32_t RhsReadyBase=8; // Two generation flags, shared AIC/AIV.
constexpr uint32_t LowerChoiceReadyBase=10; // Early classification, before FP32 leaf solve.
// Two independent value-head lanes in each generation; two GM generations.
constexpr uint32_t Payload=0, Raw=0x12000, Lower=0x1A000, Eye=0x1C000;
// Score payload is retired before Lower. BF16 X and the scoped FP32
// merge relays fit before the per-lane selection cache line.
constexpr uint32_t DiagFp32=0x2000, CrossFp32=0x4000, FinalCrossFp32=0x5000;
constexpr uint32_t MergeFp32=0x6000; // All input squares retire before this relay.
constexpr uint32_t InverseChoice=0x10000;
constexpr float FastInverseMaxCoefficient=1.0F/32.0F;
constexpr float MaxFiniteFp32=3.402823466e38F;
static_assert(DiagFp32>=64*64*sizeof(uint16_t));
static_assert(DiagFp32+2*32*32*sizeof(float)==CrossFp32);
static_assert(CrossFp32+32*32*sizeof(float)==FinalCrossFp32);
static_assert(FinalCrossFp32+32*32*sizeof(float)==MergeFp32);
static_assert(MergeFp32+32*32*sizeof(float)<=InverseChoice && InverseChoice+32<Raw);
static_assert(FinalCrossFp32+32*32*sizeof(float)<=InverseChoice);
constexpr uint32_t RhsK=0x1E000, RhsV=0x22000, LaneBytes=0x26000;
constexpr uint32_t SlotBytes=2*LaneBytes, GroupBytes=2*SlotBytes;
// Isolated norm1/preactivated legacy BF16 score record. Shared with Host.
struct LegacyRecord {
    uint32_t raw,lower,eye,rhsK,rhsV,zero,control,bytes;bool extended;
};
#if defined(__clang__)
#define KDA_LEGACY_HD __aicore__
#else
#define KDA_LEGACY_HD
#endif
KDA_LEGACY_HD constexpr LegacyRecord LegacyRecordFor(bool extended) {
    return extended?LegacyRecord{0x1A000,0x22000,0x24000,0x26000,0x2A000,
                                0x2E000,0x32000,0x32200,true}:
                    LegacyRecord{Raw,Lower,Eye,RhsK,RhsV,0,0,LaneBytes,false};
}
#undef KDA_LEGACY_HD
static_assert(LegacyRecordFor(true).bytes%512==0);
static_assert(LegacyRecordFor(true).control+64<=LegacyRecordFor(true).bytes);
static_assert(LegacyRecordFor(true).zero+16384==LegacyRecordFor(true).control);
static_assert(0x8000+288*128*2==LegacyRecordFor(true).raw);
static_assert(LegacyRecordFor(true).raw+32768==LegacyRecordFor(true).lower);
static_assert(LegacyRecordFor(true).rhsV+16384==LegacyRecordFor(true).zero);
static_assert((LegacyRecordFor(true).bytes-LaneBytes)*80==3973120);
// L1 lane changes meaning only after score has drained. Matrix offsets in bytes.
constexpr uint32_t L1LaneBytes=0x18000, L1Bytes=2*L1LaneBytes;
constexpr uint32_t P=0, X=0x2000, Tmp=0x4000, I=0x14000, Power=0x8000;
constexpr uint32_t L1RhsK=0xC000, L1RhsV=0x10000;
constexpr uint32_t FpX0=0x4000,FpX1=0x5000,FpP=0x6000,FpFinalP=0x7000,FpT=0x8000;
static_assert(FpX0>=X+64*64*sizeof(uint16_t) && FpT+32*32*sizeof(float)<=L1RhsK);
static_assert(FpX0+32*32*sizeof(float)==FpX1 && FpX1+32*32*sizeof(float)==FpP);
static_assert(FpP+32*32*sizeof(float)==FpFinalP);
static_assert(FpFinalP+32*32*sizeof(float)==FpT);
constexpr uint32_t UbBytes=0x2F800; // 190 KiB, per AIV.
constexpr uint32_t UbQ=0, UbK=0x8000, UbG=0x10000, UbWork=0x18000;
constexpr uint32_t UbV=0x28000, UbSmall=0x2C000, UbMask=0x2F000;
constexpr uint32_t ZeroSelectMask=640;
static_assert(ZeroSelectMask>=640 && ZeroSelectMask+32<=1024);
constexpr uint32_t InverseStepMask=1024;
static_assert(InverseStepMask>=1024 && InverseStepMask+15*32<=UbBytes-UbMask);
static_assert((12288+2560)*sizeof(float)<=UbV-UbWork);
// FP32 indices in the existing Small UB allocation. FP32 beta DMA ends at
// index 2560 and its BF16 packed output ends at 2592.
constexpr uint32_t ALogCacheSmall=2688, ALogCacheHeads=128;
constexpr uint32_t BetaGatherIndexSmall=2816;
constexpr uint32_t InverseGatherIndexSmall=2944;
static_assert(InverseGatherIndexSmall>=BetaGatherIndexSmall+128);
static_assert(UbSmall+(InverseGatherIndexSmall+128)*sizeof(uint32_t)<=UbMask);
static_assert(31*64*8*sizeof(float)<=UbG-UbQ);
static_assert(BetaGatherIndexSmall>=ALogCacheSmall+ALogCacheHeads);
static_assert(UbSmall+(BetaGatherIndexSmall+128)*sizeof(uint32_t)<=UbMask);
static_assert(ALogCacheSmall>=2592);
static_assert(UbSmall+(ALogCacheSmall+ALogCacheHeads)*sizeof(float)<=UbMask);
constexpr uint32_t MinusOffsetHost(uint32_t band) {
    return 0x8000+band*(band+1)*0x800;
}
static_assert(MinusOffsetHost(3)+64*128*2==0x12000);
static_assert(RhsV+64*128*2==LaneBytes);
static_assert(L1RhsV+64*128*2<=I && I+64*64*2<=L1LaneBytes);
static_assert(UbMask+0x800==UbBytes && UbBytes<=192*1024);
}

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause

#if defined(__clang__)
#define KDA_SL2_HD __aicore__
#else
#define KDA_SL2_HD
#endif
namespace KdaPrepare::Arch22::Sl2 {
// Isolated compact-prefix P0 record; every Host/device consumer uses RecordFor.
constexpr uint64_t KiB = 1024;
struct RecordLayout {
 uint64_t qPlus,kPlus,kMinus,raw,rhsK,rhsV,x,control,bytes;
};
KDA_SL2_HD constexpr RecordLayout RecordFor(uint32_t tokens) {
 const uint64_t rows=tokens<64?tokens:64;
 const uint64_t compact=rows*(rows+1)/2;
 const uint64_t minus=(compact<160?160:compact)*KiB;
 const uint64_t raw=128*KiB+minus;
 return {0,64*KiB,128*KiB,raw,raw+32*KiB,raw+96*KiB,
         raw+160*KiB,raw+176*KiB,raw+180*KiB};
}
KDA_SL2_HD constexpr uint64_t RawBand(uint32_t band) { return uint64_t(band)*8*KiB; }
static_assert(RecordFor(1).bytes==468*KiB && RecordFor(64).bytes==2388*KiB);
static_assert(RecordFor(64).raw==2208*KiB && RecordFor(64).control==2384*KiB);
// Same chunk, adjacent heads. H=1 leaves lane 1 inactive, while it still
// participates in the generation's cross-core credit protocol.
constexpr uint64_t PairCount(uint64_t chunks, uint32_t heads) {
    return chunks * ((static_cast<uint64_t>(heads) + 1) / 2);
}
constexpr uint32_t Head(uint64_t pair, uint32_t heads, uint32_t lane) {
    return static_cast<uint32_t>(2 * (pair % ((heads + 1) / 2)) + lane);
}
constexpr uint64_t Chunk(uint64_t pair, uint32_t heads) {
    return pair / ((static_cast<uint64_t>(heads) + 1) / 2);
}
constexpr uint64_t Nz(uint32_t row, uint32_t column, uint32_t rows) {
    return (static_cast<uint64_t>(column) / 8 * rows + row) * 8 + column % 8;
}
static_assert(PairCount(128, 96) == 6144);
static_assert(RawBand(3)+8*KiB==32*KiB);
static_assert(Nz(0, 128, 64) * 4 == 32768);
} // namespace KdaPrepare::Arch22::Sl2

#undef KDA_SL2_HD
