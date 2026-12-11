// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>

#if defined(__clang__)
#define KDA_SL2_HD __aicore__
#else
#define KDA_SL2_HD
#endif
namespace KdaPrepare::Arch22::Sl2 {
// Isolated compact-prefix P0 record; every Host/device consumer uses RecordFor.
constexpr uint64_t KiB = 1024;
struct RecordLayout {
 uint64_t qPlus,kPlus,kMinus,raw,rhsK,rhsV,p,x,relay0,relay1,identity,merge,control,bytes;
};
KDA_SL2_HD constexpr RecordLayout RecordFor(uint32_t tokens) {
 const uint64_t rows=tokens<64?tokens:64;
 const uint64_t compact=rows*(rows+1)/2;
 const uint64_t minus=(compact<160?160:compact)*KiB;
 const uint64_t raw=128*KiB+minus;
 return {0,64*KiB,128*KiB,raw,raw+32*KiB,raw+96*KiB,
         raw+160*KiB,raw+176*KiB,raw+192*KiB,raw+208*KiB,
         raw+224*KiB,raw+240*KiB,raw+244*KiB,raw+248*KiB};
}
KDA_SL2_HD constexpr uint64_t RawBand(uint32_t band) { return uint64_t(band)*8*KiB; }
static_assert(RecordFor(1).bytes==536*KiB && RecordFor(64).bytes==2456*KiB);
static_assert(RecordFor(64).raw==2208*KiB && RecordFor(64).control==2452*KiB);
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
