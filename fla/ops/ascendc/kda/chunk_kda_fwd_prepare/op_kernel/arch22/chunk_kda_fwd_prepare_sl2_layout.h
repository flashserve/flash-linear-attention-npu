// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>

namespace KdaPrepare::Arch22::Sl2 {
// Byte offsets within one (core, generation, head-lane) record. Keep the
// fixed 32 KiB raw band layout used by the existing Fixpipe/Lower pair.
constexpr uint64_t KiB = 1024;
constexpr uint64_t QPlus = 0 * KiB;
constexpr uint64_t KPlus = 64 * KiB;
constexpr uint64_t KMinus = 128 * KiB;
constexpr uint64_t Raw = 288 * KiB;
constexpr uint64_t RhsK = 320 * KiB;
constexpr uint64_t RhsV = 384 * KiB;
constexpr uint64_t P = 448 * KiB;
constexpr uint64_t X = 464 * KiB;
constexpr uint64_t Relay0 = 480 * KiB;
constexpr uint64_t Relay1 = 496 * KiB;
constexpr uint64_t Relay2 = 512 * KiB;
constexpr uint64_t Merge = 528 * KiB;
constexpr uint64_t Control = 532 * KiB;
constexpr uint64_t LaneBytes = 536 * KiB;
constexpr uint64_t GroupBytes = 4 * LaneBytes;
static_assert(Raw + 32 * KiB == RhsK);
static_assert(Control + 4 * KiB == LaneBytes);

constexpr uint64_t Record(uint64_t core, uint32_t generation, uint32_t lane) {
    return core * GroupBytes + (2 * generation + lane) * LaneBytes;
}
constexpr uint64_t RawBand(uint32_t band) {
    return Raw + static_cast<uint64_t>(band) * 8 * KiB;
}
constexpr uint64_t RawElement(uint32_t band, uint32_t row, uint32_t column) {
    return RawBand(band) + 4ULL * (static_cast<uint64_t>(row) * 64 + column);
}
constexpr uint64_t KMinusBand(uint32_t band, uint32_t paddedKeyDim) {
    return KMinus + 4ULL * 16 * (static_cast<uint64_t>(band) * (band + 1) / 2) * paddedKeyDim;
}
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
static_assert(RawElement(3, 31, 63) + 4 == RhsK);
static_assert(Nz(0, 128, 64) * 4 == 32768);
} // namespace KdaPrepare::Arch22::Sl2
