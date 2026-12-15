// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>

#if defined(__clang__)
#define KDA_SMALL_HD __aicore__
#else
#define KDA_SMALL_HD
#endif

namespace KdaPrepare::Arch22::Small {

// Small keys only. Bits 0..6 carry the 7-bit optional output mask and bit 7
// (0x80) flags its presence; bits 8..15 encode K, 16..23 encode V,
// 24..30 encode rows (1..64), bit 31 selects adaptive scoring.
KDA_SMALL_HD constexpr uint32_t PackVariant(uint32_t k, uint32_t v, uint32_t rows,
                                            bool adaptive, uint32_t outMask = 0x7FU) {
    return 0x80U | (outMask & 0x7FU) | (k << 8) | (v << 16) | (rows << 24) |
           (uint32_t(adaptive) << 31);
}
KDA_SMALL_HD constexpr uint32_t KeyDim(uint32_t v) { return (v >> 8) & 255U; }
KDA_SMALL_HD constexpr uint32_t ValueDim(uint32_t v) { return (v >> 16) & 255U; }
KDA_SMALL_HD constexpr uint32_t MaxRows(uint32_t v) { return (v >> 24) & 127U; }
KDA_SMALL_HD constexpr uint32_t Adaptive(uint32_t v) { return v >> 31; }
static_assert(MaxRows(PackVariant(128, 128, 64, true)) == 64);

// This layout is private to the small-KV Prepare key. All offsets are byte
// offsets. A record belongs to exactly one (core, generation, head lane).
constexpr uint64_t KiB = 1024;
constexpr uint64_t Matrix64 = 64ULL * 64 * sizeof(float);
constexpr uint64_t RawScore = 32 * KiB; // Four 8-KiB Fixpipe bands.
constexpr uint64_t ControlBytes = 4 * KiB;

KDA_SMALL_HD constexpr uint32_t Pad(uint32_t dim) { return dim <= 64 ? 64 : 128; }
KDA_SMALL_HD constexpr uint32_t PadValue(uint32_t dim) {
    return dim == 32 ? 32 : Pad(dim);
}
KDA_SMALL_HD constexpr bool Supported(uint32_t key, uint32_t value) {
    return (key == 60 && value == 60) ||
           (key == 64 && (value == 64 || value == 32)) ||
           (key == 100 && value == 100) ||
           (key == 128 && value == 128);
}

struct RecordLayout {
    uint64_t qPlus, kPlus, kMinus, raw, rhsK, rhsV;
    // p, relay0, relay1, identity (4 x 16 KiB = 64 KiB/record, ~5 MiB across
    // 20 cores x 4 records) are intentionally retained after UB LeafInverse64
    // adoption to keep RecordFor static layout and tiling/device workspace
    // offsets unchanged without touching unrelated layout contracts.
    uint64_t p, x, relay0, relay1, identity, control, bytes;
};

KDA_SMALL_HD constexpr RecordLayout RecordFor(uint32_t key, uint32_t value) {
    const uint64_t kp = Pad(key), vp = PadValue(value);
    const uint64_t q = 64 * kp * sizeof(float);
    const uint64_t minus = 16 * (1 + 2 + 3 + 4) * kp * sizeof(float);
    const uint64_t rv = 64 * vp * sizeof(float);
    const uint64_t raw = 2 * q + minus;
    const uint64_t rhsK = raw + RawScore;
    const uint64_t rhsV = rhsK + q;
    const uint64_t p = rhsV + rv;
    return {0, q, 2 * q, raw, rhsK, rhsV,
            p, p + Matrix64, p + 2 * Matrix64,
            p + 3 * Matrix64, p + 4 * Matrix64,
            p + 5 * Matrix64, p + 5 * Matrix64 + ControlBytes};
}

KDA_SMALL_HD constexpr uint64_t RecordBase(uint32_t core, uint32_t generation,
                              uint32_t lane, RecordLayout layout) {
    return (static_cast<uint64_t>(core) * 4 + 2 * generation + lane) *
           layout.bytes;
}
KDA_SMALL_HD constexpr uint64_t WorkspaceBytes(uint32_t coreCount, RecordLayout layout) {
    return static_cast<uint64_t>(coreCount) * 4 * layout.bytes;
}
KDA_SMALL_HD constexpr uint64_t KMinusBand(uint32_t band, uint32_t paddedKey) {
    return 16ULL * (band * (band + 1) / 2) * paddedKey * sizeof(float);
}
KDA_SMALL_HD constexpr uint64_t RawBand(uint32_t band) { return band * 8 * KiB; }

struct L1Layout {
    uint64_t scoreA, scoreB, rk, rv, x, p, pNext, identity, relay, bytes;
};
KDA_SMALL_HD constexpr L1Layout L1For(uint32_t key, uint32_t value) {
    const uint64_t kp = Pad(key), vp = PadValue(value);
    const uint64_t scoreB = 32 * kp * sizeof(float);
    const uint64_t rk = scoreB + 64 * kp * sizeof(float);
    const uint64_t rv = rk + 64 * kp * sizeof(float);
    const uint64_t x = rv + 64 * vp * sizeof(float);
    return {0, scoreB, rk, rv, x, x + Matrix64,
            x + 2 * Matrix64, x + 3 * Matrix64,
            x + 4 * Matrix64, x + 5 * Matrix64};
}

// This is a conservative sum of simultaneously live UB regions, not a
// promise that a specific TPipe allocation will fit. The kernel build and
// device resource report remain mandatory before enabling the new key.
KDA_SMALL_HD constexpr uint64_t UbPeak(uint32_t key, uint32_t value,
                          uint32_t inputBytes) {
    const uint64_t kp = Pad(key), vp = PadValue(value);
    const uint64_t g = 64 * kp * sizeof(float);
    const uint64_t qBand = 16 * kp * sizeof(float);
    const uint64_t v = 64 * vp * sizeof(float);
    const uint64_t raw = 16 * kp * inputBytes;
    return 2 * g + 2 * qBand + v + raw + 3 * Matrix64 + 8 * KiB;
}

static_assert(Supported(60, 60) && Supported(64, 64) &&
              Supported(100, 100) && Supported(128, 128) &&
              Supported(64, 32) && !Supported(128, 64));
static_assert(RecordFor(60, 60).bytes == 225280);
static_assert(RecordFor(64, 32).bytes == 217088);
static_assert(RecordFor(100, 100).bytes == 331776);
static_assert(RecordFor(128, 128).bytes == 331776);
static_assert(L1For(64, 32).bytes == 131072);
static_assert(L1For(128, 128).bytes == 196608);
static_assert(UbPeak(128, 128, 4) == 180224);
static_assert(RawBand(3) + 8 * KiB == RawScore);
static_assert(KMinusBand(4, 128) == 81920);

} // namespace KdaPrepare::Arch22::Small
#undef KDA_SMALL_HD

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#if defined(__clang__)
#define KDA_ADAPTIVE_HD __aicore__
#else
#define KDA_ADAPTIVE_HD
#endif
namespace KdaPrepare::Arch22::Small {
KDA_ADAPTIVE_HD constexpr uint64_t AdaptiveMinusRows(uint32_t rows) {
    uint64_t total=0;
    for(uint32_t i=1;i<=rows;++i)total+=((i+15U)/16U)*16U;
    return total;
}
KDA_ADAPTIVE_HD constexpr uint64_t AdaptiveArenaBytes(uint32_t rows,uint32_t key) {
    return AdaptiveMinusRows(rows)*Pad(key)*sizeof(float);
}
KDA_ADAPTIVE_HD constexpr uint64_t AdaptiveBase(uint32_t core,uint32_t slot,
    uint32_t lane,uint32_t cores,uint32_t rows,uint32_t key,uint32_t value) {
    return static_cast<uint64_t>(cores)*4*RecordFor(key,value).bytes+
        (static_cast<uint64_t>(core)*4+slot*2+lane)*AdaptiveArenaBytes(rows,key);
}
static_assert(AdaptiveMinusRows(64)==2560 && AdaptiveMinusRows(1)==16);
static_assert(AdaptiveArenaBytes(64,128)==1310720);
}
#undef KDA_ADAPTIVE_HD
