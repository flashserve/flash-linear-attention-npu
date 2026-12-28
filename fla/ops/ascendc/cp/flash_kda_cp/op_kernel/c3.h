// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include "flash_kda_cp.h"
#include "scan_layout.h"
#define FLA_CP_HOST_DEVICE __host__ __aicore__
#define FLA_CP_DEVICE_SPLIT
#include "prepare_split.h"
#undef FLA_CP_DEVICE_SPLIT

namespace FlashKdaCp {
#ifndef FLA_CP_CUT_PARTS
#define FLA_CP_CUT_PARTS 0
#endif
#ifndef FLA_CP_SCAN_PIPELINE
#define FLA_CP_SCAN_PIPELINE 0
#endif
#ifndef FLA_CP_LOCAL_X
#define FLA_CP_LOCAL_X 0
#endif
constexpr bool LOCAL_X = FLA_CP_LOCAL_X != 0;

// Only the private CP Prepare instance produces -W. Apply its sign to all
// products, including the FP32 summary and the partial-tile output path.
__aicore__ inline void ApplyWeight(LocalTensor<float> dst, LocalTensor<float> product, int count)
{
    if constexpr (LOCAL_X) {
        Add(dst, dst, product, count);
    } else {
        Sub(dst, dst, product, count);
    }
}

constexpr bool PREFETCH_SCAN = FLA_CP_SCAN_PIPELINE != 0;
constexpr bool EARLY_WEIGHTS = FLA_CP_SCAN_PIPELINE == 2;
// A distance has its own pair of [B, A] channels per worker and per AIV.
// SHMEM slots are disjoint across levels even for skewed producer progress.
constexpr int LEVELS = Contract::Levels;
// Keep the seed, local mailboxes and remote channel addresses stable
// across every plan in the same collective session.
#ifdef FLA_CP_MIX
constexpr int ArenaGroups = FLA_CP_BASE_BANKS + FLA_CP_HELPER_BANKS; // Storage only.
constexpr int HelperSlots = Contract::SlotsPerHelper;
#else
constexpr int ArenaGroups = FLA_CP_BASE_BANKS;
constexpr int HelperSlots = FLA_CP_HELPER_BANKS == 8 ? 2 : 4;
#endif
#ifndef FLA_CP_RESIDENT_TILES
#define FLA_CP_RESIDENT_TILES 64
#endif
constexpr int CACHE_TILES = FLA_CP_RESIDENT_TILES;
static_assert(CACHE_TILES == 64 || CACHE_TILES == 128);
#ifdef FLA_CP_OVERLAP_SCAN
constexpr bool OVERLAP_SCAN = true;
#else
constexpr bool OVERLAP_SCAN = false;
#endif

// The side buffer holds an odd wave prefix or a long segment tail. A summary consumes
// logical tiles in order even when the physical slot wraps back to the main bank.
struct Links {
    int left[LEVELS];
    int right[LEVELS];
};

struct Summary {
    float b[K * K];
    float a[K * K];
};

#ifdef FLA_CP_DYNAMIC
// Populated once per shape outside the timed call. Only a local PE may
// follow its own GM addresses. Remote accesses use the symmetric channels.
struct ScanCache {
    GM_ADDR prepare;
    __gm__ float *gk, *product, *delta;
    __gm__ bfloat16_t *w, *u, *kg, *aqk, *qg, *shadow, *x;
    __gm__ uint8_t (*slots)[2][2][LANE_BYTES];
    __gm__ uint8_t (*shift)[LANE_BYTES];
    __gm__ uint8_t (*cutChannel)[2][LANE_BYTES];
    GM_ADDR turn;
#ifdef FLA_CP_SESSION
    __gm__ int32_t* poison;
#else
    int mainTiles;
#endif
};
static_assert(sizeof(ScanCache) <= 2 * LINE_BYTES);
struct ScanGroup {
    ScanCache cache;
    uint8_t pad[4096 - sizeof(ScanCache) - 2 * LINE_BYTES - Contract::SignalLines * LINE_BYTES];
    int32_t error[2][LINE_BYTES / sizeof(int32_t)];
    // Lines 0..3 publish columns, 4..7 retire them. Slice uses lines 12..15.
    uint8_t localSignals[Contract::SignalLines * LINE_BYTES];
    Summary right, left;
    float w[TILE], kg[TILE];
};
static_assert(offsetof(ScanGroup, localSignals) == 4096 - Contract::SignalLines * LINE_BYTES);
static_assert(offsetof(ScanGroup, right) == 4096);
static_assert(sizeof(ScanGroup) % 4096 == 0);
#else
using ScanCache = TileCache<CACHE_TILES>;
struct ScanGroup {
    TileCache<CACHE_TILES> cache;
    Summary right, left;
    float w[TILE], kg[TILE];
    uint8_t slots[LEVELS][2][2][LANE_BYTES];
    uint8_t shift[2][LANE_BYTES];
    int32_t error[2][LINE_BYTES / sizeof(int32_t)];
    // Otherwise a 128-byte skew per worker misaligns W, H and WA.
    uint8_t padding[128];
#ifdef FLA_CP_FAMILY
    // Neither C1 direction nor its local Zigzag turn may alias a matrix
    // payload or an old Ready/Ack when a session changes algorithms.
    uint8_t cutChannel[2][2][LANE_BYTES];
    uint8_t turn[STATE_BYTES];
    uint8_t localSignals[4096 - 8 * LINE_BYTES];
#endif
};
static_assert(sizeof(ScanGroup) * FLA_CP_BASE_BANKS < (188ULL << 20));
static_assert(sizeof(ScanGroup) % 4096 == 0);

#endif
#ifdef FLA_CP_DYNAMIC
__aicore__ inline __gm__ ScanCache& Channels(__gm__ ScanGroup& g) { return g.cache; }
#else
__aicore__ inline __gm__ ScanGroup& Channels(__gm__ ScanGroup& g) { return g; }
#endif
__aicore__ inline int MainTiles(const __gm__ ScanCache& s)
{
#if defined(FLA_CP_DYNAMIC) && !defined(FLA_CP_SESSION)
    return s.mainTiles;
#else
    return CACHE_TILES;
#endif
}
__aicore__ inline int CacheIndex(const __gm__ ScanCache& s, int tile, int alternate, int offset = 0)
{
    if constexpr (OVERLAP_SCAN) {
#if defined(FLA_CP_SCAN_VARIANT) && !FLASH_KDA_CP_ASSISTED
        // A negative alternate locates a complete rotating summary window.
        if (alternate < 0) return tile - alternate;
#endif
        return tile < alternate ? MainTiles(s) + tile : tile + offset;
    }
    return tile + offset;
}

// File order is dependency order, not execution order. Each fragment
// belongs to this namespace and inherits the selected template family.
#include "compute/matrix.inc"
#include "communication/exchange.inc"
#include "compute/combine.inc"
#include "communication/prefix_slots.inc"
#include "schedule/prefix.inc"
#include "compute/output_cube.inc"
#include "compute/summary_cube.inc"
#include "communication/helper_join.inc"
#include "compute/summary.inc"
#include "compute/recurrence.inc"
#include "compute/inputs.inc"
#include "communication/cache_transfer.inc"
#include "compute/prepare.inc"
#include "communication/cut.inc"
#include "schedule/direct.inc"
#include "compute/paired_step.inc"
#include "schedule/paired.inc"
#include "schedule/columns.inc"
#include "schedule/assisted.inc"

#ifdef FLA_CP_SESSION
#include "c3_multiroot.h"
#endif

#include "compute/private_tail.inc"
#include "schedule/scan.inc"
} // namespace FlashKdaCp
