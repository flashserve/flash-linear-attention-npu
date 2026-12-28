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

#include "compute/matrix.inc"

#include "communication/exchange.inc"

#include "compute/combine.inc"

#include "communication/prefix_slots.inc"

template<bool Folded = false>
__aicore__ inline void MatrixPrefix(__gm__ ScanGroup& group, GM_ADDR zero, const __gm__ Links& links,
                                   Segment seg, int ticket, GM_ADDR mail = nullptr)
{
    for (int d = 0; d < LEVELS; ++d) {
        const int left = links.left[d], right = links.right[d];
        if (left < 0 && right < 0) {
            continue;
        }
        // Before round d, a prefix covering the chain origin has no
        // remaining consumer of A. Sender offset < 2^d is equivalent to
        // receiver offset < 2^(d+1). Lane zero owns that entire B message.
        const bool sendState = PipelineScan && left < 0;
        const bool readState = PipelineScan && (d + 1 == LEVELS || links.left[d + 1] < 0);
        auto slot = Folded ? mail + d * 4 * LANE_BYTES : Bytes(Channels(group).slots[d]);
        auto& incoming = *reinterpret_cast<__gm__ Summary*>(slot);
        const int lane = GetSubBlockIdx();
        StateChannel channel(slot, sizeof(Summary) + lane * 2 * LINE_BYTES);
        // Join both final stores before lane zero reads the other half of B.
        if (right >= 0) {
            if ASCEND_IS_AIV {
                CrossCoreSetFlag<2, PIPE_MTE3>(6);
                CrossCoreWaitFlag<2, PIPE_MTE2>(7);
                if (!sendState || lane == 0) {
                    const int off = lane * STATE_BYTES;
                    aclshmem_putmem_signal(slot + off, Bytes(&group.right) + off, STATE_BYTES,
                                           channel.ready, ticket, ACLSHMEM_SIGNAL_SET, right);
                }
            }
            if ASCEND_IS_AIC {
                CrossCoreWaitFlag<2, PIPE_MTE2>(6);
                CrossCoreSetFlag<2, PIPE_MTE2>(7);
            }
        }
        if ASCEND_IS_AIV {
            if (left >= 0 && (!readState || lane == 0) &&
                !channel.Wait(channel.ready, ticket, SessionFailure(group))) {
                aclshmemx_signal_op(group.error[lane], 3, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
            }
        }
        if (left >= 0) {
            // Combine joins both AIVs before the first GM read and waits
            // for the last Fixpipe before either lane acknowledges the slot.
            if (readState) {
                Combine<true, true>(group, group.right, incoming);
            } else {
                Combine<false>(group, group.right, incoming);
            }
            if ASCEND_IS_AIV {
                if (!readState || lane == 0) channel.Release(left, ticket);
            }
        }
        if constexpr (Folded) {
            // Each directional level has exactly one source. Drain after
            // the receiver's last matrix read, before issuing another head.
            if ASCEND_IS_AIV {
                if (right >= 0 && (!sendState || lane == 0) &&
                    !channel.Wait(channel.ack, ticket, SessionFailure(group))) {
                    aclshmemx_signal_op(group.error[lane], 4, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
                }
            }
        }
    }
    if constexpr (Folded) return; // separate directed shift below the fold
    Shift(group, zero, seg.from, seg.to, ticket, PipelineScan);
    if constexpr (!PipelineScan) RetirePrefix(group, links, seg, ticket);
}

__aicore__ inline void Prefix(__gm__ ScanGroup& group, GM_ADDR zero, const __gm__ Links& links, Segment seg, int ticket)
{
    if constexpr (PREFETCH_SCAN) {
        MatrixPrefix(group, zero, links, seg, ticket);
        return;
    }
    for (int d = 0; d < LEVELS; ++d) {
        MergeLevel(group, group.left, d, links.left[d], links.right[d], ticket);
    }
    Shift(group, zero, seg.from, seg.to, ticket);
}

__aicore__ inline void TreePrefix(__gm__ ScanGroup& group, GM_ADDR zero, __gm__ TreeScratch& tree,
                                  const __gm__ TreeLinks& links, int ticket)
{
    for (int d = 0; d < LOCAL_LEVELS; ++d) {
        MergeLevel(group, tree.saved[d], d, links.peers.left[d], links.peers.right[d], ticket);
    }
    if (links.root) {
        for (int d = LOCAL_LEVELS; d < LEVELS; ++d) {
            MergeLevel(group, group.left, d, links.peers.left[d], links.peers.right[d], ticket);
        }
        Shift(group, zero, links.previous, links.next, ticket);
    }
    // Reverse each local edge. The left child inherits the parent entry.
    // The right child takes F_left(entry), with no further A multiplication.
    for (int d = LOCAL_LEVELS - 1; d >= 0; --d) {
        const int child = links.peers.left[d];
        const int parent = links.peers.right[d];
        if (parent < 0 && child < 0) {
            continue;
        }
        if ASCEND_IS_AIV {
            const int lane = GetSubBlockIdx();
            auto entry = Bytes(group.left.b) + lane * STATE_BYTES / 2;
            Exchange(tree.down[d][lane], entry, entry, parent, child, ticket, group.error[lane], SessionFailure(group));
        }
        if (child >= 0) {
            Combine<true>(group, tree.saved[d], group.left);
        }
    }
}

#include "compute/output_cube.inc"

#include "compute/summary_cube.inc"

#include "communication/helper_join.inc"

#include "compute/summary.inc"

#include "compute/recurrence.inc"

#include "compute/inputs.inc"

#include "communication/cache_transfer.inc"

#include "compute/prepare.inc"

#include "communication/cut.inc"

// The host chooses one immutable cut per segment. Only a nonempty
// prefix is summarized. Preserve its original entry for the final pass.
template<uint32_t Gate>
__aicore__ inline void RunCut(__gm__ ScanGroup& group, __gm__ Summary& seed, const Inputs& inputs, Segment seg,
                              int h, int heads, GM_ADDR output, int ticket, int tiles, const PrepareJoin* join,
                              const PrepareJoin* next = nullptr, bool continued = false, bool more = false)
{
    const int len = seg.stop - seg.start;
    const int capacity = tiles ? CACHE_TILES * BT : DIRECT_TOKENS;
    const bool resident = len <= capacity;
    constexpr bool allowWhole = FLA_CP_CUT_PARTS == 2 && EARLY_WEIGHTS;
    const bool whole = allowWhole && tiles > 0 && tiles == 1 + (len - 1) / BT;
    const int prefix = whole ? len : tiles * BT;
    auto dst = output + RowBytes(seg.start, heads, h);
    if (resident && !join) {
        PrepareBatch<Gate>(group, inputs, h, seg.start, len);
    }
    for (int start = 0, span = 0; start < prefix; start += span) {
        span = prefix - start < capacity ? prefix - start : capacity;
        if (!resident) {
            PrepareBatch<Gate>(group, inputs, h, seg.start + start, span);
        }
        const int count = allowWhole ? (span + BT - 1) / BT : span / BT;
        // A partial cut may cross into the helper's interval. Join at
        // its first consumer, even if the suffix starts past that block.
        const auto* incoming = join && join->tile < count ? join : nullptr;
        AdvanceSummary(group, seed, start, count, span, incoming);
        if (incoming) join = nullptr;
    }
    if (whole) {
        // Receive only after the local summary is complete. Its FP32 B output
        // now owns the outgoing state. Replay reads the original left.b.
        if ASCEND_IS_AIV {
            CutTransfer(group, Bytes(seed.b), seg, ticket, true);
        }
        Combine<true, true>(group, group.right, group.left);
        if ASCEND_IS_AIV {
            CutTransfer(group, Bytes(seed.b), seg, ticket, false, true);
        }
    }
    // A cut ending at or before the handoff still owes the suffix join.
    if constexpr (FLA_CP_CUT_PARTS == 0) {
        if (!whole && join) {
            join->Wait(group);
        }
    }
    for (int start = prefix, span = 0; start < len; start += span) {
        span = len - start < capacity ? len - start : capacity;
        if (!resident) {
            PrepareBatch<Gate>(group, inputs, h, seg.start + start, span);
        }
        if (start == prefix && !continued) {
            if ASCEND_IS_AIV {
                CutTransfer(group, Bytes(seed.b), seg, ticket, true);
            }
            if (prefix) {
                if ASCEND_IS_AIV {
                    int offset = GetSubBlockIdx() * STATE_BYTES / 2;
                    CopyHalf(Bytes(group.left.a) + offset, Bytes(group.left.b) + offset);
                }
                Combine<true>(group, group.right, group.left);
            }
        }
        Finish(group, dst + RowBytes(start, heads, 0), heads * K, span, (span + BT - 1) / BT,
               start + span < len || more || seg.to >= 0, resident ? tiles : 0, prefix ? nullptr : next,
               FLA_CP_CUT_PARTS ? join : nullptr);
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        int offset = lane * STATE_BYTES / 2;
        auto state = Bytes(group.left.b) + offset;
        if (!whole && !more) {
            CutTransfer(group, Bytes(seed.b), seg, ticket, false);
        }
        // The outgoing state is acknowledged before its local slot is reused.
        if (prefix && !whole) {
            CopyHalf(state, Bytes(group.left.a) + offset);
        }
    }
    for (int start = 0, span = 0; start < prefix; start += span) {
        span = prefix - start < capacity ? prefix - start : capacity;
        if (!resident) {
            PrepareBatch<Gate>(group, inputs, h, seg.start + start, span);
        }
        const int count = allowWhole ? (span + BT - 1) / BT : span / BT;
        Finish(group, dst + RowBytes(start, heads, 0), heads * K, span, count, start + span < prefix, 0, next);
    }
}

// Only resident, complete pairs are eligible. Their two H tensors are
// independent and never alias an active summary or partial-tile output.
// The worker and helper use the same integer tile budget as the Host.
__host__ __aicore__ inline PrepSplit PlanPrepare(int len, int heads, int workers, int helpers, PrepUse use,
                                                 bool bank = false, PrepPolicy policy = PrepPolicy::Mixed)
{
    return SplitPrepare(len, heads, workers, helpers, use, bank, BT,
                        TileCache<CACHE_TILES>::Capacity - CACHE_TILES, policy);
}

#include "compute/paired_step.inc"

// Paired states are read exactly once by their owning vector lane.
// An empty entry means the preceding window left a private carry.
struct PairEntry {
    GM_ADDR src = nullptr;
    int peer = -1;
    int ticket = 0;
};

#if defined(FLA_CP_SESSION) && defined(FLA_CP_FAMILY)
__aicore__ inline PairEntry AcquireEntry(__gm__ ScanGroup& group, GM_ADDR zero, Segment part, int ticket)
{
    if (part.from < 0) return {zero, -1, 0};
    const int lane = GetSubBlockIdx();
    StateChannel link(Bytes(Channels(group).cutChannel[lane]), STATE_BYTES);
    if (link.Wait(link.ready, ticket, SessionFailure(group))) {
        return {link.data, part.from, ticket};
    }
    aclshmemx_signal_op(group.error[lane], 3, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
    return {zero, -1, 0};
}
#endif

template<int Width = K, bool Ragged = false, class Join = PrepareJoin>
__aicore__ inline void FinishPair(__gm__ ScanGroup& group, __gm__ ScanGroup& owner, GM_ADDR output, int heads,
                                 int tiles, bool carry, int gap, const Join* join, GM_ADDR eye = nullptr,
                                 int column = 0, __gm__ ScanGroup* other = nullptr, int pairStep = FLA_CP_BASE_BANKS,
                                 int lastRows = BT, PairEntry entry = {})
{
    TPipe pipe;
    auto& cache = group.cache;
    auto& state = Width != K ? owner : group;
    auto& mate = Width != K ? *other : group;
    if ASCEND_IS_AIC {
        OutputCube core;
        if constexpr (Width != K) {
            core.Copy<BT, BT>(OutputCube::I_POS, eye);
        } else {
            core.PrepareI(cache);
        }
        for (int t = 0; t < tiles; ++t) {
            if (join && t == join->tile) join->Wait(group);
            auto dst = output + (t * BT * heads * K + column) * 2;
            const int valid = Ragged && t + 1 == tiles ? lastRows : BT;
            core.LocalStep<false, Width, Ragged>(pipe, cache, t, dst, heads * K, nullptr, &state, column, valid);
            core.LocalStep<true, Width, Ragged>(pipe, mate.cache, gap + t, dst + pairStep * K * 2, heads * K,
                                        nullptr, &state, column, valid);
        }
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx(), row = lane * (K / 2 * Width);
        LocalTensor<float> a(TPosition::VECCALC, 0, (K / 2 * Width));
        LocalTensor<float> b(TPosition::VECCALC, 32768, (K / 2 * Width));
        LocalTensor<bfloat16_t> tmp0(TPosition::VECCALC, 65536, (K / 2 * Width));
        LocalTensor<bfloat16_t> tmp1(TPosition::VECCALC, 81920, (K / 2 * Width));
        constexpr bool columns = Width != K;
        constexpr int half = (K / 2) * Width;
        static_assert(!columns || Width * 2 == K);
#if defined(FLA_CP_SESSION) && defined(FLA_CP_FAMILY)
        // right.a remains dedicated to the second contraction's delta.
        auto pair = lane ? Bytes(owner.left.a) : Bytes(owner.left.b);
        auto payload = columns ? Bytes(owner.right.b) + (2 * row) * sizeof(float) : pair;
        auto h0 = Gm<float>(payload);
        auto h1 = h0[half];
        auto src = Gm<float>(entry.src ? entry.src : payload);
        DataCopy(a, src, half);
        DataCopy(b, src[half], half);
        if (entry.peer >= 0) {
            // The MTE2 reads must retire before the scalar credit store.
            // The following update consumes the private UB copies only.
            Fence<HardEvent::MTE2_S>(pipe);
            StateChannel(Bytes(Channels(owner).cutChannel[lane]), STATE_BYTES).Release(entry.peer, entry.ticket);
        }
#else
        auto h0 = Gm<float>(Bytes(owner.right.b))[columns ? 2 * row : row];
        auto h1 = columns ? Gm<float>(Bytes(owner.right.b))[2 * row + half]
                          : Gm<float>(Bytes(owner.left.b))[row];
        DataCopy(a, h0, half);
        DataCopy(b, h1, half);
#endif
        Fence<HardEvent::MTE2_V>(pipe);
        PutShadow<0, Width>(pipe, state, a, tmp0, row);
        for (int t = 0; t < tiles; ++t) {
            if (join && t == join->tile) join->Wait(group);
            PutShadow<1, Width>(pipe, state, b, tmp1, row);
            AdvanceOne<0, Width>(pipe, state, a, t, lane, row, group);
            if (t + 1 < tiles) {
                PutShadow<0, Width>(pipe, state, a, tmp0, row);
            }
            AdvanceOne<1, Width>(pipe, state, b, gap + t, lane, row, mate);
        }
        if (carry) {
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(h0, a, (K / 2 * Width));
            DataCopy(h1, b, (K / 2 * Width));
        }
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}

#ifdef FLA_CP_COLUMNS
// Each Prepare worker owns one head. Both consumers need both
// producer lanes before reading the suffix of either head.
struct ColumnJoin {
    bool Cyclic;
    int headStep;
    __gm__ PrepHelper* helper;
    int slot;
    int ticket;
    int tile;

    __aicore__ inline void Wait(__gm__ ScanGroup& group) const
    {
        if ASCEND_IS_AIV {
            for (int side = 0; side < 2; ++side) {
                int ack = ticket + side * (ticket > 0 ? headStep : -headStep);
                for (int lane = 0; lane < 2; ++lane) {
                    // Interleaving a pair assigns adjacent helpers at the same slot.
                    LocalWait(helper[Cyclic ? side : 0].done[slot + (Cyclic ? 0 : side)][lane], ack, group);
                }
            }
            CrossCoreSetFlag<2, PIPE_MTE3>(6);
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag<2, PIPE_MTE2>(6);
        }
    }
};

template<uint32_t Gate, bool assisted, bool Ragged = false>
__global__ __mix__(1, 2) void KdaCpColumns(uint64_t ffts, GM_ADDR arena, GM_ADDR q, GM_ADDR k,
                                          GM_ADDR v, GM_ADDR gate, GM_ADDR beta, GM_ADDR aLog,
                                          GM_ADDR output, GM_ADDR meta, int epoch, int Primary, int Helpers, int splitMode)
{
    util_set_ffts_config(ffts);
    const auto& view = *reinterpret_cast<__gm__ View*>(meta);
    auto groups = reinterpret_cast<__gm__ ScanGroup*>(arena);
    auto seed = reinterpret_cast<__gm__ Summary*>(groups + ArenaGroups);
    auto eye = Bytes(seed + 1) + FLA_CP_HELPER_BANKS * sizeof(PrepHelper)
#ifndef FLA_CP_DYNAMIC
               + FLA_CP_BASE_BANKS * sizeof(TreeScratch)
#endif
               ;
    const Inputs src{q, k, v, gate, beta, aLog, output, view.tokens, view.heads, view.qkGroup,
                     view.mode, view.scale, view.bound};
    constexpr int width = K / 2, window = DIRECT_TOKENS / BT;
    static_assert(2 * (K / 2) * width * sizeof(float) == STATE_BYTES / 2);
    static_assert(window == 160 && (FANOUT == 4 || FANOUT == 2));
    static_assert(FLA_CP_BASE_BANKS == 16 && LOCAL_X && OVERLAP_SCAN);
    int worker = GetBlockIdx();
    if ASCEND_IS_AIV {
        worker /= GetSubBlockNum();
    }
    const auto Policy = static_cast<PrepPolicy>(splitMode);
    const int aux = assisted ? Helpers : 1;
    const bool cyclic = assisted && Primary != 2 * aux;
    const int stride = cyclic ? aux : 1;
    const int fan = assisted ? (Primary + aux - 1) / aux : 1;
    const bool assist = assisted && worker >= Primary;
    // For an odd fan, distribute consecutive owners across helpers so
    // both halves of a team share the same slot but use adjacent helpers.
    const int first = assist ? (worker - Primary) * (cyclic ? 1 : fan) : worker;
    const int index = cyclic ? first % aux : (assisted ? first / fan : 0);
    auto* pool = reinterpret_cast<__gm__ PrepHelper*>(seed + 1);
    auto& helper = pool[index];
    auto& owner = groups[first];
    const int heads = view.heads;
    int seq = 0;
    for (int wave = 0; wave < heads; wave += Primary) {
        // A final partial wave pairs only the remaining heads. Both
        // V halves of an inactive team exit together.
        const int active = heads - wave < Primary ? heads - wave : Primary;
        // For a complete pair of primary owners, the first two slots
        // can still have readers on the last full wave. Do not reassign
        // them. When each remaining Head fits on a helper, use a third
        // slot. It is only used with an even helper count, once per team.
        constexpr int finalSlot = HelperSlots > 2 ? 2 : 0;
        const bool solo = assisted && !cyclic && finalSlot && !(aux % 2) && active <= aux;
        const int startOwner = assist && solo ? index : first;
        if (startOwner >= active) return;
        const int stepHeads = active / 2;
        int sign = 1;
        for (int i = 0; i < view.segments; ++i) {
            auto& vpart = view.parts[i];
            Segment part{vpart.start, vpart.stop, vpart.from, vpart.to, vpart.part};
            for (int pos = part.start, live = 0; pos < part.stop; pos += live, ++seq) {
                live = part.stop - pos < window * BT ? part.stop - pos : window * BT;
                const int producers = ((active + aux - 1) / aux) * aux;
                const int tail = cyclic || solo ? PlanPrepare(live, heads, producers, aux, PrepUse::Columns, false, Policy).tail :
                                 assisted ? LocalTail(live, true, heads, Primary, aux, Policy, PrepUse::Columns) : 0;
                const int front = live - tail;
                if (assist) {
                    if (!tail) continue;
                    for (int j = 0; j < (solo ? 1 : fan) && startOwner + j * stride < active; ++j) {
                        const int ownerId = startOwner + j * stride;
                        const int slot = solo ? finalSlot : j;
                        const int team = ownerId / 2;
                        const int side = ownerId % 2;
                        const int head = wave + team + stepHeads * side;
                        const int ticket = sign * ((epoch - 1) * 128 + head + 1);
                        auto& bank = groups[team * 2 + side];
                        if ASCEND_IS_AIV {
                            LocalWait(helper.ready[slot][GetSubBlockIdx()], ticket, bank);
                            CrossCoreSetFlag<2, PIPE_MTE3>(0);
                        }
                        if ASCEND_IS_AIC {
                            CrossCoreWaitFlag<2, PIPE_MTE2>(0);
                        }
                        auto qg = Bytes(bank.cache.u);
                        PrepareOwner<Gate, Ragged>(bank, src, head, pos + front, tail,
                                           front/BT, Bytes(helper.prepare),
                                           qg + front * K * 2);
                        if ASCEND_IS_AIV {
                            LocalSignal(helper.done[slot][GetSubBlockIdx()], ticket);
                        }
                    }
                } else {
                    const int team = first / 2, side = first % 2;
                    const int tag = (epoch - 1) * 128 + wave + team + 1;
                    const int head = wave + team + stepHeads * side;
                    const int stamp = seq%2 ? -epoch : epoch;
                    auto& bank = groups[2*team];
                    auto& query = groups[2*team+1];
                    PairEntry entry;
                    auto words = reinterpret_cast<__gm__ int32_t*>(bank.localSignals);
                    constexpr int step = LINE_BYTES/sizeof(int32_t);
                    int line = 2*side;
                    if ASCEND_IS_AIV { line += GetSubBlockIdx(); }
                    if ASCEND_IS_AIV {
                        if (seq) {
                            for (int l = Contract::ColumnLanes; l < Contract::SliceBase; ++l) LocalWait(words+l*step,-stamp,owner);
                        }
                        if (tail) {
                            auto& sender = solo ? pool[first] : helper;
                            const int slot = solo ? finalSlot : (cyclic ? first / aux : first % fan);
                            LocalSignal(sender.ready[slot][GetSubBlockIdx()], sign * (tag + stepHeads * side));
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(0);
                    }
                    if ASCEND_IS_AIC {
                        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
                    }
                    auto qg = Bytes(owner.cache.u);
                    PrepareOwner<Gate, Ragged>(owner, src, head, pos, front, 0,
                                       Bytes(owner.cache.prepare), qg);
                    if ASCEND_IS_AIV {
                        LocalSignal(words+line*step,stamp);
                        if (pos == part.start) {
#if defined(FLA_CP_SESSION) && defined(FLA_CP_FAMILY)
                            entry = AcquireEntry(owner, Bytes(seed->b), part, tag);
#else
                            CutTransfer(owner, Bytes(seed->b), part, tag, true, true);
#endif
                        }
                        for (int l = 0; l < 4; ++l) {
                            // The publishing lane has already finished its own Prepare.
                            if (!Ragged || l != line) LocalWait(words+l*step,stamp,owner);
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(6);
                    }
                    if ASCEND_IS_AIC {
                        CrossCoreWaitFlag<2, PIPE_MTE2>(6);
                    }
                    auto dst = output + RowBytes(pos, heads, wave + team);
                    const bool last = pos + live == part.stop;
                    ColumnJoin join{cyclic || solo, stepHeads,
                                    solo ? pool + 2 * team : (cyclic ? pool + (2 * team) % aux : &helper),
                                    solo ? finalSlot : (cyclic ? first / aux : (team * 2) % fan),
                                    sign * tag, front / BT};
                    const int tiles = Ragged ? (live + BT - 1) / BT : live / BT;
                    FinishPair<width, Ragged>(bank, owner, dst, heads, tiles, !last || part.to >= 0,
                                      0, tail ? &join : nullptr, eye, side * width, &query, stepHeads,
                                      live - (tiles - 1) * BT, entry);
                    if ASCEND_IS_AIC {
                        CrossCoreSetFlag<2, PIPE_FIX>(7);
                    }
                    if ASCEND_IS_AIV {
                        CrossCoreWaitFlag<2, PIPE_MTE3>(7);
                        LocalSignal(words+(line+Contract::ColumnLanes)*step,stamp);
                        if (last) {
                            CutTransfer(owner, Bytes(seed->b), part, tag, false, true);
                        }
                    }
                }
                if (tail) sign = -sign;
            }
        }
    }
}
#endif

template<uint32_t Gate>
__aicore__ inline void PrepareSuffix(int Fan, __gm__ ScanGroup* workers, __gm__ PrepHelper& helper,
                                     const Inputs& inputs, int base, int groups, int epoch,
                                     int heads, int suffix, int front, int extent)
{
    // Only the first extent tokens are shared.
    const int prefix = extent - suffix;
    for (int wave = base; wave < heads; wave += groups) {
        if (wave >= groups && front) {
#ifdef FLA_CP_OVERLAP_SCAN
            // The preceding suffix handshakes guaranteed that the last
            // consumer of this parity has finished. The other parity of
            // the prefix is still in use by the previous head.
            const bool odd = (wave / groups) % 2;
            for (int s = 0; s < Fan && wave + s < heads; ++s) {
                const int h = wave + s;
                const int ticket = (epoch - 1) * 128 + h + 1;
                auto& group = workers[base + s];
                PrepareBatch<Gate>(group, inputs, h, 0, front,
                                   odd ? MainTiles(group.cache) : 0, Bytes(helper.prepare));
                if ASCEND_IS_AIV {
                    auto* word = odd ? helper.prepared[s][GetSubBlockIdx()] : helper.early[s][GetSubBlockIdx()];
                    LocalSignal(word, ticket);
                }
            }
#else
            // Consume the previous generation's released prefix before
            // waiting for its final output tile.
            for (int s = 0; s < Fan && wave + s < heads; ++s) {
                const int h = wave + s;
                const int ticket = (epoch - 1) * 128 + h + 1;
                auto& group = workers[base + s];
                if ASCEND_IS_AIV {
                    LocalWait(helper.early[s][GetSubBlockIdx()], ticket, group);
                    CrossCoreSetFlag<2, PIPE_MTE3>(0);
                }
                if ASCEND_IS_AIC {
                    CrossCoreWaitFlag<2, PIPE_MTE2>(0);
                }
                PrepareBatch<Gate>(group, inputs, h, 0, front, 0, Bytes(helper.prepare));
                if ASCEND_IS_AIV {
                    LocalSignal(helper.prepared[s][GetSubBlockIdx()], ticket);
                }
            }
#endif
        }
        for (int s = 0; s < Fan && wave + s < heads; ++s) {
            const int h = wave + s;
            const int ticket = (epoch - 1) * 128 + h + 1;
            auto& group = workers[base + s];
            if ASCEND_IS_AIV {
                LocalWait(helper.ready[s][GetSubBlockIdx()], ticket, group);
                CrossCoreSetFlag<2, PIPE_MTE3>(0);
            }
            if ASCEND_IS_AIC {
                CrossCoreWaitFlag<2, PIPE_MTE2>(0);
            }
            PrepareBatch<Gate>(group, inputs, h, prefix, suffix, prefix / BT, Bytes(helper.prepare));
            if ASCEND_IS_AIV {
                // Prepare drains W/U Fixpipe and both lanes' stores.
                LocalSignal(helper.done[s][GetSubBlockIdx()], ticket);
            }
        }
    }
}

// One local ready/done handshake per eligible segment. A peer cannot
// advance twice without the other peer observing the intermediate sign.
// The independent remote H channel always uses the positive head ticket.
template<uint32_t Gate>
__aicore__ inline void AssistParts(int Primary, int Helpers, int Fan, PrepPolicy Policy, __gm__ ScanGroup* workers, __gm__ PrepHelper& helper,
                                    const Inputs& inputs, int base, int groups, int epoch,
                                    const __gm__ View& view, const __gm__ int32_t* cuts)
{
    const int heads = view.heads;
    for (int wave = base; wave < heads; wave += groups) {
        int sign = 1;
        for (int i = 0; i < view.segments; ++i) {
            const auto& part = view.parts[i];
            const bool direct = DIRECT_TOKENS > CACHE_TILES * BT && cuts[i] == 0;
            const int width = direct ? DIRECT_TOKENS : part.stop - part.start;
            for (int pos = part.start, len = 0; pos < part.stop; pos += len) {
                len = part.stop - pos < width ? part.stop - pos : width;
                const int suffix = LocalTail(len, direct, heads, Primary, Helpers, Policy);
                if (!suffix) {
                    continue;
                }
                const int prefix = len - suffix;
                for (int s = 0; s < Fan && wave + s < heads; ++s) {
                    const int h = wave + s;
                    const int ticket = sign * ((epoch - 1) * 128 + h + 1);
                    auto& group = workers[base + s];
                    if ASCEND_IS_AIV {
                        LocalWait(helper.ready[s][GetSubBlockIdx()], ticket, group);
                        CrossCoreSetFlag<2, PIPE_MTE3>(0);
                    }
                    if ASCEND_IS_AIC {
                        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
                    }
                    PrepareBatch<Gate>(group, inputs, h, pos + prefix, suffix, prefix / BT, Bytes(helper.prepare));
                    if ASCEND_IS_AIV {
                        // Prepare drains W/U Fixpipe and both lanes' stores.
                        LocalSignal(helper.done[s][GetSubBlockIdx()], ticket);
                    }
                }
                sign = -sign;
            }
        }
    }
}

template<uint32_t Gate>
__aicore__ inline void PreparePrefix(int Primary, __gm__ ScanGroup& group, __gm__ PrepHelper& helper,
                                     const Inputs& inputs, int slot, int ticket, int h, int n, int suffix, int front,
                                     int start = 0)
{
    if ASCEND_IS_AIC {
        CrossCoreSetFlag<2, PIPE_FIX>(7);
    }
    if ASCEND_IS_AIV {
        // Do not release the cache until the last output of the previous head.
        CrossCoreWaitFlag<2, PIPE_MTE3>(7);
        LocalSignal(helper.ready[slot][GetSubBlockIdx()], ticket);
    }
    PrepareBatch<Gate>(group, inputs, h, start + front, n - suffix - front,
                       front / BT, Bytes(group.cache.prepare));
    if (front) {
        if ASCEND_IS_AIV {
#ifdef FLA_CP_OVERLAP_SCAN
            const bool odd = (h / Primary) % 2;
            auto* word = odd ? helper.prepared[slot][GetSubBlockIdx()] : helper.early[slot][GetSubBlockIdx()];
            LocalWait(word, ticket, group);
#else
            LocalWait(helper.prepared[slot][GetSubBlockIdx()], ticket, group);
#endif
            CrossCoreSetFlag<2, PIPE_MTE3>(0);
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        }
    }
}

#ifdef FLA_CP_SESSION
#include "c3_multiroot.h"
#endif


#include "compute/private_tail.inc"

template<uint32_t Gate, int TreeGroups, bool Cut, bool Assisted, bool Pair,
         bool UseMultiRoot = false, bool Ragged = false>
__global__ __mix__(1, 2) void KdaCpScan(uint64_t ffts, GM_ADDR arena, GM_ADDR q, GM_ADDR k,
                                   GM_ADDR v, GM_ADDR gate, GM_ADDR beta, GM_ADDR aLog, GM_ADDR output,
                                   GM_ADDR meta, int epoch, int groups, int Helpers, int splitMode
#ifdef FLA_CP_SCAN_VARIANT
                                   , GM_ADDR extension
#endif
                                   )
{
    util_set_ffts_config(ffts);
    const auto& view = *reinterpret_cast<__gm__ View*>(meta);
    const auto* links = reinterpret_cast<__gm__ Links*>(meta + sizeof(View));
    int worker = GetBlockIdx();
    if ASCEND_IS_AIV {
        worker /= GetSubBlockNum();
    }
    const int Primary = groups;
    const int Fan = Assisted ? (Primary + Helpers - 1) / Helpers : 1;
    const auto Policy = static_cast<PrepPolicy>(splitMode);
    auto* workers = reinterpret_cast<__gm__ ScanGroup*>(arena);
    Inputs inputs{q, k, v, gate, beta, aLog, output, view.tokens, view.heads, view.qkGroup,
                     view.mode, view.scale, view.bound};
    const int n = view.tokens, heads = view.heads;
    // All groups share immutable zero and identity matrices. Keep the
    // common arena prefix identical when alternating C2 and C3.
    auto* seeds = reinterpret_cast<__gm__ Summary*>(workers + ArenaGroups);
    auto& seed = seeds[0];
    auto* helpers = reinterpret_cast<__gm__ PrepHelper*>(seeds + 1);
    if constexpr (PipelineScan && !Cut && !UseMultiRoot) {
        if (view.segments > 1) {
            const bool local = view.parts[0].part == ScanPiece::LocalTeam;
            if (local || worker >= groups) {
                PrivatePieces<Gate>(workers[worker], inputs, view, Bytes(seed.b),
                                   local ? worker : worker - groups, local ? groups + Helpers : Helpers);
                return;
            }
        }
    }
    if constexpr (Pair) {
        static_assert(Cut && OVERLAP_SCAN && LOCAL_X);
        // BuildPlan supplies complete contiguous pieces and zero cuts.
        // Ragged is selected for the entire partition before launch.
        constexpr int width = DIRECT_TOKENS / 2;
        const bool assist = Assisted && worker >= groups;
        // Keep a primary on the same helper and ticket slot across all
        // waves. Cyclic assignment spreads an incomplete wave evenly.
        const int lanes = Assisted ? Helpers : 1;
        const bool spread = Assisted && (heads % (2 * groups) != 0 || groups % lanes);
        const int stride = spread ? lanes : 1;
        const int index = assist ? worker - groups : (spread ? worker % lanes : worker / Fan);
        const int base = assist ? (spread ? index : index * Fan) : worker;
        auto& peer = helpers[Helpers ? index : 0];
        for (int wave = base; wave < heads; wave += 2 * groups) {
            // Every partial pair wave uses a shorter
            // second-head stride, shared by transfer and copyout.
            const int left = heads - (wave - base);
            const int step = left < 2 * groups ? left / 2 : groups;
            if (base >= step) break;
            int sign = 1;
            for (int i = 0; i < view.segments; ++i) {
                const auto& v = view.parts[i];
                Segment segment{v.start, v.stop, v.from, v.to, v.part};
                // Two heads share the cache. Only the first and last windows
                // cross ranks; FinishPair carries both FP32 states locally.
                for (int pos = v.start, span = 0; pos < v.stop; pos += span) {
                    span = PairSpan(v.stop - pos, width, BT);
                    const bool last = pos + span == v.stop;
                    const int gap = Ragged ? (span + BT - 1) / BT : span / BT;
                    const int fan = (step + lanes - 1) / lanes;
                    const int tail = spread ? PlanPrepare(span, heads, fan * lanes, lanes, PrepUse::Pair,
                                                          false, Policy).tail :
                                              LocalTail(span, true, heads, Primary, Helpers, Policy, PrepUse::Pair);
                    const int front = span - tail;
                    if (assist) {
                        if (!tail) continue;
                        for (int side = 0; side < 2; ++side) {
                            // A helper only waits for primary slots that own both heads.
                            for (int slot = 0; slot < Fan && base + slot * stride < step; ++slot) {
                                auto& g = workers[base + slot * stride];
                                const int h = wave + slot * stride;
                                const int stamp = sign * ((epoch - 1) * 128 + h + 1);
                                if (!side) {
                                    if ASCEND_IS_AIV {
                                        LocalWait(peer.ready[slot][GetSubBlockIdx()], stamp, g);
                                        CrossCoreSetFlag<2, PIPE_MTE3>(0);
                                    }
                                    if ASCEND_IS_AIC {
                                        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
                                    }
                                }
                                const int start = pos + front;
                                if constexpr (Ragged) {
                                    PrepareOwner<Gate, Ragged>(g, inputs, h + side * step, start, tail,
                                        side * gap + front / BT,
                                        Bytes(peer.prepare), nullptr, side != 0);
                                } else {
                                    PrepareBatch<Gate>(g, inputs, h + side * step, start, tail,
                                                       (side * span + front) / BT, Bytes(peer.prepare));
                                }
                                if ASCEND_IS_AIV {
                                    if (side) LocalSignal(peer.done[slot][GetSubBlockIdx()], stamp);
                                }
                            }
                        }
                    } else {
                        auto& g = workers[worker];
                        const int ticket = (epoch - 1) * 128 + wave + 1;
                        const int slot = spread ? worker / lanes : worker % Fan;
                        if (tail) {
                            PreparePrefix<Gate>(Primary, g, peer, inputs, slot, sign * ticket, wave, span, tail,
                                                0, pos);
                        } else if constexpr (Ragged) {
                            PrepareOwner<Gate, true>(g, inputs, wave, pos, span, 0, Bytes(g.cache.prepare), nullptr);
                        } else {
                            PrepareBatch<Gate>(g, inputs, wave, pos, span);
                        }
                        if constexpr (Ragged) {
                            PrepareOwner<Gate, Ragged>(g, inputs, wave + step, pos,
                                               front, gap, Bytes(g.cache.prepare), nullptr, true);
                        } else {
                            PrepareBatch<Gate>(g, inputs, wave + step, pos,
                                               front, span / BT, Bytes(g.cache.prepare));
                        }
                        PrepareJoin join{&peer, slot, sign * ticket, front / BT};
                        PairEntry entry;
                        if ASCEND_IS_AIV {
                            if (pos == v.start) {
#if defined(FLA_CP_SESSION) && defined(FLA_CP_FAMILY)
                                entry = AcquireEntry(g, Bytes(seed.b), segment, ticket);
#else
                                CutTransfer(g, Bytes(seed.b), segment, ticket, true, true);
                                CutTransfer(g, Bytes(seed.b), segment, ticket + step, true);
#endif
                            }
                        }
                        if constexpr (Ragged) {
                            FinishPair<K, Ragged>(g, g, output + RowBytes(pos, heads, wave), heads, gap,
                                       !last || segment.to >= 0, gap, tail ? &join : nullptr, nullptr, 0, nullptr, step,
                                       span - (gap - 1) * BT, entry);
                        } else {
                            FinishPair(g, g, output + RowBytes(pos, heads, wave), heads, span / BT,
                                       !last || segment.to >= 0, span / BT, tail ? &join : nullptr, nullptr, 0, nullptr, step, BT, entry);
                        }
                        if ASCEND_IS_AIV {
                            if (last) {
                                SendPair(g, Bytes(seed.b), segment, ticket, step);
                            }
                        }
                    }
                    if (tail) sign = -sign;
                }
            }
        }
        return;
    }
    int suffix = 0, front = 0, extent = n;
    const bool splitParts = FLA_CP_CUT_PARTS && Cut && groups == Primary &&
                            (view.segments > 1 || (DIRECT_TOKENS > CACHE_TILES * BT && n > CACHE_TILES * BT));
    if constexpr (Assisted) {
        if (groups == Primary && view.segments == 1 && view.parts[0].start == 0 &&
            view.parts[0].stop == n && n <= CACHE_TILES * BT && n % (2 * BT) == 0) {
            suffix = Cut ? LocalTail(n, true, heads, Primary, Helpers, Policy) : n / (2 * BT * 4) * (2 * BT);
            if constexpr (OVERLAP_SCAN) {
                front = Cut ? 0 : n * 3 / (2 * BT * 16) * (2 * BT);
            } else {
                front = Cut ? 0 : n / (2 * BT * 8) * (2 * BT);
            }
            if constexpr (!Cut && OVERLAP_SCAN) {
                const bool summary = TreeGroups || view.parts[0].to >= 0;
                const auto split = PlanPrepare(n, heads, groups, Helpers,
                                               summary ? PrepUse::Summary : PrepUse::Entry, true, Policy);
                suffix = split.tail;
                front = split.front;
            }
            if constexpr (Cut && !OVERLAP_SCAN) {
                // A nonzero cut releases the front during prefix replay only.
                const int tiles = *reinterpret_cast<__gm__ int32_t*>(meta + sizeof(View));
                if constexpr (FLA_CP_CUT_PARTS == 2) {
                    if (tiles > 0) {
                        front = n / (2 * BT * 8) * (2 * BT);
                    }
                }
                if (tiles > 0 && tiles * BT < front) {
                    front = tiles / 2 * (2 * BT);
                }
            }
        }
#ifdef FLA_CP_OVERLAP_SCAN
        if constexpr (!Cut) {
            // Both banks are free on entry to a long segment. The helper
            // prepares the end of this first contiguous span during the scan.
            constexpr int full = TileCache<CACHE_TILES>::Capacity * BT;
            if (groups == Primary && view.segments == 1 && view.parts[0].start == 0 &&
                view.parts[0].stop == n && n >= full) {
                extent = full;
                {
                    const bool summary = TreeGroups || view.parts[0].to >= 0;
                    suffix = PlanPrepare(extent, heads, groups, Helpers,
                                         summary ? PrepUse::Summary : PrepUse::Entry, false, Policy).tail;
                }
            }
        }
#endif
        if (worker >= groups) {
            // The inverse of floor(owner * Helpers / groups) gives a contiguous slot range.
            const int lane = worker - groups;
            const int start = (lane * groups + Helpers - 1) / Helpers;
            const int count = ((lane + 1) * groups + Helpers - 1) / Helpers - start;
            if (splitParts) {
                const int index = worker - groups;
                AssistParts<Gate>(Primary, Helpers, count, Policy, workers, helpers[index], inputs, start, groups, epoch, view,
                                  reinterpret_cast<__gm__ int32_t*>(meta + sizeof(View)));
            } else if (suffix) {
                const int index = worker - groups;
                PrepareSuffix<Gate>(count, workers, helpers[index], inputs, start, groups,
                                    epoch, heads, suffix, front, extent);
            }
            return;
        }
    }
    int look = 0;
    if constexpr (UseMultiRoot && !Assisted) {
        // Prefixes are complete tile pairs. Leave a full pair in the main run.
        if (view.segments == 1 && n >= 4 * BT && n <= CACHE_TILES * BT) {
            look = 2 * BT;
        }
    }
    // Only a fully retired worker can take another owner's final suffix.
    // Each donor has an existing helper bank and a separate ready/done
    // pair per owner. This schedule never borrows an active head.
    constexpr bool lend = UseMultiRoot && !Assisted;
    const int residue = heads % groups;
    const int donors = groups - residue < FLA_CP_HELPER_BANKS ? groups - residue : FLA_CP_HELPER_BANKS;
    const int fanTail = residue ? (residue + donors - 1) / donors : 1;
    constexpr int smallTier = 2 * CACHE_TILES * BT;
    constexpr int prefetch = ScanTail::PrefetchTokens < smallTier ? ScanTail::PrefetchTokens : smallTier;
    constexpr int prefetchExtra = prefetch - DIRECT_TOKENS;
    static_assert(prefetchExtra >= 0 && prefetchExtra % (2 * BT) == 0);
    // A rotated MR origin is prepared in the permanent bank. Advance
    // its terminal successor only when both Prepare views are disjoint.
    int bridgeRows = 0;
    __gm__ ScanCache* bridgeCache = nullptr;
#ifdef FLA_CP_SCAN_VARIANT
    if constexpr (UseMultiRoot && !Assisted && !Cut && !TreeGroups) {
        if (extension && view.segments > 1) {
            const auto& b = view.parts[0];
            const auto& a = view.parts[1];
            if (b.from < 0 && b.to >= 0 && b.stop - b.start <= DIRECT_TOKENS &&
                a.from >= 0 && a.to < 0) {
                const int length = a.stop - a.start;
                constexpr int limit = prefetchExtra;
                const int left = length - DIRECT_TOKENS;
                if (left > 0) {
                    bridgeRows = (left > limit ? limit : left) / (2 * BT) * (2 * BT);
                    bridgeCache = reinterpret_cast<__gm__ ScanCache*>(extension) + worker;
                }
            }
        }
    }
#endif
    const bool available = lend && residue && heads > groups && view.segments == 1 &&
                           n >= 4 * BT && n <= CACHE_TILES * BT;
    // Round the partial pair up only for sharing. Its owner passes the
    // original valid row count to the final PrepareBatch.
    const int pairs = (n - look + 2 * BT - 1) / (2 * BT);
    // The donor serves fanTail owners in order. A suffix can
    // overlap the owner's local summary for about half a request.
    const int give = (pairs * 2) / (2 * fanTail + 1);
    const int helpTail = available && give > 0 && give < pairs ?
                         n - look - (pairs - give) * 2 * BT : 0;
    const int helperId = Assisted ? worker * Helpers / groups : 0;
    const int localSlot = Assisted ? worker - (helperId * groups + Helpers - 1) / Helpers : 0;
    auto& group = workers[worker];
    for (int h = worker; h < heads; h += groups) {
        const int ticket = (epoch - 1) * 128 + h + 1;
        int sign = 1;
        for (int i = 0; i < view.segments; ++i) {
            const auto& desc = view.parts[i];
            if constexpr (PipelineScan && !Cut && !UseMultiRoot) {
                if (desc.part != ScanPiece::Owner) continue;
            }
            Segment seg{desc.start, desc.stop, desc.from, desc.to, desc.part};
            const int len = seg.stop - seg.start;
            if constexpr (Cut) {
                const auto cuts = reinterpret_cast<__gm__ int32_t*>(meta + sizeof(View));
#if FLA_CP_CUT_PARTS
                const bool direct = DIRECT_TOKENS > CACHE_TILES * BT && splitParts && cuts[i] == 0;
                const int width = direct ? DIRECT_TOKENS : len;
                for (int pos = seg.start, span = 0; pos < seg.stop; pos += span) {
                    span = seg.stop - pos < width ? seg.stop - pos : width;
                    const int tail = splitParts ? LocalTail(span, direct, heads, Primary, Helpers, Policy) : suffix;
                    const int stamp = sign * ticket;
                    PrepareJoin join{tail ? helpers + helperId : nullptr,
                                     localSlot, stamp, (span - tail) / BT};
                    if (tail) {
                        PreparePrefix<Gate>(Primary, group, helpers[helperId], inputs, localSlot, stamp,
                                            h, span, tail, h >= groups ? front : 0, pos);
                        sign = -sign;
                    }
                    PrepareJoin next{join.helper, join.slot, ticket + groups, front / BT};
                    // Only real segment boundaries exchange H. Intermediate
                    // windows retain the preceding FP32 state in left.b.
                    Segment window{pos, pos + span, seg.from, seg.to, seg.part};
                    RunCut<Gate>(group, seed, inputs, window, h, heads, output, ticket, cuts[i],
                                 tail ? &join : nullptr, front && h + groups < heads ? &next : nullptr,
                                 pos != seg.start, pos + span < seg.stop);
                }
#else
                PrepareJoin join{suffix ? helpers + helperId : nullptr,
                                 localSlot, ticket, (n - suffix) / BT};
                if (suffix) {
                    PreparePrefix<Gate>(Primary, group, helpers[helperId], inputs,
                                        localSlot, ticket, h, n, suffix, 0);
                }
                RunCut<Gate>(group, seed, inputs, seg, h, heads, output, ticket, cuts[i],
                             suffix ? &join : nullptr);
#endif
                continue;
            }
            // Every participating leaf of the local tree contributes a summary.
            const int priorLook = h >= groups ? look : 0;
            if constexpr (lend) {
                if (helpTail && h >= heads - residue) {
                    suffix = helpTail;
                }
            }
            const int tailLane = lend && suffix ? worker / fanTail : helperId;
            const int tailSlot = lend && suffix ? worker % fanTail : localSlot;
#ifdef FLA_CP_SCAN_VARIANT
            if constexpr (!Cut && !TreeGroups) {
                if (len <= BT && seg.from < 0 && seg.to < 0 && (!UseMultiRoot || i > 0)) {
                    // A whole private sequence has no prefix or trailing state.
                    // It has no peer, and i == 0 root service remains in the generic loop.
                    if (((h / groups) & 1) == 0) {
                        const int count = 1 + (h + groups < heads);
                        ShortHeads<Gate>(group, inputs, h, seg.start, len, count, groups);
                    }
                    continue;
                }
            }
#endif
            const bool summarize = seg.to >= 0 || (TreeGroups != 0 && seg.from >= 0);
            // Long segments cannot overlap heads. With a private tail, keep
            // both windows through Finish. Otherwise stream the summary
            // through the spare bank and replay evicted tiles as before.
#ifdef FLA_CP_SCAN_VARIANT
            const bool paged = !Assisted && summarize && extension &&
                               len > ScanTail::MaxBanks * CACHE_TILES * BT;
            const bool retained = summarize && extension && len > DIRECT_TOKENS && !paged;
            auto* bank = reinterpret_cast<__gm__ ScanCache*>(extension);
#else
            constexpr bool paged = false;
            constexpr bool retained = false;
            __gm__ ScanCache* bank = nullptr;
#endif
            // The first segment may wait for H, but Prepare needs only the
            // public inputs. A terminal part neither summarizes nor replays.
            const bool terminal = PipelineScan && !Assisted && !TreeGroups && !Cut &&
                                  !i && !summarize && seg.from >= 0 && len > CACHE_TILES * BT;
            const int capacity = retained || terminal ? DIRECT_TOKENS : CACHE_TILES * BT;
            // Earlier pieces on this worker have completed Finish. Only a
            // terminal entry can use the idle rows. The first assisted split
            // still joins its suffix before the original entry is consumed.
            const bool extraEntry = PipelineScan && !TreeGroups && !Cut && !summarize &&
                                    seg.from >= 0 && len > CACHE_TILES * BT &&
                                    ((!Assisted && !UseMultiRoot && i > 0) ||
                                     (Assisted && !UseMultiRoot && view.segments > 1) ||
                                     (Assisted && view.segments == 1));
#ifdef FLA_CP_OVERLAP_SCAN
            constexpr int spare = (TileCache<CACHE_TILES>::Capacity - CACHE_TILES) * BT;
#else
            constexpr int spare = 0;
#endif
#ifdef FLA_CP_OVERLAP_SCAN
            // The final spare batch stays resident. A partial tail is never saved.
            // Limit reuse to one replay batch after the first CACHE_TILES tiles.
            int keep = 0;
            if (!retained && summarize && suffix && extent > capacity && len > extent && len <= 2 * capacity) {
                const int evicted = (len - capacity - 1) / spare;
                // Future heads in this residue class are owned by this worker.
                // They have no early prefix, and their suffix helper waits for
                // the next ready ticket after this head's final Fixpipe.
                const int space = ((heads - h - 1) / Primary) * (n / BANK_ROWS);
                keep = evicted < space ? evicted : space;
            }
#endif
            // Keep the prefix in the permanent bank, retain another full slab
            // in the optional tier, and rotate two spare slots at the end.
            // On replay only [0,fixed) can be overwritten. Both final slots
            // stay live through their Finish, even for a short last tile.
            constexpr int reserve = spare ? 2 * spare : 1;
            constexpr int fixed = DIRECT_TOKENS - reserve;
            constexpr int slab = ScanTail::MaxBanks * CACHE_TILES * BT - DIRECT_TOKENS;
            constexpr int resume = fixed + slab;
            // The optional bank contains only full pairs. Any odd chunk
            // or partial tile uses the normal path after the ready prefix.
            constexpr int preLimit = prefetchExtra;
            const int remain = len - DIRECT_TOKENS;
            const int ahead = (terminal || extraEntry) && bank && remain > 0 ?
                (remain < preLimit ? remain : preLimit) / (2 * BT) * (2 * BT) : 0;
            const int lastWindow = (len - resume - 1) / (spare ? spare : 1);
            const int evictEnd = resume + (lastWindow > 1 ? lastWindow - 1 : 0) * spare;
            for (int pass = summarize ? 0 : 1; pass <= 1; ++pass) {
                for (int start = 0, span = 0; start < len; start += span) {
                    const bool earlyBridge = bridgeRows && i == 1 && start == 0;
                    const bool warmEntry = (ahead && start == DIRECT_TOKENS) || earlyBridge;
                    auto* tailBank = (retained && start) || (paged && start == fixed) || warmEntry ?
                                     bank + worker : nullptr;
                    const bool stream = !retained && spare != 0 && pass == 0 && start != 0;
#ifdef FLA_CP_OVERLAP_SCAN
                    // Signal the helper once. A segment filling both banks
                    // exactly also replays the first batch at its full extent.
                    const bool assisted = start == 0 && suffix && (pass == 0 || !summarize);
                    const int limit = tailBank ? len - start : (assisted || (start == 0 && suffix && len == extent)) ? extent :
                                      (stream ? spare : capacity);
#else
                    const int assisted = suffix;
                    const int limit = capacity;
#endif
                    // Change only the entry batch. Later batches retain
                    // their original capacity and are never prefetched.
                    const int ready = extraEntry && !start ? DIRECT_TOKENS : limit;
                    span = warmEntry ? (earlyBridge ? bridgeRows : ahead) : (len - start < ready ? len - start : ready);
                    if (paged) {
                        if (!start) {
                            span = fixed;
                        } else if (start == fixed) {
                            span = slab;
                        } else if (pass && start < evictEnd) {
                            span = evictEnd - start < fixed ? evictEnd - start : fixed;
                        } else {
                            span = len - start < spare ? len - start : spare;
                        }
                    }
                    const int count = (span + BT - 1) / BT;
                    // Prepare never reads H. A terminal rank without a summary
                    // still prepares its own first batch before receiving H.
                    int fresh = span;
                    int offset = stream ? CACHE_TILES : 0;
                    if constexpr (spare > 0) {
                        // The final summary batch is still in the spare bank. Put
                        // its missing prefix directly before it for one Finish.
                        if (!retained && pass && summarize && start && start + span == len) {
                            fresh = (span - 1) / spare * spare;
                            offset = (capacity - fresh) / BT;
                        }
                    }
#ifdef FLA_CP_OVERLAP_SCAN
                    if (keep && stream && start <= capacity + keep * spare) {
                        TransferBank<true>(group, inputs, h, (start - capacity) / spare - 1, CACHE_TILES, Primary);
                    }
                    if (keep && pass && start == capacity) {
                        for (int b = 0; b < keep; ++b) {
                            TransferBank<false>(group, inputs, h, b, offset + b * BANK_TILES, Primary);
                        }
                        fresh -= keep * spare;
                    }
                    const int reused = pass && start == capacity ? keep * spare : 0;
#else
                    constexpr int reused = 0;
#endif
                    bool prepare = pass == 0 || !summarize ||
                                   (!retained && len > capacity && (spare == 0 || (start && fresh)));
                    if (paged) {
                        const bool middle = start >= resume && start < evictEnd;
                        prepare = !pass || middle;
                        fresh = span;
                        offset = start >= resume && (!pass || !middle) ? (fixed + (start - resume) % reserve) / BT : 0;
                    }
                    if (prepare && !warmEntry) {
                        if (assisted) {
                            if constexpr (lend) {
                                // Fence the prior Finish before the donor can write to this cache.
                                if ASCEND_IS_AIC { CrossCoreSetFlag<2, PIPE_FIX>(7); }
                                if ASCEND_IS_AIV {
                                    CrossCoreWaitFlag<2, PIPE_MTE3>(7);
                                    LocalSignal(helpers[tailLane].ready[tailSlot][GetSubBlockIdx()], ticket);
                                }
                                PrepareBatch<Gate>(group, inputs, h, priorLook, n - suffix - priorLook,
                                                   priorLook / BT, Bytes(group.cache.prepare));
                            } else {
                                PreparePrefix<Gate>(Primary, group, helpers[helperId], inputs,
                                                    localSlot, ticket, h, extent, suffix, h >= groups ? front : 0);
                            }
                        } else {
                            if constexpr (PipelineScan && !Cut) {
                                // Both vector lanes can prepare the full pairs. Process only
                                // the remaining rows through the partial batch path.
                                const int total = fresh - priorLook;
                                int first = total;
                                if (total >= 2 * BT) first = total / (2 * BT) * (2 * BT);
                                for (int done = 0; done < total;) {
                                    const int size = done ? total - done : first;
                                    PrepareBatch<Gate>(group, inputs, h, seg.start + start + reused + priorLook + done, size,
                                                       offset + (reused + priorLook + done) / BT, spare ? Bytes(group.cache.prepare) : nullptr
#ifdef FLA_CP_SCAN_VARIANT
                                                       , nullptr, nullptr, tailBank
#endif
                                                       );
                                    done += size;
                                }
                            } else {
                                PrepareBatch<Gate>(group, inputs, h, seg.start + start + reused + priorLook, fresh - priorLook,
                                                   offset + (reused + priorLook) / BT, spare ? Bytes(group.cache.prepare) : nullptr
#ifdef FLA_CP_SCAN_VARIANT
                                                   , nullptr, nullptr, tailBank
#endif
                                                   );
                            }
                        }
                    }
                    if (pass == 1 && start == 0) {
#ifdef FLA_CP_SCAN_VARIANT
                        // The first full window has drained its Prepare stores.
                        // Reuse its workspace, keeping the matrices in distinct
                        // banks and the Qg rows in disjoint output ranges.
                        if (ahead) {
                            PrepareBatch<Gate>(group, inputs, h, seg.start + DIRECT_TOKENS, ahead, 0,
                                               Bytes(group.cache.prepare), nullptr, nullptr, bank + worker);
                        }
#endif
                        if constexpr (TreeGroups > 0) {
                            auto* extra = reinterpret_cast<__gm__ TreeScratch*>(
                                Bytes(helpers + Helpers)
#if defined(FLA_CP_DYNAMIC) && defined(FLA_CP_COLUMNS)
                                + BT * BT * sizeof(uint16_t)
#endif
                                );
                            auto* nodes = reinterpret_cast<__gm__ TreeLinks*>(meta + sizeof(View));
                            TreePrefix(group, Bytes(seed.b), extra[worker], nodes[i], ticket);
                        } else {
#ifdef FLA_CP_SCAN_VARIANT
                            if constexpr (UseMultiRoot) {
                                // A DB origin can release downstream consumers before doing
                                // its independent stripe work. No doubling input is live here.
                                const bool origin = !i && seg.part == ScanPiece::Owner &&
                                                    seg.from < 0 && seg.to >= 0;
                                if (origin) Prefix(group, Bytes(seed.b), links[i], seg, ticket);
                                if (!i) {
                                    MultiRoot<Gate>(workers, worker, Bytes(seed.b), view, ticket, inputs, h, groups, look,
                                                    bridgeCache, bridgeRows);
                                }
                                if (seg.part != ScanPiece::Stripe) {
                                    if (!origin) Prefix(group, Bytes(seed.b), links[i], seg, ticket);
                                } else if (i) {
                                    if ASCEND_IS_AIV {
                                        const int off = GetSubBlockIdx() * STATE_BYTES / 2;
                                        CopyHalf(Bytes(group.left.b) + off, Bytes(group.left.a) + off);
                                    }
                                }
                            } else
#endif
                            {
                                Prefix(group, Bytes(seed.b), links[i], seg, ticket);
                            }
                        }
                    }
                    PrepareJoin join{suffix ? helpers + tailLane : nullptr,
                                     tailSlot, ticket, (extent - suffix) / BT};
                    const int alternate = OVERLAP_SCAN && (h / groups) % 2 ? (front + priorLook) / BT : 0;
                    if (pass == 0) {
                        AdvanceSummary(group, seed, start, count, span, assisted ? &join : nullptr,
                                       paged ? (start >= resume ? -offset : 0) : (stream ? count : alternate),
                                       tailBank);
                        continue;
                    }
                    if (!summarize && assisted) {
                        join.Wait(group);
                    }
                    auto dst = output + RowBytes(seg.start + start, heads, h);
#ifdef FLA_CP_OVERLAP_SCAN
                    Finish(group, dst, heads * K, span, count, start + span < len, offset,
                           nullptr, nullptr, alternate, output + h * K * 2, reused / BT, n / BANK_ROWS, nullptr, nullptr, Primary,
                           tailBank);
#else
                    PrepareJoin next{join.helper, join.slot, h + groups < heads ? ticket + groups : 0, front / BT};
                    Finish(group, dst, heads * K, span, count, start + span < len, 0,
                           front && h + groups < heads ? &next : nullptr);
#endif
                }
            }
#ifdef FLA_CP_SESSION
            // Drain each send exactly once, before reusing its slot.
            if constexpr (UseMultiRoot) {
                if (seg.part != ScanPiece::Stripe && seg.to >= 0) {
                    RetirePrefix(group, links[i], seg, ticket);
                }
                if (i) continue;
                if ASCEND_IS_AIV {
                    namespace M = MultiRootLayout;
                    const auto* m = StripePlan(view);
                    const int k = worker % 8, lane = GetSubBlockIdx(), token = ticket - k;
                    const int dst = (k + 1) % 8, nodes = m[M::Stripes], base = m[M::Rank] / 8 * 8;
                    const int previous = m[M::Previous], first = m[M::First + k];
                    auto* stripe = workers + worker - k;
                    auto& g = stripe[k];
                    auto& last = stripe[7];
                    const bool active = m[M::Active] & (1 << k), carry = m[M::Carry] != 0;
                    const bool publish = k == 7 ? carry : active;
                    const bool send = m[M::Active] & (1 << (m[M::Rank] % 8));
                    if (publish) {
                        StateChannel credit(MrShift(stripe[dst], lane), STATE_BYTES / 2);
                        LocalWait(credit.ack, token, g);
                    }
                    if ((k == 7 && !lane) || (k == 6 && lane)) {
                        if (carry) {
                            for (int d = 0; (1 << d) < nodes - 1; ++d) {
                                if (m[M::Forward + d] && (!lane || base - (8 << d) > previous)) LocalWait(MrWire(MrSlot(stripe[d], 3)).ack, token, g);
                            }
                        }
                    }
                    if (k == 7) {
                        // Only the first shift still uses both lanes of k7.
                        if (active && (!lane || first < 0)) LocalWait(MrWire(MrSlot(last, 3)).ack, token, g);
                    }
                    if (send) LocalWait(MrWire(MrSlot(g, 0)).ack, token, g);
                }
            }
#endif
        }
        if constexpr (PipelineScan && !UseMultiRoot && !Cut && !TreeGroups && PREFETCH_SCAN) {
            // Finish all independent work before waiting for the sole sender.
            // Its slot must be acknowledged before the next head can issue.
            const int j = view.parts[0].to >= 0 ? 0 : view.segments - 1;
            const auto& tx = view.parts[j];
            if (tx.to >= 0) RetirePrefix(group, links[j],
                Segment{tx.start, tx.stop, tx.from, tx.to, tx.part}, ticket);
        }
    }
    if constexpr (lend) {
        if (helpTail && worker >= residue && worker < residue + donors) {
            const int lane = worker - residue;
            for (int slot = 0; slot < fanTail; ++slot) {
                const int id = lane * fanTail + slot;
                if (id >= residue) break;
                // Wait for the owner's prior Finish before writing its
                // disjoint suffix. Reuse the session's helper scratch only
                // after the preceding PrepareBatch has returned.
                const int h = heads - residue + id;
                const int ticket = (epoch - 1) * 128 + h + 1;
                auto& receiver = workers[id];
                auto& helper = helpers[lane];
                if ASCEND_IS_AIV {
                    LocalWait(helper.ready[slot][GetSubBlockIdx()], ticket, receiver);
                    CrossCoreSetFlag<2, PIPE_MTE3>(0);
                }
                if ASCEND_IS_AIC { CrossCoreWaitFlag<2, PIPE_MTE2>(0); }
                // A partial pair uses the natural one-head mapping.
                const int complete = helpTail / (2 * BT) * (2 * BT);
                if (complete) {
                    PrepareBatch<Gate>(receiver, inputs, h, n - helpTail, complete,
                                       (n - helpTail) / BT, Bytes(helper.prepare));
                }
                if (complete < helpTail) {
                    const int at = n - helpTail + complete;
                    PrepareBatch<Gate>(receiver, inputs, h, at, helpTail - complete,
                                       at / BT, Bytes(helper.prepare));
                }
                if ASCEND_IS_AIV {
                    LocalSignal(helper.done[slot][GetSubBlockIdx()], ticket);
                }
            }
        }
    }
}
} // namespace FlashKdaCp
