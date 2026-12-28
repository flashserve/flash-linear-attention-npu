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

// Two independent FP32 L1 banks, each up to 128 x 128. The right
// operand uses the 3D conversion into L0B for the 16x8 FP32 fractal.
template<int Rows, int Depth, bool Transpose = false>
__aicore__ inline void MatFp32(TPipe& pipe, GM_ADDR lhs, GM_ADDR rhs, GM_ADDR out)
{
    SetHF32Mode(HF32Mode::DISABLE);
    LocalTensor<float> a1(TPosition::A1, 0, K * K);
    LocalTensor<float> b1(TPosition::A1, STATE_BYTES, K * K);
    LocalTensor<float> a2(TPosition::A2, 0, K * K);
    LocalTensor<float> b2(TPosition::B2, 0, K * K);
    Nd2NzParams cp{};
    cp.ndNum = cp.dstNzNStride = 1;
    cp.nValue = cp.dstNzC0Stride = Transpose ? Depth : Rows;
    cp.dValue = cp.srcDValue = Transpose ? Rows : Depth;
    DataCopy(a1, Gm<float>(lhs), cp);
    cp.nValue = cp.dstNzC0Stride = Depth;
    cp.dValue = cp.srcDValue = K;
    DataCopy(b1, Gm<float>(rhs), cp);
    Fence<HardEvent::MTE2_MTE1>(pipe);
    LoadData3DParamsV2<float> trans{};
    trans.l1H = 1;
    trans.strideW = trans.strideH = trans.filterW = trans.filterH = 1;
    trans.dilationFilterW = trans.dilationFilterH = 1;
    trans.enTranspose = true;
    trans.l1W = trans.mExtension = Depth;
    if constexpr (Transpose) {
        trans.channelSize = trans.kExtension = Rows;
        LoadData(a2, a1, trans);
    } else {
        LoadData2DParams ld{};
        ld.repeatTimes = Depth / 8;
        ld.srcStride = Rows / 16;
        for (int row = 0; row < Rows; row += 16) {
            LoadData(a2[row * Depth], a1[row * 8], ld);
        }
    }
    trans.channelSize = trans.kExtension = K;
    LoadData(b2, b1, trans);
    Fence<HardEvent::MTE1_MTE2>(pipe);
    Fence<HardEvent::MTE1_M>(pipe);
    MmadParams mm{};
    mm.m = Rows;
    mm.k = Depth;
    mm.n = K;
    mm.cmatrixInitVal = true;
    Mmad(LocalTensor<float>(TPosition::CO1, 0, K * K), a2, b2, mm);
    Fence<HardEvent::M_MTE1>(pipe);
    Store<float, Rows>(pipe, out, Rows);
    Fence<HardEvent::FIX_MTE2>(pipe);
}

// Send before waiting, including the final exclusive shift. Copy the incoming
// half out of its symmetric slot before releasing the producer. No receiver
// waits for its own outgoing acknowledgement while still owing one upstream.
__aicore__ inline __gm__ int32_t* SessionFailure(__gm__ ScanGroup& group)
{
#ifdef FLA_CP_SESSION
    return group.cache.poison;
#else
    return nullptr;
#endif
}

__aicore__ inline void Exchange(GM_ADDR slot, GM_ADDR src, GM_ADDR dst, int left, int right,
                                int ticket, __gm__ int32_t* error, __gm__ int32_t* poison, int controlOffset = STATE_BYTES / 2, int bytes = STATE_BYTES / 2,
                                bool defer = false)
{
    StateChannel link(slot, controlOffset);
    if (right >= 0) {
        link.Send(src, bytes, right, ticket);
    }
    if (left >= 0) {
        if (link.Wait(link.ready, ticket, poison)) {
            CopyState(dst, link.data, bytes);
            link.Release(left, ticket);
        } else {
            aclshmemx_signal_op(error, 3, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
        }
    }
    if (!defer && right >= 0 && !link.Wait(link.ack, ticket, poison)) {
        aclshmemx_signal_op(error, 4, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
    }
}

template<bool StateOnly, bool KeepEntry = false>
__aicore__ inline void Combine(__gm__ ScanGroup& group, __gm__ Summary& right, __gm__ Summary& left)
{
    if ASCEND_IS_AIC {
        TPipe pipe;
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        // R after L. Consume A_R twice before overwriting it.
        MatFp32<K, K>(pipe, Bytes(right.a), Bytes(left.b), Bytes(group.cache.delta));
        // Delta B is visible after the first FIX. The second fence
        // still protects A_R and the incoming slot until both GEMMs retire.
        if constexpr (!StateOnly) {
            CrossCoreSetFlag<2, PIPE_FIX>(5);
            MatFp32<K, K>(pipe, Bytes(right.a), Bytes(left.a), Bytes(right.a));
        }
        CrossCoreSetFlag<2, PIPE_FIX>(1);
    }
    if ASCEND_IS_AIV {
        TPipe pipe;
        const int row = GetSubBlockIdx() * HALF_H;
        LocalTensor<float> b(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> product(TPosition::VECCALC, 32768, HALF_H);
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
        DataCopy(b, Gm<float>(Bytes(right.b))[row], HALF_H);
        if constexpr (StateOnly) {
            CrossCoreWaitFlag<2, PIPE_MTE2>(1);
        } else {
            CrossCoreWaitFlag<2, PIPE_MTE2>(5);
        }
        DataCopy(product, Gm<float>(Bytes(group.cache.delta))[row], HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        Add(b, b, product, HALF_H);
        Fence<HardEvent::V_MTE3>(pipe);
        // Whole-segment handoff retires B in place, keeping the entry for replay.
        auto dst = StateOnly && !KeepEntry ? Bytes(left.b) : Bytes(right.b);
        DataCopy(Gm<float>(dst)[row], b, HALF_H);
        if constexpr (!StateOnly) CrossCoreWaitFlag<2, PIPE_MTE2>(1);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}

constexpr int LOCAL_LEVELS = 4;
struct TreeLinks {
    Links peers;
    int root;
    int previous;
    int next;
};

struct TreeScratch {
    Summary saved[LOCAL_LEVELS];
    uint8_t down[LOCAL_LEVELS][2][LANE_BYTES];
};


// A local parent is the rightmost leaf of the interval. Only that PE
// consumes the incoming left subtree. Keep it through the root scan.
__aicore__ inline void MergeLevel(__gm__ ScanGroup& group, __gm__ Summary& incoming,
                                   int d, int left, int right, int ticket)
{
    if (left < 0 && right < 0) {
        return;
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        int offset = lane * STATE_BYTES / 2;
        auto* error = group.error[lane];
        if constexpr (PREFETCH_SCAN) {
            // Keep the same payload and control regions when a session switches
            // from C2 to C3. A float in a payload must never alias a new ticket.
            auto slot = Bytes(Channels(group).slots[d]);
            const int control = sizeof(Summary) + lane * 2 * LINE_BYTES;
            Exchange(slot + offset, Bytes(group.right.b) + offset, Bytes(incoming.b) + offset,
                     left, right, ticket, error, SessionFailure(group), control - offset);
            Exchange(slot + STATE_BYTES + offset, Bytes(group.right.a) + offset, Bytes(incoming.a) + offset,
                     left, right, ticket, error, SessionFailure(group), control + 4 * LINE_BYTES - STATE_BYTES - offset);
        } else {
            Exchange(Channels(group).slots[d][lane][0], Bytes(group.right.b) + offset, Bytes(incoming.b) + offset,
                     left, right, ticket, error, SessionFailure(group));
            Exchange(Channels(group).slots[d][lane][1], Bytes(group.right.a) + offset, Bytes(incoming.a) + offset,
                     left, right, ticket, error, SessionFailure(group));
        }
    }
    if (left >= 0) {
        Combine<false>(group, group.right, incoming);
    }
}

__aicore__ inline void Shift(__gm__ ScanGroup& group, GM_ADDR zero, int previous, int next, int ticket,
                             bool defer = false)
{
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        int offset = lane * STATE_BYTES / 2;
        Exchange(Channels(group).shift[lane], Bytes(group.right.b) + offset, Bytes(group.left.b) + offset,
                 previous, next, ticket, group.error[lane], SessionFailure(group),
                 STATE_BYTES / 2, STATE_BYTES / 2, defer);
        if (previous < 0) {
            CopyHalf(Bytes(group.left.b) + offset, zero + offset);
        }
    }
}

#ifdef FLA_CP_SCAN_VARIANT
constexpr bool PipelineScan = true;
#else
constexpr bool PipelineScan = false;
#endif

// Finish reads the private entry. Never recycle an outgoing slot
// until the destination has copied or consumed it, including on exit.
__aicore__ inline void RetirePrefix(__gm__ ScanGroup& group, const __gm__ Links& links,
                                    Segment seg, int ticket)
{
    // No other distance or shift uses this slot. Require every consumer
    // to finish before the next head can issue a put to the same distance.
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        if (PipelineScan && seg.to >= 0) {
            StateChannel state(Channels(group).shift[lane], STATE_BYTES / 2);
            if (!state.Wait(state.ack, ticket, SessionFailure(group))) {
                aclshmemx_signal_op(group.error[lane], 4, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
            }
        }
        for (int d = 0; d < LEVELS; ++d) {
            if (links.right[d] >= 0 && (!PipelineScan || links.left[d] >= 0 || lane == 0)) {
                StateChannel channel(Bytes(Channels(group).slots[d]), sizeof(Summary) + lane * 2 * LINE_BYTES);
                if (!channel.Wait(channel.ack, ticket, SessionFailure(group))) {
                    aclshmemx_signal_op(group.error[lane], 4, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
                }
            }
        }
    }
}

// Each distance owns a contiguous [B,A] payload followed by per-lane
// control lines. Both halves become visible before the Cube reads them.
// C2 uses all four control pairs, C3 uses two. C1 in the shared build has independent channels.
static_assert(4 * LANE_BYTES == sizeof(Summary) + 8 * LINE_BYTES);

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

#ifdef FLA_CP_OVERLAP_SCAN
// Each half of an evicted bank has a fixed W/U/Kg/Aqk/gk layout.
constexpr int BANK_TILES = TileCache<CACHE_TILES>::Capacity - CACHE_TILES;
static_assert(LOCAL_X && K == 2 * BT && BANK_TILES % 2 == 0);
constexpr int BANK_ROWS = BANK_TILES * (3 * BT + BT / 2 + 2);

__aicore__ inline GM_ADDR FutureRows(GM_ADDR head, int stride, int perHead, int batch, int lane, int primary)
{
    const int delta = (1 + batch / perHead) * primary;
    const int r = (batch % perHead) * BANK_ROWS + lane * (BANK_ROWS / 2);
    return head + static_cast<uint64_t>(r) * stride * 2 + delta * K * 2;
}

#endif

// Offsets in the copy and multiply helpers count elements. W, Qg, Kg and Aqk occupy 56 KiB
// in L0A. H and X occupy 48 KiB in L0B and each has two consumers.
// The three L0C ranges [0,32), [32,64), [64,128) KiB have one Fixpipe each.
struct OutputCube {
    __aicore__ inline LocalTensor<bfloat16_t> L1()
    {
        return LocalTensor<bfloat16_t>(TPosition::A1, 0, 65536);
    }

    __aicore__ inline LocalTensor<bfloat16_t> L0A()
    {
        return LocalTensor<bfloat16_t>(TPosition::A2, 0, 32768);
    }

    __aicore__ inline LocalTensor<bfloat16_t> L0B()
    {
        return LocalTensor<bfloat16_t>(TPosition::B2, 0, 32768);
    }

    __aicore__ inline LocalTensor<float> L0C()
    {
        return LocalTensor<float>(TPosition::CO1, 0, 32768);
    }

    template<int Rows, int Cols>
    __aicore__ inline void Copy(int off, GM_ADDR src, int pitch = Cols)
    {
        Nd2NzParams p{};
        p.ndNum = p.dstNzNStride = 1;
        p.nValue = p.dstNzC0Stride = Rows;
        p.dValue = Cols;
        p.srcDValue = pitch;
        DataCopy(L1()[off], Gm<bfloat16_t>(src), p);
    }

    template<int Depth>
    __aicore__ inline void LoadLeft(int off)
    {
        LoadData2DParams p{};
        p.repeatTimes = Depth / 16;
        p.srcStride = BT / 16;
        for (int i = 0; i < BT; i += 16) {
            LoadData(L0A()[off + i * Depth], L1()[off + i * 16], p);
        }
    }

    template<int Depth, int Width = K>
    __aicore__ inline void LoadRight(int off)
    {
        LoadData3DParamsV2<bfloat16_t> p{};
        p.l1H = p.strideW = p.strideH = p.filterW = p.filterH = 1;
        p.dilationFilterW = p.dilationFilterH = 1;
        p.l1W = p.mExtension = Depth;
        p.channelSize = p.kExtension = Width;
        p.enTranspose = true;
        LoadData(L0B()[off], L1()[32768 + off], p);
    }

    template<int Rows, int Depth, bool Init = true, int Width = K>
    __aicore__ inline void Gemm(int lhs, int rhs, int dst)
    {
        MmadParams mm{};
        mm.m = Rows;
        mm.k = Depth;
        mm.n = Width;
        mm.cmatrixInitVal = Init;
        Mmad(L0C()[dst], L0A()[lhs], L0B()[rhs], mm);
    }

    template<class T, int Rows, int Width = K>
    __aicore__ inline void Write(int off, GM_ADDR dst, int valid, int stride)
    {
        auto p = FixpipeParamsV220(Width, valid, Rows, stride, false);
        p.quantPre = sizeof(T) == 4 ? QuantMode_t::NoQuant : QuantMode_t::F322BF16;
        Fixpipe<T, float, CFG_ROW_MAJOR>(Gm<T>(dst), L0C()[off], p);
    }

    // Prepare owns two immutable BF16 identity matrices per lane. Lane zero's
    // first copy is at a fixed offset in this group's private workspace.
    static constexpr int I_POS = 3 * TILE + BT * BT;
    static constexpr int U_POS = K * K + TILE;
    __aicore__ inline void PrepareI(__gm__ ScanCache& s)
    {
        Copy<BT, BT>(I_POS, Bytes(s.prepare) + KdaPrepare::Arch22::Eye);
    }

    template<int Width>
    __aicore__ inline void FinishResidual(TPipe& pipe)
    {
        // [-W]H and I*U accumulate into one FP32 result. The only Fixpipe
        // converts X to BF16, directly to the K=64, N=Width NZ tile in L1.
        Gemm<BT, BT, false, Width>(I_POS, U_POS, 0);
        Fence<HardEvent::M_FIX>(pipe);
        auto params = FixpipeParamsV220(Width, BT, BT, BT, false);
        params.quantPre = QuantMode_t::F322BF16;
        Fixpipe<bfloat16_t, float, KdaPrepare::Arch22::NzOutput>(L1()[49152], L0C(), params);
    }

    __aicore__ inline void LoadQuery(__gm__ ScanCache& s, int t, GM_ADDR out, int stride, int valid,
                                    GM_ADDR tail = nullptr)
    {
        if constexpr (!OVERLAP_SCAN) {
            Copy<BT, K>(TILE, Bytes(s.qg + t * TILE));
        } else if (valid == BT) {
            // This head owns the output rows until this tile's final write.
            Nd2NzParams qg{};
            qg.ndNum = qg.dstNzNStride = 1;
            qg.nValue = qg.dstNzC0Stride = BT;
            qg.dValue = K;
            qg.srcDValue = stride;
            DataCopy(L1()[TILE], Gm<bfloat16_t>(out), qg);
        } else {
            Copy<BT, K>(TILE, tail ? tail : Bytes(s.qg));
        }
    }

    template<bool Mate = false, int Width = K, bool Ragged = false>
    __aicore__ inline void LocalStep(TPipe& pipe, __gm__ ScanCache& s,
                                      int t, GM_ADDR out, int stride, GM_ADDR saved,
                                      __gm__ ScanGroup* group = nullptr, int column = 0, int valid = BT)
    {
        // Direct ND-to-NZ reads avoid restoring the three largest matrices.
        // Column workers share immutable inputs but own separate state and deltas.
        auto& scratch = Width == K ? s : group->cache;
        const int pitch = saved ? stride : K;
#ifdef FLA_CP_OVERLAP_SCAN
        const int step = stride * (BANK_TILES / 2) * BT * 2;
#else
        constexpr int step = 0;
#endif
        Copy<BT, K>(0, saved ? saved : Bytes(s.w + t * TILE), pitch);
        if constexpr (Width == K) {
            Copy<BT, K>(32768 + U_POS, saved ? saved + step : Bytes(s.u + t * TILE), pitch);
        } else {
            // A partial column tile cannot borrow a full strided output tile.
            if (Ragged && valid < BT) {
                Copy<BT, Width>(32768 + U_POS, Bytes(s.x + column), K);
            } else {
                Copy<BT, Width>(32768 + U_POS, out, stride);
            }
        }
#ifndef FLA_CP_SCAN_VARIANT
        CrossCoreWaitFlag<2, PIPE_MTE2>(Mate ? 1 : 0);
        Copy<K, Width>(32768, Mate ? Bytes(group->w) : Bytes(scratch.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(0);
        LoadRight<K, Width>(0);
#endif
        if constexpr (Width == K) {
            LoadQuery(s, t, out, stride, Ragged ? valid : BT, Ragged && Mate ? Bytes(s.x) : nullptr);
        } else {
            Copy<BT, K>(TILE, Ragged && valid < BT ? Bytes(s.qg) : Bytes(s.u + t * TILE));
        }
        Copy<BT, BT>(3 * TILE, Bytes(s.aqk + t * BT * BT));
        Copy<BT, K>(2 * TILE, saved ? saved + 2 * step : Bytes(s.kg + t * TILE), pitch);
#ifdef FLA_CP_SCAN_VARIANT
        // On the scan path, the window or suffix join owns all five
        // prepared inputs. Only the BF16 shadow depends on the vector
        // update. It is still read strictly after its original signal.
        CrossCoreWaitFlag<2, PIPE_MTE2>(Mate ? 1 : 0);
        Copy<K, Width>(32768, Mate ? Bytes(group->w) : Bytes(scratch.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(0);
        LoadRight<K, Width>(0);
#endif
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K, true, Width>(0, 0, 0);
        LoadLeft<BT>(I_POS);
        LoadRight<BT, Width>(U_POS);
        Fence<HardEvent::MTE1_M>(pipe);
        FinishResidual<Width>(pipe);
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(TILE);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K, true, Width>(TILE, 0, TILE);
        LoadLeft<BT>(3 * TILE);
        LoadData2DParams tr{};
        tr.ifTranspose = true;
        tr.repeatTimes = TILE / 256;
        tr.srcStride = 1;
        LoadData(L0A()[2 * TILE], L1()[2 * TILE], tr);
        Fence<HardEvent::FIX_MTE1>(pipe);
        LoadRight<BT, Width>(K * K);
        Fence<HardEvent::MTE1_MTE2>(pipe);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K, BT, true, Width>(2 * TILE, K * K, 2 * TILE);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K, Width>(2 * TILE, Mate ? Bytes(group->right.a) : Bytes(scratch.delta), K, Width);
        CrossCoreSetFlag<2, PIPE_FIX>(Mate ? 2 : 3);
        Gemm<BT, BT, false, Width>(3 * TILE, K * K, TILE);
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::M_FIX>(pipe);
        Write<bfloat16_t, BT, Width>(TILE, out, Ragged ? valid : BT, stride);
        Fence<HardEvent::FIX_M>(pipe);
    }

    __aicore__ inline void Step(TPipe& pipe, __gm__ ScanCache& s,
                                int t, GM_ADDR out, int valid, int stride, GM_ADDR tail = nullptr)
    {
        Copy<BT, K>(0, Bytes(s.w + t * TILE));
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        Copy<K, K>(32768, Bytes(s.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(0);
        LoadRight<K>(0);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K>(0, 0, 0);
        LoadQuery(s, t, out, stride, valid, tail);
        Copy<BT, BT>(3 * TILE, Bytes(s.aqk + t * BT * BT));
        if (valid == BT) {
            Copy<BT, K>(2 * TILE, Bytes(s.kg + t * TILE));
        }
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, BT>(0, Bytes(s.product), BT, K);
        CrossCoreSetFlag<2, PIPE_FIX>(1);
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(TILE);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K>(TILE, 0, TILE);
        LoadLeft<BT>(3 * TILE);
        CrossCoreWaitFlag<2, PIPE_MTE2>(2);
        // Tail rows of Kg are zeroed by the AIV before it publishes X.
        if (valid != BT) {
            Copy<BT, K>(2 * TILE, Bytes(s.kg + t * TILE));
        }
        Copy<BT, K>(49152, Bytes(s.x));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadData2DParams tr{};
        tr.ifTranspose = true;
        tr.repeatTimes = TILE / 256;
        tr.srcStride = 1;
        LoadData(L0A()[2 * TILE], L1()[2 * TILE], tr);
        LoadRight<BT>(K * K);
        Fence<HardEvent::MTE1_MTE2>(pipe);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K, BT>(2 * TILE, K * K, 2 * TILE);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K>(2 * TILE, Bytes(s.delta), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(3);
        // AIV can advance H while the Cube finishes the output. X remains
        // in L0B until the final multiply. No second GM read is needed.
        Gemm<BT, BT, false>(3 * TILE, K * K, TILE);
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::M_FIX>(pipe);
        Write<bfloat16_t, BT>(TILE, out, valid, stride);
        Fence<HardEvent::FIX_M>(pipe);
    }
};

#ifdef FLA_CP_BF16_SUMMARY
// The family Prepare kernel stores -W and initializes the immutable identity.
// R = BF16((-W) BF16(B) + I U), T1 = BF16((-W) BF16(A)).
// Both Kg products accumulate in FP32, so the vector update adds both deltas.
static_assert(LOCAL_X && OVERLAP_SCAN && EARLY_WEIGHTS && K == 2 * BT);
// L1 holds Kg, U, -W, I, B and A. Once B has reached the matrix
// pipe, its L1 bank holds the adjacent NZ outputs R and T1.
struct SummaryCube : OutputCube {
    template<int Slot>
    __aicore__ inline void RoundTile(TPipe& pipe)
    {
        Fence<HardEvent::M_FIX>(pipe);
        auto p = FixpipeParamsV220(K, BT, BT, BT, false);
        p.quantPre = QuantMode_t::F322BF16;
        Fixpipe<bfloat16_t,float,KdaPrepare::Arch22::NzOutput>(L1()[(4 + Slot) * TILE], L0C()[Slot * TILE], p);
    }

    __aicore__ inline void FetchSummary(__gm__ ScanCache& s, int t)
    {
        Copy<BT,K>(2 * TILE, Bytes(s.w + t * TILE));
        Copy<BT,K>(TILE, Bytes(s.u + t * TILE));
        Copy<BT,K>(0, Bytes(s.kg + t * TILE));
    }

    __aicore__ inline void Step(TPipe& pipe, __gm__ ScanGroup& g, __gm__ ScanCache& s, int t, bool first, bool partial,
                                bool ready, int next)
    {
        if (partial) CrossCoreWaitFlag<2, PIPE_MTE2>(2);
        if (!ready) FetchSummary(s, t);
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        Copy<K,K>(4 * TILE, Bytes(s.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(2 * TILE);
        LoadRight<K>(0);
        Fence<HardEvent::MTE1_M>(pipe);
        // WB depends only on committed B. WA retains its own state
        // handshake, before the first read of the next rounded A.
        Gemm<BT,K>(2 * TILE, 0, 0);
        if (!first) {
            CrossCoreWaitFlag<2, PIPE_MTE2>(7);
            Copy<K,K>(6 * TILE, Bytes(g.w));
        }
        LoadData2DParams tr{};
        tr.ifTranspose = true;
        tr.repeatTimes = TILE / 256;
        tr.srcStride = 1;
        LoadData(L0A(), L1(), tr);
        LoadLeft<BT>(I_POS);
        LoadData3DParamsV2<bfloat16_t> u{};
        u.l1H = u.strideW = u.strideH = u.filterW = u.filterH = 1;
        u.dilationFilterW = u.dilationFilterH = 1;
        u.l1W = u.mExtension = BT;
        u.channelSize = u.kExtension = K;
        u.enTranspose = true;
        Fence<HardEvent::M_MTE1>(pipe);
        LoadData(L0B()[TILE], L1()[TILE], u);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT,BT,false>(I_POS, TILE, 0);
        RoundTile<0>(pipe);
        if (!first) {
            Fence<HardEvent::MTE2_MTE1>(pipe);
            LoadRight<K>(2 * TILE);
            Fence<HardEvent::MTE1_M>(pipe);
            Gemm<BT,K>(2 * TILE, 2 * TILE, TILE);
            // On the identity tile -W is still needed below for T1.
            // Otherwise W, U and Kg have already reached L0A/L0B.
            if (next >= 0) {
                Fence<HardEvent::MTE1_MTE2>(pipe);
                FetchSummary(s, next);
            }
            RoundTile<1>(pipe);
        }
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::FIX_MTE1>(pipe);
        LoadRight<BT>(0);
        Fence<HardEvent::FIX_M>(pipe);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K,BT>(0, 0, 0);
        LoadData3DParamsV2<bfloat16_t> ld{};
        ld.l1H = ld.strideW = ld.strideH = ld.filterW = ld.filterH = 1;
        ld.dilationFilterW = ld.dilationFilterH = 1;
        ld.l1W = ld.mExtension = BT;
        ld.channelSize = ld.kExtension = K;
        ld.enTranspose = true;
        LoadData(L0B()[TILE], L1()[first ? 2 * TILE : 5 * TILE], ld);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float,K>(0, Bytes(s.delta), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(5);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K,BT>(0, TILE, 2 * TILE);
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::MTE1_MTE2>(pipe);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float,K>(2 * TILE, Bytes(g.left.a), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(3);
        Fence<HardEvent::FIX_M>(pipe);
    }
};
#else
// The BF16 and FP32 parts share L0A and L0B but have disjoint L1 tiles.
// P and WA are single-use L0C results in [0, 32) and [32, 64) KiB.
// Retire both before the 64 KiB FP32 update consumes that L0C region.
struct SummaryCube : OutputCube {
    __aicore__ inline LocalTensor<float> FpL1()
    {
        return LocalTensor<float>(TPosition::A1, 131072, 5 * TILE);
    }

    __aicore__ inline LocalTensor<float> FpLeft()
    {
        return LocalTensor<float>(TPosition::A2, 0, 2 * TILE);
    }

    __aicore__ inline LocalTensor<float> FpRight()
    {
        return LocalTensor<float>(TPosition::B2, 0, 2 * TILE);
    }

    template<int Rows>
    __aicore__ inline void CopyFp(int off, GM_ADDR src)
    {
        Nd2NzParams p{};
        p.ndNum = p.dstNzNStride = 1;
        p.nValue = p.dstNzC0Stride = Rows;
        p.dValue = p.srcDValue = K;
        DataCopy(FpL1()[off], Gm<float>(src), p);
    }

    template<int Depth>
    __aicore__ inline void LoadTransposed(LocalTensor<float> dst, int src)
    {
        LoadData3DParamsV2<float> p{};
        p.l1H = p.strideW = p.strideH = p.filterW = p.filterH = 1;
        p.dilationFilterW = p.dilationFilterH = 1;
        p.l1W = p.mExtension = Depth;
        p.channelSize = p.kExtension = K;
        p.enTranspose = true;
        LoadData(dst, FpL1()[src], p);
    }

    __aicore__ inline void StepPrefetched(TPipe& pipe, __gm__ ScanGroup& g, int t, bool first, bool needA)
    {
        auto& s = g.cache;
        CrossCoreWaitFlag<2, PIPE_MTE2>(2);
        CopyFp<BT>(2 * TILE, Bytes(g.w));
        if constexpr (EARLY_WEIGHTS) {
            // The FP32 state has a separate producer from the two weights.
            // The first tile of each batch already has a committed seed.
            Copy<BT, K>(2 * TILE, Bytes(s.w + t * TILE));
            CopyFp<BT>(3 * TILE, Bytes(g.kg));
            Copy<BT, K>(0, Bytes(s.kg + t * TILE));
            // t is a physical cache index. Only a noninitial logical tile waits.
            if (needA) {
                CrossCoreWaitFlag<2, PIPE_MTE2>(7);
            }
        }
        if (!first) {
            CopyFp<K>(0, Bytes(g.right.a));
        }
        Fence<HardEvent::MTE2_MTE1>(pipe);
        if constexpr (!EARLY_WEIGHTS) {
            Copy<BT, K>(2 * TILE, Bytes(s.w + t * TILE));
            CopyFp<BT>(3 * TILE, Bytes(g.kg));
            Copy<BT, K>(0, Bytes(s.kg + t * TILE));
        }
        MmadParams mm{};
        mm.cmatrixInitVal = true;
        mm.n = K;
        if (!first) {
            LoadTransposed<K>(FpRight(), 0);
            LoadData2DParams ld{};
            ld.repeatTimes = K / 8;
            ld.srcStride = BT / 16;
            for (int r = 0; r < BT; r += 16) {
                LoadData(FpLeft()[r * K], FpL1()[2 * TILE + r * 8], ld);
            }
            Fence<HardEvent::MTE1_M>(pipe);
            mm.m = BT;
            mm.k = K;
            Mmad(L0C()[TILE], FpLeft(), FpRight(), mm);
            Fence<HardEvent::M_FIX>(pipe);
            Write<float, BT>(TILE, Bytes(g.left.b), BT, K);
        }
        if constexpr (!EARLY_WEIGHTS) {
            Fence<HardEvent::MTE2_MTE1>(pipe);
        }
        LoadLeft<K>(2 * TILE);
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        Copy<K, K>(32768, Bytes(s.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        if (!first) {
            Fence<HardEvent::FIX_MTE2>(pipe);
            CopyFp<BT>(4 * TILE, Bytes(g.left.b));
            Fence<HardEvent::M_MTE1>(pipe);
        }
        LoadRight<K>(0);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K>(2 * TILE, 0, 0);
        LoadData2DParams tr{};
        tr.ifTranspose = true;
        tr.repeatTimes = TILE / 256;
        tr.srcStride = 1;
        LoadData(L0A(), L1(), tr);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, BT>(0, Bytes(s.product), BT, K);
        CrossCoreSetFlag<2, PIPE_FIX>(1);
        Fence<HardEvent::M_MTE1>(pipe);
        LoadTransposed<BT>(FpLeft()[TILE], 3 * TILE);
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadTransposed<BT>(FpRight(), first ? 2 * TILE : 4 * TILE);
        Fence<HardEvent::MTE1_M>(pipe);
        Fence<HardEvent::FIX_M>(pipe);
        mm.m = K;
        mm.k = BT;
        Mmad(L0C(), FpLeft()[TILE], FpRight(), mm);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K>(0, Bytes(g.left.a), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(3);
        CrossCoreWaitFlag<2, PIPE_MTE2>(4);
        Copy<BT, K>(49152, Bytes(s.x));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadRight<BT>(K * K);
        Fence<HardEvent::MTE1_MTE2>(pipe);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K, BT>(0, K * K, 2 * TILE);
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K>(2 * TILE, Bytes(s.delta), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(5);
        Fence<HardEvent::FIX_M>(pipe);
    }

    __aicore__ inline void StepSummary(TPipe& pipe, __gm__ ScanGroup& g, int t, bool first)
    {
        auto& s = g.cache;
        Copy<BT, K>(0, Bytes(s.w + t * TILE));
        // Publishing BF16 B also orders the previous FP32 A store.
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        Copy<K, K>(32768, Bytes(s.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        if (!first) {
            CopyFp<K>(0, Bytes(g.right.a));
        }
        LoadLeft<K>(0);
        LoadRight<K>(0);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K>(0, 0, 0);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, BT>(0, Bytes(s.product), BT, K);
        CrossCoreSetFlag<2, PIPE_FIX>(1);
        Fence<HardEvent::M_MTE1>(pipe);
        if (!first) {
            Fence<HardEvent::MTE2_MTE1>(pipe);
            LoadTransposed<K>(FpRight(), 0);
        }
        CrossCoreWaitFlag<2, PIPE_MTE2>(2);
        CopyFp<BT>(2 * TILE, Bytes(g.w));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        CopyFp<BT>(3 * TILE, Bytes(g.kg));
        Copy<BT, K>(2 * TILE, Bytes(s.kg + t * TILE));
        MmadParams mm{};
        mm.cmatrixInitVal = true;
        mm.n = K;
        if (!first) {
            LoadData2DParams ld{};
            ld.repeatTimes = K / 8;
            ld.srcStride = BT / 16;
            for (int r = 0; r < BT; r += 16) {
                LoadData(FpLeft()[r * K], FpL1()[2 * TILE + r * 8], ld);
            }
            Fence<HardEvent::MTE1_M>(pipe);
            mm.m = BT;
            mm.k = K;
            Mmad(L0C()[TILE], FpLeft(), FpRight(), mm);
            Fence<HardEvent::M_FIX>(pipe);
            Write<float, BT>(TILE, Bytes(g.left.b), BT, K);
        }
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadTransposed<BT>(FpLeft()[TILE], 3 * TILE);
        if (!first) {
            // WA must remain IEEE FP32. The GM relay is loaded after Fixpipe.
            Fence<HardEvent::FIX_MTE2>(pipe);
            CopyFp<BT>(4 * TILE, Bytes(g.left.b));
            Fence<HardEvent::MTE2_MTE1>(pipe);
            Fence<HardEvent::M_MTE1>(pipe);
        }
        LoadTransposed<BT>(FpRight(), first ? 2 * TILE : 4 * TILE);
        // The second BF16 GEMM uses the lower half of L0A, never Kg_FP32.
        LoadData2DParams tr{};
        tr.ifTranspose = true;
        tr.repeatTimes = TILE / 256;
        tr.srcStride = 1;
        LoadData(L0A(), L1()[2 * TILE], tr);
        Fence<HardEvent::MTE1_M>(pipe);
        Fence<HardEvent::FIX_M>(pipe);
        mm.m = K;
        mm.k = BT;
        Mmad(L0C(), FpLeft()[TILE], FpRight(), mm);
        CrossCoreWaitFlag<2, PIPE_MTE2>(4);
        Copy<BT, K>(49152, Bytes(s.x));
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K>(0, Bytes(g.left.a), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(3);
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadRight<BT>(K * K);
        Fence<HardEvent::MTE1_MTE2>(pipe);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K, BT>(0, K * K, 2 * TILE);
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K>(2 * TILE, Bytes(s.delta), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(5);
        Fence<HardEvent::FIX_M>(pipe);
    }
};

__aicore__ inline void PrepareWeights(TPipe& pipe, __gm__ ScanGroup& group,
                                  LocalTensor<bfloat16_t> tmp, LocalTensor<float> fp, int tile, int span, int alternate)
{
    auto& s = group.cache;
    const int lane = GetSubBlockIdx();
    const int tok = lane * HALF_X;
    const int off = CacheIndex(s, tile, alternate) * TILE + tok;
    const int valid = span - tile * BT < BT ? span - tile * BT : BT;
    DataCopy(tmp, Gm<bfloat16_t>(Bytes(s.w))[off], HALF_X);
    DataCopy(tmp[HALF_X], Gm<bfloat16_t>(Bytes(s.kg))[off], HALF_X);
    Fence<HardEvent::MTE2_V>(pipe);
    const int begin = lane * (BT / 2);
    const int live = valid > begin ? (valid - begin) * K : 0;
    if (live < HALF_X) {
        Duplicate(tmp[live], bfloat16_t(0), HALF_X - live);
        Duplicate(tmp[HALF_X + live], bfloat16_t(0), HALF_X - live);
        PipeBarrier<PIPE_V>();
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopy(Gm<bfloat16_t>(Bytes(s.kg))[off + live], tmp[HALF_X + live], HALF_X - live);
    }
    Cast(fp, tmp, RoundMode::CAST_NONE, TILE);
    Fence<HardEvent::V_MTE3>(pipe);
}

__aicore__ inline void PublishWeights(__gm__ ScanGroup& group, LocalTensor<float> fp, int tok)
{
    DataCopy(Gm<float>(Bytes(group.w))[tok], fp, HALF_X);
    DataCopy(Gm<float>(Bytes(group.kg))[tok], fp[HALF_X], HALF_X);
    CrossCoreSetFlag<2, PIPE_MTE3>(2);
}
#endif

// Each helper prepares one suffix for each of FANOUT workers in head order.
// Ready and done have a single writer per AIV and per cache generation.
constexpr int FANOUT = FLA_CP_HELPER_BANKS == 8 ? 2 : 4;
struct PrepHelper {
#ifdef FLA_CP_DYNAMIC
    GM_ADDR prepare;
    uint8_t alignment[LINE_BYTES - sizeof(GM_ADDR)];
#else
    uint8_t prepare[KdaPrepare::Arch22::GroupBytes];
#endif
    int32_t ready[HelperSlots][2][LINE_BYTES / sizeof(int32_t)];
    int32_t done[HelperSlots][2][LINE_BYTES / sizeof(int32_t)];
    int32_t early[HelperSlots][2][LINE_BYTES / sizeof(int32_t)];
    int32_t prepared[HelperSlots][2][LINE_BYTES / sizeof(int32_t)];
#ifdef FLA_CP_DYNAMIC
    uint8_t padding[4096 - (8 * HelperSlots + 1) * LINE_BYTES];
#else
    uint8_t padding[4096 - 8 * HelperSlots * LINE_BYTES];
#endif
};
static_assert(sizeof(PrepHelper) % 4096 == 0);

__aicore__ inline void LocalSignal(__gm__ int32_t* word, int ticket)
{
    aclshmemx_signal_op(word, ticket, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
    aclshmem_quiet();
}

__aicore__ inline void LocalWait(__gm__ int32_t* word, int ticket, __gm__ ScanGroup& group)
{
    // Even on failure execute the matching MIX flag sequence. Returning
    // from just one AIV could strand the Cube or the other lane.
    if (!WaitTicket(word, ticket, SessionFailure(group))) {
        LocalSignal(group.error[GetSubBlockIdx()], 4);
    }
}

struct PrepareJoin {
    __gm__ PrepHelper* helper;
    int slot;
    int ticket;
    int tile;

    __aicore__ inline void Release() const
    {
        if ASCEND_IS_AIC {
            CrossCoreSetFlag<2, PIPE_FIX>(7);
        }
        if ASCEND_IS_AIV {
            CrossCoreWaitFlag<2, PIPE_MTE3>(7);
            LocalSignal(helper->early[slot][GetSubBlockIdx()], ticket);
        }
    }

    __aicore__ inline void Wait(__gm__ ScanGroup& group) const
    {
        if ASCEND_IS_AIV {
            LocalWait(helper->done[slot][GetSubBlockIdx()], ticket, group);
            CrossCoreSetFlag<2, PIPE_MTE3>((FLA_CP_CUT_PARTS || PREFETCH_SCAN) ? 6 : 0);
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag<2, PIPE_MTE2>((FLA_CP_CUT_PARTS || PREFETCH_SCAN) ? 6 : 0);
        }
    }
};

#ifdef FLA_CP_BF16_SUMMARY
// Keep the two FP32 state slices alive through the batch. A nonzero
// start resumes both matrices from the previous batch, including at tile zero.
// With A = I the stored -W is already the rounded signed T1.
__aicore__ inline void AdvanceSummary(__gm__ ScanGroup& group, __gm__ Summary& seed, int start, int count, int span,
                                      const PrepareJoin* join = nullptr, int alternate = 0, __gm__ ScanCache* extra = nullptr)
{
    auto& s = extra ? *extra : group.cache;
    TPipe pipe;
    if ASCEND_IS_AIC {
        SetHF32Mode(HF32Mode::DISABLE);
        SummaryCube core;
        core.PrepareI(s);
        bool ready = false;
        for (int tile = 0; tile < count; ++tile) {
            if (join && tile == join->tile) join->Wait(group);
            // The first actual access to a helper or tail tile must
            // follow its join or its padding publication respectively.
            const bool first = !start && !tile;
            const bool more = !first && tile + 1 < count && (tile + 2) * BT <= span &&
                              (!join || tile + 1 != join->tile);
            const int next = more ? CacheIndex(s, tile + 1, alternate) : -1;
            core.Step(pipe, group, s, CacheIndex(s, tile, alternate), first, span - tile * BT < BT, ready, next);
            ready = more;
        }
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        const int row = lane * HALF_H;
        const int tok = lane * HALF_X;
        LocalTensor<float> b(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> a(TPosition::VECCALC, 32768, HALF_H);
        LocalTensor<bfloat16_t> tmp(TPosition::VECCALC, 65536, HALF_H);
        LocalTensor<bfloat16_t> snap(TPosition::VECCALC, 81920, HALF_H);

        LocalTensor<float> work(TPosition::VECCALC, 131072, HALF_H);
        LocalTensor<float> decay(TPosition::VECCALC, 163840, K / 2);
        LocalTensor<float> factors(TPosition::VECCALC, 164096, 512);

        DataCopy(b, Gm<float>(start ? Bytes(group.right.b) : Bytes(seed.b))[row], HALF_H);
        DataCopy(a, Gm<float>(start ? Bytes(group.right.a) : Bytes(seed.a))[row], HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        for (int tile = 0; tile < count; ++tile) {
            const int slot = CacheIndex(s, tile, alternate);
            if (join && tile == join->tile) join->Wait(group);
            const int valid = span - tile * BT < BT ? span - tile * BT : BT;
            const int off = slot * TILE + tok;
            const int begin = lane * (BT / 2);
            const int live = valid > begin ? (valid - begin) * K : 0;
            if (valid < BT) {
                if (live < HALF_X) {
                    Duplicate(tmp, bfloat16_t(0), HALF_X - live);
                    Fence<HardEvent::V_MTE3>(pipe);
                    DataCopy(Gm<bfloat16_t>(Bytes(s.u))[off + live], tmp, HALF_X - live);
                    DataCopy(Gm<bfloat16_t>(Bytes(s.w))[off + live], tmp, HALF_X - live);
                    DataCopy(Gm<bfloat16_t>(Bytes(s.kg))[off + live], tmp, HALF_X - live);
                    Fence<HardEvent::MTE3_V>(pipe);
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(2);
            }
            if (!tile || valid < BT) {
                Cast(tmp, b, RoundMode::CAST_RINT, HALF_H);
                Fence<HardEvent::V_MTE3>(pipe);
                DataCopy(Gm<bfloat16_t>(Bytes(s.shadow))[row], tmp, HALF_H);
                CrossCoreSetFlag<2, PIPE_MTE3>(0);
            }
            if (start || tile) {
                Cast(snap, a, RoundMode::CAST_RINT, HALF_H);
                Fence<HardEvent::V_MTE3>(pipe);
                DataCopy(Gm<bfloat16_t>(Bytes(group.w))[row], snap, HALF_H);
                CrossCoreSetFlag<2, PIPE_MTE3>(7);
            }
            DataCopy(decay, Gm<float>(Bytes(s.gk))[slot * K + lane * K / 2], K / 2);
            Fence<HardEvent::MTE2_V>(pipe);
            Exp(decay, decay, K / 2);
            PipeBarrier<PIPE_V>();
            Brcb(factors, decay, 8, {1, 8});
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams p{1, 1, 0, 16, 16, 1};
            Mul(a, a, factors, 64, K / 2, p);
            Mul(a[64], a[64], factors, 64, K / 2, p);
            Mul(b, b, factors, 64, K / 2, p);
            Mul(b[64], b[64], factors, 64, K / 2, p);
            Fence<HardEvent::V_MTE2>(pipe);
            CrossCoreWaitFlag<2, PIPE_MTE2>(5);
            DataCopy(work, Gm<float>(Bytes(s.delta))[row], HALF_H);
            Fence<HardEvent::MTE2_V>(pipe);
            Add(b, b, work, HALF_H);
            // B is final for this tile, while the independent A update
            // may still be in flight. Keep the FP32 value live in UB.
            // A short last tile needs tmp for padding before publication.
            if (tile + 1 < count && (tile + 2) * BT <= span) {
                Fence<HardEvent::MTE3_V>(pipe);
                PipeBarrier<PIPE_V>();
                Cast(tmp, b, RoundMode::CAST_RINT, HALF_H);
                Fence<HardEvent::V_MTE3>(pipe);
                DataCopy(Gm<bfloat16_t>(Bytes(s.shadow))[row], tmp, HALF_H);
                CrossCoreSetFlag<2, PIPE_MTE3>(0);
            }
            Fence<HardEvent::V_MTE2>(pipe);
            CrossCoreWaitFlag<2, PIPE_MTE2>(3);
            DataCopy(work, Gm<float>(Bytes(group.left.a))[row], HALF_H);
            Fence<HardEvent::MTE2_V>(pipe);
            PipeBarrier<PIPE_V>();
            ApplyWeight(a, work, HALF_H);
            PipeBarrier<PIPE_V>();
            Fence<HardEvent::MTE3_MTE2>(pipe);
            Fence<HardEvent::MTE3_V>(pipe);
        }
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopy(Gm<float>(Bytes(group.right.a))[row], a, HALF_H);
        DataCopy(Gm<float>(Bytes(group.right.b))[row], b, HALF_H);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}
#else
// Both paths reuse tmp after the current shadow has been stored. The
// next tile may be the first one owned by the suffix helper.
__aicore__ inline void NextWeights(TPipe& pipe, __gm__ ScanGroup& group, LocalTensor<bfloat16_t> tmp,
                                   LocalTensor<float> fp, int next, int span, const PrepareJoin* join, int alternate)
{
    Fence<HardEvent::MTE3_MTE2>(pipe);
    Fence<HardEvent::MTE3_V>(pipe);
    if (join && next == join->tile) {
        join->Wait(group);
    }
    PrepareWeights(pipe, group, tmp, fp, next, span, alternate);
}

// Keep B resident through the batch. Compute WA while the vector cores
// form the BF16 residual. The left summary is dead until the first exchange,
// so its two matrices can hold WA and Kg^T WA.
__aicore__ inline void AdvanceSummary(__gm__ ScanGroup& group, __gm__ Summary& seed, int start, int count, int span,
                                      const PrepareJoin* join = nullptr, int alternate = 0,
                                      __gm__ ScanCache* = nullptr)
{
    auto& s = group.cache;
    TPipe pipe;
    if ASCEND_IS_AIC {
        SetHF32Mode(HF32Mode::DISABLE);
        SummaryCube core;
        for (int tile = 0; tile < count; ++tile) {
            const int slot = CacheIndex(s, tile, alternate);
            if (join && tile == join->tile) {
                join->Wait(group);
            }
            if constexpr (PREFETCH_SCAN) {
                core.StepPrefetched(pipe, group, slot, start == 0 && tile == 0, tile != 0);
            } else {
                core.StepSummary(pipe, group, slot, start == 0 && tile == 0);
            }
        }
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        const int row = lane * HALF_H;
        const int tok = lane * HALF_X;
        LocalTensor<float> b(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> a(TPosition::VECCALC, 32768, HALF_H);
        LocalTensor<bfloat16_t> tmp(TPosition::VECCALC, 65536, HALF_H);
        LocalTensor<float> fp(TPosition::VECCALC, 81920, TILE);
        LocalTensor<float> residual(TPosition::VECCALC, 114688, HALF_X);
        LocalTensor<float> work(TPosition::VECCALC, 131072, HALF_H);
        LocalTensor<float> decay(TPosition::VECCALC, 163840, K / 2);
        LocalTensor<float> factors(TPosition::VECCALC, 164096, 512);
        LocalTensor<bfloat16_t> u(TPosition::VECCALC, 166144, HALF_X);
        DataCopy(b, Gm<float>(start ? Bytes(group.right.b) : Bytes(seed.b))[row], HALF_H);
        DataCopy(a, Gm<float>(start ? Bytes(group.right.a) : Bytes(seed.a))[row], HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        if constexpr (PREFETCH_SCAN) {
            PrepareWeights(pipe, group, tmp, fp, 0, span, alternate);
            PublishWeights(group, fp, tok);
        }
        for (int tile = 0; tile < count; ++tile) {
            const int slot = CacheIndex(s, tile, alternate);
            if (!PREFETCH_SCAN && join && tile == join->tile) {
                join->Wait(group);
            }
            const int valid = span - tile * BT < BT ? span - tile * BT : BT;
            const int off = slot * TILE + tok;
            if constexpr (PREFETCH_SCAN) {
                Fence<HardEvent::MTE3_V>(pipe);
                PipeBarrier<PIPE_V>();
            }
            Cast(tmp, b, RoundMode::CAST_RINT, HALF_H);
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<bfloat16_t>(Bytes(s.shadow))[row], tmp, HALF_H);
            CrossCoreSetFlag<2, PIPE_MTE3>(0);
            DataCopy(decay, Gm<float>(Bytes(s.gk))[slot * K + lane * K / 2], K / 2);
            DataCopy(u, Gm<bfloat16_t>(Bytes(s.u))[off], HALF_X);
#if FLA_CP_SCAN_PIPELINE
            const int begin = lane * (BT / 2);
            const int live = valid > begin ? (valid - begin) * K : 0;
            Fence<HardEvent::MTE2_V>(pipe);
#else
            Fence<HardEvent::MTE3_MTE2>(pipe);
            DataCopy(tmp, Gm<bfloat16_t>(Bytes(s.w))[off], HALF_X);
            DataCopy(tmp[HALF_X], Gm<bfloat16_t>(Bytes(s.kg))[off], HALF_X);
            Fence<HardEvent::MTE2_V>(pipe);
            const int begin = lane * (BT / 2);
            const int live = valid > begin ? (valid - begin) * K : 0;
            if (live < HALF_X) {
                Duplicate(tmp[live], bfloat16_t(0), HALF_X - live);
                Duplicate(tmp[HALF_X + live], bfloat16_t(0), HALF_X - live);
                PipeBarrier<PIPE_V>();
                Fence<HardEvent::V_MTE3>(pipe);
                DataCopy(Gm<bfloat16_t>(Bytes(s.kg))[off + live], tmp[HALF_X + live], HALF_X - live);
            }
            Cast(fp, tmp, RoundMode::CAST_NONE, TILE);
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<float>(Bytes(group.w))[tok], fp, HALF_X);
            DataCopy(Gm<float>(Bytes(group.kg))[tok], fp[HALF_X], HALF_X);
            CrossCoreSetFlag<2, PIPE_MTE3>(2);
#endif
            if (EARLY_WEIGHTS && tile + 1 < count) {
                NextWeights(pipe, group, tmp, fp, tile + 1, span, join, alternate);
            }
            CrossCoreWaitFlag<2, PIPE_MTE2>(1);
            DataCopy(work, Gm<float>(Bytes(s.product))[tok], HALF_X);
            Cast(residual, u, RoundMode::CAST_NONE, HALF_X);
            Fence<HardEvent::MTE2_V>(pipe);
            PipeBarrier<PIPE_V>();
            ApplyWeight(residual, work, HALF_X);
            PipeBarrier<PIPE_V>();
            Cast(u, residual, RoundMode::CAST_RINT, HALF_X);
            if (live < HALF_X) {
                PipeBarrier<PIPE_V>();
                Duplicate(u[live], bfloat16_t(0), HALF_X - live);
            }
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<bfloat16_t>(Bytes(s.x))[tok], u, HALF_X);
            CrossCoreSetFlag<2, PIPE_MTE3>(4);
            // WB completion proves both current weights have reached L1.
            // Only now may this lane overwrite their GM relay.
            if (EARLY_WEIGHTS && tile + 1 < count) {
                PublishWeights(group, fp, tok);
            }
            Exp(decay, decay, K / 2);
            PipeBarrier<PIPE_V>();
            Brcb(factors, decay, 8, {1, 8});
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams p{1, 1, 0, 16, 16, 1};
            Mul(a, a, factors, 64, K / 2, p);
            Mul(a[64], a[64], factors, 64, K / 2, p);
            Mul(b, b, factors, 64, K / 2, p);
            Mul(b[64], b[64], factors, 64, K / 2, p);
            Fence<HardEvent::V_MTE2>(pipe);
            if (PREFETCH_SCAN && !EARLY_WEIGHTS && tile + 1 < count) {
                NextWeights(pipe, group, tmp, fp, tile + 1, span, join, alternate);
            }
            CrossCoreWaitFlag<2, PIPE_MTE2>(3);
            DataCopy(work, Gm<float>(Bytes(group.left.a))[row], HALF_H);
            Fence<HardEvent::MTE2_V>(pipe);
            PipeBarrier<PIPE_V>();
            ApplyWeight(a, work, HALF_H);
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<float>(Bytes(group.right.a))[row], a, HALF_H);
            if (PREFETCH_SCAN && tile + 1 < count) {
                if constexpr (EARLY_WEIGHTS) {
                    CrossCoreSetFlag<2, PIPE_MTE3>(7);
                } else {
                    PublishWeights(group, fp, tok);
                }
            }
            Fence<HardEvent::V_MTE2>(pipe);
            CrossCoreWaitFlag<2, PIPE_MTE2>(5);
            DataCopy(work, Gm<float>(Bytes(s.delta))[row], HALF_H);
            Fence<HardEvent::MTE2_V>(pipe);
            Add(b, b, work, HALF_H);
            PipeBarrier<PIPE_V>();
            Fence<HardEvent::MTE3_MTE2>(pipe);
            Fence<HardEvent::MTE3_V>(pipe);
        }
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopy(Gm<float>(Bytes(group.right.b))[row], b, HALF_H);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}
#endif

// Use the wait for X to compute Qg H,
// then accumulate Aqk X in the same L0C and issue just one output Fixpipe.
// The two vectors retain the FP32 state throughout this batch.
#ifdef FLA_CP_EXTENDED
template<bool Load>
__aicore__ inline void TransposeState(TPipe& pipe, LocalTensor<float> src, LocalTensor<float> dst)
{
    constexpr int rows = Load ? K : K/2;
    constexpr int cols = Load ? K/2 : K;
    LocalTensor<uint32_t> offsets(TPosition::VECCALC, 65536, rows);
    for (int r = 0; r < rows; ++r) offsets.SetValue(r, r * cols * sizeof(float));
    Fence<HardEvent::S_V>(pipe);
    for (int c = 0; c < cols; ++c) Gather(dst[c*rows], src, offsets, c*sizeof(float), rows);
    Fence<HardEvent::V_MTE3>(pipe);
}

__aicore__ inline void ExportState(TPipe& pipe, GM_ADDR dst, LocalTensor<float> state,
                                  LocalTensor<float> scratch, bool vk)
{
    const int lane = GetSubBlockIdx();
    if (vk) {
        TransposeState<false>(pipe, state, scratch);
        DataCopy(Gm<float>(dst)[lane*K/2], scratch, DataCopyParams{K, K/16, 0, K/16});
    } else {
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopy(Gm<float>(dst)[lane*HALF_H], state, HALF_H);
    }
    Fence<HardEvent::MTE3_MTE2>(pipe);
    Fence<HardEvent::MTE3_V>(pipe);
}
#endif

__aicore__ inline void Finish(__gm__ ScanGroup& group, GM_ADDR output, int stride, int span,
                              int count, bool carry, int offset = 0, const PrepareJoin* next = nullptr,
                              const PrepareJoin* incoming = nullptr, int alternate = 0,
                              GM_ADDR head = nullptr, int fromRows = 0, int perHead = 0,
                              GM_ADDR entry = nullptr, GM_ADDR tail = nullptr, int primary = FLA_CP_BASE_BANKS,
                              __gm__ ScanCache* extra = nullptr
#ifdef FLA_CP_EXTENDED
                               , GM_ADDR final = nullptr, bool vk = false
#endif
                               )
{
    auto& s = extra ? *extra : group.cache;
    TPipe pipe;
    if ASCEND_IS_AIC {
        OutputCube core;
        if constexpr (LOCAL_X) {
            if (span >= BT) {
                core.PrepareI(s);
            }
        }
        for (int tile = 0; tile < count; ++tile) {
            if (incoming && tile + offset == incoming->tile) {
                incoming->Wait(group);
            }
            int valid = span - tile * BT < BT ? span - tile * BT : BT;
            auto out = output + tile * BT * stride * 2;
            if (LOCAL_X && valid == BT) {
                GM_ADDR saved = nullptr;
#ifdef FLA_CP_OVERLAP_SCAN
                if (tile < fromRows) {
                    constexpr int half = BANK_TILES / 2;
                    saved = FutureRows(head, stride, perHead, tile / BANK_TILES, (tile % BANK_TILES) / half, primary);
                    saved += (tile % half) * BT * stride * 2;
                }
#endif
                core.LocalStep(pipe, s, CacheIndex(s, tile, alternate, offset), out, stride, saved);
            } else {
                core.Step(pipe, s, CacheIndex(s, tile, alternate, offset), out, valid, stride, tail);
            }
            if (next && tile + 1 == next->tile) {
                next->Release();
            }
        }
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        const int row = lane * HALF_H;
        const int tok = lane * HALF_X;
        LocalTensor<float> state(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> work(TPosition::VECCALC, 32768, HALF_H);
        LocalTensor<float> residual(TPosition::VECCALC, 65536, HALF_X);
        LocalTensor<bfloat16_t> tmp(TPosition::VECCALC, 81920, HALF_H);
        LocalTensor<float> decay(TPosition::VECCALC, 98304, K / 2);
        LocalTensor<float> factors(TPosition::VECCALC, 98560, 512);
        LocalTensor<bfloat16_t> u(TPosition::VECCALC, 100608, HALF_X);
        auto h = Gm<float>(entry ? entry : Bytes(group.left.b))[row];
        DataCopy(state, h, HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        for (int tile = 0; tile < count; ++tile) {
            if (incoming && tile + offset == incoming->tile) {
                incoming->Wait(group);
            }
            Cast(tmp, state, RoundMode::CAST_RINT, HALF_H);
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<bfloat16_t>(Bytes(s.shadow))[row], tmp, HALF_H);
            CrossCoreSetFlag<2, PIPE_MTE3>(0);
            if (LOCAL_X && span - tile * BT >= BT) {
                DataCopy(decay, Gm<float>(Bytes(s.gk))[CacheIndex(s, tile, alternate, offset) * K + lane * K / 2], K / 2);
                Fence<HardEvent::MTE2_V>(pipe);
                Exp(decay, decay, K / 2);
                PipeBarrier<PIPE_V>();
                Brcb(factors, decay, 8, {1, 8});
                PipeBarrier<PIPE_V>();
            } else {
                DataCopy(u, Gm<bfloat16_t>(Bytes(s.u))[CacheIndex(s, tile, alternate, offset) * TILE + tok], HALF_X);
                DataCopy(decay, Gm<float>(Bytes(s.gk))[CacheIndex(s, tile, alternate, offset) * K + lane * K / 2], K / 2);
                Fence<HardEvent::MTE2_V>(pipe);
                Cast(residual, u, RoundMode::CAST_NONE, HALF_X);
                CrossCoreWaitFlag<2, PIPE_MTE2>(1);
                DataCopy(work, Gm<float>(Bytes(s.product))[tok], HALF_X);
                Exp(decay, decay, K / 2);
                PipeBarrier<PIPE_V>();
                Brcb(factors, decay, 8, {1, 8});
                Fence<HardEvent::MTE2_V>(pipe);
                ApplyWeight(residual, work, HALF_X);
                PipeBarrier<PIPE_V>();
                Cast(u, residual, RoundMode::CAST_RINT, HALF_X);
                const int live = (span - tile * BT - lane * (BT / 2)) * K;
                if (live < HALF_X) {
                    int n = live > 0 ? live : 0;
                    PipeBarrier<PIPE_V>();
                    Duplicate(u[n], bfloat16_t(0), HALF_X - n);
                    Fence<HardEvent::V_MTE3>(pipe);
                    DataCopy(Gm<bfloat16_t>(Bytes(s.kg))[CacheIndex(s, tile, alternate, offset) * TILE + tok + n], u[n], HALF_X - n);
                }
                Fence<HardEvent::V_MTE3>(pipe);
                DataCopy(Gm<bfloat16_t>(Bytes(s.x))[tok], u, HALF_X);
                CrossCoreSetFlag<2, PIPE_MTE3>(2);
            }
            BinaryRepeatParams p{1, 1, 0, 16, 16, 1};
            Mul(state, state, factors, 64, K / 2, p);
            Mul(state[64], state[64], factors, 64, K / 2, p);
            Fence<HardEvent::V_MTE2>(pipe);
            CrossCoreWaitFlag<2, PIPE_MTE2>(3);
            DataCopy(work, Gm<float>(Bytes(s.delta))[row], HALF_H);
            Fence<HardEvent::MTE2_V>(pipe);
            PipeBarrier<PIPE_V>();
            Add(state, state, work, HALF_H);
            PipeBarrier<PIPE_V>();
            Fence<HardEvent::MTE3_V>(pipe);
            Fence<HardEvent::MTE3_MTE2>(pipe);
            if (next && tile + 1 == next->tile) {
                next->Release();
            }
        }
        if (carry) {
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(h, state, HALF_H);
            Fence<HardEvent::MTE3_MTE2>(pipe);
            Fence<HardEvent::MTE3_V>(pipe);
        }
#ifdef FLA_CP_EXTENDED
        // Residual storage is dead after the last completed state update.
        if (final) ExportState(pipe,final,state,work,vk);
#endif
    }
}

#ifdef FLA_CP_EXTENDED
__aicore__ inline void FinishExtended(__gm__ ScanGroup& g, GM_ADDR dst, int stride, int span,
                                      int count, bool carry, GM_ADDR final, bool vk)
{
    Finish(g,dst,stride,span,count,carry,0,nullptr,nullptr,0,nullptr,0,0,nullptr,nullptr,
           FLA_CP_BASE_BANKS,nullptr,final,vk);
}
#endif

// Both dimensions fit in the ABI's int32 fields. Their product and the
// BF16 byte offset need 64 bits, including the first multiplication.
__aicore__ inline uint64_t RowBytes(int outer, int stride, int inner)
{
    return (static_cast<uint64_t>(outer) * stride + inner) * K * sizeof(bfloat16_t);
}

struct Inputs {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR gate;
    GM_ADDR beta;
    GM_ADDR aLog;
    GM_ADDR output;
    int tokens;
    int heads;
    int qkGroup;
    int mode;
    float scale;
    float bound;
#ifdef FLA_CP_EXTENDED
    GM_ADDR bias = nullptr;
#endif
};

#ifdef FLA_CP_OVERLAP_SCAN
// The output layout is [token, head, K]. A long segment has no early
// cross-head Prepare. Until this worker releases the next head, its rows are
// private and unused. Store complete, evicted batches there, never Qg (which
// is already in its own head's output rows).
template<bool Save>
__aicore__ inline void TransferRows(TPipe& pipe, GM_ADDR buffer, GM_ADDR rows, int heads, int count)
{
    constexpr int STEP = 512;
    auto local = LocalTensor<bfloat16_t>(TPosition::VECCALC, 0, STEP * K);
    for (int r = 0; r < count; r += STEP) {
        const int span = count - r < STEP ? count - r : STEP;
        auto compact = Gm<bfloat16_t>(buffer)[r * K];
        auto row = Gm<bfloat16_t>(rows)[r * heads * K];
        DataCopyParams load{static_cast<uint16_t>(span), K / 16,
                            static_cast<uint16_t>(Save ? 0 : (heads - 1) * K / 16), 0};
        DataCopyParams store{static_cast<uint16_t>(span), K / 16, 0,
                             static_cast<uint16_t>(Save ? (heads - 1) * K / 16 : 0)};
        if constexpr (Save) {
            DataCopy(local, compact, load);
        } else {
            DataCopy(local, row, load);
        }
        Fence<HardEvent::MTE2_MTE3>(pipe);
        if constexpr (Save) {
            DataCopy(row, local, store);
        } else {
            DataCopy(compact, local, store);
        }
        Fence<HardEvent::MTE3_MTE2>(pipe);
    }
}

template<bool Save>
__aicore__ inline void TransferBank(__gm__ ScanGroup& group, const Inputs& src, int h, int batch, int slot, int primary)
{
    if ASCEND_IS_AIV {
        TPipe pipe;
        // Both lanes finish the preceding summary before the spare bank is
        // prepared again. Each lane copies its own disjoint half. On replay
        // only Aqk and gk return to compact slots. OutputCube reads the rest.
        const int perHead = src.tokens / BANK_ROWS;
        const int lane = GetSubBlockIdx();
        constexpr int half = BANK_TILES / 2;
        constexpr int fullRows = half * BT;
        const int tile = slot + lane * half;
        const int stride = src.heads * K * 2;
        auto rows = FutureRows(src.output + h * K * 2, src.heads * K, perHead, batch, lane, primary);
        auto& s = group.cache;
        if constexpr (Save) {
            TransferRows<Save>(pipe, Bytes(s.w + tile * TILE), rows, src.heads, fullRows);
            TransferRows<Save>(pipe, Bytes(s.u + tile * TILE), rows + fullRows * stride, src.heads, fullRows);
            TransferRows<Save>(pipe, Bytes(s.kg + tile * TILE), rows + 2 * fullRows * stride, src.heads, fullRows);
        }
        TransferRows<Save>(pipe, Bytes(s.aqk + tile * BT * BT), rows + 3 * fullRows * stride, src.heads, fullRows / 2);
        // Each FP32 gate vector occupies two rows of BF16 storage. Copy the bits.
        TransferRows<Save>(pipe, Bytes(s.gk + tile * K), rows + 7 * fullRows / 2 * stride, src.heads, 2 * half);
        CrossCoreSetFlag<2, PIPE_MTE3>(6);
        CrossCoreWaitFlag<2, PIPE_MTE2>(7);
    }
    if ASCEND_IS_AIC {
        // Join both writers before the next Prepare or Finish claims these rows.
        CrossCoreWaitFlag<2, PIPE_MTE2>(6);
        CrossCoreSetFlag<2, PIPE_MTE2>(7);
    }
}
#endif

template<uint32_t Gate>
// Share Prepare across call sites in large DAV_2201 specializations to
// keep relative jumps in range.
#ifdef FLA_CP_OUTLINE_PREPARE
__aicore__ __attribute__((noinline))
#else
__aicore__ inline
#endif
void PrepareBatch(__gm__ ScanGroup& group, const Inputs& src, int h, int pos, int span,
                                   int offset = 0, GM_ADDR workspace = nullptr, GM_ADDR tail = nullptr, GM_ADDR rows = nullptr
#ifdef FLA_CP_SCAN_VARIANT
                                   , __gm__ ScanCache* extra = nullptr, int localPieces = 0, int headStep = 0
#endif
                                   )
{
    const int count = (span + BT - 1) / BT;
    KdaPrepare::PrepareKernelArgs a{};
#ifdef FLA_CP_SCAN_VARIANT
    Bind(a, extra ? *extra : group.cache, span);
#else
    Bind(a, group.cache, span);
#endif
    if (workspace) {
        a.workspace = workspace;
        if (tail) a.qgScaled = tail;
        a.gk += offset * K * sizeof(float);
        a.w += offset * TILE * sizeof(bfloat16_t);
        a.u += offset * TILE * sizeof(bfloat16_t);
        a.kg += offset * TILE * sizeof(bfloat16_t);
        if constexpr (!OVERLAP_SCAN) {
            a.qgScaled += offset * TILE * sizeof(bfloat16_t);
        }
        a.aqk += offset * BT * BT * sizeof(bfloat16_t);
    }
    // Keep the FP32 inverse shared by all input transforms.
    a.tiling.normMode = src.mode & Contract::Norm;
    a.tiling.betaMode = (src.mode & Contract::Sigmoid) != 0;
    a.tiling.gateMode = (src.mode & Contract::RawGate) ? (src.bound < 0 ? 2 : 1) : 0;
    a.tiling.scale = src.scale;
    a.tiling.lowerBound = src.bound;
    a.tiling.totalChunks = count;
    // For an even number of full chunks, reinterpret the
    // two halves of this one head as independent work for
    // the two AIVs. Both still use the same physical A_log.
    if (span % (2 * BT) == 0) {
        a.tiling.seqLen = span / 2;
        a.tiling.totalChunks = count / 2;
        a.tiling.qkHeadNum = a.tiling.valueHeadNum = 2;
        a.tiling.headsPerPartition = 2;
    }
#ifdef FLA_CP_SCAN_VARIANT
    if (localPieces) {
        // Each subcore starts from that head's own Q/K group, values and A_log.
        // An inactive lane still initializes its table, so it uses the first head.
        if ASCEND_IS_AIV {
            if (localPieces == 2 && GetSubBlockIdx()) h += headStep;
        }
        // Cube stores each U to a separate padded tile. No W is needed.
        a.w = nullptr;
        a.tiling.totalChunks = 1;
        a.tiling.qkHeadNum = a.tiling.valueHeadNum = localPieces;
        a.tiling.headsPerPartition = localPieces;
    }
#endif
    // pos is always rank-local, independent of the current window size.
    const uint64_t row = static_cast<uint64_t>(h) * src.tokens + pos;
    const uint64_t offsetBytes = row * K * sizeof(bfloat16_t);
    // Map the logical value head before Prepare splits its token interval
    // between the two AIVs. The virtual lane index is not a Q/K head.
    const int qkHead = h / src.qkGroup;
    const uint64_t qkBytes = RowBytes(qkHead, src.tokens, pos);
    a.q = src.q + qkBytes;
    a.k = src.k + qkBytes;
    a.v = src.v + offsetBytes;
#ifdef FLA_CP_EXTENDED
    a.tiling.hasDtBias = src.bias != nullptr;
    if (a.tiling.hasDtBias) a.dtBias = src.bias + uint64_t(h) * K * sizeof(float);
    a.gateFloat = (src.mode & Contract::GateFloat) != 0;
    a.betaFloat = (src.mode & Contract::BetaFloat) != 0;
    a.rawGate = src.gate + row * K * (a.gateFloat ? sizeof(float) : sizeof(bfloat16_t));
    a.beta = src.beta + row * (a.betaFloat ? sizeof(float) : sizeof(bfloat16_t));
#else
    a.rawGate = src.gate + offsetBytes;
    a.beta = src.beta + row * sizeof(bfloat16_t);
#endif
    a.aLog = (src.mode & Contract::HasAlpha) ? src.aLog + h * 4 : nullptr;
#ifdef FLA_CP_OVERLAP_SCAN
    auto dst = src.output + RowBytes(pos, src.heads, h);
#ifdef FLA_CP_COLUMNS
    if (rows) {
        // U and the final result share a column owner. Both cores need
        // the entire Qg row, so it lives in U's original cache instead.
#ifdef FLA_CP_RAGGED
        a.u = dst;
        a.uHeads = src.heads;
        a.shortU = Bytes(group.cache.x);
#else
        a.u = dst;
        a.uHeads = src.heads;
#endif
    }
#endif
    Prepare<Gate, true, LOCAL_X>(a, rows ? rows : dst, rows ? 1 : src.heads);
#else
    Prepare<Gate, true, LOCAL_X>(a);
#endif
}

// Paired uses separate Qg scratch for each head (qg, x). Columns
// shares Qg within a team and stores partial U in that bank's x.
// These lanes are otherwise used only by the single-head replay.
template<uint32_t Gate, bool Ragged>
__aicore__ inline void PrepareOwner(__gm__ ScanGroup& group, const Inputs& src, int h, int pos, int span,
                                    int offset, GM_ADDR workspace, GM_ADDR rows, bool mate = false)
{
    if constexpr (!Ragged) {
        PrepareBatch<Gate>(group, src, h, pos, span, offset, workspace, nullptr, rows);
    } else {
        const int paired = span / (2 * BT) * (2 * BT);
        // Keep the two-AIV mapping for complete jobs. Only the odd chunk
        // and short chunk share one single-head Prepare invocation.
        for (int done = 0; done < span;) {
            const int n = !done && paired ? paired : span - done;
            const int tile = offset + done / BT;
            auto& cache = group.cache;
            auto qg = mate ? Bytes(cache.x) : Bytes(cache.qg);
            const int valid = n % BT;
            if (valid) {
                const int last = tile + n / BT;
                // Clear only private padding, never the following sequence.
                // The second lane is idle on this single-head job.
                if ASCEND_IS_AIV {
                    if (GetSubBlockIdx() == 0) {
                        TPipe pipe;
                        LocalTensor<bfloat16_t> zero(TPosition::VECCALC, 0, TILE);
                        Duplicate(zero, bfloat16_t(0), TILE);
                        Fence<HardEvent::V_MTE3>(pipe);
                        const int start = last * TILE + valid * K, count = (BT - valid) * K;
                        DataCopy(Gm<bfloat16_t>(Bytes(cache.w))[start], zero, count);
                        DataCopy(Gm<bfloat16_t>(Bytes(cache.kg))[start], zero, count);
                        auto u = rows ? Bytes(cache.x) : Bytes(cache.u + last * TILE);
                        DataCopy(Gm<bfloat16_t>(u)[valid * K], zero, count);
                        DataCopy(Gm<bfloat16_t>(qg)[valid * K], zero, count);
                        DataCopy(Gm<bfloat16_t>(Bytes(cache.aqk))[(last * BT + valid) * BT], zero, (BT - valid) * BT);
                        Fence<HardEvent::MTE3_V>(pipe);
                        Fence<HardEvent::MTE3_MTE2>(pipe);
                    }
                }
            }
            PrepareBatch<Gate>(group, src, h, pos + done, n, tile, workspace, qg,
                               rows ? rows + done * K * sizeof(bfloat16_t) : nullptr);
            done += n;
        }
    }
}

// Cut mode never performs a doubling exchange. Reuse its unused symmetric
// slots for the return half of Zigzag and for the local turn, respectively.
// The saved turn must outlive prefix replay and the next segment's summary.
__aicore__ inline void CutTransfer(__gm__ ScanGroup& group, GM_ADDR zero, Segment seg,
                                     int ticket, bool receive, bool completed = false, int bytes = STATE_BYTES / 2)
{
    const int lane = GetSubBlockIdx();
    const int peer = receive ? seg.from : seg.to;
    const int offset = lane * bytes;
    auto state = (completed ? Bytes(group.right.b) : Bytes(group.left.b)) + offset;
    if (peer < 0) {
        if (receive) {
            CopyState(state, zero + offset, bytes);
        }
    } else if (peer == aclshmem_my_pe()) {
#ifdef FLA_CP_FAMILY
        auto local = Channels(group).turn + offset;
#else
        auto local = Channels(group).slots[1][lane][0];
#endif
        CopyState(receive ? state : local, receive ? local : state, bytes);
    } else {
#ifdef FLA_CP_FAMILY
#ifdef FLA_CP_SESSION
        // A contiguous session has one direction. Direct and Columns use
        // the first half of the same payload and the same two control lines.
        auto channel = Bytes(Channels(group).cutChannel[lane]);
        constexpr int control = STATE_BYTES;
#else
        auto channel = Channels(group).cutChannel[seg.part ? 1 : 0][lane];
        constexpr int control = STATE_BYTES / 2;
#endif
#else
        auto channel = seg.part ? Channels(group).slots[0][lane][0] : Channels(group).shift[lane];
        constexpr int control = STATE_BYTES / 2;
#endif
        Exchange(channel, state, state, receive ? peer : -1, receive ? -1 : peer,
                 ticket, group.error[lane], SessionFailure(group), control, bytes);
    }
}

// Contiguous sessions have one predecessor and at most one successor
// per rank. Both half-heads share a single payload, ticket and credit.
// Each lane occupies two consecutive half channels, including controls.
__aicore__ inline void SendPair(__gm__ ScanGroup& group, GM_ADDR zero, Segment seg, int ticket, int step)
{
#if defined(FLA_CP_SESSION) && defined(FLA_CP_FAMILY)
    static_assert(STATE_BYTES + 2 * LINE_BYTES <= 2 * LANE_BYTES);
    const int lane = GetSubBlockIdx();
    if (seg.to < 0) return;
    auto state = lane ? Bytes(group.left.a) : Bytes(group.left.b);
    auto channel = Bytes(Channels(group).cutChannel[lane]);
    Exchange(channel, state, state, -1, seg.to, ticket, group.error[lane],
             SessionFailure(group), STATE_BYTES, STATE_BYTES);
#else
    CutTransfer(group, zero, seg, ticket, false, true);
    CutTransfer(group, zero, seg, ticket + step, false);
#endif
}

// A zero cut never replays the prefix. Its batches can therefore use
// the full physical cache, including the normally reserved prefix bank.
#ifdef FLA_CP_FAMILY
constexpr int DIRECT_TOKENS = TileCache<CACHE_TILES>::Capacity * BT;
#else
constexpr int DIRECT_TOKENS = CACHE_TILES * BT;
#endif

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

__aicore__ inline int LocalTail(int len, bool direct, int heads, int Primary, int Aux, PrepPolicy Policy,
                                PrepUse mode = PrepUse::Direct)
{
#ifdef FLA_CP_RAGGED
    if (len > (direct ? DIRECT_TOKENS : CACHE_TILES * BT)) return 0;
#else
    if (len > (direct ? DIRECT_TOKENS : CACHE_TILES * BT) || len % (2 * BT)) return 0;
#endif
    return Aux ? PlanPrepare(len, heads, Primary, Aux, mode, false, Policy).tail : 0;
}

template<int Slot, int Width = K>
__aicore__ inline void PutShadow(TPipe& pipe, __gm__ ScanGroup& group, LocalTensor<float> state,
                                 LocalTensor<bfloat16_t> shadow, int row)
{
    Cast(shadow, state, RoundMode::CAST_RINT, (K / 2 * Width));
    Fence<HardEvent::V_MTE3>(pipe);
    auto target = Slot ? Bytes(group.w) : Bytes(group.cache.shadow);
    DataCopy(Gm<bfloat16_t>(target)[row], shadow, (K / 2 * Width));
    CrossCoreSetFlag<2, PIPE_MTE3>(Slot ? 1 : 0);
}

template<int Slot, int Width = K>
__aicore__ inline void AdvanceOne(TPipe& pipe, __gm__ ScanGroup& group, LocalTensor<float> state,
                                 int t, int lane, int row, __gm__ ScanGroup& bank)
{
    LocalTensor<float> work(TPosition::VECCALC, 98304, (K / 2 * Width));
    LocalTensor<float> decay(TPosition::VECCALC, 131072, K / 2);
    LocalTensor<float> factors(TPosition::VECCALC, 131328, 512);
    DataCopy(decay, Gm<float>(Bytes(bank.cache.gk))[t * K + lane * K / 2], K / 2);
    Fence<HardEvent::MTE2_V>(pipe);
    Exp(decay, decay, K / 2);
    PipeBarrier<PIPE_V>();
    Brcb(factors, decay, 8, {1, 8});
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams p{1, 1, 0, Width / 8, Width / 8, 1};
    Mul(state, state, factors, 64, K / 2, p);
    if constexpr (Width == K) Mul(state[64], state[64], factors, 64, K / 2, p);
    CrossCoreWaitFlag<2, PIPE_MTE2>(Slot ? 2 : 3);
    auto source = Slot ? Bytes(group.right.a) : Bytes(group.cache.delta);
    DataCopy(work, Gm<float>(source)[row], (K / 2 * Width));
    Fence<HardEvent::MTE2_V>(pipe);
    PipeBarrier<PIPE_V>();
    Add(state, state, work, (K / 2 * Width));
    PipeBarrier<PIPE_V>();
    Fence<HardEvent::V_MTE2>(pipe);
    Fence<HardEvent::MTE3_V>(pipe);
}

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


// A single private tile starts at zero and has no state consumer.
// X is exactly U. Only the product Aqk * U contributes to the output.
template<uint32_t Gate>
__aicore__ __attribute__((noinline)) void LocalTile(__gm__ ScanCache& s, GM_ADDR out, int stride, int rows
#ifdef FLA_CP_SCAN_VARIANT
                                                     , int index = 0
#endif
                                                     )
{
#ifndef FLA_CP_SCAN_VARIANT
    constexpr int index = 0;
#endif
    TPipe pipe;
    if ASCEND_IS_AIV {
        if (rows < BT) {
            // Prepare stores live rows only. Each lane owns the padding of
            // one matrix. Its valid data stays in place until the GM read.
            const bool u = GetSubBlockIdx() == 0;
            const int width = u ? K : BT;
            const int count = (BT - rows) * width;
            LocalTensor<bfloat16_t> pad(TPosition::VECCALC, 0, TILE);
            Duplicate(pad, bfloat16_t(0), count);
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<bfloat16_t>(u ? Bytes(s.u) : Bytes(s.aqk))[(index * BT + rows) * width], pad, count);
            Fence<HardEvent::MTE3_V>(pipe);
        }
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
        CrossCoreWaitFlag<2, PIPE_MTE2>(3);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        Multiply<BT, BT>(pipe, Bytes(s.aqk + index * BT * BT), Bytes(s.u + index * TILE));
        Store<bfloat16_t, BT>(pipe, out, rows, stride);
        CrossCoreSetFlag<2, PIPE_FIX>(3);
    }
}


#ifdef FLA_CP_SCAN_VARIANT
template<uint32_t Gate>
__aicore__ __attribute__((noinline)) void ShortHeads(__gm__ ScanGroup& group, const Inputs& src,
                                                     int h, int pos, int rows, int count, int step)
{
    PrepareBatch<Gate>(group, src, h, pos, rows, 0, Bytes(group.cache.prepare),
                       nullptr, nullptr, nullptr, count, step);
    for (int j = 0; j < count; ++j) {
        auto out = src.output + RowBytes(pos, src.heads, h + j * step);
        LocalTile<Gate>(group.cache, out, src.heads * K, rows, j);
    }
}
#endif

// A private sequence has no peers. Every group, including a spare
// helper, owns a complete session bank. Distribute disjoint (segment,
// head) pairs without consuming any state or credit channel.
template<uint32_t Gate>
__aicore__ __attribute__((noinline)) void PrivatePieces(__gm__ ScanGroup& group, const Inputs& src,
        const __gm__ View& view, GM_ADDR zero, int worker, int team)
{
    int first = worker;
    for (int i = 0; i < view.segments; ++i) {
        const auto& p = view.parts[i];
        if (p.part == ScanPiece::Owner) continue;
        int h = first;
#ifdef FLA_CP_SCAN_VARIANT
        if (p.stop - p.start <= BT) {
            // Preserve the flattened round-robin, even if a group owns one or no head.
            for (; h < view.heads;) {
                const int count = 1 + (h + team < view.heads);
                ShortHeads<Gate>(group, src, h, p.start, p.stop - p.start, count, team);
                h += count * team;
            }
            first = h - view.heads;
            continue;
        }
#endif
        for (; h < view.heads; h += team) {
            for (int pos = p.start, n = 0; pos < p.stop; pos += n) {
                n = p.stop - pos < DIRECT_TOKENS ? p.stop - pos : DIRECT_TOKENS;
                for (int done = 0; done < n;) {
                    const int left = n - done;
                    const int size = left >= 2 * BT ? left / (2 * BT) * (2 * BT) : left;
                    PrepareBatch<Gate>(group, src, h, pos + done, size, done / BT, Bytes(group.cache.prepare));
                    done += size;
                }
#ifndef FLA_CP_SCAN_VARIANT
                if (pos == p.start && n == p.stop - pos && n <= BT) {
                    LocalTile<Gate>(group.cache, src.output + RowBytes(pos, view.heads, h), view.heads * K, n);
                    continue;
                }
#endif
                if (pos == p.start && n < p.stop - pos) Shift(group, zero, -1, -1, 0);
                auto out = src.output + RowBytes(pos, view.heads, h);
                Finish(group, out, view.heads * K, n, (n + BT - 1) / BT, pos + n < p.stop,
                       0, nullptr, nullptr, 0, nullptr, 0, 0,
                       pos == p.start && n == p.stop - pos ? zero : nullptr);
            }
        }
        // Continue the flattened (private piece, head) round-robin.
        first = h - view.heads;
    }
}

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
