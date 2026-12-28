// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

// Included within FlashKdaCp after the session cache and signal helpers.
static_assert(sizeof(ScanGroup::pad) >= 21 * LINE_BYTES);
constexpr int MR_BYTES = MultiRootLayout::Lanes * LANE_BYTES;

__aicore__ inline void MrState(__gm__ ScanGroup& group, __gm__ Summary& right, __gm__ Summary& left, __gm__ Summary& result)
{
    if ASCEND_IS_AIC {
        TPipe pipe;
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        // B = A_right * B_left + B_right. A is a separate task.
        MatFp32<K, K>(pipe, Bytes(right.a), Bytes(left.b), Bytes(group.cache.delta));
        CrossCoreSetFlag<2, PIPE_FIX>(1);
    }
    if ASCEND_IS_AIV {
        TPipe pipe;
        const int row = GetSubBlockIdx() * HALF_H;
        LocalTensor<float> b(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> product(TPosition::VECCALC, 32768, HALF_H);
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
        DataCopy(b, Gm<float>(Bytes(right.b))[row], HALF_H);
        CrossCoreWaitFlag<2, PIPE_MTE2>(1);
        DataCopy(product, Gm<float>(Bytes(group.cache.delta))[row], HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        Add(b, b, product, HALF_H);
        Fence<HardEvent::V_MTE3>(pipe);
        auto dst = Bytes(result.b);
        DataCopy(Gm<float>(dst)[row], b, HALF_H);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}

__aicore__ inline const __gm__ int32_t* StripePlan(const __gm__ View& view)
{
    return reinterpret_cast<const __gm__ int32_t*>(reinterpret_cast<const __gm__ uint8_t*>(&view) + sizeof(View) + view.segments * sizeof(Links));
}

// A3 multi-root prefix. Eight adjacent ranks own eight head stripes. Each MIX
// group transforms one leaf of its local stripe, then returns the exclusive
// state to the original head owner. Peers are resolved by the host.
__aicore__ inline GM_ADDR MrSlot(__gm__ ScanGroup& g, int d)
{
    return Bytes(g.cache.slots) - MR_BYTES + d * 4 * LANE_BYTES;
}

__aicore__ inline GM_ADDR MrShift(__gm__ ScanGroup& g, int lane)
{
    return Bytes(g.cache.slots) - (2 - lane) * LANE_BYTES;
}

__aicore__ inline __gm__ Summary& MrData(__gm__ ScanGroup& g, int d)
{
    return *reinterpret_cast<__gm__ Summary*>(MrSlot(g, d));
}

__aicore__ inline __gm__ int32_t* MrFlag(__gm__ ScanGroup& g, int id)
{
    return reinterpret_cast<__gm__ int32_t*>(g.pad + (1 + 2 * id + GetSubBlockIdx()) * LINE_BYTES);
}

__aicore__ inline StateChannel MrWire(GM_ADDR p)
{
    return StateChannel(p, sizeof(Summary) + GetSubBlockIdx() * 2 * LINE_BYTES);
}

__aicore__ inline void MrSend(GM_ADDR slot, __gm__ Summary& data, int pe, int token)
{
    int off = GetSubBlockIdx() * STATE_BYTES;
    aclshmem_putmem_signal(slot + off, Bytes(&data) + off, STATE_BYTES,
                           MrWire(slot).ready, token, ACLSHMEM_SIGNAL_SET, pe);
}

// The wire uses one matrix per lane, whereas vector addition reads
// half of B per lane. Lane 1 must observe B's ready line before issuing
// its own MTE2 load, even when A has already arrived.
__aicore__ inline void MrReceive(GM_ADDR slot, int token, __gm__ ScanGroup& g)
{
    LocalWait(MrWire(slot).ready, token, g);
    if (GetSubBlockIdx() == 1) {
        LocalWait(StateChannel(slot, sizeof(Summary)).ready, token, g);
    }
}

// A combined B was written by two lanes. Retire both halves before
// lane 0 forwards the full matrix, including between doubling rounds.
__aicore__ inline void MrForward(GM_ADDR slot, __gm__ Summary& data, int peer, int token)
{
    if ASCEND_IS_AIV {
        CrossCoreSetFlag<2, PIPE_MTE3>(6);
        CrossCoreWaitFlag<2, PIPE_MTE2>(7);
        MrSend(slot, data, peer, token);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<2, PIPE_MTE2>(6);
        CrossCoreSetFlag<2, PIPE_MTE2>(7);
    }
}

// Slot zero is the scatter payload. Each Sklansky level reads an immutable
// earlier version. Nodes that skip a level retain their old version.
__aicore__ inline int MrVersion(int leaf, int first, int levels)
{
    for (int d = levels - 1; d >= 0; --d) {
        int step = 1 << d;
        if ((leaf & step) && first < (leaf & -step)) return d + 1;
    }
    return 0;
}

// A and B are disjoint outputs. The A worker waits for both lane
// publications before its first MTE2 load, then publishes after FIX.
__aicore__ inline void MrLinear(__gm__ Summary& right, __gm__ Summary& left, __gm__ Summary& result)
{
    if ASCEND_IS_AIV {
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
        CrossCoreWaitFlag<2, PIPE_MTE2>(1);
    }
    if ASCEND_IS_AIC {
        TPipe pipe;
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        MatFp32<K, K>(pipe, Bytes(right.a), Bytes(left.a), Bytes(result.a));
        CrossCoreSetFlag<2, PIPE_FIX>(1);
    }
}

// Local products publish A and B on separate lines. A_right * A_left
// never consumes B. The B task consumes A_right, B_right and B_left.
// A remote leaf keeps the two-lane acquire protocol in MrReceive.
__aicore__ inline void WaitLocalOperand(__gm__ ScanGroup& g, int version, int token, bool needA, bool needB)
{
    if (version == 0) {
        const auto slot = MrSlot(g, 0);
        // One-matrix reads do not depend on the peer lane. Keep both
        // acquires on a state task's right input (both lanes read B).
        if (needA && needB) MrReceive(slot, token, g);
        else LocalWait(StateChannel(slot, sizeof(Summary) + (needA ? 2 * LINE_BYTES : 0)).ready, token, g);
    } else {
        if (needB) LocalWait(MrFlag(g, version), token, g);
        if (needA) LocalWait(MrFlag(g, 5 + version), token, g);
    }
}

template<uint32_t Gate>
__aicore__ __attribute__((noinline)) void FuturePair(__gm__ ScanGroup& g, const Inputs& src, int head, int bank)
{
    PrepareBatch<Gate>(g, src, head, 0, 2 * BT, bank, Bytes(g.cache.prepare));
}

template<uint32_t Gate>
__aicore__ inline void MultiRoot(__gm__ ScanGroup* workers, int worker, GM_ADDR zero,
                                 const __gm__ View& view, int ticket, const Inputs& src, int head, int groups, int look,
                                 __gm__ ScanCache* entry, int rows, const __gm__ int32_t* direction = nullptr)
{
    namespace M = MultiRootLayout;
    const auto* m = direction ? direction : StripePlan(view);
    const int rank = m[M::Rank], nodes = m[M::Stripes], node = rank / 8, base = node * 8;
    const int r = rank % 8, k = worker % 8, root = m[M::Pe + k];
    // Each stripe advances as a unit. Every producer and consumer
    // uses the first head's ticket, including a partial final wave.
    const int token = ticket - k;
    auto* stripe = workers + worker - k;
    auto& g = stripe[k];
    auto& last = stripe[7];
    const int lane = GetSubBlockIdx(), off = lane * STATE_BYTES / 2;
    const int first = m[M::First + k], previous = m[M::Previous];
    const int mask = m[M::Active]; // bit i is set when leaf i sends to i+1
    const bool active = mask & (1 << k);
    const bool carry = m[M::Carry] != 0;
    const bool send = mask & (1 << r);
    if (send) MrForward(MrSlot(stripe[r], 0), g.right, root, token);
#ifdef FLA_CP_SCAN_VARIANT
    if (rows) {
        // The transpose only uses summaries, send slots and a state.
        // The terminal prefix has no predecessor in Prepare and writes
        // only to its own output rows and to the idle optional cache.
        PrepareBatch<Gate>(g, src, head, view.parts[1].start, rows, 0, Bytes(g.cache.prepare),
                           nullptr, nullptr, entry);
    }
#endif
    // Each stripe handles one head at this root. Level d has four
    // right leaves. The set-bit worker computes A and its clear-bit
    // buddy computes B, independently for every live head in this wave.
    for (int d = 0; d < 3; ++d) {
        const int step = 1 << d, dst = k | step, mid = (dst & -step) - 1;
        const int start = m[M::First + dst];
        if (!(mask & (1 << dst)) || start > mid) continue;
        // A prefix containing its sequence start can only occur
        // as a left operand. Its parent is closed as well and uses B only.
        if ((k & step) && start >= (dst & -(2 * step))) continue;
        const int rv = MrVersion(dst, start, d);
        const int lv = MrVersion(mid, start, d);
        if ASCEND_IS_AIV {
            const bool linear = (k & step) != 0;
            WaitLocalOperand(stripe[dst], rv, token, true, !linear);
            WaitLocalOperand(stripe[mid], lv, token, linear, !linear);
        }
        auto& left = MrData(stripe[mid], lv);
        auto& right = MrData(stripe[dst], rv);
        // Slots 0 and 3 are remote mailboxes. Keep level 3 in slot 4
        // so its B worker never clobbers a different head's live state.
        auto& result = MrData(stripe[dst], d == 2 ? 4 : d + 1);
        if (k & step) {
            MrLinear(right, left, result);
            if ASCEND_IS_AIV {
                if (d < 2) LocalSignal(MrFlag(g, 6 + d), token);
            }
        } else {
            MrState(g, right, left, result);
            if ASCEND_IS_AIV {
                LocalSignal(MrFlag(stripe[dst], d == 2 ? 8 : d + 1), token);
            }
        }
    }
    const int version = active ? MrVersion(k, first, 3) : 0;
    if ASCEND_IS_AIV {
        if (active && !version) MrReceive(MrSlot(g, 0), token, g);
        if (version) LocalWait(MrFlag(g, version == 3 ? 8 : version), token, g);
    }
    auto& local = MrData(g, version == 3 ? 4 : version);
    // Flatten (head, A/B) over the active stripe pairs. Each received
    // distance has its own slot. Derive the final slot on every worker,
    // never alias M_right while the B worker is still reading it.
    int resultIndex = 7;
    if (k == 7 && nodes > 1 && active) {
        // The receiving stripe's previous is this leaf's absolute first.
        if ASCEND_IS_AIV {
            CrossCoreSetFlag<2, PIPE_MTE3>(6);
            CrossCoreWaitFlag<2, PIPE_MTE2>(7);
            if (!lane || first < 0) MrSend(MrSlot(last, 3), local, m[M::After], token);
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag<2, PIPE_MTE2>(6);
            CrossCoreSetFlag<2, PIPE_MTE2>(7);
        }
    }
    if (carry) {
        if ASCEND_IS_AIV {
            if (k == 6 && base - 8 > previous) LocalWait(StateChannel(MrSlot(last, 3), sizeof(Summary)+2 * LINE_BYTES).ready, token, g);
            if (k == 7) LocalWait(StateChannel(MrSlot(last, 3), sizeof(Summary)).ready, token, g);
        }
        for (int d = 0; (1 << d) < nodes - 1; ++d) {
            const int dist = 8 << d;
            auto slot = MrSlot(stripe[d], 3);
            auto& old = MrData(stripe[resultIndex], 3);
            if (m[M::Forward + d]) {
                if (k == 6) {
                    if ASCEND_IS_AIV {
                        if (lane == 1 && base - dist > previous) MrSend(slot, old, m[M::After + d], token);
                    }
                } else if (k == 7) {
                    if ASCEND_IS_AIV {
                        CrossCoreSetFlag<2, PIPE_MTE3>(6);
                        CrossCoreWaitFlag<2, PIPE_MTE2>(7);
                        if (lane == 0) MrSend(slot, old, m[M::After + d], token);
                    }
                    if ASCEND_IS_AIC {
                        CrossCoreWaitFlag<2, PIPE_MTE2>(6);
                        CrossCoreSetFlag<2, PIPE_MTE2>(7);
                    }
                }
            }
            if (base - dist <= previous) continue;
            if (k == 7 || (k == 6 && base - 2 * dist > previous)) {
                if ASCEND_IS_AIV {
                    LocalWait(StateChannel(slot, sizeof(Summary) + (k == 6 ? 2 * LINE_BYTES : 0)).ready, token, g);
                    // The B product reads A of the PREVIOUS version only.
                    // Wait here, after sending the current B to its peer.
                    if (k == 7) {
                        if (resultIndex == 7) LocalWait(StateChannel(MrSlot(last, 3), sizeof(Summary)+2 * LINE_BYTES).ready, token, g);
                        else LocalWait(MrFlag(stripe[resultIndex], 9), token, g);
                    }
                }
                auto& in = MrData(stripe[d], 3);
                // The incoming operand is dead after this worker's sole
                // multiplication. Its credit remains held through gather.
                if (k == 6) {
                    MrLinear(old, in, in);
                    if ASCEND_IS_AIV { LocalSignal(MrFlag(stripe[d], 9), token); }
                } else {
                    MrState(g, old, in, in);
                }
            }
            resultIndex = d;
        }
        if ASCEND_IS_AIV {
            if (k == 7) LocalSignal(MrFlag(last, 3), token);
        }
    }
    if (k < 7 && active && first < 0) {
        if ASCEND_IS_AIV { LocalWait(MrFlag(last, 3), token, g); }
        MrState(g, local, MrData(stripe[resultIndex], 3), g.left);
    }
    // B is sent by lane 0 but consumed by both lanes. Join the two
    // retirement lists before returning any scatter or doubling credit.
    if ASCEND_IS_AIV {
        // Gather just B, shifted by one leaf. Slot reuse requires both
        // the remote copy acknowledgement and retirement of local readers.
        const int dst = (k + 1) % 8;
        const bool publish = k == 7 ? carry : active;
        const bool receive = m[M::Receive] != 0;
        StateChannel out(MrShift(stripe[r], lane), STATE_BYTES / 2);
        StateChannel in(MrShift(g, lane), STATE_BYTES / 2);
        if (publish) {
            auto b = k == 7 ? MrSlot(stripe[resultIndex], 3) : (first < 0 ? Bytes(g.left.b) : Bytes(local.b));
            out.Send(b + off, STATE_BYTES / 2, m[M::Pe + dst], token);
        }
        if (k != 7) LocalSignal(MrFlag(g, 4), token);
    }
    if (look && head + groups < src.heads) {
        const int bank = (head / groups) % 2 ? 0 : MainTiles(g.cache);
        FuturePair<Gate>(g, src, head + groups, bank);
    }
    if ASCEND_IS_AIC {
        if (k == 7) {
            CrossCoreWaitFlag<2, PIPE_MTE2>(6);
            CrossCoreSetFlag<2, PIPE_MTE2>(7);
        }
    }
    if ASCEND_IS_AIV {
        const int dst=(k+1)%8;
        const bool publish=k == 7?carry:active;
        const bool receive=m[M::Receive] != 0;
        StateChannel out(MrShift(stripe[r], lane), STATE_BYTES / 2);
        StateChannel in(MrShift(g, lane), STATE_BYTES / 2);
        if (k != 7) {
            LocalWait(MrFlag(last, 5), token, g);
        } else {
            for (int j = 0; j < 7; ++j) LocalWait(MrFlag(stripe[j], 4), token, g);
            CrossCoreSetFlag<2, PIPE_MTE3>(6);
            CrossCoreWaitFlag<2, PIPE_MTE2>(7);
            if (carry) {
                if (!lane || base - 8 > previous) MrWire(MrSlot(last, 3)).Release(m[M::Before], token);
                for (int d = 0; (1 << d) < nodes - 1; ++d) {
                    if (base - (8 << d) > previous) {
                        if (!lane || base - (16 << d) > previous) {
                            MrWire(MrSlot(stripe[d], 3)).Release(m[M::Before + d], token);
                        }
                    }
                }
            }
            LocalSignal(MrFlag(last, 5), token);
        }
        // Transpose the scatter credit as well. Releasing the received
        // slot would let the fastest root acknowledge all eight copies.
        if (active) MrWire(MrSlot(stripe[r], 0)).Release(root, token);
        if (receive) {
            LocalWait(in.ready, token, g);
            if (direction || view.parts[0].from >= 0) {
                CopyHalf(Bytes(g.left.b) + off, in.data);
            } else {
                // The outgoing summary has retired. No subsequent segment
                // on this rank can start a second summary in this wave.
                CopyHalf(Bytes(g.left.a) + off, in.data);
                CopyHalf(Bytes(g.left.b) + off, zero + off);
            }
            // Data is indexed by source r at the receiver. Credits must
            // instead be indexed by destination r at the sender. A root
            // has up to eight live sends with the same token per lane.
            out.Release(root, token);
        } else {
            CopyHalf(Bytes(g.left.b) + off, zero + off);
        }

    }
}

__aicore__ inline void DrainRoot(__gm__ ScanGroup* workers, int worker, int ticket, const __gm__ int32_t* m)
{
    namespace M = MultiRootLayout;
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
