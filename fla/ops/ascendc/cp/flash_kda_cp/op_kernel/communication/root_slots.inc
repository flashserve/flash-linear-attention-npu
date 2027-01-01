// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3_multiroot.h. Keep declaration order.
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
