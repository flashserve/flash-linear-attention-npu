// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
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
