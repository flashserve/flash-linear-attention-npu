// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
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
