// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Standalone host test. Compile with plan.cpp and the operator's op_host include path.
#include "plan.h"
#include <cassert>
#include <numeric>
#include <set>
#include <tuple>
#include <vector>

using namespace FlashKdaCp;
using namespace FlashKdaCp::Host;

namespace {
using Decision = std::tuple<int, int, int, PrepPolicy, bool, bool>;

Decision Check(int world, int heads, int tokens, bool packed, int groups, int cutRank = 0)
{
    std::vector<int32_t> pe(world), host(world);
    std::iota(pe.begin(), pe.end(), 0);
    for (int i = 0; i < world; ++i) host[i] = i / 16;
    const auto end = int64_t(world) * tokens;
    std::vector<int64_t> edges{0, end};
    if (packed) edges = {0, 1, tokens + 1, end};
    if (cutRank) edges = {0, int64_t(tokens) * cutRank, end};
    FlashKdaCpShape shape{heads, tokens, static_cast<int32_t>(edges.size()), edges.data()};
    Decision first{};
    for (int rank = 0; rank < world; ++rank) {
        FlashKdaCpTopology topology{world, rank, pe.data(), host.data()};
        Plan plan{};
        assert(BuildPlan(topology, shape, plan, groups));
        const int aux = groups - plan.primary;
        assert(aux >= 0 && aux <= 8 && plan.primary % 2 == 0);
        assert(!aux || plan.primary <= 5 * aux);
        assert((aux == 0) == (plan.split == PrepPolicy::None));
        assert(!plan.UsesMultiRoot() || (plan.route == FLASH_KDA_CP_SCAN && plan.primary % 8 == 0));
        assert(world <= 32 || plan.route == FLASH_KDA_CP_SCAN);
        const bool dual = plan.route == FLASH_KDA_CP_PAIRED || plan.route == FLASH_KDA_CP_COLUMNS;
        assert(plan.ragged == (dual && (packed || tokens % 128 != 0)));
        if (plan.route != FLASH_KDA_CP_SCAN) {
            // Session C1 reuses the two half channels as a single lane.
            const int pieces = plan.meta[2];
            assert(plan.words == HeaderWords + pieces);
            int incoming = 0, outgoing = 0;
            for (int i = 0; i < pieces; ++i) {
                const int *part = plan.meta + 3 + 5 * i;
                assert(part[4] == 0 && plan.meta[HeaderWords + i] == 0);
                assert(part[2] != pe[rank] && part[3] != pe[rank]);
                incoming += part[2] >= 0;
                outgoing += part[3] >= 0;
                if (dual && !plan.ragged) assert((part[1] - part[0]) % 128 == 0);
            }
            assert(incoming <= 1 && outgoing <= 1);
        }
        Decision d{plan.route, plan.primary, plan.localFirst, plan.split, plan.ragged, plan.UsesMultiRoot()};
        if (rank == 0) first = d;
        // One global team, one launch protocol per complete stripe.
        assert(std::get<0>(d) == std::get<0>(first));
        assert(std::get<1>(d) == std::get<1>(first));
        assert(std::get<2>(d) == std::get<2>(first));
        assert(std::get<3>(d) == std::get<3>(first));
        assert(std::get<4>(d) == std::get<4>(first));
    }
    return first;
}

void CheckStripes()
{
    namespace M = MultiRootLayout;
    bool mixed = false, sparse = false, isolated = false;
    bool incomingTree = false, outgoingTree = false;
    // Check full waves as well as short, single-wave bridges.
    for (int tokens : {64, 2048}) {
        const int heads = tokens == 64 ? 24 : 88;
        for (int n : {16, 17, 24, 31, 32, 48, 64, 65, 96, 127, 128}) {
            if (tokens == 64 && n % 32) continue;
            std::vector<int> pe(n), host(n);
            for (int i = 0; i < n; ++i) host[i] = 3 + 5 * (i / 16);
            for (int perm : {0, 1, 2}) {
                for (int i = 0; i < n; ++i) {
                    pe[i] = perm == 0 ? i : (perm == 1 ? n - 1 - i : (i + n / 2) % n);
                }
                for (int cut : {1, 2, 3, 4, 5, 7, 8, 9, n / 2, n - 2, n - 1}) {
                    for (int off : {-1, 0, 1}) {
                        const int64_t edges[] = {0, cut * tokens + off, n * tokens};
                        FlashKdaCpShape shape{heads, tokens, 3, edges};
                        int primary = 0, route = 0;
                        int protocol[2]{};
                        bool stripe = false;
                        int transmit = -1, receiveAt = -1;
                        for (int r = 0; r < n; ++r) {
                            Plan plan{};
                            assert(BuildPlan({n, r, pe.data(), host.data()}, shape, plan, 24));
                            if (!r) {
                                primary = plan.primary;
                                route = plan.route;
                            }
                            assert(primary == plan.primary && route == plan.route);
                            if (r % M::Width == 0) stripe = plan.UsesMultiRoot();
                            assert(stripe == plan.UsesMultiRoot() && plan.words <= MaxWords);
                            if (route != FLASH_KDA_CP_SCAN) continue;
                            const int* m = plan.meta + HeaderWords + 2 * Levels * plan.meta[2];
                            if (stripe) {
                                assert(plan.words == m - plan.meta + M::Words);
                                assert(m[M::Rank] == r && m[M::Stripes] == n / M::Width);
                                assert(primary % M::Width == 0);
                                const int base = r / M::Width * M::Width;
                                assert(base + M::Width <= n);
                                for (int j = 0; j < M::Width; ++j) assert(m[M::Pe + j] == pe[base + j]);
                                for (int d = 0; d < M::Levels; ++d) {
                                    const int step = M::Width << d;
                                    if (r >= step) assert(m[M::Before + d] == pe[r - step]);
                                    if (r + step < n) assert(m[M::After + d] == pe[r + step]);
                                }
                                sparse |= m[M::Active] != (1 << M::Width) - 1;
                            }
                            bool send = false, receive = false;
                            int inbound = -1, outbound = -1;
                            for (int i = 0; i < plan.meta[2]; ++i) {
                                const int* v = plan.meta + 3 + i * 5;
                                if (v[2] < 0 && v[3] < 0) {
                                    assert(v[4] != ScanPiece::Stripe);
                                    isolated |= stripe;
                                    continue;
                                }
                                const int seq = r * tokens + v[0] >= edges[1];
                                const bool mr = v[4] == ScanPiece::Stripe;
                                const int first = edges[seq] / tokens;
                                const int last = (edges[seq + 1] - 1) / tokens;
                                assert(first <= r && r <= last);
                                assert(v[2] == (r > first ? pe[r - 1] : -1));
                                assert(v[3] == (r < last ? pe[r + 1] : -1));
                                if (v[2] >= 0) inbound = i;
                                if (v[3] >= 0) outbound = i;
                                if (last >= n / M::Width * M::Width) assert(!mr);
                                if (!mr) {
                                    // DB excludes the last (receive-only) rank from the scan.
                                    const auto *links = plan.meta + HeaderWords + 2 * Levels * i;
                                    for (int d = 0; d < Levels; ++d) {
                                        const int left = r - (1 << d), right = r + (1 << d);
                                        assert(links[d] == (r < last && left >= first ? pe[left] : -1));
                                        assert(links[Levels + d] == (right < last ? pe[right] : -1));
                                    }
                                }
                                if (!protocol[seq]) protocol[seq] = mr ? 2 : 1;
                                assert(protocol[seq] == (mr ? 2 : 1));
                                assert(!mr || stripe);
                                send |= mr && v[3] >= 0;
                                receive |= mr && v[2] >= 0;
                            }
                            if (inbound >= 0 && outbound >= 0 && inbound != outbound) {
                                transmit = outbound;
                                receiveAt = inbound;
                                // The outgoing segment has no predecessor. An MR worker
                                // must participate in its stripe exactly once, at index 0.
                                if (send || receive) {
                                    assert(outbound == 0 && inbound == 1);
                                    incomingTree |= receive && !send;
                                    outgoingTree |= send && !receive;
                                }
                            }
                            if (stripe) {
                                assert(send == bool(m[M::Active] & (1 << (r % M::Width))));
                                assert(receive == bool(m[M::Receive]));
                            }
                        }
                        if (protocol[0] * protocol[1] == 2) {
                            mixed = true;
                            if (off) assert(transmit == 0 && receiveAt == 1);
                        }
                    }
                }
            }
        }
    }
    assert(mixed && sparse && isolated && incomingTree && outgoingTree);
}

void CheckPlacement()
{
    constexpr int world = 16;
    int32_t pe[world], host[world];
    bool chain = false, scan = false;
    for (int i = 0; i < world; ++i) pe[i] = i ^ 1;
    for (int placement : {1, 2, 3}) {
        for (int i = 0; i < world; ++i) host[pe[i]] = 11 + 7 * (i * placement / world);
        for (int cut : {4, 8, 12}) {
            const int64_t edges[] = {0, cut * 2048, world * 2048};
            for (int heads : {32, 64, 96, 128}) {
                FlashKdaCpShape shape{heads, 2048, 3, edges};
                Decision expected{};
                for (int rank = 0; rank < world; ++rank) {
                    FlashKdaCpTopology topology{world, rank, pe, host};
                    int hosts = 0;
                    assert(ValidTopology(topology, hosts) && hosts == placement);
                    Plan plan{};
                    assert(BuildPlan(topology, shape, plan, 24));
                    Decision d{plan.route, plan.primary, plan.localFirst, plan.split, plan.ragged, plan.UsesMultiRoot()};
                    if (!rank) expected = d;
                    assert(d == expected);
                    assert(plan.meta[5] == (!rank || rank == cut ? -1 : pe[rank - 1]));
                    assert(plan.meta[6] == (rank + 1 == world || rank + 1 == cut ? -1 : pe[rank + 1]));
                    if (placement == 3) assert(plan.route == FLASH_KDA_CP_SCAN);
                    if (placement == 2) {
                        scan |= plan.route == FLASH_KDA_CP_SCAN;
                        chain |= plan.route != FLASH_KDA_CP_SCAN && cut != world / 2;
                    }
                }
            }
        }
    }
    assert(chain && scan);
}

void CheckPrivatePieces()
{
    constexpr int world = 32;
    int32_t pe[world], host[world];
    for (int i = 0; i < world; ++i) {
        pe[i] = i ^ 1;
        host[i] = i / 16;
    }
    std::vector<int64_t> bridge{0, 14438, 14472, 14506, 14541, 32870, 32904, 32938,
                                32973, 47206, 47240, 47274, 47309, 65536};
    std::vector<int64_t> local{0, 2048, 2049, 2112, 4096, 65536};
    bool sawAux = false, sawLocal = false;
    for (const auto &edges : {bridge, local}) {
        FlashKdaCpShape shape{40, 2048, static_cast<int32_t>(edges.size()), edges.data()};
        for (int groups : {20, 24}) {
            for (int rank = 0; rank < world; ++rank) {
                FlashKdaCpTopology topology{world, rank, pe, host};
                Plan plan{};
                assert(BuildPlan(topology, shape, plan, groups));
                const int n = plan.meta[2];
                int sends = 0, receives = 0, locals = 0;
                for (int i = 0; i < n; ++i) {
                    const auto *d = plan.meta + 3 + 5 * i;
                    if (d[2] >= 0) {
                        assert(rank > 0 && d[2] == pe[rank - 1]);
                        ++receives;
                    }
                    if (d[3] >= 0) {
                        assert(rank + 1 < world && d[3] == pe[rank + 1]);
                        assert(i == 0 || i + 1 == n);
                        ++sends;
                    }
                    if (d[4] == ScanPiece::Stripe) {
                        assert(plan.UsesMultiRoot() && (d[2] >= 0 || d[3] >= 0));
                        continue;
                    }
                    if (d[4] == ScanPiece::Owner) continue;
                    assert(n > 1 && plan.route == FLASH_KDA_CP_SCAN && !plan.UsesMultiRoot());
                    assert(d[2] == -1 && d[3] == -1);
                    if (d[4] == ScanPiece::Auxiliary) {
                        assert(plan.primary < groups);
                        sawAux = true;
                    } else {
                        assert(d[4] == ScanPiece::LocalTeam);
                        ++locals;
                        sawLocal = true;
                    }
                }
                assert(sends <= 1 && receives <= 1);
                if (locals) assert(locals == n && !sends && !receives);
            }
        }
    }
    assert(sawAux && sawLocal);
}
} // namespace

void CheckCacheRequests()
{
    // Ordered according to the descriptor, irrespective of which local
    // rank is a tree root. No allocation result enters the plan.
    for (int groups : {20, 24}) {
        for (bool tree : {false, true}) {
            if (tree && groups % MultiRootLayout::Width != 0) continue;
            Plan p{};
            p.route = FLASH_KDA_CP_SCAN;
            p.primary = groups;
            p.tree = tree;
            assert(p.CacheTokens(groups) == 0);
            p.meta[2] = 1;
            auto* first = p.meta + 3;
            auto* last = first + 5;
            first[2] = 2;
            first[3] = -1;
            last[2] = -1;
            last[3] = 4;
            for (int n : {1, 8191, 8192, 8193, 10240, 10241, 10367, 10368, 16383, 16384,
                          16385, 32767, 32768, 32769, 65537, 131072}) {
                const int prefix = n < 16384 ? n - n % 128 : 16384;
                const int request = prefix > 10240 ? prefix : 0;
                first[1] = n;
                assert(p.OutgoingTokens() == 0);
                assert(p.CacheTokens(groups) == request);
                p.primary = groups - 8;
                assert(p.CacheTokens(groups) == request);
                p.primary = groups;
                p.meta[2] = 2;
                last[0] = n;
                for (int out : {1, 10240, 12288, 16384, 16385, 32768, 32769}) {
                    last[1] = n + out;
                    const int longest = request > out ? request : out;
                    assert(p.OutgoingTokens() == out);
                    assert(p.CacheTokens(groups) == (longest < 32768 ? longest : 32768));
                    p.primary = groups - 8;
                    assert(p.CacheTokens(groups) == (tree ? out : longest));
                    p.primary = groups;
                }
                p.meta[2] = 1;
            }
            // Outgoing summaries still have two tiers. A prefetched
            // incoming segment can only allocate the small tier.
            for (int n : {8192, 10239, 10240, 10241, 10367, 10368, 16383, 16384,
                          16385, 32768, 32769, 131072}) {
                first[1] = n;
                const int request = p.CacheTokens(groups);
                assert(request <= 16384);
                const int allocated = ScanTail::ExtraTiles(request, 64, 160, 128);
                assert(allocated == (n >= 10368 ? 96 : 0));
            }
            // The preceding short outgoing segment can be served from
            // the main bank. Test a larger incoming successor and a
            // private second descriptor which may not be prefetched.
            p.meta[2] = 2;
            for (int out : {1, 63, 64, 8191, 8192, 10239, 10240, 10241, 16385, 32769}) {
                first[0] = 37123;
                first[1] = 37123 + out;
                first[2] = -1;
                first[3] = 4;
                last[0] = 0;
                last[1] = 37123;
                last[2] = 2;
                last[3] = -1;
                const int clipped = out <= 32768 ? out : 32768;
                const int requested = clipped < 16384 ? 16384 : clipped;
                assert(p.CacheTokens(groups) == (tree && out > 10240 ? clipped : requested));
                p.primary = groups - 8;
                const int joined = out < 16384 ? 16384 : out;
                assert(p.CacheTokens(groups) == (tree ? out : joined));
                p.primary = groups;
                last[2] = -1;
                assert(p.CacheTokens(groups) == clipped);
            }
            p.route = FLASH_KDA_CP_COLUMNS;
            assert(p.CacheTokens(groups) == 0);
        }
    }
}

void CheckTerminalWindows()
{
    // With MR the origin rotates to position zero, the entry is next,
    // and unrelated local pieces remain after both.
    for (int main : {16, 24}) {
        Plan p{};
        p.route = FLASH_KDA_CP_SCAN;
        p.primary = main;
        p.tree = true;
        p.meta[2] = 3;
        auto* origin = p.meta + 3;
        auto* entry = origin + 5;
        auto* local = entry + 5;
        origin[2] = -1;
        origin[3] = 5;
        entry[0] = 0;
        entry[2] = 3;
        entry[3] = -1;
        local[2] = local[3] = -1;
        for (int in : {120, 10367, 10368, 16383, 16384, 32769}) {
            entry[1] = local[0] = in;
            local[1] = origin[0] = in + 128;
            const int prefetch = in < 10368 ? 0 : (in < 16384 ? in / 128 * 128 : 16384);
            for (int out : {9, 10240, 10241, 32768, 32769}) {
                origin[1] = origin[0] + out;
                const int cap = main == 24 && out > 32768 ? 32768 : out;
                const bool warm = main == 24 && out <= 10240 && prefetch;
                assert(p.CacheTokens(24) == (warm ? prefetch : cap));
            }
        }
    }
    // The two cross-rank endpoints can be separated by private pieces.
    // Reverse the local order without changing their logical neighbors.
    for (int groups : {20, 24}) {
        for (int main : {groups, groups - 4, groups - 8}) {
            for (int count : {2, 3, 4, 63, 64}) {
                for (int reverse : {0, 1}) {
                    Plan p{};
                    p.route = FLASH_KDA_CP_SCAN;
                    p.primary = main;
                    p.meta[2] = count;
                    auto* first = p.meta + 3;
                    auto* last = first + 5 * (count - 1);
                    auto* origin = reverse ? first : last;
                    auto* entry = reverse ? last : first;
                    for (int incoming : {63, 64, 65, 2048, 8192, 8193, 10240, 10241,
                                         10367, 10368, 10369, 16255, 16256, 16383, 16384, 16385, 32769}) {
                        int next = incoming;
                        for (int i = 1; i + 1 < count; ++i) {
                            auto* local = first + 5 * i;
                            local[0] = next;
                            next += 63 + i % 3;
                            local[1] = next;
                            local[2] = local[3] = -1;
                        }
                        entry[0] = 0;
                        entry[1] = incoming;
                        entry[2] = 1;
                        entry[3] = -1;
                        origin[0] = next;
                        origin[2] = -1;
                        const int pairs = incoming / 128;
                        const int ready = pairs > 128 ? 16384 : pairs > 80 ? 128 * pairs : 0;
                        for (int length : {1, 2048, 10240, 10241, 16385, 32768, 32769, 65536}) {
                            origin[1] = next + length;
                            origin[3] = 3;
                            const int limit = main == groups && length > 32768 ? 32768 : length;
                            assert(p.OutgoingTokens() == length);
                            assert(p.CacheTokens(groups) == (limit > ready ? limit : ready));
                            // A private piece cannot trigger an outbound allocation.
                            origin[3] = -1;
                            assert(p.OutgoingTokens() == 0);
                            assert(p.CacheTokens(groups) == ready);
                        }
                    }
                }
            }
        }
    }
}

int main()
{
    CheckCacheRequests();
    CheckTerminalWindows();
    CheckStripes();
    CheckPlacement();
    CheckPrivatePieces();
    {
        Host::Plan plan{};
        plan.route = FLASH_KDA_CP_SCAN;
        plan.meta[2] = 2;
        plan.primary = 24;
        // Outgoing piece first, then last. The terminal piece is private.
        for (int order : {0, 1}) {
            auto* out = plan.meta + 3 + 5 * order;
            auto* end = plan.meta + 3 + 5 * (1 - order);
            // Initialize both descriptors on each iteration. The prior
            // outgoing piece is private when traversal is reversed.
            end[0] = 0;
            end[1] = 17;
            end[2] = -1;
            end[3] = -1;
            out[2] = -1;
            out[0] = 17;
            out[3] = 1;
            for (int n : {8193, 10240, 16385, 32768, 32769, 38913, 49153}) {
                out[1] = out[0] + n;
                assert(plan.OutgoingTokens() == n);
                assert(plan.CacheTokens(24) == (n > 32768 ? 32768 : n));
                plan.primary = 16;
                assert(plan.CacheTokens(24) == n);
                plan.primary = 24;
            }
        }
    }
    const int32_t ids[] = {0, 1}, hosts[] = {0, 0};
    const int64_t edges[] = {0, 256};
    FlashKdaCpTopology topology{2, 0, ids, hosts};
    FlashKdaCpShape shape{32, 128, 2, edges};
    Plan plan{};
    for (int invalid : {-1, 0, 129}) assert(!BuildPlan(topology, shape, plan, invalid));
    for (int groups : {20, 24}) {
        std::set<int> selected;
        for (int cp : {2, 4, 8, 16, 32, 64, 128}) {
            for (int heads : {24, 32, 40, 48, 56, 64, 72, 96, 128}) {
                for (int t : {1, 63, 64, 65, 127, 128, 129, 192, 2048, 4097, 8192, 10241, 16385, 65537}) {
                    for (bool packed : {false, true}) {
                        if (packed && t == 1) continue;
                        selected.insert(std::get<1>(Check(cp, heads, t, packed, groups)));
                    }
                }
            }
        }
        // Check coverage across the suite without prescribing the route of any one shape.
        const std::set<int> expected{groups - 8, groups - 6, groups - 4, groups};
        assert(selected == expected);

        // Packed boundaries on rank edges still permit a multi-root scan.
        // Exercise both short and long chains without requiring a specific
        // decision for any individual workload.
        bool recurrence = false, multiRoot = false;
        for (int cut : {4, 5, 6, 7, 9, 10, 11, 12}) {
            for (int heads : {32, 56, 80, 88, 104, 128}) {
                for (int tokens : {1, 63, 128, 191, 255, 640, 1408, 4096, 10241}) {
                    auto d = Check(16, heads, tokens, false, groups, cut);
                    recurrence |= std::get<0>(d) != FLASH_KDA_CP_SCAN;
                    multiRoot |= std::get<5>(d);
                }
            }
        }
        assert(recurrence && multiRoot);
    }
}
