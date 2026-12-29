// SPDX-License-Identifier: BSD-3-Clause
// c++ -std=c++17 -O2 -Iop_host op_host/plan.cpp test_packed_plan.cpp -o test_packed_plan
// --baseline checks d885fbc. --require-all checks coverage of all four packed routes.
#include "plan.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <tuple>
#include <vector>

using namespace FlashKdaCp;
using namespace FlashKdaCp::Host;
namespace {
using Edges = std::vector<int64_t>;
using Save = Contract::Saves;
enum Route { Relay, Doubling, Roots, Sliced };
constexpr int CountWord = 20, FirstWord = 21, Stride = 7;
static_assert(FirstWord + 4 * Stride <= QkGroupWord);
const char *name;
int cp, zig, width, hv, budget, save, protocol, rankId, plans, negatives;
int counts[2][5][4][4]{};
bool baseline;

void Check(bool valid, const char *test, int line)
{
    if (valid) return;
    std::fprintf(stderr, "FAIL line=%d %s case=%s cp=%d zig=%d width=%d hv=%d budget=%d "
                 "save=%d protocol=%d rank=%d\n", line, test, name, cp, zig, width, hv,
                 budget, save, protocol, rankId);
    std::exit(1);
}
#define CHECK(x) Check((x), #x, __LINE__)

struct Piece {
    int lo, hi, from, to, part, chunk, first, last, shard;
    bool linked() const { return from != -1 || to != -1; }
};
struct Local {
    std::vector<int32_t> cuts{0};
    std::vector<Piece> pieces;
    ShardBinding b{};
    int linked = 0, chunks = 0, longest = 0;
    int size() const { return int(pieces.size()); }
};

// Intersect each global sequence with its touched shards once, in natural order.
// This oracle does not use the planner's rank-local binary searches.
std::vector<Local> Project(const Edges &e, const std::vector<int32_t> &pe)
{
    const int shards = cp * (1 + zig);
    auto owner = [&](int j) { return j < cp ? j : shards - 1 - j; };
    std::vector<Local> all(cp);
    for (size_t i = 1; i < e.size(); ++i) {
        const int first = int(e[i - 1] / width), last = int((e[i] - 1) / width);
        for (int j = first; j <= last; ++j) {
            const int r = owner(j), side = j >= cp;
            auto &x = all[r];
            const int64_t base = int64_t(j) * width;
            const int lo = side * width + int(std::max(base, e[i - 1]) - base);
            const int hi = side * width + int(std::min(base + width, e[i]) - base);
            auto peer = [&](int k) { return owner(k) == r ? -2 : int(pe[owner(k)]); };
            const int from = first == j ? -1 : peer(j - 1);
            const int to = last == j ? -1 : peer(j + 1);
            CHECK(lo == x.cuts.back() && hi > lo);
            x.pieces.push_back({lo, hi, from, to, from == -2 ? 2 : side, x.chunks, first, last, j});
            x.cuts.push_back(hi);
            x.linked += x.pieces.back().linked();
            x.chunks += (hi - lo + 63) / 64;
            x.longest = std::max(x.longest, hi - lo);
            if (lo == side * width) x.b.pre[side] = j - first;
            if (hi == (side + 1) * width) x.b.post[side] = last - j;
            if (zig && !side) ++x.b.front;
        }
    }
    return all;
}

void CheckTasks(const Plan &p, const Local &x)
{
    int linked = -1;
    auto tasks = SegmentOrder(p, x.cuts.data(), linked);
    CHECK(linked == x.linked && int(tasks.size()) == x.size());
    std::vector<int> position(x.size(), -1);
    for (int j = 0; j < x.size(); ++j) {
        int i = tasks[j].segment;
        CHECK(i >= 0 && i < x.size() && position[i] == -1);
        position[i] = j;
        const auto &s = x.pieces[i];
        CHECK(s.linked() == (j < linked));
        CHECK(tasks[j].firstChunk == s.chunk);
        if (s.from == -2) CHECK(i > 0 && position[i - 1] == j - 1 && j > 0);
    }
}

void CheckLinks(const Plan &p, const Local &x, const std::vector<int32_t> &pe, Route route)
{
    const int n = p.meta[CountWord];
    if (route == Relay && !n) return;
    CHECK(n == x.linked && n <= 2 * (1 + zig));
    if (route != Relay) CHECK(p.words >= HeaderWords + 2 * Levels * n);
    std::vector<int> position(x.size(), -1);
    for (int k = 0; k < n; ++k) {
        auto *d = p.meta + FirstWord + Stride * k;
        int i = d[5];
        CHECK(i >= 0 && i < x.size() && position[i] == -1);
        position[i] = k;
        const auto &s = x.pieces[i];
        CHECK(s.linked() && d[0] == s.lo && d[1] == s.hi && d[6] == s.chunk);
        CHECK(d[2] == s.from && d[3] == s.to && d[4] == s.part);
        if (s.from == -2) CHECK(i > 0 && position[i - 1] == k - 1 && k > 0);
        if (route != Doubling && route != Sliced) continue;
        const int base = s.shard < cp ? 0 : cp;
        const int begin = std::max(base, s.first), end = std::min(base + cp - 1, s.last);
        const auto *links = p.meta + HeaderWords + 2 * Levels * k;
        auto target = [&](int j) { return pe[base ? 2 * cp - 1 - j : j]; };
        for (int l = 0; l < Levels; ++l) {
            const int left = s.shard - (1 << l), right = s.shard + (1 << l);
            CHECK(links[l] == (s.shard < end && left >= begin ? target(left) : -1));
            CHECK(links[l + Levels] == (right < end ? target(right) : -1));
        }
    }
}

void Run(const char *label, int world, int w, int heads, const Edges &e)
{
    name = label;
    cp = world;
    width = w;
    hv = heads;
    std::vector<int32_t> pe(cp), hosts(cp);
    for (int i = 0; i < cp; ++i) {
        pe[i] = cp - 1 - i;
        hosts[i] = i / 16;
    }
    FlashKdaCpShape shape{hv, w * (1 + zig), int(e.size()), e.data()};
    CHECK(e.front() == 0 && e.back() == int64_t(cp) * shape.tokens);
    auto all = Project(e, pe);
    bool dynamic = false, anyLinked = false;
    for (const auto &x : all) {
        dynamic |= x.size() > 64 || (!baseline && x.size() - x.linked >= 8);
        anyLinked |= x.linked > 0;
    }
    for (int g : {20, 24}) for (save = 0; save < 5; ++save) for (protocol = 0; protocol < 4; ++protocol) {
        budget = g;
        std::tuple<int, int, int> signature;
        for (rankId = 0; rankId < cp; ++rankId) {
            const auto &x = all[rankId];
            FlashKdaCpTopology t{cp, rankId, pe.data(), hosts.data()};
            auto b = x.b;
            b.splitTurn = true;
            b.local = x.cuts.data();
            b.length = x.size() + 1;
            b.saves = Save(save);
            b.protocol = protocol;
            Plan p{};
            std::vector<int32_t> owned;
            CHECK(PlanSegments(t, shape, &b, p, g, owned));
            ++plans;
            CHECK(p.dynamic == dynamic && p.meta[0] == shape.tokens && p.meta[1] == hv);
            CHECK(p.meta[2] == x.size() && p.longest == x.longest);
            CHECK(p.primary > 0 && p.primary <= p.launch && p.launch <= g);
            CHECK(p.words >= HeaderWords && p.words <= MaxWords);
            CHECK(p.route == FLASH_KDA_CP_ZIGZAG_C1 || p.route == FLASH_KDA_CP_ZIGZAG ||
                  p.route == FLASH_KDA_CP_SLICE);
            CHECK(!p.UsesMultiRoot() || p.route == FLASH_KDA_CP_ZIGZAG);
            Route route = p.UsesMultiRoot() ? Roots : p.route == FLASH_KDA_CP_SLICE ? Sliced :
                          p.route == FLASH_KDA_CP_ZIGZAG ? Doubling : Relay;
            auto current = std::make_tuple(int(route), p.primary, p.launch);
            if (!rankId) {
                signature = current;
                if (dynamic && anyLinked) ++counts[zig][save][protocol][route];
            }
            CHECK(current == signature);
            if (!baseline && anyLinked) {
                if (protocol == FLASH_KDA_CP_RELAY) CHECK(route == Relay);
                if (protocol == FLASH_KDA_CP_DOUBLING) CHECK(route == Doubling);
                if (protocol == FLASH_KDA_CP_HIERARCHICAL) CHECK(route == Roots || route == Doubling);
            }
            if (!dynamic) continue;
            CheckTasks(p, x);
            if (!baseline) CheckLinks(p, x, pe, route);
            if (!zig && !save && !protocol) {
                Plan plain{};
                CHECK(PlanSegments(t, shape, nullptr, plain, g, owned));
                const bool fast = !baseline && (hv >= g || (!anyLinked && width <= 64)) &&
                    std::all_of(all.begin(), all.end(), [](const auto &r) { return r.size() <= 64; });
                CHECK(plain.dynamic != fast && plain.meta[2] == x.size());
                if (fast) { CHECK(owned.empty()); continue; }
                CHECK(owned == x.cuts);
                CheckTasks(plain, x);
            }
        }
    }
}

void Invalid()
{
    name = "invalid";
    cp = 2; width = 257; hv = 4; rankId = save = protocol = 0; budget = 20;
    std::vector<int32_t> pe{1, 0}, hosts{0, 1};
    FlashKdaCpTopology t{cp, 0, pe.data(), hosts.data()};
    Edges edges(70);
    std::iota(edges.begin(), edges.end(), 0);
    edges.push_back(cp * width * (1 + zig));
    FlashKdaCpShape s{hv, width * (1 + zig), int(edges.size()), edges.data()};
    auto all = Project(edges, pe);
    auto &x = all[0];
    auto b = x.b;
    b.local = x.cuts.data(); b.length = x.size() + 1; b.splitTurn = true;
    Plan p{};
    std::vector<int32_t> owned;
    auto valid = [&] { return PlanSegments(t, s, &b, p, budget, owned); };
    auto reject = [&](int32_t &field, int bad) {
        const int old = field;
        field = bad; CHECK(!valid()); field = old; ++negatives;
    };
    CHECK(valid());
    reject(pe[0], pe[1]); reject(s.heads, 0); reject(s.heads, 129);
    reject(s.tokens, INT32_MAX); reject(budget, 0); reject(b.length, b.length - 1);
    reject(x.cuts[1], 0); reject(x.cuts.back(), s.tokens - 1);
    reject(b.pre[0], 1); reject(b.post[0], b.post[0] + 1);
    if (zig) {
        reject(b.front, b.front - 1); reject(b.pre[1], b.pre[1] + 1);
        reject(s.tokens, s.tokens - 1);
    }
    edges[3] = edges[2]; CHECK(!valid()); ++negatives; edges[3] = 3;
    --edges.back(); CHECK(!valid()); ++negatives; ++edges.back();
    CHECK(valid());
}

void CheckPrivateTimeSplit()
{
    name = "private time split";
    zig = 0;
    protocol = save = 0;
    width = 2048;
    for (int world : {4,8}) for (int heads : {1,4,16}) for (int g : {20,24}) {
        cp = world;
        hv = heads;
        budget = g;
        std::vector<int32_t> pe(cp), hosts(cp, 0);
        std::iota(pe.rbegin(), pe.rend(), 0);
        for (int64_t first : {128,256,1024,2048}) {
            Edges e{0,first,cp*width/2,cp*width};
            FlashKdaCpShape shape{hv,width,int(e.size()),e.data()};
            for (rankId=0; rankId<cp; ++rankId) {
                FlashKdaCpTopology top{cp,rankId,pe.data(),hosts.data()};
                Plan actual{}, previous{};
                std::vector<int32_t> owned;
                CHECK(PlanSegments(top,shape,nullptr,actual,g,owned));
                ++plans;
                if (first < 4*64 && !baseline) {
                    CHECK(actual.dynamic);
                } else {
                    CHECK(!actual.dynamic && BuildPlan(top,shape,previous,g));
                    CHECK(actual.route==previous.route && actual.launch==previous.launch);
                    CHECK(actual.words==previous.words && std::equal(actual.meta,actual.meta+actual.words,previous.meta));
                }
            }
        }
    }
}

void Suite()
{
    const int sides = 1 + zig;
    for (int n : {63, 64, 65, 1024}) {
        const int p = n == 1024 ? 4 : 128;
        const int w = (n + zig) / sides + 131;
        Edges mixed{0}, priv{0};
        for (int j = 0; j < p * sides; ++j) {
            // Zigzag odd counts require one fewer segment on the back shard.
            const int count = (n + (zig && j < p)) / sides;
            for (int k = 1; k < count; ++k) {
                mixed.push_back(j * w + k + 130 * (k > count / 2));
                priv.push_back(j * (w - 131) + k);
            }
            priv.push_back((j + 1) * (w - 131));
        }
        mixed.push_back(p * sides * w);
        Run("mix", p, w, 4, mixed);
        Run("private", p, w - 131, 1, priv);
        Edges one(n - zig);
        std::iota(one.begin(), one.end(), 0);
        one.push_back(p * sides * 2048);
        Run("one", p, 2048, 4, one);
    }
    for (int p : {2, 4, 8, 16, 32, 64, 127, 128}) {
        const int t = 2048 * p, w = 2048 / sides;
        for (int count : {8, 17, 65}) {
            Edges longChain(count + 1);
            std::iota(longChain.begin(), longChain.end(), 0);
            for (int k = count; k >= 0; --k) longChain.push_back(t - k);
            Run("spanning", p, w, 16, longChain);
            Run("slice", p, w, 4, longChain);
            longChain.insert(longChain.begin() + count + 1, t / 2);
            Run("split", p, w, 16, longChain);
        }
        if (p >= 8) {
            const int a = 2 * w + 65, b = t / 2;
            Run("unequal", p, w, 4, {0,1,2,3,4,5,6,7,8,a,a+1,a+66,b-1,b+129,t-65,t});
            Run("replay", p, 10241, 24, {0,1,2,3,4,5,6,7,8,10241LL*p*sides});
        }
    }
    Invalid();
}
} // namespace

int main(int argc, char **argv)
{
    baseline = argc == 2 && !std::strcmp(argv[1], "--baseline");
    const bool requireAll = argc == 2 && !std::strcmp(argv[1], "--require-all");
    if (argc > 1 && !baseline && !requireAll) return 2;
    for (zig = 0; zig < 2; ++zig) Suite();
    CheckPrivateTimeSplit();
    std::puts("layout,saves,protocol,C1,DB,MR,Slice");
    for (zig = 0; zig < 2; ++zig) for (save = 0; save < 5; ++save) {
        int total[4]{};
        for (protocol = 0; protocol < 4; ++protocol) {
            auto &row = counts[zig][save][protocol];
            std::printf("%s,%d,%d,%d,%d,%d,%d\n", zig ? "Z" : "C", save,
                        protocol, row[0], row[1], row[2], row[3]);
            for (int i = 0; i < 4; ++i) total[i] += row[i];
        }
        if (requireAll) for (int n : total) CHECK(n > 0);
    }
    std::fprintf(stderr, "PASS host plans=%d invalid=%d baseline=%d\n", plans, negatives, int(baseline));
}