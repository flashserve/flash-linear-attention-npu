// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Build with op_host/plan.cpp and -Iop_host. No device runtime is needed.
#include "plan.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <map>
#include <numeric>
#include <tuple>
#include <vector>
using namespace FlashKdaCp;
using namespace FlashKdaCp::Host;

namespace {
using Edge = std::tuple<int, int, int, int>;
void Check(int p, int w, int groups, int hv, const std::vector<int64_t> &e, bool flip)
{
    const int length = 2*w;
    std::vector<int32_t> ids(p), hosts(p);
    for (int i = 0; i < p; ++i) {
        ids[i] = flip ? p-1-i : i;
        hosts[i] = i/16;
    }
    FlashKdaCpShape shape{hv, length, int(e.size()), e.data()};
    std::map<Edge, int> balance;
    bool mr = false;
    for (int r = 0; r < p; ++r) {
        FlashKdaCpTopology t{p, r, ids.data(), hosts.data()};
        ZigzagBinding b{};
        std::vector<int32_t> local{0};
        for (int side : {0, 1}) {
            const int j = side ? 2*p-1-r : r;
            const int64_t lo = int64_t(j)*w, hi = lo+w;
            for (size_t k = 1; k < e.size(); ++k) {
                const auto a = e[k-1], z = e[k];
                if (a >= hi || z <= lo) continue;
                if (a < lo) b.pre[side] = j - a/w;
                if (z > hi) b.post[side] = (z-1)/w - j;
                local.push_back(side*w + int(std::min(z,hi) - lo));
            }
            if (!side) b.front = int(local.size())-1;
        }
        b.length = int(local.size());
        b.local = local.data();
        Plan plan{};
        assert(BuildZigzag(t,shape,b,plan,groups));
        if (!r) mr = plan.UsesMultiRoot();
        assert(mr == plan.UsesMultiRoot());
        assert(plan.words <= MaxWords && (plan.route == FLASH_KDA_CP_ZIGZAG || plan.route == FLASH_KDA_CP_ZIGZAG_C1));
        int off = 0;
        for (int i = 0; i < plan.meta[2]; ++i) {
            const auto *d = plan.meta + 3 + i*5;
            assert(d[0]==off && d[1]>off && d[2]!=ids[r] && d[3]!=ids[r]);
            off = d[1];
            const int side = d[4] != 0;
            if (d[2] >= 0) --balance[{d[2],ids[r],int(d[4]==1),-1}];
            if (d[3] >= 0) ++balance[{ids[r],d[3],side,-1}];
            const auto *link = plan.meta + HeaderWords + 2*Levels*i;
            for (int a = 0; a < Levels; ++a) {
                if (link[a]>=0) --balance[{link[a],ids[r],side,a}];
                if (link[Levels+a]>=0) ++balance[{ids[r],link[Levels+a],side,a}];
            }
        }
        assert(off == length);
        if (mr) {
            const auto *layout = plan.meta + HeaderWords + 2*Levels*plan.meta[2] + 1;
            for (int side : {0,1}) {
                namespace M = MultiRootLayout;
                auto *tree = layout + side*M::Words;
                int logical = side ? p-1-r : r;
                assert(tree[M::Rank] == logical && tree[M::Pe+logical%8] == ids[r]);
                assert(tree[M::Receive] == (logical != 0));
                assert(bool(tree[M::Active] & (1 << (logical%8))) == (logical+1 < p));
            }
        }
        ++b.pre[1];
        assert(!BuildZigzag(t,shape,b,plan,groups));
        --b.pre[1];
        --local.back();
        assert(!BuildZigzag(t,shape,b,plan,groups));
        ++local.back();
        auto odd = shape;
        --odd.tokens;
        assert(!BuildZigzag(t,odd,b,plan,groups));
    }
    for (auto kv : balance) assert(kv.second == 0);
}
}
int main()
{
    for (int cp : {2,3,4,7,8,9,16,17,32,64,127,128})
    for (int w : {1,3,31,32,33,63,64,65,127,128,129,2048,8192,10240,10241,16385,32769})
    for (int groups : {20,24})
    for (bool flip : {false,true}) {
        int64_t mid = int64_t(w)*cp, n = 2*mid;
        Check(cp,w,groups,32,{0,n},flip);
        Check(cp,w,groups,24,{0,mid,n},flip);
        std::vector<int64_t> e{0,1,w,w+1,mid-1,mid+1,n-w,n-1,n};
        std::sort(e.begin(),e.end());
        e.erase(std::unique(e.begin(),e.end()),e.end());
        Check(cp,w,groups,128,e,flip);
    }
}
