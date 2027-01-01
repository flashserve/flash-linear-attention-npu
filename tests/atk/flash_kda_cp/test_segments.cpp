// SPDX-License-Identifier: BSD-3-Clause
#include "plan.h"
#include <cassert>
#include <numeric>
using namespace FlashKdaCp::Host;

int main()
{
    int pe[] = {1,0}, hosts[] = {0,1};
    FlashKdaCpTopology t{2,0,pe,hosts};
    Plan plan{};
    std::vector<int32_t> owned;
    for (int groups : {20,24}) for (int n : {63,64,65,127,128,129,255,256,257,512,1024,4096}) {
        std::vector<int64_t> e(n+1);
        std::iota(e.begin(),e.end(),0);
        e.back() = 2*n;
        FlashKdaCpShape s{1,n,n+1,e.data()};
        for (int r : {0,1}) {
            t.rank = r;
            owned.clear();
            assert(PlanSegments(t,s,nullptr,plan,groups,owned));
            assert(plan.dynamic); // same task representation on either side of 64
            if (plan.dynamic) {
                assert(plan.meta[2] == (r ? 1 : n));
                assert(owned.front() == 0 && owned.back() == n);
                assert(plan.words == HeaderWords && plan.launch == groups);
                int linked = 0;
                auto tasks = SegmentOrder(plan, owned.data(), linked);
                assert(linked == 1 && tasks.front().segment == (r ? 0 : n-1));
                for (auto task : tasks) assert(task.firstChunk == task.segment);
            }
        }
        e[n-1] = e[n-2];
        assert(!PlanSegments(t,s,nullptr,plan,groups,owned));
    }
    // Reject a non-monotonic, out-of-domain boundary before converting
    // the global distance to a signed shard count.
    int64_t invalid[] = {0, int64_t(INT32_MAX)+1, 2};
    FlashKdaCpShape bad{1,1,3,invalid};
    assert(!PlanSegments(t,bad,nullptr,plan,20,owned));
    // The inline folded fast path is global even if only another rank
    // has private work. State requests must keep two logical records.
    for (int groupsForTest : {20,24}) {
        std::vector<int64_t> through{0, 3*256};
        for (int i=1; i<=16; ++i) through.push_back(3*256+i*16);
        FlashKdaCpShape turn{groupsForTest,512,int(through.size()),through.data()};
        int cuts[] = {0,256,512};
        ShardBinding bind{cuts,3,1,{1,2},{1,0}};
        t.rank = 1;
        assert(PlanSegments(t,turn,&bind,plan,groupsForTest,owned));
        assert(!plan.dynamic && plan.meta[2]==1);
        bind.splitTurn = true;
        assert(PlanSegments(t,turn,&bind,plan,groupsForTest,owned));
        assert(plan.dynamic && plan.meta[2]==2);
    }
    t.rank = 1;
    std::vector<int64_t> edges(80);
    std::iota(edges.begin(), edges.end(), 0);
    edges.back() = 400;
    FlashKdaCpShape s{4,200,80,edges.data()};
    int32_t local[] = {0,100,200};
    ShardBinding b{local,3,1,{1,2},{2,1}};
    assert(PlanSegments(t,s,&b,plan,20,owned) && plan.dynamic);
    assert(plan.meta[6] == -2 && plan.meta[10] == -2);
    b.front = 2;
    assert(!PlanSegments(t,s,&b,plan,20,owned));
    b.front = 1;
    local[1] = 99;
    assert(!PlanSegments(t,s,&b,plan,20,owned));
    local[1] = 100;
    b.pre[0] = 0;
    assert(!PlanSegments(t,s,&b,plan,20,owned));
    s.tokens = INT32_MAX;
    assert(!PlanSegments(t,s,nullptr,plan,20,owned));
    s.tokens = 1;
    assert(!PlanSegments(t,s,nullptr,plan,20,owned));
}
