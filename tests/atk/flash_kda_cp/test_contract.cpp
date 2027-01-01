// SPDX-License-Identifier: BSD-3-Clause
#include "plan.h"
#include <cassert>
#include <initializer_list>
#include <cstring>
using namespace FlashKdaCp;
using namespace FlashKdaCp::Host;

static void CheckTurn(int width, int budget)
{
    int32_t pe[] = {1,0}, hosts[] = {0,0};
    FlashKdaCpTopology t{2,1,pe,hosts};
    int64_t cu[] = {0,4LL*width};
    int32_t local[] = {0,width,2*width};
    FlashKdaCpShape shape{24,2*width,2,cu};
    ShardBinding b{local,3,1,{1,2},{2,1}};
    Plan p{};
    for (bool split : {true,false,true}) {
        b.splitTurn = split;
        assert(BuildZigzag(t,shape,b,p,budget));
        View v{};
        std::memcpy(&v,p.meta,sizeof(v));
        assert(v.segments == 1+split);
        const auto &a = v.parts[0], &z = v.parts[split];
        assert(a.start == 0 && z.stop == 2*width && a.from == 1 && z.to == 1);
        assert(z.part == Contract::FoldedPart);
        if (split) assert(a.stop == width && z.start == width &&
                          a.to == Contract::LocalTurn && z.from == Contract::LocalTurn);
    }
    shape.tokens++;
    cu[1] += 2;
    assert(!BuildZigzag(t,shape,b,p,budget));
    b = {local,2,0,{1,0},{0,0}};
    local[1] = shape.tokens;
    assert(BuildZigzag(t,shape,b,p,budget));
    assert(p.meta[2] == 1 && p.meta[3] == 0 && p.meta[4] == shape.tokens);
    assert(p.meta[5] == 1 && p.meta[6] == -1 && p.meta[7] == 0);
    ++b.pre[0];
    assert(!BuildZigzag(t,shape,b,p,budget));
}

int main()
{
    Plan p{};
    for (int g : {20,24}) for (int w : {1,31,32,63,64,65,4097}) CheckTurn(w,g);
    for (int mode = 0; mode < 1024; ++mode) {
        assert(SetOptions(p.meta, 8, mode, 0.125f, -5.0f));
        assert(!SetOptions(p.meta, 8, mode, 0.125f, -5.0f));
        View v{};
        std::memcpy(&v, p.meta, sizeof(v));
        assert(v.mode == mode && v.qkGroup == 8 && v.scale == 0.125f && v.bound == -5.0f);
        assert(bool(mode & ExtendedMask) == bool(mode & (16|32|64|128|256)));
        assert(bool(mode & StateMask) == bool(mode & (128|256)));
    }
    assert(SetOptions(p.meta, 1, 0, 0.f, 0.f));
    assert(SetOptions(p.meta, 1, 0, -0.f, 0.f));
    assert(!SetOptions(p.meta, 1, 0, -0.f, 0.f));
}
