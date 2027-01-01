// SPDX-License-Identifier: BSD-3-Clause
#include "plan.h"
#include <cassert>
#include <numeric>
using namespace FlashKdaCp;
using namespace FlashKdaCp::Host;
int main()
{
    using S = Contract::Saves;
    for (int cp : {2,4,8,16,32,64,128}) for (int groups : {20,24})
    for (bool zig : {false,true}) for (int t : {130,2048,20738})
    for (int h : {4,16,24}) for (int protocol : {0,1,2,3})
    for (S save : {S::Intermediate,S::Recompute,S::RecomputeH,S::Full}) {
        int pe[128]{}, hosts[128]{};
        for (int i=0;i<cp;++i) {
            pe[i]=i^1;
            hosts[i]=i/16;
        }
        int64_t e[] = {0,int64_t(cp)*t};
        FlashKdaCpShape shape{h,t,2,e};
        int expected = -1;
        for (int r=0;r<cp;++r) {
            FlashKdaCpTopology top{cp,r,pe,hosts};
            int32_t offsets[] = {0,zig ? t/2 : t,t};
            ShardBinding b{offsets,zig?3:2,int(zig),{r,2*cp-1-r},{(zig?2:1)*cp-1-r,r},true,save,protocol};
            Plan plan{};
            assert(BuildZigzag(top,shape,b,plan,groups));
            int code = plan.route*2 + plan.UsesMultiRoot();
            if (!r) expected = code;
            assert(code==expected && plan.launch<=groups && plan.meta[2]==1+zig);
            if (protocol==1) assert(plan.route==FLASH_KDA_CP_ZIGZAG_C1);
            if (protocol==2) assert(plan.route==FLASH_KDA_CP_ZIGZAG && !plan.UsesMultiRoot());
            if (!protocol && cp>=16 && t==2048 && h==4) assert(plan.route==FLASH_KDA_CP_SLICE);
            if (protocol==3 && cp>=8 && h==16 && t==2048) assert(plan.UsesMultiRoot());
        }
    }
}
