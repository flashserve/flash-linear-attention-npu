// SPDX-License-Identifier: BSD-3-Clause
#include "plan.h"
#include <cassert>
#include <algorithm>
#include <vector>
#include <cstdio>
using namespace FlashKdaCp::Host;
int main() {
    unsigned long cases = 0;
    for (int p : {2, 4, 8, 16, 32, 64, 96, 128}) {
        std::vector<int32_t> ids(p), host(p);
        for (int i=0; i<p; i++) {
            ids[i] = i ^ 1;
            host[i] = i/16;
        }
        for (int n : {63, 64, 65, 127, 128, 129, 511, 512, 2048, 8192, 20481, 1048576, 2147483520}) for (int g : {1, 7, 16, 18, 20, 21, 22, 23, 24})
        for (int h=0; h<=129; h++) {
            const int64_t end = int64_t(n)*p;
            int64_t e[] = {0, end};
            FlashKdaCpShape shape{h,n,2,e};
            Plan first{};
            for (int r : {0,p/2,p-1}) {
                Plan q{};
                const bool ok = BuildPlan({p,r,ids.data(),host.data()},shape,q,g);
                assert(ok == (h>0 && h<=128));
                if (!ok) continue;
                assert(q.primary>0 && q.primary<=q.launch && q.launch<=g);
                assert(q.words <= MaxWords);
                if (q.route == FLASH_KDA_CP_SLICE) {
                    const int pt = q.meta[q.words-1];
                    assert(pt >= 2 && pt*h == q.launch && q.primary == q.launch);
                    assert(!q.UsesMultiRoot() && q.words == HeaderWords+2*Levels+1);
                    int last = 0;
                    for (int i=1; i<=pt; ++i) {
                        int stop = i == pt ? n : (n/128*i/pt)*128;
                        assert(stop-last >= 256 && stop-last <= 160*64);
                        last = stop;
                    }
                }
                if (h % FlashKdaCp::MultiRootLayout::Width) assert(!q.UsesMultiRoot());
                if (!r) first=q;
                assert(q.primary==first.primary && q.route==first.route && q.launch==first.launch);
                cases++;
            }
        }
    }
    printf("host checks %lu\n",cases);
}
