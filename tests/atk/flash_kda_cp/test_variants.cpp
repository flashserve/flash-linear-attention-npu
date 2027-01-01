// SPDX-License-Identifier: BSD-3-Clause
#define FLA_CP_MIX
#include "variant_traits.h"
#include <cassert>
#include <set>
#include <cstdio>
using namespace FlashKdaCp;

int main()
{
    std::set<uint64_t> seen;
    int rejected = 0;
    for (unsigned r = 0; r <= 10; ++r)
    for (unsigned a = 0; a <= 2; ++a)
    for (unsigned m = 0; m <= 2; ++m)
    for (unsigned g = 0; g <= 2; ++g)
    for (unsigned e = 0; e <= 3; ++e) {
        if (!LegalVariant(r,a,m,g,e)) { ++rejected; continue; }
        const auto key = GET_TPL_TILING_KEY(r,a,m,g,e);
        assert(seen.insert(key).second);
        unsigned calls = 0;
        auto check = [&](auto spec) {
            using V = decltype(spec);
            ++calls;
            assert(r == V::route && a == V::assisted && m == V::roots && g == V::ragged && e == V::extended);
        };
        assert(VisitVariant<3>(key,check) == (e == 3));
        assert(VisitVariant<2>(key,check) == (e == 2));
        assert(VisitVariant<1>(key,check) == (e == 1));
        assert(VisitVariant<0>(key,check) == !e);
        assert(calls == 1);
    }
    assert(seen.size() == 30 && rejected == 1158);
    std::puts("30 unique CANN keys, 1158 rejected, one dispatch per legal key");
}
