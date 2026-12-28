// SPDX-License-Identifier: BSD-3-Clause
#include "plan.h"
#include <cassert>
#include <cstring>
using namespace FlashKdaCp;
using namespace FlashKdaCp::Host;

int main()
{
    Plan p{};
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
