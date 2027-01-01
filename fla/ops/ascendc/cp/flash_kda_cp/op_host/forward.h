// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include "acl/acl.h"
#include "../op_kernel/metadata.h"

namespace FlashKdaCp::Host {
struct ForwardArgs {
    const void *q, *k, *v, *g, *beta, *alpha, *local, *global;
    void *out;
    int h, hv, tokens, length, count, pre, post, mode;
    float scale, bound;
    int front, preBack, postBack;
    const void *bias, *initial;
    void *final;
    Contract::ForwardIO io{};
    int chunks = 0;
    Contract::Saves saves = Contract::Saves::None;
};
int RunForward(aclrtStream stream, const ForwardArgs &x);
} // namespace FlashKdaCp::Host
