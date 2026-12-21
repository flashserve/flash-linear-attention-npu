// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "aclnn/aclnn_base.h"
namespace l0op {
struct Gdn2Args {
    const aclTensor *q, *k, *v, *g, *b, *w, *initial, *alpha, *bias, *cu;
    const aclTensor *out, *final, *history, *cache;
    int64_t flags, chunk;
    float scale, lower;
};
aclnnStatus ChunkGdn2Fwd(const Gdn2Args &x, aclOpExecutor *executor);
} // namespace l0op
