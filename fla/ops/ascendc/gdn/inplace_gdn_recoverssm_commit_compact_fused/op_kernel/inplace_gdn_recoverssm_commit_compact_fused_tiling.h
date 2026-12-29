// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <stdint.h>

struct GdnCommitTiling {
    uint32_t layers, blocks, heads, tokens;
    uint32_t channels, width, batch, align;
    int32_t nullId;
    uint32_t bf16, hasBoundaryLength;
    uint32_t tasks, keyHeads;
};
