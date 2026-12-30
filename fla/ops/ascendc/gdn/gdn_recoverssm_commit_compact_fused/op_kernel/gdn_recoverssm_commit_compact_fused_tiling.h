// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <stdint.h>

struct GdnCommitTiling {
    uint32_t layers, blocks, heads, tokens;
    uint32_t channels, width, batch, align;
    int32_t nullId;
    uint32_t bf16, hasBoundaryLength;
    uint32_t tasks, keyHeads;
    // Keep the following TensorList descriptors aligned for 64-bit GM loads.
    uint32_t reserved;
};
static_assert(sizeof(GdnCommitTiling) % sizeof(uint64_t) == 0, "TensorList alignment");
