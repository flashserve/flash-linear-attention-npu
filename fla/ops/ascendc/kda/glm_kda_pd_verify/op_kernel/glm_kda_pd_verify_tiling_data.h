#pragma once
#include <cstdint>

struct GlmKdaPdVerifyTiling {
    uint32_t batch, heads, tokens, slots;
    float lower, eps;
    uint64_t historyPageStride, historyRowStride, statePageStride, stateHeadStride;
    uint32_t windowSlots, windowStride, localCoeffSlots, groupTasks;
};
