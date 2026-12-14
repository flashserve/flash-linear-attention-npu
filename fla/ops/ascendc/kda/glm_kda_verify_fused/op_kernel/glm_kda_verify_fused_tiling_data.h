#pragma once
#include <stdint.h>
struct GlmKdaVerifyFusedTiling {
    uint32_t batch, heads, tokens, slots, capacity;
    float lower, eps;
    uint32_t windowSlots, windowStride, localCoeffSlots, groupTasks;
};
