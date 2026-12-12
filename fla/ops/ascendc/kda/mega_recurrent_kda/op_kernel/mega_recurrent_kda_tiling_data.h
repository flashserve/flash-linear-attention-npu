#pragma once
#include <stdint.h>

struct MegaRecurrentKdaTilingData {
    uint64_t convStride, checkpointStride, uStride, keyStride, decayStride;
    uint32_t batch, sequence, tokens, heads, capacity, prefix64, convLayout, crosses;
    float scale, lowerBound, rmsNormEps;
    uint32_t mxAlgorithm, hidden;
    // Rows a request-aligned staged frame may hold, derived on the host from the
    // reserved workspace. Zero keeps the kernel's 64-row carry layout.
    uint32_t stagedRows;
};

namespace kda {
// Requests no longer than one recurrence slice take the batched short path.
constexpr uint32_t kShortRequestRows = 16;
} // namespace kda
