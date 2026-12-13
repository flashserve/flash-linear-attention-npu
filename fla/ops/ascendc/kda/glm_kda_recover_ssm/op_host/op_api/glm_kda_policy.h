#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>

namespace glm_kda::policy {
struct MainCase {
    int64_t tokens, hidden, heads, batch, window;
    uint32_t blocks;
    bool fpState, fpGamma;
    int64_t deferred, mapped, cacheMode, rawGate;
};

// The caller first applies every original Valid() check, including FP32 Cw,
// finite lower/eps, state/record shapes, strides and nonempty capacities.
inline int64_t SelectedBatch(const MainCase &x, bool prepared)
{
    const int64_t limit = prepared ? 5 : 50;
    if (x.batch < 1 || x.batch > limit || x.blocks != 32 || x.hidden != 4096 ||
        x.heads != 64 || x.window != 6 || x.tokens != 6 * x.batch ||
        !x.fpState || !x.fpGamma || x.deferred != 0 || x.mapped != 0 ||
        x.cacheMode != 2 || x.rawGate != 0)
        return 0;
    return x.batch;
}

// Rank-four *physical ND storage* carrying K1,N1,N0,K0, layout version 1.
// Actual allocation size, device/stream consistency and immutability remain
// caller obligations for this raw ACL API; this is descriptor validation.
inline bool PreparedWeight(int64_t k, int64_t n, size_t rank, const int64_t *dims,
                           const int64_t *strides, bool bf16, bool ndFormat,
                           uintptr_t effectiveAddress)
{
    if (k <= 0 || n <= 0 || n > std::numeric_limits<int64_t>::max() / 16 ||
        k % 16 || n % 16 || rank != 4 || !dims || !strides ||
        !bf16 || !ndFormat || !effectiveAddress || effectiveAddress % 32)
        return false;
    return dims[0] == k / 16 && dims[1] == n / 16 && dims[2] == 16 && dims[3] == 16 &&
           strides[0] == n * 16 && strides[1] == 256 && strides[2] == 16 && strides[3] == 1;
}
} // namespace glm_kda::policy
