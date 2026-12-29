// Copyright (c) 2026 Tianjin University, Ltd.
// Licensed under the BSD 3-Clause License.
// Host-only contract test for ChunkKdaBwdRecompute CheckSpec/Process.
// Exercises both isAscend950=true (A5 / DAV_3510) and isAscend950=false (non-A5) without a device.
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "fla/ops/ascendc/kda/chunk_kda_bwd_recompute/op_host/chunk_kda_bwd_recompute_tiling_processor.h"

namespace {
ge::graphStatus RunCase(bool isAscend950, int64_t chunkSize, const std::vector<int64_t> &aDims,
                        int64_t hk = 4, int64_t hv = 4, int64_t t = 100, int64_t b = 1)
{
    gert::StorageShape q({b, hk, t, 128}, {b, hk, t, 128});
    gert::StorageShape k({b, hk, t, 128}, {b, hk, t, 128});
    gert::StorageShape v({b, hv, t, 128}, {b, hv, t, 128});
    gert::StorageShape g({b, hv, t, 128}, {b, hv, t, 128});
    gert::StorageShape beta({b, hv, t}, {b, hv, t});
    gert::Shape aShape;
    for (const int64_t d : aDims) { aShape.AppendDim(d); }
    gert::StorageShape a;
    a.MutableStorageShape() = aShape;
    a.MutableOriginShape() = aShape;
    gert::StorageShape aLog({hv}, {hv});
    gert::StorageShape dtBias({hv, 128}, {hv, 128});

    optiling::ChunkKdaBwdRecomputeTilingContext ctx{
        "contract", &q, &k, &v, &g, &beta, &a, &aLog, &dtBias, nullptr, nullptr, nullptr, nullptr,
        ge::DT_BF16, ge::DT_BF16, chunkSize, true, true, -5.0f, 192 * 1024, 0, true, false, isAscend950};
    KDA::ChunkKdaBwdRecomputeTilingData data{};
    optiling::ChunkKdaBwdRecomputeTilingProcessor processor(ctx, data);
    const auto status = processor.Process();
    if (status == ge::GRAPH_SUCCESS) {
        assert(data.chunkSize == chunkSize);
        assert(data.Hv == hv && data.Hk == hk);
        assert(data.chunkNum == b * ((t + chunkSize - 1) / chunkSize));
    }
    return status;
}
} // namespace

int main()
{
    // A5 (isAscend950 = true): chunk32 and chunk64 legal inputs accepted.
    assert(RunCase(true, 32, {1, 4, 100, 32}) == ge::GRAPH_SUCCESS);
    assert(RunCase(true, 64, {1, 4, 100, 64}) == ge::GRAPH_SUCCESS);
    assert(RunCase(true, 32, {1, 16, 1000, 32}, 4, 16, 1000) == ge::GRAPH_SUCCESS);
    assert(RunCase(true, 32, {1, 4, 16, 32}, 4, 4, 16, 1) == ge::GRAPH_SUCCESS);

    // Non-A5 (isAscend950 = false): chunk_size=32 must be rejected even when A last dim is 32.
    assert(RunCase(false, 32, {1, 4, 100, 32}) == ge::GRAPH_FAILED);
    assert(RunCase(false, 32, {1, 4, 1000, 32}, 4, 16, 1000) == ge::GRAPH_FAILED);
    // Non-A5 chunk64 remains accepted.
    assert(RunCase(false, 64, {1, 4, 100, 64}) == ge::GRAPH_SUCCESS);

    // Unsupported chunk sizes rejected regardless of platform flag.
    for (bool a5 : {false, true}) {
        assert(RunCase(a5, 16, {1, 4, 100, 16}) == ge::GRAPH_FAILED);
        assert(RunCase(a5, 128, {1, 4, 100, 128}) == ge::GRAPH_FAILED);
    }

    // A shape contract [B, Hv, T, chunkSize]: last-dim mismatch / rank mismatch / B,Hv,T mismatch rejected.
    assert(RunCase(true, 32, {1, 4, 100, 64}) == ge::GRAPH_FAILED);
    assert(RunCase(true, 64, {1, 4, 100, 32}) == ge::GRAPH_FAILED);
    assert(RunCase(false, 64, {1, 4, 100, 128}) == ge::GRAPH_FAILED);
    assert(RunCase(true, 32, {4, 100, 32}) == ge::GRAPH_FAILED);
    assert(RunCase(true, 32, {1, 3, 100, 32}) == ge::GRAPH_FAILED);
    assert(RunCase(true, 32, {2, 4, 100, 32}) == ge::GRAPH_FAILED);

    // Hv must be positive and divisible by Hk.
    assert(RunCase(true, 32, {1, 4, 100, 32}, 3, 4, 100) == ge::GRAPH_FAILED);
    assert(RunCase(false, 64, {1, 4, 100, 64}, 3, 4, 100) == ge::GRAPH_FAILED);

    std::cout << "ChunkKdaBwdRecompute host tiling contract tests PASSED\n";
    return 0;
}
