/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 */

/*!
 * \file tiling_contract_test.cpp
 * \brief Host tiling contract checks for RecurrentKda blockDim and V-slice splitting.
 *
 * Standalone contract test (same style as tests/atk/chunk_kda_bwd_prepare/host):
 *   g++ -std=c++17 -O2 ... tiling_contract_test.cpp -o tiling_contract_test && ./tiling_contract_test
 */

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>

#include "recurrent_kda_tiling_processor.h"

namespace {

using optiling::RecurrentKdaTilingContext;
using optiling::RecurrentKdaTilingProcessor;

RecurrentKdaTilingContext MakeContext(int64_t b, int64_t t, int64_t h, int64_t hv, int64_t v, uint64_t aivNum,
                                      bool vFirst, bool isA5)
{
    RecurrentKdaTilingContext ctx{};
    ctx.queryShape = gert::Shape({1, t, h, 128});
    ctx.keyShape = gert::Shape({1, t, h, 128});
    ctx.valueShape = gert::Shape({1, t, hv, v});
    ctx.gateShape = gert::Shape({1, t, hv, 128});
    ctx.betaShape = gert::Shape({1, t, hv});
    ctx.stateShape = gert::Shape({t, hv, v, 128});
    ctx.cuSeqlensShape = gert::Shape({b + 1});
    ctx.ssmStateShape = gert::Shape({b, std::max<int64_t>(1, (t + b - 1) / b)});
    ctx.layout = optiling::RKDA_LAYOUT_BSND;
    ctx.hasCuSeqlens = 1;
    ctx.hasSsmStateIndices = 1;
    ctx.stateVFirst = vFirst ? 1U : 0U;
    ctx.aivNum = aivNum;
    ctx.ubSize = 256U * 1024U;
    ctx.isA5 = isA5 ? 1U : 0U;
    ctx.isA6 = 0U;
    return ctx;
}

void RunProcessor(const RecurrentKdaTilingContext &ctx, RecurrentKda::RecurrentKdaTilingData &tiling)
{
    RecurrentKdaTilingProcessor processor(ctx);
    assert(processor.ProcessShapes(tiling) == ge::GRAPH_SUCCESS);
    assert(processor.ProcessUb(tiling) == ge::GRAPH_SUCCESS);
}

uint64_t MaxCoreVWork(const RecurrentKda::RecurrentKdaTilingData &tiling, uint64_t aivNum)
{
    const uint64_t vChunks = (tiling.dv + tiling.vChunkWidth - 1) / tiling.vChunkWidth;
    const uint64_t totalTasks = static_cast<uint64_t>(tiling.b) * tiling.nv * vChunks;
    const uint64_t cores = std::min<uint64_t>(totalTasks, aivNum);
    const uint64_t tasksPerCore = (totalTasks + cores - 1) / cores;
    return tasksPerCore * tiling.vChunkWidth;
}

void CheckSliceCoverageAndAlignment(const RecurrentKda::RecurrentKdaTilingData &tiling)
{
    assert(tiling.vChunkWidth > 0);
    assert(tiling.vChunkWidth <= tiling.dv);
    // Every slice is a multiple of 16 elements (32-byte DMA alignment for BF16), last slice ends at dv.
    assert(tiling.vChunkWidth % 16 == 0);
    uint32_t covered = 0;
    while (covered < tiling.dv) {
        const uint32_t remain = tiling.dv - covered;
        const uint32_t cur = remain < tiling.vChunkWidth ? remain : tiling.vChunkWidth;
        assert(cur % 16 == 0);
        covered += cur;
    }
    assert(covered == tiling.dv);
}

} // namespace

int main()
{
    constexpr uint64_t kA5AivNum = 64;
    constexpr uint64_t kUbSize = 256U * 1024U;

    // 1. Reported low-parallelism case: B=1, H=12 (only 12 tasks for 64 AIVs).
    {
        auto ctx = MakeContext(1, 1, 12, 12, 128, kA5AivNum, true, true);
        ctx.ubSize = kUbSize;
        RecurrentKda::RecurrentKdaTilingData tiling{};
        RunProcessor(ctx, tiling);
        assert(tiling.vChunkWidth < 128);
        assert(tiling.vectorCoreNum > 12);
        assert(tiling.vectorCoreNum <= kA5AivNum);
        // Splitting V must strictly reduce the maximum per-core V work (32 columns per core -> 16).
        assert(MaxCoreVWork(tiling, kA5AivNum) < 128);
        CheckSliceCoverageAndAlignment(tiling);
    }

    // 2. Larger B or H already fills the machine: keep full-head tasks when V split gives no benefit.
    for (const auto &bh : {std::pair<int64_t, int64_t>{16, 12}, {64, 12}, {8, 64}, {1, 64}, {32, 12}}) {
        auto ctx = MakeContext(bh.first, 8, bh.second, bh.second, 128, kA5AivNum, true, true);
        ctx.ubSize = kUbSize;
        RecurrentKda::RecurrentKdaTilingData tiling{};
        RunProcessor(ctx, tiling);
        assert(tiling.vChunkWidth == 128);
        const uint64_t baseTasks = static_cast<uint64_t>(bh.first) * bh.second;
        assert(tiling.vectorCoreNum == std::min<uint64_t>(baseTasks, kA5AivNum));
        CheckSliceCoverageAndAlignment(tiling);
    }

    // 2b. Tail-heavy task counts (e.g. B*H = 96 on 64 cores) are load-balanced by narrower slices.
    {
        auto ctx = MakeContext(8, 8, 12, 12, 128, kA5AivNum, true, true);
        ctx.ubSize = kUbSize;
        RecurrentKda::RecurrentKdaTilingData tiling{};
        RunProcessor(ctx, tiling);
        CheckSliceCoverageAndAlignment(tiling);
        assert(MaxCoreVWork(tiling, kA5AivNum) < 2 * 128);
    }

    // 3. Small H values across B/L: split never degrades the per-core V work and fills all available cores.
    for (int64_t h : {1, 2, 4, 8, 12, 16, 24, 32}) {
        for (int64_t b : {1, 2, 3, 4, 8}) {
            for (int64_t l : {1, 4, 16}) {
                auto ctx = MakeContext(b, b * l, h, h, 128, kA5AivNum, true, true);
                ctx.ubSize = kUbSize;
                RecurrentKda::RecurrentKdaTilingData tiling{};
                RunProcessor(ctx, tiling);
                CheckSliceCoverageAndAlignment(tiling);
                // Per-core V work must be <= the baseline ceil(b*h/aiv)*128 bound (never worse).
                const uint64_t baseTasks = static_cast<uint64_t>(b) * h;
                const uint64_t baseRounds = (baseTasks + kA5AivNum - 1) / kA5AivNum;
                assert(MaxCoreVWork(tiling, kA5AivNum) <= baseRounds * 128);
                if (baseTasks < kA5AivNum) {
                    // When there are idle cores, splitting must reduce per-core V work below 128 columns.
                    assert(MaxCoreVWork(tiling, kA5AivNum) < 128);
                } else if (baseTasks % kA5AivNum == 0) {
                    assert(tiling.vChunkWidth == 128);
                }
            }
        }
    }

    // 4. K-first on A5 and non-A5 platforms keep original (request, head) task granularity.
    {
        auto kFirst = MakeContext(1, 8, 12, 12, 128, kA5AivNum, false, true);
        kFirst.ubSize = kUbSize;
        RecurrentKda::RecurrentKdaTilingData tiling{};
        RunProcessor(kFirst, tiling);
        assert(tiling.vChunkWidth == 128);
        assert(tiling.vectorCoreNum == 12);
        CheckSliceCoverageAndAlignment(tiling);

        auto nonA5 = MakeContext(1, 8, 12, 12, 128, 20, true, false);
        nonA5.ubSize = kUbSize;
        nonA5.isA6 = 0;
        RunProcessor(nonA5, tiling);
        assert(tiling.vChunkWidth == 128);
        // Legacy/A6 blockDim formula unchanged.
        const uint64_t tasksPerCore = (12 + 20 - 1) / 20;
        assert(tiling.vectorCoreNum == (12 + tasksPerCore - 1) / tasksPerCore);
        CheckSliceCoverageAndAlignment(tiling);
    }

    // 5. V=256 also supports fine-grained slicing when there are too few (request, head) tasks.
    {
        auto ctx = MakeContext(1, 8, 4, 4, 256, kA5AivNum, true, true);
        ctx.ubSize = kUbSize;
        RecurrentKda::RecurrentKdaTilingData tiling{};
        RunProcessor(ctx, tiling);
        assert(tiling.vChunkWidth < 256);
        assert(tiling.vChunkWidth % 16 == 0);
        assert(tiling.vectorCoreNum <= kA5AivNum);
        CheckSliceCoverageAndAlignment(tiling);
    }

    // 6. Different AIV counts (e.g. 32 or 48 AIV SoCs) never over-subscribe blockDim.
    for (uint64_t aiv : {16ULL, 32ULL, 48ULL}) {
        auto ctx = MakeContext(1, 1, 12, 12, 128, aiv, true, true);
        ctx.ubSize = kUbSize;
        RecurrentKda::RecurrentKdaTilingData tiling{};
        RunProcessor(ctx, tiling);
        assert(tiling.vectorCoreNum <= aiv);
        assert(tiling.vectorCoreNum >= 12);
        CheckSliceCoverageAndAlignment(tiling);
    }

    std::cout << "RecurrentKda tiling contract tests passed." << std::endl;
    return 0;
}
