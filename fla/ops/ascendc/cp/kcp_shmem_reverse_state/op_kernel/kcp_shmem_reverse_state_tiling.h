// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include <cstdint>

constexpr uint64_t kReverseWorkerScratch = 212 * 1024;
constexpr uint64_t kReverseWorkerBytes = kReverseWorkerScratch + 128 * 128 * sizeof(float);
constexpr uint32_t kReversePartialBytes = (16 + 128) * sizeof(float);
constexpr uint64_t kReversePreciseEntryBytes = 128 * 128 * (sizeof(float) + sizeof(uint16_t));
constexpr uint64_t kReverseGradWorkerBytes = 188416 + 33024 + kReversePartialBytes + kReversePreciseEntryBytes;
constexpr uint32_t kReverseReplayRowBytes = 128 * (sizeof(float) + 4 * sizeof(uint16_t));
constexpr uint32_t kReverseReplayStateBytes = 128 * 128 * sizeof(uint16_t);

struct KcpShmemReverseStateTiling {
    uint32_t tokens;
    uint32_t heads;
    uint32_t segments;
    uint32_t ranks;
    uint32_t workers;
    uint32_t preNumRanks;
    uint32_t postNumRanks;
    uint32_t exchange;
    uint32_t epoch;
    uint32_t fullGrad;
    uint32_t recompute;
    uint32_t chunks;
    uint32_t fp32Gate;
    uint32_t fp32Beta;
    float scale;
    float lowerBound;
};
