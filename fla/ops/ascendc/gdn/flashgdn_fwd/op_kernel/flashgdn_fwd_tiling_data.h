// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>

namespace FlashGdn {
constexpr uint64_t kAbiVersion = 15;
constexpr uint32_t kChunkSize = 32;
constexpr uint32_t kHeadDim = 128;

namespace Features {
// L2、图推导、host tiling 和设备入口共享的开关。
constexpr uint64_t kNorm = 1;
constexpr uint64_t kGate = 2;
constexpr uint64_t kSigmoid = 4;
constexpr uint64_t kAllowNeg = 8;
constexpr uint64_t kKeep = 16;
constexpr uint64_t kHistory = 32;
constexpr uint64_t kVFirst = 64;
constexpr uint64_t kBf16State = 128;
constexpr uint64_t kBias = 256;
constexpr uint64_t kNoFinal = 512;
constexpr uint64_t kAll = kNorm | kGate | kSigmoid | kAllowNeg | kKeep | kHistory | kVFirst | kBf16State |
                          kBias | kNoFinal;
} // namespace Features

namespace Stream32 {
constexpr uint32_t DEPTH = 8;
constexpr uint32_t LINE = 128;
constexpr uint32_t RECORD = 49152;
constexpr uint32_t kScoreBytes = 2 * kChunkSize * kChunkSize * sizeof(float);
constexpr uint32_t kSeedBytes = kHeadDim * kHeadDim * sizeof(uint16_t);
constexpr uint32_t kEyeBytes = kChunkSize * kChunkSize * sizeof(uint16_t);
} // namespace Stream32

// chunks: dense 每批块数，packed 各段独立向上取整后的总和。windowChunks 是
// 单次复用的容量，不是第二套分块。所有 offset 相对 GetUserWorkspace。
struct FlashGdnFwdTilingData {
    uint64_t abiVersion;
    uint64_t batch, tokens, sequenceCount, keyHeads, valueHeads;
    uint64_t isVarlen, hasInitialState, hasEmptySequences, tokenMajorMask;
    uint64_t features, chunks, windowChunks, scoreSlots;
    uint64_t streamBytes, userWorkspaceBytes;
    uint64_t normQOffset, normKOffset, gateOffset, seedKvOffset, finalKvOffset, carryOffset;
    uint32_t cubeCores, scoreCores, stateCores;
    float scale;
};
static_assert(sizeof(FlashGdnFwdTilingData) == 192, "FlashGdnFwd host/device tiling ABI mismatch");
} // namespace FlashGdn
