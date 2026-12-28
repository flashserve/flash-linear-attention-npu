// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>

namespace FlashGdn::Features {
// 同一份位定义用于 L2、图推导、host tiling 和设备入口。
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
} // namespace FlashGdn::Features
