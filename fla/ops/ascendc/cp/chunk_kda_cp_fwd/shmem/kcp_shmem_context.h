// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include <cstdint>

namespace KcpShmem {

// Device ABI for the session-owned forward window and per-batch metadata.
constexpr uint32_t kForwardWindowHeader = 5;
constexpr uint32_t kReverseContextExtra = 3;
constexpr int64_t kReverseContextVersion = 1;
constexpr uint32_t kLine = 32;
enum ExchangeMode : uint32_t {
    kExchangeNone = 0,
    kExchangeAllGather = 1,
    kExchangeScan = 2,
};
constexpr int32_t kBatchOffsets = 11;
constexpr int32_t kBatchOverhead = kBatchOffsets + 1;
constexpr uint32_t kMaxHostEpoch = 0x7fffffffU;
// This diagnostic state persists for the lifetime of the forward window.
constexpr uint32_t kShmemForwardError = 0xffffffffU;
}
