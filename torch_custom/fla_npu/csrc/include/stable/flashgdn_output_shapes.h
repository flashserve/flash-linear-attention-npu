// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace fla_npu_stable {
namespace stable {

struct FlashGdnOutputShapes {
  std::vector<int64_t> o{0};
  std::vector<int64_t> ht{0, 0, 128, 128};
};

// This only sizes outputs. Invalid metadata gets empty destinations so ACLNN
// can report its parameter error without a potentially enormous allocation.
// The original inputs and cu values still reach ACLNN unchanged.
inline FlashGdnOutputShapes flashgdn_output_shapes(
    const std::vector<int64_t>& value_sizes,
    const std::vector<int64_t>& cu_seqlens, bool has_cu_seqlens) {
  FlashGdnOutputShapes shapes;
  const size_t expected_rank = has_cu_seqlens ? 3 : 4;
  if (value_sizes.size() != expected_rank || value_sizes.back() != 128 ||
      std::any_of(value_sizes.begin(), value_sizes.end(),
                  [](int64_t size) { return size <= 0; })) {
    return shapes;
  }
  const int64_t tokens = value_sizes[expected_rank - 3];
  if (has_cu_seqlens &&
      (cu_seqlens.size() < 2 || cu_seqlens.front() != 0 ||
       cu_seqlens.back() != tokens ||
       !std::is_sorted(cu_seqlens.begin(), cu_seqlens.end()))) {
    return shapes;
  }
  const int64_t sequences = has_cu_seqlens
      ? static_cast<int64_t>(cu_seqlens.size() - 1) : value_sizes.front();
  shapes.o = value_sizes;
  shapes.ht = {sequences, value_sizes[expected_rank - 2], 128, 128};
  return shapes;
}

}  // namespace stable
}  // namespace fla_npu_stable
