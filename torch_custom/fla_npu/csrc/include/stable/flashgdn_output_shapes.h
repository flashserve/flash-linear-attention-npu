// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fla_npu_stable {
namespace stable {

struct FlashGdnOutputShapes {
  std::vector<int64_t> o{0};
  std::vector<int64_t> ht{0, 0, 128, 128};
  std::vector<int64_t> gate{0};
  std::vector<int64_t> a{0};
  std::vector<int64_t> h{0};
  std::vector<int64_t> hat{0};
  std::vector<int64_t> rstd{0};
};

// This only sizes outputs. Invalid metadata gets empty destinations so ACLNN
// can report its parameter error without a potentially enormous allocation.
// The original inputs and cu values still reach ACLNN unchanged.
inline FlashGdnOutputShapes flashgdn_output_shapes(
    const std::vector<int64_t>& query_sizes,
    const std::vector<int64_t>& value_sizes,
    const std::vector<int64_t>& cu_seqlens, bool has_cu_seqlens,
    int64_t chunk_size) {
  FlashGdnOutputShapes shapes;
  const std::size_t rank = has_cu_seqlens ? 3 : 4;
  if (query_sizes.size() != rank || value_sizes.size() != rank ||
      query_sizes.back() != 128 || value_sizes.back() != 128 ||
      chunk_size != 32 ||
      !std::equal(query_sizes.begin(), query_sizes.end() - 2, value_sizes.begin()) ||
      std::any_of(value_sizes.begin(), value_sizes.end(),
                  [](int64_t size) { return size <= 0; })) {
    return shapes;
  }
  const int64_t batch = has_cu_seqlens ? 1 : value_sizes.front();
  const int64_t tokens = value_sizes[rank - 3];
  const int64_t hk = query_sizes[rank - 2];
  const int64_t hv = value_sizes[rank - 2];
  // Never allocate for geometry that cannot be represented by the device
  // cursors. Leave parameter diagnostics to ACLNN with the original inputs.
  if (hk <= 0 || hv % hk != 0 || tokens > UINT32_MAX - 31 ||
      hv - 1 > UINT32_MAX / (128 * sizeof(uint16_t))) {
    return shapes;
  }
  if (has_cu_seqlens &&
      (cu_seqlens.size() < 2 || cu_seqlens.front() != 0 ||
       cu_seqlens.back() != tokens ||
       !std::is_sorted(cu_seqlens.begin(), cu_seqlens.end()))) {
    return shapes;
  }
  // Packed segments restart chunk numbering. Empty segments keep an HT row
  // but contribute no snapshots, and dense NT is per batch, not B * NT.
  const auto chunks = [chunk_size](int64_t length) {
    return length / chunk_size + (length % chunk_size != 0);
  };
  int64_t sequences = batch;
  int64_t nt = chunks(tokens);
  if (has_cu_seqlens) {
    sequences = static_cast<int64_t>(cu_seqlens.size() - 1);
    nt = 0;
    for (std::size_t i = 1; i < cu_seqlens.size(); ++i) {
      nt += chunks(cu_seqlens[i] - cu_seqlens[i - 1]);
    }
  }
  if (sequences > UINT32_MAX / hv || nt > UINT32_MAX / hv / batch) {
    return shapes;
  }
  shapes.o = value_sizes;
  shapes.ht = {sequences, hv, 128, 128};
  shapes.gate = {batch, tokens, hv};
  shapes.a = {batch, hv, tokens, chunk_size};
  shapes.h = {batch, nt, hv, 128, 128};
  shapes.hat = {batch, tokens, hk, 128};
  shapes.rstd = {batch, hk, tokens};
  return shapes;
}

}  // namespace stable
}  // namespace fla_npu_stable
