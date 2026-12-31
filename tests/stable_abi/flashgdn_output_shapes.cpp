// SPDX-License-Identifier: BSD-3-Clause
#include "stable/flashgdn_output_shapes.h"

#include <cassert>
#include <vector>

using fla_npu_stable::stable::flashgdn_output_shapes;

int main() {
  using Shape = std::vector<int64_t>;
  const Shape cu{0, 0, 65, 65, 66, 195, 195};
  {
    constexpr int64_t chunk = 32;
    const auto dense = flashgdn_output_shapes(
        {2, 129, 2, 128}, {2, 129, 6, 128}, {}, false, chunk);
    const int64_t dense_nt = 5;
    assert((dense.o == Shape{2, 129, 6, 128}));
    assert((dense.ht == Shape{2, 6, 128, 128}));
    assert((dense.gate == Shape{2, 129, 6}));
    assert((dense.a == Shape{2, 6, 129, chunk}));
    assert((dense.h == Shape{2, dense_nt, 6, 128, 128}));
    assert((dense.hat == Shape{2, 129, 2, 128}));
    assert((dense.rstd == Shape{2, 2, 129}));

    // The three empty segments each need a final state, but no chunk in h.
    // The other lengths are 65, 1, 129: round up *each* before summing.
    const auto packed = flashgdn_output_shapes(
        {195, 2, 128}, {195, 6, 128}, cu, true, chunk);
    const int64_t packed_nt = 9;
    assert((packed.o == Shape{195, 6, 128}));
    assert((packed.ht == Shape{6, 6, 128, 128}));
    assert((packed.gate == Shape{1, 195, 6}));
    assert((packed.a == Shape{1, 6, 195, chunk}));
    assert((packed.h == Shape{1, packed_nt, 6, 128, 128}));
    assert((packed.hat == Shape{1, 195, 2, 128}));
    assert((packed.rstd == Shape{1, 2, 195}));
  }
  const Shape single{1, 32, 1, 128};
  const auto exact = flashgdn_output_shapes(single, single, {}, false, 32);
  assert((exact.h == Shape{1, 1, 1, 128, 128}));

  const auto empty = [](const auto& shapes) {
    assert((shapes.o == Shape{0}));
    assert((shapes.ht == Shape{0, 0, 128, 128}));
    assert(shapes.gate == Shape{0});
    assert(shapes.a == Shape{0});
    assert(shapes.h == Shape{0});
    assert(shapes.hat == Shape{0});
    assert(shapes.rstd == Shape{0});
  };
  // The old missing-cu path would allocate 128 GiB of HT for this shape.
  const Shape large{16384, 128, 128};
  empty(flashgdn_output_shapes(large, large, {}, false, 32));
  for (const auto& invalid : {Shape{}, Shape{0}, Shape{1, 16384}, Shape{0, 16385},
                              Shape{0, 128, 127, 16384}, Shape{0, -1, 16384}}) {
    empty(flashgdn_output_shapes(large, large, invalid, true, 32));
  }
  empty(flashgdn_output_shapes(single, single, {}, true, 32));
  empty(flashgdn_output_shapes(single, single, {0, 32}, true, 32));
  for (const auto& invalid : {Shape{}, Shape{128, 128}, Shape{1, 2, 3, 4, 128},
                              Shape{1, 0, 1, 128}, Shape{1, 32, 1, 64},
                              Shape{1, 32, 0, 128}, Shape{1, 31, 1, 128}}) {
    empty(flashgdn_output_shapes(invalid, single, {}, false, 32));
    empty(flashgdn_output_shapes(single, invalid, {}, false, 32));
  }
  empty(flashgdn_output_shapes({1, 32, 2, 128}, {1, 32, 3, 128}, {}, false, 32));
  // Large expanded views do not imply that similarly large destinations
  // should be allocated before the backend can reject their cursor sizes.
  for (const auto& shape : {Shape{1, UINT32_MAX, 1, 128}, Shape{1, 1, 16777217, 128},
                            Shape{65536, 33, 32768, 128}}) {
    empty(flashgdn_output_shapes(shape, shape, {}, false, 32));
  }
  empty(flashgdn_output_shapes({0, 1, 128}, {0, 1, 128}, {0, 0}, true, 32));
  for (const int64_t chunk : {-1, 0, 1, 64, 96, 128}) {
    empty(flashgdn_output_shapes(single, single, {}, false, chunk));
  }
  return 0;
}
