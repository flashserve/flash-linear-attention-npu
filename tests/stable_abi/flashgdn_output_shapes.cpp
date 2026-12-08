// SPDX-License-Identifier: BSD-3-Clause
#include "stable/flashgdn_output_shapes.h"

#include <cassert>
#include <vector>

using fla_npu_stable::stable::flashgdn_output_shapes;

int main() {
  const auto dense = flashgdn_output_shapes({2, 129, 16, 128}, {}, false);
  assert((dense.o == std::vector<int64_t>{2, 129, 16, 128}));
  assert((dense.ht == std::vector<int64_t>{2, 16, 128, 128}));
  const auto packed = flashgdn_output_shapes({195, 128, 128}, {0, 65, 66, 195}, true);
  assert((packed.o == std::vector<int64_t>{195, 128, 128}));
  assert((packed.ht == std::vector<int64_t>{3, 128, 128, 128}));
  // ACLNN permits repeated boundaries; sizing must preserve its sequence count.
  const auto empty_segment = flashgdn_output_shapes({65, 8, 128}, {0, 0, 65}, true);
  assert((empty_segment.ht == std::vector<int64_t>{2, 8, 128, 128}));

  const auto empty = [](const auto& shapes) {
    assert((shapes.o == std::vector<int64_t>{0}));
    assert((shapes.ht == std::vector<int64_t>{0, 0, 128, 128}));
  };
  // The old missing-cu path would allocate 128 GiB of HT for this shape.
  empty(flashgdn_output_shapes({16384, 128, 128}, {}, false));
  empty(flashgdn_output_shapes({16384, 128, 128}, {}, true));
  empty(flashgdn_output_shapes({16384, 128, 128}, {0}, true));
  empty(flashgdn_output_shapes({16384, 128, 128}, {1, 16384}, true));
  empty(flashgdn_output_shapes({16384, 128, 128}, {0, 16385}, true));
  empty(flashgdn_output_shapes({16384, 128, 128}, {0, 128, 127, 16384}, true));
  empty(flashgdn_output_shapes({}, {}, false));
  empty(flashgdn_output_shapes({128, 128}, {}, false));
  empty(flashgdn_output_shapes({1, 2, 3, 4, 128}, {}, false));
  empty(flashgdn_output_shapes({1, 16384, 128, 128}, {0, 16384}, true));
  empty(flashgdn_output_shapes({1, 0, 128, 128}, {}, false));
  empty(flashgdn_output_shapes({1, 16384, 128, 64}, {}, false));
  return 0;
}
