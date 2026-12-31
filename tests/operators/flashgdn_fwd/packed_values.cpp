// SPDX-License-Identifier: BSD-3-Clause
#include "flash_gdn_fwd_plan.h"
#include <cassert>
#include <string>

int main()
{
    using namespace optiling::flashgdn_detail;
    FlashGdnFwdTilingData t{};
    const int64_t counts[] = {0, 2, 0, 1};
    const int64_t cu[] = {0, 0, 33, 33, 34};
    int64_t indices[] = {1, 0, 1, 1, 3, 0, 0, 0, 2, 2};
    std::string reason;
    assert(BuildPlan(t, 1, 34, 4, 1, 2, true, false, 1, 20, 40, 0, counts, 4, 3, 31, 32,
                     FlashGdn::Features::kHistory));
    assert(CheckPackedValues(t, cu, indices, counts, reason));
    for (auto &index : indices) {
        ++index;
        assert(!CheckPackedValues(t, cu, indices, counts, reason) && !reason.empty());
        --index;
    }
    const int64_t wrongCounts[] = {0, 1, 0, 2}; // Same total, different per-sequence lengths.
    assert(!CheckPackedValues(t, cu, indices, wrongCounts, reason));
    const int64_t decreasing[] = {0, 0, 33, 30, 34};
    assert(!CheckPackedValues(t, decreasing, indices, counts, reason));
    assert(!CheckPackedValues(t, nullptr, indices, counts, reason));
    assert(!CheckPackedValues(t, cu, nullptr, counts, reason));
    t.features = 0;
    const int64_t pairsOnly[] = {1, 0, 1, 1, 3, 0};
    assert(CheckPackedValues(t, cu, pairsOnly, counts, reason));
}
