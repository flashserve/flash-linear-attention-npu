// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
#pragma once

#include <ATen/ATen.h>
#include <cstddef>
#include <cstdint>

namespace ascend_ops::gdn {

constexpr size_t GDN_FWD_OUTPUT_COUNT = 10;

extern "C" {
void GdnDirectClearCacheBridge();

void GdnForwardDirectBridge(
    const at::Tensor *q, const at::Tensor *k, const at::Tensor *v,
    const at::Tensor *g, const at::Tensor *beta, const at::Tensor *initial,
    bool outputFinal, int64_t chunk,
    bool hasCu, const int64_t *cuData, size_t cuSize,
    bool hasIndices, const int64_t *indexData, size_t indexSize,
    double scale, bool useExp2, bool useNorm, bool useBetaSigmoid, bool allowNeg,
    bool disableRecompute, bool returnStates, bool stateVFirst, const char *layout,
    at::Tensor *outputs, bool *defined);
}

} // namespace ascend_ops::gdn
