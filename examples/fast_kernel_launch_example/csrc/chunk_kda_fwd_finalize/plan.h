/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include "native_tiling.h"
namespace ascend_ops::NativeLaunch {
RawPlan TileKdaFwdFinalize(const Metadata &, const Metadata &, const std::vector<Attribute> &, size_t);
}
