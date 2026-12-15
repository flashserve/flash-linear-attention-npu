// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once

namespace {
bool IsSmallKdaShape(int64_t k, int64_t v)
{
    return (k == v && (k == 60 || k == 100)) || (k == 64 && v == 32);
}
} // namespace
