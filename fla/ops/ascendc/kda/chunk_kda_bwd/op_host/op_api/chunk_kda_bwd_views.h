// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once

namespace {
bool IsSmallKdaShape(int64_t k, int64_t v)
{
    return (k == v && (k == 60 || k == 100)) || (k == 64 && v == 32);
}


const aclTensor *SwapStateAxes(const aclTensor *x, aclOpExecutor *ex)
{
    if (!x) return nullptr;
    const auto rank = x->GetViewShape().GetDimNum();
    std::vector<int64_t> perm;
    for (size_t i = 0; i < rank; ++i) perm.push_back(i);
    std::swap(perm[rank - 2], perm[rank - 1]);
    const auto *axes = ex->AllocIntArray(perm.data(), perm.size());
    const auto *result = axes ? l0op::Transpose(x, axes, ex) : nullptr;
    return result ? l0op::Contiguous(result, ex) : nullptr;
}
} // namespace
