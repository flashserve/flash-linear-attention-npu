// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once

namespace l0op {
const aclTensor *Mul(const aclTensor *, const aclTensor *, aclOpExecutor *);
const aclTensor *Sub(const aclTensor *, const aclTensor *, aclOpExecutor *);
const aclTensor *BroadcastTo(const aclTensor *, const aclIntArray *, aclOpExecutor *);
const aclTensor *ReduceSumOp(const aclTensor *, const aclIntArray *, bool, aclOpExecutor *);
}

namespace {
// In head-major storage each contiguous (batch, HK) row owns a full
// sequence. Replicate rows, never tokens, for consecutive value heads.
const aclTensor *GroupHeads(const aclTensor *x, const op::Shape &output, int64_t groups,
                            int64_t rows, bool reduce, aclOpExecutor *ex)
{
    if (!x || groups == 1) return x;
    const auto &shape = reduce ? output : x->GetViewShape();
    const int64_t cols = shape.GetShapeSize() / rows;
    const auto *view = l0op::Reshape(x, MakeShape({rows, reduce ? groups : 1, cols}), ex);
    if (!view) return nullptr;
    const int64_t sizes[] = {rows, groups, cols};
    const int64_t axis[] = {1};
    const auto *dims = reduce ? ex->AllocIntArray(axis, 1) : ex->AllocIntArray(sizes, 3);
    if (!dims) return nullptr;
    const auto *value = reduce ? l0op::ReduceSumOp(view, dims, false, ex) : l0op::BroadcastTo(view, dims, ex);
    return value ? l0op::Reshape(value, output, ex) : nullptr;
}

// The L2-normalization Jacobian belongs to the shared input. Apply it
// after summing the individual value heads, while gradients are FP32.
const aclTensor *ApplyNormGradient(const aclTensor *grad, const aclTensor *hat,
                                   const aclTensor *rstd, aclOpExecutor *ex)
{
    if (!grad || !hat || !rstd) return nullptr;
    const int64_t axis = static_cast<int64_t>(hat->GetViewShape().GetDimNum()) - 1;
    const auto *axes = ex->AllocIntArray(&axis, 1);
    const auto *product = l0op::Mul(grad, hat, ex);
    const auto *dot = axes && product ? l0op::ReduceSumOp(product, axes, true, ex) : nullptr;
    if (!dot) return nullptr;
    const auto *inv = l0op::Reshape(rstd, dot->GetViewShape(), ex);
    const auto *parallel = l0op::Mul(dot, hat, ex);
    const auto *tangent = parallel ? l0op::Sub(grad, parallel, ex) : nullptr;
    return tangent && inv ? l0op::Mul(tangent, inv, ex) : nullptr;
}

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
