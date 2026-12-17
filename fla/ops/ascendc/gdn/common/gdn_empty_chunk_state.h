/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#pragma once

#include "aclnn_kernels/contiguous.h"
#include "level0/fill.h"
#include "opdev/framework_op.h"
#include "opdev/tensor_view_utils.h"

namespace GDN {
// A contiguous batch slice can have a larger backing allocation. Copy only
// the logical state, preserving the offset into that allocation on both ends.
inline const aclTensor *ChunkStateView(const aclTensor *tensor, aclOpExecutor *executor)
{
    if (tensor->GetStorageShape() == tensor->GetViewShape()) {
        return tensor;
    }
    auto *view = executor->CreateView(tensor, tensor->GetViewShape(), tensor->GetViewOffset());
    if (view != nullptr) {
        view->SetStorageShape(tensor->GetViewShape());
        view->SetOriginalShape(tensor->GetViewShape());
    }
    return view;
}

// For T=0 the forward state and its adjoint both follow the identity map.
// Both callers have validated the rank-4 destination and optional source.
inline bool CopyEmptyChunkState(const aclTensor *src, const aclTensor *dst, aclOpExecutor *executor)
{
    const auto &shape = dst->GetViewShape();
    if (src == nullptr) {
        const int64_t sizes[] = {shape.GetDim(0), shape.GetDim(1), shape.GetDim(2), shape.GetDim(3)};
        const auto *dims = executor->AllocIntArray(sizes, 4);
        const auto *zero = executor->AllocScalar(0.0f);
        const auto *dimTensor = dims ? executor->ConvertToTensor(dims, op::DataType::DT_INT32) : nullptr;
        const auto *value = zero ? executor->ConvertToTensor(zero, dst->GetDataType()) : nullptr;
        if (dimTensor && value) {
            src = l0op::Fill(dimTensor, value, dims, executor);
        }
    } else if (!op::IsContiguous(src)) {
        src = l0op::Contiguous(src, executor);
    } else {
        // Snapshot before writing: the caller can supply partially overlapping
        // slices. Keep the executor plan independent of the actual addresses.
        src = ChunkStateView(src, executor);
        auto *snapshot = executor->AllocTensor(shape, dst->GetDataType(), op::Format::FORMAT_ND);
        if (!src || !snapshot || op::CopyNpuToNpu(src, snapshot, executor) != ACLNN_SUCCESS) {
            return false;
        }
        src = snapshot;
    }
    if (op::IsContiguous(dst)) {
        dst = ChunkStateView(dst, executor);
    }
    return src && dst && l0op::ViewCopy(src, dst, executor) != nullptr;
}
} // namespace GDN
