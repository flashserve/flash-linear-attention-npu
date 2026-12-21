// SPDX-License-Identifier: BSD-3-Clause
#include "op_common/log/log.h"
#include "aclnn_vdn_forward.h"
#include "vdn_forward.h"

#include <cstdint>
#include <limits>
#include <string>
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {
constexpr const char *OP_NAME = "aclnnVdnForward";
constexpr uintptr_t ALIGNMENT = 32;

enum class Operand {
    DENSE,
    QKV,
    BOUNDS,
    ALPHA,
    A_LOG,
    TEXT_BETA
};

struct Argument {
    const aclTensor *&tensor;
    const char *name;
    size_t rank;
    Operand kind = Operand::DENSE;
    bool enabled = true;
};

struct Range {
    uintptr_t begin;
    uintptr_t end;
};

aclnnStatus Invalid(const char *name, const std::string &reason)
{
    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, name, reason);
    return ACLNN_ERR_PARAM_INVALID;
}

// Check the last addressed element, not just numel: projected text can be a
// strided slice of a larger tensor. Bound every product before forming it.
bool GetRange(const aclTensor *tensor, Range &range)
{
    const auto &storage = tensor->GetStorageShape();
    const auto &shape = tensor->GetViewShape();
    const auto &strides = tensor->GetViewStrides();
    const int64_t offset = tensor->GetViewOffset();
    const int64_t bytes = CalcShapeBytes(1, tensor->GetDataType());
    const auto base = reinterpret_cast<uintptr_t>(tensor->GetStorageAddr());
    if (!base || offset < 0 || bytes <= 0 || strides.size() != shape.GetDimNum()) {
        return false;
    }
    const int64_t limit = std::numeric_limits<int64_t>::max() / bytes;
    int64_t count = 1;
    for (size_t axis = 0; axis < storage.GetDimNum(); ++axis) {
        const auto size = storage.GetDim(axis);
        if (size < 1 || size > limit / count) {
            return false;
        }
        count *= size;
    }
    if (offset >= count) {
        return false;
    }
    int64_t last = offset;
    for (size_t axis = 0; axis < shape.GetDimNum(); ++axis) {
        const auto size = shape.GetDim(axis);
        const auto stride = strides[axis];
        if (size == 1) {
            continue;
        }
        if (size < 1 || stride < 1 || stride > (count - 1 - last) / (size - 1)) {
            return false;
        }
        last += (size - 1) * stride;
    }
    if (static_cast<uintptr_t>(last + 1) > (std::numeric_limits<uintptr_t>::max() - base) / bytes) {
        return false;
    }
    range = {base + offset * bytes, base + (last + 1) * bytes};
    return true;
}

aclnnStatus CheckTensor(const Argument &arg, Range &range)
{
    const auto *tensor = arg.tensor;
    const auto dtype = tensor->GetDataType();
    const bool alpha = arg.kind == Operand::ALPHA || arg.kind == Operand::A_LOG;
    const auto expected = arg.kind == Operand::BOUNDS ? DataType::DT_INT64 : DataType::DT_BF16;
    if (dtype != expected && !(alpha && dtype == DataType::DT_FLOAT)) {
        const char *allowed = alpha ? "FP32 or BF16" : (arg.kind == Operand::BOUNDS ? "INT64" : "BF16");
        return Invalid(arg.name,
                       std::string("expected ") + allowed + ", got dtype " + std::to_string(static_cast<int>(dtype)));
    }
    const auto rank = tensor->GetViewShape().GetDimNum();
    if (rank != arg.rank) {
        return Invalid(arg.name, "expected rank " + std::to_string(arg.rank) + ", got " + std::to_string(rank));
    }
    if (IsPrivateFormat(tensor->GetStorageFormat()) || IsPrivateFormat(tensor->GetViewFormat())) {
        return Invalid(arg.name, "private tensor formats are unsupported");
    }
    if (!GetRange(tensor, range)) {
        return Invalid(arg.name, "expected a nonempty view with positive active strides within its storage");
    }
    if (arg.kind != Operand::QKV && arg.kind != Operand::TEXT_BETA && !IsContiguous(tensor)) {
        return Invalid(arg.name, "expected a contiguous tensor");
    }
    if (arg.kind != Operand::TEXT_BETA && arg.kind != Operand::A_LOG && range.begin % ALIGNMENT != 0) {
        return Invalid(arg.name, "expected a 32-byte aligned data pointer");
    }
    return ACLNN_SUCCESS;
}

// Stable ABI describes storage by its flat extent. Preserve the caller's
// storage, offset and strides and expose the logical shape to host tiling.
const aclTensor *AsNd(const aclTensor *tensor, aclOpExecutor *executor)
{
    auto *view = executor->CreateView(tensor, tensor->GetViewShape(), tensor->GetStorageShape(),
                                      tensor->GetViewStrides(), tensor->GetViewOffset());
    if (view != nullptr) {
        view->SetStorageFormat(Format::FORMAT_ND);
        view->SetViewFormat(Format::FORMAT_ND);
        view->SetOriginalFormat(Format::FORMAT_ND);
        view->SetOriginalShape(tensor->GetViewShape());
    }
    return view;
}

} // namespace

extern "C" {

aclnnStatus aclnnVdnForwardGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *beta, const aclTensor *bounds,
    const aclTensor *frameMean, const aclTensor *downWeight, const aclTensor *upWeight, const aclTensor *dtBias,
    const aclTensor *aLog, const aclTensor *textKOptional, const aclTensor *textVOptional,
    const aclTensor *textBetaOptional, const aclTensor *kSpatialOptional, const aclTensor *kTemporalOptional,
    const aclTensor *vSpatialOptional, const aclTensor *vTemporalOptional, int64_t gridH, int64_t gridW,
    int64_t frameTile, const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, workspaceSize == nullptr ? "workspaceSize" : "executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    L2_DFX_PHASE_1(aclnnVdnForward,
                   DFX_IN(q, k, v, beta, bounds, frameMean, downWeight, upWeight, dtBias, aLog, textKOptional,
                          textVOptional, textBetaOptional, kSpatialOptional, kTemporalOptional, vSpatialOptional,
                          vTemporalOptional, gridH, gridW, frameTile),
                   DFX_OUT(out));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    const bool text = textKOptional != nullptr;
    const bool conv = kSpatialOptional != nullptr;
    const Argument args[] = {
        {out, "out", 4},
        {q, "q", 4, Operand::QKV},
        {k, "k", 4, Operand::QKV},
        {v, "v", 4, Operand::QKV},
        {beta, "beta", 3},
        {bounds, "bounds", 2, Operand::BOUNDS},
        {frameMean, "frame_mean", 2, Operand::ALPHA},
        {downWeight, "down_weight", 2, Operand::ALPHA},
        {upWeight, "up_weight", 2, Operand::ALPHA},
        {dtBias, "dt_bias", 1, Operand::ALPHA},
        {aLog, "a_log", 1, Operand::A_LOG},
        {textKOptional, "text_k", 3, Operand::QKV, text},
        {textVOptional, "text_v", 3, Operand::QKV, text},
        {textBetaOptional, "text_beta", 2, Operand::TEXT_BETA, text},
        {kSpatialOptional, "k_spatial", 4, Operand::DENSE, conv},
        {kTemporalOptional, "k_temporal", 2, Operand::DENSE, conv},
        {vSpatialOptional, "v_spatial", 4, Operand::DENSE, conv},
        {vTemporalOptional, "v_temporal", 2, Operand::DENSE, conv},
    };
    Range output{};
    for (const auto &arg : args) {
        if (!arg.enabled) {
            if (arg.tensor != nullptr) {
                return Invalid(arg.name,
                               "text inputs and convolution weights must each be supplied as a complete group");
            }
            continue;
        }
        if (arg.tensor == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, arg.name);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        Range range{};
        const auto ret = CheckTensor(arg, range);
        if (ret != ACLNN_SUCCESS) {
            return ret;
        }
        if (&arg == &args[0]) {
            output = range;
        } else if (range.begin < output.end && output.begin < range.end) {
            return Invalid(arg.name, "input storage range overlaps the output");
        }
        arg.tensor = AsNd(arg.tensor, uniqueExecutor.get());
        CHECK_RET(arg.tensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    const auto *result =
        l0op::VdnForward(q, k, v, beta, bounds, frameMean, downWeight, upWeight, dtBias, aLog, textKOptional,
                         textVOptional, textBetaOptional, kSpatialOptional, kTemporalOptional, vSpatialOptional,
                         vTemporalOptional, gridH, gridW, frameTile, out, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnVdnForward(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnVdnForward);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

} // extern "C"
