/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "aclnn_merge_fwd_bwd_kernel.h"
#include "merge_fwd_bwd_kernel.h"

#include <cstddef>
#include <initializer_list>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "op_common/log/log.h"
#include <string>
#include "graph/utils/type_utils.h"

static constexpr const char *OP_NAME = "aclnnMergeFwdBwdKernel";

using namespace op;

namespace {

constexpr int64_t kK = 128;
constexpr int64_t kV = 128;
constexpr int64_t kVK = kV + kK;
constexpr int64_t kSMax = 1024;
constexpr int64_t kHvMax = 256;

bool MatchesShape(const Shape &shape, std::initializer_list<int64_t> expect)
{
    if (shape.GetDimNum() != expect.size()) {
        return false;
    }
    size_t axis = 0;
    for (const int64_t dim : expect) {
        if (shape.GetDim(axis) != dim) {
            return false;
        }
        ++axis;
    }
    return true;
}

aclnnStatus CheckPublicFormat(const aclTensor *tensor, const char *name)
{
    const auto storageFormat = tensor->GetStorageFormat();
    const auto viewFormat = tensor->GetViewFormat();
    // ND/NCHW/NCL/NHWC name the same packed layout. NZ and other private formats do not.
    if (!(!IsPrivateFormat(storageFormat) && !IsPrivateFormat(viewFormat))) {
        const std::string actual = std::string("storage=") +
            ge::TypeUtils::FormatToSerialString(storageFormat) + ",view=" +
            ge::TypeUtils::FormatToSerialString(viewFormat);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, name, actual,
            "storage and view format must be public (ND/NCHW/NCL/NHWC), private formats such as NZ are not supported");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckMergeFwdBwdKernelParams(
    const aclTensor *h, const aclTensor *agHm, int64_t preOrPostNumRanks, int64_t rank, bool forward)
{
    const aclnnStatus hFormat = CheckPublicFormat(h, "h");
    if (hFormat != ACLNN_SUCCESS) {
        return hFormat;
    }
    const aclnnStatus agFormat = CheckPublicFormat(agHm, "agHm");
    if (agFormat != ACLNN_SUCCESS) {
        return agFormat;
    }
    // h is inplace. A contiguous copy would be written and then dropped.
    if (!(IsContiguous(h))) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "h", "not contiguous", "h is written in place and must be contiguous");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const DataType dtype = agHm->GetDataType();
    if (!(dtype == DataType::DT_FLOAT || dtype == DataType::DT_BF16)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(OP_NAME, "agHm",
            ge::TypeUtils::DataTypeToSerialString(dtype), "agHm dtype must be FP32 or BF16");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(h->GetDataType() == dtype)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(OP_NAME, "h",
            ge::TypeUtils::DataTypeToSerialString(h->GetDataType()), "h dtype must match agHm");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const Shape agView = agHm->GetViewShape();
    if (!(agView.GetDimNum() == 4)) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(OP_NAME, "agHm", std::to_string(agView.GetDimNum()), "agHm must be rank-4 [S,HV,128,256]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t s = agView.GetDim(0);
    const int64_t hv = agView.GetDim(1);
    const int64_t k = agView.GetDim(2);
    const int64_t vk = agView.GetDim(3);
    if (!(s >= 1 && s <= kSMax && hv >= 1 && hv <= kHvMax)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "S,HV",
            "S=" + std::to_string(s) + ",HV=" + std::to_string(hv),
            "S must be in [1,1024] and HV must be in [1,256]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(k == kK && vk == kVK)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "K,VK",
            "K=" + std::to_string(k) + ",VK=" + std::to_string(vk),
            "K must be 128 and VK must be 256");
        return ACLNN_ERR_PARAM_INVALID;
    }
    // Tiling reads logical dimensions; storage only needs enough contiguous capacity.
    const auto &hViewShape = h->GetViewShape();
    const auto &hStorageShape = h->GetStorageShape();
    const auto shapeText = [](const op::Shape &shape) {
        if (shape.GetDimNum() != 3) {
            return "rank=" + std::to_string(shape.GetDimNum());
        }
        return "[" + std::to_string(shape.GetDim(0)) + "," + std::to_string(shape.GetDim(1)) +
            "," + std::to_string(shape.GetDim(2)) + "]";
    };
    if (!MatchesShape(hViewShape, {hv, kK, kV})) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(OP_NAME, "h",
            "view=" + shapeText(hViewShape), "h view shape must be [HV,128,128]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t hElements = hv * kK * kV;
    if (hStorageShape.GetShapeSize() < hElements) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(OP_NAME, "h",
            "storage elements=" + std::to_string(hStorageShape.GetShapeSize()),
            "h contiguous storage must contain at least " + std::to_string(hElements) + " elements");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (!(preOrPostNumRanks >= 1 && preOrPostNumRanks <= s)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "preOrPostNumRanks,S",
            std::to_string(preOrPostNumRanks) + "," + std::to_string(s),
            "preOrPostNumRanks must be in [1, S]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(rank >= 0 && rank < s)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "rank,S",
            std::to_string(rank) + "," + std::to_string(s),
            "rank must be in [0, S)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool unitWorld = (s == 1 && preOrPostNumRanks == 1 && rank == 0);
    if (!unitWorld) {
        if (forward) {
            if (!(rank >= preOrPostNumRanks)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "rank,N",
            std::to_string(rank) + "," + std::to_string(preOrPostNumRanks),
            "forward merge requires rank >= N");
        return ACLNN_ERR_PARAM_INVALID;
    }
        } else {
            if (!(rank + preOrPostNumRanks < s)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "rank,N,S",
            std::to_string(rank) + "," + std::to_string(preOrPostNumRanks) + "," + std::to_string(s),
            "backward merge requires rank + N < S");
        return ACLNN_ERR_PARAM_INVALID;
    }
        }
    }
    return ACLNN_SUCCESS;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnMergeFwdBwdKernelGetWorkspaceSize(
    const aclTensor *h, const aclTensor *agHm, int64_t preOrPostNumRanks, int64_t rank, bool forward,
    bool stateVFirst, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnMergeFwdBwdKernel, DFX_IN(h, agHm, preOrPostNumRanks, rank, forward, stateVFirst), DFX_OUT(h));
    if (agHm == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "agHm");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (h == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "h");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (workspaceSize == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const aclnnStatus paramStatus = CheckMergeFwdBwdKernelParams(h, agHm, preOrPostNumRanks, rank, forward);
    if (paramStatus != ACLNN_SUCCESS) {
        return paramStatus;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "executor",
            "executor is nullptr");
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto executorPtr = uniqueExecutor.get();

    // ag_hm is read-only, so a contiguous copy is safe. h is not copied.
    const aclTensor *agContig = l0op::Contiguous(agHm, executorPtr);
    if (!(agContig != nullptr)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "agHm",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    h->SetOriginalShape(h->GetViewShape());
    agContig->SetOriginalShape(agContig->GetViewShape());

    auto outputs = l0op::MergeFwdBwdKernel(
        h, agContig, preOrPostNumRanks, rank, forward, stateVFirst, executorPtr);
    if (!(outputs[0] != nullptr)) {
        // 根因已在 l0op 内上报，外层只透传
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMergeFwdBwdKernel(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMergeFwdBwdKernel);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
