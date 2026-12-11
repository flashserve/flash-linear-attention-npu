#include "../kda_input_types.h"
#include "../../op_kernel/kda_recoverssm_commit_compact_fused_tiling.h"
#include "acl/acl_rt.h"
#include <limits>
#include <string>
#include <initializer_list>
#include "op_common/log/log.h"
#include "aclnn_kda_recoverssm_commit_compact_fused.h"
#include "kda_recoverssm_commit_compact_fused.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace
{
constexpr const char *OP_NAME = "aclnnKdaRecoverssmCommitCompactFused";

aclnnStatus Invalid(const std::string &name, const std::string &reason)
{
    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, name.c_str(), reason);
    return ACLNN_ERR_PARAM_INVALID;
}

std::string ShapeText(std::initializer_list<int64_t> dims)
{
    std::string text = "[";
    for (int64_t dim : dims) {
        if (text.size() > 1) {
            text += ",";
        }
        text += std::to_string(dim);
    }
    return text + "]";
}

std::string ShapeText(const aclTensor *tensor)
{
    return KdaRecoverssm::ActualShape(tensor->GetViewShape());
}

aclnnStatus CheckTensor(const char *name, const aclTensor *tensor, std::initializer_list<int64_t> dims, const KdaRecoverssm::InputTypeRule &rule)
{
    const auto dtype = tensor->GetDataType();
    if (!CheckType(dtype, rule.types)) {
        return Invalid(name, std::string("Expected ") + rule.description + ", got " + op::ToString(dtype).GetString());
    }
    const auto &shape = tensor->GetViewShape();
    size_t i = 0;
    bool matches = shape.GetDimNum() == dims.size();
    for (int64_t dim : dims) {
        matches = matches && shape.GetDim(i++) == dim;
    }
    return matches ? ACLNN_SUCCESS : Invalid(name, "Expected " + ShapeText(dims) + ", got " + ShapeText(tensor));
}

bool IsStrideFormat(Format format)
{
    return format == Format::FORMAT_NCHW || format == Format::FORMAT_ND || format == Format::FORMAT_NCDHW ||
           format == Format::FORMAT_NCL;
}

// The descriptor storage shape counts elements in the backing allocation. Validate
// the entire strided view before forming its logical device address.
aclnnStatus CheckStorage(const char *name, const aclTensor *tensor, int32_t device, uint64_t bytes)
{
    if (!IsStrideFormat(tensor->GetStorageFormat()) || !IsStrideFormat(tensor->GetViewFormat())) {
        return Invalid(name, "Expected a base strided storage format.");
    }
    const auto &shape = tensor->GetViewShape();
    const auto &strides = tensor->GetViewStrides();
    const auto offset = tensor->GetViewOffset();
    if (offset < 0 || shape.GetDimNum() != strides.size()) {
        return Invalid(name, "Invalid offset or stride rank.");
    }
    bool empty = false;
    for (size_t axis = 0; axis < strides.size(); ++axis) {
        const auto extent = shape.GetDim(axis);
        if (extent < 0 || strides[axis] < 0) {
            return Invalid(name, "Negative extent or stride.");
        }
        empty = empty || extent == 0;
    }
    const auto address = reinterpret_cast<uintptr_t>(tensor->GetStorageAddr());
    if (empty && !address) {
        return ACLNN_SUCCESS;
    }
    if (!empty) {
        uint64_t last = offset;
        for (size_t axis = 0; axis < strides.size(); ++axis) {
            const auto extent = shape.GetDim(axis);
            if (extent > 1 && static_cast<uint64_t>(strides[axis]) > (UINT64_MAX - last) / (extent - 1)) {
                return Invalid(name, "Element index overflows on axis " + std::to_string(axis));
            }
            if (extent > 1) {
                last += static_cast<uint64_t>(extent - 1) * strides[axis];
            }
        }
        const auto count = tensor->GetStorageShape().GetShapeSize();
        if (!address || count <= 0 || last >= static_cast<uint64_t>(count) || last > (UINTPTR_MAX - address) / bytes) {
            return Invalid(name, "Strided view exceeds its storage.");
        }
    }
    aclrtPtrAttributes attributes{};
    const auto pointerStatus = aclrtPointerGetAttributes(tensor->GetStorageAddr(), &attributes);
    if (pointerStatus == ACL_ERROR_INVALID_PARAM) {
        return Invalid(name, "Storage has no valid runtime pointer attributes.");
    }
    if (pointerStatus != ACL_SUCCESS) {
        REPORT_INNER_ERR_MSG("EZ9999", "%s: aclrtPointerGetAttributes for %s failed with code %d.",
                             OP_NAME, name, pointerStatus);
        return ACLNN_ERR_RUNTIME_ERROR;
    }
    if (attributes.location.type != ACL_MEM_LOCATION_TYPE_DEVICE || attributes.location.id != static_cast<uint32_t>(device)) {
        return Invalid(name, "Expected device " + std::to_string(device) + " with NPU memory, got location type " +
                             std::to_string(attributes.location.type) + ", device " + std::to_string(attributes.location.id));
    }
    return ACLNN_SUCCESS;
}
} // namespace

extern "C" aclnnStatus aclnnKdaRecoverssmCommitCompactFusedGetWorkspaceSize(
    const aclTensorList *conv, const aclTensorList *state, const aclTensorList *correction,
    const aclTensorList *normalizedKey, const aclTensorList *decay, const aclTensor *stateIndices,
    const aclTensor *commitLens, const aclTensor *finalStateIndices, const aclTensor *stateCommitLensOptional,
    const aclTensor *boundaryCommitLensOptional, const aclTensor *boundaryStateIndicesOptional,
    const aclTensor *boundaryRecoveryLensOptional, bool alignMode, int64_t nullBlockId,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    using namespace KdaRecoverssm;
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    const aclTensorList *lists[] = {state, correction, conv, normalizedKey, decay};
    const char *names[] = {"state", "correction", "conv", "normalizedKey", "decay"};
    const size_t ranks[] = {4, 4, 3, 4, 4};
    OP_CHECK_NULL(state, return ACLNN_ERR_PARAM_NULLPTR);
    if (!state->Size() || state->Size() > UINT32_MAX) {
        return Invalid("state", "Expected a nonempty list with at most UINT32_MAX layers.");
    }
    const size_t layers = state->Size();
    for (size_t group = 0; group < 5; ++group) {
        if (!lists[group]) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, names[group]);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (lists[group]->Size() != layers) {
            return Invalid(names[group], "Expected " + std::to_string(layers) + " layers, got " +
                                         std::to_string(lists[group]->Size()));
        }
        if (!(*lists[group])[0]) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, names[group]);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if ((*lists[group])[0]->GetViewShape().GetDimNum() != ranks[group]) {
            return Invalid(names[group], "Expected rank " + std::to_string(ranks[group]) + " at layer 0, got shape " +
                                         ShapeText((*lists[group])[0]));
        }
    }
    const auto &ss = (*state)[0]->GetViewShape();
    const auto &cs = (*conv)[0]->GetViewShape();
    const auto &ks = (*normalizedKey)[0]->GetViewShape();
    const auto blocks = ss.GetDim(0);
    const auto heads = ss.GetDim(1);
    const auto slots = ks.GetDim(2);
    const auto records = ks.GetDim(0);
    const auto hk = ks.GetDim(1);
    OP_CHECK_NULL(stateIndices, return ACLNN_ERR_PARAM_NULLPTR);
    if (stateIndices->GetViewShape().GetDimNum() != 1) {
        return Invalid("stateIndices", "Expected INT32[B].");
    }
    const auto batch = stateIndices->GetViewShape().GetDim(0);
    if (records < batch || batch <= 0 || blocks <= 0 || heads <= 0 || hk <= 0 || heads % hk ||
        slots < 0 || slots > cs.GetDim(2) || cs.GetDim(2) <= 0 || cs.GetDim(2) > INT32_MAX ||
        cs.GetDim(1) <= 0 || cs.GetDim(1) > INT32_MAX) {
        return Invalid("dimensions", "Expected R>=B>0, positive P,HK,HV with HK dividing HV, "
            "1<=C,W<=INT32_MAX and 0<=S<=W; got state=" + ShapeText((*state)[0]) +
            ", conv=" + ShapeText((*conv)[0]) + ", normalizedKey=" + ShapeText((*normalizedKey)[0]) +
            ", stateIndices=" + ShapeText(stateIndices));
    }
    const std::initializer_list<int64_t> shapes[] = {{blocks, heads, ValueDim, KeyDim}, {records, heads, slots, ValueDim},
        {blocks, cs.GetDim(1), cs.GetDim(2)}, {records, hk, slots, KeyDim}, {records, hk, slots, KeyDim}};
    int32_t device = -1;
    const auto deviceStatus = aclrtGetDevice(&device);
    if (deviceStatus != ACL_SUCCESS) {
        REPORT_INNER_ERR_MSG("EZ9999", "%s: aclrtGetDevice failed with code %d.", OP_NAME, deviceStatus);
        return ACLNN_ERR_RUNTIME_ERROR;
    }
    for (size_t layer = 0; layer < layers; ++layer) {
        for (size_t group = 0; group < 5; ++group) {
            const auto *page = (*lists[group])[layer];
            if (!page) {
                OP_LOGE_WITH_INVALID_INPUT(OP_NAME, names[group]);
                return ACLNN_ERR_PARAM_NULLPTR;
            }
            if (page->GetDataType() != (*lists[group])[0]->GetDataType()) {
                return Invalid(names[group], "Layer " + std::to_string(layer) + ": expected " +
                    op::ToString((*lists[group])[0]->GetDataType()).GetString() + ", got " +
                    op::ToString(page->GetDataType()).GetString());
            }
            const auto status = CheckTensor(names[group], page, shapes[group], PageTypes[group]);
            if (status != ACLNN_SUCCESS) {
                return status;
            }
            const uint64_t bytes = ge::GetSizeByDataType(page->GetDataType());
            const auto storage = CheckStorage(names[group], page, device, bytes);
            if (storage != ACLNN_SUCCESS) {
                return storage;
            }
            if ((lists[group] == state || lists[group] == conv) &&
                HasWriteOverlap(page->GetViewShape(), page->GetViewStrides())) {
                return Invalid(names[group], "Overlapping writable elements at layer " + std::to_string(layer));
            }
            const auto &strides = page->GetViewStrides();
            const auto &firstStrides = (*lists[group])[0]->GetViewStrides();
            for (size_t axis = 0; axis < strides.size(); ++axis) {
                if (strides[axis] != firstStrides[axis]) {
                    return Invalid(names[group], "Layer " + std::to_string(layer) + ", axis " + std::to_string(axis) +
                        ": expected layer 0 stride " + std::to_string(firstStrides[axis]) +
                        ", got " + std::to_string(strides[axis]));
                }
            }
        }
    }
    const aclTensor *requests[] = {stateIndices, commitLens, finalStateIndices, stateCommitLensOptional,
                                   boundaryCommitLensOptional, boundaryStateIndicesOptional, boundaryRecoveryLensOptional};
    const char *requestNames[] = {"stateIndices", "commitLens", "finalStateIndices", "stateCommitLens",
                                  "boundaryCommitLens", "boundaryStateIndices", "boundaryRecoveryLens"};
    for (size_t i = 0; i < PlanVectors; ++i) {
        if (i >= 3 && !alignMode && !requests[i]) {
            requests[i] = stateIndices;
        }
        if (!requests[i]) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, requestNames[i]);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        const auto status = CheckTensor(requestNames[i], requests[i], {batch}, RequestType);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
        const auto storage = CheckStorage(requestNames[i], requests[i], device, sizeof(int32_t));
        if (storage != ACLNN_SUCCESS) {
            return storage;
        }
    }
    // The same tensor shapes can select different request decoding and tiling.
    L2_DFX_PHASE_1(aclnnKdaRecoverssmCommitCompactFused,
                   DFX_IN(conv, state, correction, normalizedKey, decay, stateIndices, commitLens, finalStateIndices,
                          requests[3], requests[4], requests[5], requests[6], alignMode, nullBlockId),
                   DFX_OUT(conv, state));
    auto owner = CREATE_EXECUTOR();
    if (!owner.get()) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    // With no verify slots every valid request is empty. CANN cannot create
    // an offset view into a zero-capacity allocation, even for zero elements.
    if (slots == 0) {
        *workspaceSize = 0;
        owner.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    const auto status = l0op::KdaRecoverssmCommitCompactFused(state, correction, conv, normalizedKey, decay,
        requests, alignMode, nullBlockId, owner.get());
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    *workspaceSize = owner->GetWorkspaceSize();
    if (*workspaceSize > WorkspaceLimit) {
        return Invalid("workspaceSize", "Executor requires more than 200 MiB.");
    }
    owner.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnKdaRecoverssmCommitCompactFused(void *workspace, uint64_t workspaceSize,
                                                            aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnKdaRecoverssmCommitCompactFused);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
