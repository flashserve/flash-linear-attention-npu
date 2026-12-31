// SPDX-License-Identifier: BSD-3-Clause
#include "aclnn_gdn_recoverssm_commit_compact_fused.h"
#include "graph/types.h"
#include "op_common/log/log.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "../gdn_commit_check.h"

using namespace op;

// op_build generates the inner two-stage API with the same signature.
extern "C" decltype(aclnnGdnRecoverssmCommitCompactFusedGetWorkspaceSize)
    aclnnInnerGdnRecoverssmCommitCompactFusedGetWorkspaceSize;
extern "C" decltype(aclnnGdnRecoverssmCommitCompactFused) aclnnInnerGdnRecoverssmCommitCompactFused;

namespace {
constexpr const char *OP_NAME = "GdnRecoverssmCommitCompactFused";

struct AclInputs {
    const aclTensorList *pages[5];
    const aclTensor *plans[6];
    int64_t nullId;
    bool align;

    int64_t NullId() const { return nullId; }
    bool Align() const { return align; }

    size_t Count(size_t group) const
    {
        if (group < 5) return pages[group] ? pages[group]->Size() : 0;
        return group < 11 && plans[group - 5] ? 1 : 0;
    }

    bool Get(size_t group, size_t layer, gdn::Tensor &out) const
    {
        if (layer >= Count(group)) return false;
        const aclTensor *tensor = group < 5 ? (*pages[group])[layer] : plans[group - 5];
        if (!tensor) return false;
        const auto &shape = tensor->GetViewShape();
        out.dims.resize(shape.GetDimNum());
        for (size_t i = 0; i < out.dims.size(); ++i) out.dims[i] = shape.GetDim(i);
        out.dtype = tensor->GetDataType();
        // Preserve the caller's formats before the generated API normalizes descriptors.
        out.originFormat = static_cast<ge::Format>(tensor->GetViewFormat());
        out.storageFormat = static_cast<ge::Format>(tensor->GetStorageFormat());
        return true;
    }
};

aclnnStatus Reject(const char *name, const std::string &actual, const std::string &expected, aclnnStatus code)
{
    // On a cold call the Tiling plugin and its error catalogue may not be loaded.
    // EZ1001 is registered by the ACLNN runtime itself.
    const std::string message = std::string(OP_NAME) + " parameter " + name + " has value " + actual +
                                ", expected " + expected;
    OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s", message.c_str());
    const std::vector<const char *> keys = {"message"};
    const std::vector<const char *> values = {message.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1001", keys, values);
    return code;
}
} // namespace

extern "C" aclnnStatus aclnnGdnRecoverssmCommitCompactFusedGetWorkspaceSize(
    aclTensorList *convstatesRef, aclTensorList *stateRef, const aclTensorList *correction,
    const aclTensorList *normalizedKey, const aclTensorList *decay, const aclTensor *stateIndices,
    const aclTensor *finalStateIndices, const aclTensor *stateCommitLens,
    const aclTensor *boundaryStateIndicesOptional, const aclTensor *boundaryRecoveryLensOptional,
    const aclTensor *boundaryCommitLensOptional, int64_t nullBlockId, bool alignMode, uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    if (executor) *executor = nullptr;
    if (workspaceSize) *workspaceSize = 0;
    if (!workspaceSize || !executor) {
        return Reject(!workspaceSize ? "workspaceSize" : "executor", "null", "output address", ACLNN_ERR_PARAM_NULLPTR);
    }
    // Only the generated inner API owns executor caching.
    L2_DFX_PHASE_1_WITHOUT_CACHE(
        aclnnGdnRecoverssmCommitCompactFused,
        DFX_IN(convstatesRef, stateRef, correction, normalizedKey, decay, stateIndices, finalStateIndices,
               stateCommitLens, boundaryStateIndicesOptional, boundaryRecoveryLensOptional, boundaryCommitLensOptional,
               nullBlockId, alignMode),
        DFX_OUT(convstatesRef, stateRef));
    const AclInputs inputs{
        {convstatesRef, stateRef, correction, normalizedKey, decay},
        {stateIndices, finalStateIndices, stateCommitLens, boundaryStateIndicesOptional,
         boundaryRecoveryLensOptional, boundaryCommitLensOptional},
        nullBlockId, alignMode};
    // Preserve the generated API's null-pointer status for the eight required arguments.
    for (size_t i = 0; i < 8; ++i) {
        if (i < 5 ? !inputs.pages[i] : !inputs.plans[i - 5]) {
            return Reject(gdn::INPUT_NAMES[i], "null", "required input", ACLNN_ERR_PARAM_NULLPTR);
        }
    }
    // The generated first stage borrows a pooled executor before running Tiling.
    // Reject malformed metadata with the same Tiling checks before it enters that pool.
    GdnCommitTiling tiling{};
    gdn::Error error{};
    if (!gdn::Validate(inputs, tiling, error)) {
        return Reject(error.name.c_str(), error.actual, error.expected,
                      error.dtype ? ACLNN_ERR_PARAM_INVALID : ACLNN_ERR_INNER_TILING_ERROR);
    }
    return aclnnInnerGdnRecoverssmCommitCompactFusedGetWorkspaceSize(
        convstatesRef, stateRef, correction, normalizedKey, decay, stateIndices, finalStateIndices, stateCommitLens,
        boundaryStateIndicesOptional, boundaryRecoveryLensOptional, boundaryCommitLensOptional,
        nullBlockId, alignMode, workspaceSize, executor);
}

extern "C" aclnnStatus aclnnGdnRecoverssmCommitCompactFused(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGdnRecoverssmCommitCompactFused);
    return aclnnInnerGdnRecoverssmCommitCompactFused(workspace, workspaceSize, executor, stream);
}
