#include "aclnn_chunk_gated_delta_rule_bwd_finalize.h"
#include "chunk_gated_delta_rule_bwd_finalize.h"
#include "../chunk_gated_delta_rule_bwd_finalize_validation.h"

#include <string>

#include "aclnn_kernels/contiguous.h"
#include "external/aclnn_kernels/aclnn_platform.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"

#include "../arch22/aclnn_chunk_gated_delta_rule_bwd_finalize_arch22.h"
#include "op_common/log/log.h"

using namespace op;

namespace {

constexpr const char *OP_NAME = "ChunkGatedDeltaRuleBwdFinalize";

aclnnStatus CheckA5HeadsAndMetadata(const aclTensor *q, const aclTensor *v,
                                    const aclIntArray *cuSeqlens, const aclIntArray *chunkIndices,
                                    int64_t chunkSize)
{
    const auto qShape = q->GetViewShape();
    const auto vShape = v->GetViewShape();
    if (qShape.GetDimNum() == 4 && vShape.GetDimNum() == 4) {
        const int64_t hk = qShape.GetDim(1);
        const int64_t hv = vShape.GetDim(1);
        if (hk <= 0 || hv <= 0 || hv % hk != 0 || hv / hk > GDN::FinalizeHost::kA5PublishedMaxG) {
            const std::string actual = "HK=" + std::to_string(hk) + ", HV=" + std::to_string(hv);
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "HV/HK", actual.c_str(), "integer in [1, 16] on A5");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (cuSeqlens == nullptr) {
        return ACLNN_SUCCESS;
    }
    if (qShape.GetDimNum() != 4) {
        const std::string rank = std::to_string(qShape.GetDimNum());
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "q rank", rank.c_str(), "4 in A5 varlen mode");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (qShape.GetDim(0) != 1) {
        const std::string batch = std::to_string(qShape.GetDim(0));
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "q.B", batch.c_str(), "1 in A5 varlen mode");
        return ACLNN_ERR_PARAM_INVALID;
    }
    GDN::FinalizeHost::MetadataError error;
    if (!GDN::FinalizeHost::ValidateVarlenMetadata(
            *cuSeqlens, *chunkIndices, qShape.GetDim(2), chunkSize, error)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, error.parameter.c_str(), error.actual.c_str(), error.expected.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus MakeContiguous(const aclTensor *&tensor, aclOpExecutor *executor)
{
    if (tensor == nullptr || IsContiguous(tensor)) {
        return ACLNN_SUCCESS;
    }
    tensor = l0op::Contiguous(tensor, executor);
    if (tensor == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "input",
            "actual=non-contiguous; expected a contiguous tensor");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnChunkGatedDeltaRuleBwdFinalizeGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *vNew, const aclTensor *dO, const aclTensor *du,
    const aclTensor *g, const aclTensor *beta, const aclTensor *h,
    const aclTensor *dh, const aclTensor *a,
    const aclTensor *qRstdOptional, const aclTensor *kRstdOptional,
    const aclTensor *betaRawOptional,
    const aclIntArray *cuSeqlensOptional, const aclIntArray *chunkIndicesOptional,
    double scale, int64_t chunkSize, bool useQkL2NormInKernel,
    bool useBetaSigmoidInKernel, bool useGateInKernel, bool stateVFirst,
    bool useExp2,
    const aclTensor *dqOut, const aclTensor *dkOut, const aclTensor *dvOut,
    const aclTensor *dbetaOut, const aclTensor *dgOut,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    // A2/A3 使用私有 Host 路径；A5 保留原有校验条件、连续化和 executor 流程。
    if (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2201) {
        const uint64_t outputAliasMask = GDN::FinalizeHostArch22::GetOutputAliasMask(
                {q, k, v, vNew, dO, du, g, beta, h, dh, a,
                 qRstdOptional, kRstdOptional, betaRawOptional, nullptr, nullptr},
                {dqOut, dkOut, dvOut, dbetaOut, dgOut});
        L2_DFX_PHASE_1(aclnnChunkGatedDeltaRuleBwdFinalize,
            DFX_IN(q, k, v, vNew, dO, du, g, beta, h, dh, a,
                   qRstdOptional, kRstdOptional, betaRawOptional,
                   cuSeqlensOptional, chunkIndicesOptional,
                   scale, chunkSize, useQkL2NormInKernel, useBetaSigmoidInKernel,
                   useGateInKernel, stateVFirst, useExp2, outputAliasMask),
            DFX_OUT(dqOut, dkOut, dvOut, dbetaOut, dgOut));
        return gdn_finalize_arch22::GetWorkspaceSize(
            q, k, v, vNew, dO, du, g, beta, h, dh, a,
            qRstdOptional, kRstdOptional, betaRawOptional,
            cuSeqlensOptional, chunkIndicesOptional,
            scale, chunkSize, useQkL2NormInKernel,
            useBetaSigmoidInKernel, useGateInKernel, stateVFirst, useExp2,
            dqOut, dkOut, dvOut, dbetaOut, dgOut, workspaceSize, executor, outputAliasMask);
    }
    L2_DFX_PHASE_1(aclnnChunkGatedDeltaRuleBwdFinalize,
        DFX_IN(q, k, v, vNew, dO, du, g, beta, h, dh, a,
               qRstdOptional, kRstdOptional, betaRawOptional,
               cuSeqlensOptional, chunkIndicesOptional),
        DFX_OUT(dqOut, dkOut, dvOut, dbetaOut, dgOut));

    const aclTensor *requiredInputs[] = {q, k, v, vNew, dO, du, g, beta, h, dh, a};
    const char *requiredInputNames[] = {"q", "k", "v", "vNew", "dO", "du", "g", "beta", "h", "dh", "a"};
    for (size_t index = 0; index < sizeof(requiredInputs) / sizeof(requiredInputs[0]); ++index) {
        if (requiredInputs[index] == nullptr) {
            const char *param_name = requiredInputNames[index];
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, param_name);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }
    if (dqOut == nullptr || dkOut == nullptr || dvOut == nullptr || dbetaOut == nullptr ||
        dgOut == nullptr || workspaceSize == nullptr || executor == nullptr) {
        const char *param_name = dqOut == nullptr ? "dqOut" : dkOut == nullptr ? "dkOut" :
            dvOut == nullptr ? "dvOut" : dbetaOut == nullptr ? "dbetaOut" : dgOut == nullptr ? "dgOut" :
            workspaceSize == nullptr ? "workspaceSize" : "executor";
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, param_name);
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (npuArch != NpuArch::DAV_3510) {
        const std::string actual = std::to_string(static_cast<int32_t>(npuArch));
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            OP_NAME, "npuArch", actual.c_str(), "DAV_2201 or DAV_3510");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (chunkSize != 64) {
        const std::string actual = std::to_string(chunkSize);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "chunkSize", actual.c_str(), "chunkSize must be 64");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (useGateInKernel) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "useGateInKernel", "true", "use_gate_in_kernel must be false");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if ((cuSeqlensOptional == nullptr) != (chunkIndicesOptional == nullptr)) {
        const char *actual = cuSeqlensOptional == nullptr ? "cuSeqlens absent; chunkIndices present" :
            "cuSeqlens present; chunkIndices absent";
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "cuSeqlensOptional/chunkIndicesOptional", actual, "both present or both absent");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const auto status = CheckA5HeadsAndMetadata(q, v, cuSeqlensOptional, chunkIndicesOptional, chunkSize);
    if (status != ACLNN_SUCCESS) {
        return status;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "inputs",
            "actual=insufficient device resources; expected available device memory for the given inputs");

        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto *executorPtr = uniqueExecutor.get();

    const aclTensor **contiguousInputs[] = {&q, &k, &v, &vNew, &dO, &du, &g, &beta, &h, &dh, &a,
                                            &qRstdOptional, &kRstdOptional, &betaRawOptional};
    for (auto **tensor : contiguousInputs) {
        // 连续化失败属于执行器/l0op 内部失败，透传 561103，不伪装成 161002。
        const aclnnStatus contiguousStatus = MakeContiguous(*tensor, executorPtr);
        if (contiguousStatus != ACLNN_SUCCESS) {
            return contiguousStatus;
        }
    }

    const auto result = l0op::ChunkGatedDeltaRuleBwdFinalize(
        q, k, v, vNew, dO, du, g, beta, h, dh, a,
        qRstdOptional, kRstdOptional, betaRawOptional,
        cuSeqlensOptional, chunkIndicesOptional,
        scale, chunkSize, useQkL2NormInKernel,
        useBetaSigmoidInKernel, useGateInKernel, stateVFirst, useExp2,
        dqOut, dkOut, dvOut, dbetaOut, dgOut,
        executorPtr);
    for (const aclTensor *tensor : result) {
        if (tensor == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "internal",
                "failed to create a Finalize output tensor");

            return ACLNN_ERR_INNER_NULLPTR;
        }
    }

    const aclTensor *outputs[] = {dqOut, dkOut, dvOut, dbetaOut, dgOut};
    for (size_t index = 0; index < result.size(); ++index) {
        const aclTensor *copied = l0op::ViewCopy(result[index], outputs[index], executorPtr);
        if (copied == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "output",
                "actual=output cannot be written; expected a compatible output tensor");

            return ACLNN_ERR_INNER_NULLPTR;
        }
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnChunkGatedDeltaRuleBwdFinalize(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnChunkGatedDeltaRuleBwdFinalize);
    const aclnnStatus runRet = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (runRet != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "inputs",
            "actual=insufficient device resources; expected available device memory for the given inputs");
        return runRet;
    }
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
