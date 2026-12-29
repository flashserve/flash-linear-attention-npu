#include "op_common/log/log.h"
#include "aclnn_chunk_kda_bwd_recompute.h"
#include "chunk_kda_bwd_recompute.h"
#include <cstring>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "opdev/op_log.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {

static constexpr const char *OP_NAME = "aclnnChunkKdaBwdRecompute";

struct ChunkKdaBwdRecomputeParams {
    const aclTensor *q = nullptr;
    const aclTensor *k = nullptr;
    const aclTensor *v = nullptr;
    const aclTensor *g = nullptr;
    const aclTensor *beta = nullptr;
    const aclTensor *a = nullptr;
    const aclTensor *aLogOptional = nullptr;
    const aclTensor *dtBiasOptional = nullptr;
    const aclIntArray *cuSeqlensOptional = nullptr;
    const aclIntArray *chunkIndicesOptional = nullptr;
    int64_t chunkSize = 64;
    bool useExp2 = true;
    double lowerBound = -5.0;
    const char *inputLayout = "BNSD";
    const aclTensor *wOut = nullptr;
    const aclTensor *uOut = nullptr;
    const aclTensor *qgOut = nullptr;
    const aclTensor *kgOut = nullptr;
    const aclTensor *gkOutOptional = nullptr;
};

static aclnnStatus DataContiguous(const aclTensor *&tensor, aclOpExecutor *executor)
{
    if (tensor == nullptr) {
        return ACLNN_SUCCESS;
    }
    tensor = l0op::Contiguous(tensor, executor);
    if (!(tensor != nullptr)) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus ParamsDataContiguous(ChunkKdaBwdRecomputeParams &params, aclOpExecutor *executor)
{
    if (!(DataContiguous(params.q, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "q",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.k, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "k",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.v, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "v",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.g, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "g",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.beta, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "beta",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.a, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "a",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.aLogOptional, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "aLogOptional",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.dtBiasOptional, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "dtBiasOptional",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.wOut, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "wOut",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.uOut, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "uOut",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.qgOut, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "qgOut",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.kgOut, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "kgOut",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.gkOutOptional, executor) == ACLNN_SUCCESS)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "gkOutOptional",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

// Pre-validate chunkSize / A shape / head ratio at L2 so contract violations return ACLNN_ERR_PARAM_INVALID
// (161002) with a structured reason, matching docs/api.md. Tiling CheckSpec remains as defense in depth.
static aclnnStatus CheckChunkSpec(const ChunkKdaBwdRecomputeParams &params)
{
    const bool isAscend950 = (op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510);
    if (params.chunkSize != 64 && !(isAscend950 && params.chunkSize == 32)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            OP_NAME, "chunkSize", std::to_string(params.chunkSize),
            "chunkSize must be 64 (or 32 on Ascend950)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto qShape = params.q->GetViewShape();
    const auto vShape = params.v->GetViewShape();
    const auto aShape = params.a->GetViewShape();
    if (qShape.GetDimNum() != 4 || vShape.GetDimNum() != 4 || aShape.GetDimNum() != 4) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "q/v/A", "q, v and A must be rank-4 BNSD");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t hv = vShape.GetDim(1);
    const int64_t hk = qShape.GetDim(1);
    if (hv <= 0 || hk <= 0 || hv % hk != 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            OP_NAME, "Hv/Hk", std::to_string(hv) + "/" + std::to_string(hk),
            "Hv must be positive and divisible by Hk");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (aShape.GetDim(0) != qShape.GetDim(0) || aShape.GetDim(1) != hv ||
        aShape.GetDim(2) != qShape.GetDim(2) || aShape.GetDim(3) != params.chunkSize) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "A",
            "shape must be [B,Hv,T,chunkSize]=" + std::to_string(qShape.GetDim(0)) + "," +
                std::to_string(hv) + "," + std::to_string(qShape.GetDim(2)) + "," +
                std::to_string(params.chunkSize) + "; A shape mismatch");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnChunkKdaBwdRecomputeGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *beta,
    const aclTensor *a, const aclTensor *aLogOptional, const aclTensor *dtBiasOptional,
    const aclIntArray *cuSeqlensOptional, const aclIntArray *chunkIndicesOptional, int64_t chunkSize,
    bool useExp2, double lowerBound, const char *inputLayout,
    const aclTensor *wOut, const aclTensor *uOut, const aclTensor *qgOut,
    const aclTensor *kgOut, const aclTensor *gkOutOptional, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    ChunkKdaBwdRecomputeParams params{
        q, k, v, g, beta, a, aLogOptional, dtBiasOptional, cuSeqlensOptional, chunkIndicesOptional,
        chunkSize, useExp2, lowerBound, inputLayout, wOut, uOut, qgOut, kgOut, gkOutOptional};
    if (!(inputLayout && (std::strcmp(inputLayout, "BNSD") == 0 ||
                          std::strcmp(inputLayout, "NTD") == 0))) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            OP_NAME, "inputLayout", inputLayout == nullptr ? "nullptr" : inputLayout,
            "inputLayout must be BNSD or NTD");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const aclTensor *required[] = {
        params.q, params.k, params.v, params.g, params.beta,
        params.a, params.wOut, params.uOut, params.qgOut, params.kgOut};
    const char *requiredNames[] = {
        "q", "k", "v", "g", "beta", "a", "wOut", "uOut", "qgOut", "kgOut"};
    for (size_t i = 0; i < sizeof(required) / sizeof(required[0]); ++i) {
        if (required[i] == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, requiredNames[i]);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }
    if (workspaceSize == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    if (CheckChunkSpec(params) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "executor",
            "executor is nullptr");
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto executorPtr = uniqueExecutor.get();

    if (!(ParamsDataContiguous(params, executorPtr) == ACLNN_SUCCESS)) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    const bool useGateInKernel = params.gkOutOptional != nullptr;
    const aclTensor *gkBuffer = params.gkOutOptional;
    if (gkBuffer == nullptr) {
        gkBuffer = executorPtr->AllocTensor(params.g->GetViewShape(), DataType::DT_FLOAT, Format::FORMAT_ND);
        if (!(gkBuffer != nullptr)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "alloc",
            "Unable to allocate internal gk output");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    }
    auto outputs = l0op::ChunkKdaBwdRecompute(
        params.q, params.k, params.v, params.g, params.beta, params.a, params.aLogOptional,
        params.dtBiasOptional, params.cuSeqlensOptional, params.chunkIndicesOptional, params.chunkSize,
        useGateInKernel, params.useExp2, params.lowerBound, params.inputLayout,
        params.wOut, params.uOut, params.qgOut,
        params.kgOut, gkBuffer, executorPtr);
    if (!(outputs[0] != nullptr)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "ChunkKdaBwdRecompute",
            "L0 interface execution failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnChunkKdaBwdRecompute(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
