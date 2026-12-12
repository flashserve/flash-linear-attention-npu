// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include "op_common/log/log.h"
#include "aclnn_flash_kda_cp_fwd.h"
#include "opdev/format_utils.h"
#include "opdev/op_errno.h"
#include "opdev/tensor_view_utils.h"
#include "../../../../common/kcp_shmem/kcp_shmem_context.h"

extern "C" {
aclnnStatus aclnnInnerFlashKdaCpFwdGetWorkspaceSize(
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    bool, int64_t, double, double, int64_t, int64_t, int64_t, int64_t, bool, bool, int64_t, bool, bool, bool,
    bool useQkL2NormInKernel, bool useBetaSigmoidInKernel,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    uint64_t*, aclOpExecutor**);
aclnnStatus aclnnInnerFlashKdaCpFwd(void*, uint64_t, aclOpExecutor*, aclrtStream);
}

namespace {
constexpr const char* kOpName = "FlashKdaCpFwd";

int64_t GatherLayout(const char* layout)
{
    if (!layout) {
        return -1;
    }
    const char* layouts[] = {"BNSD", "BSND", "TND", "NTD"};
    for (int64_t i = 0; i < 4; ++i) {
        if (std::strcmp(layout, layouts[i]) == 0) {
            return i;
        }
    }
    return -1;
}
} // namespace

extern "C" {
// Used by the Stable loader to distinguish this query ABI from older OPPs
// exporting the same public symbol.
void flaKcpForwardPreprocessedInputsAbi() {}

aclnnStatus aclnnFlashKdaCpFwdGetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* v, const aclTensor* gate,
    const aclTensor* beta, const aclTensor* aLog, const aclTensor* bias, const aclTensor* localCuSeqlens,
    const aclIntArray* preNumRanksByPart, const aclIntArray* postNumRanksByPart, const aclTensor* commContext,
    int64_t partitionLayout, int64_t frontNumSeqs, int64_t exchangeMode, int64_t epoch,
    const char* layout, double scale, double lowerBound, bool stateVFirst,
    bool safeGate, bool useGateInKernel, bool useQkL2NormInKernel, bool useBetaSigmoidInKernel,
    bool disableRecompute,
    aclTensor* out, aclTensor* finalState, aclTensor* H0, aclTensor* aqk, aclTensor* akk,
    aclTensor* gk, aclTensor* w, aclTensor* qg, aclTensor* kg, aclTensor* vNew, aclTensor* h,
    aclTensor* qHat, aclTensor* kHat, aclTensor* qRstd, aclTensor* kRstd, aclTensor* betaEff,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    using namespace KcpShmem;
    const std::pair<const void*, const char*> required[] = {
        {q, "q"}, {k, "k"}, {v, "v"}, {gate, "gate"}, {beta, "beta"},
        {localCuSeqlens, "localCuSeqlens"}, {preNumRanksByPart, "preNumRanksByPart"},
        {postNumRanksByPart, "postNumRanksByPart"}, {commContext, "commContext"}, {out, "out"},
        {workspaceSize, "workspaceSize"}, {executor, "executor"},
    };
    for (const auto& item : required) {
        if (!item.first) {
            OP_LOGE_WITH_INVALID_INPUT(kOpName, item.second);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }
    const auto inputLayout = GatherLayout(layout);
    if (inputLayout < 0) {
        const std::string reason = std::string("received ") + (layout ? layout : "null") +
            ", expected BNSD, BSND, TND or NTD";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "layout", reason);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (epoch < 1 || epoch > kMaxHostEpoch || (partitionLayout != 0 && (partitionLayout < 2 || (partitionLayout > 6 && partitionLayout != 10))) || frontNumSeqs != 0 ||
        exchangeMode < kExchangeNone || exchangeMode > kExchangeGatherPruned) {
        const auto reason = "epoch=" + std::to_string(epoch) + ", partitionLayout=" +
            std::to_string(partitionLayout) + ", frontNumSeqs=" + std::to_string(frontNumSeqs) +
            ", exchangeMode=" + std::to_string(exchangeMode) +
            "; expected positive INT32 epoch, contiguous partition (0, 0) and exchangeMode in [0, 4]";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "CP attributes", reason);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool bounded = lowerBound >= -5.0 && lowerBound < 0.0 && static_cast<float>(lowerBound) < 0.0f;
    const bool noBound = lowerBound == 0.0 && (!useGateInKernel || !safeGate);
    if (!std::isfinite(static_cast<float>(scale)) || !(bounded || noBound)) {
        const auto reason = "scale=" + std::to_string(scale) + ", lowerBound=" +
            std::to_string(lowerBound) + "; expected finite FP32 scale and a bound in [-5, 0), or zero for an unbounded mode";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "scale/lowerBound", reason);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (useGateInKernel && noBound && aLog == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "aLog");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto& commShape = commContext->GetViewShape();
    const auto& boundsShape = localCuSeqlens->GetViewShape();
    if (commShape.GetDimNum() != 1 || commShape.GetDim(0) < kForwardWindowHeader + 2 ||
        commContext->GetDataType() != op::DataType::DT_INT64 || !op::IsContiguous(commContext)) {
        const auto reason = "rank=" + std::to_string(commShape.GetDimNum()) +
            ", dtype=" + std::to_string(static_cast<int>(commContext->GetDataType())) +
            "; expected a contiguous INT64[5 + ranks] descriptor for ranks >= 2";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "commContext", reason);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (boundsShape.GetDimNum() != 1 || boundsShape.GetDim(0) < 2 ||
        localCuSeqlens->GetDataType() != op::DataType::DT_INT32 || !op::IsContiguous(localCuSeqlens)) {
        const auto reason = "rank=" + std::to_string(boundsShape.GetDimNum()) +
            ", dtype=" + std::to_string(static_cast<int>(localCuSeqlens->GetDataType())) +
            "; expected contiguous INT32 local boundaries with at least two entries";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "localCuSeqlens", reason);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (preNumRanksByPart->Size() != 1 || postNumRanksByPart->Size() != 1) {
        const auto reason = "pre count=" + std::to_string(preNumRanksByPart->Size()) +
            ", post count=" + std::to_string(postNumRanksByPart->Size()) +
            "; expected one entry per array in contiguous CP";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "pre/post arrays", reason);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t ranks = commShape.GetDim(0) - kForwardWindowHeader;
    const int64_t pre = preNumRanksByPart->GetData()[0];
    const int64_t post = postNumRanksByPart->GetData()[0];
    const bool packedRelayWorld = (ranks == 6 && partitionLayout <= 6) || (ranks == 4 && (partitionLayout == 6 || partitionLayout == 10) && inputLayout == 2);
    if ((partitionLayout >= 5 && (!packedRelayWorld || (exchangeMode != kExchangeNone && exchangeMode != kExchangeScan))) ||
        (partitionLayout >= 2 && partitionLayout <= 4 && ((ranks != 4 && !(partitionLayout >= 3 && ranks == 8)) || pre + post != ranks - 1)) ||
        pre < 0 || pre >= ranks || post < 0 || post >= ranks ||
        (exchangeMode == kExchangeNone && (pre != 0 || post != 0))) {
        const auto reason = "pre=" + std::to_string(pre) + ", post=" + std::to_string(post) +
            "; expected both in [0, " + std::to_string(ranks) + ") and zero for NONE";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "pre/post", reason);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool save = H0 != nullptr;
    if (disableRecompute && !save) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "H0",
            "received null with disableRecompute=true; expected the base and full cache outputs");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool saveNorm = save && useQkL2NormInKernel;
    const bool saveBeta = save && useBetaSigmoidInKernel;
    struct CacheOutput {
        const aclTensor* tensor;
        const char* name;
        bool required;
    };
    const CacheOutput caches[] = {
        {aqk, "aqk", save}, {akk, "akk", save},
        {qHat, "qHat", saveNorm}, {kHat, "kHat", saveNorm},
        {qRstd, "qRstd", saveNorm}, {kRstd, "kRstd", saveNorm}, {betaEff, "betaEff", saveBeta},
        {gk, "gk", disableRecompute}, {w, "w", disableRecompute}, {qg, "qg", disableRecompute},
        {kg, "kg", disableRecompute}, {vNew, "vNew", disableRecompute},
    };
    for (const auto& cache : caches) {
        if ((cache.tensor != nullptr) != cache.required) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, cache.name,
                cache.required ? "received null; cache required by the save policy" :
                                 "received tensor; expected null for this save policy");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (cache.tensor && !op::IsContiguous(cache.tensor)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, cache.name,
                "received a strided cache; expected a contiguous output");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (H0 && !op::IsContiguous(H0)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "H0", "expected contiguous H0, received a strided view");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if ((disableRecompute && !h) || (h && (!op::IsContiguous(h) || h->GetDataType() != q->GetDataType()))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "h", "expected a contiguous BF16 chunk-state output");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (h && h->GetViewShape().GetDimNum() != 4) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(kOpName, "h", std::to_string(h->GetViewShape().GetDimNum()),
            "expected rank 4 [chunks, heads, 128, 128]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t savedChunks = h ? h->GetViewShape().GetDim(0) : 0;
    const auto status = aclnnInnerFlashKdaCpFwdGetWorkspaceSize(commContext, q, k, v, gate, beta, aLog, bias,
        localCuSeqlens, finalState != nullptr, epoch, scale, lowerBound, inputLayout, partitionLayout >= 2 ? pre + (partitionLayout - 1) * ranks : pre, post,
        exchangeMode, save, disableRecompute, savedChunks, stateVFirst, safeGate, useGateInKernel,
        useQkL2NormInKernel, useBetaSigmoidInKernel, out, finalState, H0, aqk, akk,
        gk, w, qg, kg, vNew, h, qHat, kHat, qRstd, kRstd, betaEff, workspaceSize, executor);
    if (status != ACLNN_SUCCESS) {
        const auto reason = "executor preparation returned " + std::to_string(status) +
            "; expected ACLNN_SUCCESS. See the underlying tiling error";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "GetWorkspaceSize", reason);
    }
    return status;
}

aclnnStatus aclnnFlashKdaCpFwd(void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream)
{
    const auto status = aclnnInnerFlashKdaCpFwd(workspace, workspaceSize, executor, stream);
    if (status != ACLNN_SUCCESS) {
        const auto reason = "launch returned " + std::to_string(status) + "; expected ACLNN_SUCCESS";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "Launch", reason);
    }
    return status;
}
} // extern "C"
