// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <cmath>
#include <cstring>
#include <initializer_list>
#include "aclnn_flash_kda_cp_fwd.h"
#include "opdev/format_utils.h"
#include "opdev/op_errno.h"
#include "opdev/tensor_view_utils.h"
#include "../../../chunk_kda_cp_fwd/shmem/kcp_shmem_context.h"

extern "C" {
aclnnStatus aclnnKcpShmemNamedFwdGetWorkspaceSize(
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    bool, int64_t, double, double, int64_t, int64_t, int64_t, int64_t, bool, bool, int64_t,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    uint64_t*, aclOpExecutor**);
aclnnStatus aclnnKcpShmemNamedFwd(void*, uint64_t, aclOpExecutor*, aclrtStream);
}

namespace {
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
void flaKcpNamedForwardCacheAbi() {}

aclnnStatus aclnnFlashKdaCpFwdGetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* v, const aclTensor* gate,
    const aclTensor* beta, const aclTensor* aLog, const aclTensor* bias, const aclTensor* localCuSeqlens,
    const aclIntArray* preNumRanksByPart, const aclIntArray* postNumRanksByPart, const aclTensor* commContext,
    int64_t partitionLayout, int64_t frontNumSeqs, int64_t exchangeMode, int64_t epoch,
    const char* layout, double scale, double lowerBound, bool disableRecompute,
    aclTensor* out, aclTensor* finalState, aclTensor* H0, aclTensor* aqk, aclTensor* akk,
    aclTensor* gk, aclTensor* w, aclTensor* qg, aclTensor* kg, aclTensor* vNew, aclTensor* h,
    aclTensor* qHat, aclTensor* kHat, aclTensor* qRstd, aclTensor* kRstd, aclTensor* betaEff,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    using namespace KcpShmem;
    if (!q || !k || !v || !gate || !beta || !aLog || !localCuSeqlens || !preNumRanksByPart ||
        !postNumRanksByPart || !commContext || !out || !workspaceSize || !executor) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto inputLayout = GatherLayout(layout);
    const auto& commShape = commContext->GetViewShape();
    const auto& boundsShape = localCuSeqlens->GetViewShape();
    if (epoch < 1 || epoch > kMaxHostEpoch || partitionLayout != 0 || frontNumSeqs != 0 ||
        (exchangeMode < kExchangeNone || exchangeMode > kExchangeScan) ||
        inputLayout < 0 || !std::isfinite(static_cast<float>(scale)) ||
        !(lowerBound >= -5.0 && lowerBound < 0.0 && static_cast<float>(lowerBound) < 0.0f) ||
        commShape.GetDimNum() != 1 || commShape.GetDim(0) < kForwardWindowHeader + 2 ||
        commContext->GetDataType() != op::DataType::DT_INT64 || !op::IsContiguous(commContext) ||
        boundsShape.GetDimNum() != 1 || boundsShape.GetDim(0) < 2 ||
        localCuSeqlens->GetDataType() != op::DataType::DT_INT32 || !op::IsContiguous(localCuSeqlens) ||
        preNumRanksByPart->Size() != 1 || postNumRanksByPart->Size() != 1) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t ranks = commShape.GetDim(0) - kForwardWindowHeader;
    const int64_t pre = preNumRanksByPart->GetData()[0];
    const int64_t post = postNumRanksByPart->GetData()[0];
    if (pre < 0 || pre >= ranks || post < 0 || post >= ranks ||
        (exchangeMode == kExchangeNone && (pre != 0 || post != 0))) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool save = H0 != nullptr;
    if ((disableRecompute && !save) ||
        (aqk != nullptr) != save || (akk != nullptr) != save ||
        (qHat != nullptr) != save || (kHat != nullptr) != save ||
        (qRstd != nullptr) != save || (kRstd != nullptr) != save || (betaEff != nullptr) != save) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    for (const auto* cache : {gk, w, qg, kg, vNew, h}) {
        if ((cache != nullptr) != disableRecompute) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    for (const auto* cache : {H0, aqk, akk, gk, w, qg, kg, vNew, h, qHat, kHat, qRstd, kRstd, betaEff}) {
        if (cache && !op::IsContiguous(cache)) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (h && h->GetViewShape().GetDimNum() != 4) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t savedChunks = h ? h->GetViewShape().GetDim(0) : 0;
    return aclnnKcpShmemNamedFwdGetWorkspaceSize(commContext, q, k, v, gate, beta, aLog, bias,
        localCuSeqlens, finalState != nullptr, epoch, scale, lowerBound, inputLayout, pre, post,
        exchangeMode, save, disableRecompute, savedChunks, out, finalState, H0, aqk, akk,
        gk, w, qg, kg, vNew, h, qHat, kHat, qRstd, kRstd, betaEff, workspaceSize, executor);
}

aclnnStatus aclnnFlashKdaCpFwd(void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnKcpShmemNamedFwd(workspace, workspaceSize, executor, stream);
}
} // extern "C"
