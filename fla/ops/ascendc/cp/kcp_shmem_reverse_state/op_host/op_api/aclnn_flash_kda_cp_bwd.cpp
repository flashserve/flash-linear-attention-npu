// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <cmath>
#include <cstring>
#include <initializer_list>
#include "aclnn_flash_kda_cp_bwd.h"
#include "opdev/format_utils.h"
#include "opdev/op_errno.h"
#include "opdev/tensor_view_utils.h"
#include "../../../chunk_kda_cp_fwd/shmem/kcp_shmem_context.h"

extern "C" {
aclnnStatus aclnnKcpShmemReverseStateGetWorkspaceSize(
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*,
    int64_t, int64_t, bool, int64_t, double, double,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, uint64_t*, aclOpExecutor**);
aclnnStatus aclnnKcpShmemReverseState(void*, uint64_t, aclOpExecutor*, aclrtStream);

aclnnStatus aclnnFlashKdaCpBwdGetWorkspaceSize(
    const aclTensor* commContext, const aclTensor* localCuSeqlens, const aclIntArray* preNumRanksByPart,
    const aclIntArray* postNumRanksByPart, const aclTensor* q, const aclTensor* k, const aclTensor* v,
    const aclTensor* gate, const aclTensor* beta, const aclTensor* aLog, const aclTensor* bias,
    const aclTensor* localSeqused, const aclTensor* initialState, const aclTensor* H0, const aclTensor* aqk,
    const aclTensor* akk, const aclTensor* gk, const aclTensor* w, const aclTensor* qg, const aclTensor* kg,
    const aclTensor* vNew, const aclTensor* h, const aclTensor* qRstd, const aclTensor* kRstd,
    const aclTensor* betaEff, const aclTensor* dOutput, const aclTensor* dFinalState,
    int64_t exchangeMode, int64_t epoch, const char* layout, double scale,
    bool useQkL2NormInKernel, bool useGateInKernel, bool useBetaSigmoidInKernel,
    bool allowNegEigval, double lowerBound, bool disableRecompute,
    aclTensor* dq, aclTensor* dk, aclTensor* dv, aclTensor* dg, aclTensor* dBeta, aclTensor* dALog,
    aclTensor* dBias, aclTensor* dInitialState, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    using namespace KcpShmem;
    if (!commContext || !localCuSeqlens || !preNumRanksByPart || !postNumRanksByPart || !q || !k ||
        !v || !gate || !beta || !aLog || !H0 || !aqk || !akk || !qRstd || !kRstd || !betaEff ||
        !dOutput || !dq || !dk || !dv || !dg || !dBeta || !workspaceSize || !executor) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto& commShape = commContext->GetViewShape();
    if (!useQkL2NormInKernel || !useGateInKernel || !useBetaSigmoidInKernel || allowNegEigval ||
        localSeqused || initialState || dFinalState || dInitialState || (!bias && dBias) ||
        !layout || std::strcmp(layout, "BNSD") != 0 ||
        (exchangeMode != kExchangeNone && exchangeMode != kExchangeAllGather) ||
        epoch < 1 || epoch > kMaxHostEpoch || !std::isfinite(static_cast<float>(scale)) ||
        !(lowerBound >= -5.0 && static_cast<float>(lowerBound) < 0.0f) ||
        commShape.GetDimNum() != 1 || commShape.GetDim(0) < kForwardWindowHeader + kReverseContextExtra + 2 ||
        commContext->GetDataType() != op::DataType::DT_INT64 ||
        localCuSeqlens->GetDataType() != op::DataType::DT_INT32 ||
        preNumRanksByPart->Size() != 1 || postNumRanksByPart->Size() != 1) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    for (const auto* cache : {gk, w, qg, kg, vNew, h}) {
        if ((cache != nullptr) != disableRecompute) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    for (const auto* tensor : {commContext, localCuSeqlens, q, k, v, gate, beta, aLog, bias, H0, aqk, akk,
                              gk, w, qg, kg, vNew, h, qRstd, kRstd, betaEff, dOutput,
                              static_cast<const aclTensor*>(dq), static_cast<const aclTensor*>(dk),
                              static_cast<const aclTensor*>(dv), static_cast<const aclTensor*>(dg),
                              static_cast<const aclTensor*>(dBeta), static_cast<const aclTensor*>(dALog),
                              static_cast<const aclTensor*>(dBias)}) {
        if (tensor && !op::IsContiguous(tensor)) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const auto& initialShape = H0->GetViewShape();
    const auto& inputShape = q->GetViewShape();
    const int64_t ranks = commShape.GetDim(0) - kForwardWindowHeader - kReverseContextExtra;
    const int64_t pre = preNumRanksByPart->GetData()[0];
    const int64_t post = postNumRanksByPart->GetData()[0];
    if (inputShape.GetDimNum() != 4 || initialShape.GetDimNum() != 4 || initialShape.GetDim(0) != 1 ||
        initialShape.GetDim(1) != inputShape.GetDim(1) || initialShape.GetDim(2) != 128 ||
        initialShape.GetDim(3) != 128 || H0->GetDataType() != op::DataType::DT_FLOAT ||
        pre < 0 || pre >= ranks || post < 0 || post >= ranks ||
        (exchangeMode == kExchangeNone && (pre != 0 || post != 0))) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return aclnnKcpShmemReverseStateGetWorkspaceSize(commContext, aqk, qg, kg, w, dOutput, akk, gk, betaEff,
        localCuSeqlens, v, gate, beta, q, k, qRstd, kRstd, aLog, bias, h, vNew, H0,
        pre, post, exchangeMode == kExchangeAllGather, epoch, scale, lowerBound,
        nullptr, dv, dq, dk, dg, dBeta, dALog, dBias, workspaceSize, executor);
}

aclnnStatus aclnnFlashKdaCpBwd(void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnKcpShmemReverseState(workspace, workspaceSize, executor, stream);
}
}
