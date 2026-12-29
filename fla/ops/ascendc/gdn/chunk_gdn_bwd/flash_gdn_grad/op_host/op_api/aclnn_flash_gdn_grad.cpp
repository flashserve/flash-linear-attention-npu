/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "op_common/log/log.h"
#include "aclnn_flash_gdn_grad.h"
#include "flash_gdn_grad.h"

#include <cmath>
#include <cstring>
#include <string>

#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "external/aclnn_kernels/aclnn_platform.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {
constexpr const char *kOpName = "aclnnFlashGdnGrad";
constexpr int64_t kChunkSize32 = 32;
constexpr int64_t kDim128 = 128;
constexpr int64_t kMaxG = 16;

bool SameShape(const aclTensor *lhs, const aclTensor *rhs)
{
    if (lhs == nullptr || rhs == nullptr) {
        return false;
    }
    const auto &ls = lhs->GetViewShape();
    const auto &rs = rhs->GetViewShape();
    if (ls.GetDimNum() != rs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < ls.GetDimNum(); ++i) {
        if (ls.GetDim(i) != rs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool IsGateDtypeValid(DataType dt)
{
    return dt == DataType::DT_BF16 || dt == DataType::DT_FLOAT;
}

const aclTensor *EnsureContiguous(const aclTensor *t, aclOpExecutor *executor)
{
    if (t == nullptr) {
        return nullptr;
    }
    return l0op::Contiguous(t, executor);
}
}  // namespace

aclnnStatus aclnnFlashGdnGradGetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *dO,
    const aclTensor *dht,
    const aclTensor *akk,
    const aclTensor *aqkOptional,
    const aclTensor *initialStateOptional,
    const aclTensor *chunkStatesOptional,
    const aclTensor *vNewOptional,
    const aclTensor *qgOptional,
    const aclTensor *kgOptional,
    const aclTensor *gCumsumOptional,
    const aclTensor *qRstdOptional,
    const aclTensor *kRstdOptional,
    const aclTensor *betaSigmoidOptional,
    const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional,
    const aclIntArray *seqMetaOptional,
    double scale,
    bool useQkL2normInKernel,
    bool useGateInKernel,
    bool useBetaSigmoidInKernel,
    bool allowNegEigval,
    bool disableRecompute,
    const char *layout,
    const aclTensor *dqOut,
    const aclTensor *dkOut,
    const aclTensor *dvOut,
    const aclTensor *dh0Out,
    const aclTensor *dgOut,
    const aclTensor *dbetaOut,
    const aclTensor *dALogOutOptional,
    const aclTensor *dDtBiasOutOptional,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnFlashGdnGrad,
                   DFX_IN(q, k, v, g, beta, dO, dht, akk, aqkOptional,
                          initialStateOptional, chunkStatesOptional, vNewOptional,
                          qgOptional, kgOptional, gCumsumOptional, qRstdOptional,
                          kRstdOptional, betaSigmoidOptional, aLogOptional,
                          dtBiasOptional, seqMetaOptional, scale,
                          useQkL2normInKernel, useGateInKernel,
                          useBetaSigmoidInKernel, allowNegEigval,
                          disableRecompute, layout),
                   DFX_OUT(dqOut, dkOut, dvOut, dh0Out, dgOut, dbetaOut,
                           dALogOutOptional, dDtBiasOutOptional));

    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }

    if (GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_3510) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "platform", "aclnnFlashGdnGrad is supported only on Ascend950 (DAV_3510)");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (q == nullptr || k == nullptr || v == nullptr || g == nullptr ||
        beta == nullptr || dO == nullptr || dht == nullptr || akk == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "inputs", "required input tensor is nullptr");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (dqOut == nullptr || dkOut == nullptr || dvOut == nullptr ||
        dh0Out == nullptr || dgOut == nullptr || dbetaOut == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "outputs", "required output tensor is nullptr");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (layout == nullptr ||
        (std::strcmp(layout, "BNSD") != 0 && std::strcmp(layout, "BSND") != 0 &&
         std::strcmp(layout, "TND") != 0)) {
        OP_LOGE_WITH_INVALID_ATTR(kOpName, "layout", layout == nullptr ? "nullptr" : layout,
                                  "BNSD, BSND or TND");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!std::isfinite(scale)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "scale", "scale must be finite");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (allowNegEigval && !useBetaSigmoidInKernel) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "allow_neg_eigval", "allow_neg_eigval=true requires use_beta_sigmoid_in_kernel=true");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (useGateInKernel && aLogOptional == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "A_log", "use_gate_in_kernel=true requires A_log");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (dtBiasOptional != nullptr && aLogOptional == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "dt_bias", "dt_bias requires A_log");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Validate chunk_size == 32 exclusively via Akk [R, 32, 32]
    const auto &akkShape = akk->GetViewShape();
    if (akkShape.GetDimNum() != 3 || akkShape.GetDim(1) != kChunkSize32 || akkShape.GetDim(2) != kChunkSize32) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "akk",
            "flash_gdn_grad exclusively supports chunk_size=32 (Akk shape [R, 32, 32]); "
            "chunk_size=64 is not supported by flash_gdn_grad");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Validate dtypes
    if (q->GetDataType() != DataType::DT_BF16 || k->GetDataType() != DataType::DT_BF16 ||
        v->GetDataType() != DataType::DT_BF16 || dO->GetDataType() != DataType::DT_BF16) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "q/k/v/do", "q, k, v, do must be BF16");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!IsGateDtypeValid(g->GetDataType()) || !IsGateDtypeValid(beta->GetDataType())) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "g/beta", "g and beta must be BF16 or FP32");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (dht->GetDataType() != DataType::DT_FLOAT || dh0Out->GetDataType() != DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "dht/dh0", "dht and dh0 must be FP32");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (akk->GetDataType() != DataType::DT_FLOAT && akk->GetDataType() != DataType::DT_BF16) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "akk", "akk must be FP32 or BF16");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (dqOut->GetDataType() != DataType::DT_BF16 || dkOut->GetDataType() != DataType::DT_BF16 ||
        dvOut->GetDataType() != DataType::DT_BF16 ||
        dgOut->GetDataType() != g->GetDataType() || dbetaOut->GetDataType() != beta->GetDataType()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "outputs", "output dtypes do not match inputs");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Validate layout & Dk = Dv = 128 exclusively
    const bool isTnd = (std::strcmp(layout, "TND") == 0);
    const bool isBsnd = (std::strcmp(layout, "BSND") == 0);
    const auto &qShape = q->GetViewShape();
    const auto &vShape = v->GetViewShape();
    int64_t hk = 0;
    int64_t hv = 0;
    int64_t dk = 0;
    int64_t dv = 0;
    if (isTnd) {
        if (qShape.GetDimNum() != 3 || vShape.GetDimNum() != 3) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "q/v", "TND requires 3D [T, H, D]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        hk = qShape.GetDim(1);
        dk = qShape.GetDim(2);
        hv = vShape.GetDim(1);
        dv = vShape.GetDim(2);
    } else if (isBsnd) {
        if (qShape.GetDimNum() != 4 || vShape.GetDimNum() != 4) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "q/v", "BSND requires 4D [B, S, H, D]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        hk = qShape.GetDim(2);
        dk = qShape.GetDim(3);
        hv = vShape.GetDim(2);
        dv = vShape.GetDim(3);
    } else {
        if (qShape.GetDimNum() != 4 || vShape.GetDimNum() != 4) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "q/v", "BNSD requires 4D [B, H, S, D]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        hk = qShape.GetDim(1);
        dk = qShape.GetDim(3);
        hv = vShape.GetDim(1);
        dv = vShape.GetDim(3);
    }

    if (dk != kDim128 || dv != kDim128) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "D", "flash_gdn_grad exclusively supports Dk=Dv=128");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (hk <= 0 || hv <= 0 || (hv % hk) != 0 || (hv / hk) > kMaxG) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "heads", "HV must be a multiple of HK with G in [1, 16]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!SameShape(q, k) || !SameShape(v, dO) || !SameShape(dqOut, q) || !SameShape(dkOut, k) ||
        !SameShape(dvOut, v) || !SameShape(dgOut, g) || !SameShape(dbetaOut, beta) ||
        !SameShape(dh0Out, dht)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "shapes", "input/output tensor shapes mismatch");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (disableRecompute) {
        if (chunkStatesOptional == nullptr || vNewOptional == nullptr ||
            qgOptional == nullptr || kgOptional == nullptr ||
            gCumsumOptional == nullptr || betaSigmoidOptional == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                kOpName, "cache",
                "disable_recompute=true requires chunk_states, v_new, qg, kg, g_cumsum, beta_sigmoid");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (useQkL2normInKernel && (qRstdOptional == nullptr || kRstdOptional == nullptr)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                kOpName, "rstd",
                "disable_recompute=true with use_qk_l2norm_in_kernel=true requires q_rstd and k_rstd");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }

    const aclTensor *qC = EnsureContiguous(q, uniqueExecutor.get());
    const aclTensor *kC = EnsureContiguous(k, uniqueExecutor.get());
    const aclTensor *vC = EnsureContiguous(v, uniqueExecutor.get());
    const aclTensor *gC = EnsureContiguous(g, uniqueExecutor.get());
    const aclTensor *betaC = EnsureContiguous(beta, uniqueExecutor.get());
    const aclTensor *doC = EnsureContiguous(dO, uniqueExecutor.get());
    const aclTensor *dhtC = EnsureContiguous(dht, uniqueExecutor.get());
    const aclTensor *akkC = EnsureContiguous(akk, uniqueExecutor.get());
    if (!(qC && kC && vC && gC && betaC && doC && dhtC && akkC)) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    if (akkC->GetDataType() == DataType::DT_BF16) {
        akkC = l0op::Cast(akkC, DataType::DT_FLOAT, uniqueExecutor.get());
        if (akkC == nullptr) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }

    const aclTensor *aqkC = EnsureContiguous(aqkOptional, uniqueExecutor.get());
    const aclTensor *initStateC = EnsureContiguous(initialStateOptional, uniqueExecutor.get());
    const aclTensor *chunkStatesC = EnsureContiguous(chunkStatesOptional, uniqueExecutor.get());
    const aclTensor *vNewC = EnsureContiguous(vNewOptional, uniqueExecutor.get());
    const aclTensor *qgC = EnsureContiguous(qgOptional, uniqueExecutor.get());
    const aclTensor *kgC = EnsureContiguous(kgOptional, uniqueExecutor.get());
    const aclTensor *gCumsumC = EnsureContiguous(gCumsumOptional, uniqueExecutor.get());
    const aclTensor *qRstdC = EnsureContiguous(qRstdOptional, uniqueExecutor.get());
    const aclTensor *kRstdC = EnsureContiguous(kRstdOptional, uniqueExecutor.get());
    const aclTensor *betaSigC = EnsureContiguous(betaSigmoidOptional, uniqueExecutor.get());
    const aclTensor *aLogC = useGateInKernel ? EnsureContiguous(aLogOptional, uniqueExecutor.get()) : nullptr;
    const aclTensor *dtBiasC = useGateInKernel ? EnsureContiguous(dtBiasOptional, uniqueExecutor.get()) : nullptr;
    const aclTensor *dALogOutEff = (useGateInKernel && aLogOptional != nullptr) ? dALogOutOptional : nullptr;
    const aclTensor *dDtBiasOutEff = (useGateInKernel && dtBiasOptional != nullptr) ? dDtBiasOutOptional : nullptr;

    auto outputs = l0op::FlashGdnGrad(
        qC, kC, vC, gC, betaC, doC, dhtC, akkC, aqkC,
        initStateC, chunkStatesC, vNewC, qgC, kgC, gCumsumC,
        qRstdC, kRstdC, betaSigC, aLogC, dtBiasC, seqMetaOptional,
        scale, useQkL2normInKernel, useGateInKernel, useBetaSigmoidInKernel,
        allowNegEigval, disableRecompute, layout,
        dqOut, dkOut, dvOut, dh0Out, dgOut, dbetaOut,
        dALogOutEff, dDtBiasOutEff, uniqueExecutor.get());
    if (outputs[0] == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFlashGdnGrad(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFlashGdnGrad);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
