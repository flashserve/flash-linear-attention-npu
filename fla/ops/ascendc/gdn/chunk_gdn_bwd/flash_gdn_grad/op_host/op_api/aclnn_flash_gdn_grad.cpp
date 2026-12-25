/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "aclnn_flash_gdn_grad.h"
#include "flash_gdn_grad.h"
#include "../flash_gdn_grad_tiling_processor.h"

#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "op_common/log/log.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>

using namespace op;
namespace fgg = optiling::flash_gdn_grad;

namespace {

constexpr const char *OP_NAME = "aclnnFlashGdnGrad";

op::Shape MakeShape(std::initializer_list<int64_t> dims)
{
    op::Shape s;
    for (int64_t d : dims) {
        s.AppendDim(d);
    }
    return s;
}

void SetNdFormat(const aclTensor *tensor)
{
    if (tensor == nullptr) {
        return;
    }
    auto *mut = const_cast<aclTensor *>(tensor);
    mut->SetStorageFormat(Format::FORMAT_ND);
    mut->SetViewFormat(Format::FORMAT_ND);
    mut->SetOriginalFormat(Format::FORMAT_ND);
}

bool SameViewShape(const aclTensor *a, const aclTensor *b)
{
    if (a == nullptr || b == nullptr) {
        return false;
    }
    const auto &sa = a->GetViewShape();
    const auto &sb = b->GetViewShape();
    if (sa.GetDimNum() != sb.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < sa.GetDimNum(); ++i) {
        if (sa.GetDim(i) != sb.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool HasViewShape(const aclTensor *t, std::initializer_list<int64_t> dims)
{
    if (t == nullptr || t->GetViewShape().GetDimNum() != dims.size()) {
        return false;
    }
    size_t idx = 0;
    for (int64_t d : dims) {
        if (t->GetViewShape().GetDim(idx++) != d) {
            return false;
        }
    }
    return true;
}

bool IsBf16OrFp32(DataType dt)
{
    return dt == DataType::DT_BF16 || dt == DataType::DT_FLOAT;
}

aclnnStatus EnsureContiguous(const aclTensor *&t, aclOpExecutor *executor, const char *name)
{
    if (t == nullptr || IsContiguous(t)) {
        return ACLNN_SUCCESS;
    }
    t = l0op::Contiguous(t, executor);
    if (t == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, name, "contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus EnsureDtype(const aclTensor *&t, DataType target, aclOpExecutor *executor, const char *name)
{
    if (t == nullptr || t->GetDataType() == target) {
        return ACLNN_SUCCESS;
    }
    t = l0op::Cast(t, target, executor);
    if (t == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, name, "cast conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

bool ExtractQkvStrides(const aclTensor *t, uint64_t layoutCode, int64_t out[5])
{
    const auto &strides = t->GetViewStrides();
    const int64_t offset = t->GetViewOffset();
    if (offset < 0) {
        return false;
    }
    for (int64_t s : strides) {
        if (s < 0) {
            return false;
        }
    }
    // CANN ADD_TO_LAUNCHER_LIST_AICORE already passes (storage_base + view_offset * elem_size)
    // as the device GM_ADDR argument, so kernel-side base offset must be 0.
    out[0] = 0;
    if (layoutCode == fgg::kLayoutTND) {
        if (strides.size() != 3) {
            return false;
        }
        out[1] = 0;          // batchStride
        out[2] = strides[0]; // tokenStride
        out[3] = strides[1]; // headStride
        out[4] = strides[2]; // dimStride
        return true;
    }
    if (strides.size() != 4) {
        return false;
    }
    out[1] = strides[0]; // batchStride
    if (layoutCode == fgg::kLayoutBSND) {
        out[2] = strides[1]; // tokenStride
        out[3] = strides[2]; // headStride
    } else {
        out[3] = strides[1]; // headStride
        out[2] = strides[2]; // tokenStride
    }
    out[4] = strides[3]; // dimStride
    return true;
}

} // namespace

extern "C" aclnnStatus aclnnFlashGdnGradGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *g, const aclTensor *beta, const aclTensor *dO,
    const aclTensor *dhtOptional, const aclTensor *aqkOptional,
    const aclTensor *akkOptional, const aclTensor *metadataOptional,
    const aclTensor *initialStateOptional, const aclTensor *chunkStatesOptional,
    const aclTensor *wOptional, const aclTensor *uOptional,
    const aclTensor *vNewOptional, const aclTensor *qgOptional,
    const aclTensor *kgOptional, const aclTensor *gCumsumOptional,
    const aclTensor *qRstdOptional, const aclTensor *kRstdOptional,
    const aclTensor *betaSigmoidOptional, const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional, const aclTensor *cuSeqlensOptional,
    const aclIntArray *cuSeqlensCpuOptional, const aclTensor *sequsedOptional,
    double scale, bool useScaleDefault,
    bool useQkL2normInKernel, bool useGateInKernel,
    bool useBetaSigmoidInKernel, bool allowNegEigval,
    bool disableRecompute, const char *layout,
    const aclTensor *dqOut, const aclTensor *dkOut, const aclTensor *dvOut,
    const aclTensor *dh0OutOptional, const aclTensor *dgOut,
    const aclTensor *dbetaOut, const aclTensor *dALogOutOptional,
    const aclTensor *dBiasOutOptional,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    (void)wOptional;
    (void)uOptional;

    L2_DFX_PHASE_1(
        aclnnFlashGdnGrad,
        DFX_IN(q, k, v, g, beta, dO, dhtOptional, aqkOptional, akkOptional,
               metadataOptional, initialStateOptional, chunkStatesOptional,
               vNewOptional, qgOptional, kgOptional, gCumsumOptional,
               qRstdOptional, kRstdOptional, betaSigmoidOptional,
               aLogOptional, dtBiasOptional, cuSeqlensOptional,
               cuSeqlensCpuOptional, sequsedOptional,
               scale, useScaleDefault, useQkL2normInKernel, useGateInKernel,
               useBetaSigmoidInKernel, allowNegEigval, disableRecompute, layout),
        DFX_OUT(dqOut, dkOut, dvOut, dh0OutOptional, dgOut, dbetaOut,
                dALogOutOptional, dBiasOutOptional));

    if (workspaceSize == nullptr || executor == nullptr || layout == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize/executor/layout");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    if (GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_2201) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "soc",
            "FlashGdnGrad only supports Ascend 910B (A2) and Ascend 910_93 (A3)");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const std::array<const aclTensor *, 11> req = {
        q, k, v, g, beta, dO, dqOut, dkOut, dvOut, dgOut, dbetaOut};
    const std::array<const char *, 11> reqNames = {
        "q", "k", "v", "g", "beta", "do", "dq", "dk", "dv", "dg", "dbeta"};
    for (size_t i = 0; i < req.size(); ++i) {
        if (req[i] == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, reqNames[i]);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }

    if (metadataOptional != nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "metadata",
            "metadata is not supported; pass None and drive varlen via cu_seqlens/cu_seqlens_cpu");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (sequsedOptional != nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "seqused",
            "seqused is not supported in FlashGdnGrad");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (allowNegEigval && !useBetaSigmoidInKernel) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "allow_neg_eigval",
            "allow_neg_eigval=True requires use_beta_sigmoid_in_kernel=True");
        return ACLNN_ERR_PARAM_INVALID;
    }

    uint64_t layoutCode = 0;
    if (std::strcmp(layout, "TND") == 0) {
        layoutCode = fgg::kLayoutTND;
    } else if (std::strcmp(layout, "BSND") == 0) {
        layoutCode = fgg::kLayoutBSND;
    } else if (std::strcmp(layout, "BNSD") == 0) {
        layoutCode = fgg::kLayoutBNSD;
    } else {
        OP_LOGE_WITH_INVALID_ATTR(OP_NAME, "layout", layout, "TND, BSND or BNSD");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    aclOpExecutor *execPtr = uniqueExecutor.get();
    if (execPtr == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "executor", "executor creation failed");
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }

    // Zero-shape short-circuit
    if (q->IsEmpty() || k->IsEmpty() || v->IsEmpty() || g->IsEmpty() ||
        beta->IsEmpty() || dO->IsEmpty()) {
        *workspaceSize = 0UL;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // Dtype validation
    for (const auto &pair : std::array<std::pair<const aclTensor *, const char *>, 7>{{
             {q, "q"}, {k, "k"}, {v, "v"}, {dO, "do"},
             {dqOut, "dq"}, {dkOut, "dk"}, {dvOut, "dv"}}}) {
        if (pair.first->GetDataType() != DataType::DT_BF16) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, pair.second, "must have dtype BF16");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (!IsBf16OrFp32(g->GetDataType()) || !IsBf16OrFp32(beta->GetDataType())) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "g/beta", "must have dtype BF16 or FP32");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (dgOut->GetDataType() != g->GetDataType() || dbetaOut->GetDataType() != beta->GetDataType()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "dg/dbeta", "output dtype must match g/beta");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Shape validation by layout
    int64_t B = 1, T = 0, HK = 0, HV = 0, K = 0, V = 0;
    const auto &qShape = q->GetViewShape();
    const auto &vShape = v->GetViewShape();
    if (layoutCode == fgg::kLayoutTND) {
        if (qShape.GetDimNum() != 3 || vShape.GetDimNum() != 3) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "q/v", "TND layout requires 3D tensors [T,H,D]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        T = qShape.GetDim(0);
        HK = qShape.GetDim(1);
        K = qShape.GetDim(2);
        if (vShape.GetDim(0) != T) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "v", "v token length must match q");
            return ACLNN_ERR_PARAM_INVALID;
        }
        HV = vShape.GetDim(1);
        V = vShape.GetDim(2);
        if (!HasViewShape(g, {T, HV}) || !HasViewShape(beta, {T, HV})) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "g/beta", "TND requires shape [T, HV]");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (layoutCode == fgg::kLayoutBSND) {
        if (qShape.GetDimNum() != 4 || vShape.GetDimNum() != 4) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "q/v", "BSND layout requires 4D tensors [B,T,H,D]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        B = qShape.GetDim(0);
        T = qShape.GetDim(1);
        HK = qShape.GetDim(2);
        K = qShape.GetDim(3);
        if (vShape.GetDim(0) != B || vShape.GetDim(1) != T) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "v", "v batch/token must match q");
            return ACLNN_ERR_PARAM_INVALID;
        }
        HV = vShape.GetDim(2);
        V = vShape.GetDim(3);
        if (!HasViewShape(g, {B, T, HV}) || !HasViewShape(beta, {B, T, HV})) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "g/beta", "BSND requires shape [B, T, HV]");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        if (qShape.GetDimNum() != 4 || vShape.GetDimNum() != 4) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "q/v", "BNSD layout requires 4D tensors [B,H,T,D]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        B = qShape.GetDim(0);
        HK = qShape.GetDim(1);
        T = qShape.GetDim(2);
        K = qShape.GetDim(3);
        if (vShape.GetDim(0) != B || vShape.GetDim(2) != T) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "v", "v batch/token must match q");
            return ACLNN_ERR_PARAM_INVALID;
        }
        HV = vShape.GetDim(1);
        V = vShape.GetDim(3);
        if (!HasViewShape(g, {B, HV, T}) || !HasViewShape(beta, {B, HV, T})) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "g/beta", "BNSD requires shape [B, HV, T]");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    if (!SameViewShape(q, k) || !SameViewShape(v, dO) ||
        !SameViewShape(q, dqOut) || !SameViewShape(k, dkOut) ||
        !SameViewShape(v, dvOut) || !SameViewShape(g, dgOut) ||
        !SameViewShape(beta, dbetaOut)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "q/k/v/do/outputs",
            "input/output shapes are inconsistent");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (K <= 0 || K > static_cast<int64_t>(fgg::kMaxDim) || (K % 16) != 0 ||
        V <= 0 || V > static_cast<int64_t>(fgg::kMaxDim) || (V % 16) != 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            OP_NAME, "K/V",
            std::to_string(K) + "/" + std::to_string(V),
            "multiples of 16 in [16, 128]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (HK <= 0 || HV < HK || (HV % HK) != 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            OP_NAME, "HK/HV",
            std::to_string(HK) + "/" + std::to_string(HV),
            "HK > 0 and HV a positive multiple of HK");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const double effScale = useScaleDefault ? (1.0 / std::sqrt(static_cast<double>(K))) : scale;
    if (!std::isfinite(effScale)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "scale", "scale must be finite");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Varlen metadata handling (cu_seqlens_cpu preferred over cu_seqlens)
    const bool isVarlen = (layoutCode == fgg::kLayoutTND);
    int64_t numSeqs = B;
    const aclTensor *cuTensor = nullptr;
    if (isVarlen) {
        if (cuSeqlensCpuOptional != nullptr) {
            const uint64_t cuLen = cuSeqlensCpuOptional->Size();
            if (cuLen < 2) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "cu_seqlens_cpu", "must have at least 2 elements");
                return ACLNN_ERR_PARAM_INVALID;
            }
            const int64_t *cuData = cuSeqlensCpuOptional->GetData();
            if (cuData[0] != 0 || cuData[cuLen - 1] != T) {
                OP_LOGE_FOR_INVALID_VALUE(
                    OP_NAME, "cu_seqlens_cpu",
                    "start=" + std::to_string(cuData[0]) + ", end=" + std::to_string(cuData[cuLen - 1]),
                    "start=0 and end=T=" + std::to_string(T));
                return ACLNN_ERR_PARAM_INVALID;
            }
            for (uint64_t i = 1; i < cuLen; ++i) {
                if (cuData[i] < cuData[i - 1]) {
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        OP_NAME, "cu_seqlens_cpu", "must be non-decreasing");
                    return ACLNN_ERR_PARAM_INVALID;
                }
            }
            numSeqs = static_cast<int64_t>(cuLen - 1);
            cuTensor = execPtr->ConvertToTensor(cuSeqlensCpuOptional, DataType::DT_INT64);
            if (cuTensor == nullptr) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "cu_seqlens_cpu", "failed to convert host int array to tensor");
                return ACLNN_ERR_INNER_NULLPTR;
            }
            SetNdFormat(cuTensor);
        } else if (cuSeqlensOptional != nullptr) {
            if (cuSeqlensOptional->GetViewShape().GetDimNum() != 1 ||
                cuSeqlensOptional->GetViewShape().GetDim(0) < 2) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "cu_seqlens", "must be 1D with length >= 2");
                return ACLNN_ERR_PARAM_INVALID;
            }
            if (cuSeqlensOptional->GetDataType() != DataType::DT_INT64 &&
                cuSeqlensOptional->GetDataType() != DataType::DT_INT32) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "cu_seqlens", "must have dtype INT64 or INT32");
                return ACLNN_ERR_PARAM_INVALID;
            }
            numSeqs = cuSeqlensOptional->GetViewShape().GetDim(0) - 1;
            cuTensor = cuSeqlensOptional;
            if (EnsureContiguous(cuTensor, execPtr, "cu_seqlens") != ACLNN_SUCCESS ||
                EnsureDtype(cuTensor, DataType::DT_INT64, execPtr, "cu_seqlens") != ACLNN_SUCCESS) {
                return ACLNN_ERR_INNER_NULLPTR;
            }
        } else {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "cu_seqlens/cu_seqlens_cpu",
                "TND layout requires cu_seqlens or cu_seqlens_cpu");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    } else {
        if (cuSeqlensOptional != nullptr || cuSeqlensCpuOptional != nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "cu_seqlens/cu_seqlens_cpu",
                "BSND/BNSD fixed-length layouts do not accept cu_seqlens or cu_seqlens_cpu");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    // Gate parameter validation
    if (useGateInKernel) {
        if (aLogOptional == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "A_log", "use_gate_in_kernel=True requires A_log");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (aLogOptional->GetDataType() != DataType::DT_FLOAT || !HasViewShape(aLogOptional, {HV})) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "A_log", "A_log must be FP32 with shape [HV]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (dALogOutOptional == nullptr || dALogOutOptional->GetDataType() != DataType::DT_FLOAT ||
            !HasViewShape(dALogOutOptional, {HV})) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "dA_log", "dA_log output must be FP32 [HV] when use_gate_in_kernel=True");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (dtBiasOptional != nullptr) {
            if (dtBiasOptional->GetDataType() != DataType::DT_FLOAT || !HasViewShape(dtBiasOptional, {HV})) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "dt_bias", "dt_bias must be FP32 with shape [HV]");
                return ACLNN_ERR_PARAM_INVALID;
            }
            if (dBiasOutOptional == nullptr || dBiasOutOptional->GetDataType() != DataType::DT_FLOAT ||
                !HasViewShape(dBiasOutOptional, {HV})) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "dBias", "dBias output must be FP32 [HV] when dt_bias is provided");
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    } else {
        if (aLogOptional != nullptr || dtBiasOptional != nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "A_log/dt_bias",
                "A_log and dt_bias must be None when use_gate_in_kernel=False");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    // State validation
    if (initialStateOptional != nullptr) {
        if (initialStateOptional->GetDataType() != DataType::DT_FLOAT ||
            !HasViewShape(initialStateOptional, {numSeqs, HV, K, V})) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "initial_state", "must be FP32 with shape [Nseq, HV, K, V]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (dh0OutOptional == nullptr || dh0OutOptional->GetDataType() != DataType::DT_FLOAT ||
            !HasViewShape(dh0OutOptional, {numSeqs, HV, K, V})) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "dh0", "dh0 output must be FP32 [Nseq, HV, K, V] when initial_state is provided");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (dhtOptional != nullptr) {
        if (dhtOptional->GetDataType() != DataType::DT_FLOAT ||
            !HasViewShape(dhtOptional, {numSeqs, HV, K, V})) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "dht", "must be FP32 with shape [Nseq, HV, K, V]");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    // Optional Akk / Aqk validation
    auto checkCacheMat = [&](const aclTensor *mat, const char *name) -> aclnnStatus {
        if (mat == nullptr) {
            return ACLNN_SUCCESS;
        }
        if (!IsBf16OrFp32(mat->GetDataType())) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, name, "must be BF16 or FP32");
            return ACLNN_ERR_PARAM_INVALID;
        }
        const bool ok = isVarlen ? HasViewShape(mat, {HV, T, 32}) : HasViewShape(mat, {B, HV, T, 32});
        if (!ok) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, name, isVarlen ? "TND requires shape [HV, T, 32]" : "requires shape [B, HV, T, 32]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        return ACLNN_SUCCESS;
    };
    if (checkCacheMat(aqkOptional, "Aqk") != ACLNN_SUCCESS ||
        checkCacheMat(akkOptional, "Akk") != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    // disable_recompute validation
    if (disableRecompute) {
        if (chunkStatesOptional == nullptr || vNewOptional == nullptr ||
            qgOptional == nullptr || kgOptional == nullptr ||
            gCumsumOptional == nullptr || betaSigmoidOptional == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "disable_recompute",
                "disable_recompute=True requires chunk_states, v_new, qg, kg, g_cumsum, beta_sigmoid");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (useQkL2normInKernel && (qRstdOptional == nullptr || kRstdOptional == nullptr)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "q_rstd/k_rstd",
                "disable_recompute=True with use_qk_l2norm_in_kernel=True requires q_rstd and k_rstd");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (!SameViewShape(qgOptional, q) || !SameViewShape(kgOptional, k) ||
            !SameViewShape(vNewOptional, v) || !SameViewShape(gCumsumOptional, g) ||
            !SameViewShape(betaSigmoidOptional, beta)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "cache tensors", "qg/kg/v_new/g_cumsum/beta_sigmoid shapes mismatch inputs");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (useQkL2normInKernel) {
            const bool qrOk = isVarlen ? HasViewShape(qRstdOptional, {HK, T}) : HasViewShape(qRstdOptional, {B, HK, T});
            const bool krOk = isVarlen ? HasViewShape(kRstdOptional, {HK, T}) : HasViewShape(kRstdOptional, {B, HK, T});
            if (!qrOk || !krOk || qRstdOptional->GetDataType() != DataType::DT_FLOAT ||
                kRstdOptional->GetDataType() != DataType::DT_FLOAT) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "q_rstd/k_rstd", "must be FP32 with shape [HK,T] (TND) or [B,HK,T]");
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
        if (!IsBf16OrFp32(chunkStatesOptional->GetDataType())) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "chunk_states", "must be BF16 or FP32");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    // Extract q/k/v view offsets and strides directly (supporting arbitrary non-contiguous views, zero copy!)
    int64_t qkvStrideVals[15] = {0};
    if (!ExtractQkvStrides(q, layoutCode, qkvStrideVals + 0) ||
        !ExtractQkvStrides(k, layoutCode, qkvStrideVals + 5) ||
        !ExtractQkvStrides(v, layoutCode, qkvStrideVals + 10)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "q/k/v", "negative view offset or stride is not supported");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const aclIntArray *strideArr = execPtr->AllocIntArray(qkvStrideVals, 15);
    const aclTensor *qkvStridesTensor =
        strideArr ? execPtr->ConvertToTensor(strideArr, DataType::DT_INT64) : nullptr;
    if (qkvStridesTensor == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "qkv_strides", "failed to build stride tensor");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    SetNdFormat(qkvStridesTensor);

    // Ensure non-qkv tensors are contiguous and normalized to L0 dtypes
    const aclTensor *gIn = g;
    const aclTensor *betaIn = beta;
    const aclTensor *dOIn = dO;
    const aclTensor *dhtIn = dhtOptional;
    const aclTensor *aqkIn = aqkOptional;
    const aclTensor *akkIn = akkOptional;
    const aclTensor *initIn = initialStateOptional;
    const aclTensor *csIn = chunkStatesOptional;
    const aclTensor *vNewIn = vNewOptional;
    const aclTensor *qgIn = qgOptional;
    const aclTensor *kgIn = kgOptional;
    const aclTensor *gCsIn = gCumsumOptional;
    const aclTensor *qRstdIn = qRstdOptional;
    const aclTensor *kRstdIn = kRstdOptional;
    const aclTensor *bSigIn = betaSigmoidOptional;
    const aclTensor *aLogIn = aLogOptional;
    const aclTensor *dtBiasIn = dtBiasOptional;

    if (EnsureContiguous(gIn, execPtr, "g") != ACLNN_SUCCESS ||
        EnsureContiguous(betaIn, execPtr, "beta") != ACLNN_SUCCESS ||
        EnsureContiguous(dOIn, execPtr, "do") != ACLNN_SUCCESS ||
        EnsureContiguous(dhtIn, execPtr, "dht") != ACLNN_SUCCESS ||
        EnsureContiguous(aqkIn, execPtr, "Aqk") != ACLNN_SUCCESS ||
        EnsureContiguous(akkIn, execPtr, "Akk") != ACLNN_SUCCESS ||
        EnsureContiguous(initIn, execPtr, "initial_state") != ACLNN_SUCCESS ||
        EnsureContiguous(csIn, execPtr, "chunk_states") != ACLNN_SUCCESS ||
        EnsureContiguous(vNewIn, execPtr, "v_new") != ACLNN_SUCCESS ||
        EnsureContiguous(qgIn, execPtr, "qg") != ACLNN_SUCCESS ||
        EnsureContiguous(kgIn, execPtr, "kg") != ACLNN_SUCCESS ||
        EnsureContiguous(gCsIn, execPtr, "g_cumsum") != ACLNN_SUCCESS ||
        EnsureContiguous(qRstdIn, execPtr, "q_rstd") != ACLNN_SUCCESS ||
        EnsureContiguous(kRstdIn, execPtr, "k_rstd") != ACLNN_SUCCESS ||
        EnsureContiguous(bSigIn, execPtr, "beta_sigmoid") != ACLNN_SUCCESS ||
        EnsureContiguous(aLogIn, execPtr, "A_log") != ACLNN_SUCCESS ||
        EnsureContiguous(dtBiasIn, execPtr, "dt_bias") != ACLNN_SUCCESS) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    if (EnsureDtype(aqkIn, DataType::DT_BF16, execPtr, "Aqk") != ACLNN_SUCCESS ||
        EnsureDtype(akkIn, DataType::DT_BF16, execPtr, "Akk") != ACLNN_SUCCESS ||
        EnsureDtype(csIn, DataType::DT_FLOAT, execPtr, "chunk_states") != ACLNN_SUCCESS ||
        EnsureDtype(bSigIn, DataType::DT_FLOAT, execPtr, "beta_sigmoid") != ACLNN_SUCCESS ||
        EnsureDtype(gCsIn, DataType::DT_FLOAT, execPtr, "g_cumsum") != ACLNN_SUCCESS) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    // Build bitflags
    uint64_t flags = 0;
    if (useQkL2normInKernel)    flags |= fgg::kFlagUseQkL2norm;
    if (useGateInKernel)        flags |= fgg::kFlagUseGate;
    if (useBetaSigmoidInKernel) flags |= fgg::kFlagUseBetaSigmoid;
    if (allowNegEigval)         flags |= fgg::kFlagAllowNegEigval;
    if (disableRecompute)       flags |= fgg::kFlagDisableRecompute;
    if (dhtIn != nullptr)       flags |= fgg::kFlagHasDht;
    if (aqkIn != nullptr)       flags |= fgg::kFlagHasAqk;
    if (akkIn != nullptr)       flags |= fgg::kFlagHasAkk;
    if (initIn != nullptr)      flags |= fgg::kFlagHasInitState;
    if (aLogIn != nullptr)      flags |= fgg::kFlagHasALog;
    if (dtBiasIn != nullptr)    flags |= fgg::kFlagHasDtBias;
    if (isVarlen)               flags |= fgg::kFlagIsVarlen;

    const aclTensor *dh0L0 = dh0OutOptional;
    const aclTensor *dALogL0 = dALogOutOptional;
    const aclTensor *dBiasL0 = dBiasOutOptional;
    auto allocDummyFp32 = [&]() -> const aclTensor * {
        return execPtr->AllocTensor(MakeShape({1}), DataType::DT_FLOAT, Format::FORMAT_ND);
    };
    if (initIn != nullptr && dh0L0 != nullptr) {
        flags |= fgg::kFlagOutDh0;
    } else {
        dh0L0 = allocDummyFp32();
    }
    if (useGateInKernel && aLogIn != nullptr && dALogL0 != nullptr) {
        flags |= fgg::kFlagOutDALog;
    } else {
        dALogL0 = allocDummyFp32();
    }
    if (useGateInKernel && dtBiasIn != nullptr && dBiasL0 != nullptr) {
        flags |= fgg::kFlagOutDBias;
    } else {
        dBiasL0 = allocDummyFp32();
    }
    if (dh0L0 == nullptr || dALogL0 == nullptr || dBiasL0 == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "outputs", "placeholder allocation failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }

    const aclnnStatus launchRet = l0op::FlashGdnGrad(
        q, k, v, gIn, betaIn, dOIn,
        dhtIn, aqkIn, akkIn, initIn, csIn, vNewIn, qgIn, kgIn,
        gCsIn, qRstdIn, kRstdIn, bSigIn, aLogIn, dtBiasIn,
        cuTensor, qkvStridesTensor,
        static_cast<float>(effScale), static_cast<int64_t>(flags),
        static_cast<int64_t>(layoutCode),
        dqOut, dkOut, dvOut, dh0L0, dgOut, dbetaOut, dALogL0, dBiasL0,
        execPtr);
    if (launchRet != ACLNN_SUCCESS) {
        return launchRet;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnFlashGdnGrad(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFlashGdnGrad);
    const aclnnStatus runRet = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (runRet != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "executor", "executor execution failed");
        return runRet;
    }
    return ACLNN_SUCCESS;
}
