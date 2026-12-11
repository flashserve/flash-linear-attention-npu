/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "op_common/log/log.h"
#include "graph/utils/type_utils.h"
#include "aclnn_chunk_gated_delta_rule_fwd_h.h"
#include "chunk_gated_delta_rule_fwd_h.h"
#include <algorithm>
#include <dlfcn.h>
#include <new>
#include <vector>

#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transpose.h"
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"


using namespace op;

static constexpr const char *OP_NAME = "aclnnChunkGatedDeltaRuleFwdH";

#ifdef __cplusplus
extern "C" {
#endif

struct ChunkGatedDeltaRuleFwdHParams {
    const aclTensor *k = nullptr;
    const aclTensor *w = nullptr;
    const aclTensor *u = nullptr;
    const aclTensor *gOptional = nullptr;
    const aclTensor *gkOptional = nullptr;
    const aclTensor *initialStateOptional = nullptr;
    bool outputFinalState = false;
    int64_t chunkSize = 64;
    const aclIntArray *cuSeqlensOptional = nullptr;
    const aclIntArray *chunkIndicesOptional = nullptr;
    bool stateVFirst = false;
    const aclTensor *hOut = nullptr;
    const aclTensor *vNewOut = nullptr;
    const aclTensor *finalStateOut = nullptr;
};

static op::Shape MakeShape(std::initializer_list<int64_t> dims)
{
    op::Shape shape;
    for (int64_t dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

static op::Shape SwapLastTwo(const op::Shape &input)
{
    op::Shape output;
    const size_t rank = input.GetDimNum();
    for (size_t idx = 0; idx < rank; ++idx) {
        if (idx + 2 == rank) {
            output.AppendDim(input.GetDim(rank - 1));
        } else if (idx + 1 == rank) {
            output.AppendDim(input.GetDim(rank - 2));
        } else {
            output.AppendDim(input.GetDim(idx));
        }
    }
    return output;
}

static const aclTensor *TransposeLastTwo(const aclTensor *input, aclOpExecutor *executor)
{
    const size_t rank = input->GetViewShape().GetDimNum();
    std::vector<int64_t> perm(rank);
    for (size_t idx = 0; idx < rank; ++idx) {
        perm[idx] = static_cast<int64_t>(idx);
    }
    std::swap(perm[rank - 2], perm[rank - 1]);
    const aclIntArray *permArray = executor->AllocIntArray(perm.data(), perm.size());
    if (!(permArray != nullptr)) {
        return nullptr;
    }
    return l0op::Transpose(input, permArray, executor);
}

static aclnnStatus CheckNotNull(ChunkGatedDeltaRuleFwdHParams params)
{
    if (params.k == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "k");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (params.w == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "w");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (params.u == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "u");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    if (params.hOut == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "hOut");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (params.vNewOut == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "vNewOut");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckFormat(ChunkGatedDeltaRuleFwdHParams params)
{
    return ACLNN_SUCCESS;
}

static int64_t CountChunks(const aclIntArray *cuSeqlens, int64_t seqlen, int64_t chunkSize)
{
    if (cuSeqlens == nullptr) {
        return (seqlen + chunkSize - 1) / chunkSize;
    }
    int64_t totalChunks = 0;
    for (size_t seq = 0; seq + 1 < cuSeqlens->Size(); ++seq) {
        const int64_t length = (*cuSeqlens)[seq + 1] - (*cuSeqlens)[seq];
        totalChunks += (length + chunkSize - 1) / chunkSize;
    }
    return totalChunks;
}

static aclnnStatus CheckShape(ChunkGatedDeltaRuleFwdHParams params)
{
    auto kShape = params.k->GetViewShape();
    auto wShape = params.w->GetViewShape();
    auto uShape = params.u->GetViewShape();
    if (!(kShape.GetDimNum() == 4 && wShape.GetDimNum() == 4 && uShape.GetDimNum() == 4)) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            OP_NAME, "k,w,u",
            std::to_string(kShape.GetDimNum()) + "," + std::to_string(wShape.GetDimNum()) + "," +
                std::to_string(uShape.GetDimNum()),
            "k, w and u must be rank-4 BNSD tensors");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(kShape.GetDim(0) == wShape.GetDim(0) && kShape.GetDim(0) == uShape.GetDim(0) &&
          wShape.GetDim(1) == uShape.GetDim(1) && kShape.GetDim(2) == wShape.GetDim(2) &&
          kShape.GetDim(2) == uShape.GetDim(2) && kShape.GetDim(3) == wShape.GetDim(3))) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            OP_NAME, "k,w,u",
            "k=[" + std::to_string(kShape.GetDim(0)) + "," + std::to_string(kShape.GetDim(1)) + "," +
                std::to_string(kShape.GetDim(2)) + "," + std::to_string(kShape.GetDim(3)) + "]",
            "k/w/u must agree on B and T, w/u on HV, and k/w on K");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(uShape.GetDim(1) >= kShape.GetDim(1) && uShape.GetDim(1) % kShape.GetDim(1) == 0)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            OP_NAME, "H,HV", std::to_string(kShape.GetDim(1)) + "," + std::to_string(uShape.GetDim(1)),
            "u HV must be >= k H and divisible by H");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.gOptional != nullptr) {
        auto gShape = params.gOptional->GetViewShape();
        if (!(gShape.GetDimNum() == 3 && gShape.GetDim(0) == uShape.GetDim(0) &&
              gShape.GetDim(1) == uShape.GetDim(1) && gShape.GetDim(2) == uShape.GetDim(2))) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                OP_NAME, "g", "rank=" + std::to_string(gShape.GetDimNum()),
                "g must have shape [B, HV, T]");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const int64_t batch = kShape.GetDim(0);
    const int64_t hv = uShape.GetDim(1);
    const int64_t kDim = kShape.GetDim(3);
    const int64_t vDim = uShape.GetDim(3);
    const int64_t seqNum = params.cuSeqlensOptional == nullptr
                               ? batch
                               : static_cast<int64_t>(params.cuSeqlensOptional->Size()) - 1;
    auto hShape = params.hOut->GetViewShape();
    const int64_t chunks = CountChunks(params.cuSeqlensOptional, kShape.GetDim(2), params.chunkSize);
    if (!(hShape.GetDimNum() == 5 && hShape.GetDim(0) == batch && hShape.GetDim(1) == chunks &&
          hShape.GetDim(2) == hv)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            OP_NAME, "hOut",
            "rank=" + std::to_string(hShape.GetDimNum()) + ",[" + std::to_string(hShape.GetDim(0)) + "," +
                std::to_string(hShape.GetDim(1)) + "," + std::to_string(hShape.GetDim(2)) + ",...]",
            "[B,NT,HV,K,V] with NT=" + std::to_string(chunks));
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t hK = hShape.GetDim(params.stateVFirst ? 4 : 3);
    const int64_t hV = hShape.GetDim(params.stateVFirst ? 3 : 4);
    if (!(hK == kDim && hV == vDim)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            OP_NAME, "hOut.K,hOut.V", std::to_string(hK) + "," + std::to_string(hV),
            "hOut state dims must be [K,V] when stateVFirst=false, [V,K] otherwise");
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto vNewShape = params.vNewOut->GetViewShape();
    if (!(vNewShape.GetDimNum() == 4 && vNewShape.GetDim(0) == batch &&
          vNewShape.GetDim(1) == hv && vNewShape.GetDim(2) == kShape.GetDim(2) &&
          vNewShape.GetDim(3) == vDim)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            OP_NAME, "vNewOut", "rank=" + std::to_string(vNewShape.GetDimNum()),
            "vNewOut must have shape [B, HV, T, V]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const aclTensor *states[] = {params.initialStateOptional, params.finalStateOut};
    const char *stateNames[] = {"initialStateOptional", "finalStateOut"};
    for (size_t idx = 0; idx < 2; ++idx) {
        if (states[idx] == nullptr) {
            continue;
        }
        auto stateShape = states[idx]->GetViewShape();
        if (stateShape.GetDimNum() != 4) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                OP_NAME, stateNames[idx], std::to_string(stateShape.GetDimNum()),
                std::string(stateNames[idx]) + " must be rank 4");
            return ACLNN_ERR_PARAM_INVALID;
        }
        const int64_t stateK = params.stateVFirst ? stateShape.GetDim(3) : stateShape.GetDim(2);
        const int64_t stateV = params.stateVFirst ? stateShape.GetDim(2) : stateShape.GetDim(3);
        if (!(stateShape.GetDim(0) == seqNum && stateShape.GetDim(1) == hv &&
              stateK == kDim && stateV == vDim)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                OP_NAME, stateNames[idx],
                "[" + std::to_string(stateShape.GetDim(0)) + "," + std::to_string(stateShape.GetDim(1)) + "," +
                    std::to_string(stateK) + "," + std::to_string(stateV) + "]",
                std::string(stateNames[idx]) + " must be [N,HV,K,V] when stateVFirst=false, [N,HV,V,K] otherwise");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDtype(ChunkGatedDeltaRuleFwdHParams params)
{
    auto inputDtype = params.k->GetDataType();
    const bool fp32 = inputDtype == DataType::DT_FLOAT;
    if (!(inputDtype == DataType::DT_FLOAT16 || inputDtype == DataType::DT_BF16 || fp32)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            OP_NAME, "k", ge::TypeUtils::DataTypeToSerialString(inputDtype),
            "k dtype must be float16, bfloat16 or float32");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (fp32 && (GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_2201 ||
                 params.chunkSize != 64 || params.k->GetViewShape().GetDim(3) != 128 ||
                 params.u->GetViewShape().GetDim(3) != 128 || params.gkOptional != nullptr ||
                 (params.initialStateOptional != nullptr &&
                  params.initialStateOptional->GetDataType() != DataType::DT_FLOAT))) {
        const auto actual = "chunkSize=" + std::to_string(params.chunkSize) +
            ", K=" + std::to_string(params.k->GetViewShape().GetDim(3)) +
            ", V=" + std::to_string(params.u->GetViewShape().GetDim(3)) +
            ", hasGk=" + std::to_string(params.gkOptional != nullptr) +
            ", initialState dtype=" + (params.initialStateOptional == nullptr ? std::string("none") :
                ge::TypeUtils::DataTypeToSerialString(params.initialStateOptional->GetDataType())) +
            ", arch=" + std::to_string(static_cast<int>(GetCurrentPlatformInfo().GetCurNpuArch()));
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "FP32 configuration", actual,
            "requires A2/A3, chunkSize=64, K=V=128, scalar g and FP32 initial state if supplied");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(params.w->GetDataType() == inputDtype && params.u->GetDataType() == inputDtype)) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            OP_NAME, "k,w,u",
            std::string("k=") + ge::TypeUtils::DataTypeToSerialString(inputDtype) +
                ",w=" + ge::TypeUtils::DataTypeToSerialString(params.w->GetDataType()) +
                ",u=" + ge::TypeUtils::DataTypeToSerialString(params.u->GetDataType()),
            "k, w and u must have the same dtype");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(params.hOut->GetDataType() == inputDtype && params.vNewOut->GetDataType() == inputDtype)) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            OP_NAME, "hOut,vNewOut",
            std::string("hOut=") + ge::TypeUtils::DataTypeToSerialString(params.hOut->GetDataType()) +
                ",vNewOut=" + ge::TypeUtils::DataTypeToSerialString(params.vNewOut->GetDataType()),
            "hOut and vNewOut dtype must match k, w and u");
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto gateDtype = params.gOptional != nullptr ? params.gOptional->GetDataType() : params.gkOptional->GetDataType();
    if (!(gateDtype == DataType::DT_FLOAT || gateDtype == inputDtype)) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            OP_NAME, "g/gk", ge::TypeUtils::DataTypeToSerialString(gateDtype),
            std::string("g/gk dtype must be float32 or match k dtype ") +
                ge::TypeUtils::DataTypeToSerialString(inputDtype));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.gOptional != nullptr && params.gkOptional != nullptr) {
        if (params.gOptional->GetDataType() != params.gkOptional->GetDataType()) {
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                OP_NAME, "g,gk",
                std::string("g=") + ge::TypeUtils::DataTypeToSerialString(params.gOptional->GetDataType()) +
                    ",gk=" + ge::TypeUtils::DataTypeToSerialString(params.gkOptional->GetDataType()),
                "g and gk must have the same dtype when both are provided");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (params.outputFinalState) {
        if (params.finalStateOut == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "finalStateOut");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        auto stateDtype = params.initialStateOptional != nullptr ? params.initialStateOptional->GetDataType()
                                                                : DataType::DT_FLOAT;
        if (params.finalStateOut->GetDataType() != stateDtype) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                OP_NAME, "finalStateOut",
                ge::TypeUtils::DataTypeToSerialString(params.finalStateOut->GetDataType()),
                "finalStateOut dtype must match initial state, or be float32 when initial state is absent");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus DataContiguous(const aclTensor *&tensor, aclOpExecutor *executor)
{
    tensor = l0op::Contiguous(tensor, executor);
    if (!(tensor != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: tensor != nullptr failed", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus ParamsDataContiguous(ChunkGatedDeltaRuleFwdHParams &params, aclOpExecutor *executorPtr)
{
    if (!(DataContiguous(params.k, executorPtr) == ACLNN_SUCCESS)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: Contiguous k failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.w, executorPtr) == ACLNN_SUCCESS)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: Contiguous w failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(DataContiguous(params.u, executorPtr) == ACLNN_SUCCESS)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: Contiguous u failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (params.gOptional != nullptr) {
        if (!(DataContiguous(params.gOptional, executorPtr) == ACLNN_SUCCESS)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: Contiguous gOptional failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    }
    if (params.gkOptional != nullptr) {
        if (!(DataContiguous(params.gkOptional, executorPtr) == ACLNN_SUCCESS)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: Contiguous gkOptional failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    }
    if (params.initialStateOptional != nullptr) {
        if (!(DataContiguous(params.initialStateOptional, executorPtr) == ACLNN_SUCCESS)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: Contiguous initialStateOptional failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus CheckGateOptionalNonNull(const ChunkGatedDeltaRuleFwdHParams &params)
{
    if (params.gOptional == nullptr && params.gkOptional == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "g,gk", "either g or gk must be provided");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckGkParams(const ChunkGatedDeltaRuleFwdHParams &params)
{
    if (params.gkOptional != nullptr) {
        auto gkShape = params.gkOptional->GetViewShape();
        if (gkShape.GetDimNum() != 4) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                OP_NAME, "gk", std::to_string(gkShape.GetDimNum()),
                "gk must have rank 4 when provided");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (gkShape.GetDim(3) != params.k->GetViewShape().GetDim(3)) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                OP_NAME, "gk.K,k.K",
                std::to_string(gkShape.GetDim(3)) + "," + std::to_string(params.k->GetViewShape().GetDim(3)),
                "gk.shape[3] (K) must match k.shape[3] (K)");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (gkShape.GetDim(2) != params.k->GetViewShape().GetDim(2)) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                OP_NAME, "gk.T,k.T",
                std::to_string(gkShape.GetDim(2)) + "," + std::to_string(params.k->GetViewShape().GetDim(2)),
                "gk.shape[2] (T) must match k.shape[2] (T)");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (gkShape.GetDim(1) != params.u->GetViewShape().GetDim(1)) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                OP_NAME, "gk.HV,u.HV",
                std::to_string(gkShape.GetDim(1)) + "," + std::to_string(params.u->GetViewShape().GetDim(1)),
                "gk.shape[1] (HV) must match u.shape[1] (HV)");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (gkShape.GetDim(0) != params.k->GetViewShape().GetDim(0)) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                OP_NAME, "gk.B,k.B",
                std::to_string(gkShape.GetDim(0)) + "," + std::to_string(params.k->GetViewShape().GetDim(0)),
                "gk.shape[0] (B) must match k.shape[0] (B)");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (params.gOptional != nullptr) {
            if (params.gkOptional->GetDataType() != params.gOptional->GetDataType()) {
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    OP_NAME, "gk,g",
                    std::string("gk=") + ge::TypeUtils::DataTypeToSerialString(params.gkOptional->GetDataType()) +
                        ",g=" + ge::TypeUtils::DataTypeToSerialString(params.gOptional->GetDataType()),
                    "gk.dtype must match g.dtype when both are provided");
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckVariableLength(const ChunkGatedDeltaRuleFwdHParams &params)
{
    if (params.cuSeqlensOptional == nullptr) {
        if (params.chunkIndicesOptional != nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME, "chunkIndicesOptional", "chunkIndicesOptional requires cuSeqlensOptional");
            return ACLNN_ERR_PARAM_INVALID;
        }
        return ACLNN_SUCCESS;
    }

    const auto kShape = params.k->GetViewShape();
    const int64_t seqNum = static_cast<int64_t>(params.cuSeqlensOptional->Size()) - 1;
    if (seqNum < 1) {
        OP_LOGE_FOR_INVALID_LISTSIZE(
            OP_NAME, "cuSeqlensOptional", std::to_string(params.cuSeqlensOptional->Size()), ">= 2");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if ((*params.cuSeqlensOptional)[0] != 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            OP_NAME, "cuSeqlensOptional[0]", std::to_string((*params.cuSeqlensOptional)[0]), "0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if ((*params.cuSeqlensOptional)[seqNum] != kShape.GetDim(2)) {
        OP_LOGE_FOR_INVALID_VALUE(
            OP_NAME, "cuSeqlensOptional[last]", std::to_string((*params.cuSeqlensOptional)[seqNum]),
            std::to_string(kShape.GetDim(2)));
        return ACLNN_ERR_PARAM_INVALID;
    }
    // 与 ChunkFwdH 保持同一准入口径：非递减，允许相等项表示零长度序列。
    for (int64_t seq = 0; seq < seqNum; ++seq) {
        if ((*params.cuSeqlensOptional)[seq] > (*params.cuSeqlensOptional)[seq + 1]) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                OP_NAME, "cuSeqlensOptional[seq],cuSeqlensOptional[seq+1]",
                std::to_string((*params.cuSeqlensOptional)[seq]) + "," +
                    std::to_string((*params.cuSeqlensOptional)[seq + 1]),
                "cuSeqlensOptional must be non-decreasing");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    if (params.chunkIndicesOptional == nullptr) {
        return ACLNN_SUCCESS;
    }
    const int64_t totalChunks =
        CountChunks(params.cuSeqlensOptional, kShape.GetDim(2), params.chunkSize);
    if (params.chunkIndicesOptional->Size() != static_cast<size_t>(totalChunks) * 2) {
        OP_LOGE_FOR_INVALID_LISTSIZE(
            OP_NAME, "chunkIndicesOptional", std::to_string(params.chunkIndicesOptional->Size()),
            std::to_string(static_cast<size_t>(totalChunks) * 2));
        return ACLNN_ERR_PARAM_INVALID;
    }
    int64_t offset = 0;
    for (int64_t seq = 0; seq < seqNum; ++seq) {
        const int64_t length =
            (*params.cuSeqlensOptional)[seq + 1] - (*params.cuSeqlensOptional)[seq];
        const int64_t chunks = (length + params.chunkSize - 1) / params.chunkSize;
        for (int64_t chunk = 0; chunk < chunks; ++chunk) {
            if ((*params.chunkIndicesOptional)[offset] != seq ||
                (*params.chunkIndicesOptional)[offset + 1] != chunk) {
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "chunkIndicesOptional[offset],chunkIndicesOptional[offset+1]",
                    std::to_string((*params.chunkIndicesOptional)[offset]) + "," +
                        std::to_string((*params.chunkIndicesOptional)[offset + 1]),
                    "chunkIndicesOptional must use canonical sequence-major chunk order");
                return ACLNN_ERR_PARAM_INVALID;
            }
            offset += 2;
        }
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParams(ChunkGatedDeltaRuleFwdHParams params)
{
    {
        const aclnnStatus checkStatus = CheckNotNull(params);
        if (checkStatus != ACLNN_SUCCESS) {
            return checkStatus;
        }
    };
    if (!(params.chunkSize == 64 || params.chunkSize == 128)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            OP_NAME, "chunkSize", std::to_string(params.chunkSize), "chunkSize must be 64 or 128");
        return ACLNN_ERR_PARAM_INVALID;
    }
    {
        const aclnnStatus checkStatus = CheckGateOptionalNonNull(params);
        if (checkStatus != ACLNN_SUCCESS) {
            return checkStatus;
        }
    };
    {
        const aclnnStatus checkStatus = CheckGkParams(params);
        if (checkStatus != ACLNN_SUCCESS) {
            return checkStatus;
        }
    };
    {
        const aclnnStatus checkStatus = CheckFormat(params);
        if (checkStatus != ACLNN_SUCCESS) {
            return checkStatus;
        }
    };
    {
        const aclnnStatus checkStatus = CheckShape(params);
        if (checkStatus != ACLNN_SUCCESS) {
            return checkStatus;
        }
    };
    {
        const aclnnStatus checkStatus = CheckDtype(params);
        if (checkStatus != ACLNN_SUCCESS) {
            return checkStatus;
        }
    };
    {
        const aclnnStatus checkStatus = CheckVariableLength(params);
        if (checkStatus != ACLNN_SUCCESS) {
            return checkStatus;
        }
    };
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnChunkGatedDeltaRuleFwdHGetWorkspaceSize(
    const aclTensor *k,
    const aclTensor *w,
    const aclTensor *u,
    const aclTensor *gOptional,
    const aclTensor *gkOptional,
    const aclTensor *initialStateOptional,
    bool outputFinalState,
    int64_t chunkSize,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    bool stateVFirst,
    const aclTensor *hOut,
    const aclTensor *vNewOut,
    const aclTensor *finalStateOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    ChunkGatedDeltaRuleFwdHParams params{k,
                                         w,
                                         u,
                                         gOptional,
                                         gkOptional,
                                         initialStateOptional,
                                         outputFinalState,
                                         chunkSize,
                                         cuSeqlensOptional,
                                         chunkIndicesOptional,
                                         stateVFirst,
                                         hOut,
                                         vNewOut,
                                         finalStateOut};
    // Standard syntax, Check parameters.
    if (workspaceSize == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    L2_DFX_PHASE_1(aclnnChunkGatedDeltaRuleFwdH,
                   DFX_IN(k, w, u, gOptional, gkOptional, initialStateOptional, outputFinalState, chunkSize,
                          cuSeqlensOptional, chunkIndicesOptional, stateVFirst),
                   DFX_OUT(hOut, vNewOut, finalStateOut));
    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME,
                           "%s: CREATE_EXECUTOR returned nullptr; propagate the resource first error.", __func__);
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto executorPtr = uniqueExecutor.get();
    auto ret = CheckParams(params);
    if (!(ret == ACLNN_SUCCESS)) {
        return ret;
    }
    const aclnnStatus contigParams = ParamsDataContiguous(params, executorPtr);
    if (contigParams != ACLNN_SUCCESS) {
        return contigParams;
    }
    const auto kShape = params.k->GetViewShape();
    const auto uShape = params.u->GetViewShape();
    const int64_t seqNum = params.cuSeqlensOptional == nullptr
                               ? kShape.GetDim(0)
                               : static_cast<int64_t>(params.cuSeqlensOptional->Size()) - 1;
    const aclTensor *initialStateCompute = params.initialStateOptional;
    const aclTensor *hCompute = params.hOut;
    const aclTensor *finalStateCompute = params.finalStateOut;
    if (params.stateVFirst && initialStateCompute != nullptr) {
        initialStateCompute = TransposeLastTwo(initialStateCompute, executorPtr);
        if (!(initialStateCompute != nullptr)) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: initialStateCompute != nullptr failed", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    if (params.stateVFirst) {
        hCompute = executorPtr->AllocTensor(
            SwapLastTwo(params.hOut->GetViewShape()), params.hOut->GetDataType(), Format::FORMAT_ND);
        if (!(hCompute != nullptr)) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: hCompute != nullptr failed", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    if (!params.outputFinalState) {
        const DataType stateType = initialStateCompute == nullptr
                                       ? DataType::DT_FLOAT
                                       : initialStateCompute->GetDataType();
        finalStateCompute = executorPtr->AllocTensor(
            MakeShape({seqNum, uShape.GetDim(1), kShape.GetDim(3), uShape.GetDim(3)}),
            stateType, Format::FORMAT_ND);
    } else if (params.stateVFirst) {
        finalStateCompute = executorPtr->AllocTensor(
            SwapLastTwo(params.finalStateOut->GetViewShape()),
            params.finalStateOut->GetDataType(), Format::FORMAT_ND);
    }
    if (!(finalStateCompute != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: finalStateCompute != nullptr failed", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    auto result = l0op::ChunkGatedDeltaRuleFwdH(
        params.k, params.w, params.u, params.gOptional, params.gkOptional, initialStateCompute,
        params.cuSeqlensOptional, params.chunkIndicesOptional, params.outputFinalState, params.chunkSize,
        hCompute, params.vNewOut, finalStateCompute, executorPtr);
    if (!(result[0] != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(
            OP_NAME, "%s: operator returned no output; see the preceding tiling/impl error for the root cause",
            __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    const aclTensor *hResult = result[0];
    if (params.stateVFirst) {
        hResult = TransposeLastTwo(hResult, executorPtr);
        if (!(hResult != nullptr)) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: hResult != nullptr failed", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    auto viewCopyResult0 = l0op::ViewCopy(hResult, params.hOut, executorPtr);
    if (!(viewCopyResult0 != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: viewCopyResult0 != nullptr failed", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    auto viewCopyResult1 = l0op::ViewCopy(result[1], params.vNewOut, executorPtr);
    if (!(viewCopyResult1 != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: viewCopyResult1 != nullptr failed", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (outputFinalState && params.finalStateOut != nullptr) {
        const aclTensor *finalStateResult = result[2];
        if (params.stateVFirst) {
            finalStateResult = TransposeLastTwo(finalStateResult, executorPtr);
            if (!(finalStateResult != nullptr)) {
                OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: finalStateResult != nullptr failed", __func__);
                return ACLNN_ERR_INNER_NULLPTR;
            }
        }
        auto viewCopyResult2 = l0op::ViewCopy(finalStateResult, params.finalStateOut, executorPtr);
        if (!(viewCopyResult2 != nullptr)) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: viewCopyResult2 != nullptr failed", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }

    // Standard syntax, get the size of workspace needed during computation.
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}


aclnnStatus aclnnChunkGatedDeltaRuleFwdH(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnChunkGatedDeltaRuleFwdH);
    const aclnnStatus runRet = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (runRet != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: operator launch failed, rc=%d", __func__,
                               static_cast<int>(runRet));
        return runRet;
    }
    return ACLNN_SUCCESS;
}


#ifdef __cplusplus
}
#endif
