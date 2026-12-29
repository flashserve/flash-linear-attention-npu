/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file recurrent_gdn2_tiling.cpp
 * \brief Host tiling for `recurrent_gdn2`.
 */
#include "recurrent_gdn2_tiling.h"

#include "tiling_base/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "platform/platform_infos_def.h"
#include "err/ops_err.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/recurrent_gdn2_tiling_key.h"

#include <cmath>
#include <limits>
#include <string>

namespace optiling {

REGISTER_OPS_TILING_TEMPLATE(RecurrentGdn2, RecurrentGdn2Tiling, 0);

namespace {
constexpr size_t QUERY_INDEX = 0;
constexpr size_t KEY_INDEX = 1;
constexpr size_t VALUE_INDEX = 2;
constexpr size_t G_INDEX = 3;
constexpr size_t B_INDEX = 4;
constexpr size_t W_INDEX = 5;
constexpr size_t STATE_INDEX = 6;
constexpr size_t CU_INDEX = 7;
constexpr size_t SIDX_INDEX = 8;
constexpr size_t ALOG_INDEX = 9;
constexpr size_t DTBIAS_INDEX = 10;
constexpr size_t ACCEPTED_INDEX = 11;
constexpr size_t OUT_INDEX = 0;
constexpr size_t STATE_OUT_INDEX = 1;
constexpr size_t FINAL_STATE_INDEX = 2;

bool HasOptionalTensor(gert::TilingContext *context, size_t index)
{
    const auto *shape = context->GetOptionalInputShape(index);
    return context->GetOptionalInputDesc(index) != nullptr && shape != nullptr &&
           shape->GetOriginShape().GetDimNum() != 0 &&
           shape->GetOriginShape().GetShapeSize() != 0;
}

bool HasOptionalOutput(gert::TilingContext *context, size_t index)
{
    const auto *shape = context->GetOutputShape(index);
    return context->GetOutputDesc(index) != nullptr && shape != nullptr &&
           shape->GetOriginShape().GetDimNum() != 0 &&
           shape->GetOriginShape().GetShapeSize() != 0;
}

ge::DataType ResolveEffectiveStateDtype(gert::TilingContext *context)
{
    if (HasOptionalTensor(context, STATE_INDEX)) {
        return context->GetOptionalInputDesc(STATE_INDEX)->GetDataType();
    }
    if (HasOptionalOutput(context, FINAL_STATE_INDEX)) {
        return context->GetOutputDesc(FINAL_STATE_INDEX)->GetDataType();
    }
    return ge::DT_FLOAT;
}

std::string ShapeText(const gert::Shape &shape)
{
    std::string text = "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i != 0) {
            text += ",";
        }
        text += std::to_string(shape.GetDim(i));
    }
    text += "]";
    return text;
}

bool ReadStrides(gert::TilingContext *context, size_t index, size_t rank, uint64_t *out, bool isOutput)
{
    const gert::Stride *stride = isOutput ? context->GetOutputStride(index) : context->GetInputStride(index);
    const bool explicitStrides = stride != nullptr && stride->GetDimNum() != 0;
    if (explicitStrides && stride->GetDimNum() != rank) {
        return false;
    }
    const gert::Shape &shape = isOutput ? context->GetOutputShape(index)->GetOriginShape()
                                        : context->GetInputShape(index)->GetOriginShape();
    uint64_t dense = 1;
    for (size_t i = rank; i > 0; --i) {
        const int64_t value = explicitStrides ? stride->GetStride(i - 1) : static_cast<int64_t>(dense);
        if (value <= 0) {
            return false;
        }
        out[i - 1] = static_cast<uint64_t>(value);
        const int64_t dim = shape.GetDim(i - 1);
        if (dim <= 0) {
            return false;
        }
        dense *= static_cast<uint64_t>(dim);
    }
    return true;
}
} // namespace

void RecurrentGdn2Tiling::InitCompileInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "platform",
                                                "platformInfoPtr is null");
        return;
    }
    const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo_.ubSize);
    compileInfo_.aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo_.isA5 = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510;
    if (compileInfo_.aivNum == 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "platform.aivNum",
                                                "aivNum must be > 0");
    }
}

ge::graphStatus RecurrentGdn2Tiling::CheckContext()
{
    const std::pair<size_t, const char *> inputs[] = {
        {QUERY_INDEX, "query"}, {KEY_INDEX, "key"}, {VALUE_INDEX, "value"},
        {G_INDEX, "g"},         {B_INDEX, "b"},     {W_INDEX, "w"}};
    for (const auto &input : inputs) {
        if (context_->GetInputShape(input.first) == nullptr ||
            context_->GetInputDesc(input.first) == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), input.second,
                                                    "input argument must not be nullptr");
            return ge::GRAPH_FAILED;
        }
    }
    if (context_->GetOutputShape(OUT_INDEX) == nullptr ||
        context_->GetOutputDesc(OUT_INDEX) == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "attn_out",
                                                "output argument must not be nullptr");
        return ge::GRAPH_FAILED;
    }
    if (!compileInfo_.isA5) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context_->GetNodeName(), "platform",
            "recurrent_gdn2 requires Ascend 950 (DAV_3510), current platform is not DAV_3510");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::CheckDtypes()
{
    struct DtypeRule {
        size_t index;
        const char *name;
        ge::DataType first;
        ge::DataType second;
        const char *expected;
        bool optional;
    };
    const DtypeRule rules[] = {
        {QUERY_INDEX, "query", ge::DT_BF16, ge::DT_BF16, "[bfloat16]", false},
        {KEY_INDEX, "key", ge::DT_BF16, ge::DT_BF16, "[bfloat16]", false},
        {VALUE_INDEX, "value", ge::DT_BF16, ge::DT_BF16, "[bfloat16]", false},
        {G_INDEX, "g", ge::DT_BF16, ge::DT_FLOAT, "[bfloat16,float32]", false},
        {B_INDEX, "b", ge::DT_BF16, ge::DT_FLOAT, "[bfloat16,float32]", false},
        {W_INDEX, "w", ge::DT_BF16, ge::DT_FLOAT, "[bfloat16,float32]", false},
        {STATE_INDEX, "initial_state", ge::DT_BF16, ge::DT_FLOAT, "[bfloat16,float32]", true},
        {CU_INDEX, "cu_seqlens", ge::DT_INT32, ge::DT_INT64, "[int32,int64]", true},
        {SIDX_INDEX, "ssm_state_indices", ge::DT_INT32, ge::DT_INT64, "[int32,int64]", true},
        {ALOG_INDEX, "A_log", ge::DT_FLOAT, ge::DT_FLOAT, "[float32]", true},
        {DTBIAS_INDEX, "dt_bias", ge::DT_BF16, ge::DT_FLOAT, "[bfloat16,float32]", true},
        {ACCEPTED_INDEX, "num_accepted_tokens", ge::DT_INT32, ge::DT_INT64, "[int32,int64]", true}};
    const bool useGate = (tilingData_.flags & GDN2_FLAG_GATE) != 0u;
    const bool hasSidx = HasOptionalTensor(context_, SIDX_INDEX);
    for (const auto &rule : rules) {
        if (rule.optional && !HasOptionalTensor(context_, rule.index)) {
            continue;
        }
        if ((rule.index == ALOG_INDEX || rule.index == DTBIAS_INDEX) && !useGate) {
            continue;
        }
        if (rule.index == ACCEPTED_INDEX && !hasSidx) {
            continue;
        }
        const auto *desc = rule.optional ? context_->GetOptionalInputDesc(rule.index)
                                         : context_->GetInputDesc(rule.index);
        const auto dtype = desc->GetDataType();
        if (dtype != rule.first && dtype != rule.second) {
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), rule.name,
                                      ge::TypeUtils::DataTypeToSerialString(dtype), rule.expected);
            return ge::GRAPH_FAILED;
        }
        if (rule.index == STATE_INDEX) {
            tilingData_.flags |= GDN2_FLAG_HAS_INIT_STATE;
        }
        if (rule.index == CU_INDEX && dtype == ge::DT_INT64) {
            tilingData_.flags |= GDN2_FLAG_CU_INT64;
        }
        if (rule.index == SIDX_INDEX && dtype == ge::DT_INT64) {
            tilingData_.flags |= GDN2_FLAG_SIDX_INT64;
        }
        if (rule.index == ACCEPTED_INDEX && dtype == ge::DT_INT64) {
            tilingData_.flags |= GDN2_FLAG_ACCEPTED_INT64;
        }
        if (rule.index == DTBIAS_INDEX && dtype == ge::DT_BF16) {
            tilingData_.flags |= GDN2_FLAG_DT_BIAS_BF16;
        }
    }
    const auto bDtype = context_->GetInputDesc(B_INDEX)->GetDataType();
    const auto wDtype = context_->GetInputDesc(W_INDEX)->GetDataType();
    if (bDtype != wDtype) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context_->GetNodeName(), "b,w",
            "b and w must share one dtype; b=" + ge::TypeUtils::DataTypeToSerialString(bDtype) +
                ", w=" + ge::TypeUtils::DataTypeToSerialString(wDtype));
        return ge::GRAPH_FAILED;
    }
    const bool hasInitState = HasOptionalTensor(context_, STATE_INDEX);
    const bool hasStateOut = HasOptionalOutput(context_, STATE_OUT_INDEX);
    const bool hasFinalState = HasOptionalOutput(context_, FINAL_STATE_INDEX);
    if (hasStateOut) {
        const auto soDtype = context_->GetOutputDesc(STATE_OUT_INDEX)->GetDataType();
        if (soDtype != ge::DT_BF16 && soDtype != ge::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "initial_state_out",
                                      ge::TypeUtils::DataTypeToSerialString(soDtype), "[bfloat16,float32]");
            return ge::GRAPH_FAILED;
        }
        if (hasInitState && soDtype != context_->GetOptionalInputDesc(STATE_INDEX)->GetDataType()) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context_->GetNodeName(), "initial_state_out",
                "initial_state_out dtype must match initial_state");
            return ge::GRAPH_FAILED;
        }
    }
    if (hasFinalState) {
        const auto fsDtype = context_->GetOutputDesc(FINAL_STATE_INDEX)->GetDataType();
        if (fsDtype != ge::DT_BF16 && fsDtype != ge::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "final_state",
                                      ge::TypeUtils::DataTypeToSerialString(fsDtype), "[bfloat16,float32]");
            return ge::GRAPH_FAILED;
        }
        if (hasInitState && fsDtype != context_->GetOptionalInputDesc(STATE_INDEX)->GetDataType()) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context_->GetNodeName(), "final_state",
                "final_state dtype must match initial_state");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::ReadAttrs()
{
    auto attrs = context_->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "attributes",
                                                "attrs is null");
        return ge::GRAPH_FAILED;
    }
    const float *scalePtr = attrs->GetAttrPointer<float>(0);
    if (scalePtr == nullptr || !std::isfinite(*scalePtr)) {
        OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "scale",
                                  scalePtr ? std::to_string(*scalePtr) : "null", "finite float32");
        return ge::GRAPH_FAILED;
    }
    tilingData_.scale = *scalePtr;

    const bool *outputFinal = attrs->GetAttrPointer<bool>(1);
    const bool *inplaceFinal = attrs->GetAttrPointer<bool>(2);
    const bool *qkL2Norm = attrs->GetAttrPointer<bool>(3);
    const bool *useGate = attrs->GetAttrPointer<bool>(4);
    const bool *useBwSigmoid = attrs->GetAttrPointer<bool>(5);
    const bool *allowNeg = attrs->GetAttrPointer<bool>(6);
    const float *lowerBoundPtr = attrs->GetAttrPointer<float>(7);
    const bool *stateVFirst = attrs->GetAttrPointer<bool>(8);

    if (outputFinal && *outputFinal) {
        tilingData_.flags |= GDN2_FLAG_OUTPUT_FINAL;
    }
    if (inplaceFinal && *inplaceFinal) {
        tilingData_.flags |= GDN2_FLAG_INPLACE_FINAL;
    }
    if (qkL2Norm && *qkL2Norm) {
        tilingData_.flags |= GDN2_FLAG_QK_L2NORM;
    }
    if (useGate && *useGate) {
        tilingData_.flags |= GDN2_FLAG_GATE;
    }
    if (useBwSigmoid && *useBwSigmoid) {
        tilingData_.flags |= GDN2_FLAG_BW_SIGMOID;
    }
    if (allowNeg && *allowNeg) {
        tilingData_.flags |= GDN2_FLAG_ALLOW_NEG;
    }
    if (stateVFirst && *stateVFirst) {
        tilingData_.flags |= GDN2_FLAG_STATE_V_FIRST;
    }
    tilingData_.lowerBound = 0.0f;
    if ((tilingData_.flags & GDN2_FLAG_GATE) != 0u && lowerBoundPtr != nullptr &&
        *lowerBoundPtr != 0.0f) {
        const float lb = *lowerBoundPtr;
        if (std::isnan(lb) || !(lb >= -5.0f && lb < 0.0f)) {
            OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "lower_bound", std::to_string(lb),
                                      "[-5.0, 0.0) or 0.0 (unset)");
            return ge::GRAPH_FAILED;
        }
        tilingData_.lowerBound = lb;
        tilingData_.flags |= GDN2_FLAG_LOWER_BOUND;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::AnalyzeShapes()
{
    const auto &q = context_->GetInputShape(QUERY_INDEX)->GetOriginShape();
    const auto &k = context_->GetInputShape(KEY_INDEX)->GetOriginShape();
    const auto &v = context_->GetInputShape(VALUE_INDEX)->GetOriginShape();
    const auto &g = context_->GetInputShape(G_INDEX)->GetOriginShape();
    const auto &b = context_->GetInputShape(B_INDEX)->GetOriginShape();
    const auto &w = context_->GetInputShape(W_INDEX)->GetOriginShape();
    const bool hasInitState = HasOptionalTensor(context_, STATE_INDEX);
    const bool hasStateOut = HasOptionalOutput(context_, STATE_OUT_INDEX);
    const bool hasFinalState = HasOptionalOutput(context_, FINAL_STATE_INDEX);
    const bool inplaceFinal = (tilingData_.flags & GDN2_FLAG_INPLACE_FINAL) != 0u;
    const bool outputFinal = (tilingData_.flags & GDN2_FLAG_OUTPUT_FINAL) != 0u;

    if (inplaceFinal && (!hasInitState || !hasStateOut)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context_->GetNodeName(), "initial_state",
            "inplace_final_state=true requires non-null initial_state and initial_state_out");
        return ge::GRAPH_FAILED;
    }
    if (outputFinal && !inplaceFinal && !hasFinalState) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context_->GetNodeName(), "final_state",
            "output_final_state=true with inplace_final_state=false requires non-null final_state");
        return ge::GRAPH_FAILED;
    }

    const size_t rank = q.GetDimNum();
    if (rank != 3 && rank != 4) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "query", std::to_string(rank), "3 or 4");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *ranks[] = {&k, &v, &g, &b, &w};
    for (const auto *s : ranks) {
        if (s->GetDimNum() != rank) {
            OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "query/key/value/g/b/w",
                                        std::to_string(s->GetDimNum()), std::to_string(rank));
            return ge::GRAPH_FAILED;
        }
    }
    if (hasInitState && context_->GetOptionalInputShape(STATE_INDEX)->GetOriginShape().GetDimNum() != 4) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(
            context_->GetNodeName(), "initial_state",
            std::to_string(context_->GetOptionalInputShape(STATE_INDEX)->GetOriginShape().GetDimNum()), "4");
        return ge::GRAPH_FAILED;
    }
    const bool hasCu = HasOptionalTensor(context_, CU_INDEX);
    bool varlen = false;
    int64_t batchSize = 0;
    int64_t totalTokens = 0;
    int64_t fixedSeqLen = 0;
    if (rank == 3) {
        if (!hasCu) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "cu_seqlens",
                                                    "3D (TND) input requires cu_seqlens");
            return ge::GRAPH_FAILED;
        }
        varlen = true;
        totalTokens = q.GetDim(0);
        fixedSeqLen = 0;
        const auto &cu = context_->GetInputShape(CU_INDEX)->GetOriginShape();
        if (cu.GetDimNum() != 1 || cu.GetDim(0) < 2) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "cu_seqlens",
                                                    "cu_seqlens must be 1D with at least 2 entries, got " +
                                                        ShapeText(cu));
            return ge::GRAPH_FAILED;
        }
        batchSize = cu.GetDim(0) - 1;
    } else {
        batchSize = q.GetDim(0);
        fixedSeqLen = q.GetDim(1);
        totalTokens = batchSize * fixedSeqLen;
        if (hasCu) {
            if (batchSize != 1) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context_->GetNodeName(), "cu_seqlens",
                    "4D input with cu_seqlens requires B == 1, got B=" + std::to_string(batchSize));
                return ge::GRAPH_FAILED;
            }
            varlen = true;
            totalTokens = fixedSeqLen;
            fixedSeqLen = 0;
            const auto &cu = context_->GetInputShape(CU_INDEX)->GetOriginShape();
            if (cu.GetDimNum() != 1 || cu.GetDim(0) < 2) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "cu_seqlens",
                                                        "cu_seqlens must be 1D with at least 2 entries");
                return ge::GRAPH_FAILED;
            }
            batchSize = cu.GetDim(0) - 1;
        }
    }
    const int64_t hk = (rank == 3) ? q.GetDim(1) : q.GetDim(2);
    const int64_t dk = (rank == 3) ? q.GetDim(2) : q.GetDim(3);
    const int64_t hv = (rank == 3) ? v.GetDim(1) : v.GetDim(2);
    const int64_t dv = (rank == 3) ? v.GetDim(2) : v.GetDim(3);
    if (dk != GDN2_DIM || dv != GDN2_DIM) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context_->GetNodeName(), "K,V",
            "K=V=128 is required, got K=" + std::to_string(dk) + ", V=" + std::to_string(dv));
        return ge::GRAPH_FAILED;
    }
    if (hk < 1 || hk > 64) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "HK",
                                                "HK must be in [1,64], got " + std::to_string(hk));
        return ge::GRAPH_FAILED;
    }
    if (hv % hk != 0 || hv / hk > 16) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "HV",
                                                "HV must be HK*G with G in [1,16], got HK=" +
                                                    std::to_string(hk) + ", HV=" + std::to_string(hv));
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *fullShapes[] = {&k, &v, &g, &b, &w};
    const int64_t expectedLast[] = {dk, dv, dk, dk, dv};
    const int64_t expectedHead[] = {hk, hv, hv, hv, hv};
    const char *names[] = {"key", "value", "g", "b", "w"};
    for (size_t i = 0; i < 5; ++i) {
        const auto &s = *fullShapes[i];
        const int64_t headDim = (rank == 3) ? 1 : 2;
        const int64_t lastDim = (rank == 3) ? 2 : 3;
        const bool dim0Mismatch = (rank == 3)
            ? (s.GetDim(0) != totalTokens)
            : (s.GetDim(0) != (varlen ? 1 : batchSize) ||
               s.GetDim(1) != ((varlen && hasCu && rank == 4) ? totalTokens : fixedSeqLen));
        if (dim0Mismatch || s.GetDim(headDim) != expectedHead[i] || s.GetDim(lastDim) != expectedLast[i]) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context_->GetNodeName(), names[i],
                "inconsistent shape " + ShapeText(s) + " for query " + ShapeText(q));
            return ge::GRAPH_FAILED;
        }
    }
    int64_t stateSlots = batchSize;
    if (hasInitState) {
        const auto &state = context_->GetOptionalInputShape(STATE_INDEX)->GetOriginShape();
        if (state.GetDim(0) < 1 || state.GetDim(1) != hv || state.GetDim(2) != GDN2_DIM ||
            state.GetDim(3) != GDN2_DIM) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context_->GetNodeName(), "initial_state",
                "expected [S, HV, V, K] (state_v_first) or [S, HV, K, V], got " + ShapeText(state));
            return ge::GRAPH_FAILED;
        }
        stateSlots = state.GetDim(0);
    }
    if (inplaceFinal) {
        const auto &state = context_->GetOptionalInputShape(STATE_INDEX)->GetOriginShape();
        const auto &stateOutShape = context_->GetOutputShape(STATE_OUT_INDEX)->GetOriginShape();
        if (stateOutShape.GetDimNum() != 4 || stateOutShape.GetDim(0) != state.GetDim(0) ||
            stateOutShape.GetDim(1) != state.GetDim(1) || stateOutShape.GetDim(2) != state.GetDim(2) ||
            stateOutShape.GetDim(3) != state.GetDim(3)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "initial_state_out",
                                                    "shape must equal initial_state input " +
                                                        ShapeText(state));
            return ge::GRAPH_FAILED;
        }
    }
    if (outputFinal && !inplaceFinal) {
        const auto &finalShape = context_->GetOutputShape(FINAL_STATE_INDEX)->GetOriginShape();
        if (finalShape.GetDimNum() != 4 || finalShape.GetDim(0) < 1 || finalShape.GetDim(1) != hv ||
            finalShape.GetDim(2) != GDN2_DIM || finalShape.GetDim(3) != GDN2_DIM) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context_->GetNodeName(), "final_state",
                "expected [S, HV, 128, 128], got " + ShapeText(finalShape));
            return ge::GRAPH_FAILED;
        }
        if (hasInitState && finalShape.GetDim(0) != stateSlots) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context_->GetNodeName(), "final_state",
                "final_state slot count must equal initial_state, got " + ShapeText(finalShape));
            return ge::GRAPH_FAILED;
        }
        stateSlots = finalShape.GetDim(0);
    }
    const auto &outShape = context_->GetOutputShape(OUT_INDEX)->GetOriginShape();
    const bool outPrefixMismatch = (rank == 3)
        ? (outShape.GetDim(0) != totalTokens)
        : (outShape.GetDim(0) != (varlen ? 1 : batchSize) ||
           outShape.GetDim(1) != ((varlen && hasCu && rank == 4) ? totalTokens : fixedSeqLen));
    if (outShape.GetDimNum() != rank || outPrefixMismatch ||
        outShape.GetDim(rank == 3 ? 1 : 2) != hv ||
        outShape.GetDim(rank == 3 ? 2 : 3) != GDN2_DIM) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "attn_out",
                                                "shape must follow value with HV heads, got " +
                                                    ShapeText(outShape));
        return ge::GRAPH_FAILED;
    }
    constexpr int64_t kMaxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    if (batchSize > kMaxU32 || totalTokens > kMaxU32 || fixedSeqLen > kMaxU32 ||
        stateSlots > kMaxU32) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context_->GetNodeName(), "shapes",
            "dimensions exceed uint32_t limit: batchSize=" + std::to_string(batchSize) +
                ", totalTokens=" + std::to_string(totalTokens) +
                ", fixedSeqLen=" + std::to_string(fixedSeqLen) +
                ", stateSlots=" + std::to_string(stateSlots));
        return ge::GRAPH_FAILED;
    }
    tilingData_.batchSize = static_cast<uint32_t>(batchSize);
    tilingData_.totalTokens = static_cast<uint32_t>(totalTokens);
    tilingData_.fixedSeqLen = static_cast<uint32_t>(fixedSeqLen);
    tilingData_.keyHeads = static_cast<uint32_t>(hk);
    tilingData_.valueHeads = static_cast<uint32_t>(hv);
    tilingData_.stateSlots = static_cast<uint32_t>(stateSlots);
    if (varlen) {
        tilingData_.flags |= GDN2_FLAG_VARLEN;
    }
    if (hasCu) {
        tilingData_.flags |= GDN2_FLAG_HAS_CU;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::AnalyzeStrides()
{
    const auto &q = context_->GetInputShape(QUERY_INDEX)->GetOriginShape();
    const size_t rank = q.GetDimNum();
    const bool varlen = (tilingData_.flags & GDN2_FLAG_VARLEN) != 0u;
    uint64_t strides[4] = {0, 0, 0, 0};
    const std::pair<size_t, const char *> inputs[] = {
        {QUERY_INDEX, "query"}, {KEY_INDEX, "key"},     {VALUE_INDEX, "value"},
        {G_INDEX, "g"},         {B_INDEX, "b"},         {W_INDEX, "w"}};
    for (const auto &input : inputs) {
        for (size_t i = 0; i < rank; ++i) {
            strides[i] = 0;
        }
        if (!ReadStrides(context_, input.first, rank, strides, false)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), input.second,
                                                    "strides must be positive with the declared rank");
            return ge::GRAPH_FAILED;
        }
        if (strides[rank - 1] != 1) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), input.second,
                                                    "the last dimension must be contiguous (stride 1)");
            return ge::GRAPH_FAILED;
        }
        uint64_t *target = nullptr;
        if (input.first == QUERY_INDEX) {
            target = tilingData_.qStrides;
        } else if (input.first == KEY_INDEX) {
            target = tilingData_.kStrides;
        } else if (input.first == VALUE_INDEX) {
            target = tilingData_.vStrides;
        } else if (input.first == G_INDEX) {
            target = tilingData_.gStrides;
        } else if (input.first == B_INDEX) {
            target = tilingData_.bStrides;
        } else {
            target = tilingData_.wStrides;
        }
        if (rank == 3) {
            target[0] = 0;
            target[1] = strides[0];
            target[2] = strides[1];
        } else if (varlen) {
            target[0] = 0;
            target[1] = strides[1];
            target[2] = strides[2];
        } else {
            target[0] = strides[0];
            target[1] = strides[1];
            target[2] = strides[2];
        }
    }

    for (size_t i = 0; i < 4; ++i) {
        tilingData_.stateStrides[i] = 0;
        tilingData_.stateOutStrides[i] = 0;
        tilingData_.finalStateStrides[i] = 0;
    }
    const bool hasInitState = (tilingData_.flags & GDN2_FLAG_HAS_INIT_STATE) != 0u;
    const bool inplaceFinal = (tilingData_.flags & GDN2_FLAG_INPLACE_FINAL) != 0u;
    const bool outputFinal = (tilingData_.flags & GDN2_FLAG_OUTPUT_FINAL) != 0u;

    if (hasInitState) {
        uint64_t stateIn[4] = {0, 0, 0, 0};
        if (!ReadStrides(context_, STATE_INDEX, 4, stateIn, false)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "initial_state",
                                                    "strides must be positive with rank 4");
            return ge::GRAPH_FAILED;
        }
        if (stateIn[3] != 1 || stateIn[2] != GDN2_DIM) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "initial_state",
                                                    "the inner 2D state matrix must be dense");
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < 4; ++i) {
            tilingData_.stateStrides[i] = stateIn[i];
        }
    }

    if (inplaceFinal) {
        uint64_t stateOut[4] = {0, 0, 0, 0};
        if (!ReadStrides(context_, STATE_OUT_INDEX, 4, stateOut, true)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "initial_state_out",
                                                    "strides must be positive with rank 4");
            return ge::GRAPH_FAILED;
        }
        if (stateOut[3] != 1 || stateOut[2] != GDN2_DIM) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "initial_state_out",
                                                    "the inner 2D state matrix must be dense");
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < 4; ++i) {
            tilingData_.stateOutStrides[i] = stateOut[i];
        }
    }

    if (outputFinal && !inplaceFinal) {
        uint64_t finalState[4] = {0, 0, 0, 0};
        if (!ReadStrides(context_, FINAL_STATE_INDEX, 4, finalState, true)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "final_state",
                                                    "strides must be positive with rank 4");
            return ge::GRAPH_FAILED;
        }
        if (finalState[3] != 1 || finalState[2] != GDN2_DIM) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "final_state",
                                                    "the inner 2D state matrix must be dense");
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < 4; ++i) {
            tilingData_.finalStateStrides[i] = finalState[i];
        }
    }

    // attn_out must be fully contiguous across all dimensions.
    const auto &outShape = context_->GetOutputShape(OUT_INDEX)->GetOriginShape();
    uint64_t outStrides[4] = {0, 0, 0, 0};
    if (!ReadStrides(context_, OUT_INDEX, rank, outStrides, true)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "attn_out",
                                                "strides must be positive with the declared rank");
        return ge::GRAPH_FAILED;
    }
    uint64_t expectedDense = 1;
    for (size_t i = rank; i > 0; --i) {
        if (outStrides[i - 1] != expectedDense) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context_->GetNodeName(), "attn_out",
                "attn_out must be fully contiguous; dim " + std::to_string(i - 1) +
                    " stride=" + std::to_string(outStrides[i - 1]) +
                    ", expected=" + std::to_string(expectedDense));
            return ge::GRAPH_FAILED;
        }
        expectedDense *= static_cast<uint64_t>(outShape.GetDim(i - 1));
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::CheckOptionalInputs()
{
    const bool hasCu = HasOptionalTensor(context_, CU_INDEX);
    const bool hasSidx = HasOptionalTensor(context_, SIDX_INDEX);
    const bool hasAccepted = HasOptionalTensor(context_, ACCEPTED_INDEX);
    const bool hasALog = HasOptionalTensor(context_, ALOG_INDEX);
    const bool hasDtBias = HasOptionalTensor(context_, DTBIAS_INDEX);
    const bool useGate = (tilingData_.flags & GDN2_FLAG_GATE) != 0u;
    const bool useLower = (tilingData_.flags & GDN2_FLAG_LOWER_BOUND) != 0u;

    if (useGate && !useLower && !hasALog) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "A_log",
                                                "A_log is required when use_gate_in_kernel is true and "
                                                "lower_bound is unset");
        return ge::GRAPH_FAILED;
    }
    if (useGate && hasALog) {
        tilingData_.flags |= GDN2_FLAG_HAS_A_LOG;
        const auto &s = context_->GetOptionalInputShape(ALOG_INDEX)->GetOriginShape();
        if (s.GetDimNum() != 1 || s.GetDim(0) != static_cast<int64_t>(tilingData_.valueHeads)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context_->GetNodeName(), "A_log",
                "A_log must be [HV], got " + ShapeText(s));
            return ge::GRAPH_FAILED;
        }
    }
    if (useGate && hasDtBias) {
        tilingData_.flags |= GDN2_FLAG_HAS_DT_BIAS;
        const auto &s = context_->GetOptionalInputShape(DTBIAS_INDEX)->GetOriginShape();
        if (s.GetDimNum() != 2 || s.GetDim(0) != static_cast<int64_t>(tilingData_.valueHeads) ||
            s.GetDim(1) != GDN2_DIM) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context_->GetNodeName(), "dt_bias",
                "dt_bias must be [HV, K], got " + ShapeText(s));
            return ge::GRAPH_FAILED;
        }
    }
    if (hasSidx) {
        tilingData_.flags |= GDN2_FLAG_HAS_SIDX;
        const auto &s = context_->GetOptionalInputShape(SIDX_INDEX)->GetOriginShape();
        const int64_t expectedN = static_cast<int64_t>(tilingData_.batchSize);
        if (s.GetDimNum() == 1) {
            if (s.GetDim(0) != expectedN) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context_->GetNodeName(), "ssm_state_indices",
                    "1D ssm_state_indices must be [N], got " + ShapeText(s));
                return ge::GRAPH_FAILED;
            }
            tilingData_.sidxWidth = 0;
        } else if (s.GetDimNum() == 2) {
            constexpr int64_t kMaxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
            if (s.GetDim(0) != expectedN || s.GetDim(1) <= 0 || s.GetDim(1) > kMaxU32) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context_->GetNodeName(), "ssm_state_indices",
                    "2D ssm_state_indices must be [N, width in [1, UINT32_MAX]], got " +
                        ShapeText(s));
                return ge::GRAPH_FAILED;
            }
            if ((tilingData_.flags & GDN2_FLAG_VARLEN) == 0u &&
                s.GetDim(1) < static_cast<int64_t>(tilingData_.fixedSeqLen)) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context_->GetNodeName(), "ssm_state_indices",
                    "2D ssm_state_indices width must be >= T in dense 4D mode, got width=" +
                        std::to_string(s.GetDim(1)) + ", T=" +
                        std::to_string(tilingData_.fixedSeqLen));
                return ge::GRAPH_FAILED;
            }
            tilingData_.sidxWidth = static_cast<uint32_t>(s.GetDim(1));
        } else {
            OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "ssm_state_indices",
                                        std::to_string(s.GetDimNum()), "1 or 2");
            return ge::GRAPH_FAILED;
        }
        if (hasAccepted) {
            tilingData_.flags |= GDN2_FLAG_HAS_ACCEPTED;
            const auto &acc = context_->GetOptionalInputShape(ACCEPTED_INDEX)->GetOriginShape();
            if (acc.GetDimNum() != 1 ||
                acc.GetDim(0) != static_cast<int64_t>(tilingData_.batchSize)) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context_->GetNodeName(), "num_accepted_tokens",
                    "num_accepted_tokens must be [N], got " + ShapeText(acc));
                return ge::GRAPH_FAILED;
            }
        }
    }
    if (!hasSidx) {
        tilingData_.sidxWidth = 0;
        const bool hasAnyState = ((tilingData_.flags & GDN2_FLAG_HAS_INIT_STATE) != 0u) ||
                                 ((tilingData_.flags & GDN2_FLAG_OUTPUT_FINAL) != 0u);
        if (hasAnyState && tilingData_.stateSlots != tilingData_.batchSize) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context_->GetNodeName(), "initial_state",
                "without ssm_state_indices the state pool must have N slots, got S=" +
                    std::to_string(tilingData_.stateSlots) + ", N=" +
                    std::to_string(tilingData_.batchSize));
            return ge::GRAPH_FAILED;
        }
    }
    (void)hasCu;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::Validate() const
{
    if (tilingData_.batchSize == 0 || tilingData_.valueHeads == 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "shapes",
                                                "batch size and value head count must be positive");
        return ge::GRAPH_FAILED;
    }
    if (tilingData_.totalTokens == 0 && tilingData_.batchSize != 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "shapes",
                                                "total token count must be positive");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::GetShapeAttrsInfo()
{
    if (CheckContext() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ReadAttrs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckDtypes() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (AnalyzeShapes() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (AnalyzeStrides() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckOptionalInputs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::DoOpTiling()
{
    if (Validate() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ComputeUb() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t taskCount = static_cast<uint64_t>(tilingData_.batchSize) *
                               static_cast<uint64_t>(tilingData_.valueHeads);
    if (taskCount > std::numeric_limits<uint32_t>::max()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context_->GetNodeName(), "shapes",
            "taskCount (batchSize * valueHeads) exceeds uint32_t limit: " +
                std::to_string(taskCount));
        return ge::GRAPH_FAILED;
    }
    const uint64_t coreLimit = compileInfo_.aivNum > 0 ? compileInfo_.aivNum : 1;
    tilingData_.taskCount = static_cast<uint32_t>(taskCount);
    tilingData_.vectorCoreNum = static_cast<uint32_t>(taskCount < coreLimit ? taskCount : coreLimit);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::DoLibApiTiling()
{
    const auto stateDtype = ResolveEffectiveStateDtype(context_);
    const auto gateDtype = context_->GetInputDesc(G_INDEX)->GetDataType();
    const auto bwDtype = context_->GetInputDesc(B_INDEX)->GetDataType();
    uint64_t mode = 0;
    if (stateDtype == ge::DT_FLOAT) {
        mode |= 4u;
    }
    if (gateDtype == ge::DT_FLOAT) {
        mode |= 2u;
    }
    if (bwDtype == ge::DT_FLOAT) {
        mode |= 1u;
    }
    tilingKey_ = GET_TPL_TILING_KEY(mode);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::GetWorkspaceSize()
{
    workspaceSize_ = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::PostTiling()
{
    context_->SetBlockDim(tilingData_.vectorCoreNum);
    const auto tilingDataSize = sizeof(RecurrentGdn2TilingData);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(),
                           context_->GetRawTilingData()->GetCapacity(),
                           reinterpret_cast<void *>(&tilingData_), tilingDataSize);
    if (ret != EOK) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "runtime",
                                                "memcpy_s of tiling data failed");
        return ge::GRAPH_FAILED;
    }
    context_->GetRawTilingData()->SetDataSize(tilingDataSize);
    size_t *workspaces = context_->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "workspace",
                                                "workspaces is null");
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RecurrentGdn2Tiling::ComputeUb()
{
    const bool stateFp32 = ResolveEffectiveStateDtype(context_) == ge::DT_FLOAT;
    const bool gateFp32 = context_->GetInputDesc(G_INDEX)->GetDataType() == ge::DT_FLOAT;
    const bool bwFp32 = context_->GetInputDesc(B_INDEX)->GetDataType() == ge::DT_FLOAT;
    constexpr uint64_t bt = 4u;
    constexpr uint64_t stateBanks = 3u;
    auto align512 = [](uint64_t x) -> uint64_t { return (x + 511u) & ~511u; };
    const uint64_t stateBytes = stateFp32
        ? (stateBanks * static_cast<uint64_t>(GDN2_STATE_ELEMS) * 4u)
        : (static_cast<uint64_t>(GDN2_STATE_ELEMS) * (2u + 4u));
    const uint64_t btElems = bt * static_cast<uint64_t>(GDN2_DIM);
    const uint64_t oneSlotIo =
        3u * align512(btElems * 2u) +
        align512(btElems * (gateFp32 ? 4u : 2u)) +
        2u * align512(btElems * (bwFp32 ? 4u : 2u)) +
        align512(btElems * 2u); // q,k,v + g + b,w + oBf16
    const uint64_t workBytes =
        2u * align512(static_cast<uint64_t>(GDN2_DIM) * 4u) +
        2u * align512(static_cast<uint64_t>(GDN2_DIM) * 2u) +
        2u * align512(2u * btElems * 4u) +
        4u * align512(btElems * 4u) +
        align512(512u * 4u); // biasLocal[2], biasRaw[2], wq/wk[8,128], wa/we/wz/oF32[4,128], aLogUb[512]
    const uint64_t total = stateBytes + 2u * oneSlotIo + workBytes;
    constexpr uint64_t ubGuard = 4u * 1024u;
    if (total + ubGuard > compileInfo_.ubSize) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context_->GetNodeName(), "UB capacity",
            "UB cannot hold the recurrent_gdn2 workspace: need " + std::to_string(total) +
                " bytes, have " + std::to_string(compileInfo_.ubSize));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus RecurrentGdn2TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("RecurrentGdn2", "context", "context is null");
        return ge::GRAPH_FAILED;
    }
    return Ops::Transformer::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepareForRecurrentGdn2(gert::TilingParseContext *context)
{
    if (context == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("RecurrentGdn2", "context", "context is null");
        return ge::GRAPH_FAILED;
    }
    fe::PlatFormInfos *platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "platform",
                                                "platformInfoPtr is null");
        return ge::GRAPH_FAILED;
    }
    auto compileInfoPtr = context->GetCompiledInfo<RecurrentGdn2CompileInfo>();
    if (compileInfoPtr == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "runtime",
                                                "compileInfoPtr is null");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RecurrentGdn2)
    .Tiling(RecurrentGdn2TilingFunc)
    .TilingParse<RecurrentGdn2CompileInfo>(TilingPrepareForRecurrentGdn2);

} // namespace optiling
