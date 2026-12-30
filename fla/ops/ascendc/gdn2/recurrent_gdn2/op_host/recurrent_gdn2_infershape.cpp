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
 * \file recurrent_gdn2_infershape.cpp
 * \brief Shape / dtype inference for `recurrent_gdn2`.
 */
#include <string>

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "err/ops_err.h"

using namespace gert;
namespace ops {

namespace {
constexpr size_t QUERY_INDEX = 0;
constexpr size_t VALUE_INDEX = 2;
constexpr size_t STATE_INDEX = 6;
constexpr size_t CU_INDEX = 7;
constexpr size_t OUT_INDEX = 0;
constexpr size_t STATE_OUT_INDEX = 1;
constexpr size_t FINAL_STATE_INDEX = 2;

ge::graphStatus InferShapeRecurrentGdn2(InferShapeContext *context)
{
    if (context == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT("RecurrentGdn2", "InferShapeContext");
        return ge::GRAPH_FAILED;
    }
    const char *opName = context->GetNodeName();
    auto queryShape = context->GetInputShape(QUERY_INDEX);
    auto valueShape = context->GetInputShape(VALUE_INDEX);
    auto outShape = context->GetOutputShape(OUT_INDEX);
    if (queryShape == nullptr || valueShape == nullptr || outShape == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "shapes",
                                                "required input/output shapes must not be nullptr");
        return ge::GRAPH_FAILED;
    }
    const size_t rank = queryShape->GetDimNum();
    if (rank != 3 && rank != 4) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "query", std::to_string(rank), "3 or 4");
        return ge::GRAPH_FAILED;
    }
    if (valueShape->GetDimNum() != rank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "value", std::to_string(valueShape->GetDimNum()),
                                    std::to_string(rank));
        return ge::GRAPH_FAILED;
    }
    const size_t headDim = (rank == 3) ? 1 : 2;
    const size_t lastDim = (rank == 3) ? 2 : 3;
    outShape->SetDimNum(rank);
    for (size_t i = 0; i < rank; ++i) {
        outShape->SetDim(i, queryShape->GetDim(i));
    }
    outShape->SetDim(headDim, valueShape->GetDim(headDim));
    outShape->SetDim(lastDim, valueShape->GetDim(lastDim));

    auto stateShape = context->GetOptionalInputShape(STATE_INDEX);
    auto stateOutShape = context->GetOutputShape(STATE_OUT_INDEX);
    auto finalStateShape = context->GetOutputShape(FINAL_STATE_INDEX);
    if (stateShape != nullptr && stateShape->GetDimNum() != 0) {
        if (stateShape->GetDimNum() != 4) {
            OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "initial_state",
                                        std::to_string(stateShape->GetDimNum()), "4");
            return ge::GRAPH_FAILED;
        }
        if (stateOutShape != nullptr) {
            stateOutShape->SetDimNum(4);
            for (size_t i = 0; i < 4; ++i) {
                stateOutShape->SetDim(i, stateShape->GetDim(i));
            }
        }
        if (finalStateShape != nullptr) {
            finalStateShape->SetDimNum(4);
            for (size_t i = 0; i < 4; ++i) {
                finalStateShape->SetDim(i, stateShape->GetDim(i));
            }
        }
    } else if (finalStateShape != nullptr) {
        auto cuShape = context->GetOptionalInputShape(CU_INDEX);
        int64_t nSlots = (cuShape != nullptr && cuShape->GetDimNum() == 1 && cuShape->GetDim(0) >= 2)
            ? (cuShape->GetDim(0) - 1)
            : (rank == 4 ? queryShape->GetDim(0) : 1);
        finalStateShape->SetDimNum(4);
        finalStateShape->SetDim(0, nSlots);
        finalStateShape->SetDim(1, valueShape->GetDim(headDim));
        finalStateShape->SetDim(2, 128);
        finalStateShape->SetDim(3, 128);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeRecurrentGdn2(InferDataTypeContext *context)
{
    if (context == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT("RecurrentGdn2", "InferDataTypeContext");
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUT_INDEX, ge::DT_BF16);
    ge::DataType stateDtype = context->GetOptionalInputDataType(STATE_INDEX);
    if (stateDtype == ge::DT_UNDEFINED) {
        stateDtype = ge::DT_FLOAT;
    }
    context->SetOutputDataType(STATE_OUT_INDEX, stateDtype);
    context->SetOutputDataType(FINAL_STATE_INDEX, stateDtype);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(RecurrentGdn2)
    .InferShape(InferShapeRecurrentGdn2)
    .InferDataType(InferDataTypeRecurrentGdn2);

} // namespace ops
