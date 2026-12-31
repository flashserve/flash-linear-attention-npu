/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include "flash_kda_fwd_validation.h"

namespace ops {
using namespace FlashKdaFwdArch22;

static ge::graphStatus InferShapeFlashKdaFwd(gert::InferShapeContext *context)
{
    const auto *attrs = context->GetAttrs();
    const auto *q = context->GetInputShape(Q);
    Dimensions dims{};
    if (!attrs ||
        !dims.Parse(attrs->GetStr(LAYOUT), q, context->GetInputShape(V), context->GetOptionalInputShape(CU_SEQLENS))) {
        return Invalid("q/v/layout/cu_seqlens", "Expected matching BSND, BNSD, TND or NTD shapes with D=128");
    }
    for (size_t i = 0; i < OUTPUT_COUNT; ++i) {
        if (auto *out = context->GetOutputShape(i)) {
            *out = dims.ShapeFor(i, *q);
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFlashKdaFwd(gert::InferDataTypeContext *context)
{
    auto state = context->GetOutputDataType(FINAL);
    for (size_t i = 0; i < OUTPUT_COUNT; ++i) {
        context->SetOutputDataType(i, OutputType(i, Real(state) ? state : ge::DT_FLOAT));
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FlashKdaFwd).InferShape(InferShapeFlashKdaFwd).InferDataType(InferDataTypeFlashKdaFwd);
} // namespace ops
