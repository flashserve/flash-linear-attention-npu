// SPDX-License-Identifier: BSD-3-Clause
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
static ge::graphStatus InferShapeVdnForward(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto *q = context->GetInputShape(0);
    auto *out = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, q);
    OP_CHECK_NULL_WITH_CONTEXT(context, out);
    if (q->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    // The Inner API receives packed FSHD and returns contiguous FHSD.
    *out = *q;
    out->SetDim(1, q->GetDim(2));
    out->SetDim(2, q->GetDim(1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeVdnForward(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, ge::DT_BF16);
}

IMPL_OP_INFERSHAPE(VdnForward).InferShape(InferShapeVdnForward).InferDataType(InferDataTypeVdnForward);
} // namespace ops
