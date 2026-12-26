// SPDX-License-Identifier: BSD-3-Clause
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferGdnCommit(gert::InferShapeContext *ctx)
{
    size_t out = 0;
    for (size_t group = 0; group < 2; ++group) {
        auto info = ctx->GetIrInputInstanceInfo(group);
        if (!info) return ge::GRAPH_FAILED;
        for (size_t l = 0; l < info->GetInstanceNum(); ++l) {
            auto src = ctx->GetDynamicInputShape(group, l);
            auto dst = ctx->GetOutputShape(out++);
            if (!src || !dst) return ge::GRAPH_FAILED;
            *dst = *src;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferGdnType(gert::InferDataTypeContext *ctx)
{
    size_t out = 0;
    for (size_t group = 0; group < 2; ++group) {
        auto info = ctx->GetIrInputInstanceInfo(group);
        if (!info) return ge::GRAPH_FAILED;
        for (size_t l = 0; l < info->GetInstanceNum(); ++l) {
            if (ctx->SetOutputDataType(out++, ctx->GetDynamicInputDataType(group, l)) != ge::GRAPH_SUCCESS)
                return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(InplaceGdnRecoverssmCommitCompactFused).InferShape(InferGdnCommit).InferDataType(InferGdnType);
} // namespace ops
