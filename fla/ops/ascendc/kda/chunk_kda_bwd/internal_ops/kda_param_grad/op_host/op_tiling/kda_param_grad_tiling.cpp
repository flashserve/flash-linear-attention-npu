// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "../../op_kernel/kda_param_grad_tiling_key.h"

namespace optiling {
static ge::graphStatus TilingKdaParamGrad(gert::TilingContext *ctx)
{
    auto *t = ctx->GetTilingData<KdaParamGradTiling>();
    const auto *doShape = ctx->GetInputShape(3);
    const auto *cu = ctx->GetOptionalInputShape(12);
    const auto *attrs = ctx->GetAttrs();
    if (!t || !doShape || !attrs || !attrs->GetFloat(0) || !attrs->GetFloat(1) ||
        !attrs->GetBool(2) || !attrs->GetBool(3)) {
        return ge::GRAPH_FAILED;
    }
    const auto &s = doShape->GetStorageShape();
    if (s.GetDimNum() != 4 || s.GetDim(3) != 128) {
        return ge::GRAPH_FAILED;
    }
    t->sequences = cu ? cu->GetStorageShape().GetDim(0) - 1 : s.GetDim(0);
    t->heads = s.GetDim(2);
    t->tokens = s.GetDim(1);
    t->slots = (t->tokens - 1) / 256 + 32;
    t->scale = *attrs->GetFloat(0);
    t->lower = *attrs->GetFloat(1);
    t->qkTokenMajor = *attrs->GetBool(2);
    t->vTokenMajor = *attrs->GetBool(3);
    if (t->tokens <= 0 || t->heads <= 0 || t->sequences <= 0) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    const auto blocks = std::min<int64_t>(platform.GetCoreNumAiv(), t->heads);
    ctx->SetBlockDim(blocks);
    ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(cu != nullptr)));
    ctx->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize() +
        blocks * t->slots * 128 * 128 * sizeof(float);
    return ge::GRAPH_SUCCESS;
}
struct ParamGradCompileInfo {};
static ge::graphStatus ParseKdaParamGrad(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(KdaParamGrad).Tiling(TilingKdaParamGrad).TilingParse<ParamGradCompileInfo>(ParseKdaParamGrad);
} // namespace optiling
