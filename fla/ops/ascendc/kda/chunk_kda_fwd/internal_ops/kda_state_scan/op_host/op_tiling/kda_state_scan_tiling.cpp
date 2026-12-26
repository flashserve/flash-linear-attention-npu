// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "../../op_kernel/kda_state_scan_tiling_key.h"

namespace optiling {
static ge::graphStatus TilingKdaStateScan(gert::TilingContext *context)
{
    const auto *key = context->GetInputShape(0);
    const auto *out = context->GetOutputShape(0);
    const auto *attrs = context->GetAttrs();
    auto *t = context->GetTilingData<KdaStateScanTiling>();
    if (!key || !out || !t || !attrs || !attrs->GetInt(0) || !attrs->GetBool(1) ||
        !attrs->GetBool(2) || !attrs->GetBool(3) || !attrs->GetFloat(4) || !attrs->GetFloat(5)) {
        return ge::GRAPH_FAILED;
    }
    const auto &k = key->GetStorageShape();
    const auto &state = out->GetStorageShape();
    if ((k.GetDimNum() != 3 && k.GetDimNum() != 4) || state.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    t->sequences = state.GetDim(0);
    t->heads = state.GetDim(1);
    t->tokenMajor = *attrs->GetBool(1);
    const auto base = k.GetDimNum() - 3;
    t->keyHeads = k.GetDim(base + (t->tokenMajor ? 1 : 0));
    t->tokens = k.GetDim(base + (t->tokenMajor ? 0 : 1));
    t->chunk = *attrs->GetInt(0);
    t->logBase = *attrs->GetBool(2) ? 0.6931471805599453f : 1.0f;
    t->normalize = *attrs->GetBool(3);
    t->epsilon = *attrs->GetFloat(4);
    t->sigmoidScale = *attrs->GetFloat(5);
    t->packed = context->GetOptionalInputShape(5) != nullptr;
    t->hasInitial = context->GetOptionalInputShape(4) != nullptr;
    const int64_t width = k.GetDim(base + 2);
    if (t->sequences <= 0 || t->keyHeads <= 0 || t->heads <= 0 || t->heads % t->keyHeads ||
        t->tokens <= 0 || (width != 64 && width != 128) || state.GetDim(2) != width ||
        state.GetDim(3) != width || t->chunk <= 0 || t->chunk % 16 != 0) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    context->SetBlockDim(std::min<int64_t>(platform.GetCoreNumAiv(), t->sequences * t->heads * (width / 64)));
    context->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(width == 128)));
    context->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

struct StateScanCompileInfo {};
static ge::graphStatus ParseKdaStateScan(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(KdaStateScan)
    .Tiling(TilingKdaStateScan)
    .TilingParse<StateScanCompileInfo>(ParseKdaStateScan);
} // namespace optiling
