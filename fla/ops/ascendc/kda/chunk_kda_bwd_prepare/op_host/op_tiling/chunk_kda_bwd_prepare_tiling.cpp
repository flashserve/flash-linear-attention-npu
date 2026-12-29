/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "chunk_kda_bwd_prepare_tiling.h"
#include "../../op_kernel/chunk_kda_bwd_prepare_tiling_key.h"

#include <cmath>
#include "op_common/log/log.h"
#include <register/op_impl_registry.h>
#include "platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {

static constexpr const char *OP_NAME = "ChunkKdaBwdPrepare";

namespace {
bool ToPrepareDims(const gert::StorageShape *src, KdaBwdPrepareDims &dst)
{
    if (src == nullptr) {
        return false;
    }
    const gert::Shape &s = src->GetStorageShape();
    dst.rank = s.GetDimNum();
    if (dst.rank > 6) {
        return false;
    }
    for (size_t i = 0; i < dst.rank; ++i) {
        dst.dims[i] = s.GetDim(i);
    }
    return true;
}

KdaBwdPrepareDataType ToPrepareDtype(ge::DataType dtype)
{
    return dtype == ge::DT_BF16 ? KdaBwdPrepareDataType::BF16 : KdaBwdPrepareDataType::OTHER;
}
} // namespace

ge::graphStatus Tiling4ChunkKdaBwdPrepare(gert::TilingContext *context)
{
    auto *tiling = context->GetTilingData<KDA::ChunkKdaBwdPrepareTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    auto *attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto *aqkDesc = context->GetInputDesc(KDA_PREPARE_INPUT_AQK);
    auto *vNewDesc = context->GetInputDesc(KDA_PREPARE_INPUT_V_NEW);
    auto *dODesc = context->GetInputDesc(KDA_PREPARE_INPUT_D_O);
    auto *hDesc = context->GetInputDesc(KDA_PREPARE_INPUT_H);
    if (!aqkDesc || !vNewDesc || !dODesc || !hDesc) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "required_desc");
        return ge::GRAPH_FAILED;
    }

    const float *scale = attrs->GetAttrPointer<float>(KDA_PREPARE_ATTR_SCALE);
    const int64_t *chunkSize = attrs->GetAttrPointer<int64_t>(KDA_PREPARE_ATTR_CHUNK_SIZE);
    const char *layout = attrs->GetStr(KDA_PREPARE_ATTR_LAYOUT);
    const bool *stateVFirst = attrs->GetAttrPointer<bool>(KDA_PREPARE_ATTR_STATE_V_FIRST);
    if (!scale || !chunkSize) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), !scale ? "scale" : "chunkSize");
        return ge::GRAPH_FAILED;
    }
    if (!std::isfinite(*scale)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "scale", std::to_string(*scale), "scale must be finite");
        return ge::GRAPH_FAILED;
    }

    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const auto *cuShape = context->GetOptionalInputShape(KDA_PREPARE_INPUT_CU_SEQLENS);
    const auto *indicesShape = context->GetOptionalInputShape(KDA_PREPARE_INPUT_CHUNK_INDICES);
    if (cuShape && cuShape->GetStorageShape().GetDimNum() == 0) cuShape = nullptr;
    if (indicesShape && indicesShape->GetStorageShape().GetDimNum() == 0) indicesShape = nullptr;

    KdaBwdPrepareDims aqkDims, vNewDims, dODims, hDims, cuDims, idxDims;
    const bool hasAqk = ToPrepareDims(context->GetRequiredInputShape(KDA_PREPARE_INPUT_AQK), aqkDims);
    const bool hasVNew = ToPrepareDims(context->GetRequiredInputShape(KDA_PREPARE_INPUT_V_NEW), vNewDims);
    const bool hasDO = ToPrepareDims(context->GetRequiredInputShape(KDA_PREPARE_INPUT_D_O), dODims);
    const bool hasH = ToPrepareDims(context->GetRequiredInputShape(KDA_PREPARE_INPUT_H), hDims);
    const bool hasCu = ToPrepareDims(cuShape, cuDims);
    const bool hasIdx = ToPrepareDims(indicesShape, idxDims);

    ChunkKdaBwdPrepareTilingContext ctx{
        context->GetNodeName(),
        hasAqk ? &aqkDims : nullptr,
        hasVNew ? &vNewDims : nullptr,
        hasDO ? &dODims : nullptr,
        hasH ? &hDims : nullptr,
        hasCu ? &cuDims : nullptr,
        hasIdx ? &idxDims : nullptr,
        ToPrepareDtype(aqkDesc->GetDataType()),
        ToPrepareDtype(vNewDesc->GetDataType()),
        ToPrepareDtype(dODesc->GetDataType()),
        ToPrepareDtype(hDesc->GetDataType()),
        *scale, *chunkSize, stateVFirst != nullptr && *stateVFirst,
        layout, static_cast<uint32_t>(platform.GetCoreNumAic()),
        static_cast<size_t>(platform.GetLibApiWorkSpaceSize()),
        platform.GetCurNpuArch() == NpuArch::DAV_3510,
        false,
        platform.GetCurNpuArch() == NpuArch::DAV_9201,
    };

    ChunkKdaBwdPrepareTilingProcessor processor(ctx, *tiling);
    if (!processor.Process()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "ChunkKdaBwdPrepare", processor.GetErrorMessage().c_str());
        return ge::GRAPH_FAILED;
    }

    const uint64_t tilingKey = GET_TPL_TILING_KEY(
        tiling->inputLayout, tiling->isVariable,
        static_cast<uint64_t>(processor.GetDoTokenMajor() ? 1 : 0));
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(processor.GetBlockDim());
    context->GetWorkspaceSizes(1)[0] = processor.GetWorkspaceSize();
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForChunkKdaBwdPrepare(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkKdaBwdPrepare)
    .Tiling(Tiling4ChunkKdaBwdPrepare)
    .TilingParse<ChunkKdaBwdPrepareCompileInfo>(TilingPrepareForChunkKdaBwdPrepare);

} // namespace optiling
