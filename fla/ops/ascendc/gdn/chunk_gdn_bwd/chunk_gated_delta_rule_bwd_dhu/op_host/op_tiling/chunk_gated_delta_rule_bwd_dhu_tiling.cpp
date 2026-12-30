/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_gated_delta_rule_bwd_dhu_tiling.cpp
 * \brief Thin aclnn/OPP tiling wrapper delegating to pure C++ processor.
 */

#include "../../op_kernel/chunk_gated_delta_rule_bwd_dhu_struct.h"
#include <cstring>

#include "chunk_gated_delta_rule_bwd_dhu_tiling.h"
#include "op_common/log/log.h"
#include <register/op_impl_registry.h>
#include "platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {

namespace {

bool ToDhuDims(const gert::StorageShape *src, DhuShapeDims &dst)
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

DhuDataType ToDhuDataType(ge::DataType dtype)
{
    if (dtype == ge::DT_BF16) {
        return DhuDataType::BF16;
    }
    if (dtype == ge::DT_FLOAT) {
        return DhuDataType::FP32;
    }
    if (dtype == ge::DT_FLOAT16) {
        return DhuDataType::FP16;
    }
    return DhuDataType::OTHER;
}

void ChunkGatedDeltaRuleBwdDhuTilingDataPrint(
    gert::TilingContext *context, const ChunkGatedDeltaRuleBwdDhuTilingData &tiling)
{
    const auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, "ChunkGatedDeltaRuleBwdDhu B=%ld HK=%ld HV=%ld T=%ld K=%ld V=%ld chunks=%ld",
            tiling.B, tiling.HK, tiling.HV, tiling.T, tiling.K, tiling.V, tiling.totalChunkNum);
}

} // namespace

ge::graphStatus Tiling4ChunkGatedDeltaRuleBwdDhu(gert::TilingContext *context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4ChunkGatedDeltaRuleBwdDhu start.");
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    ChunkGatedDeltaRuleBwdDhuTilingData *tiling =
        context->GetTilingData<ChunkGatedDeltaRuleBwdDhuTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto attrPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrPtr);

    auto qInputDesc = context->GetInputDesc(CGDR_BWD_DHU_INPUT_Q_IDX);
    auto gInputDesc = context->GetOptionalInputDesc(CGDR_BWD_DHU_INPUT_G_IDX);
    auto gkInputDesc = context->GetOptionalInputDesc(CGDR_BWD_DHU_INPUT_GK_IDX);
    auto gInputShape = context->GetOptionalInputShape(CGDR_BWD_DHU_INPUT_G_IDX);
    auto gkInputShape = context->GetOptionalInputShape(CGDR_BWD_DHU_INPUT_GK_IDX);
    auto h0InputShape = context->GetOptionalInputShape(CGDR_BWD_DHU_INPUT_H0_IDX);
    if (qInputDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "q");
        return ge::GRAPH_FAILED;
    }

    const bool hasG = gInputShape != nullptr;
    const bool hasGk = gkInputShape != nullptr;
    const ge::DataType gateDataType =
        hasG ? gInputDesc->GetDataType() : (hasGk ? gkInputDesc->GetDataType() : ge::DT_FLOAT);

    const double *scalePtr = attrPtr->GetAttrPointer<double>(CGDR_BWD_DHU_ATTR_SCALE_IDX);
    const int32_t *chunkSizePtr = attrPtr->GetAttrPointer<int32_t>(CGDR_BWD_DHU_ATTR_CHUNK_SIZE_IDX);
    const bool *useExp2Ptr = attrPtr->GetAttrPointer<bool>(CGDR_BWD_DHU_ATTR_USE_EXP2_IDX);
    const bool *stateVFirstPtr = attrPtr->GetAttrPointer<bool>(CGDR_BWD_DHU_ATTR_STATE_V_FIRST_IDX);
    const char *qkvLayout = attrPtr->GetStr(CGDR_BWD_DHU_ATTR_LAYOUT_IDX);
    if (qkvLayout == nullptr) {
        qkvLayout = "BNSD";
    }
    OP_CHECK_IF(std::strcmp(qkvLayout, "BNSD") != 0 && std::strcmp(qkvLayout, "BSND") != 0 &&
                    std::strcmp(qkvLayout, "NTD") != 0 && std::strcmp(qkvLayout, "TND") != 0,
                OP_LOGE_WITH_INVALID_ATTR(context->GetNodeName(), "layout", qkvLayout, "BNSD, BSND, NTD or TND"),
                return ge::GRAPH_FAILED);
    const int64_t layoutValue =
        (std::strcmp(qkvLayout, "BSND") == 0 || std::strcmp(qkvLayout, "TND") == 0)
            ? GDN::DhuLayout::BSND : GDN::DhuLayout::BNSD;

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    DhuShapeDims qDims, kDims, wDims, dODims, dvDims, gDims, gkDims, cuDims, idxDims;
    const bool hasQ = ToDhuDims(context->GetRequiredInputShape(CGDR_BWD_DHU_INPUT_Q_IDX), qDims);
    const bool hasK = ToDhuDims(context->GetRequiredInputShape(CGDR_BWD_DHU_INPUT_K_IDX), kDims);
    const bool hasW = ToDhuDims(context->GetRequiredInputShape(CGDR_BWD_DHU_INPUT_W_IDX), wDims);
    const bool hasDO = ToDhuDims(context->GetRequiredInputShape(CGDR_BWD_DHU_INPUT_DO_IDX), dODims);
    const bool hasDV = ToDhuDims(context->GetRequiredInputShape(CGDR_BWD_DHU_INPUT_DV_IDX), dvDims);
    const bool hasGDims = ToDhuDims(gInputShape, gDims);
    const bool hasGkDims = ToDhuDims(gkInputShape, gkDims);
    const bool hasCuDims = ToDhuDims(context->GetOptionalInputShape(CGDR_BWD_DHU_INPUT_CU_SEQLENS_IDX), cuDims);
    const bool hasIdxDims = ToDhuDims(context->GetOptionalInputShape(CGDR_BWD_DHU_INPUT_CHUNK_INDICES_IDX), idxDims);

    ChunkGatedDeltaRuleBwdDhuTilingContext ctx{
        context->GetNodeName(),
        hasQ ? &qDims : nullptr,
        hasK ? &kDims : nullptr,
        hasW ? &wDims : nullptr,
        hasDO ? &dODims : nullptr,
        hasDV ? &dvDims : nullptr,
        hasGDims ? &gDims : nullptr,
        hasGkDims ? &gkDims : nullptr,
        hasCuDims ? &cuDims : nullptr,
        hasIdxDims ? &idxDims : nullptr,
        ToDhuDataType(qInputDesc->GetDataType()),
        ToDhuDataType(gateDataType),
        hasG,
        hasGk,
        useExp2Ptr != nullptr ? *useExp2Ptr : false,
        stateVFirstPtr != nullptr ? *stateVFirstPtr : false,
        layoutValue,
        h0InputShape != nullptr,
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510,
        true,
        scalePtr != nullptr ? static_cast<double>(*scalePtr) : 1.0,
        chunkSizePtr != nullptr ? *chunkSizePtr : 64,
        ubSize,
        static_cast<uint32_t>(ascendcPlatform.GetCoreNumAic()),
        static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize()),
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201,
    };

    ChunkGatedDeltaRuleBwdDhuTilingProcessor processor(ctx, *tiling);
    if (!processor.Process()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "ChunkGatedDeltaRuleBwdDhu", processor.GetErrorMessage().c_str());
        return ge::GRAPH_FAILED;
    }

    using namespace GDN;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(
        static_cast<uint64_t>(processor.GetQDataTypeKey()),
        static_cast<uint64_t>(processor.GetGDataTypeKey()),
        static_cast<uint64_t>(tiling->V),
        static_cast<uint64_t>(ctx.hasGk ? 1 : 0),
        static_cast<uint64_t>(processor.GetDoTokenMajor() ? 1 : 0));

    context->SetTilingKey(tilingKey);
    context->SetBlockDim(processor.GetBlockDim());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = processor.GetWorkspaceSize();
    context->SetScheduleMode(1);
    ChunkGatedDeltaRuleBwdDhuTilingDataPrint(context, *tiling);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForChunkGatedDeltaRuleBwdDhu(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkGatedDeltaRuleBwdDhu)
    .Tiling(Tiling4ChunkGatedDeltaRuleBwdDhu)
    .TilingParse<ChunkGatedDeltaRuleBwdDhuCompileInfo>(TilingPrepareForChunkGatedDeltaRuleBwdDhu);

} // namespace optiling
