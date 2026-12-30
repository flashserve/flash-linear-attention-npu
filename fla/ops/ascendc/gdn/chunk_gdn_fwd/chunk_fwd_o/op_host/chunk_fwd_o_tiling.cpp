/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_fwd_o_tiling.cpp
 * \brief Thin aclnn/OPP tiling wrapper delegating to pure C++ processor.
 */

#include "chunk_fwd_o_tiling.h"
#include "chunk_fwd_o_tiling_processor.h"
#include "../op_kernel/chunk_fwd_o_tiling_key.h"
#include "op_common/log/log.h"
#include <register/op_impl_registry.h>
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {

static constexpr const char *OP_NAME = "ChunkFwdO";

namespace {
bool ToFwdODims(const gert::StorageShape *src, FwdOShapeDims &dst)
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
} // namespace

ge::graphStatus Tiling4ChunkFwdO(gert::TilingContext *context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4ChunkFwdO start.");
    ChunkFwdOTilingData *tiling = context->GetTilingData<ChunkFwdOTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto attrPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrPtr);

    auto qInputDesc = context->GetInputDesc(CHUNK_FWD_O_INPUT_Q_IDX);
    auto gInputDesc = context->GetInputDesc(CHUNK_FWD_O_INPUT_G_IDX);
    if (qInputDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "q");
        return ge::GRAPH_FAILED;
    }
    if (gInputDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "g");
        return ge::GRAPH_FAILED;
    }

    ge::DataType qDtype = qInputDesc->GetDataType();
    ge::DataType gDtype = gInputDesc->GetDataType();
    int64_t dataType = (qDtype == ge::DT_BF16) ? CHUNK_FWD_O_DTYPE_BF16 : CHUNK_FWD_O_DTYPE_FP16;
    int64_t gDataType = CHUNK_FWD_O_DTYPE_FP32;
    if (gDtype == ge::DT_BF16) {
        gDataType = CHUNK_FWD_O_DTYPE_BF16;
    } else if (gDtype == ge::DT_FLOAT16) {
        gDataType = CHUNK_FWD_O_DTYPE_FP16;
    }

    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicCoreNum = ascendcPlatform.GetCoreNumAic();
    size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    const bool *useExp2Ptr = attrPtr->GetAttrPointer<bool>(CHUNK_FWD_O_ATTR_USE_EXP2_IDX);
    const bool useExp2 = useExp2Ptr != nullptr ? *useExp2Ptr : false;
    const bool *stateVFirstPtr = attrPtr->GetAttrPointer<bool>(CHUNK_FWD_O_ATTR_STATE_V_FIRST_IDX);
    const bool stateVFirst = stateVFirstPtr != nullptr ? *stateVFirstPtr : false;
    const char *outputLayout = attrPtr->GetStr(CHUNK_FWD_O_ATTR_OUTPUT_LAYOUT_IDX);
    const auto npuArch = ascendcPlatform.GetCurNpuArch();
    const bool isA5 = npuArch == NpuArch::DAV_3510;
    const bool isA6 = npuArch == NpuArch::DAV_9201;
    if (useExp2 && !isA5 && !isA6) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            OP_NAME, "use_exp2", "true", "use_exp2=true is supported only on A5/A6");
        return ge::GRAPH_FAILED;
    }

    FwdOShapeDims qDims, kDims, vDims, hDims, gDims, cuDims, offDims;
    const bool hasQ = ToFwdODims(context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_Q_IDX), qDims);
    const bool hasK = ToFwdODims(context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_K_IDX), kDims);
    const bool hasV = ToFwdODims(context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_V_IDX), vDims);
    const bool hasH = ToFwdODims(context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_H_IDX), hDims);
    const bool hasG = ToFwdODims(context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_G_IDX), gDims);
    const bool hasCu = ToFwdODims(context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_SEQLENS_IDX), cuDims);
    const bool hasOff = ToFwdODims(context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_CHUNK_OFFSETS_IDX), offDims);

    ChunkFwdOTilingContext ctx{
        context->GetNodeName(),
        hasQ ? &qDims : nullptr,
        hasK ? &kDims : nullptr,
        hasV ? &vDims : nullptr,
        hasH ? &hDims : nullptr,
        hasG ? &gDims : nullptr,
        hasCu ? &cuDims : nullptr,
        hasOff ? &offDims : nullptr,
        *(attrPtr->GetAttrPointer<double>(CHUNK_FWD_O_ATTR_SCALE_IDX)),
        *(attrPtr->GetAttrPointer<int64_t>(CHUNK_FWD_O_ATTR_CHUNK_SIZE_IDX)),
        dataType,
        gDataType,
        useExp2,
        stateVFirst,
        outputLayout,
        isA5,
        aicCoreNum,
        sysWorkspaceSize,
        isA6,
        npuArch == NpuArch::DAV_2201,
    };

    ChunkFwdOTilingProcessor processor(ctx, *tiling);
    if (!processor.Process()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "ChunkFwdO", processor.GetErrorMessage().c_str());
        return ge::GRAPH_FAILED;
    }
    using namespace GDN;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(useExp2 ? 1 : 0),
                                                  processor.GetOutputTokenFirst());
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(aicCoreNum);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = processor.GetWorkspaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForChunkFwdO(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkFwdO)
    .Tiling(Tiling4ChunkFwdO)
    .TilingParse<ChunkFwdOCompileInfo>(TilingPrepareForChunkFwdO);

} // namespace optiling
