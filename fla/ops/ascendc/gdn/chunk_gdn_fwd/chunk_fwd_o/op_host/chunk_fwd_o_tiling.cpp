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
 * \brief
 */

#include "chunk_fwd_o_tiling.h"
#include "chunk_fwd_o_tiling_processor.h"
#include "../op_kernel/chunk_fwd_o_tiling_key.h"
#include <register/op_impl_registry.h>
#include "tiling_base/data_copy_transpose_tiling.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {

static constexpr const char *OP_NAME = "ChunkFwdO";

static void ChunkFwdOTilingDataPrint(gert::TilingContext *context, const ChunkFwdOTilingData &tiling)
{
    auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, ">>>>>>>>>>>>>>> Start to print ChunkFwdO tiling data <<<<<<<<<<<<<<<<");
    OP_LOGD(nodeName, "=== batch: %ld", tiling.shapeBatch);
    OP_LOGD(nodeName, "=== seqlen: %ld", tiling.seqlen);
    OP_LOGD(nodeName, "=== kNumHead: %ld", tiling.kNumHead);
    OP_LOGD(nodeName, "=== vNumHead: %ld", tiling.vNumHead);
    OP_LOGD(nodeName, "=== kHeadDim: %ld", tiling.kHeadDim);
    OP_LOGD(nodeName, "=== vHeadDim: %ld", tiling.vHeadDim);
    OP_LOGD(nodeName, "=== chunkSize: %ld", tiling.chunkSize);
    OP_LOGD(nodeName, "=== dataType: %ld", tiling.dataType);
    OP_LOGD(nodeName, "=== gDataType: %ld", tiling.gDataType);
    OP_LOGD(nodeName, "=== isVariedLen: %ld", tiling.isVariedLen);
    OP_LOGD(nodeName, "=== tokenBatch: %ld", tiling.tokenBatch);
    OP_LOGD(nodeName, "=== outputLayout: %ld", tiling.outputLayout);
    OP_LOGD(nodeName, "=== chunkNum: %ld", tiling.chunkNum);
    OP_LOGD(nodeName, "=== hvPerHk: %ld", tiling.hvPerHk);
    OP_LOGD(nodeName, "=== taskGroupSize: %ld", tiling.taskGroupSize);
    OP_LOGD(nodeName, "=== numChunksPerBatch: %ld", tiling.numChunksPerBatch);
    OP_LOGD(nodeName, "=== scale: %f", tiling.scale);
    OP_LOGD(nodeName, ">>>>>>>>>>>>>>> Print ChunkFwdO tiling data end <<<<<<<<<<<<<<<<");
}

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
    if (aicCoreNum == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "aicCoreNum", "0",
            "platform must report at least one AIC core");
        return ge::GRAPH_FAILED;
    }
    size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    const double *scalePtr = attrPtr->GetAttrPointer<double>(CHUNK_FWD_O_ATTR_SCALE_IDX);
    const int64_t *chunkSizePtr = attrPtr->GetAttrPointer<int64_t>(CHUNK_FWD_O_ATTR_CHUNK_SIZE_IDX);
    if (scalePtr == nullptr || chunkSizePtr == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "attrs");
        return ge::GRAPH_FAILED;
    }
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

    ChunkFwdOTilingContext ctx{
        context->GetNodeName(),
        context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_Q_IDX),
        context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_K_IDX),
        context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_V_IDX),
        context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_H_IDX),
        context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_G_IDX),
        context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_SEQLENS_IDX),
        context->GetOptionalInputShape(CHUNK_FWD_O_INPUT_CHUNK_OFFSETS_IDX),
        *scalePtr,
        *chunkSizePtr,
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
    if (processor.Process() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    using namespace GDN;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(useExp2 ? 1 : 0),
                                                  processor.GetOutputTokenFirst());
    context->SetTilingKey(tilingKey);

    context->SetBlockDim(aicCoreNum);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "workspace");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = processor.GetWorkspaceSize();
    OP_LOGD(context->GetNodeName(),"workspace = [%zu]", currentWorkspace[0]);

    ChunkFwdOTilingDataPrint(context, *tiling);
    OP_LOGD(context->GetNodeName(), "Tiling4ChunkFwdO end.");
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
