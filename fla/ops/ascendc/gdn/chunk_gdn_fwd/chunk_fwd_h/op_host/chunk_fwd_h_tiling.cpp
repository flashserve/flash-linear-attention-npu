/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_fwd_h_tiling.cpp
 * \brief
 */

#include "../op_kernel/chunk_fwd_h_struct.h"
#include "graph/utils/type_utils.h"
#include <cstring>

#include "chunk_fwd_h_tiling.h"
#include <register/op_impl_registry.h>
#include "tiling_base/data_copy_transpose_tiling.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/chunk_fwd_h_tiling_key.h"
#include "chunk_fwd_h_tiling_processor.h"

namespace optiling {

static bool ChunkFwdHDtypeToTemplateToken(ge::DataType dtype, uint64_t &token)
{
    using namespace GDN;
    if (dtype == ge::DT_BF16) {
        token = CHUNK_FWD_H_TPL_BF16;
        return true;
    }
    if (dtype == ge::DT_FLOAT) {
        token = CHUNK_FWD_H_TPL_FP32;
        return true;
    }
    return false;
}

static constexpr size_t INPUT_K_IDX = 0;
static constexpr size_t INPUT_W_IDX = 1;
static constexpr size_t INPUT_U_IDX = 2;
static constexpr size_t INPUT_G_IDX = 3;
static constexpr size_t INPUT_GK_IDX = 4;
static constexpr size_t INPUT_INITIAL_STATE_IDX = 5;
static constexpr size_t INPUT_SEQLENS_IDX = 6;
static constexpr size_t INPUT_CHUNK_INDICES_IDX = 7;
static constexpr size_t OUTPUT_FINAL_STATE_IDX = 2;

static constexpr size_t ATTR_STORE_FINAL_STATE_IDX = 0;
static constexpr size_t ATTR_CHUNK_SIZE_IDX = 1;
static constexpr size_t ATTR_SAVE_NEW_VALUE_IDX = 2;
static constexpr size_t ATTR_USE_EXP2_IDX = 3;
static constexpr size_t ATTR_STATE_V_FIRST_IDX = 4;
static constexpr size_t ATTR_LOGICAL_BATCH_IDX = 5;
static constexpr size_t ATTR_LOGICAL_SEQLEN_IDX = 6;
static constexpr size_t ATTR_LOGICAL_K_HEADS_IDX = 7;
static constexpr size_t ATTR_LOGICAL_V_HEADS_IDX = 8;
static constexpr size_t ATTR_LOGICAL_K_DIM_IDX = 9;
static constexpr size_t ATTR_LOGICAL_V_DIM_IDX = 10;
static constexpr size_t ATTR_SEQ_CHUNK_COUNTS_IDX = 11;
static constexpr size_t ATTR_LAYOUT_IDX = 12;

static constexpr int64_t V_DIM_128 = 128;
static constexpr int64_t K_DIM_128 = 128;
static constexpr int64_t CHUNK_SIZE_64 = 64;

static void ChunkFwdHTilingDataPrint(gert::TilingContext *context, ChunkFwdHTilingData &tiling)
{
    auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, ">>>>>>>>>>>>>>> Start to print ChunkFwdH tiling data <<<<<<<<<<<<<<<<");
    OP_LOGD(nodeName, "=== batch: %ld", tiling.get_batch());
    OP_LOGD(nodeName, "=== seqlen: %ld", tiling.get_seqlen());
    OP_LOGD(nodeName, "=== kNumHead: %ld", tiling.get_kNumHead());
    OP_LOGD(nodeName, "=== vNumHead: %ld", tiling.get_vNumHead());
    OP_LOGD(nodeName, "=== kHeadDim: %ld", tiling.get_kHeadDim());
    OP_LOGD(nodeName, "=== vHeadDim: %ld", tiling.get_vHeadDim());
    OP_LOGD(nodeName, "=== chunkSize: %ld", tiling.get_chunkSize());
    OP_LOGD(nodeName, "=== useInitialState: %ld", tiling.get_useInitialState());
    OP_LOGD(nodeName, "=== storeFinalState: %ld", tiling.get_storeFinalState());
    OP_LOGD(nodeName, "=== isVariedLen: %ld", tiling.get_isVariedLen());
    OP_LOGD(nodeName, "=== shapeBatch: %ld", tiling.get_shapeBatch());
    OP_LOGD(nodeName, "=== tokenBatch: %ld", tiling.get_tokenBatch());
    OP_LOGD(nodeName, ">>>>>>>>>>>>>>> Print ChunkFwdH tiling data end <<<<<<<<<<<<<<<<");
}

ge::graphStatus Tiling4ChunkFwdH(gert::TilingContext *context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4ChunkFwdH start.");
    ChunkFwdHTilingData tiling;

    auto cuSeqlensTensor = context->GetOptionalInputTensor(INPUT_SEQLENS_IDX);
    auto initialStateTensor = context->GetOptionalInputTensor(INPUT_INITIAL_STATE_IDX);
    bool useInitialState = initialStateTensor != nullptr;
    auto gTensor = context->GetOptionalInputTensor(INPUT_G_IDX);
    auto gkTensor = context->GetOptionalInputTensor(INPUT_GK_IDX);
    bool useG = gTensor != nullptr;
    bool useGk = gkTensor != nullptr;
    OP_CHECK_IF(useG == useGk,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    context->GetNodeName(), "g,gk",
                    std::string("g=") + (useG ? "present" : "absent") +
                        ",gk=" + (useGk ? "present" : "absent"),
                    "exactly one of g and gk must be provided"),
                return ge::GRAPH_FAILED);
    auto gateTensor = useGk ? gkTensor : gTensor;

    uint64_t gateDtypeToken = 0;
    // g/gk 仅支持 BF16/FP32，本处是唯一 dtype 校验门；
    // 扩展 dtype 时需同步评估 gated 复用支持面。
    OP_CHECK_IF(!ChunkFwdHDtypeToTemplateToken(gateTensor->GetDataType(), gateDtypeToken),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context->GetNodeName(), useGk ? "gk" : "g",
                    ge::TypeUtils::DataTypeToSerialString(gateTensor->GetDataType()),
                    "BF16 or FP32"),
                return ge::GRAPH_FAILED);

    auto attrPtr = context->GetAttrs();
    bool storeFinalState = *(attrPtr->GetAttrPointer<bool>(ATTR_STORE_FINAL_STATE_IDX));
    int64_t chunkSize = *(attrPtr->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE_IDX));
    bool saveNewValue = *(attrPtr->GetAttrPointer<bool>(ATTR_SAVE_NEW_VALUE_IDX));
    bool useExp2 = *(attrPtr->GetAttrPointer<bool>(ATTR_USE_EXP2_IDX));
    bool stateVFirst = *(attrPtr->GetAttrPointer<bool>(ATTR_STATE_V_FIRST_IDX));
    const char *qkvLayout = attrPtr->GetStr(ATTR_LAYOUT_IDX);
    if (qkvLayout == nullptr) {
        qkvLayout = "BNSD";
    }
    OP_CHECK_IF(std::strcmp(qkvLayout, "BNSD") != 0 && std::strcmp(qkvLayout, "BSND") != 0 &&
                    std::strcmp(qkvLayout, "NTD") != 0 && std::strcmp(qkvLayout, "TND") != 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "layout", qkvLayout,
                                                      "one of BNSD, BSND, NTD or TND"),
                return ge::GRAPH_FAILED);
    const int64_t layoutValue =
        (std::strcmp(qkvLayout, "BSND") == 0 || std::strcmp(qkvLayout, "TND") == 0)
            ? GDN::FwdHLayout::BSND : GDN::FwdHLayout::BNSD;
    int64_t logicalBatch = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_BATCH_IDX));
    int64_t logicalSeqlen = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_SEQLEN_IDX));
    int64_t logicalKHeads = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_K_HEADS_IDX));
    int64_t logicalVHeads = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_V_HEADS_IDX));
    int64_t logicalKDim = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_K_DIM_IDX));
    int64_t logicalVDim = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_V_DIM_IDX));

    ge::DataType resolvedStateDataType = ge::DT_FLOAT;
    if (useInitialState) {
        resolvedStateDataType = initialStateTensor->GetDataType();
    } else if (storeFinalState) {
        auto finalStateDesc = context->GetOutputDesc(OUTPUT_FINAL_STATE_IDX);
        OP_CHECK_IF(finalStateDesc == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "final_state"),
                    return ge::GRAPH_FAILED);
        resolvedStateDataType = finalStateDesc->GetDataType();
    }
    uint64_t stateDtypeToken = 0;
    OP_CHECK_IF(!ChunkFwdHDtypeToTemplateToken(resolvedStateDataType, stateDtypeToken),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context->GetNodeName(), "state",
                    ge::TypeUtils::DataTypeToSerialString(resolvedStateDataType),
                    "BF16 or FP32"),
                return ge::GRAPH_FAILED);

    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    ChunkFwdHTilingContext tilingCtx{};
    tilingCtx.seqlen = logicalSeqlen;
    tilingCtx.kNumHead = logicalKHeads;
    tilingCtx.kHeadDim = logicalKDim;
    tilingCtx.vNumHead = logicalVHeads;
    tilingCtx.vHeadDim = logicalVDim;
    tilingCtx.shapeBatchDim = logicalBatch;
    tilingCtx.hasCuSeqlens = cuSeqlensTensor != nullptr;
    tilingCtx.cuSeqlensDim0 =
        cuSeqlensTensor != nullptr ? cuSeqlensTensor->GetStorageShape().GetDim(0) : 0;
    tilingCtx.useInitialState = useInitialState;
    tilingCtx.storeFinalState = storeFinalState;
    tilingCtx.layout = layoutValue;
    tilingCtx.chunkSize = chunkSize;
    tilingCtx.aicCoreNum = ascendcPlatform.GetCoreNumAic();
    // gated 复用 eligible（与 kernel 谓词 FwdHGatedReusable 同条件）；仅 DAV_2201
    // ——其余芯片 kernel 无 gated 分支，置 eligible 反致 blockDim/workspace 偏差。
    tilingCtx.gatedEligible = useG &&
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201;
    tilingCtx.libApiWorkSpaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    tilingCtx.cpStateFp32 = resolvedStateDataType == ge::DT_FLOAT;
    tilingCtx.cpEligible = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201;
    tilingCtx.noUserWorkspace = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201;

    // 均衡分区与链摊满支持 DAV_2201 与 DAV_9201（超 coreBoundCount 容量自动回退均分）。
    tilingCtx.seqChunkCounts = nullptr;
    tilingCtx.seqCount = 0;
    const bool socSupportsBalanced =
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201 ||
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201;
    if (socSupportsBalanced) {
        const auto *seqChunkList = attrPtr->GetListInt(ATTR_SEQ_CHUNK_COUNTS_IDX);
        if (seqChunkList != nullptr && seqChunkList->GetSize() > 0) {
            tilingCtx.seqChunkCounts = seqChunkList->GetData();
            tilingCtx.seqCount = static_cast<int64_t>(seqChunkList->GetSize());
        }
    }
    tilingCtx.spreadChainsAllowed = socSupportsBalanced;

    if (tilingCtx.aicCoreNum == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "aicNum", "0",
            "platform must report at least one AIC core");
        return ge::GRAPH_FAILED;
    }

    if (tilingCtx.hasCuSeqlens && tilingCtx.cuSeqlensDim0 < 2) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "cu_seqlens",
            std::to_string(tilingCtx.cuSeqlensDim0),
            "cu_seqlens length must be at least 2");
        return ge::GRAPH_FAILED;
    }
    if (logicalBatch <= 0 || logicalSeqlen <= 0 || logicalKHeads <= 0 || logicalVHeads <= 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "B,T,HK,HV",
            std::to_string(logicalBatch) + "," + std::to_string(logicalSeqlen) + "," +
                std::to_string(logicalKHeads) + "," + std::to_string(logicalVHeads),
            "batch, sequence length and head counts must be positive");
        return ge::GRAPH_FAILED;
    }
    if (logicalKDim != K_DIM_128 || logicalVDim != V_DIM_128 || chunkSize != CHUNK_SIZE_64) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "K,V,chunk_size",
            std::to_string(logicalKDim) + "," + std::to_string(logicalVDim) + "," +
                std::to_string(chunkSize),
            "requires K=128, V=128 and chunk_size=64");
        return ge::GRAPH_FAILED;
    }
    if (!saveNewValue) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "save_new_value", "false", "must be true");
        return ge::GRAPH_FAILED;
    }
    if ((useG && logicalVHeads % logicalKHeads != 0) || (useGk && logicalKHeads != logicalVHeads)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "HK,HV",
            std::string("use_g=") + (useG ? "true" : "false") +
                ",use_gk=" + (useGk ? "true" : "false") +
                ",HK=" + std::to_string(logicalKHeads) + ",HV=" + std::to_string(logicalVHeads),
            "g-only requires HV divisible by HK; gk-only requires HK equal to HV");
        return ge::GRAPH_FAILED;
    }

    ::ChunkFwdHPlainTilingData plainTiling{};
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    ChunkFwdHTilingProcessor processor(tilingCtx);
    uint64_t cpMinChunks = 0;
    processor.Process(plainTiling, blockDim, workspaceSize, &cpMinChunks);

    const bool cpArch22 = tilingCtx.cpEligible && plainTiling.cpSegments >= CHUNK_FWD_H_A2_CP_MIN_SEGMENTS;
    // 普通扫描仅在定长且每个 AIV 最多处理一个 head 时使用 T16。
    const bool denseT16Eligible = !plainTiling.isVariedLen &&
        plainTiling.batch * plainTiling.vNumHead <= 2 * static_cast<int64_t>(blockDim) &&
        plainTiling.seqlen > 0 &&
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201;

    // CP 始终保存内部段状态，仅 FP32 路径使用 T16。公开末态仍由 tiling.storeFinalState 控制。
    const bool storeScanState = cpArch22 || storeFinalState;
    const bool useT16 = cpArch22 ? tilingCtx.cpStateFp32 : denseT16Eligible;
    using namespace GDN;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(
        gateDtypeToken,
        static_cast<uint64_t>(logicalVDim),
        static_cast<uint64_t>(useGk ? 1 : 0),
        static_cast<uint64_t>(useExp2 ? 1 : 0),
        static_cast<uint64_t>(stateDtypeToken == CHUNK_FWD_H_TPL_FP32 ? 1 : 0),
        static_cast<uint64_t>(stateVFirst ? 1 : 0),
        static_cast<uint64_t>(storeScanState),
        static_cast<uint64_t>(useT16),
        static_cast<uint64_t>(cpArch22));
    context->SetTilingKey(tilingKey);
    OP_LOGD(context->GetNodeName(), "tilingKey: %lu", static_cast<unsigned long>(tilingKey));

    OP_LOGD(context->GetNodeName(),
            "ChunkFwdH plan path=%s chains=%ld minChunks=%lu segments=%ld block=%u offset=%ld bytes=%zu key=%lu",
            cpArch22 ? (tilingCtx.cpStateFp32 ? "cp_fp32" : "cp_bf16_mixed") :
                (plainTiling.gatedEngine ? "gated" : "generic"),
            plainTiling.batch * plainTiling.vNumHead, static_cast<unsigned long>(cpMinChunks),
            plainTiling.cpSegments, blockDim,
            plainTiling.cpWorkspaceOffset, workspaceSize, static_cast<unsigned long>(tilingKey));
    context->SetBlockDim(blockDim);
    if (cpArch22) {
        constexpr uint32_t scheduleMode = 1;
        const auto scheduleRc = context->SetScheduleMode(scheduleMode);
        OP_CHECK_IF(
            scheduleRc != ge::GRAPH_SUCCESS,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context->GetNodeName(), "tiling",
                "SetScheduleMode failed: mode=" + std::to_string(scheduleMode) +
                    ", actual status=" + std::to_string(scheduleRc) +
                    ", expected status=" + std::to_string(ge::GRAPH_SUCCESS) +
                    ", cpSegments=" + std::to_string(plainTiling.cpSegments) +
                    ", blockDim=" + std::to_string(blockDim)),
            return ge::GRAPH_FAILED);
    }
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = workspaceSize;
    OP_LOGD(context->GetNodeName(),"workspace = [%zu]", currentWorkspace[0]);

    tiling.set_batch(plainTiling.batch);
    tiling.set_seqlen(plainTiling.seqlen);
    tiling.set_kNumHead(plainTiling.kNumHead);
    tiling.set_vNumHead(plainTiling.vNumHead);
    tiling.set_kHeadDim(plainTiling.kHeadDim);
    tiling.set_vHeadDim(plainTiling.vHeadDim);
    tiling.set_chunkSize(plainTiling.chunkSize);
    tiling.set_useInitialState(plainTiling.useInitialState);
    tiling.set_storeFinalState(plainTiling.storeFinalState);
    tiling.set_isVariedLen(plainTiling.isVariedLen);
    tiling.set_shapeBatch(plainTiling.shapeBatch);
    tiling.set_tokenBatch(plainTiling.tokenBatch);
    tiling.set_layout(plainTiling.layout);
    tiling.set_vWorkspaceOffset(plainTiling.vWorkspaceOffset);
    tiling.set_vUpdateWorkspaceOffset(plainTiling.vUpdateWorkspaceOffset);
    tiling.set_kDecayWorkspaceOffset(plainTiling.kDecayWorkspaceOffset);
    tiling.set_hWorkspaceOffset(plainTiling.hWorkspaceOffset);
    tiling.set_coreBoundCount(plainTiling.coreBoundCount);
    tiling.set_coreTaskBounds(plainTiling.coreTaskBounds);
    tiling.set_gatedEngine(plainTiling.gatedEngine);
    tiling.set_cpSegments(plainTiling.cpSegments);
    tiling.set_cpWorkspaceOffset(plainTiling.cpWorkspaceOffset);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    ChunkFwdHTilingDataPrint(context, tiling);
    OP_LOGD(context->GetNodeName(), "Tiling4ChunkFwdH end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForChunkFwdH(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkFwdH)
    .Tiling(Tiling4ChunkFwdH)
    .TilingParse<ChunkFwdHCompileInfo>(TilingPrepareForChunkFwdH);

} // namespace optiling
