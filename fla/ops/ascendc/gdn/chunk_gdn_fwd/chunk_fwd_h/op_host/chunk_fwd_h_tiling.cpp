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
#include "../op_kernel/chunk_fwd_h_cp_plan.h"
#include "chunk_fwd_h_cp_planner.h"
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
    if (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201 &&
        layoutValue == GDN::FwdHLayout::BSND) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "layout", qkvLayout,
                                              "BNSD or NTD on DAV_9201");
        return ge::GRAPH_FAILED;
    }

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

    // P1: per-sequence chunk counts (ListInt attr #11, built by l0op from the
    // host-readable cu_seqlens). Empty/absent list keeps the uniform partition.
    // 均衡分区仅 DAV_2201 启用（白名单式，新芯片默认不进）。
    tilingCtx.seqChunkCounts = nullptr;
    tilingCtx.seqCount = 0;
    const bool socSupportsBalanced =
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201;
    if (socSupportsBalanced) {
        const auto *seqChunkList = attrPtr->GetListInt(ATTR_SEQ_CHUNK_COUNTS_IDX);
        if (seqChunkList != nullptr && seqChunkList->GetSize() > 0) {
            tilingCtx.seqChunkCounts = seqChunkList->GetData();
            tilingCtx.seqCount = static_cast<int64_t>(seqChunkList->GetSize());
        }
    }
    // 链摊满仅 DAV_2201 启用（白名单式）。
    tilingCtx.spreadChainsAllowed =
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201;

    if (tilingCtx.aicCoreNum == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "aicNum", "0",
            "platform must report at least one AIC core");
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
    processor.Process(plainTiling, blockDim, workspaceSize);

    // T16：dense 且总 head 任务数（batch × vNumHead）≤ 2×blockDim 时选 1（每
    // AIV 单 head 链，单 slot 大缓冲布局）；超限则 slot1 链缓冲与大缓冲重叠，走 T8。
    const bool denseT16Eligible = !plainTiling.isVariedLen &&
        plainTiling.batch * plainTiling.vNumHead <= 2 * static_cast<int64_t>(blockDim) &&
        plainTiling.seqlen > 0 &&
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201;

    using namespace GDN;
    uint64_t tilingKey = GET_TPL_TILING_KEY(
        gateDtypeToken,
        static_cast<uint64_t>(logicalVDim),
        static_cast<uint64_t>(useGk ? 1 : 0),
        static_cast<uint64_t>(useExp2 ? 1 : 0),
        static_cast<uint64_t>(stateDtypeToken == CHUNK_FWD_H_TPL_FP32 ? 1 : 0),
        static_cast<uint64_t>(stateVFirst ? 1 : 0),
        static_cast<uint64_t>(storeFinalState ? 1 : 0),
        static_cast<uint64_t>(denseT16Eligible ? 1 : 0));
    GDN::FwdHCpPlan cp{};
    const auto *cpList=attrPtr->GetListInt(13);
    const uint64_t effectiveSequences=tilingCtx.hasCuSeqlens ? tilingCtx.cuSeqlensDim0-1 : logicalBatch;
    bool hasEmpty=false;
    const auto *counts=attrPtr->GetListInt(ATTR_SEQ_CHUNK_COUNTS_IDX);
    if(counts) for(size_t i=0;i<counts->GetSize();++i) if(counts->GetData()[i]==0) hasEmpty=true;
    const bool cpDomain=!hasEmpty && ascendcPlatform.GetCurNpuArch()==NpuArch::DAV_3510 &&
        layoutValue==GDN::FwdHLayout::BNSD && (useGk || logicalVHeads/logicalKHeads<=16);
    const bool expectCp=cpDomain && chunk_fwd_h_t01::UseCp(effectiveSequences,logicalVHeads,tilingCtx.aicCoreNum);
    if (cpList && cpList->GetSize()) {
        auto reject=[&](const std::string &reason) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "cp_plan", reason);
            return ge::GRAPH_FAILED;
        };
        if (cpList->GetSize()!=GDN::FWD_H_CP_PLAN_WORDS || !expectCp)
            return reject("actual words="+std::to_string(cpList->GetSize())+"; expected="+std::to_string(GDN::FWD_H_CP_PLAN_WORDS)+"; route eligible="+std::to_string(expectCp));
        std::memcpy(&cp,cpList->GetData(),sizeof(cp));
        const std::string where="stage="+std::to_string(cp.stage)+"; sequence="+std::to_string(cp.sequence)+"; headBegin="+std::to_string(cp.headBegin)+"; ";
        try {
            if(cp.sequence<0 || cp.sequence>=static_cast<int64_t>(effectiveSequences) ||
               cp.bos<0 || cp.eos<=cp.bos || cp.eos>logicalSeqlen || cp.chunkOffset<0 ||
               cp.headBegin<0 || cp.headBegin>=logicalVHeads || cp.headBegin%8 ||
               cp.stage<1 || cp.stage>3 || cp.segments<1 || cp.segments>32)
                return reject(where+"invalid signed bounds; expected valid sequence/head, 0<=bos<eos<=T, stage1..3, S1..32");
            if(cp.aic!=tilingCtx.aicCoreNum || cp.sequences!=static_cast<int64_t>(effectiveSequences) ||
               cp.gateFp32!=(gateDtypeToken==CHUNK_FWD_H_TPL_FP32) ||
               cp.stateFp32!=(stateDtypeToken==CHUNK_FWD_H_TPL_FP32) ||
               cp.useGk!=useGk || cp.useExp2!=useExp2 || cp.stateVFirst!=stateVFirst ||
               cp.hasInitial!=plainTiling.useInitialState || cp.storeFinal!=storeFinalState || cp.summaryOffset!=0)
                return reject(where+"platform/dtype/attribute mismatch with validated descriptors");
            uint64_t expectedChunks=0;
            if(tilingCtx.hasCuSeqlens) {
                if(!counts || counts->GetSize()!=effectiveSequences) return reject(where+"missing packed chunk counts");
                for(int64_t i=0;i<cp.sequence;++i) expectedChunks=chunk_fwd_h_t01::Add(expectedChunks,counts->GetData()[i]);
                const auto *bounds=cuSeqlensTensor->GetData<int64_t>();
                if(!bounds || cp.bos!=bounds[cp.sequence] || cp.eos!=bounds[cp.sequence+1])
                    return reject(where+"packed bos/eos differ from cu_seqlens values");
                if(chunk_fwd_h_t01::CeilDiv(cp.eos-cp.bos,64)!=static_cast<uint64_t>(counts->GetData()[cp.sequence]))
                    return reject(where+"sequence length differs from packed chunk count");
            } else {
                expectedChunks=chunk_fwd_h_t01::Mul(cp.sequence,chunk_fwd_h_t01::CeilDiv(logicalSeqlen,64));
                if(cp.bos!=0 || cp.eos!=logicalSeqlen) return reject(where+"dense sequence bounds differ from [0,T)");
            }
            if(cp.chunkOffset!=static_cast<int64_t>(expectedChunks) || cp.physicalBatch!=(tilingCtx.hasCuSeqlens ? 0 : cp.sequence))
                return reject(where+"chunk offset/physical batch differs from descriptor-derived value");
            const auto wave=chunk_fwd_h_t01::PlanWave(cp.bos,cp.eos,cp.chunkOffset,cp.headBegin,
                logicalVHeads,tilingCtx.aicCoreNum,cp.segments,cp.stateFp32);
            if(cp.heads!=wave.heads || cp.segments!=wave.segments || cp.chunks!=static_cast<int64_t>(wave.chunks))
                return reject(where+"actual heads="+std::to_string(cp.heads)+"; expected="+std::to_string(wave.heads)+"; inconsistent segment/chunk count");
            for(uint32_t segment=0;segment<=wave.segments;++segment)
                if(cp.boundary[segment]!=static_cast<int64_t>(wave.boundary[segment])) return reject(where+"boundary mismatch at segment="+std::to_string(segment));
            if(cp.initOffset!=static_cast<int64_t>(wave.workspace.initial) || cp.rightOffset!=static_cast<int64_t>(wave.workspace.right) ||
               cp.guardOffset!=static_cast<int64_t>(wave.workspace.guard) || cp.bytes<static_cast<int64_t>(wave.workspace.total) || cp.bytes>200000000)
                return reject(where+"scratch layout mismatch; actual bytes="+std::to_string(cp.bytes)+"; minimum="+std::to_string(wave.workspace.total)+"; maximum=200000000");
            blockDim=cp.stage==1 ? wave.scanBlocks : cp.stage==2 ? wave.prefixBlocks : wave.replayBlocks;
            if(!blockDim) return reject(where+"empty stage; S1 permits only Replay stage3");
        } catch(const std::exception &error) { return reject(where+"planner exception: "+error.what()); }
        workspaceSize=tilingCtx.libApiWorkSpaceSize;
        tilingKey=GET_TPL_TILING_KEY(static_cast<uint64_t>(CHUNK_FWD_H_TPL_BF16),
                                   uint64_t(0),uint64_t(0),uint64_t(0),uint64_t(0),uint64_t(0),uint64_t(0),uint64_t(0));
        OP_LOGD(context->GetNodeName(),"CP stage=%ld S=%ld AIC=%ld Q=%lu key=%lu",cp.stage,cp.segments,
                cp.aic,effectiveSequences*logicalVHeads,tilingKey);
    } else if (expectCp) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "cp_plan",
            "CP route requires the internal Scan/Prefix/Replay launcher; received an empty plan");
        return ge::GRAPH_FAILED;
    }
    tiling.set_cpPlan(reinterpret_cast<int64_t *>(&cp));
    context->SetTilingKey(tilingKey);
    OP_LOGD(context->GetNodeName(), "tilingKey: %lu", static_cast<unsigned long>(tilingKey));

    context->SetBlockDim(blockDim);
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
