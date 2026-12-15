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
 * \brief Tiling implementation for chunk_gated_delta_rule_bwd_dhu.
 */

#include "../../op_kernel/chunk_gated_delta_rule_bwd_dhu_struct.h"
#include <cstring>

#include "chunk_gated_delta_rule_bwd_dhu_tiling.h"
#include <register/op_impl_registry.h>
#include "platform/platform_ascendc.h"

namespace optiling {

namespace {

void ChunkGatedDeltaRuleBwdDhuTilingDataPrint(
    gert::TilingContext *context, const ChunkGatedDeltaRuleBwdDhuTilingData &tiling)
{
    const auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, ">>>>>>>>>>>>>>> Start to print ChunkGatedDeltaRuleBwdDhu tiling data <<<<<<<<<<<<<<<<");
    OP_LOGD(nodeName, "=== B: %ld", tiling.B);
    OP_LOGD(nodeName, "=== HK: %ld", tiling.HK);
    OP_LOGD(nodeName, "=== HV: %ld", tiling.HV);
    OP_LOGD(nodeName, "=== T: %ld", tiling.T);
    OP_LOGD(nodeName, "=== K: %ld", tiling.K);
    OP_LOGD(nodeName, "=== V: %ld", tiling.V);
    OP_LOGD(nodeName, "=== HRatio: %ld", tiling.HRatio);
    OP_LOGD(nodeName, "=== chunkSize: %ld", tiling.chunkSize);
    OP_LOGD(nodeName, "=== chunkNumForT: %ld", tiling.chunkNumForT);
    OP_LOGD(nodeName, "=== totalChunkNum: %ld", tiling.totalChunkNum);
    OP_LOGD(nodeName, "=== chunkTaskNum: %ld", tiling.chunkTaskNum);
    OP_LOGD(nodeName, "=== seqNum: %ld", tiling.seqNum);
    OP_LOGD(nodeName, "=== headsPerTask: %ld", tiling.headsPerTask);
    OP_LOGD(nodeName, "=== headWindowNum: %ld", tiling.headWindowNum);
    OP_LOGD(nodeName, "=== taskNum: %ld", tiling.taskNum);
    OP_LOGD(nodeName, "=== isVariable: %ld", tiling.isVariable);
    OP_LOGD(nodeName, "=== hasDh0: %ld", tiling.hasDh0);
    OP_LOGD(nodeName, "=== dh0ClearCoreNum: %ld", tiling.dh0ClearCoreNum);
    OP_LOGD(nodeName, "=== dh0ClearElemsPerCore: %ld", tiling.dh0ClearElemsPerCore);
    OP_LOGD(nodeName, "=== dh0ClearTailElems: %ld", tiling.dh0ClearTailElems);
    OP_LOGD(nodeName, "=== hasGk: %ld", tiling.hasGk);
    OP_LOGD(nodeName, "=== stateVFirst: %ld", tiling.stateVFirst);
    OP_LOGD(nodeName, "=== workspaceElemsPerSubBlock: %ld", tiling.workspaceElemsPerSubBlock);
    OP_LOGD(nodeName, "=== qgWorkspaceOffset: %ld", tiling.qgWorkspaceOffset);
    OP_LOGD(nodeName, "=== stateWorkspaceOffset: %ld", tiling.stateWorkspaceOffset);
    OP_LOGD(nodeName, "=== dvStateWorkspaceOffset: %ld", tiling.dvStateWorkspaceOffset);
    OP_LOGD(nodeName, "=== termQWorkspaceOffset: %ld", tiling.termQWorkspaceOffset);
    OP_LOGD(nodeName, "=== dv2WorkspaceOffset: %ld", tiling.dv2WorkspaceOffset);
    OP_LOGD(nodeName, "=== termWWorkspaceOffset: %ld", tiling.termWWorkspaceOffset);
    OP_LOGD(nodeName, "=== qgWorkspaceElems: %ld", tiling.qgWorkspaceElems);
    OP_LOGD(nodeName, "=== stateWorkspaceElems: %ld", tiling.stateWorkspaceElems);
    OP_LOGD(nodeName, "=== dvStateWorkspaceElems: %ld", tiling.dvStateWorkspaceElems);
    OP_LOGD(nodeName, "=== termQWorkspaceElems: %ld", tiling.termQWorkspaceElems);
    OP_LOGD(nodeName, "=== dv2WorkspaceElems: %ld", tiling.dv2WorkspaceElems);
    OP_LOGD(nodeName, "=== termWWorkspaceElems: %ld", tiling.termWWorkspaceElems);
    OP_LOGD(nodeName, "=== vecRow: %ld", tiling.vecRow);
    OP_LOGD(nodeName, "=== scale: %f", tiling.scale);
    OP_LOGD(nodeName, ">>>>>>>>>>>>>>> Print ChunkGatedDeltaRuleBwdDhu tiling data end <<<<<<<<<<<<<<<<");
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

    if (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201 &&
        layoutValue == GDN::DhuLayout::BSND) {
        OP_LOGE_WITH_INVALID_ATTR(context->GetNodeName(), "layout", qkvLayout,
                                  "BNSD or NTD on DAV_9201");
        return ge::GRAPH_FAILED;
    }

    if(qInputDesc->GetDataType()==ge::DT_FLOAT && hasGk){
        if(ascendcPlatform.GetCurNpuArch()!=NpuArch::DAV_2201 || layoutValue!=GDN::DhuLayout::BNSD ||
            !gkInputDesc || gkInputDesc->GetDataType()!=ge::DT_FLOAT)return ge::GRAPH_FAILED;
        const auto &q=context->GetRequiredInputShape(0)->GetStorageShape();
        const auto &dv=context->GetRequiredInputShape(4)->GetStorageShape();
        if(q.GetDimNum()!=4 || dv.GetDimNum()!=4)return ge::GRAPH_FAILED;
        *tiling={};tiling->B=q.GetDim(0);tiling->HK=q.GetDim(1);tiling->HV=tiling->HK;
        tiling->T=q.GetDim(2);tiling->K=q.GetDim(3);tiling->V=dv.GetDim(3);tiling->HRatio=1;
        auto K=tiling->K,V=tiling->V;
        if(tiling->B<=0 || tiling->HV<=0 || tiling->T<=0 ||
            !((K==V && (K==60 || K==64 || K==100 || K==128 || K==256)) || (K==64 && V==32)))return ge::GRAPH_FAILED;
        if(!chunkSizePtr || *chunkSizePtr!=64)return ge::GRAPH_FAILED;
        tiling->chunkSize=64;tiling->chunkNumForT=(tiling->T+63)/64;tiling->scale=scalePtr?*scalePtr:1.;
        tiling->useExp2=useExp2Ptr && *useExp2Ptr;tiling->stateVFirst=stateVFirstPtr && *stateVFirstPtr;tiling->hasGk=1;
        auto *cu=context->GetOptionalInputTensor(CGDR_BWD_DHU_INPUT_CU_SEQLENS_IDX);
        const int64_t *bounds=cu?cu->GetData<int64_t>():nullptr;
        tiling->isVariable=bounds!=nullptr;tiling->seqNum=tiling->B;
        if(bounds){
            auto n=cu->GetShapeSize();if(n<2 || tiling->B!=1 || bounds[0]!=0 || bounds[n-1]!=tiling->T)return ge::GRAPH_FAILED;
            tiling->seqNum=n-1;
            for(int64_t i=0;i<n-1;++i){if(bounds[i+1]<bounds[i])return ge::GRAPH_FAILED;tiling->totalChunkNum+=(bounds[i+1]-bounds[i]+63)/64;}
        }else tiling->totalChunkNum=tiling->B*tiling->chunkNumForT;
        auto *dh0=context->GetOutputShape(1);tiling->hasDh0=dh0 && dh0->GetStorageShape().GetShapeSize()>0;
        tiling->taskNum=tiling->seqNum*tiling->HV*((V+31)/32);
        using namespace GDN;
        context->SetTilingKey(GET_TPL_TILING_KEY(10ULL,30ULL,128ULL,1ULL,0ULL,1ULL));
        context->SetBlockDim(std::max<int64_t>(1,std::min<int64_t>(ascendcPlatform.GetCoreNumAiv(),tiling->taskNum)));
        context->GetWorkspaceSizes(1)[0]=ascendcPlatform.GetLibApiWorkSpaceSize();
        if(!tiling->stateVFirst && (!tiling->isVariable || (K==V && (K==64 || K==128 || K==256)))) {
            const uint32_t aicNum=std::max<uint32_t>(1,ascendcPlatform.GetCoreNumAic());
            uint32_t sliceW=64U;
            if(K==256 && V==256) {
                const uint64_t seqHeads=static_cast<uint64_t>(tiling->seqNum)*static_cast<uint64_t>(tiling->HV);
                if(seqHeads*2ULL>=aicNum)sliceW=128U;
                else if(seqHeads*4ULL>=aicNum)sliceW=64U;
                else sliceW=32U;
                tiling->vecRow=sliceW;
            }
            const uint32_t slices=(V+sliceW-1)/sliceW;
            tiling->taskNum=tiling->seqNum*tiling->HV*slices;
            if(!KDA::Arch22::Pipeline64::MakeLayout(K,V,tiling->seqNum,tiling->HV*slices,1,
                aicNum,ascendcPlatform.GetLibApiWorkSpaceSize(),tiling->pipeline))
                return ge::GRAPH_FAILED;
            context->SetTilingKey(GET_TPL_TILING_KEY(10ULL,30ULL,128ULL,1ULL,0ULL,2ULL));
            context->SetBlockDim(tiling->pipeline.blocks);
            context->GetWorkspaceSizes(1)[0]=ascendcPlatform.GetLibApiWorkSpaceSize()+tiling->pipeline.bytes;
        }
        context->GetRawTilingData()->SetDataSize(sizeof(*tiling));return ge::GRAPH_SUCCESS;
    }
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    constexpr size_t dhtIndex = CGDR_BWD_DHU_INPUT_H0_IDX + 1;
    constexpr size_t dh0Index = 1;
    const auto *dhtDesc = context->GetOptionalInputShape(dhtIndex) == nullptr
        ? nullptr : context->GetOptionalInputDesc(dhtIndex);
    const auto *dh0Desc = h0InputShape == nullptr ? nullptr : context->GetOutputDesc(dh0Index);
    const bool dhtFp32 = dhtDesc != nullptr && dhtDesc->GetDataType() == ge::DT_FLOAT;
    const bool dh0Fp32 = dh0Desc != nullptr && dh0Desc->GetDataType() == ge::DT_FLOAT;
    const auto arch = ascendcPlatform.GetCurNpuArch();
    const auto qType = qInputDesc->GetDataType();
    const bool vFirst = stateVFirstPtr != nullptr && *stateVFirstPtr;
    const auto *dvShape = context->GetRequiredInputShape(CGDR_BWD_DHU_INPUT_DV_IDX);
    if (qType == ge::DT_FLOAT &&
        (arch != NpuArch::DAV_2201 || vFirst || !hasG || hasGk ||
         (chunkSizePtr != nullptr && *chunkSizePtr != 64) || gateDataType != ge::DT_FLOAT ||
         dvShape == nullptr || dvShape->GetStorageShape().GetDimNum() != 4 ||
         dvShape->GetStorageShape().GetDim(3) != 128)) {
        return ge::GRAPH_FAILED;
    }
    const bool bf16C64 = qType == ge::DT_BF16 && (chunkSizePtr == nullptr || *chunkSizePtr == 64);
    const bool allowFp32State = arch == NpuArch::DAV_2201 && !vFirst && gateDataType == ge::DT_FLOAT &&
        (qType == ge::DT_FLOAT16 || qType == ge::DT_FLOAT || bf16C64);
    if ((dhtFp32 || dh0Fp32) && !allowFp32State) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),
            "FP32 dht/dh0 require DAV_2201, FP32 gate and K-first state; BF16 q requires C64");
        return ge::GRAPH_FAILED;
    }

    ChunkGatedDeltaRuleBwdDhuTilingContext ctx{
        context->GetNodeName(),
        context->GetRequiredInputShape(CGDR_BWD_DHU_INPUT_Q_IDX),
        context->GetRequiredInputShape(CGDR_BWD_DHU_INPUT_K_IDX),
        context->GetRequiredInputShape(CGDR_BWD_DHU_INPUT_W_IDX),
        context->GetRequiredInputShape(CGDR_BWD_DHU_INPUT_DO_IDX),
        context->GetRequiredInputShape(CGDR_BWD_DHU_INPUT_DV_IDX),
        gInputShape,
        gkInputShape,
        context->GetOptionalInputShape(CGDR_BWD_DHU_INPUT_CU_SEQLENS_IDX),
        context->GetOptionalInputShape(CGDR_BWD_DHU_INPUT_CHUNK_INDICES_IDX),
        qInputDesc->GetDataType(),
        gateDataType,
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
        dhtFp32,
        dh0Fp32,
    };

    ChunkGatedDeltaRuleBwdDhuTilingProcessor processor(ctx, *tiling);
    if (processor.Process() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    context->SetTilingKey(processor.GetTilingKey());
    context->SetBlockDim(processor.GetBlockDim());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = processor.GetWorkspaceSize();
    OP_LOGD(context->GetNodeName(),"workspace = [%zu]", currentWorkspace[0]);
    context->SetScheduleMode(1);

    OP_LOGD(context->GetNodeName(), "tilingKey: %u", context->GetTilingKey());
    ChunkGatedDeltaRuleBwdDhuTilingDataPrint(context, *tiling);
    OP_LOGD(context->GetNodeName(), "Tiling4ChunkGatedDeltaRuleBwdDhu end.");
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
