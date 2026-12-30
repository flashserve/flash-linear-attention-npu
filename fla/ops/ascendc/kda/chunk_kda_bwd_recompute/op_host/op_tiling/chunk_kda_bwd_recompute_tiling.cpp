/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "chunk_kda_bwd_recompute_tiling.h"
#include "../chunk_kda_bwd_recompute_tiling_processor.h"
#include "../../op_kernel/chunk_kda_bwd_recompute_tiling_key.h"
#include <algorithm>
#include <cstring>
#include "op_common/log/log.h"
#include <register/op_impl_registry.h>
#include "platform/soc_spec.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {

namespace {
bool ToRecomputeDims(const gert::StorageShape *src, KdaRecomputeDims &dst)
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

KdaRecomputeDataType ToRecomputeDtype(ge::DataType dtype)
{
    if (dtype == ge::DT_BF16) return KdaRecomputeDataType::BF16;
    if (dtype == ge::DT_FLOAT) return KdaRecomputeDataType::FP32;
    return KdaRecomputeDataType::OTHER;
}
} // namespace

ge::graphStatus Tiling4ChunkKdaBwdRecompute(gert::TilingContext *context)
{
    ChunkKdaBwdRecomputeTilingData *tiling = context->GetTilingData<ChunkKdaBwdRecomputeTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto attrPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrPtr);
    const char *inputLayout = attrPtr->GetStr(KDA_RECOMPUTE_INPUT_LAYOUT_ATTR);
    if (inputLayout == nullptr ||
        (std::strcmp(inputLayout, "BNSD") != 0 && std::strcmp(inputLayout, "NTD") != 0)) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(context->GetNodeName(), "input_layout",
            inputLayout == nullptr ? "<null>" : inputLayout,
            "Recompute input_layout must be BNSD or NTD");
        return ge::GRAPH_FAILED;
    }

    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    const auto *gDesc = context->GetInputDesc(KDA_RECOMPUTE_G_IDX);
    const auto *betaDesc = context->GetInputDesc(KDA_RECOMPUTE_BETA_IDX);
    if (gDesc == nullptr || betaDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), gDesc == nullptr ? "g" : "beta");
        return ge::GRAPH_FAILED;
    }

    auto cuSeqlensTensor = context->GetOptionalInputTensor(KDA_RECOMPUTE_CU_SEQLENS_IDX);
    auto chunkIndicesTensor = context->GetOptionalInputTensor(KDA_RECOMPUTE_CHUNK_INDICES_IDX);
    const int64_t *cuSeqlensData = cuSeqlensTensor != nullptr ? cuSeqlensTensor->GetData<int64_t>() : nullptr;
    const int64_t *chunkIndicesData =
        chunkIndicesTensor != nullptr ? chunkIndicesTensor->GetData<int64_t>() : nullptr;

    const bool isAscend950 = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510;
    const bool isAscend960 = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201;
    const bool enableCompactWorkspace = isAscend950 || isAscend960;
    const char *modelLayout = attrPtr->GetStr(5);
    const bool mixed = modelLayout && modelLayout[0];
    const bool modelTm = mixed && (std::strcmp(modelLayout, "BSND") == 0 || std::strcmp(modelLayout, "TND") == 0);
    const auto *qkHeadAttr = attrPtr->GetAttrPointer<bool>(6);
    const bool qkTm = modelTm && !(qkHeadAttr && *qkHeadAttr);
    if (mixed && (!modelTm && std::strcmp(modelLayout, "BNSD") != 0 && std::strcmp(modelLayout, "NTD") != 0)) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(context->GetNodeName(), "model_layout",
            modelLayout == nullptr ? "<null>" : modelLayout,
            "Unsupported Recompute model_layout on this platform");
        return ge::GRAPH_FAILED;
    }
    const auto *gkShape = context->GetOutputShape(KDA_RECOMPUTE_GK_OUTPUT_IDX);
    if ((mixed || !enableCompactWorkspace) && gkShape == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "gk");
        return ge::GRAPH_FAILED;
    }
    if (mixed) {
        const auto &canonical = gkShape->GetStorageShape();
        if (canonical.GetDimNum() != 4) {
            return ge::GRAPH_FAILED;
        }
        static const char *kMixedInputNames[] = {"q", "k", "v", "g"};
        for (size_t i = 0; i < 4; ++i) {
            const auto *input = context->GetRequiredInputShape(i);
            if (input == nullptr) {
                OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), kMixedInputNames[i]);
                return ge::GRAPH_FAILED;
            }
            auto expected = canonical;
            const bool tm = i < 2 ? qkTm : (i == 2 ? modelTm : true);
            if (tm) { expected.SetDim(1, canonical.GetDim(2)); expected.SetDim(2, canonical.GetDim(1)); }
            if (input->GetStorageShape() != expected) {
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), kMixedInputNames[i], "mismatch",
                    "mixed-layout Recompute input must match the canonical output shape");
                return ge::GRAPH_FAILED;
            }
        }
    }

    KdaRecomputeDims qDims, kDims, vDims, gDims, betaDims, aDims, aLogDims, dtBiasDims, cuDims, idxDims;
    const bool hasQ = ToRecomputeDims(mixed ? gkShape : context->GetRequiredInputShape(KDA_RECOMPUTE_Q_IDX), qDims);
    const bool hasK = ToRecomputeDims(mixed ? gkShape : context->GetRequiredInputShape(KDA_RECOMPUTE_K_IDX), kDims);
    const bool hasV = ToRecomputeDims(mixed ? gkShape : context->GetRequiredInputShape(KDA_RECOMPUTE_V_IDX), vDims);
    const bool hasG = ToRecomputeDims(mixed ? gkShape : context->GetRequiredInputShape(KDA_RECOMPUTE_G_IDX), gDims);
    const bool hasBeta = ToRecomputeDims(context->GetRequiredInputShape(KDA_RECOMPUTE_BETA_IDX), betaDims);
    const bool hasA = ToRecomputeDims(context->GetRequiredInputShape(KDA_RECOMPUTE_A_IDX), aDims);
    const bool hasALog = ToRecomputeDims(context->GetOptionalInputShape(KDA_RECOMPUTE_A_LOG_IDX), aLogDims);
    const bool hasDtBias = ToRecomputeDims(context->GetOptionalInputShape(KDA_RECOMPUTE_DT_BIAS_IDX), dtBiasDims);
    const bool hasCu = ToRecomputeDims(context->GetOptionalInputShape(KDA_RECOMPUTE_CU_SEQLENS_IDX), cuDims);
    const bool hasIdx = ToRecomputeDims(context->GetOptionalInputShape(KDA_RECOMPUTE_CHUNK_INDICES_IDX), idxDims);

    ChunkKdaBwdRecomputeTilingContext ctx{
        context->GetNodeName(),
        hasQ ? &qDims : nullptr,
        hasK ? &kDims : nullptr,
        hasV ? &vDims : nullptr,
        hasG ? &gDims : nullptr,
        hasBeta ? &betaDims : nullptr,
        hasA ? &aDims : nullptr,
        hasALog ? &aLogDims : nullptr,
        hasDtBias ? &dtBiasDims : nullptr,
        hasCu ? &cuDims : nullptr,
        hasIdx ? &idxDims : nullptr,
        cuSeqlensData,
        chunkIndicesData,
        ToRecomputeDtype(gDesc->GetDataType()),
        ToRecomputeDtype(betaDesc->GetDataType()),
        *(attrPtr->GetAttrPointer<int64_t>(KDA_RECOMPUTE_CHUNK_SIZE_ATTR)),
        *(attrPtr->GetAttrPointer<bool>(KDA_RECOMPUTE_USE_GATE_ATTR)),
        *(attrPtr->GetAttrPointer<bool>(KDA_RECOMPUTE_USE_EXP2_ATTR)),
        *(attrPtr->GetAttrPointer<float>(KDA_RECOMPUTE_LOWER_BOUND_ATTR)),
        ubSize,
        ascendcPlatform.GetLibApiWorkSpaceSize(),
        enableCompactWorkspace,
        isAscend960,
    };

    ChunkKdaBwdRecomputeTilingProcessor processor(ctx, *tiling);
    if (!processor.Process()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "ChunkKdaBwdRecompute", processor.GetErrorMessage().c_str());
        return ge::GRAPH_FAILED;
    }

    tiling->reserved = (mixed ? KDA::RECOMPUTE_G_TOKEN_MAJOR : 0) |
                       (qkTm ? KDA::RECOMPUTE_QK_TOKEN_MAJOR : 0) |
                       (modelTm ? KDA::RECOMPUTE_V_TOKEN_MAJOR : 0);
    using namespace KDA;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(
        processor.GetGateDtypeToken(), processor.GetBetaDtypeToken(),
        static_cast<uint64_t>(tiling->K));
    context->SetTilingKey(tilingKey);

    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    uint32_t aivNum = (isAscend950 || isAscend960) ? ascendcPlatform.GetCoreNumAiv() : 0;
    const uint32_t aivPerBlock = isAscend960 ? 1U : 2U;
    if (isAscend950 && aicNum <= 2U) {
        const uint32_t coreNum = ascendcPlatform.GetCoreNum();
        if (aivNum >= 8U) {
            aicNum = aivNum / 2U;
        } else if (coreNum >= 8U) {
            aicNum = coreNum;
        } else {
            aicNum = 28U;
        }
    }
    if (isAscend960) {
        const auto *compileInfo = context->GetCompileInfo<ChunkKdaBwdRecomputeCompileInfo>();
        if (aicNum == 0) {
            aicNum = compileInfo != nullptr && compileInfo->aicNum > 0 ?
                compileInfo->aicNum : kA6DefaultAicNum;
        }
        if (aivNum == 0) {
            aivNum = compileInfo != nullptr && compileInfo->aivNum > 0 ?
                compileInfo->aivNum : kA6DefaultAivNum;
        }
        aicNum = std::min(aicNum, aivNum);
        aivNum = aicNum;
    } else if (isAscend950 && aivNum < aicNum * aivPerBlock) {
        aivNum = aicNum * aivPerBlock;
    }
    if (!isAscend950 && !isAscend960 && aicNum == 0) {
        auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        if (platform != nullptr) {
            aicNum = platform->GetCoreNumAic();
        }
    }
    if (aicNum == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "aic_num",
            std::to_string(aicNum), "Platform reports no available AIC for recompute");
        return ge::GRAPH_FAILED;
    }
    const int64_t headTasks = (isAscend950 || isAscend960) ? tiling->Hv :
        (tiling->Hv + KDA::RECOMPUTE_HEADS_PER_GROUP - 1) / KDA::RECOMPUTE_HEADS_PER_GROUP;
    const int64_t workUnits = tiling->chunkNum * headTasks;
    uint32_t usedAic = static_cast<uint32_t>(
        std::max<int64_t>(1, std::min(static_cast<int64_t>(aicNum), workUnits)));
    if (isAscend960 && tiling->chunkNum == 0) {
        usedAic = 0;
    }
    tiling->usedAic = static_cast<int64_t>(usedAic);
    uint32_t blockDim = isAscend960 ? std::max(usedAic, 1U) : usedAic;
    if (isAscend950) {
        blockDim = ascendcPlatform.CalcTschBlockDim(usedAic * aivPerBlock, aicNum, aivNum);
    }
    if (blockDim < usedAic) {
        blockDim = usedAic;
    }
    context->SetBlockDim(blockDim);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = processor.GetWorkspaceSize(usedAic);
    context->SetScheduleMode(1);
    auto *rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    rawTiling->SetDataSize(sizeof(ChunkKdaBwdRecomputeTilingData));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingRecomputeForChunkKdaBwdRecompute(gert::TilingParseContext *context)
{
    auto *compileInfo = context->GetCompiledInfo<ChunkKdaBwdRecomputeCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    compileInfo->aicNum = 28;
    compileInfo->aivNum = 56;
    auto *platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        const auto platform = platform_ascendc::PlatformAscendC(platformInfo);
        const uint32_t aicNum = platform.GetCoreNumAic();
        const uint32_t aivNum = platform.GetCoreNumAiv();
        if (platform.GetCurNpuArch() == NpuArch::DAV_9201) {
            compileInfo->aicNum = kA6DefaultAicNum;
            compileInfo->aivNum = kA6DefaultAivNum;
            if (aicNum > 0) compileInfo->aicNum = aicNum;
            if (aivNum > 0) compileInfo->aivNum = aivNum;
            return ge::GRAPH_SUCCESS;
        }
        if (aicNum > 2U) compileInfo->aicNum = aicNum;
        if (aivNum >= 8U) compileInfo->aivNum = aivNum;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkKdaBwdRecompute)
    .Tiling(Tiling4ChunkKdaBwdRecompute)
    .TilingParse<ChunkKdaBwdRecomputeCompileInfo>(TilingRecomputeForChunkKdaBwdRecompute);

} // namespace optiling
