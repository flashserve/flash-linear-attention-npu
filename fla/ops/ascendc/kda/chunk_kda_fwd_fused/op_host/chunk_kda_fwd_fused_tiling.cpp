#include "chunk_kda_fwd_fused_tiling.h"
#include "chunk_kda_fwd_fused_tiling_processor.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <register/op_impl_registry.h>
// 旧版 opbase 的 pkg_inc 里有一份残缺的 op_common/log/log.h（缺 OP_LOGE_FOR_INVALID_*
// 家族且 OP_LOGE_WITH_INVALID_INPUT 有拼写缺陷），与 toolkit 版共用同一 include guard；
// 短路径 "log/log.h" 经 -I.../include/op_common 稳定命中 toolkit 完整版。
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr size_t INPUT_Q_IDX = 0;
constexpr size_t INPUT_V_IDX = 2;
constexpr size_t INPUT_G_IDX = 3;
constexpr size_t INPUT_BETA_IDX = 4;
constexpr size_t INPUT_A_LOG_IDX = 5;
constexpr size_t INPUT_INITIAL_STATE_IDX = 7;
constexpr size_t INPUT_CU_SEQLENS_IDX = 8;

constexpr size_t OUTPUT_FINAL_STATE_IDX = 1;

constexpr size_t OUTPUT_AQK_IDX = 2;
constexpr size_t OUTPUT_GK_IDX = 4;
constexpr size_t OUTPUT_QG_IDX = 5;
constexpr size_t OUTPUT_KG_IDX = 6;
constexpr size_t OUTPUT_V_NEW_IDX = 7;
constexpr size_t OUTPUT_H_IDX = 8;
constexpr size_t OUTPUT_Q_HAT_IDX = 9;
constexpr size_t OUTPUT_K_HAT_IDX = 10;
constexpr size_t OUTPUT_Q_RSTD_IDX = 11;
constexpr size_t OUTPUT_K_RSTD_IDX = 12;
constexpr size_t OUTPUT_BETA_EFF_IDX = 13;

constexpr size_t ATTR_LAYOUT_IDX = 0;
constexpr size_t ATTR_SCALE_IDX = 1;
constexpr size_t ATTR_LOWER_BOUND_IDX = 2;

bool OutputRequested(gert::TilingContext *context, size_t index)
{
    const auto info = context->GetIrOutputInstanceInfo(index);
    if (info == nullptr || info->GetInstanceNum() == 0) {
        return false;
    }
    const auto shape = context->GetOutputShape(info->GetInstanceStart());
    return shape != nullptr && shape->GetStorageShape().GetShapeSize() != 1;
}
} // namespace

ge::graphStatus Tiling4ChunkKdaFwdFused(gert::TilingContext *context)
{
    const auto qDesc = context->GetInputDesc(INPUT_Q_IDX);
    const auto attrs = context->GetAttrs();
    if (qDesc == nullptr || attrs == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), qDesc == nullptr ? "q" : "attrs");
        return ge::GRAPH_FAILED;
    }
    const float scale = static_cast<float>(*attrs->GetAttrPointer<double>(ATTR_SCALE_IDX));
    const float lowerBound = *attrs->GetAttrPointer<float>(ATTR_LOWER_BOUND_IDX);
    const char *layout = attrs->GetAttrPointer<char>(ATTR_LAYOUT_IDX);

    const auto cuTensor = context->GetOptionalInputTensor(INPUT_CU_SEQLENS_IDX);
    const bool isVarlen = cuTensor != nullptr;
    const auto qShape = context->GetInputShape(INPUT_Q_IDX)->GetStorageShape();
    const auto vShape = context->GetInputShape(INPUT_V_IDX)->GetStorageShape();
    const auto aLogShape = context->GetInputShape(INPUT_A_LOG_IDX)->GetStorageShape();
    if (qShape.GetDimNum() != 3 || vShape.GetDimNum() != 3 || aLogShape.GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_VALUE(
            context->GetNodeName(), "q/v/a_log rank",
            std::to_string(qShape.GetDimNum()) + "/" + std::to_string(vShape.GetDimNum()) +
                "/" + std::to_string(aLogShape.GetDimNum()),
            "3/3/1");
        return ge::GRAPH_FAILED;
    }
    const bool headMajorVarlen = isVarlen && layout != nullptr && std::strcmp(layout, "NTD") == 0;
    const uint64_t headNum = headMajorVarlen ? static_cast<uint64_t>(qShape.GetDim(0))
                                             : isVarlen ? static_cast<uint64_t>(qShape.GetDim(1))
                                                        : static_cast<uint64_t>(qShape.GetDim(0));
    const uint64_t seqLen = headMajorVarlen ? static_cast<uint64_t>(qShape.GetDim(1))
                                            : isVarlen ? static_cast<uint64_t>(qShape.GetDim(0))
                                                       : static_cast<uint64_t>(qShape.GetDim(1));
    const uint64_t kDim = static_cast<uint64_t>(qShape.GetDim(2));
    const uint64_t hvNum = headMajorVarlen ? static_cast<uint64_t>(vShape.GetDim(0))
                                           : isVarlen ? static_cast<uint64_t>(vShape.GetDim(1))
                                                      : static_cast<uint64_t>(vShape.GetDim(0));
    const uint64_t hvReal = static_cast<uint64_t>(aLogShape.GetDim(0));
    if (kDim != KDA_FD32_HEAD_DIM) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "K", std::to_string(kDim), "128");
        return ge::GRAPH_FAILED;
    }
    if (seqLen == 0) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "T", "0", ">0");
        return ge::GRAPH_FAILED;
    }
    if (headNum == 0 || hvNum < headNum || hvNum % headNum != 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            context->GetNodeName(), "H/HV", std::to_string(headNum) + "/" + std::to_string(hvNum),
            "H>0 and HV a positive multiple of H");
        return ge::GRAPH_FAILED;
    }
    if (hvReal == 0 || hvNum % hvReal != 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            context->GetNodeName(), "HV/aLogHV", std::to_string(hvNum) + "/" + std::to_string(hvReal),
            "aLogHV>0 and HV%aLogHV=0");
        return ge::GRAPH_FAILED;
    }

    uint64_t nSeq = 0;
    if (isVarlen) {
        nSeq = static_cast<uint64_t>(cuTensor->GetStorageShape().GetDim(0)) - 1;
        const int64_t *cu = cuTensor->GetData<int64_t>();
        if (cu == nullptr || nSeq == 0 || cu[0] != 0 ||
            static_cast<uint64_t>(cu[nSeq]) != seqLen) {
            OP_LOGE_FOR_INVALID_VALUE(
                context->GetNodeName(), "cu_seqlens", "nSeq=" + std::to_string(nSeq),
                "expected a non-empty sequence list with cu[0]=0 and cu[nSeq]=T=" +
                    std::to_string(seqLen));
            return ge::GRAPH_FAILED;
        }
        for (uint64_t i = 0; i <= nSeq; ++i) {
            if (i > 0 && cu[i] < cu[i - 1]) {
                OP_LOGE_FOR_INVALID_VALUE(
                    context->GetNodeName(), "cu_seqlens",
                    "decreasing at index " + std::to_string(i), "must be nondecreasing");
                return ge::GRAPH_FAILED;
            }
        }
    }
    const uint64_t stateHeads = isVarlen ? nSeq * hvNum : hvNum;

    const bool hasInitialState = context->GetOptionalInputDesc(INPUT_INITIAL_STATE_IDX) != nullptr;
    if (hasInitialState) {
        const auto isShape = context->GetOptionalInputShape(INPUT_INITIAL_STATE_IDX)->GetStorageShape();
        if (isShape.GetDimNum() != 3 ||
            static_cast<uint64_t>(isShape.GetDim(0)) != stateHeads ||
            static_cast<uint64_t>(isShape.GetDim(1)) != KDA_FD32_HEAD_DIM ||
            static_cast<uint64_t>(isShape.GetDim(2)) != KDA_FD32_HEAD_DIM) {
            OP_LOGE_FOR_INVALID_SHAPE(
                context->GetNodeName(), "initial_state",
                "rank=" + std::to_string(isShape.GetDimNum()) + ",dims=[" +
                    std::to_string(isShape.GetDim(0)) + "," + std::to_string(isShape.GetDim(1)) +
                    "," + std::to_string(isShape.GetDim(2)) + "]",
                "[" + std::to_string(stateHeads) + ",128,128]");
            return ge::GRAPH_FAILED;
        }
    }

    bool outputFinalState = false;
    const auto fsInfo = context->GetIrOutputInstanceInfo(OUTPUT_FINAL_STATE_IDX);
    if (fsInfo != nullptr && fsInfo->GetInstanceNum() != 0) {
        const auto fsShape = context->GetOutputShape(fsInfo->GetInstanceStart());
        if (fsShape != nullptr && fsShape->GetStorageShape().GetShapeSize() != 1) {
            const auto &fs = fsShape->GetStorageShape();
            if (fs.GetDimNum() != 3 ||
                static_cast<uint64_t>(fs.GetDim(0)) != stateHeads ||
                static_cast<uint64_t>(fs.GetDim(1)) != KDA_FD32_HEAD_DIM ||
                static_cast<uint64_t>(fs.GetDim(2)) != KDA_FD32_HEAD_DIM) {
                OP_LOGE_FOR_INVALID_SHAPE(
                    context->GetNodeName(), "final_state",
                    "rank=" + std::to_string(fs.GetDimNum()) + ",dims=[" +
                        std::to_string(fs.GetDim(0)) + "," + std::to_string(fs.GetDim(1)) +
                        "," + std::to_string(fs.GetDim(2)) + "]",
                    "[" + std::to_string(stateHeads) + ",128,128]");
                return ge::GRAPH_FAILED;
            }
            outputFinalState = true;
        }
    }

    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const bool outTokenMajor = !isVarlen && layout != nullptr && std::strcmp(layout, "BSND") == 0;
    const bool gIsFp32 = context->GetInputDesc(INPUT_G_IDX)->GetDataType() == ge::DT_FLOAT;
    const bool betaIsFp32 = context->GetInputDesc(INPUT_BETA_IDX)->GetDataType() == ge::DT_FLOAT;
    ChunkKdaFwdFusedPlan plan{};
    if (!BuildChunkKdaFwdFusedPlan(
            headNum, hvNum, hvReal, seqLen, scale, lowerBound,
            hasInitialState, outputFinalState, isVarlen, nSeq,
            headMajorVarlen, outTokenMajor, gIsFp32, betaIsFp32, platform.GetCoreNumAic(), plan)) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "tiling", "invalid", "valid chunk_kda_fwd_fused plan");
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(plan.blockDim);
    if (context->GetWorkspaceSizes(1) != nullptr) {
        context->GetWorkspaceSizes(1)[0] = plan.workspaceSize;
    }

    ChunkKdaFwdFusedTilingData tiling;
    tiling.set_nChunks(plan.tiling.nChunks);
    tiling.set_scaleBf16(plan.tiling.scaleBf16);
    tiling.set_gateScaleBits(plan.tiling.gateScaleBits);
    tiling.set_headNum(plan.tiling.headNum);
    tiling.set_seqLen(plan.tiling.seqLen);
    tiling.set_hasInitialState(plan.tiling.hasInitialState);
    tiling.set_outputFinalState(plan.tiling.outputFinalState);
    tiling.set_qkGroup(plan.tiling.qkGroup);
    tiling.set_taskCount(plan.tiling.taskCount);
    tiling.set_hvNumReal(plan.tiling.hvNumReal);
    tiling.set_blockNum(plan.tiling.blockNum);
    tiling.set_varlenMode(plan.tiling.varlenMode);
    tiling.set_outTokenMajor(plan.tiling.outTokenMajor);
    const bool outputGk = OutputRequested(context, OUTPUT_GK_IDX);
    const bool outputQg = OutputRequested(context, OUTPUT_QG_IDX);
    const bool outputKg = OutputRequested(context, OUTPUT_KG_IDX);
    const bool outputVNew = OutputRequested(context, OUTPUT_V_NEW_IDX);
    const bool outputH = OutputRequested(context, OUTPUT_H_IDX);
    const bool fullExports = outputGk && outputQg && outputKg && outputVNew && outputH;
    const bool anyRecompute = outputGk || outputQg || outputKg || outputVNew;
    if (anyRecompute && !fullExports) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "chunk32 recompute outputs",
            "partial", "gk/qg/kg/v_new/h must be requested together");
        return ge::GRAPH_FAILED;
    }

    const bool exportSavedValues = OutputRequested(context, OUTPUT_Q_HAT_IDX) ||
                                   OutputRequested(context, OUTPUT_K_HAT_IDX) ||
                                   OutputRequested(context, OUTPUT_Q_RSTD_IDX) ||
                                   OutputRequested(context, OUTPUT_K_RSTD_IDX) ||
                                   OutputRequested(context, OUTPUT_BETA_EFF_IDX);
    const bool scores = OutputRequested(context, OUTPUT_AQK_IDX);
    if ((!scores && fullExports) || (!fullExports && (exportSavedValues || outputH))) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "chunk32 outputs",
            "partial", "saved tensors require the full chunk32 export route");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(fullExports ? 1 : (scores ? 2 : 0));
    tiling.set_exportSavedValues(exportSavedValues ? 1 : 0);
    tiling.set_epsilonBits(plan.tiling.epsilonBits);
    tiling.set_gateFlags(plan.tiling.gateFlags);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4ChunkKdaFwdFused(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkKdaFwdFused)
    .Tiling(Tiling4ChunkKdaFwdFused)
    .TilingParse<ChunkKdaFwdFusedCompileInfo>(TilingPrepare4ChunkKdaFwdFused);
} // namespace optiling
