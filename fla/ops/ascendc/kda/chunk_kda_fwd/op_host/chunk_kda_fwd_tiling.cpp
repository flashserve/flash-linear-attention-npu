#include "chunk_kda_fwd_tiling.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include "platform/soc_spec.h"
#include <register/op_impl_registry.h>
#include "chunk_kda_fwd_tiling_processor.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr size_t INPUT_Q_IDX = 0;
constexpr size_t INPUT_V_IDX = 2;
constexpr size_t INPUT_G_IDX = 3;
constexpr size_t INPUT_A_LOG_IDX = 5;
constexpr size_t INPUT_DT_BIAS_IDX = 6;
constexpr size_t INPUT_INITIAL_STATE_IDX = 7;
constexpr size_t INPUT_CU_SEQLENS_IDX = 8;
constexpr size_t INPUT_CHUNK_INDICES_IDX = 9;

constexpr size_t OUTPUT_FINAL_STATE_IDX = 1;
constexpr size_t OUTPUT_GK_IDX = 2;
constexpr size_t OUTPUT_W_IDX = 5;
constexpr size_t OUTPUT_U_IDX = 6;
constexpr size_t OUTPUT_QG_IDX = 7;
constexpr size_t OUTPUT_KG_IDX = 8;
constexpr size_t OUTPUT_V_NEW_IDX = 9;
constexpr size_t OUTPUT_H_IDX = 10;

constexpr size_t ATTR_LAYOUT_IDX = 0;
constexpr size_t ATTR_SCALE_IDX = 1;
constexpr size_t ATTR_CHUNK_SIZE_IDX = 2;
constexpr size_t ATTR_SAFE_GATE_IDX = 3;
constexpr size_t ATTR_LOWER_BOUND_IDX = 4;
constexpr size_t ATTR_USE_GATE_IDX = 5;
constexpr size_t ATTR_STAGE_IDX = 7;
constexpr int64_t KDA_STAGE_FULL = -1;
constexpr int64_t KDA_STAGE_FINALIZE = 3;

constexpr uint32_t KDA_BATCH_MODE = 1;

bool HasOutput(gert::TilingContext *context, size_t index)
{
    const auto instanceInfo = context->GetIrOutputInstanceInfo(index);
    if (instanceInfo == nullptr || instanceInfo->GetInstanceNum() == 0) {
        return false;
    }
    const auto outputShape = context->GetOutputShape(instanceInfo->GetInstanceStart());
    return outputShape != nullptr &&
        outputShape->GetStorageShape().GetShapeSize() != 1;
}

struct ShapeInfo {
    int64_t rank = 0;
    int64_t batch = 0;
    int64_t seqlen = 0;
    int64_t qHeads = 0;
    int64_t vHeads = 0;
    int64_t kDim = 0;
    int64_t vDim = 0;
    bool sequenceMajor = false;
};

bool ResolveShape(gert::TilingContext *context, const char *layout, ShapeInfo &info)
{
    const auto qShapePtr = context->GetInputShape(INPUT_Q_IDX);
    const auto vShapePtr = context->GetInputShape(INPUT_V_IDX);
    if (qShapePtr == nullptr || vShapePtr == nullptr || layout == nullptr) {
        return false;
    }
    const auto &qShape = qShapePtr->GetStorageShape();
    const auto &vShape = vShapePtr->GetStorageShape();
    info.rank = qShape.GetDimNum();
    if (info.rank != vShape.GetDimNum() || (info.rank != 3 && info.rank != 4)) {
        return false;
    }

    info.sequenceMajor = std::strcmp(layout, "BSND") == 0 || std::strcmp(layout, "TND") == 0;
    if (info.rank == 4) {
        info.batch = qShape.GetDim(0);
        if (info.sequenceMajor) {
            info.seqlen = qShape.GetDim(1);
            info.qHeads = qShape.GetDim(2);
            info.vHeads = vShape.GetDim(2);
        } else {
            info.qHeads = qShape.GetDim(1);
            info.vHeads = vShape.GetDim(1);
            info.seqlen = qShape.GetDim(2);
        }
        info.kDim = qShape.GetDim(3);
        info.vDim = vShape.GetDim(3);
    } else {
        info.batch = 1;
        if (info.sequenceMajor) {
            info.seqlen = qShape.GetDim(0);
            info.qHeads = qShape.GetDim(1);
            info.vHeads = vShape.GetDim(1);
        } else {
            info.qHeads = qShape.GetDim(0);
            info.vHeads = vShape.GetDim(0);
            info.seqlen = qShape.GetDim(1);
        }
        info.kDim = qShape.GetDim(2);
        info.vDim = vShape.GetDim(2);
    }
    return info.batch > 0 && info.seqlen > 0 && info.qHeads > 0 && info.vHeads > 0 &&
           info.kDim > 0 && info.vDim > 0 && info.vHeads % info.qHeads == 0;
}

bool ResolveSequenceInfo(gert::TilingContext *context, int64_t seqlen, int64_t chunkSize,
                         int64_t batch, bool &isVarLen, int64_t &seqNum,
                         int64_t &totalChunks)
{
    const auto cuTensor = context->GetOptionalInputTensor(INPUT_CU_SEQLENS_IDX);
    isVarLen = cuTensor != nullptr;
    seqNum = batch;
    totalChunks = (seqlen + chunkSize - 1) / chunkSize;
    if (!isVarLen) {
        return totalChunks > 0;
    }

    seqNum = cuTensor->GetStorageShape().GetDim(0) - 1;
    const int64_t *cu = cuTensor->GetData<int64_t>();
    if (seqNum <= 0 || cu == nullptr || cu[0] != 0 || cu[seqNum] > seqlen) {
        return false;
    }
    totalChunks = 0;
    for (int64_t seq = 0; seq < seqNum; ++seq) {
        if (cu[seq] < 0 || cu[seq + 1] < cu[seq]) {
            return false;
        }
        totalChunks += (cu[seq + 1] - cu[seq] + chunkSize - 1) / chunkSize;
    }

    const auto chunkShape = context->GetOptionalInputShape(INPUT_CHUNK_INDICES_IDX);
    if (chunkShape != nullptr &&
        chunkShape->GetStorageShape().GetShapeSize() != totalChunks * 2) {
        return false;
    }
    return totalChunks > 0;
}
} // namespace

ge::graphStatus Tiling4ChunkKdaFwd(gert::TilingContext *context)
{
    const auto qDesc = context->GetInputDesc(INPUT_Q_IDX);
    const auto gDesc = context->GetInputDesc(INPUT_G_IDX);
    const auto attrs = context->GetAttrs();
    if (qDesc == nullptr || gDesc == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const char *layout = attrs->GetStr(ATTR_LAYOUT_IDX);
    const float scale = static_cast<float>(*attrs->GetAttrPointer<double>(ATTR_SCALE_IDX));
    const int64_t chunkSize = *attrs->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE_IDX);
    const bool safeGate = *attrs->GetAttrPointer<bool>(ATTR_SAFE_GATE_IDX);
    const float lowerBound = *attrs->GetAttrPointer<float>(ATTR_LOWER_BOUND_IDX);
    const bool useGateInKernel = *attrs->GetAttrPointer<bool>(ATTR_USE_GATE_IDX);
    const int64_t stage = *attrs->GetAttrPointer<int64_t>(ATTR_STAGE_IDX);
    if (chunkSize <= 0 || stage < KDA_STAGE_FULL ||
        stage > KDA_STAGE_FINALIZE) {
        return ge::GRAPH_FAILED;
    }

    ShapeInfo shape;
    if (!ResolveShape(context, layout, shape)) {
        return ge::GRAPH_FAILED;
    }
    bool isVarLen = false;
    int64_t seqNum = 0;
    int64_t totalChunks = 0;
    if (!ResolveSequenceInfo(context, shape.seqlen, chunkSize, shape.batch,
                             isVarLen, seqNum, totalChunks)) {
        return ge::GRAPH_FAILED;
    }

    const bool hasALog = context->GetOptionalInputDesc(INPUT_A_LOG_IDX) != nullptr;
    const bool hasDtBias = context->GetOptionalInputDesc(INPUT_DT_BIAS_IDX) != nullptr;
    const bool hasInitialState = context->GetOptionalInputDesc(INPUT_INITIAL_STATE_IDX) != nullptr;
    const bool storeFinalState = HasOutput(context, OUTPUT_FINAL_STATE_IDX);
    const bool storeGk = HasOutput(context, OUTPUT_GK_IDX);
    const bool storeW = HasOutput(context, OUTPUT_W_IDX);
    const bool storeU = HasOutput(context, OUTPUT_U_IDX);
    const bool storeQG = HasOutput(context, OUTPUT_QG_IDX);
    const bool storeKg = HasOutput(context, OUTPUT_KG_IDX);
    const bool storeVNew = HasOutput(context, OUTPUT_V_NEW_IDX);
    const bool storeH = HasOutput(context, OUTPUT_H_IDX);

    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ChunkKdaFwdTilingContext tilingContext;
    tilingContext.rank = shape.rank;
    tilingContext.batch = shape.batch;
    tilingContext.seqlen = shape.seqlen;
    tilingContext.qHeads = shape.qHeads;
    tilingContext.vHeads = shape.vHeads;
    tilingContext.kDim = shape.kDim;
    tilingContext.vDim = shape.vDim;
    tilingContext.sequenceMajor = shape.sequenceMajor;
    tilingContext.seqNum = seqNum;
    tilingContext.totalChunks = totalChunks;
    tilingContext.chunkSize = chunkSize;
    tilingContext.stage = stage;
    tilingContext.scale = scale;
    tilingContext.lowerBound = lowerBound;
    tilingContext.isVarLen = isVarLen;
    tilingContext.safeGate = safeGate;
    tilingContext.useGateInKernel = useGateInKernel;
    tilingContext.hasALog = hasALog;
    tilingContext.hasDtBias = hasDtBias;
    tilingContext.hasInitialState = hasInitialState;
    tilingContext.storeFinalState = storeFinalState;
    tilingContext.storeGk = storeGk;
    tilingContext.storeW = storeW;
    tilingContext.storeU = storeU;
    tilingContext.storeQG = storeQG;
    tilingContext.storeKg = storeKg;
    tilingContext.storeVNew = storeVNew;
    tilingContext.storeH = storeH;
    tilingContext.qIsBf16 = qDesc->GetDataType() == ge::DT_BF16;
    tilingContext.qIsFp32 = qDesc->GetDataType() == ge::DT_FLOAT;
    tilingContext.gIsBf16 = gDesc->GetDataType() == ge::DT_BF16;
    tilingContext.gIsFp32 = gDesc->GetDataType() == ge::DT_FLOAT;
    tilingContext.isAscend950 = platform.GetCurNpuArch() == NpuArch::DAV_3510;
    tilingContext.aicCoreNum = platform.GetCoreNumAic();
    tilingContext.libApiWorkspaceBytes = platform.GetLibApiWorkSpaceSize();
    ::ChunkKdaFwdPlainTilingData plain{};
    uint32_t blockDim = 0;
    size_t workspaceBytes = 0;
    uint64_t tilingKey = 0;
    if (!ChunkKdaFwdTilingProcessor(tilingContext).Process(plain, blockDim, workspaceBytes, tilingKey)) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);
    context->SetScheduleMode(KDA_BATCH_MODE);
    context->GetWorkspaceSizes(1)[0] = workspaceBytes;

    ChunkKdaFwdTilingData tiling;
    tiling.set_batch(plain.batch);
    tiling.set_seqNum(plain.seqNum);
    tiling.set_qHeadNum(plain.qHeadNum);
    tiling.set_vHeadNum(plain.vHeadNum);
    tiling.set_seqlen(plain.seqlen);
    tiling.set_kHeadDim(plain.kHeadDim);
    tiling.set_vHeadDim(plain.vHeadDim);
    tiling.set_chunkSize(plain.chunkSize);
    tiling.set_totalChunks(plain.totalChunks);
    tiling.set_inputRank(plain.inputRank);
    tiling.set_scale(plain.scale);
    tiling.set_lowerBound(plain.lowerBound);
    tiling.set_hasInitialState(plain.hasInitialState);
    tiling.set_isVarLen(plain.isVarLen);
    tiling.set_safeGate(plain.safeGate);
    tiling.set_inputSequenceMajor(plain.inputSequenceMajor);
    tiling.set_useGateInKernel(plain.useGateInKernel);
    tiling.set_hasALog(plain.hasALog);
    tiling.set_hasDtBias(plain.hasDtBias);
    tiling.set_computeGateInPrepare(plain.computeGateInPrepare);
    tiling.set_fusePostWu(plain.fusePostWu);
    tiling.set_fusePostWuIntoFwdH(plain.fusePostWuIntoFwdH);
    tiling.set_useDenseFwdH(plain.useDenseFwdH);
    tiling.set_storeFinalState(plain.storeFinalState);
    tiling.set_storeGk(plain.storeGk);
    tiling.set_storeW(plain.storeW);
    tiling.set_storeU(plain.storeU);
    tiling.set_storeQG(plain.storeQG);
    tiling.set_storeKg(plain.storeKg);
    tiling.set_storeVNew(plain.storeVNew);
    tiling.set_storeH(plain.storeH);
    tiling.set_stage(plain.stage);
    tiling.set_gateDataType(plain.gateDataType);
    tiling.set_gateUsedCoreNum(plain.gateUsedCoreNum);
    tiling.set_prepareUsedCoreNum(plain.prepareUsedCoreNum);
    tiling.set_postWuUsedCoreNum(plain.postWuUsedCoreNum);
    tiling.set_outputUsedCoreNum(plain.outputUsedCoreNum);
    tiling.set_gkStorageOffset(plain.gkStorageOffset);
    tiling.set_finalStateStorageOffset(plain.finalStateStorageOffset);
    tiling.set_wStorageOffset(plain.wStorageOffset);
    tiling.set_uStorageOffset(plain.uStorageOffset);
    tiling.set_qgStorageOffset(plain.qgStorageOffset);
    tiling.set_kgStorageOffset(plain.kgStorageOffset);
    tiling.set_vNewStorageOffset(plain.vNewStorageOffset);
    tiling.set_hStorageOffset(plain.hStorageOffset);
    tiling.set_qgScaledOffset(plain.qgScaledOffset);
    tiling.set_prepareAqkFp32Offset(plain.prepareAqkFp32Offset);
    tiling.set_prepareAkkFp32Offset(plain.prepareAkkFp32Offset);
    tiling.set_prepareScratchOffset(plain.prepareScratchOffset);
    tiling.set_postWuScratchOffset(plain.postWuScratchOffset);
    tiling.set_outputScratchOffset(plain.outputScratchOffset);
    tiling.set_fwdHWorkspaceBaseOffset(plain.fwdHWorkspaceBaseOffset);
    tiling.set_vWorkspaceOffset(plain.vWorkspaceOffset);
    tiling.set_vUpdateWorkspaceOffset(plain.vUpdateWorkspaceOffset);
    tiling.set_kDecayWorkspaceOffset(plain.kDecayWorkspaceOffset);
    tiling.set_hWorkspaceOffset(plain.hWorkspaceOffset);
    tiling.set_numSeqWorkspaceOffset(plain.numSeqWorkspaceOffset);
    tiling.set_numChunksWorkspaceOffset(plain.numChunksWorkspaceOffset);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4ChunkKdaFwd(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkKdaFwd)
    .Tiling(Tiling4ChunkKdaFwd)
    .TilingParse<ChunkKdaFwdCompileInfo>(TilingPrepare4ChunkKdaFwd);
} // namespace optiling
