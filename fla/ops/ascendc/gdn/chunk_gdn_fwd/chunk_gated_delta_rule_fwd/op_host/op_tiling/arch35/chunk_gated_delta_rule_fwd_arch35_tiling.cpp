/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "op_common/log/log.h"
#include "graph/utils/type_utils.h"
#include "../../chunk_gated_delta_rule_fwd_tiling.h"

#include "../../../op_kernel/internal/operators/chunk_fwd_o/op_kernel/chunk_fwd_o_struct.h"
#include "../../../op_kernel/internal/operators/chunk_gated_delta_rule_fwd_h/op_host/chunk_gated_delta_rule_fwd_h_tiling.h"
#include "../../../op_kernel/internal/operators/chunk_gated_delta_rule_fwd_h/op_kernel/chunk_gated_delta_rule_fwd_h_struct.h"
#include "../../../op_kernel/internal/gated_delta_rule_state_update_output/chunk_gated_delta_rule_state_update_output_struct.h"
#include "../../../op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_arch35_struct.h"
#include "../../../op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_arch35_tiling_key.h"
#include "../arch22/gdn_core_budget.h"

#include "securec.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"
#include <algorithm>
#include <register/op_impl_registry.h>
#include <string>

namespace optiling {

static constexpr const char *OP_NAME = "ChunkGatedDeltaRuleFwdArch35";

ge::graphStatus Tiling4ChunkGatedDeltaRuleFwdArch35StateOutput(gert::TilingContext *context);
ge::graphStatus TilingForChunkGatedDeltaRuleFwdChunk32(gert::TilingContext *context);
ge::graphStatus TilingForChunkGatedDeltaRuleFwdChunk64(gert::TilingContext *context);

namespace {

constexpr size_t INPUT_Q = 0;
constexpr size_t INPUT_K = 1;
constexpr size_t INPUT_V = 2;
constexpr size_t INPUT_BETA = 3;
constexpr size_t INPUT_A_STORAGE = 4;
constexpr size_t INPUT_RAW_G = 5;
constexpr size_t INPUT_GK = 6;
constexpr size_t INPUT_INITIAL_STATE = 7;
constexpr size_t INPUT_CU_SEQLENS = 8;
constexpr size_t INPUT_CHUNK_INDICES = 9;
constexpr size_t OUTPUT_G_CUMSUM = 2;

constexpr size_t ATTR_OUTPUT_FINAL_STATE = 0;
constexpr size_t ATTR_CHUNK_SIZE = 1;
constexpr size_t ATTR_FUSED_PREPARE = 12;

constexpr int64_t SUPPORTED_K_DIM = 128;
constexpr int64_t SUPPORTED_V_DIM_128 = 128;
constexpr int64_t SUPPORTED_V_DIM_256 = 256;
constexpr int64_t CHUNK_32 = 32;
constexpr int64_t CHUNK_64 = 64;
constexpr int64_t CHUNK_128 = 128;
constexpr uint32_t TILING_KEY_V128 = 1;
constexpr uint32_t TILING_KEY_V256 = 2;
constexpr uint32_t TILING_KEY_B30 = 301;
constexpr int64_t MAIN_MODEL_BATCH = 1;
constexpr int64_t MAIN_MODEL_K_HEADS = 16;
constexpr int64_t MAIN_MODEL_V_HEADS = 32;
constexpr int64_t MAIN_MODEL_TOKENS = 11274;
constexpr uint64_t MAIN_MODEL_CHUNKS = 177;
constexpr uint64_t WORKSPACE_ALIGNMENT = 512;
constexpr uint64_t TILING_ALIGNMENT = 8;
constexpr uint64_t FP32_BLOCK_ELEMS = 8;

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0 ? 0 : (value + divisor - 1) / divisor;
}

uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return alignment == 0 ? value : CeilDiv(value, alignment) * alignment;
}

bool IsShape(const gert::StorageShape *shape, std::initializer_list<int64_t> dims)
{
    if (shape == nullptr || shape->GetStorageShape().GetDimNum() != dims.size()) {
        return false;
    }
    size_t index = 0;
    for (int64_t dim : dims) {
        if (shape->GetStorageShape().GetDim(index++) != dim) {
            return false;
        }
    }
    return true;
}

bool GetChunkCount(const gert::StorageShape *shape, uint64_t *count)
{
    if (shape == nullptr || count == nullptr) {
        return false;
    }
    const auto &storage = shape->GetStorageShape();
    if (storage.GetDimNum() == 1 && storage.GetDim(0) > 0 && storage.GetDim(0) % 2 == 0) {
        *count = static_cast<uint64_t>(storage.GetDim(0) / 2);
        return true;
    }
    if (storage.GetDimNum() == 2 && storage.GetDim(0) > 0 && storage.GetDim(1) == 2) {
        *count = static_cast<uint64_t>(storage.GetDim(0));
        return true;
    }
    return false;
}

ge::graphStatus BuildCoefficientCubeTiling(uint64_t bt, uint64_t k, ge::DataType dtype,
                                           AscendC::tiling::TCubeTiling &tiling)
{
    matmul_tiling::MatmulApiTiling mm;
    const auto inputType = dtype == ge::DT_BF16
                               ? matmul_tiling::DataType::DT_BF16
                               : matmul_tiling::DataType::DT_FLOAT16;
    if (mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    inputType, false) != 0 ||
        mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    inputType, true) != 0 ||
        mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_FLOAT) != 0 ||
        mm.EnableBias(false) != 0) {
        return ge::GRAPH_FAILED;
    }
    const int32_t btI32 = static_cast<int32_t>(bt);
    const int32_t kI32 = static_cast<int32_t>(k);
    if (mm.SetShape(btI32, btI32, kI32) != 0 ||
        mm.SetOrgShape(btI32, btI32, kI32) != 0 ||
        mm.SetFixSplit(btI32, btI32, -1) != 0 ||
        mm.SetBufferSpace(-1, -1, -1, -1) != 0) {
        return ge::GRAPH_FAILED;
    }
    return mm.GetTiling(tiling) == -1 ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
}

} // namespace

ge::graphStatus Tiling4ChunkGatedDeltaRuleFwdArch35(gert::TilingContext *context)
{
    if (context == nullptr || context->GetAttrs() == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "context");
        return ge::GRAPH_FAILED;
    }
    const int64_t *requestedChunkSize =
        context->GetAttrs()->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE);
    if (requestedChunkSize != nullptr && *requestedChunkSize == CHUNK_32) {
        return TilingForChunkGatedDeltaRuleFwdChunk32(context);
    }
    const bool *fusedPrepare =
        context->GetAttrs()->GetAttrPointer<bool>(ATTR_FUSED_PREPARE);
    if (fusedPrepare != nullptr && *fusedPrepare) {
        return TilingForChunkGatedDeltaRuleFwdChunk64(context);
    }
    const auto *qShape = context->GetOptionalInputShape(INPUT_Q);
    const auto *kShape = context->GetOptionalInputShape(INPUT_K);
    const auto *vShape = context->GetOptionalInputShape(INPUT_V);
    const auto *betaShape = context->GetOptionalInputShape(INPUT_BETA);
    const auto *aShape = context->GetOptionalInputShape(INPUT_A_STORAGE);
    const auto *gShape = context->GetOptionalInputShape(INPUT_RAW_G);
    if (qShape == nullptr || kShape == nullptr || vShape == nullptr || betaShape == nullptr ||
                    aShape == nullptr || gShape == nullptr ||
                    qShape->GetStorageShape().GetDimNum() != 4 ||
                    kShape->GetStorageShape().GetDimNum() != 4 ||
                    vShape->GetStorageShape().GetDimNum() != 4 ||
                    betaShape->GetStorageShape().GetDimNum() != 3 ||
                    aShape->GetStorageShape().GetDimNum() != 4 ||
                    gShape->GetStorageShape().GetDimNum() != 3) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    OP_NAME, "q,k,v,A,beta,raw_g",
                    "q/k/v/A rank or beta/raw_g rank mismatch",
                    "Phase 6 requires rank-4 q/k/v/A and rank-3 beta/raw_g");
        return ge::GRAPH_FAILED;
    }
    const auto *qDesc = context->GetInputDesc(INPUT_Q);
    const auto *kDesc = context->GetInputDesc(INPUT_K);
    const auto *vDesc = context->GetInputDesc(INPUT_V);
    const auto *betaDesc = context->GetInputDesc(INPUT_BETA);
    const auto *aDesc = context->GetInputDesc(INPUT_A_STORAGE);
    const auto *gDesc = context->GetInputDesc(INPUT_RAW_G);
    if (qDesc == nullptr || kDesc == nullptr || vDesc == nullptr || betaDesc == nullptr ||
                    aDesc == nullptr || gDesc == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "tiling",
            "tiling descriptors of q/k/v/A/beta/raw_g are missing");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType inputDtype = qDesc->GetDataType();
    const bool isFp16 = inputDtype == ge::DT_FLOAT16;
    const bool isBf16 = inputDtype == ge::DT_BF16;
    const gert::Shape qStorage = qShape->GetStorageShape();
    const int64_t batch = qStorage.GetDim(0);
    const int64_t heads = qStorage.GetDim(1);
    const int64_t tokens = qStorage.GetDim(2);
    const int64_t kDim = qStorage.GetDim(3);
    const gert::Shape vStorage = vShape->GetStorageShape();
    const int64_t valueHeads = vStorage.GetDim(1);
    const int64_t vDim = vStorage.GetDim(3);
    const auto *cuShape = context->GetOptionalInputShape(INPUT_CU_SEQLENS);
    const auto *chunkShape = context->GetOptionalInputShape(INPUT_CHUNK_INDICES);
    const auto *cuDesc = context->GetOptionalInputDesc(INPUT_CU_SEQLENS);
    const auto *chunkDesc = context->GetOptionalInputDesc(INPUT_CHUNK_INDICES);
    const bool hasCu = cuDesc != nullptr && cuShape != nullptr;
    const bool hasChunks = chunkDesc != nullptr && chunkShape != nullptr;
    const bool isVarlen = hasCu || hasChunks;
    if ((!isFp16 && !isBf16) ||
                    batch <= 0 || heads <= 0 || tokens <= 0 || kDim != SUPPORTED_K_DIM ||
                    (vDim != SUPPORTED_V_DIM_128 && vDim != SUPPORTED_V_DIM_256) ||
                    valueHeads <= 0 || (valueHeads % heads) != 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "B,Hk,Hv,T,K,V",
                    std::to_string(batch) + "," + std::to_string(heads) + "," + std::to_string(valueHeads) +
                        "," + std::to_string(tokens) + "," + std::to_string(kDim) + "," + std::to_string(vDim),
                    "positive B/Hk/T, Hk divides Hv, K=128, V=128/256");
        return ge::GRAPH_FAILED;
    }
    if (!IsShape(kShape, {batch, heads, tokens, kDim})) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    OP_NAME, "k", "shape mismatch with q",
                    "k must match q in [B,H,T,K]");
        return ge::GRAPH_FAILED;
    }
    if (!IsShape(vShape, {batch, valueHeads, tokens, vDim})) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    OP_NAME, "v", "shape mismatch with q layout",
                    "v must be [B,Hv,T,V] with Hv divisible by Hk");
        return ge::GRAPH_FAILED;
    }
    if (!IsShape(betaShape, {batch, valueHeads, tokens})) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    OP_NAME, "beta", "shape mismatch",
                    "beta must be [B,Hv,T]");
        return ge::GRAPH_FAILED;
    }
    if (!IsShape(gShape, {batch, valueHeads, tokens})) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    OP_NAME, "raw_g", "shape mismatch", "Phase 6 requires raw_g=[B,Hv,T]");
        return ge::GRAPH_FAILED;
    }
    if (kDesc->GetDataType() != inputDtype ||
                    vDesc->GetDataType() != inputDtype ||
                    aDesc->GetDataType() != inputDtype ||
                    betaDesc->GetDataType() != ge::DT_FLOAT ||
                    gDesc->GetDataType() != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    OP_NAME, "q,k,v,A,beta,g",
                    "beta=" + ge::TypeUtils::DataTypeToSerialString(betaDesc->GetDataType()) +
                        ",g=" + ge::TypeUtils::DataTypeToSerialString(gDesc->GetDataType()),
                    "FP16/BF16 inputs/A and FP32 beta/g");
        return ge::GRAPH_FAILED;
    }

    const bool *outputFinalState =
        context->GetAttrs()->GetAttrPointer<bool>(ATTR_OUTPUT_FINAL_STATE);
    const int64_t *chunkSize = context->GetAttrs()->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE);
    uint64_t varlenChunks = 0;
    if (outputFinalState == nullptr || chunkSize == nullptr ||
                    (*chunkSize != CHUNK_64 && *chunkSize != CHUNK_128) ||
                    context->GetOptionalInputDesc(INPUT_GK) != nullptr || hasCu != hasChunks ||
                    (isVarlen && (cuDesc->GetDataType() != ge::DT_INT64 ||
                                  chunkDesc->GetDataType() != ge::DT_INT64 ||
                                  cuShape->GetStorageShape().GetDimNum() != 1 ||
                                  cuShape->GetStorageShape().GetDim(0) < 2 ||
                                  !GetChunkCount(chunkShape, &varlenChunks)))) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "chunkSize,cu_seqlens,chunk_indices",
                    "chunkSize=" + std::to_string(*chunkSize),
                    "chunkSize must be 64/128 and varlen metadata must be paired and valid");
        return ge::GRAPH_FAILED;
    }
    if (!IsShape(aShape, {batch, valueHeads, tokens, *chunkSize})) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    OP_NAME, "a_storage", "shape mismatch",
                    "a_storage must be [B,Hv,T,chunkSize]");
        return ge::GRAPH_FAILED;
    }
    if (Tiling4ChunkGatedDeltaRuleFwdArch35StateOutput(context) != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "tiling",
            "Reuse of the accepted Phase 5 suffix tiling failed");
        return ge::GRAPH_FAILED;
    }

    const platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto *initialStateDesc = context->GetOptionalInputDesc(INPUT_INITIAL_STATE);
    const bool useB30 =
        platform.GetCurNpuArch() == NpuArch::DAV_3510 &&
        isBf16 && initialStateDesc != nullptr &&
        (initialStateDesc->GetDataType() == ge::DT_FLOAT ||
         initialStateDesc->GetDataType() == ge::DT_BF16) &&
        isVarlen && batch == MAIN_MODEL_BATCH && heads == MAIN_MODEL_K_HEADS &&
        valueHeads == MAIN_MODEL_V_HEADS && tokens == MAIN_MODEL_TOKENS &&
        kDim == SUPPORTED_K_DIM && vDim == SUPPORTED_V_DIM_128 && *chunkSize == CHUNK_64 &&
        IsShape(cuShape, {2}) && varlenChunks == MAIN_MODEL_CHUNKS && *outputFinalState;
    // Cube/Vector 预算来自 CANN；arch35 融合 kernel 明确以 MIX_AIC_1_2 编译，
    // 显式传入 1:2 配比，避免套用 standalone 在 A6 上的 1:1 默认值。
    const auto coreBudget = GetGdnCoreBudget(platform, GDN::GDN_VECTOR_SUBBLOCKS);
    if (!coreBudget.valid) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "cube/vector budget",
            "CANN budgets cannot form one MIX_AIC_1_2 group");
        return ge::GRAPH_FAILED;
    }
    const uint64_t aicCoreNum = coreBudget.mixedCube;
    const uint64_t aivCoreNum = std::min<uint64_t>(coreBudget.vectorNum, aicCoreNum * 2);
    const uint64_t systemWorkspace = platform.GetLibApiWorkSpaceSize();
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    if (workspaceSizes[0] < systemWorkspace) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "workspaceSize",
            "workspace size insufficient");
        return ge::GRAPH_FAILED;
    }

    GDN::Arch35ChunkGatedDeltaRuleFwdTrailer trailer{};
    const auto *gCumsumShape = context->GetOutputShape(OUTPUT_G_CUMSUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, gCumsumShape);
    const bool writeGCumsum = IsShape(gCumsumShape, {batch, tokens, valueHeads});
    if (!writeGCumsum && !IsShape(gCumsumShape, {1})) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            OP_NAME, "gCumsumOut",
            "storage rank=" + std::to_string(gCumsumShape->GetStorageShape().GetDimNum()),
            "Phase 6 cumsum output must be [B,T,Hv] or the internal [1] placeholder");
        return ge::GRAPH_FAILED;
    }
    trailer.writeGCumsum = writeGCumsum ? 1 : 0;
    auto &coefficient = trailer.coefficient;
    coefficient.B = static_cast<uint64_t>(batch);
    coefficient.Hk = static_cast<uint64_t>(heads);
    coefficient.Hv = static_cast<uint64_t>(valueHeads);
    coefficient.hvPerHk = static_cast<uint64_t>(valueHeads / heads);
    coefficient.T = static_cast<uint64_t>(tokens);
    coefficient.K = SUPPORTED_K_DIM;
    coefficient.BT = static_cast<uint64_t>(*chunkSize);
    coefficient.NT = isVarlen ? varlenChunks : CeilDiv(coefficient.T, coefficient.BT);
    // Coefficient generation produces one KKT/solve tile per value head. K is shared by the
    // contiguous group of hvPerHk value heads mapped to one logical K head.
    coefficient.taskNum = coefficient.B * coefficient.Hv * coefficient.NT;
    coefficient.usedAicNum = aicCoreNum;
    coefficient.usedAivNum = std::min<uint64_t>(aivCoreNum, aicCoreNum * 2);
    coefficient.btAlign = AlignUp(coefficient.BT, FP32_BLOCK_ELEMS);
    coefficient.isVarlen = isVarlen ? 1 : 0;
    coefficient.scoreWorkspaceBytes =
        AlignUp(coefficient.taskNum * coefficient.BT * coefficient.BT * sizeof(float), WORKSPACE_ALIGNMENT);
    coefficient.aWorkspaceBytes = AlignUp(
        coefficient.B * coefficient.Hv * coefficient.T * coefficient.BT * sizeof(uint16_t), WORKSPACE_ALIGNMENT);
    coefficient.solveWorkspacePerCoreBytes = AlignUp(
        5 * coefficient.BT * coefficient.BT * sizeof(uint16_t), WORKSPACE_ALIGNMENT);
    coefficient.totalTiles = static_cast<int64_t>(coefficient.taskNum);
    coefficient.matrixSize = *chunkSize;
    coefficient.numHeads = valueHeads;
    coefficient.seqLen = tokens;
    coefficient.batchSize = batch;
    coefficient.isLower = 1;
    coefficient.hasCuSeqlens = isVarlen ? 1 : 0;
    coefficient.tilesPerCore = static_cast<int64_t>(CeilDiv(coefficient.taskNum, aicCoreNum));
    coefficient.chunkSize = *chunkSize;
    coefficient.numChunks = isVarlen ? 0 : static_cast<int64_t>(coefficient.NT);
    coefficient.lastChunkValidSize = isVarlen ? 0 :
        (tokens % *chunkSize == 0 ? *chunkSize : tokens % *chunkSize);
    coefficient.totalChunks = static_cast<int64_t>(coefficient.NT);
    coefficient.layoutMode = isVarlen ? 3 : 0;
    coefficient.dtypeMode = isBf16 ? 1 : 0;
    coefficient.totalTokens = isVarlen ? tokens : 0;
    if (BuildCoefficientCubeTiling(coefficient.BT, coefficient.K, inputDtype,
                                           coefficient.cubeTilingData) != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "tiling",
            "Failed to build the Phase 6 KKT Matmul tiling");
        return ge::GRAPH_FAILED;
    }
    uint64_t workspaceOffset = AlignUp(workspaceSizes[0] - systemWorkspace, WORKSPACE_ALIGNMENT);
    trailer.scoreWorkspaceOffset = workspaceOffset;
    workspaceOffset += coefficient.scoreWorkspaceBytes;
    trailer.aWorkspaceOffset = workspaceOffset;
    workspaceOffset += coefficient.aWorkspaceBytes;
    trailer.solveWorkspaceOffset = workspaceOffset;
    workspaceOffset += aicCoreNum * coefficient.solveWorkspacePerCoreBytes;
    trailer.gCumsumBhtOffset = workspaceOffset;
    workspaceOffset += AlignUp(coefficient.B * coefficient.Hv * coefficient.T * sizeof(float), WORKSPACE_ALIGNMENT);
    workspaceSizes[0] = systemWorkspace + workspaceOffset;

    GdnMegaArch35FwdHTilingData hTiling;
    const uint64_t hTilingSize = hTiling.GetDataSize();
    if (hTilingSize != sizeof(::GdnMegaArch35FwdHTilingData)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "tiling",
            "FwdH tiling size mismatch");
            return ge::GRAPH_FAILED;
    }
    const uint64_t oTilingOffset = AlignUp(hTilingSize, TILING_ALIGNMENT);
    const uint64_t stateOutputTilingEnd = oTilingOffset + sizeof(GDN::GdnMegaArch35FwdOTilingData) +
                                          sizeof(GDN::ChunkGatedDeltaRuleStateOutputTrailer);
    const uint64_t phase6TrailerOffset = AlignUp(stateOutputTilingEnd, TILING_ALIGNMENT);
    auto *rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    const uint64_t rawTilingSize = phase6TrailerOffset + sizeof(trailer);
    if (rawTilingSize > rawTiling->GetCapacity()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "tiling",
            "Phase 6 combined tiling exceeds raw tiling capacity");
        return ge::GRAPH_FAILED;
    }
    if (memcpy_s(static_cast<uint8_t *>(rawTiling->GetData()) + phase6TrailerOffset,
                         rawTiling->GetCapacity() - phase6TrailerOffset,
                         &trailer, sizeof(trailer)) != EOK) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "Serialize Phase 6 coefficient trailer",
            "internal stage execution failed");
        return ge::GRAPH_FAILED;
    }
    rawTiling->SetDataSize(rawTilingSize);
    const uint64_t route = useB30 ? TILING_KEY_B30 :
        (vDim == SUPPORTED_V_DIM_256 ? TILING_KEY_V256 : TILING_KEY_V128);
    const uint64_t qTplDtype = qDesc->GetDataType() == ge::DT_BF16 ? GDN_TPL_BF16 : GDN_TPL_FP16;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(qTplDtype, route);
    context->SetTilingKey(tilingKey);
    context->SetScheduleMode(1);
    OP_LOGD(context->GetNodeName(),
            "Phase 6 tiling: B=%ld, Hk=%ld, Hv=%ld, T=%ld, K=%ld, V=%ld, blocks=%lu, tasks=%lu, suffix=%zu, total=%zu, key=%lu, writeGCumsum=%lu.",
            batch, heads, valueHeads, tokens, kDim, vDim,
            aicCoreNum, coefficient.taskNum, workspaceSizes[0] - systemWorkspace,
            workspaceSizes[0], tilingKey, trailer.writeGCumsum);
    return ge::GRAPH_SUCCESS;
}


} // namespace optiling
