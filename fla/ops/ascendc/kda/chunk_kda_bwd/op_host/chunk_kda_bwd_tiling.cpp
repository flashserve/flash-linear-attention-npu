#include "op_common/log/log.h"
#include "graph/utils/type_utils.h"
#include "chunk_kda_bwd_tiling.h"

#include <algorithm>
#include <cstdint>

#include <register/op_impl_registry.h>
#include "platform/platform_ascendc.h"
#include "platform/soc_spec.h"

#include "chunk_kda_bwd_a_tiling_processor.h"
#include "chunk_kda_bwd_c_tiling_processor.h"
#include "../op_kernel/kda_gate_bwd_post_common.h"
#include <string>

namespace optiling {

static constexpr const char *OP_NAME = "ChunkKdaBwd";
namespace {

constexpr uint64_t KDA_A_RAW_WORKSPACE_PER_CORE =
    4U * 64U * 64U * sizeof(float);

enum InputIndex : size_t {
    INPUT_Q = 0,
    INPUT_K,
    INPUT_V,
    INPUT_BETA,
    INPUT_GK,
    INPUT_AQK,
    INPUT_AKK,
    INPUT_W,
    INPUT_QG,
    INPUT_KG,
    INPUT_V_NEW,
    INPUT_H,
    INPUT_DO,
    INPUT_RAW_G,
    INPUT_A_LOG,
    INPUT_DT_BIAS,
    INPUT_CU_SEQLENS,
    INPUT_CHUNK_INDICES,
};

enum OutputIndex : size_t {
    OUTPUT_DQ = 0,
    OUTPUT_DK,
    OUTPUT_DV,
    OUTPUT_DB,
    OUTPUT_DG,
    OUTPUT_DA,
    OUTPUT_DBIAS,
};

enum AttrIndex : size_t {
    ATTR_SCALE = 0,
    ATTR_CHUNK_SIZE,
    ATTR_SAFE_GATE,
    ATTR_USE_GATE,
    ATTR_LOWER_BOUND,
    ATTR_DISABLE_RECOMPUTE,
    ATTR_USE_EXP2,
    ATTR_STATE_V_FIRST,
    ATTR_DEFER_GATE_POST,
};

uint64_t AlignUp(uint64_t value, uint64_t align)
{
    return (value + align - 1) / align * align;
}

uint64_t DtypeSize(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT ? 4U : 2U;
}

int64_t CeilDiv(int64_t a, int64_t b)
{
    return b == 0 ? 0 : (a + b - 1) / b;
}

ge::graphStatus BuildKernelBTiling(
    gert::TilingContext *context, const KDA::ChunkKdaBwdATilingData &a,
    uint64_t ubSize, uint32_t blockDim,
    GDN::ChunkGatedDeltaRuleBwdDhuTilingData &b,
    uint64_t &userWorkspaceBytes, float scale)
{
    const auto platform =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const bool isAscend950 =
        platform.GetCurNpuArch() == NpuArch::DAV_3510;
    const auto *qgDesc = context->GetInputDesc(INPUT_QG);
    const auto *gkDesc = context->GetInputDesc(INPUT_GK);
    const auto *qShapeStorage = context->GetRequiredInputShape(INPUT_Q);
    const auto *vShapeStorage = context->GetRequiredInputShape(INPUT_V);
    OP_CHECK_NULL_WITH_CONTEXT(context, qgDesc);
    if (gkDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "gk");
        return ge::GRAPH_FAILED;
    }
    if (qShapeStorage == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "q");
        return ge::GRAPH_FAILED;
    }
    if (vShapeStorage == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "v");
        return ge::GRAPH_FAILED;
    }
    if (qgDesc->GetDataType() != ge::DT_FLOAT16 &&
                    qgDesc->GetDataType() != ge::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    OP_NAME, "qg,kg,w",
                    ge::TypeUtils::DataTypeToSerialString(qgDesc->GetDataType()),
                    "qg/kg/w inputs must be FP16 or BF16");
        return ge::GRAPH_FAILED;
    }
    if (gkDesc->GetDataType() != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    OP_NAME, "gk", ge::TypeUtils::DataTypeToSerialString(gkDesc->GetDataType()),
                    "single-launch Kernel B requires saved gk in FP32");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape qShape = qShapeStorage->GetOriginShape();
    const gert::Shape vShape = vShapeStorage->GetOriginShape();
    const size_t dimAxis = a.isVarLen ? 2U : 3U;
    b.B = a.isVarLen ? 1 : static_cast<int64_t>(qShape.GetDim(0));
    b.HK = a.headNum;
    b.HV = a.headNum;
    b.T = a.seqlen;
    b.K = static_cast<int64_t>(qShape.GetDim(dimAxis));
    b.V = static_cast<int64_t>(vShape.GetDim(dimAxis));
    b.HRatio = 1;
    b.chunkSize = a.chunkSize;
    b.chunkNumForT = CeilDiv(b.T, b.chunkSize);
    b.totalChunkNum = a.isVarLen ? a.chunkNum : b.chunkNumForT;
    b.chunkTaskNum = a.isVarLen ? a.chunkNum : b.B * b.chunkNumForT;
    b.seqNum = b.B;
    if (a.isVarLen) {
        const auto *cuShape = context->GetOptionalInputShape(INPUT_CU_SEQLENS);
        if (cuShape == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "cu_seqlens");
            return ge::GRAPH_FAILED;
        }
        b.seqNum = static_cast<int64_t>(
            cuShape->GetOriginShape().GetDim(0) - 1);
    }
    b.headWindowNum = CeilDiv(b.HV, 4);
    b.taskNum = b.seqNum * b.headWindowNum;
    b.isVariable = a.isVarLen;
    b.hasDh0 = 0;
    b.dh0ClearCoreNum = 0;
    b.dh0ClearElemsPerCore = 0;
    b.dh0ClearTailElems = 0;
    b.hasGk = 1;
    b.scale = scale;

    const uint64_t qSize = DtypeSize(qgDesc->GetDataType());
    // Retain both state-update GEMM terms in FP32 until subtraction on all SoCs.
    const uint64_t termSize = sizeof(float);
    const uint64_t gateSize = DtypeSize(gkDesc->GetDataType());
    const uint64_t maxDim = static_cast<uint64_t>(std::max(b.K, b.V));
    const uint64_t gateElems = static_cast<uint64_t>(
        std::max<int32_t>(b.K, b.chunkSize));
    uint64_t row = static_cast<uint64_t>(b.K);
    const auto align32 = [](uint64_t bytes) { return AlignUp(bytes, 32); };
    while (row > 8) {
        const uint64_t fixedBytes =
            2 * align32(gateElems * gateSize) +
            align32(4U * gateElems * sizeof(float));
        uint64_t vectorBytes =
            2 * align32(row * maxDim * qSize) +
            2 * align32(row * maxDim * termSize) +
            2 * align32(row * maxDim * sizeof(float)) +
            2 * align32(row * static_cast<uint64_t>(b.V) * sizeof(float));
        if (qgDesc->GetDataType() == ge::DT_BF16) {
            vectorBytes +=
                2 * align32(row * static_cast<uint64_t>(b.V) *
                            (isAscend950 ? termSize : qSize));
        }
        if (fixedBytes + vectorBytes + 16U * 1024U <= ubSize) {
            break;
        }
        row /= 2;
    }
    b.vecRow = static_cast<int64_t>(std::max<uint64_t>(row, 8));

    b.qgWorkspaceElems = b.chunkSize * b.K;
    b.stateWorkspaceElems = static_cast<int64_t>(
        align32(static_cast<uint64_t>(b.K) * b.V * sizeof(float)) / qSize);
    b.dvStateWorkspaceElems = b.chunkSize * b.V;
    b.termQWorkspaceElems = b.K * b.V * termSize / qSize;
    b.dv2WorkspaceElems = 0;
    b.termWWorkspaceElems = b.K * b.V * termSize / qSize;

    int64_t offset = 0;
    b.qgWorkspaceOffset = offset;
    offset += b.qgWorkspaceElems;
    offset = static_cast<int64_t>(align32(static_cast<uint64_t>(offset) * qSize) / qSize);
    b.stateWorkspaceOffset = offset;
    offset += b.stateWorkspaceElems;
    b.dvStateWorkspaceOffset = offset;
    offset += b.dvStateWorkspaceElems;
    b.termQWorkspaceOffset = offset;
    offset += b.termQWorkspaceElems;
    b.dv2WorkspaceOffset = offset;
    offset += b.dv2WorkspaceElems;
    b.termWWorkspaceOffset = offset;
    offset += b.termWWorkspaceElems;
    b.workspaceElemsPerSubBlock = offset;

    userWorkspaceBytes = static_cast<uint64_t>(blockDim) * 8U *
        static_cast<uint64_t>(b.workspaceElemsPerSubBlock) * qSize;
    return ge::GRAPH_SUCCESS;
}

} // namespace

ge::graphStatus Tiling4ChunkKdaBwd(gert::TilingContext *context)
{
    const auto platform =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto *tiling = context->GetTilingData<KDA::ChunkKdaBwdTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    const auto *attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const auto *scale = attrs->GetAttrPointer<float>(ATTR_SCALE);
    const auto *chunkSize = attrs->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE);
    const auto *safeGate = attrs->GetAttrPointer<bool>(ATTR_SAFE_GATE);
    const auto *useGate = attrs->GetAttrPointer<bool>(ATTR_USE_GATE);
    const auto *lowerBound = attrs->GetAttrPointer<float>(ATTR_LOWER_BOUND);
    const auto *disableRecompute =
        attrs->GetAttrPointer<bool>(ATTR_DISABLE_RECOMPUTE);
    const auto *useExp2 = attrs->GetAttrPointer<bool>(ATTR_USE_EXP2);
    const auto *stateVFirst =
        attrs->GetAttrPointer<bool>(ATTR_STATE_V_FIRST);
    const auto *deferGatePost =
        attrs->GetAttrPointer<bool>(ATTR_DEFER_GATE_POST);
    if (scale == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "scale");
        return ge::GRAPH_FAILED;
    }
    if (chunkSize == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "chunkSize");
        return ge::GRAPH_FAILED;
    }
    if (safeGate == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "safe_gate");
        return ge::GRAPH_FAILED;
    }
    if (useGate == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "use_gate");
        return ge::GRAPH_FAILED;
    }
    if (lowerBound == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "lower_bound");
        return ge::GRAPH_FAILED;
    }
    if (disableRecompute == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "disableRecompute");
        return ge::GRAPH_FAILED;
    }
    if (useExp2 == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "use_exp2");
        return ge::GRAPH_FAILED;
    }
    if (stateVFirst == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "state_v_first");
        return ge::GRAPH_FAILED;
    }
    if (deferGatePost == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "defer_gate_post");
        return ge::GRAPH_FAILED;
    }
    if (!*disableRecompute) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    OP_NAME, "disable_recompute", std::to_string(*disableRecompute),
                    "disable_recompute=false is reserved but not supported");
        return ge::GRAPH_FAILED;
    }
    if (!*useExp2) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    OP_NAME, "use_exp2", std::to_string(*useExp2),
                    "use_exp2=false is reserved but not supported");
        return ge::GRAPH_FAILED;
    }
    if (*stateVFirst) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    OP_NAME, "state_v_first", std::to_string(*stateVFirst),
                    "state_v_first=true is reserved but not supported");
        return ge::GRAPH_FAILED;
    }

    const auto *wShape = context->GetOptionalInputShape(INPUT_W);
    const auto *qgShape = context->GetOptionalInputShape(INPUT_QG);
    const auto *kgShape = context->GetOptionalInputShape(INPUT_KG);
    const auto *vNewShape = context->GetOptionalInputShape(INPUT_V_NEW);
    const auto *hShape = context->GetOptionalInputShape(INPUT_H);
    const auto *wDesc = context->GetInputDesc(INPUT_W);
    const auto *qgDesc = context->GetInputDesc(INPUT_QG);
    const auto *kgDesc = context->GetInputDesc(INPUT_KG);
    const auto *vNewDesc = context->GetInputDesc(INPUT_V_NEW);
    const auto *hDesc = context->GetInputDesc(INPUT_H);
    if (wShape == nullptr || qgShape == nullptr ||
                    kgShape == nullptr || vNewShape == nullptr ||
                    hShape == nullptr || wDesc == nullptr ||
                    qgDesc == nullptr || kgDesc == nullptr ||
                    vNewDesc == nullptr || hDesc == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "tiling",
            "tiling metadata of w/qg/kg/v_new/h is missing");
        return ge::GRAPH_FAILED;
    }

    const uint32_t blockDim =
        std::max<uint32_t>(static_cast<uint32_t>(platform.GetCoreNumAic()), 1U);
    const bool isAscend950 =
        platform.GetCurNpuArch() == NpuArch::DAV_3510;
    const size_t systemWorkspace =
        static_cast<size_t>(platform.GetLibApiWorkSpaceSize());

    ChunkKdaBwdATilingContext aCtx{
        context->GetNodeName(),
        context->GetRequiredInputShape(INPUT_AQK),
        vNewShape,
        hShape,
        context->GetRequiredInputShape(INPUT_DO),
        context->GetOptionalInputShape(INPUT_CU_SEQLENS),
        context->GetOptionalInputShape(INPUT_CHUNK_INDICES),
        context->GetInputDesc(INPUT_AQK)->GetDataType(),
        vNewDesc->GetDataType(),
        hDesc->GetDataType(),
        context->GetInputDesc(INPUT_DO)->GetDataType(),
        *chunkSize, blockDim, systemWorkspace};
    KDA::ChunkKdaBwdATilingData aTiling{};
    ChunkKdaBwdATilingProcessor aProcessor(aCtx, aTiling);
    if (aProcessor.Process() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint64_t bUserWorkspace = 0;
    if (BuildKernelBTiling(
                    context, aTiling, ubSize, blockDim,
                    tiling->kernelB, bUserWorkspace, *scale) !=
                    ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    ChunkKdaBwdCTilingContext cCtx{};
    cCtx.nodeName = context->GetNodeName();
    const size_t cInputMap[KDA_C_INPUT_COUNT] = {
        INPUT_Q, INPUT_K, INPUT_V, INPUT_V_NEW, INPUT_GK, INPUT_BETA,
        INPUT_AKK, INPUT_H, INPUT_H, INPUT_V, INPUT_Q,
        INPUT_AKK, INPUT_RAW_G, INPUT_A_LOG, INPUT_DT_BIAS,
        INPUT_CU_SEQLENS, INPUT_CHUNK_INDICES};
    for (size_t i = 0; i < KDA_C_INPUT_COUNT; ++i) {
        const size_t inputIndex = cInputMap[i];
        const bool schemaOptional =
            inputIndex == INPUT_W || inputIndex == INPUT_QG ||
            inputIndex == INPUT_KG || inputIndex == INPUT_V_NEW ||
            inputIndex == INPUT_H || inputIndex == INPUT_RAW_G ||
            inputIndex == INPUT_A_LOG || inputIndex == INPUT_DT_BIAS ||
            inputIndex == INPUT_CU_SEQLENS ||
            inputIndex == INPUT_CHUNK_INDICES;
        cCtx.shapes[i] = schemaOptional ?
            context->GetOptionalInputShape(inputIndex) :
            context->GetRequiredInputShape(inputIndex);
        const auto *desc = context->GetInputDesc(inputIndex);
        if (desc != nullptr) {
            cCtx.types[i] = desc->GetDataType();
        }
    }
    cCtx.types[KDA_C_DQ_RAW] = ge::DT_FLOAT;
    cCtx.types[KDA_C_DAQK] = ge::DT_FLOAT;
    cCtx.scale = *scale;
    cCtx.chunkSize = *chunkSize;
    cCtx.safeGate = *safeGate;
    const gert::Shape publicQShape =
        context->GetRequiredInputShape(INPUT_Q)->GetOriginShape();
    const bool denseGateFusion =
        isAscend950 && *useGate && *safeGate && aTiling.isVarLen == 0 &&
        publicQShape.GetDimNum() == 4 &&
        publicQShape.GetDim(1) > 0 &&
        publicQShape.GetDim(2) % *chunkSize == 0;
    cCtx.useGateInKernel = denseGateFusion;
    cCtx.lowerBound = *lowerBound;
    cCtx.validateIntermediateShapes = false;
    cCtx.aicCoreNum = blockDim;
    cCtx.systemWorkspaceSize = systemWorkspace;
    ChunkKdaBwdCTilingProcessor cProcessor(cCtx, tiling->kernelC);
    if (cProcessor.Process() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tiling->kernelC.deferGatePost = *deferGatePost ? 1 : 0;

    const uint64_t cTotalWorkspace = cProcessor.GetWorkspaceSize();
    if (cTotalWorkspace < systemWorkspace) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "tiling",
            "Kernel C workspace is smaller than system workspace");
        return ge::GRAPH_FAILED;
    }
    const uint64_t cUserWorkspace = cTotalWorkspace - systemWorkspace;
    const gert::Shape qShape =
        context->GetRequiredInputShape(INPUT_Q)->GetOriginShape();
    const gert::Shape vShape =
        context->GetRequiredInputShape(INPUT_V)->GetOriginShape();
    const gert::Shape akkShape =
        context->GetRequiredInputShape(INPUT_AKK)->GetOriginShape();
    const bool varlen = aTiling.isVarLen != 0;
    const uint64_t tokenCount = static_cast<uint64_t>(
        qShape.GetShapeSize() / qShape.GetDim(varlen ? 2U : 3U));
    const uint64_t dataBytes = DtypeSize(
        context->GetInputDesc(INPUT_Q)->GetDataType());
    const uint64_t kDim = tiling->kernelB.K;
    const uint64_t vDim = tiling->kernelB.V;
    const uint64_t headNum = tiling->kernelB.HV;
    const uint64_t chunkTasks = tiling->kernelB.chunkTaskNum;
    uint64_t cursor = 0;
    const auto reserve = [&cursor](uint64_t bytes) {
        const uint64_t offset = cursor;
        cursor = AlignUp(cursor + bytes, KDA::KDA_BWD_WORKSPACE_ALIGN);
        return offset;
    };
    // Every private workspace region starts on a 512-byte boundary, so the
    // offsets travel to the device in 512-byte units (see
    // KDA_BWD_WORKSPACE_ALIGN).  The unit change keeps the fused tiling
    // payload inside the proven A5 kernel-argument budget while lifting the
    // single fused launch from the old 4 GiB byte-offset limit to a 2 TiB
    // budget: a long-context SFT pack with T * H = 2^21 needs about 4.3 GiB
    // of private workspace, which the previous byte-valued fields rejected.
    const auto encodeOffset = [](uint64_t bytes) {
        return static_cast<uint32_t>(bytes / KDA::KDA_BWD_WORKSPACE_ALIGN);
    };
    tiling->dv0Offset = encodeOffset(reserve(tokenCount * vDim * dataBytes));
    tiling->dqRawOffset =
        encodeOffset(reserve(tokenCount * kDim * sizeof(float)));
    tiling->dAqkOffset = encodeOffset(
        reserve(static_cast<uint64_t>(akkShape.GetShapeSize()) * sizeof(float)));
    tiling->dhOffset = encodeOffset(
        reserve(chunkTasks * headNum * kDim * vDim * dataBytes));
    tiling->dvScanOffset =
        encodeOffset(reserve(tokenCount * vDim * dataBytes));
    tiling->dAkkOffset = encodeOffset(
        reserve(static_cast<uint64_t>(akkShape.GetShapeSize()) * sizeof(float)));
    tiling->kernelBWorkspaceOffset = encodeOffset(cursor);
    cursor = AlignUp(cursor + bUserWorkspace, KDA::KDA_BWD_WORKSPACE_ALIGN);
    cursor = AlignUp(
        cursor + static_cast<uint64_t>(tiling->kernelC.usedCoreNum) *
                     KDA_A_RAW_WORKSPACE_PER_CORE,
        KDA::KDA_BWD_WORKSPACE_ALIGN);
    tiling->kernelCWorkspaceOffset = encodeOffset(cursor);
    cursor += cUserWorkspace;
    if (cursor / KDA::KDA_BWD_WORKSPACE_ALIGN > UINT32_MAX) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "inputs",
            "actual=unsupported input combination; expected a supported combination of shape, dtype and layout");
        return ge::GRAPH_FAILED;
    }
    const uint64_t totalWorkspace = systemWorkspace + cursor;

    context->SetBlockDim(blockDim);
    context->SetTilingKey(cProcessor.GetTilingKey());
    context->SetScheduleMode(1);
    context->GetWorkspaceSizes(1)[0] = totalWorkspace;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4ChunkKdaBwd(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkKdaBwd)
    .Tiling(Tiling4ChunkKdaBwd)
    .TilingParse<ChunkKdaBwdCompileInfo>(TilingPrepare4ChunkKdaBwd);

ge::graphStatus Tiling4KdaGateBwdPost(gert::TilingContext *context)
{
    constexpr size_t INPUT_DG_ACT = 0;
    constexpr size_t INPUT_RAW_G = 1;
    constexpr size_t INPUT_A_LOG = 2;
    constexpr size_t INPUT_DT_BIAS = 3;
    constexpr size_t INPUT_CU_SEQLENS = 4;
    constexpr size_t INPUT_CHUNK_INDICES = 5;
    constexpr size_t ATTR_CHUNK_SIZE = 0;
    constexpr size_t ATTR_SAFE_GATE = 1;
    constexpr size_t ATTR_LOWER_BOUND = 2;
    constexpr size_t ATTR_INPUT_SCANNED = 3;

    const auto *attrs = context->GetAttrs();
    const auto *dgShapeStorage =
        context->GetRequiredInputShape(INPUT_DG_ACT);
    const auto *rawShapeStorage =
        context->GetRequiredInputShape(INPUT_RAW_G);
    const auto *aLogShapeStorage =
        context->GetRequiredInputShape(INPUT_A_LOG);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    if (dgShapeStorage == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "dg");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_NULL_WITH_CONTEXT(context, rawShapeStorage);
    if (aLogShapeStorage == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "a_log");
        return ge::GRAPH_FAILED;
    }

    const auto *chunkSize =
        attrs->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE);
    const auto *safeGate = attrs->GetAttrPointer<bool>(ATTR_SAFE_GATE);
    const auto *lowerBound =
        attrs->GetAttrPointer<float>(ATTR_LOWER_BOUND);
    const auto *inputScanned =
        attrs->GetAttrPointer<bool>(ATTR_INPUT_SCANNED);
    if (chunkSize == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "chunkSize");
        return ge::GRAPH_FAILED;
    }
    if (safeGate == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "safe_gate");
        return ge::GRAPH_FAILED;
    }
    if (lowerBound == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "lower_bound");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_NULL_WITH_CONTEXT(context, inputScanned);
    if (*chunkSize != 64) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    OP_NAME, "chunkSize", std::to_string(*chunkSize),
                    "KdaGateBwdPost requires chunkSize=64");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape dgStorageShape = dgShapeStorage->GetOriginShape();
    const gert::Shape rawShape = rawShapeStorage->GetOriginShape();
    // 组合入口（aclnnChunkKdaBwd）把 dg 作为父算子的输出/累积缓冲区传入，部分后端
    // 会把该 tensor 的 origin shape 记成一维（元素个数）。此时 dg_act 与 raw_g 覆盖
    // 同一段 canonical BHTK/HTK 存储，直接以 raw_g 的形状作为规范形状。
    gert::Shape dgShape = dgStorageShape;
    if (dgStorageShape.GetDimNum() == 1U && rawShape.GetDimNum() > 1U &&
        dgStorageShape.GetShapeSize() == rawShape.GetShapeSize()) {
        dgShape = rawShape;
    }
    const bool isVarLen = dgShape.GetDimNum() == 3U;
    const bool hasCuSeqlens =
        context->GetOptionalInputShape(INPUT_CU_SEQLENS) != nullptr;
    const bool hasChunkIndices =
        context->GetOptionalInputShape(INPUT_CHUNK_INDICES) != nullptr;
    if (hasCuSeqlens != hasChunkIndices ||
                    isVarLen != hasCuSeqlens) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "cu_seqlens,chunk_indices,dg",
                    std::string("cu_seqlens=") + (hasCuSeqlens ? "present" : "absent") +
                        ",chunk_indices=" + (hasChunkIndices ? "present" : "absent") +
                        ",dg_rank=" + std::to_string(dgShape.GetDimNum()),
                    "rank-3 GatePost requires cu_seqlens/chunk_indices and rank-4 GatePost forbids them");
        return ge::GRAPH_FAILED;
    }
    if (dgShape.GetDimNum() != (isVarLen ? 3U : 4U) ||
                    rawShape.GetDimNum() != dgShape.GetDimNum() ||
                    rawShape.GetShapeSize() != dgShape.GetShapeSize()) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    OP_NAME, "dg,raw_g",
                    "dg_rank=" + std::to_string(dgShape.GetDimNum()) +
                        ",raw_rank=" + std::to_string(rawShape.GetDimNum()) +
                        ",dg_size=" + std::to_string(dgShape.GetShapeSize()) +
                        ",raw_size=" + std::to_string(rawShape.GetShapeSize()),
                    "dg_act/raw_g shapes must match canonical BHTK/HTK layout");
        return ge::GRAPH_FAILED;
    }

    const size_t headAxis = isVarLen ? 0U : 1U;
    const size_t tokenAxis = isVarLen ? 1U : 2U;
    const size_t keyAxis = isVarLen ? 2U : 3U;
    const int64_t batch = isVarLen ? 1 : dgShape.GetDim(0);
    const int64_t heads = dgShape.GetDim(headAxis);
    const int64_t seqlen = dgShape.GetDim(tokenAxis);
    const int64_t keyDim = dgShape.GetDim(keyAxis);
    if (batch <= 0 || heads <= 0 || seqlen <= 0 || keyDim != 128) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "B,H,T,K",
                    std::to_string(batch) + "," + std::to_string(heads) + "," +
                        std::to_string(seqlen) + "," + std::to_string(keyDim),
                    "KdaGateBwdPost requires positive B/H/T and K=128");
        return ge::GRAPH_FAILED;
    }
    if (aLogShapeStorage->GetOriginShape().GetShapeSize() != heads) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    OP_NAME, "a_log",
                    std::to_string(aLogShapeStorage->GetOriginShape().GetShapeSize()),
                    "a_log must contain one FP32 value per head (H=" + std::to_string(heads) + ")");
        return ge::GRAPH_FAILED;
    }

    int64_t chunkNum = 0;
    const int64_t chunkNumPerBatch = CeilDiv(seqlen, *chunkSize);
    if (isVarLen) {
        const auto *chunkShape =
            context->GetOptionalInputShape(INPUT_CHUNK_INDICES);
        if (chunkShape == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "chunk");
            return ge::GRAPH_FAILED;
        }
        const int64_t metadataElems =
            chunkShape->GetOriginShape().GetShapeSize();
        if (metadataElems <= 0 || metadataElems % 2 != 0) {
        OP_LOGE_FOR_INVALID_LISTSIZE(
                        OP_NAME, "chunk_indices", std::to_string(metadataElems),
                        "2 * chunk_num (sequence, local_chunk) pairs");
        return ge::GRAPH_FAILED;
    }
        chunkNum = metadataElems / 2;
        // DecodeTask reads each pair from GM using a fixed-size scratch buffer.
        // The packed task count is not limited by a tiling/UB metadata table.
    } else {
        chunkNum = batch * chunkNumPerBatch;
    }

    const auto platform =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t availableAiv = std::max<uint32_t>(
        static_cast<uint32_t>(platform.GetCoreNumAiv()), 1U);
    // A5 scalar dA stores are only four bytes wide.  Serializing heads on one
    // AIV avoids concurrent unaligned stores sharing and overwriting the same
    // 32-byte GM block.  Other architectures retain the parallel head map.
    const bool isAscend950 =
        platform.GetCurNpuArch() == NpuArch::DAV_3510;
    const uint32_t usedCoreNum = isAscend950 ? 1U : std::max<uint32_t>(
        std::min<uint32_t>(static_cast<uint32_t>(heads), availableAiv), 1U);
    auto *tiling =
        context->GetTilingData<KDA::KdaGateBwdPostTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->batch = static_cast<int32_t>(batch);
    tiling->seqlen = static_cast<int32_t>(seqlen);
    tiling->headNum = static_cast<int32_t>(heads);
    tiling->keyDim = static_cast<int32_t>(keyDim);
    tiling->chunkSize = static_cast<int32_t>(*chunkSize);
    tiling->chunkNum = static_cast<int32_t>(chunkNum);
    tiling->chunkNumPerBatch = static_cast<int32_t>(chunkNumPerBatch);
    tiling->usedCoreNum = static_cast<int32_t>(usedCoreNum);
    tiling->isVarLen = isVarLen ? 1 : 0;
    tiling->hasDtBias =
        context->GetOptionalInputShape(INPUT_DT_BIAS) != nullptr ? 1 : 0;
    tiling->inputScanned = *inputScanned ? 1 : 0;
    tiling->reserved1 = 0;
    tiling->lowerBound = *lowerBound;
    if (isVarLen) {
        const auto *cuTensor =
            context->GetOptionalInputTensor(INPUT_CU_SEQLENS);
        const auto *chunkTensor =
            context->GetOptionalInputTensor(INPUT_CHUNK_INDICES);
        OP_CHECK_NULL_WITH_CONTEXT(context, cuTensor);
        OP_CHECK_NULL_WITH_CONTEXT(context, chunkTensor);
        const int64_t *cu = cuTensor->GetData<int64_t>();
        const int64_t *chunks = chunkTensor->GetData<int64_t>();
        if (cu == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "cu_seqlens");
            return ge::GRAPH_FAILED;
        }
        if (chunks == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "chunk_indices");
            return ge::GRAPH_FAILED;
        }
        const int64_t cuElems =
            cuTensor->GetStorageShape().GetShapeSize();
        int64_t packedCursor = 0;
        for (int64_t task = 0; task < chunkNum; ++task) {
            const int64_t sequence = chunks[2 * task];
            const int64_t localChunk = chunks[2 * task + 1];
            if (sequence < 0 || sequence + 1 >= cuElems ||
                            localChunk < 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            OP_NAME, "chunk_indices",
                            std::to_string(sequence) + "," + std::to_string(localChunk),
                            "task " + std::to_string(task) +
                                " requires 0 <= sequence < seq_num and local_chunk >= 0");
        return ge::GRAPH_FAILED;
    }
            const int64_t seqBegin = cu[sequence];
            const int64_t seqEnd = cu[sequence + 1];
            const int64_t begin = seqBegin + localChunk * *chunkSize;
            const int64_t end = std::min<int64_t>(begin + *chunkSize, seqEnd);
            if (seqBegin < 0 || seqEnd < seqBegin ||
                            seqEnd > seqlen || begin < seqBegin ||
                            begin >= seqEnd || end <= begin ||
                            begin != packedCursor) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            OP_NAME, "chunk_indices",
                            "{seq=" + std::to_string(sequence) + ",chunk=" + std::to_string(localChunk) + "}",
                            "task " + std::to_string(task) +
                                " must follow canonical packed order {seq=" + std::to_string(packedCursor) + "}");
        return ge::GRAPH_FAILED;
    }
            packedCursor = end;
        }
        if (packedCursor != seqlen) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        OP_NAME, "chunk_indices", std::to_string(packedCursor),
                        "canonical packed chunks must cover all " + std::to_string(seqlen) + " tokens");
        return ge::GRAPH_FAILED;
    }
    }

    context->SetBlockDim(usedCoreNum);
    // Task decoding and token addressing use tiling.isVarLen at runtime.
    // Reuse the same device specialization for dense and packed layouts so
    // the proven A5 reverse-scan pipeline is compiled only once.
    context->SetTilingKey(*safeGate ? 1U : 3U);
    context->GetWorkspaceSizes(1)[0] =
        platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4KdaGateBwdPost(
    gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(KdaGateBwdPost)
    .Tiling(Tiling4KdaGateBwdPost)
    .TilingParse<ChunkKdaBwdCompileInfo>(TilingPrepare4KdaGateBwdPost);

IMPL_OP_OPTILING(KdaGateBwdPostVarlen)
    .Tiling(Tiling4KdaGateBwdPost)
    .TilingParse<ChunkKdaBwdCompileInfo>(TilingPrepare4KdaGateBwdPost);

} // namespace optiling
