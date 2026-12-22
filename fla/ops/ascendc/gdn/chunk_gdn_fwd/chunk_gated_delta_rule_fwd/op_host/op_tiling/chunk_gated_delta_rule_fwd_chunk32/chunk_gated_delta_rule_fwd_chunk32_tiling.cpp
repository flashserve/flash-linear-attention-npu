/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "graph/utils/type_utils.h"
#include "../../../op_kernel/internal/common/chunk_gated_delta_rule_fwd_32_tiling_data.h"

#include "platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

static constexpr const char *OP_NAME = "ChunkGatedDeltaRuleFwdChunk32";
namespace {

constexpr size_t INPUT_Q = 0;
constexpr size_t INPUT_K = 1;
constexpr size_t INPUT_V = 2;
// The public low-level op reserves input 3 for FP32 beta. Chunk32 keeps its
// main-dtype beta in the otherwise-unused a_storage slot to preserve that ABI.
constexpr size_t INPUT_BETA = 4;
constexpr size_t INPUT_RAW_G = 5;
constexpr size_t INPUT_INITIAL_STATE = 7;
constexpr size_t INPUT_CU_SEQLENS = 8;
constexpr size_t INPUT_CHUNK_INDICES = 9;
constexpr size_t OUTPUT_O = 0;
constexpr size_t OUTPUT_FINAL_STATE = 1;
constexpr size_t OUTPUT_Q_HAT = 4;
constexpr size_t ATTR_CHUNK_SIZE = 1;
constexpr size_t ATTR_OUTPUT_G_CUMSUM = 3;
constexpr size_t ATTR_SCALE = 2;
constexpr size_t ATTR_STATE_V_FIRST = 7;
constexpr size_t ATTR_ALLOW_NEG_EIGVAL = 8;
constexpr size_t ATTR_IS_OUT_L2NORM = 9;
constexpr size_t ATTR_OUTPUT_H = 10;
constexpr size_t ATTR_OUTPUT_BETA_EFF = 11;

constexpr int64_t CHUNK_SIZE = 32;
constexpr int64_t HEAD_DIM = 128;
constexpr uint64_t DEFAULT_WORKSPACE_BYTES = 16ULL * 1024ULL * 1024ULL;
constexpr uint64_t TILING_KEY = 32;

bool IsShape(const gert::StorageShape *shape, std::initializer_list<int64_t> dims)
{
    if (shape == nullptr) {
        return false;
    }
    const auto matches = [&dims](const gert::Shape &candidate) {
        if (candidate.GetDimNum() != dims.size()) {
            return false;
        }
        size_t index = 0;
        for (int64_t dim : dims) {
            if (candidate.GetDim(index++) != dim) {
                return false;
            }
        }
        return true;
    };
    return matches(shape->GetStorageShape()) || matches(shape->GetOriginShape());
}

} // namespace

ge::graphStatus TilingForChunkGatedDeltaRuleFwdChunk32(gert::TilingContext *context)
{
    if (context == nullptr || context->GetAttrs() == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "context");
        return ge::GRAPH_FAILED;
    }

    const int64_t *chunkSize = context->GetAttrs()->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE);
    const double *scale = context->GetAttrs()->GetAttrPointer<double>(ATTR_SCALE);
    if (chunkSize == nullptr || (*chunkSize != 16 && *chunkSize != CHUNK_SIZE) || scale == nullptr) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "chunkSize,scale",
                    chunkSize == nullptr ? "chunkSize=null" : std::to_string(*chunkSize),
                    "chunkSize=16/32 and a scale attribute are required");
        return ge::GRAPH_FAILED;
    }

    const auto *qShape = context->GetOptionalInputShape(INPUT_Q);
    const auto *kShape = context->GetOptionalInputShape(INPUT_K);
    const auto *vShape = context->GetOptionalInputShape(INPUT_V);
    const auto *betaShape = context->GetOptionalInputShape(INPUT_BETA);
    const auto *gShape = context->GetOptionalInputShape(INPUT_RAW_G);
    const auto *oShape = context->GetOutputShape(OUTPUT_O);
    const auto *stateShape = context->GetOutputShape(OUTPUT_FINAL_STATE);
    const auto *qDesc = context->GetInputDesc(INPUT_Q);
    const auto *kDesc = context->GetInputDesc(INPUT_K);
    const auto *vDesc = context->GetInputDesc(INPUT_V);
    const auto *betaDesc = context->GetInputDesc(INPUT_BETA);
    const auto *gDesc = context->GetInputDesc(INPUT_RAW_G);
    const auto *stateDesc = context->GetOutputDesc(OUTPUT_FINAL_STATE);
    if (qShape == nullptr || kShape == nullptr || vShape == nullptr ||
                    betaShape == nullptr || gShape == nullptr || oShape == nullptr ||
                    stateShape == nullptr || qDesc == nullptr || kDesc == nullptr ||
                    vDesc == nullptr || betaDesc == nullptr || gDesc == nullptr ||
                    stateDesc == nullptr) {
        OP_LOGE_WITHOUT_REPORT(
            OP_NAME, "%s: tiling metadata of q/k/v/beta/g/o/final_state is missing", __func__);
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &q = qShape->GetStorageShape();
    const gert::Shape &v = vShape->GetStorageShape();
    if (q.GetDimNum() != 4 || v.GetDimNum() != 4) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    OP_NAME, "q,v", std::to_string(q.GetDimNum()) + "," + std::to_string(v.GetDimNum()),
                    "q/k/v must use BNSD rank-4 storage");
        return ge::GRAPH_FAILED;
    }
    const int64_t batch = q.GetDim(0);
    const int64_t keyHeads = q.GetDim(1);
    const int64_t tokens = q.GetDim(2);
    const int64_t keyDim = q.GetDim(3);
    const int64_t valueHeads = v.GetDim(1);
    const int64_t valueDim = v.GetDim(3);
    const bool fp32 = qDesc->GetDataType() == ge::DT_FLOAT;
    const int64_t dim = fp32 ? CHUNK_SIZE : HEAD_DIM;
    const auto dtype = fp32 ? ge::DT_FLOAT : ge::DT_BF16;
    if (batch <= 0 || keyHeads <= 0 || valueHeads <= 0 || tokens <= 0 ||
                    valueHeads % keyHeads != 0 || keyDim != dim || valueDim != dim) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "B,Hk,Hv,T,K,V",
                    std::to_string(batch) + "," + std::to_string(keyHeads) + "," + std::to_string(valueHeads) +
                        "," + std::to_string(tokens) + "," + std::to_string(keyDim) + "," + std::to_string(valueDim),
                    "positive B/H/T, Hv divisible by Hk, and K=V=128 (BF16) or 32 (FP32)");
        return ge::GRAPH_FAILED;
    }
    constexpr int64_t kU32Max = static_cast<int64_t>(UINT32_MAX);
    // seqNum keeps export flags in the top nibble, so the sequence count
    // itself has to fit in the low 28 bits.
    constexpr int64_t kSeqCountMax = 0x0FFFFFFFLL;
    const uint64_t headTasks =
        static_cast<uint64_t>(batch) * static_cast<uint64_t>(valueHeads);
    if (batch > kU32Max || keyHeads > kU32Max || valueHeads > kU32Max ||
                    tokens > kU32Max || headTasks > static_cast<uint64_t>(kU32Max)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "B,Hk,Hv,T,B*Hv",
                    std::to_string(batch) + "," + std::to_string(keyHeads) + "," + std::to_string(valueHeads) +
                        "," + std::to_string(tokens) + "," + std::to_string(headTasks),
                    "must fit in uint32");
        return ge::GRAPH_FAILED;
    }
    // A caller-owned contiguous o can arrive with its storage collapsed to
    // numel. The logical BSND layout is already checked in ACLNN.
    uint64_t numel = headTasks;
    if (tokens > 0 && numel > UINT64_MAX / static_cast<uint64_t>(tokens)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    OP_NAME, "B*Hv*T*V", std::to_string(numel), "o numel must not overflow");
        return ge::GRAPH_FAILED;
    }
    numel *= static_cast<uint64_t>(tokens);
    if (valueDim > 0 && numel > UINT64_MAX / static_cast<uint64_t>(valueDim)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    OP_NAME, "B*Hv*T*V", std::to_string(numel), "o numel must not overflow");
        return ge::GRAPH_FAILED;
    }
    numel *= static_cast<uint64_t>(valueDim);
    if (numel > static_cast<uint64_t>(INT64_MAX)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    OP_NAME, "B*Hv*T*V", std::to_string(numel), "o numel must not overflow");
        return ge::GRAPH_FAILED;
    }
    const int64_t oNumel = static_cast<int64_t>(numel);
    const gert::Shape &oStorage = oShape->GetStorageShape();
    const bool oFlat = oStorage.GetDimNum() == 1 && oStorage.GetDim(0) == oNumel;
    if (!IsShape(kShape, {batch, keyHeads, tokens, keyDim}) ||
                    !IsShape(vShape, {batch, valueHeads, tokens, valueDim}) ||
                    !IsShape(betaShape, {batch, valueHeads, tokens}) ||
                    !IsShape(gShape, {batch, valueHeads, tokens}) ||
                    !(IsShape(oShape, {batch, tokens, valueHeads, valueDim}) || oFlat)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    OP_NAME, "k,v,beta,g,o", "storage shape mismatch",
                    "Chunk32 input or output storage shape is invalid");
        return ge::GRAPH_FAILED;
    }
    if (qDesc->GetDataType() != dtype ||
                    kDesc->GetDataType() != dtype ||
                    vDesc->GetDataType() != dtype ||
                    betaDesc->GetDataType() != dtype ||
                    gDesc->GetDataType() != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    OP_NAME, "q,k,v,beta,g",
                    std::string("q=") + ge::TypeUtils::DataTypeToSerialString(qDesc->GetDataType()) +
                        ",g=" + ge::TypeUtils::DataTypeToSerialString(gDesc->GetDataType()),
                    "Chunk32 requires matching BF16 or FP32 q/k/v/beta and FP32 g");
        return ge::GRAPH_FAILED;
    }

    const auto *cuShape = context->GetOptionalInputShape(INPUT_CU_SEQLENS);
    const auto *chunkShape = context->GetOptionalInputShape(INPUT_CHUNK_INDICES);
    const auto *cuDesc = context->GetOptionalInputDesc(INPUT_CU_SEQLENS);
    const auto *chunkDesc = context->GetOptionalInputDesc(INPUT_CHUNK_INDICES);
    const bool hasCu = cuShape != nullptr && cuDesc != nullptr;
    const bool hasChunks = chunkShape != nullptr && chunkDesc != nullptr;
    if (hasCu != hasChunks) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "cu_seqlens,chunk_indices",
                    std::string(hasCu ? "cu_seqlens=present" : "cu_seqlens=absent") + "," +
                        (hasChunks ? "chunk_indices=present" : "chunk_indices=absent"),
                    "varlen metadata must be paired");
        return ge::GRAPH_FAILED;
    }
    uint32_t seqNum = 0;
    int64_t stateBatch = batch;
    if (hasCu) {
        const gert::Shape &cu = cuShape->GetStorageShape();
        const gert::Shape &chunks = chunkShape->GetStorageShape();
        if (batch != 1 || cuDesc->GetDataType() != ge::DT_INT64 ||
                        chunkDesc->GetDataType() != ge::DT_INT64 ||
                        cu.GetDimNum() != 1 || cu.GetDim(0) < 2 ||
                        chunks.GetDimNum() != 1 || chunks.GetDim(0) < 0 ||
                        chunks.GetDim(0) % 2 != 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        OP_NAME, "cu_seqlens,chunk_indices",
                        std::string("cu=") + ge::TypeUtils::DataTypeToSerialString(cuDesc->GetDataType()) + "," +
                            std::to_string(cu.GetDimNum()) + "D",
                        "varlen metadata descriptor is invalid (B=1, int64, 1D, >=2 and even pairs)");
        return ge::GRAPH_FAILED;
    }
        stateBatch = cu.GetDim(0) - 1;
        if (stateBatch < 0 || stateBatch > kSeqCountMax) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        OP_NAME, "seq_count", std::to_string(stateBatch),
                        "sequence count must fit in the low 28 bits");
        return ge::GRAPH_FAILED;
    }
        seqNum = static_cast<uint32_t>(stateBatch);
    }
    // ACLNN validates the logical state shape. Executor-owned/output tensors
    // may reach tiling with a flattened storage descriptor, so do not repeat
    // that logical-shape check against StorageShape here.

    uint32_t hasInitial = 0;
    uint32_t initialFp32 = 0;
    const auto *initialShape = context->GetOptionalInputShape(INPUT_INITIAL_STATE);
    const auto *initialDesc = context->GetOptionalInputDesc(INPUT_INITIAL_STATE);
    if (initialShape != nullptr || initialDesc != nullptr) {
        if (initialShape == nullptr || initialDesc == nullptr ||
                        (initialDesc->GetDataType() != dtype &&
                         initialDesc->GetDataType() != ge::DT_FLOAT)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        OP_NAME, "initial_state", "initial state descriptor is invalid or dtype not BF16/FP32");
        return ge::GRAPH_FAILED;
    }
        hasInitial = 1;
        initialFp32 = initialDesc->GetDataType() == ge::DT_FLOAT ? 1U : 0U;
    }
    const ge::DataType stateDtype = stateDesc->GetDataType();
    if (hasInitial == 0 || initialFp32 != 0) {
        if (stateDtype != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        OP_NAME, "final_state", ge::TypeUtils::DataTypeToSerialString(stateDtype),
                        "final state must be FP32 when initial state is absent or FP32");
        return ge::GRAPH_FAILED;
    }
    } else {
        if (stateDtype != ge::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        OP_NAME, "final_state", ge::TypeUtils::DataTypeToSerialString(stateDtype),
                        "final state must be BF16 when initial state is BF16");
        return ge::GRAPH_FAILED;
    }
    }

    auto *tiling = context->GetTilingData<ChunkGatedDeltaRuleFwd32TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->chunkSize = static_cast<uint32_t>(*chunkSize);
    tiling->B = static_cast<uint32_t>(batch);
    tiling->HV = static_cast<uint32_t>(valueHeads);
    tiling->HK = static_cast<uint32_t>(keyHeads);
    tiling->T = static_cast<uint32_t>(tokens);
    tiling->hasInitial = hasInitial;
    tiling->scale = static_cast<float>(*scale);
    // Optional q_hat is a real tensor only when the caller asked for L2 output.
    // A missing optional output is not a reliable null pointer inside the kernel.
    const bool *outAttr = context->GetAttrs()->GetAttrPointer<bool>(ATTR_IS_OUT_L2NORM);
    const bool exportL2 = outAttr != nullptr && *outAttr;
    if (exportL2) {
        seqNum |= 0x80000000u;
    }
    const bool *outGA = context->GetAttrs()->GetAttrPointer<bool>(ATTR_OUTPUT_G_CUMSUM);
    if (outGA != nullptr && *outGA) {
        if (fp32 && valueHeads / keyHeads > 16) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                OP_NAME, "Hv/Hk", std::to_string(valueHeads / keyHeads),
                "FP32 C16/C32 training requires an integer in [1, 16]");
            return ge::GRAPH_FAILED;
        }
        seqNum |= 0x40000000u;
    }
    const bool *outH = context->GetAttrs()->GetAttrPointer<bool>(ATTR_OUTPUT_H);
    if (outH != nullptr && *outH) {
        seqNum |= 0x20000000u;
    }
    const bool *outBeta = context->GetAttrs()->GetAttrPointer<bool>(ATTR_OUTPUT_BETA_EFF);
    if (outBeta != nullptr && *outBeta) {
        seqNum |= 0x10000000u;
    }
    tiling->seqNum = seqNum;
    tiling->isOutL2norm = exportL2 ? 1U : 0U;
    tiling->initialFp32 = initialFp32;
    tiling->finalFp32 = stateDtype == ge::DT_FLOAT ? 1U : 0U;
    const bool *stateVFirst = context->GetAttrs()->GetAttrPointer<bool>(ATTR_STATE_V_FIRST);
    tiling->stateVFirst = stateVFirst != nullptr && *stateVFirst ? 1U : 0U;
    const bool *allowNeg = context->GetAttrs()->GetAttrPointer<bool>(ATTR_ALLOW_NEG_EIGVAL);
    tiling->allowNegEigval = allowNeg != nullptr && *allowNeg ? 1U : 0U;
    // stateBatch is the physical batch for fixed length and the logical sequence
    // count for packed input. All layouts use one task per sequence and value head.
    const uint64_t taskCount = static_cast<uint64_t>(stateBatch) * static_cast<uint64_t>(valueHeads);

    uint32_t aicNum = 1;
    uint64_t workspaceBytes = DEFAULT_WORKSPACE_BYTES;
    const platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    workspaceBytes = platform.GetLibApiWorkSpaceSize();
    aicNum = std::max<uint32_t>(static_cast<uint32_t>(platform.GetCoreNumAic()), 1U);
    const bool arch22 = platform.GetCurNpuArch() == NpuArch::DAV_2201;
    if (fp32 && (!arch22 || hasCu || tiling->stateVFirst || tiling->allowNegEigval ||
                 (seqNum & 0xb0000000U) != 0 || stateDtype != ge::DT_FLOAT)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            OP_NAME, "FP32 C32", "invalid platform, state or attributes",
            "requires DAV_2201, fixed length, FP32 K-first state and no fused activation");
        return ge::GRAPH_FAILED;
    }
    const bool window = arch22 && !fp32 && taskCount <= GDN_C32_MAX_CHAINS &&
                        tokens >= GDN_C32_MIN_WINDOW_TOKENS && aicNum > taskCount;
    const uint32_t blockDim = window ? aicNum : static_cast<uint32_t>(std::min<uint64_t>(taskCount, aicNum));
    tiling->coreNum = blockDim;
    size_t *workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = workspaceBytes;
    if (arch22) {
        const uint64_t bytes = fp32 ? GDN_C32_FP32_SCRATCH_BYTES : GDN_C32_ARCH22_SCRATCH_BYTES;
        workspace[0] += (window ? GDN_C32_WINDOW : blockDim) * bytes;
    }
    context->SetTilingKey(TILING_KEY);
    context->SetBlockDim(blockDim);
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
