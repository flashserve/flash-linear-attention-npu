/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "op_common/log/log.h"
#include "graph/utils/type_utils.h"
#include "chunk_gated_delta_rule_fwd_32_tiling_data.h"

#include "platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace optiling {

static constexpr const char *OP_NAME = "ChunkGatedDeltaRuleFwdChunk32";
namespace {

constexpr size_t INPUT_Q = 0;
constexpr size_t INPUT_K = 1;
constexpr size_t INPUT_V = 2;
// The public low-level op reserves input 3 for FP32 beta. Chunk32 keeps its
// fixed BF16 beta in the otherwise-unused a_storage slot to preserve that ABI.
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
constexpr size_t ATTR_USE_QK_L2NORM = 12;
constexpr size_t ATTR_USE_BETA_SIGMOID = 13;
constexpr size_t ATTR_USE_EXP2 = 14;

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

void BuildWeightedTaskSchedule(gert::TilingContext *context, ChunkGatedDeltaRuleFwd32TilingData &tiling,
                               uint32_t seqCount, uint64_t taskCount)
{
    const uint32_t cores = tiling.coreNum;
    if (cores <= 1 || seqCount <= 1 || taskCount > std::numeric_limits<uint16_t>::max()) {
        return;
    }
    const size_t scheduleBytes = (cores + 1 + taskCount) * sizeof(uint16_t);
    const size_t tilingBytes = sizeof(tiling) + scheduleBytes;
    auto *rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr || tilingBytes > rawTiling->GetCapacity()) {
        return;
    }
    const auto *cuTensor = context->GetOptionalInputTensor(INPUT_CU_SEQLENS);
    if (cuTensor == nullptr || !gert::TensorPlacementUtils::IsOnHost(cuTensor->GetPlacement())) {
        return;
    }
    const int64_t *cu = cuTensor->GetData<int64_t>();
    if (cu == nullptr || cu[0] != 0 || cu[seqCount] != tiling.T) {
        return;
    }

    std::vector<std::pair<uint64_t, uint32_t>> sequences;
    sequences.reserve(seqCount);
    std::vector<uint64_t> gridLoads(cores, 0);
    uint64_t totalLoad = 0;
    for (uint32_t seq = 0; seq < seqCount; ++seq) {
        if (cu[seq + 1] < cu[seq] || cu[seq + 1] > tiling.T) {
            return;
        }
        const uint64_t length = static_cast<uint64_t>(cu[seq + 1] - cu[seq]);
        const uint64_t chunks = (length + CHUNK_SIZE - 1) / CHUNK_SIZE;
        // Empty sequences still copy or clear their final state.
        const uint64_t weight = std::max<uint64_t>(chunks, 1);
        sequences.emplace_back(weight, seq);
        totalLoad += weight * tiling.HV;
        const uint32_t first = seq * tiling.HV;
        for (uint32_t head = 0; head < tiling.HV; ++head) {
            gridLoads[(first + head) % cores] += weight;
        }
    }

    const uint64_t gridMax = *std::max_element(gridLoads.begin(), gridLoads.end());
    if (gridMax <= (totalLoad + cores - 1) / cores) {
        return;
    }
    std::sort(sequences.begin(), sequences.end(), [](const auto &a, const auto &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    using CoreLoad = std::pair<uint64_t, uint32_t>;
    std::priority_queue<CoreLoad, std::vector<CoreLoad>, std::greater<CoreLoad>> leastLoaded;
    for (uint32_t core = 0; core < cores; ++core) {
        leastLoaded.emplace(0, core);
    }
    std::vector<std::vector<uint16_t>> coreTasks(cores);
    uint64_t weightedMax = 0;
    for (const auto &[weight, seq] : sequences) {
        const uint32_t first = seq * tiling.HV;
        for (uint32_t head = 0; head < tiling.HV; ++head) {
            const auto [load, core] = leastLoaded.top();
            leastLoaded.pop();
            coreTasks[core].push_back(static_cast<uint16_t>(first + head));
            leastLoaded.emplace(load + weight, core);
            weightedMax = std::max(weightedMax, load + weight);
        }
    }
    if (weightedMax >= gridMax) {
        return;
    }

    // Keep each core's tasks in canonical order after choosing the assignments.
    auto *data = static_cast<uint8_t *>(rawTiling->GetData());
    auto *offsets = reinterpret_cast<uint16_t *>(data + sizeof(tiling));
    auto *ids = offsets + cores + 1;
    size_t index = 0;
    for (uint32_t core = 0; core < cores; ++core) {
        offsets[core] = static_cast<uint16_t>(index);
        auto &tasks = coreTasks[core];
        std::sort(tasks.begin(), tasks.end());
        std::copy(tasks.begin(), tasks.end(), ids + index);
        index += tasks.size();
    }
    offsets[cores] = static_cast<uint16_t>(index);
    tiling.hasWeightedTasks = 1;
    rawTiling->SetDataSize(tilingBytes);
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
    if (chunkSize == nullptr || *chunkSize != CHUNK_SIZE || scale == nullptr) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "chunkSize,scale",
                    chunkSize == nullptr ? "chunkSize=null" : std::to_string(*chunkSize),
                    "chunkSize=32 and a scale attribute are required");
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
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "tiling",
            "tiling metadata of q/k/v/beta/g/o/final_state is missing");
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
    if (batch <= 0 || keyHeads <= 0 || valueHeads <= 0 || tokens <= 0 ||
                    valueHeads % keyHeads != 0 || keyDim != HEAD_DIM || valueDim != HEAD_DIM) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "B,Hk,Hv,T,K,V",
                    std::to_string(batch) + "," + std::to_string(keyHeads) + "," + std::to_string(valueHeads) +
                        "," + std::to_string(tokens) + "," + std::to_string(keyDim) + "," + std::to_string(valueDim),
                    "positive B/H/T, Hv divisible by Hk, and K=V=128");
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
    // numel. The logical BNSD layout is already checked in ACLNN.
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
                    !(IsShape(oShape, {batch, valueHeads, tokens, valueDim}) || oFlat)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    OP_NAME, "k,v,beta,g,o", "storage shape mismatch",
                    "Chunk32 input or output storage shape is invalid");
        return ge::GRAPH_FAILED;
    }
    if (qDesc->GetDataType() != ge::DT_BF16 ||
                    kDesc->GetDataType() != ge::DT_BF16 ||
                    vDesc->GetDataType() != ge::DT_BF16 ||
                    betaDesc->GetDataType() != ge::DT_BF16 ||
                    gDesc->GetDataType() != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    OP_NAME, "q,k,v,beta,g",
                    std::string("q=") + ge::TypeUtils::DataTypeToSerialString(qDesc->GetDataType()) +
                        ",g=" + ge::TypeUtils::DataTypeToSerialString(gDesc->GetDataType()),
                    "Chunk32 requires BF16 q/k/v/beta and FP32 g");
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
                        (initialDesc->GetDataType() != ge::DT_BF16 &&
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
    const uint32_t blockDim = static_cast<uint32_t>(std::min<uint64_t>(taskCount, aicNum));
    tiling->coreNum = blockDim;
    const bool *useQkL2norm = context->GetAttrs()->GetAttrPointer<bool>(ATTR_USE_QK_L2NORM);
    const bool *useBetaSigmoid = context->GetAttrs()->GetAttrPointer<bool>(ATTR_USE_BETA_SIGMOID);
    const bool *useExp2 = context->GetAttrs()->GetAttrPointer<bool>(ATTR_USE_EXP2);
    tiling->useQkL2norm = useQkL2norm == nullptr || *useQkL2norm;
    tiling->useBetaSigmoid = useBetaSigmoid == nullptr || *useBetaSigmoid;
    tiling->useExp2 = useExp2 != nullptr && *useExp2;
    tiling->hasWeightedTasks = 0;
    if (hasCu) {
        BuildWeightedTaskSchedule(context, *tiling, static_cast<uint32_t>(stateBatch), taskCount);
    }
    size_t *workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = workspaceBytes;
    context->SetTilingKey(TILING_KEY);
    context->SetBlockDim(blockDim);
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
