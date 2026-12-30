// 校验 GE 描述符、计算 UB 用量，并将分核参数写入 tiling 数据。

#include "kda_recoverssm_commit_compact_fused_common.h"
#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>

#include "err/ops_err.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/kda_recoverssm_commit_compact_fused_tiling.h"
#include "../op_kernel/kda_recoverssm_commit_compact_fused_tiling_key.h"

namespace optiling
{
namespace
{
using namespace KdaRecoverssm;

constexpr const char *Names[] = {"state", "correction", "conv", "normalized_key", "decay",
                                 "state_indices", "state_commit_lens", "final_state_indices",
                                 "boundary_commit_lens", "boundary_state_indices", "boundary_recovery_lens"};

// 校验张量页列表中第一层张量或请求向量的逻辑形状。
ge::graphStatus CheckShape(gert::TilingContext *context, size_t input, std::initializer_list<int64_t> expected)
{
    const auto &shape = context->GetDynamicInputShape(input, 0)->GetOriginShape();
    size_t axis = 0;
    bool matches = shape.GetDimNum() == expected.size();
    for (int64_t dim : expected) {
        matches = matches && shape.GetDim(axis++) == dim;
    }
    if (!matches) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[input], "Invalid shape.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// GE 可能省略连续视图的步长，仅在这种情况下推导连续步长。
ge::graphStatus ReadStrides(gert::TilingContext *context, size_t input, uint64_t *pitch, size_t layer = 0)
{
    const auto *shapePtr = context->GetDynamicInputShape(input, layer);
    if (shapePtr == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[input], "Missing dynamic input shape.");
        return ge::GRAPH_FAILED;
    }
    const auto &shape = shapePtr->GetOriginShape();
    const auto rank = shape.GetDimNum();
    const auto *strides = context->GetDynamicInputStride(input, layer);
    const bool dense = strides == nullptr || strides->GetDimNum() == 0;
    if (!dense && strides->GetDimNum() != rank) {
        const std::string reason = "Expected representable non-negative element strides for " +
            ActualShape(shape) + ", " + "got stride rank " + std::to_string(strides->GetDimNum());
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[input], reason.c_str());
        return ge::GRAPH_FAILED;
    }
    uint64_t next = 1;
    for (size_t n = rank; n > 0; --n) {
        const size_t i = n - 1;
        if (!dense && strides->GetStride(i) < 0) {
            const std::string reason = "Expected representable non-negative element strides for " +
                ActualShape(shape) + ", " + "got " + std::to_string(strides->GetStride(i)) + " on axis " + std::to_string(i);
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[input], reason.c_str());
            return ge::GRAPH_FAILED;
        }
        pitch[i] = dense ? next : static_cast<uint64_t>(strides->GetStride(i));
        if (rank == PageRank && i == ColumnAxis && pitch[i] != 1) {
            const std::string reason = "Expected last-axis stride 1, got " + std::to_string(pitch[i]);
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[input], reason.c_str());
            return ge::GRAPH_FAILED;
        }
        const uint64_t size = std::max<int64_t>(1, shape.GetDim(i));
        if (dense && next > std::numeric_limits<uint64_t>::max() / size) {
            const std::string reason = "Expected representable non-negative element strides for " +
                ActualShape(shape) + ", " + "dense stride overflows on axis " + std::to_string(i);
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[input], reason.c_str());
            return ge::GRAPH_FAILED;
        }
        if (dense) {
            next *= size;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 按架构确定状态矩阵的行划分，并按 State 数据类型选择 kernel 特化。
// 写出 tiling 数据和系统 workspace 大小。
ge::graphStatus TileCommit(gert::TilingContext *context)
{
    const auto *attrs = context->GetAttrs();
    const auto *align = attrs ? attrs->GetAttrPointer<bool>(0) : nullptr;
    const auto *sentinel = attrs ? attrs->GetAttrPointer<int64_t>(1) : nullptr;
    if (!align || !sentinel) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "attributes", "Expected align_mode and null_block_id.");
        return ge::GRAPH_FAILED;
    }
    uint64_t layers = 0;
    for (size_t group = 0; group < StateIndicesInput; ++group) {
        const auto *info = context->GetIrInputInstanceInfo(group);
        if (!info) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context->GetNodeName(), Names[group], "Expected a dynamic input group, got no group.");
            return ge::GRAPH_FAILED;
        }
        const auto count = info->GetInstanceNum();
        if (group == StateRefInput) {
            layers = count;
            if (layers == 0 || layers > UINT32_MAX) {
                const std::string reason = "Expected 1..UINT32_MAX dynamic pages, got " + std::to_string(layers);
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[group], reason.c_str());
                return ge::GRAPH_FAILED;
            }
        } else if (count != layers) {
            const std::string reason = "Expected " + std::to_string(layers) + " layers, got " +
                std::to_string(count);
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[group], reason.c_str());
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t i = 0; i < InputCount; ++i) {
        if (!context->GetDynamicInputShape(i, 0) || !context->GetDynamicInputDesc(i, 0)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[i], "Missing input descriptor.");
            return ge::GRAPH_FAILED;
        }
        const auto type = context->GetDynamicInputDesc(i, 0)->GetDataType();
        const auto &rule = i < StateIndicesInput ? PageTypes[i] : RequestType;
        if (std::find(rule.types.begin(), rule.types.end(), type) == rule.types.end()) {
            const std::string reason = std::string("Expected ") + rule.description + ", got GE dtype " +
                std::to_string(static_cast<int>(type));
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[i], reason.c_str());
            return ge::GRAPH_FAILED;
        }
    }
    const auto &state = context->GetDynamicInputShape(StateRefInput, 0)->GetOriginShape();
    const auto &conv = context->GetDynamicInputShape(ConvRefInput, 0)->GetOriginShape();
    const auto &key = context->GetDynamicInputShape(KeyInput, 0)->GetOriginShape();
    const auto &batch = context->GetDynamicInputShape(StateIndicesInput, 0)->GetOriginShape();
    for (size_t group = 0; group < StateIndicesInput; ++group) {
        const auto firstType = context->GetDynamicInputDesc(group, 0)->GetDataType();
        const auto &firstShape = context->GetDynamicInputShape(group, 0)->GetOriginShape();
        for (size_t layer = 1; layer < layers; ++layer) {
            const auto *desc = context->GetDynamicInputDesc(group, layer);
            if (!desc || desc->GetDataType() != firstType) {
                const std::string reason = "Layer " + std::to_string(layer) +
                    " must have the same dtype as layer 0.";
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[group], reason.c_str());
                return ge::GRAPH_FAILED;
            }
            const auto *layerShapePtr = context->GetDynamicInputShape(group, layer);
            if (!layerShapePtr || layerShapePtr->GetOriginShape() != firstShape) {
                const std::string reason = "Layer " + std::to_string(layer) +
                    " must have the same shape as layer 0.";
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[group], reason.c_str());
                return ge::GRAPH_FAILED;
            }
        }
    }
    if (state.GetDimNum() != 4 || conv.GetDimNum() != 3 || key.GetDimNum() != 4 || batch.GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "shapes", "Expected rank 4 state and key, rank 3 conv and rank 1 request vectors.");
        return ge::GRAPH_FAILED;
    }
    const auto blocks = state.GetDim(0);
    const auto heads = state.GetDim(1);
    const auto channels = conv.GetDim(1);
    const auto history = conv.GetDim(2);
    const auto keyHeads = key.GetDim(1);
    const auto slots = key.GetDim(2);
    const auto requests = batch.GetDim(0);
    if (blocks <= 0 || heads <= 0 || keyHeads <= 0 || heads % keyHeads ||
        channels <= 0 || channels > INT32_MAX || history <= 0 || history > INT32_MAX ||
        slots < 0 || slots > history || requests <= 0 || key.GetDim(0) < requests ||
        layers > UINT64_MAX / static_cast<uint64_t>(requests)) {
        const std::string reason = "Expected positive P,HK,HV with HK dividing HV, 1<=C,W<=INT32_MAX, "
            "0<=S<=W, R>=B>0 and D*B within UINT64_MAX; got state=" + ActualShape(state) +
            ", conv=" + ActualShape(conv) + ", normalized_key=" + ActualShape(key) +
            ", state_indices=" + ActualShape(batch) + ", D=" + std::to_string(layers);
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "dimensions", reason.c_str());
        return ge::GRAPH_FAILED;
    }
    if (CheckShape(context, StateRefInput, {blocks, heads, ValueDim, KeyDim}) != ge::GRAPH_SUCCESS ||
        CheckShape(context, ConvRefInput, {blocks, channels, history}) != ge::GRAPH_SUCCESS ||
        CheckShape(context, KeyInput, {key.GetDim(0), keyHeads, slots, KeyDim}) != ge::GRAPH_SUCCESS ||
        CheckShape(context, DecayInput, {key.GetDim(0), keyHeads, slots, KeyDim}) != ge::GRAPH_SUCCESS ||
        CheckShape(context, CorrectionRefInput, {key.GetDim(0), heads, slots, ValueDim}) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetPlatformInfo() == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "platform", "Platform information is required.");
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto arch = platform.GetCurNpuArch();
    if (arch != NpuArch::DAV_2201 && arch != NpuArch::DAV_3510 && arch != NpuArch::DAV_9201) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "platform", "RecoverSSM supports only DAV_2201, DAV_3510 and DAV_9201.");
        return ge::GRAPH_FAILED;
    }
    const bool a5 = arch == NpuArch::DAV_3510 || arch == NpuArch::DAV_9201;
    const uint64_t workCount = layers * requests;
    const uint64_t groups = std::min<uint64_t>(a5 ? platform.GetCoreNumAiv() : platform.GetCoreNumAiv() / 2, workCount);
    if (groups == 0) {
        const std::string reason = "Expected at least " + std::to_string(a5 ? 1 : 2) + " AIVs, got " +
            std::to_string(platform.GetCoreNumAiv());
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "platform", reason.c_str());
        return ge::GRAPH_FAILED;
    }
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const bool bf16 = context->GetDynamicInputDesc(StateRefInput, 0)->GetDataType() == ge::DT_BF16;
    const uint32_t requiredUb = CommitUbBytes(a5, bf16, slots) + UbGuard;
    if (ubBytes < requiredUb) {
        const std::string reason = "Expected at least " + std::to_string(requiredUb) + " UB bytes, got " + std::to_string(ubBytes);
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "platform", reason.c_str());
        return ge::GRAPH_FAILED;
    }
    const uint32_t mode = bf16 ? StateBf16Mask : 0U;
    CommitTiling tiling{};
    uint64_t *pitch[] = {tiling.stride.state, tiling.stride.correction, tiling.stride.conv,
                         tiling.stride.key, tiling.stride.decay};
    for (size_t group = 0; group < StateIndicesInput; ++group) {
        if (ReadStrides(context, group, pitch[group], 0) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        const size_t rank = context->GetDynamicInputShape(group, 0)->GetOriginShape().GetDimNum();
        for (size_t layer = 1; layer < layers; ++layer) {
            uint64_t layerPitch[PageRank] = {0, 0, 0, 0};
            if (ReadStrides(context, group, layerPitch, layer) != ge::GRAPH_SUCCESS) {
                return ge::GRAPH_FAILED;
            }
            for (size_t axis = 0; axis < rank; ++axis) {
                if (layerPitch[axis] != pitch[group][axis]) {
                    const std::string reason = "Layer " + std::to_string(layer) +
                        " must have the same strides as layer 0.";
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), Names[group], reason.c_str());
                    return ge::GRAPH_FAILED;
                }
            }
        }
    }
    tiling.layers = layers;
    tiling.blocks = blocks;
    tiling.heads = heads;
    tiling.requests = requests;
    tiling.workCount = workCount;
    tiling.groups = groups;
    tiling.channels = channels;
    tiling.history = history;
    tiling.cacheTokens = slots;
    tiling.rowsPerAiv = a5 ? A5Rows : A2A3Rows;
    tiling.tokensPerSlot = a5 ? A5TokenTile : A2A3TokenTile;
    tiling.valueHeadsPerKeyHead = heads / keyHeads;
    tiling.alignMode = *align;
    tiling.nullBlockId = *sentinel;
    if (a5) {
        ConfigureA5StateIo(tiling, bf16);
    }
    for (size_t i = 0; i < PlanVectors; ++i) {
        if (CheckShape(context, StateIndicesInput + i, {requests}) != ge::GRAPH_SUCCESS ||
            ReadStrides(context, StateIndicesInput + i, &tiling.requestPitch[i]) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < sizeof(tiling) || workspace == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "tiling", "Tiling output storage is unavailable.");
        return ge::GRAPH_FAILED;
    }
    std::memcpy(raw->GetData(), &tiling, sizeof(tiling));
    raw->SetDataSize(sizeof(tiling));
    const uint32_t launchedAivs = static_cast<uint32_t>(a5 ? groups : groups * 2);
    // 空缓存没有可重放的 token，生成的执行器无需系统工作区。
    const uint64_t systemBytes = slots == 0 ? 0 : platform.GetLibApiWorkSpaceSize();
    if (systemBytes > WorkspaceLimit) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "workspace", "Runtime workspace exceeds the budget.");
        return ge::GRAPH_FAILED;
    }
    workspace[0] = systemBytes;
    context->SetBlockDim(launchedAivs);
    context->SetTilingKey(GET_TPL_TILING_KEY(mode));
    return ge::GRAPH_SUCCESS;
}
} // 命名空间

// 提供 GE 要求的 tiling 注册回调，本算子无需解析编译期参数。
static ge::graphStatus ParseCommit(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(KdaRecoverssmCommitCompactFused)
    .Tiling(TileCommit)
    .TilingParse<KdaRecoverssm::CommitCompileInfo>(ParseCommit);
} // 命名空间 optiling
