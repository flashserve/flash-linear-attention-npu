// 校验 GE 描述符、计算 UB 用量，并将分核参数写入 tiling 数据。

#include "kda_recoverssm_commit_compact_fused_common.h"
#include <algorithm>
#include <array>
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
        std::string expectedText = "[";
        bool first = true;
        for (int64_t dim : expected) {
            if (!first) {
                expectedText += ",";
            }
            first = false;
            expectedText += std::to_string(dim);
        }
        expectedText += "]";
        OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(), Names[input], ActualShape(shape), expectedText);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t ElementBytes(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_INT32 ? 4ULL : 2ULL;
}

// 读取并校验单层张量的步长：允许非尾轴任意非负步长，要求尾轴 stride == 1（conv 额外允许通道轴 stride == 1 以支持 PWC 视图）
// 且字节寻址不溢出 UINT64_MAX。GE 省略步长时按标准行优先连续步长补齐。
ge::graphStatus ReadLayerStrides(gert::TilingContext *context, size_t input, size_t layer,
                                 const std::string &paramName, uint64_t elemBytes, std::array<uint64_t, 4> &outStrides,
                                 bool allowChannelContiguous = false)
{
    outStrides = {0, 0, 0, 0};
    const auto &shape = context->GetDynamicInputShape(input, layer)->GetOriginShape();
    const auto rank = shape.GetDimNum();
    const auto *strides = context->GetDynamicInputStride(input, layer);
    const bool dense = strides == nullptr || strides->GetDimNum() == 0;
    if (!dense && strides->GetDimNum() != rank) {
        OP_LOGE_FOR_INVALID_STRIDE(
            context->GetNodeName(), paramName,
            "rank " + std::to_string(strides->GetDimNum()), "rank " + std::to_string(rank));
        return ge::GRAPH_FAILED;
    }
    bool empty = false;
    for (size_t i = 0; i < rank; ++i) {
        if (shape.GetDim(i) == 0) {
            empty = true;
            break;
        }
    }
    if (dense) {
        uint64_t next = 1;
        for (size_t n = rank; n > 0; --n) {
            const size_t i = n - 1;
            const uint64_t size = std::max<int64_t>(1, shape.GetDim(i));
            outStrides[i] = next;
            if (next > std::numeric_limits<uint64_t>::max() / size) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), paramName, ActualShape(shape),
                    "dense stride overflows UINT64_MAX on axis " + std::to_string(i));
                return ge::GRAPH_FAILED;
            }
            next *= size;
        }
    } else {
        for (size_t i = 0; i < rank; ++i) {
            const int64_t actual = strides->GetStride(i);
            if (actual < 0) {
                OP_LOGE_FOR_INVALID_STRIDE(
                    context->GetNodeName(), paramName,
                    "axis " + std::to_string(i) + "=" + std::to_string(actual),
                    "non-negative stride");
                return ge::GRAPH_FAILED;
            }
            outStrides[i] = static_cast<uint64_t>(actual);
        }
        if (allowChannelContiguous && rank == 3) {
            if (outStrides[2] != 1ULL && outStrides[1] != 1ULL) {
                OP_LOGE_FOR_INVALID_STRIDE(
                    context->GetNodeName(), paramName,
                    "axis 1=" + std::to_string(outStrides[1]) + ", axis 2=" + std::to_string(outStrides[2]),
                    "axis 2=1 (PCW) or axis 1=1 (PWC)");
                return ge::GRAPH_FAILED;
            }
        } else if (rank > 0 && outStrides[rank - 1] != 1ULL) {
            OP_LOGE_FOR_INVALID_STRIDE(
                context->GetNodeName(), paramName,
                "tail axis " + std::to_string(rank - 1) + "=" + std::to_string(outStrides[rank - 1]),
                "tail stride 1");
            return ge::GRAPH_FAILED;
        }
    }
    if (!empty) {
        const uint64_t maxElems = std::numeric_limits<uint64_t>::max() / elemBytes;
        uint64_t maxOffset = 0;
        for (size_t i = 0; i < rank; ++i) {
            const uint64_t span = static_cast<uint64_t>(shape.GetDim(i) - 1);
            if (span > 0 && outStrides[i] > (maxElems - maxOffset) / span) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), paramName, ActualShape(shape),
                    "strided byte offset overflows UINT64_MAX on axis " + std::to_string(i));
                return ge::GRAPH_FAILED;
            }
            maxOffset += span * outStrides[i];
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 校验张量存储格式不为私有分形格式 FORMAT_FRACTAL_NZ（与 recurrent_kda_tiling.cpp 保持一致）。
ge::graphStatus CheckFormat(gert::TilingContext *context, const gert::CompileTimeTensorDesc *desc,
                            const std::string &paramName)
{
    if (desc->GetStorageFormat() == ge::FORMAT_FRACTAL_NZ) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
            context->GetNodeName(), paramName, "FORMAT_FRACTAL_NZ", "expected a plain format");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 统一校验单个动态 TensorList 的层数、各层格式/dtype/shape 与逐轴 stride 一致性（尾轴必须为 1）。
ge::graphStatus CheckTensorList(gert::TilingContext *context, size_t group, uint64_t &layers, size_t expectedRank,
                                std::array<uint64_t, 4> &outStrides)
{
    const auto *info = context->GetIrInputInstanceInfo(group);
    if (!info) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), Names[group]);
        return ge::GRAPH_FAILED;
    }
    const auto count = info->GetInstanceNum();
    if (group == StateRefInput) {
        layers = count;
        if (layers == 0 || layers > UINT32_MAX) {
            OP_LOGE_FOR_INVALID_LISTSIZE(
                context->GetNodeName(), Names[group], std::to_string(layers),
                "[1, " + std::to_string(UINT32_MAX) + "]");
            return ge::GRAPH_FAILED;
        }
    } else if (count != layers) {
        OP_LOGE_FOR_INVALID_LISTSIZE(
            context->GetNodeName(), Names[group], std::to_string(count), std::to_string(layers));
        return ge::GRAPH_FAILED;
    }
    const auto *firstShape = context->GetDynamicInputShape(group, 0);
    const auto *firstDesc = context->GetDynamicInputDesc(group, 0);
    if (!firstShape || !firstDesc) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), Names[group]);
        return ge::GRAPH_FAILED;
    }
    if (CheckFormat(context, firstDesc, Names[group]) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto firstType = firstDesc->GetDataType();
    const auto &rule = PageTypes[group];
    if (std::find(rule.types.begin(), rule.types.end(), firstType) == rule.types.end()) {
        OP_LOGE_FOR_INVALID_DTYPE(
            context->GetNodeName(), Names[group], "GE dtype " + std::to_string(static_cast<int>(firstType)),
            rule.description);
        return ge::GRAPH_FAILED;
    }
    const auto &shape0 = firstShape->GetOriginShape();
    if (shape0.GetDimNum() != expectedRank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(
            context->GetNodeName(), Names[group], std::to_string(shape0.GetDimNum()), std::to_string(expectedRank));
        return ge::GRAPH_FAILED;
    }
    const uint64_t elemBytes = ElementBytes(firstType);
    const bool allowChannelContiguous = group == ConvRefInput;
    if (ReadLayerStrides(context, group, 0, Names[group], elemBytes, outStrides, allowChannelContiguous) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    for (size_t layer = 1; layer < layers; ++layer) {
        const auto *layerShape = context->GetDynamicInputShape(group, layer);
        const auto *desc = context->GetDynamicInputDesc(group, layer);
        const std::string layerParam = std::string(Names[group]) + "[" + std::to_string(layer) + "]";
        if (!layerShape || !desc) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), layerParam);
            return ge::GRAPH_FAILED;
        }
        if (CheckFormat(context, desc, layerParam) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (desc->GetDataType() != firstType) {
            OP_LOGE_FOR_INVALID_DTYPE(
                context->GetNodeName(), layerParam,
                "GE dtype " + std::to_string(static_cast<int>(desc->GetDataType())),
                "GE dtype " + std::to_string(static_cast<int>(firstType)) + " (same as layer 0)");
            return ge::GRAPH_FAILED;
        }
        const auto &curShape = layerShape->GetOriginShape();
        bool sameShape = curShape.GetDimNum() == expectedRank;
        for (size_t axis = 0; sameShape && axis < expectedRank; ++axis) {
            sameShape = curShape.GetDim(axis) == shape0.GetDim(axis);
        }
        if (!sameShape) {
            OP_LOGE_FOR_INVALID_SHAPE(
                context->GetNodeName(), layerParam, ActualShape(curShape),
                ActualShape(shape0) + " (same as layer 0)");
            return ge::GRAPH_FAILED;
        }
        std::array<uint64_t, 4> curStrides{};
        if (ReadLayerStrides(context, group, layer, layerParam, elemBytes, curStrides, allowChannelContiguous) !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        for (size_t axis = 0; axis < expectedRank; ++axis) {
            if (curStrides[axis] != outStrides[axis]) {
                OP_LOGE_FOR_INVALID_STRIDE(
                    context->GetNodeName(), layerParam,
                    "axis " + std::to_string(axis) + "=" + std::to_string(curStrides[axis]),
                    "axis " + std::to_string(axis) + "=" + std::to_string(outStrides[axis]) + " (same as layer 0)");
                return ge::GRAPH_FAILED;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 统一校验单个一维请求向量的描述符、格式、dtype、秩、长度与尾轴 stride == 1。
ge::graphStatus CheckRequestVector(gert::TilingContext *context, size_t input, int64_t expectedRequests)
{
    const auto *shape = context->GetDynamicInputShape(input, 0);
    const auto *desc = context->GetDynamicInputDesc(input, 0);
    if (!shape || !desc) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), Names[input]);
        return ge::GRAPH_FAILED;
    }
    if (CheckFormat(context, desc, Names[input]) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto type = desc->GetDataType();
    if (std::find(RequestType.types.begin(), RequestType.types.end(), type) == RequestType.types.end()) {
        OP_LOGE_FOR_INVALID_DTYPE(
            context->GetNodeName(), Names[input], "GE dtype " + std::to_string(static_cast<int>(type)),
            RequestType.description);
        return ge::GRAPH_FAILED;
    }
    const auto &origin = shape->GetOriginShape();
    if (origin.GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), Names[input], std::to_string(origin.GetDimNum()), "1");
        return ge::GRAPH_FAILED;
    }
    if (expectedRequests > 0 && CheckShape(context, input, {expectedRequests}) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    std::array<uint64_t, 4> vecStrides{};
    return ReadLayerStrides(context, input, 0, Names[input], sizeof(int32_t), vecStrides);
}

// 按架构确定状态矩阵的行划分，并按 State 数据类型选择 kernel 特化。
// 写出 tiling 数据和系统 workspace 大小。
ge::graphStatus TileCommit(gert::TilingContext *context)
{
    const auto *attrs = context->GetAttrs();
    const auto *align = attrs ? attrs->GetAttrPointer<bool>(0) : nullptr;
    const auto *sentinel = attrs ? attrs->GetAttrPointer<int64_t>(1) : nullptr;
    if (!align) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "align_mode");
        return ge::GRAPH_FAILED;
    }
    if (!sentinel) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "null_block_id");
        return ge::GRAPH_FAILED;
    }
    constexpr size_t PageRanks[StateIndicesInput] = {4, 4, 3, 4, 4};
    std::array<std::array<uint64_t, 4>, StateIndicesInput> pageStrides{};
    uint64_t layers = 0;
    for (size_t group = 0; group < StateIndicesInput; ++group) {
        if (CheckTensorList(context, group, layers, PageRanks[group], pageStrides[group]) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    if (CheckRequestVector(context, StateIndicesInput, 0) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto &state = context->GetDynamicInputShape(StateRefInput, 0)->GetOriginShape();
    const auto &conv = context->GetDynamicInputShape(ConvRefInput, 0)->GetOriginShape();
    const auto &key = context->GetDynamicInputShape(KeyInput, 0)->GetOriginShape();
    const auto &batch = context->GetDynamicInputShape(StateIndicesInput, 0)->GetOriginShape();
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
        const std::string actual = "state=" + ActualShape(state) + ", conv=" + ActualShape(conv) +
            ", normalized_key=" + ActualShape(key) + ", state_indices=" + ActualShape(batch) +
            ", D=" + std::to_string(layers);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "state,conv,normalized_key,state_indices,D", actual,
            "Expected positive P,HK,HV with HK dividing HV, 1<=C,W<=INT32_MAX, 0<=S<=W, R>=B>0 and D*B within UINT64_MAX");
        return ge::GRAPH_FAILED;
    }
    if (CheckShape(context, StateRefInput, {blocks, heads, ValueDim, KeyDim}) != ge::GRAPH_SUCCESS ||
        CheckShape(context, ConvRefInput, {blocks, channels, history}) != ge::GRAPH_SUCCESS ||
        CheckShape(context, KeyInput, {key.GetDim(0), keyHeads, slots, KeyDim}) != ge::GRAPH_SUCCESS ||
        CheckShape(context, DecayInput, {key.GetDim(0), keyHeads, slots, KeyDim}) != ge::GRAPH_SUCCESS ||
        CheckShape(context, CorrectionRefInput, {key.GetDim(0), heads, slots, ValueDim}) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 1; i < PlanVectors; ++i) {
        if (CheckRequestVector(context, StateIndicesInput + i, requests) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetPlatformInfo() == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "platform_info");
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto arch = platform.GetCurNpuArch();
    if (arch != NpuArch::DAV_2201 && arch != NpuArch::DAV_3510) {
        OP_LOGE_FOR_INVALID_VALUE(
            context->GetNodeName(), "npu_arch", std::to_string(static_cast<int>(arch)), "DAV_2201 or DAV_3510");
        return ge::GRAPH_FAILED;
    }
    const bool a5 = arch == NpuArch::DAV_3510;
    const uint64_t workCount = layers * requests;
    const uint64_t maxGroups = platform.GetCoreNumAiv() / 2;
    const uint64_t groups = std::min<uint64_t>(maxGroups, workCount);
    if (groups == 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            context->GetNodeName(), "aiv_core_num", std::to_string(platform.GetCoreNumAiv()), ">= 2");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const bool bf16 = context->GetDynamicInputDesc(StateRefInput, 0)->GetDataType() == ge::DT_BF16;
    const uint32_t requiredUb = CommitUbBytes(a5, bf16, slots) + UbGuard;
    if (ubBytes < requiredUb) {
        const char *platformName = a5 ? "DAV_3510" : "DAV_2201";
        OP_LOGE_FOR_INVALID_VALUE(
            context->GetNodeName(), "ub_size",
            std::string(platformName) + " " + std::to_string(ubBytes) + " bytes",
            std::string(">= ") + std::to_string(requiredUb) + " bytes on " + platformName);
        return ge::GRAPH_FAILED;
    }
    const uint32_t mode = bf16 ? StateBf16Mask : 0U;
    CommitTiling tiling{};
    tiling.layers = layers;
    tiling.blocks = blocks;
    tiling.heads = heads;
    tiling.requests = requests;
    tiling.workCount = workCount;
    tiling.groups = groups;
    tiling.channels = channels;
    tiling.history = history;
    tiling.cacheTokens = slots;
    tiling.rowsPerAiv = RowsPerAiv;
    tiling.tokensPerSlot = TokenTile;
    tiling.valueHeadsPerKeyHead = heads / keyHeads;
    tiling.alignMode = *align;
    tiling.nullBlockId = *sentinel;
    tiling.stateBlockStride = pageStrides[StateRefInput][0];
    tiling.stateHeadStride = pageStrides[StateRefInput][1];
    tiling.stateRowStride = pageStrides[StateRefInput][2];
    tiling.convBlockStride = pageStrides[ConvRefInput][0];
    tiling.convChannelStride = pageStrides[ConvRefInput][1];
    tiling.convTokenStride = pageStrides[ConvRefInput][2];
    tiling.corrRecordStride = pageStrides[CorrectionRefInput][0];
    tiling.corrHeadStride = pageStrides[CorrectionRefInput][1];
    tiling.corrTokenStride = pageStrides[CorrectionRefInput][2];
    tiling.keyRecordStride = pageStrides[KeyInput][0];
    tiling.keyHeadStride = pageStrides[KeyInput][1];
    tiling.keyTokenStride = pageStrides[KeyInput][2];
    tiling.decayRecordStride = pageStrides[DecayInput][0];
    tiling.decayHeadStride = pageStrides[DecayInput][1];
    tiling.decayTokenStride = pageStrides[DecayInput][2];
    uint64_t l2Bytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2Bytes);
    if (a5) {
        ConfigureA5StateIo(tiling, bf16, l2Bytes);
    } else {
        tiling.canBypassStateL2 = ShouldBypassStateL2(tiling, bf16, l2Bytes) ? 1U : 0U;
    }
    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "raw_tiling_data");
        return ge::GRAPH_FAILED;
    }
    if (raw->GetCapacity() < sizeof(tiling)) {
        OP_LOGE_FOR_INVALID_VALUE(
            context->GetNodeName(), "raw_tiling_capacity", std::to_string(raw->GetCapacity()),
            ">= " + std::to_string(sizeof(tiling)));
        return ge::GRAPH_FAILED;
    }
    if (workspace == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "workspace");
        return ge::GRAPH_FAILED;
    }
    std::memcpy(raw->GetData(), &tiling, sizeof(tiling));
    raw->SetDataSize(sizeof(tiling));
    const uint32_t launchedAivs = static_cast<uint32_t>(groups * 2);
    // 空缓存没有可重放的 token，生成的执行器无需系统工作区。
    const uint64_t systemBytes = slots == 0 ? 0 : platform.GetLibApiWorkSpaceSize();
    if (systemBytes > WorkspaceLimit) {
        OP_LOGE_FOR_INVALID_VALUE(
            context->GetNodeName(), "workspace", std::to_string(systemBytes),
            "<= " + std::to_string(WorkspaceLimit));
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
