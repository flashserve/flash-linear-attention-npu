// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <string>
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/flash_kda_cp_fwd_tiling.h"
#include "../../op_kernel/flash_kda_cp_fwd_tiling_key.h"
#include "../../../../common/kcp_shmem/forward_window.h"

namespace optiling {
namespace {
bool Matches(const gert::StorageShape* shape, std::initializer_list<int64_t> expected, bool origin = false)
{
    if (!shape) {
        return false;
    }
    const auto& dims = origin ? shape->GetOriginShape() : shape->GetStorageShape();
    if (dims.GetDimNum() != expected.size()) {
        return false;
    }
    size_t index = 0;
    for (int64_t dim : expected) {
        if (dims.GetDim(index++) != dim) {
            return false;
        }
    }
    return true;
}

bool GatherStrides(const gert::TilingContext* context, size_t index, size_t headAxis, size_t tokenAxis,
                   uint64_t* canonical)
{
    const auto& shape = context->GetInputShape(index)->GetOriginShape();
    const auto* strides = context->GetInputStride(index);
    const auto dims = shape.GetDimNum();
    const bool explicitStrides = strides != nullptr && strides->GetDimNum() != 0;
    if (explicitStrides && strides->GetDimNum() != dims) {
        return false;
    }
    struct Axis { uint64_t stride; uint64_t dim; };
    Axis axes[4];
    uint64_t dense = 1;
    for (size_t axis = dims; axis > 0; --axis) {
        const auto i = axis - 1;
        const auto stride = explicitStrides ? strides->GetStride(i) : static_cast<int64_t>(dense);
        const auto dim = shape.GetDim(i);
        if (stride <= 0 || dim <= 0 || dense > uint64_t{std::numeric_limits<int64_t>::max()} / dim) {
            return false;
        }
        axes[i] = {static_cast<uint64_t>(stride), static_cast<uint64_t>(dim)};
        dense *= static_cast<uint64_t>(dim);
    }
    canonical[0] = axes[headAxis].stride;
    canonical[1] = axes[tokenAxis].stride;
    canonical[2] = index == 5 ? 1 : axes[dims - 1].stride;
    std::sort(axes, axes + dims, [](const Axis& a, const Axis& b) { return a.stride < b.stride; });
    uint64_t span = 1;
    constexpr uint64_t maximum = std::numeric_limits<int64_t>::max() / sizeof(float);
    for (size_t i = 0; i < dims; ++i) {
        const auto& axis = axes[i];
        if ((axis.dim > 1 && axis.stride < span) || (axis.dim - 1) > (maximum - span) / axis.stride) {
            return false;
        }
        span += (axis.dim - 1) * axis.stride;
    }
    return true;
}

ge::graphStatus TileFlashKdaCpFwd(gert::TilingContext* context)
{
    using namespace KcpShmem;
    auto invalid = [context](const char* field, const std::string& reason) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), field, reason);
        return ge::GRAPH_FAILED;
    };
    const auto* q = context->GetInputShape(1);
    const auto* gate = context->GetInputDesc(4);
    const auto* beta = context->GetInputDesc(5);
    const auto* bounds = context->GetInputShape(8);
    const auto* comm = context->GetInputShape(0);
    const auto* attrs = context->GetAttrs();
    auto* td = context->GetTilingData<FlashKdaCpFwdTiling>();
    if (!q || !gate || !beta || !bounds || !comm || !attrs || !td ||
        bounds->GetStorageShape().GetDimNum() != 1 || comm->GetOriginShape().GetDimNum() != 1) {
        return invalid("input descriptors", "missing required descriptor or invalid boundary rank; expected rank-1 commContext and localCuSeqlens");
    }

    const auto* saveFinal = attrs->GetAttrPointer<bool>(0);
    const auto* epoch = attrs->GetAttrPointer<int64_t>(1);
    const auto* scale = attrs->GetAttrPointer<float>(2);
    const auto* lowerBound = attrs->GetAttrPointer<float>(3);
    const auto* layout = attrs->GetAttrPointer<int64_t>(4);
    const auto* pre = attrs->GetAttrPointer<int64_t>(5);
    const auto* post = attrs->GetAttrPointer<int64_t>(6);
    const auto* exchange = attrs->GetAttrPointer<int64_t>(7);
    const auto* saveTraining = attrs->GetAttrPointer<bool>(8);
    const auto* disableRecompute = attrs->GetAttrPointer<bool>(9);
    const auto* savedChunks = attrs->GetAttrPointer<int64_t>(10);
    const auto* stateVFirst = attrs->GetAttrPointer<bool>(11);
    const auto* safeGate = attrs->GetAttrPointer<bool>(12);
    const auto* useGate = attrs->GetAttrPointer<bool>(13);
    const auto* useQkL2Norm = attrs->GetAttrPointer<bool>(14);
    const auto* useBetaSigmoid = attrs->GetAttrPointer<bool>(15);
    const int64_t world = comm->GetOriginShape().GetDim(0) - kForwardWindowHeader;
    // Private contiguous CP4 encoding between the named and inner APIs.
    const bool packedRelay = pre && ((world == 6 && *pre >= 4 * world && *pre < 6 * world) ||
                                     (world == 4 && layout && *layout == 2 && ((*pre >= 5 * world && *pre < 6 * world) ||
                                      (*pre >= 9 * world && *pre < 10 * world)))) && exchange &&
                             (*exchange == kExchangeScan || *exchange == kExchangeNone);
    const uint32_t wholeWorld = packedRelay ? static_cast<uint32_t>(*pre / world) : pre && post && (world == 4 || (world == 8 && *pre >= 2 * world)) && *pre >= world && *pre < 4 * world &&
                                *pre % world + *post == world - 1 ? static_cast<uint32_t>(*pre / world) : 0;
    const int64_t preCount = pre ? *pre - (wholeWorld * world) : -1;
    if (world < 2 || world > std::numeric_limits<int32_t>::max() ||
        !saveFinal || !epoch || *epoch < 1 || *epoch > kMaxHostEpoch ||
        !scale || !std::isfinite(*scale) || !lowerBound || !safeGate || !useGate || !useQkL2Norm || !useBetaSigmoid ||
        !((*lowerBound >= -5.0f && *lowerBound < 0.0f) || (*lowerBound == 0.0f && (!*useGate || !*safeGate))) ||
        !layout || *layout < 0 || *layout > 3 || !pre || !post || !exchange ||
        !saveTraining || !disableRecompute || !savedChunks || !stateVFirst ||
        preCount < 0 || preCount >= world || *post < 0 || *post >= world ||
        *exchange < kExchangeNone || *exchange > kExchangeGatherPruned ||
        (*exchange == kExchangeNone && (preCount != 0 || *post != 0))) {
        return invalid("CP tiling attributes", "ranks=" + std::to_string(world) +
            "; expected valid rank counts, a positive epoch, valid layout/scale/lower bound and exchange attributes");
    }
    const bool packed = *layout >= 2;
    const bool tokenMajor = *layout == 1 || *layout == 2;
    const size_t headAxis = (packed ? 0 : 1) + (tokenMajor ? 1 : 0);
    const size_t tokenAxis = (packed ? 0 : 1) + (tokenMajor ? 0 : 1);
    const auto& qShape = q->GetOriginShape();
    if (qShape.GetDimNum() != (packed ? 3 : 4)) {
        return invalid("q rank", "received " + std::to_string(qShape.GetDimNum()) +
            "; expected " + std::to_string(packed ? 3 : 4) + " for this layout");
    }
    const int64_t heads = qShape.GetDim(headAxis);
    const int64_t tokens = qShape.GetDim(tokenAxis);
    const int64_t segments = bounds->GetStorageShape().GetDim(0) - 1;
    if (heads < 1 || heads > 128 || segments < 1 || segments > tokens ||
        tokens > std::numeric_limits<int32_t>::max() ||
        segments > std::numeric_limits<uint32_t>::max() / heads) {
        return invalid("local geometry", "heads=" + std::to_string(heads) + ", tokens=" +
            std::to_string(tokens) + ", segments=" + std::to_string(segments) +
            "; expected 1..128 heads, 1..tokens segments and INT32 token count");
    }
    const int64_t first = tokenMajor ? tokens : heads;
    const int64_t second = tokenMajor ? heads : tokens;
    for (size_t input = 1; input <= 4; ++input) {
        const auto* shape = context->GetInputShape(input);
        if (!(packed ? Matches(shape, {first, second, 128}, true) :
                        Matches(shape, {1, first, second, 128}, true))) {
            return invalid("q/k/v/gate shape", "input index=" + std::to_string(input) +
                "; expected matching layout with " + std::to_string(heads) +
                " heads, " + std::to_string(tokens) + " tokens and width 128");
        }
    }

    const auto* alpha = context->GetOptionalInputShape(6);
    const auto* bias = context->GetOptionalInputShape(7);
    const auto* betaShape = context->GetInputShape(5);
    const auto* outShape = context->GetOutputShape(0);
    if (!(packed ? Matches(betaShape, {first, second}, true) : Matches(betaShape, {1, first, second}, true)) ||
        (alpha && !Matches(alpha, {heads})) || (*useGate && *lowerBound == 0.0f && !alpha) ||
        (bias && !Matches(bias, {heads, 128})) ||
        !(packed ? Matches(outShape, {tokens, heads, 128}) : Matches(outShape, {1, tokens, heads, 128})) ||
        (*saveFinal && !Matches(context->GetOutputShape(1), {segments, heads, 128, 128}))) {
        return invalid("beta/A_log/bias/output shapes", "heads=" + std::to_string(heads) +
            ", tokens=" + std::to_string(tokens) + ", segments=" + std::to_string(segments) +
            "; expected matching local inputs, token-major output and per-segment FP32 final state");
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto arch = platform.GetCurNpuArch();
    const bool arch22 = arch == NpuArch::DAV_2201;
    if (*saveTraining) {
        if (arch22 ||
            !Matches(context->GetOutputShape(2), {1, heads, 128, 128}) ||
            !Matches(context->GetOutputShape(3), {1, heads, tokens, 32}) ||
            !Matches(context->GetOutputShape(4), {1, heads, tokens, 32}) ||
            (*useQkL2Norm && (!Matches(context->GetOutputShape(11), {1, heads, tokens, 128}) ||
                             !Matches(context->GetOutputShape(12), {1, heads, tokens, 128}) ||
                             !Matches(context->GetOutputShape(13), {1, heads, tokens}) ||
                             !Matches(context->GetOutputShape(14), {1, heads, tokens}))) ||
            (*useBetaSigmoid && !Matches(context->GetOutputShape(15), {1, heads, tokens}))) {
            return invalid("base caches", "arch=" + std::to_string(static_cast<int>(arch)) +
                "; expected DAV_3510 and base cache shapes matching the local head and token counts");
        }
    }
    if (*savedChunks != 0) {
        if (*savedChunks < (tokens + 31) / 32 ||
            *savedChunks > (tokens + 31 * segments) / 32 || *savedChunks > tokens ||
            !Matches(context->GetOutputShape(10), {*savedChunks, heads, 128, 128})) {
            return invalid("h/savedChunks", "savedChunks=" + std::to_string(*savedChunks) +
                "; expected the valid local chunk count and h shape [chunks, heads, 128, 128]");
        }
    }
    if (*disableRecompute) {
        if (!*saveTraining || *savedChunks == 0) {
            return invalid("h/savedChunks", "full cache policy requires the local chunk-state output");
        }
        for (size_t output = 5; output <= 9; ++output) {
            if (!Matches(context->GetOutputShape(output), {1, heads, tokens, 128})) {
                return invalid("full cache shape", "output index=" + std::to_string(output) +
                    "; expected [1, heads, tokens, 128] for the full cache policy");
            }
        }

    }
    const bool localDirect = *exchange == kExchangeDirect && *pre == 0 && *post == 0;
    const uint32_t control = *exchange != kExchangeNone && !localDirect;
    const uint32_t cores = platform.GetCoreNumAic();
    auto* workspace = context->GetWorkspaceSizes(1);
    if ((arch != NpuArch::DAV_2201 && arch != NpuArch::DAV_3510) || cores <= control || !workspace ||
        context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        return invalid("platform or workspace", "arch=" + std::to_string(static_cast<int>(arch)) +
            ", AIC count=" + std::to_string(cores) +
            "; expected DAV_2201 or DAV_3510, sufficient cores and a writable workspace request");
    }
    const bool relativeScores = !*safeGate || !*useGate || !*useQkL2Norm || !*useBetaSigmoid;
    // On A5 the control group can compute before and after the exchange.
    // Keep the arch22 Matmul service build on its dedicated-control schedule.
    const auto workerLimit = arch22 ? 16U : kForwardA5ComputeGroups;
    const auto workers = std::min({workerLimit, static_cast<uint32_t>(heads), cores - (arch22 ? control : 0U)});
    const auto blocks = std::min(cores, workers + control);
    const auto controlWorker = blocks - control;
    const uint32_t gateFlags = (gate->GetDataType() == ge::DT_FLOAT ? 1U : 0U) |
                               (beta->GetDataType() == ge::DT_FLOAT ? 2U : 0U);
    *td = {static_cast<uint32_t>(tokens), static_cast<uint32_t>(world), static_cast<uint32_t>(segments),
           static_cast<uint32_t>(heads), workers, controlWorker, static_cast<uint32_t>(*epoch), gateFlags, bias != nullptr,
           *saveFinal, 0, static_cast<uint32_t>(preCount), static_cast<uint32_t>(*post),
           static_cast<uint32_t>(*exchange), *scale, *lowerBound, *saveTraining, *disableRecompute,
           static_cast<uint32_t>(*savedChunks), *stateVFirst, relativeScores, *useGate,
           *useQkL2Norm, *useBetaSigmoid, alpha != nullptr, wholeWorld, {}, 0};
    for (size_t input = 1; input <= 5; ++input) {
        auto* strides = td->inputStrides[input - 1];
        if (!GatherStrides(context, input, headAxis, tokenAxis, strides)) {
            return invalid("input strides", "input index=" + std::to_string(input) +
                "; expected positive, non-overlapping and representable strides");
        }
        const uint64_t width = input == 5 ? 1 : 128;
        td->useInputStrides |= strides[0] != uint64_t{td->tokens} * width || strides[1] != width || strides[2] != 1;
    }
    const bool usesRecurrenceWorkspace = arch22 || relativeScores;
    // The generated A5 MIX entry advances the workspace pointer by 16 MiB.
    // GetLibApiWorkSpaceSize describes the Matmul service and can return zero
    // for this architecture even when the generated entry offsets the pointer.
    constexpr uint32_t a5MixWorkspaceReserve = 16U * 1024U * 1024U;
    td->systemWorkspace = arch22 ? platform.GetLibApiWorkSpaceSize() :
        (relativeScores ? a5MixWorkspaceReserve : 0U);
    workspace[0] = td->systemWorkspace + (usesRecurrenceWorkspace ? workers * kChunkRecurrenceWorkerBytes : 0);
    context->SetBlockDim(blocks);
    context->SetTilingKey(KcpShmem::EncodeForwardTilingKey(!arch22 && !relativeScores && !td->useInputStrides));
    context->GetRawTilingData()->SetDataSize(sizeof(*td));
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_OPTILING(FlashKdaCpFwd).Tiling(TileFlashKdaCpFwd);
} // namespace optiling
