// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/kcp_shmem_reverse_state_tiling.h"
#include "../../../chunk_kda_cp_fwd/shmem/kcp_shmem_context.h"

namespace optiling {
namespace {
bool Matches(const gert::StorageShape* shape, std::initializer_list<int64_t> dimensions)
{
    if (!shape || shape->GetStorageShape().GetDimNum() != dimensions.size()) {
        return false;
    }
    size_t i = 0;
    for (auto size : dimensions) {
        if (shape->GetStorageShape().GetDim(i++) != size) {
            return false;
        }
    }
    return true;
}

bool MatchesOptional(const gert::StorageShape* shape, std::initializer_list<int64_t> dimensions)
{
    return !shape || shape->GetStorageShape().GetDimNum() == 0 || Matches(shape, dimensions);
}

ge::graphStatus Tile(gert::TilingContext* context)
{
    const auto* comm = context->GetInputShape(0);
    const auto* h0 = context->GetOptionalInputShape(21);
    const auto* qg = h0 ? context->GetOptionalInputShape(13) : context->GetOptionalInputShape(2);
    const auto* cuts = context->GetInputShape(9);
    const auto* attrs = context->GetAttrs();
    auto* data = context->GetTilingData<KcpShmemReverseStateTiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!comm || !qg || !cuts || !attrs || !data || !workspace ||
        comm->GetStorageShape().GetDimNum() != 1 || qg->GetStorageShape().GetDimNum() != 4 ||
        cuts->GetStorageShape().GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const auto ranks = comm->GetStorageShape().GetDim(0) - KcpShmem::kForwardWindowHeader -
                       KcpShmem::kReverseContextExtra;
    const auto heads = qg->GetStorageShape().GetDim(1);
    const auto tokens = qg->GetStorageShape().GetDim(2);
    const auto segments = cuts->GetStorageShape().GetDim(0) - 1;
    const auto* pre = attrs->GetAttrPointer<int64_t>(0);
    const auto* post = attrs->GetAttrPointer<int64_t>(1);
    const auto* exchange = attrs->GetAttrPointer<bool>(2);
    const auto* epoch = attrs->GetAttrPointer<int64_t>(3);
    const auto* scale = attrs->GetAttrPointer<float>(4);
    const auto* lower = attrs->GetAttrPointer<float>(5);
    if (ranks < 2 || ranks > INT32_MAX || heads < 1 || heads > 128 || tokens < 1 || tokens > INT32_MAX ||
        segments < 1 || segments > tokens || segments > UINT32_MAX / heads ||
        !pre || *pre < 0 || *pre >= ranks || !post || *post < 0 || *post >= ranks ||
        !exchange || (!*exchange && (*pre != 0 || *post != 0)) ||
        !epoch || *epoch < 1 || *epoch > KcpShmem::kMaxHostEpoch ||
        !scale || !std::isfinite(*scale) || !lower || !(*lower >= -5.0f && *lower < 0.0f)) {
        return ge::GRAPH_FAILED;
    }
    if (!Matches(context->GetInputShape(1), {1, heads, tokens, 32}) ||
        !Matches(context->GetInputShape(5), {1, tokens, heads, 128}) ||
        !Matches(context->GetInputShape(6), {1, heads, tokens, 32}) ||
        !Matches(context->GetInputShape(8), {1, heads, tokens}) ||
        !Matches(context->GetOutputShape(1), {1, heads, tokens, 128})) {
        return ge::GRAPH_FAILED;
    }
    const auto* states = context->GetOptionalInputShape(19);
    const bool full = h0 != nullptr;
    const bool recompute = full && !states;
    for (size_t slot : {2U, 3U, 4U, 7U}) {
        const auto* factor = context->GetOptionalInputShape(slot);
        if (recompute ? factor != nullptr : !Matches(factor, {1, heads, tokens, 128})) {
            return ge::GRAPH_FAILED;
        }
    }
    uint32_t chunks = 0;
    bool fp32Gate = false;
    bool fp32Beta = false;
    if (full) {
        if (!Matches(h0, {1, heads, 128, 128})) {
            return ge::GRAPH_FAILED;
        }
        if (recompute) {
            if (context->GetOptionalInputShape(20)) {
                return ge::GRAPH_FAILED;
            }
            chunks = static_cast<uint32_t>(std::min(tokens, (tokens + 31 * segments) / 32));
        } else {
            const auto shape = states->GetStorageShape();
            if (shape.GetDimNum() != 4 || shape.GetDim(0) < segments || shape.GetDim(0) > tokens ||
                !Matches(states, {shape.GetDim(0), heads, 128, 128}) ||
                !Matches(context->GetOptionalInputShape(20), {1, heads, tokens, 128})) {
                return ge::GRAPH_FAILED;
            }
            chunks = static_cast<uint32_t>(shape.GetDim(0));
        }
        for (size_t slot : {10U, 11U, 13U, 14U}) {
            if (!Matches(context->GetOptionalInputShape(slot), {1, heads, tokens, 128})) {
                return ge::GRAPH_FAILED;
            }
        }
        for (size_t slot : {12U, 15U, 16U}) {
            if (!Matches(context->GetOptionalInputShape(slot), {1, heads, tokens})) {
                return ge::GRAPH_FAILED;
            }
        }
        const auto* bias = context->GetOptionalInputShape(18);
        const auto* dg = context->GetOutputDesc(4);
        const auto* db = context->GetOutputDesc(5);
        const auto* rawGate = context->GetOptionalInputDesc(11);
        const auto* rawBeta = context->GetOptionalInputDesc(12);
        if (!rawGate || !rawBeta || !dg || !db || dg->GetDataType() != rawGate->GetDataType() ||
            db->GetDataType() != rawBeta->GetDataType() ||
            !Matches(context->GetOptionalInputShape(17), {heads}) ||
            !Matches(context->GetOutputShape(2), {1, heads, tokens, 128}) ||
            !Matches(context->GetOutputShape(3), {1, heads, tokens, 128}) ||
            !Matches(context->GetOutputShape(4), {1, heads, tokens, 128}) ||
            !Matches(context->GetOutputShape(5), {1, heads, tokens}) ||
            !MatchesOptional(context->GetOutputShape(6), {heads}) ||
            (bias && !Matches(bias, {heads, 128})) ||
            !MatchesOptional(context->GetOutputShape(7), {heads, 128})) {
            return ge::GRAPH_FAILED;
        }
        fp32Gate = rawGate->GetDataType() == ge::DT_FLOAT;
        fp32Beta = rawBeta->GetDataType() == ge::DT_FLOAT;
    } else if (!Matches(context->GetOutputShape(0), {segments, heads, 128, 128})) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t control = *exchange;
    const uint32_t cores = platform.GetCoreNumAic();
    if (platform.GetCurNpuArch() != NpuArch::DAV_3510 || cores <= control ||
        context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto workers = static_cast<uint32_t>(std::min<int64_t>(cores - control, heads * segments));
    // The MIX launch needs CANN's system workspace in addition to the
    // user workspace used by the reverse stages.
    workspace[0] = platform.GetLibApiWorkSpaceSize() + workers * kReverseWorkerBytes;
    if (full) {
        workspace[0] += workers * (kReverseGradWorkerBytes + heads * kReversePartialBytes);
    }
    if (recompute) {
        workspace[0] += heads * (tokens * kReverseReplayRowBytes + chunks * uint64_t{kReverseReplayStateBytes});
    }
    *data = {static_cast<uint32_t>(tokens), static_cast<uint32_t>(heads), static_cast<uint32_t>(segments),
             static_cast<uint32_t>(ranks), workers, static_cast<uint32_t>(*pre), static_cast<uint32_t>(*post),
             control, static_cast<uint32_t>(*epoch), full, recompute, chunks, fp32Gate, fp32Beta, *scale, *lower};
    context->SetBlockDim(workers + control);
    context->SetTilingKey(0);
    context->GetRawTilingData()->SetDataSize(sizeof(*data));
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_OPTILING(KcpShmemReverseState).Tiling(Tile);
} // namespace optiling
