// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cstring>
#include <string>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/log/log.h"
#include "../op_kernel/inplace_gdn_recoverssm_commit_compact_fused_tiling.h"

namespace optiling {
namespace {
constexpr const char *INPUT_NAMES[] = {
    "convstates", "state", "correction", "normalized_key", "decay",
    "state_indices", "final_state_indices", "state_commit_lens",
    "boundary_state_indices", "boundary_recovery_lens", "boundary_commit_lens"
};

bool Invalid(const char *name, const std::string &actual, const std::string &expected)
{
    constexpr const char *op = "InplaceGdnRecoverssmCommitCompactFused";
#ifdef OP_LOGE_FOR_INVALID_VALUE
    OP_LOGE_FOR_INVALID_VALUE(op, name, actual, expected);
#else
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(op, name, actual.c_str(), expected.c_str());
#endif
    return false;
}

bool CheckTensor(gert::TilingContext *ctx, size_t group, size_t layer, ge::DataType type,
                 std::initializer_list<int64_t> dims)
{
    auto desc = ctx->GetDynamicInputDesc(group, layer);
    auto shape = ctx->GetDynamicInputShape(group, layer);
    const auto *name = INPUT_NAMES[group];
    if (!shape || !desc) return Invalid(name, "missing metadata", "shape and dtype at layer " + std::to_string(layer));
    if (desc->GetDataType() != type) {
        return Invalid(name, "layer " + std::to_string(layer) + " dtype " + std::to_string(desc->GetDataType()),
                       "dtype " + std::to_string(type));
    }
    const auto &s = shape->GetOriginShape();
    if (s.GetDimNum() != dims.size()) {
        return Invalid(name, "rank " + std::to_string(s.GetDimNum()), "rank " + std::to_string(dims.size()));
    }
    int64_t size = 1;
    size_t axis = 0;
    for (auto d : dims) {
        if (d != s.GetDim(axis) || d < 0 || (d == 0 && group < 5)) {
            return Invalid(name, "layer " + std::to_string(layer) + " axis " + std::to_string(axis) +
                           " = " + std::to_string(s.GetDim(axis)), "extent " + std::to_string(d));
        }
        if (d != 0 && size > INT64_MAX / 4 / d) return Invalid(name, "shape overflow", "addressable tensor");
        size *= d;
        ++axis;
    }
    return true;
}

bool ReadPages(gert::TilingContext *ctx, GdnCommitTiling &p)
{
    const uint32_t ranks[] = {3, 4, 4, 4, 3};
    for (size_t g = 0; g < 5; ++g) {
        auto info = ctx->GetIrInputInstanceInfo(g);
        if (!info || !info->GetInstanceNum() || info->GetInstanceNum() > 128) {
            return Invalid(INPUT_NAMES[g], info ? std::to_string(info->GetInstanceNum()) : "absent", "1..128 layers");
        }
        if (g == 0) p.layers = info->GetInstanceNum();
        if (info->GetInstanceNum() != p.layers) {
            return Invalid(INPUT_NAMES[g], std::to_string(info->GetInstanceNum()), "same layer count as convstates");
        }
        auto shape = ctx->GetDynamicInputShape(g, 0);
        if (!shape || !ctx->GetDynamicInputDesc(g, 0)) return Invalid(INPUT_NAMES[g], "absent", "tensor metadata");
        if (shape->GetOriginShape().GetDimNum() != ranks[g]) {
            return Invalid(INPUT_NAMES[g], "rank " + std::to_string(shape->GetOriginShape().GetDimNum()),
                           "rank " + std::to_string(ranks[g]));
        }
    }
    const auto &conv = ctx->GetDynamicInputShape(0, 0)->GetOriginShape();
    const auto &state = ctx->GetDynamicInputShape(1, 0)->GetOriginShape();
    // Validate the original signed dimensions before packing the uint32_t tiling data.
    for (size_t axis = 0; axis < 3; ++axis) {
        if (conv.GetDim(axis) < 1 || conv.GetDim(axis) > UINT32_MAX) {
            return Invalid("convstates", "axis " + std::to_string(axis) + " = " + std::to_string(conv.GetDim(axis)),
                           "positive uint32 dimension");
        }
    }
    const int64_t hv = state.GetDim(1);
    const int64_t hk = ctx->GetDynamicInputShape(3, 0)->GetOriginShape().GetDim(1);
    const int64_t tokens = ctx->GetDynamicInputShape(2, 0)->GetOriginShape().GetDim(2);
    if (hv < 1 || hv > 128) return Invalid("state", "HV=" + std::to_string(hv), "1 <= HV <= 128");
    if (hk < 1 || hv % hk != 0) {
        return Invalid("normalized_key", "HK=" + std::to_string(hk), "positive divisor of HV=" + std::to_string(hv));
    }
    if (tokens < 1 || tokens > 16) return Invalid("correction", "S=" + std::to_string(tokens), "1 <= S <= 16");
    if (conv.GetDim(2) < tokens) return Invalid("convstates", "W=" + std::to_string(conv.GetDim(2)), "W >= S");
    p.blocks = conv.GetDim(0);
    p.channels = conv.GetDim(1);
    p.width = conv.GetDim(2);
    p.heads = hv;
    p.keyHeads = hk;
    p.tokens = tokens;
    auto ct = ctx->GetDynamicInputDesc(0, 0)->GetDataType();
    auto st = ctx->GetDynamicInputDesc(1, 0)->GetDataType();
    if (ct != ge::DT_FLOAT16 && ct != ge::DT_BF16) return Invalid("convstates", std::to_string(ct), "FP16 or BF16");
    if (st != ge::DT_FLOAT && st != ge::DT_BF16) return Invalid("state", std::to_string(st), "FP32 or BF16");
    p.bf16 = st == ge::DT_BF16;
    for (size_t l = 0; l < p.layers; ++l) {
        if (!CheckTensor(ctx, 0, l, ct, {p.blocks, p.channels, p.width}) ||
            !CheckTensor(ctx, 1, l, st, {p.blocks, p.heads, 128, 128}) ||
            !CheckTensor(ctx, 2, l, ge::DT_FLOAT, {p.blocks, p.heads, p.tokens, 128}) ||
            !CheckTensor(ctx, 3, l, ge::DT_BF16, {p.blocks, p.keyHeads, p.tokens, 128}) ||
            !CheckTensor(ctx, 4, l, ge::DT_BF16, {p.blocks, p.heads, p.tokens})) return false;
    }
    return true;
}

bool ReadPlan(gert::TilingContext *ctx, GdnCommitTiling &p)
{
    auto attrs = ctx->GetAttrs();
    if (!attrs || !attrs->GetInt(0) || !attrs->GetBool(1)) {
        return Invalid("attributes", "missing", "null_block_id and align_mode");
    }
    const auto id = *attrs->GetInt(0);
    if (id < INT32_MIN || id > INT32_MAX) return Invalid("null_block_id", std::to_string(id), "signed int32");
    p.nullId = id;
    p.align = *attrs->GetBool(1);
    auto plan = ctx->GetDynamicInputShape(5, 0);
    if (!plan || plan->GetOriginShape().GetDimNum() != 1) {
        return Invalid("state_indices", "missing or invalid rank", "one-dimensional tensor");
    }
    const int64_t batch = plan->GetOriginShape().GetDim(0);
    if (batch < 0 || batch > 32) return Invalid("state_indices", "B=" + std::to_string(batch), "0 <= B <= 32");
    p.batch = batch;
    for (size_t g = 5; g < 11; ++g) {
        auto info = ctx->GetIrInputInstanceInfo(g);
        if (!info || !info->GetInstanceNum()) {
            if (g < 8 || (p.align && g < 10)) return Invalid(INPUT_NAMES[g], "absent", "required int32 [B]");
            continue;
        }
        if (!CheckTensor(ctx, g, 0, ge::DT_INT32, {p.batch})) return false;
        if (g == 10) p.hasBoundaryLength = 1;
    }
    return true;
}

ge::graphStatus TileGdnCommit(gert::TilingContext *ctx)
{
    GdnCommitTiling p{};
    if (!ctx || !ReadPages(ctx, p) || !ReadPlan(ctx, p)) return ge::GRAPH_FAILED;
    if (!ctx->GetPlatformInfo()) {
        Invalid("platform", "absent", "platform information");
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    // Two independent 64-row tiles per (layer, request, head).
    p.tasks = 2 * p.layers * p.batch * p.heads;
    // A valid empty plan launches one idle block. No task reads or writes any tensor.
    uint32_t cores = std::min<uint32_t>(platform.GetCoreNumAiv(), std::max<uint32_t>(1, p.tasks));
    auto buf = ctx->GetRawTilingData();
    auto workspace = ctx->GetWorkspaceSizes(1);
    // Platform UB excludes reserved bytes. Match the VECCALC allocation in GdnCommit::Process.
    if (!cores || ub < 160 * 1024 || !buf || buf->GetCapacity() < sizeof(p) || !workspace) {
        Invalid("tiling resources", "insufficient", "AIV cores, 160 KiB UB, tiling data and workspace slots");
        return ge::GRAPH_FAILED;
    }
    // All operator scratch is in UB. Reserve only the platform's library workspace.
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    ctx->SetBlockDim(cores);
    ctx->SetTilingKey(0);
    std::memcpy(buf->GetData(), &p, sizeof(p));
    buf->SetDataSize(sizeof(p));
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_OPTILING(InplaceGdnRecoverssmCommitCompactFused).Tiling(TileGdnCommit);
} // namespace optiling
