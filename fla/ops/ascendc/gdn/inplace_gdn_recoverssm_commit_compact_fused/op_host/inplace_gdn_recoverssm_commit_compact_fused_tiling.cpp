// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cstring>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/inplace_gdn_recoverssm_commit_compact_fused_tiling.h"

namespace optiling {
namespace {
bool CheckTensor(gert::TilingContext *ctx, size_t group, size_t layer, ge::DataType type,
                 std::initializer_list<int64_t> dims)
{
    auto desc = ctx->GetDynamicInputDesc(group, layer);
    auto shape = ctx->GetDynamicInputShape(group, layer);
    if (!shape || !desc || desc->GetDataType() != type) return false;
    const auto &s = shape->GetOriginShape();
    if (s.GetDimNum() != dims.size()) return false;
    int64_t size = 1;
    size_t axis = 0;
    for (auto d : dims) {
        if (d <= 0 || d != s.GetDim(axis++) || size > INT64_MAX / 4 / d) return false;
        size *= d;
    }
    return true;
}

bool ReadPages(gert::TilingContext *ctx, GdnCommitTiling &p)
{
    const uint32_t ranks[] = {3, 4, 4, 4, 3};
    for (size_t g = 0; g < 5; ++g) {
        auto info = ctx->GetIrInputInstanceInfo(g);
        if (!info || !info->GetInstanceNum() || info->GetInstanceNum() > 128) return false;
        if (g == 0) p.layers = info->GetInstanceNum();
        auto shape = ctx->GetDynamicInputShape(g, 0);
        if (info->GetInstanceNum() != p.layers || !shape || !ctx->GetDynamicInputDesc(g, 0) ||
            shape->GetOriginShape().GetDimNum() != ranks[g]) return false;
    }
    const auto &conv = ctx->GetDynamicInputShape(0, 0)->GetOriginShape();
    const auto &state = ctx->GetDynamicInputShape(1, 0)->GetOriginShape();
    p.blocks = conv.GetDim(0);
    p.channels = conv.GetDim(1);
    p.width = conv.GetDim(2);
    p.heads = state.GetDim(1);
    p.keyHeads = ctx->GetDynamicInputShape(3, 0)->GetOriginShape().GetDim(1);
    if (!p.keyHeads || p.heads % p.keyHeads != 0) return false;
    p.tokens = ctx->GetDynamicInputShape(2, 0)->GetOriginShape().GetDim(2);
    auto ct = ctx->GetDynamicInputDesc(0, 0)->GetDataType();
    auto st = ctx->GetDynamicInputDesc(1, 0)->GetDataType();
    if ((ct != ge::DT_FLOAT16 && ct != ge::DT_BF16) || (st != ge::DT_FLOAT && st != ge::DT_BF16) ||
        p.width < p.tokens || p.tokens > 16 || p.heads > 128) return false;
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

ge::graphStatus TileGdnCommit(gert::TilingContext *ctx)
{
    GdnCommitTiling p{};
    auto attrs = ctx->GetAttrs();
    if (!attrs || !attrs->GetInt(0) || !attrs->GetBool(1) || !ReadPages(ctx, p)) return ge::GRAPH_FAILED;
    const auto id = *attrs->GetInt(0);
    if (id < INT32_MIN || id > INT32_MAX) return ge::GRAPH_FAILED;
    p.nullId = id;
    p.align = *attrs->GetBool(1);
    auto plan = ctx->GetDynamicInputShape(5, 0);
    if (!plan || plan->GetOriginShape().GetDimNum() != 1) return ge::GRAPH_FAILED;
    p.batch = plan->GetOriginShape().GetDim(0);
    if (p.batch > 32) return ge::GRAPH_FAILED;
    for (size_t g = 5; g < 11; ++g) {
        auto info = ctx->GetIrInputInstanceInfo(g);
        if (!info || !info->GetInstanceNum()) {
            if (g < 8 || (p.align && g < 10)) return ge::GRAPH_FAILED;
            continue;
        }
        if (!CheckTensor(ctx, g, 0, ge::DT_INT32, {p.batch})) return ge::GRAPH_FAILED;
        if (g == 10) p.hasBoundaryLength = 1;
    }
    if (!ctx->GetPlatformInfo()) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    // Two independent 64-row tiles per (layer, request, head).
    p.tasks = 2 * p.layers * p.batch * p.heads;
    uint32_t cores = std::min<uint32_t>(platform.GetCoreNumAiv(), p.tasks);
    auto buf = ctx->GetRawTilingData();
    auto workspace = ctx->GetWorkspaceSizes(1);
    if (!cores || ub < 192 * 1024 || !buf || buf->GetCapacity() < sizeof(p) || !workspace)
        return ge::GRAPH_FAILED;
    workspace[0] = 0;
    ctx->SetBlockDim(cores);
    ctx->SetTilingKey(0);
    std::memcpy(buf->GetData(), &p, sizeof(p));
    buf->SetDataSize(sizeof(p));
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_OPTILING(InplaceGdnRecoverssmCommitCompactFused).Tiling(TileGdnCommit);
} // namespace optiling
