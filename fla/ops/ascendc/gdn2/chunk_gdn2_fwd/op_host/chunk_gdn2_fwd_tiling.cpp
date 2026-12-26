// SPDX-License-Identifier: BSD-3-Clause
#include "chunk_gdn2_fwd_tiling.h"
#include "../op_kernel/chunk_gdn2_fwd_tiling_data.h"
#include <algorithm>
#include <register/op_impl_registry.h>
#include "tiling/platform/platform_ascendc.h"
namespace optiling {
ge::graphStatus TilingGdn2(gert::TilingContext *ctx)
{
    using namespace Gdn2Forward;
    auto attrs = ctx->GetAttrs();
    auto q = ctx->GetInputShape(0);
    auto v = ctx->GetInputShape(2);
    if (!attrs || !q || !v || !ctx->GetPlatformInfo())
        return ge::GRAPH_FAILED;
    auto &s = q->GetStorageShape();
    auto &vs = v->GetStorageShape();
    if (s.GetDimNum() != 4 || vs.GetDimNum() != 4)
        return ge::GRAPH_FAILED;
    auto cu = ctx->GetOptionalInputShape(9);
    int64_t n = cu ? cu->GetStorageShape().GetDim(0) - 1 : s.GetDim(0);
    int64_t h = s.GetDim(2), k = s.GetDim(3), w = vs.GetDim(3);
    if (n <= 0 || h <= 0 || k <= 0 || k > 256 || w <= 0 || n > UINT32_MAX / h || s.GetDim(1) > UINT32_MAX ||
        w > UINT32_MAX)
        return ge::GRAPH_FAILED;
    uint32_t flags = *attrs->GetAttrPointer<int64_t>(0);
    uint32_t chunk = *attrs->GetAttrPointer<int64_t>(1);
    float scale = *attrs->GetAttrPointer<float>(2), lower = *attrs->GetAttrPointer<float>(3);
    if (chunk != 32 && chunk != 64)
        return ge::GRAPH_FAILED;
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    bool a3 = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND910B;
    constexpr uint32_t required = RawGate | BoundedGate;
    constexpr uint32_t params = HasALog | HasDtBias;
    // Select a specialization by physical widths. A3 uses two lanes per
    // Cube group, with a second stripe for 48 and 256 value columns.
    struct Variant {
        int64_t k, v;
        uint32_t key, stripes;
    };
    constexpr Variant variants[] = {{128, 128, 2, 1}, {64, 64, 3, 1}, {64, 128, 4, 1}, {128, 64, 5, 1},  {32, 32, 6, 1},
                                    {48, 32, 7, 1},   {64, 32, 8, 1}, {32, 48, 9, 2},  {128, 256, 10, 2}};
    uint32_t panelKey = 0, stripes = 1;
    for (auto variant : variants) {
        if (k == variant.k && w == variant.v && (a3 || variant.key == 2)) {
            panelKey = variant.key;
            stripes = variant.stripes;
            break;
        }
    }
    bool panel =
        panelKey && h <= 4096 && (flags & required) == required &&
        ((flags & StateVFirst) || !(flags & (HasInitialState | FinalState | ChunkStates | TrainingCache))) &&
        ctx->GetInputDesc(0)->GetDataType() == ge::DT_BF16 && ctx->GetInputDesc(3)->GetDataType() == ge::DT_FLOAT &&
        lower >= -5.f && lower < 0.f &&
        (a3 || ((flags & params) == params && !(flags & (Normalize | BWSigmoid | HasInitialState | TrainingCache)) &&
                (chunk == 64 || !(flags & ChunkStates)) && !(cu && (flags & FinalState))));
    uint32_t cores = platform.GetCoreNumAic();
    if (!cores)
        return ge::GRAPH_FAILED;
    uint32_t tile = (n * h < cores && w <= 128) ? 16 : ((k > 128 || w <= 32) ? 32 : 64);
    int64_t tasks = n * h * (panel ? stripes : ((w + tile - 1) / tile));
    if (tasks > UINT32_MAX)
        return ge::GRAPH_FAILED;
    uint32_t groups = std::min<int64_t>(cores, panel ? tasks : (tasks + 1) / 2);
    ChunkGdn2FwdTilingData td;
    td.set_sequences(n);
    td.set_length(s.GetDim(1));
    td.set_heads(h);
    td.set_keyWidth(k);
    td.set_valueWidth(w);
    td.set_chunk(chunk);
    td.set_groups(groups);
    td.set_flags(flags);
    td.set_scale(scale);
    td.set_lower(lower);
    td.set_panel(panel);
    td.set_tile(tile);
    ctx->SetTilingKey(panel ? panelKey : 1);
    ctx->SetBlockDim(panel ? groups : groups * 2);
    ctx->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize() + (panel ? groups * 51200ULL * sizeof(float) : 0);
    td.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
    ctx->GetRawTilingData()->SetDataSize(td.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus ParseGdn2(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(ChunkGdn2Fwd).Tiling(TilingGdn2).TilingParse<ChunkGdn2FwdCompileInfo>(ParseGdn2);
} // namespace optiling
