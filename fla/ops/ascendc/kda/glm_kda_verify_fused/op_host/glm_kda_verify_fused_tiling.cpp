#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/glm_kda_verify_fused_tiling_data.h"
#include "../op_kernel/arch22/window_layout.h"
#include <algorithm>
#include <cstring>

namespace {
bool Shape(gert::TilingContext *ctx, unsigned index, std::initializer_list<int64_t> dims)
{
    const auto *input = ctx->GetInputShape(index);
    if (!input || input->GetOriginShape().GetDimNum() != dims.size()) return false;
    unsigned axis = 0;
    for (auto dim : dims) {
        if (input->GetOriginShape().GetDim(axis++) != dim) return false;
    }
    return true;
}

ge::graphStatus Tile(gert::TilingContext *ctx)
{
    const auto &g = ctx->GetInputShape(1)->GetOriginShape();
    const auto &pages = ctx->GetInputShape(9)->GetOriginShape();
    const auto &state = ctx->GetInputShape(7)->GetOriginShape();
    const auto &record = ctx->GetInputShape(10)->GetOriginShape();
    if (g.GetDimNum() != 3 || pages.GetDimNum() != 1 || state.GetDimNum() != 4 || record.GetDimNum() != 4)
        return ge::GRAPH_FAILED;
    int64_t t=g.GetDim(0), n=g.GetDim(1), b=pages.GetDim(0), m=state.GetDim(0), r=record.GetDim(0), s=record.GetDim(2);
    if (n <= 0 || b <= 0 || t <= 0 || m <= 0 || r < b || s <= 0 || t > INT32_MAX ||
        n > INT32_MAX / 384 || b > INT32_MAX / n || s > INT32_MAX || m > INT32_MAX ||
        !Shape(ctx,0,{t,3,n,128}) || !Shape(ctx,1,{t,n,128}) || !Shape(ctx,2,{t,n,128}) ||
        !Shape(ctx,3,{t,3*n*128+n+256}) || !Shape(ctx,4,{n}) || !Shape(ctx,5,{n*128}) || !Shape(ctx,6,{128}) ||
        !Shape(ctx,7,{m,n,128,128}) || !Shape(ctx,8,{b+1}) || !Shape(ctx,10,{r,n,s,128}) ||
        !Shape(ctx,11,{r,n,s,256}) || !Shape(ctx,12,{r,n,s,128}) || !Shape(ctx,13,{r,n,s,128}))
        return ge::GRAPH_FAILED;
    auto attrs = ctx->GetAttrs();
    auto raw = ctx->GetRawTilingData();
    if (!attrs || !attrs->GetFloat(0) || !attrs->GetFloat(1) || !raw ||
        raw->GetCapacity() < sizeof(GlmKdaVerifyFusedTiling)) return ge::GRAPH_FAILED;
    GlmKdaVerifyFusedTiling data{uint32_t(b),uint32_t(n),uint32_t(t),uint32_t(m),uint32_t(s),
                                 *attrs->GetFloat(0),*attrs->GetFloat(1)};
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    raw->SetDataSize(sizeof(data));
    if (ctx->GetInputDesc(7)->GetDataType() == ge::DT_BF16 && s == glm_verify::Window && (b >= 8 || n == 64)) {
        const uint32_t cores=platform.GetCoreNumAic();
        if (!cores || ctx->SetScheduleMode(1) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
        const uint32_t tasks=uint32_t(b*n), blocks=std::min(cores,tasks);
        constexpr uint32_t wideGroupWaves = 12;
        // Eight full groups amortize the two startup/drain rounds of the three-stage pipeline.
        constexpr uint32_t minFullWideGroups = 8;
        const uint32_t normalGroup = blocks * glm_verify::WavesPerGroup;
        const uint32_t wideGroup = blocks * wideGroupWaves;
        const bool pipeline = b >= 48 || (n == 64 && tasks >= normalGroup * glm_verify::WindowPipelineDepth);
        const bool useWideGroup = n == 64 && pipeline && tasks / wideGroup >= minFullWideGroups;
        const uint32_t group = useWideGroup ? wideGroup : normalGroup;
        const uint32_t ring = group * glm_verify::WindowPipelineDepth;
        data.groupTasks=pipeline ? group : tasks;
        data.windowSlots=pipeline ? std::min(tasks,ring) : tasks;
        const uint32_t workers=blocks*2;
        const uint32_t localSlots=(data.windowSlots-1)/workers+1;
        data.localCoeffSlots=localSlots<=glm_verify::MaxLocalCoeffSlots ? localSlots : 0;
        data.windowStride=data.localCoeffSlots ? glm_verify::BasisBytes+glm_verify::ProductBytes : glm_verify::WindowBytes;
        std::memcpy(raw->GetData(), &data, sizeof(data));
        ctx->SetBlockDim(blocks);
        ctx->SetTilingKey(2);
        ctx->GetWorkspaceSizes(1)[0]=uint64_t(data.windowSlots)*data.windowStride+platform.GetLibApiWorkSpaceSize();
        return ge::GRAPH_SUCCESS;
    }
    std::memcpy(raw->GetData(), &data, sizeof(data));
    ctx->SetBlockDim(std::min<uint32_t>(platform.GetCoreNumAiv(), uint32_t(b*n)));
    ctx->SetTilingKey(ctx->GetInputDesc(7)->GetDataType() == ge::DT_BF16 ? 1 : 0);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
struct CompileInfo {};
ge::graphStatus Prepare(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
}
IMPL_OP_OPTILING(GlmKdaVerifyFused).Tiling(Tile).TilingParse<CompileInfo>(Prepare);
