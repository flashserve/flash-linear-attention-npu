#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/glm_kda_pd_verify_tiling_data.h"
#include "../op_kernel/arch22/window_layout.h"

namespace {
bool Shape(gert::TilingContext *ctx, size_t index, std::initializer_list<int64_t> dims)
{
    const auto *input = ctx->GetInputShape(index);
    if (!input || input->GetOriginShape().GetDimNum() != dims.size())
        return false;
    size_t axis = 0;
    for (auto dim : dims) {
        if (input->GetOriginShape().GetDim(axis++) != dim)
            return false;
    }
    return true;
}

ge::graphStatus Tile(gert::TilingContext *ctx)
{
    constexpr uint32_t heads = 64, width = 128, channels = 3 * heads * width;
    for (size_t i = 0; i < 17; ++i) {
        if (!ctx->GetInputShape(i))
            return ge::GRAPH_FAILED;
    }
    const auto &qkv = ctx->GetInputShape(0)->GetOriginShape();
    const auto &pages = ctx->GetInputShape(11)->GetOriginShape();
    const auto &records = ctx->GetInputShape(13)->GetOriginShape();
    if (qkv.GetDimNum() != 2 || pages.GetDimNum() != 1 || records.GetDimNum() != 4)
        return ge::GRAPH_FAILED;
    const int64_t t = qkv.GetDim(0), b = pages.GetDim(0), r = records.GetDim(0);
    if (t <= 0 || t > INT32_MAX || b <= 0 || b > INT32_MAX / heads || r < b || !Shape(ctx, 0, {t, channels}) ||
        !Shape(ctx, 1, {t, heads, width}) || !Shape(ctx, 2, {t, heads}) || !Shape(ctx, 3, {t, heads, width}) ||
        !Shape(ctx, 4, {4, channels}) || !Shape(ctx, 6, {heads}) || !Shape(ctx, 7, {heads * width}) ||
        !Shape(ctx, 8, {width}) || !Shape(ctx, 10, {b + 1}) || !Shape(ctx, 12, {b}) ||
        !Shape(ctx, 13, {r, heads, 6, width}) || !Shape(ctx, 14, {r, heads, 6, 2 * width}) ||
        !Shape(ctx, 15, {r, heads, 6, width}) || !Shape(ctx, 16, {r, heads, 6, width}))
        return ge::GRAPH_FAILED;
    auto attrs = ctx->GetAttrs();
    if (!attrs)
        return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 5; ++i) {
        if (!attrs->GetInt(i) || *attrs->GetInt(i) <= 0 || *attrs->GetInt(i) > INT32_MAX)
            return ge::GRAPH_FAILED;
    }
    if (!attrs->GetFloat(5) || !attrs->GetFloat(6))
        return ge::GRAPH_FAILED;
    const int64_t slots = *attrs->GetInt(0), hp = *attrs->GetInt(1), hr = *attrs->GetInt(2);
    const int64_t sp = *attrs->GetInt(3), sh = *attrs->GetInt(4);
    const float lower = *attrs->GetFloat(5), eps = *attrs->GetFloat(6);
    if (!(lower >= -5 && lower < 0 && std::isfinite(eps) && eps > 0) || hr < channels || hp < 7 * hr + channels ||
        sh < width * width || sp < (heads - 1) * sh + width * width || (hp % 16 || hr % 16 || sp % 16 || sh % 16) ||
        !Shape(ctx, 5, {(slots - 1) * hp + 7 * hr + channels}) ||
        !Shape(ctx, 9, {(slots - 1) * sp + (heads - 1) * sh + width * width}))
        return ge::GRAPH_FAILED;
    GlmKdaPdVerifyTiling d{};
    d.tokens = t;
    d.batch = b;
    d.heads = heads;
    d.slots = slots;
    d.lower = lower;
    d.eps = eps;
    d.historyPageStride = hp;
    d.historyRowStride = hr;
    d.statePageStride = sp;
    d.stateHeadStride = sh;
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    const uint32_t tasks = d.batch * heads, blocks = std::min(tasks, platform.GetCoreNumAic());
    if (!blocks || ctx->SetScheduleMode(1) != ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;
    d.groupTasks = std::min(tasks, blocks * glm_pd::WavesPerGroup);
    d.windowSlots = std::min(tasks, d.groupTasks * glm_pd::WindowPipelineDepth);
    d.localCoeffSlots = (d.windowSlots + 2 * blocks - 1) / (2 * blocks);
    d.windowStride = glm_pd::BasisBytes + glm_pd::ProductBytes;
    auto raw = ctx->GetRawTilingData();
    if (!raw || raw->GetCapacity() < sizeof(d))
        return ge::GRAPH_FAILED;
    raw->SetDataSize(sizeof(d));
    std::memcpy(raw->GetData(), &d, sizeof(d));
    ctx->SetBlockDim(blocks);
    ctx->SetTilingKey(0);
    ctx->GetWorkspaceSizes(1)[0] = uint64_t(d.windowSlots) * d.windowStride + platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
struct CompileInfo {};
ge::graphStatus Prepare(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_OPTILING(GlmKdaPdVerify).Tiling(Tile).TilingParse<CompileInfo>(Prepare);
