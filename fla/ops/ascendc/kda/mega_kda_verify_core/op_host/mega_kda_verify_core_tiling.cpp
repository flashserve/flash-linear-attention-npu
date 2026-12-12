#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/mega_kda_verify_core_tiling_data.h"
#include <algorithm>
#include <cstring>

namespace {
ge::graphStatus Tile(gert::TilingContext *ctx)
{
    const auto &q = ctx->GetInputShape(0)->GetOriginShape();
    const auto &beta = ctx->GetInputShape(3)->GetOriginShape();
    const auto &state = ctx->GetInputShape(5)->GetOriginShape();
    const auto &starts = ctx->GetInputShape(6)->GetOriginShape();
    const auto &pages = ctx->GetInputShape(7)->GetOriginShape();
    if (q.GetDimNum() != 3 || q.GetDim(2) != 128 || beta.GetDimNum() != 2 ||
        state.GetDimNum() != 4 || starts.GetDimNum() != 1 || pages.GetDimNum() != 1 ||
        starts.GetDim(0) != pages.GetDim(0) + 1 || beta.GetDim(0) != q.GetDim(0) ||
        beta.GetDim(1) != q.GetDim(1) || state.GetDim(1) != q.GetDim(1) ||
        state.GetDim(2) != 128 || state.GetDim(3) != 128) return ge::GRAPH_FAILED;
    for (int i : {1, 2, 4}) {
        if (ctx->GetInputShape(i)->GetOriginShape() != q) return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    MegaKdaVerifyCoreTiling data{uint32_t(pages.GetDim(0)), uint32_t(q.GetDim(1)),
                                 uint32_t(q.GetDim(0)), uint32_t(state.GetDim(0))};
    auto raw = ctx->GetRawTilingData();
    if (!raw || raw->GetCapacity() < sizeof(data) || !data.batch || !data.heads) return ge::GRAPH_FAILED;
    std::memcpy(raw->GetData(), &data, sizeof(data));
    raw->SetDataSize(sizeof(data));
    ctx->SetBlockDim(std::min<uint32_t>(platform.GetCoreNumAiv(), data.batch * data.heads * 8));
    ctx->GetWorkspaceSizes(1)[0] = 0;
    ctx->SetTilingKey(ctx->GetInputDesc(5)->GetDataType() == ge::DT_BF16 ? 1 : 0);
    return ge::GRAPH_SUCCESS;
}
struct CompileInfo {};
ge::graphStatus Prepare(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
}
IMPL_OP_OPTILING(MegaKdaVerifyCore).Tiling(Tile).TilingParse<CompileInfo>(Prepare);
