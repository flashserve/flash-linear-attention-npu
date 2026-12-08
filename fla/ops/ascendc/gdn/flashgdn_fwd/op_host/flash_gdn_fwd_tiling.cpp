// SPDX-License-Identifier: BSD-3-Clause
#include "flash_gdn_fwd_plan.h"
namespace optiling {
namespace {
struct FlashGdnFwdCompileInfo {};

ge::graphStatus Parse(gert::TilingParseContext *ctx)
{
    (void)ctx;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext *ctx)
{
    if (!ctx || !ctx->GetPlatformInfo() || !ctx->GetAttrs()) return ge::GRAPH_FAILED;
    const auto *qs=ctx->GetInputShape(0), *vs=ctx->GetInputShape(2);
    if (!qs || !vs) return ge::GRAPH_FAILED;
    const auto &q=qs->GetStorageShape(), &v=vs->GetStorageShape();
    const size_t rank=q.GetDimNum();
    const auto *cu=ctx->GetOptionalInputShape(5);
    if (rank!=(cu?3U:4U) || v.GetDimNum()!=rank) return ge::GRAPH_FAILED;
    const int64_t b=cu?1:q.GetDim(0), tokens=q.GetDim(rank-3), hk=q.GetDim(rank-2),hv=v.GetDim(rank-2);
    if (cu && cu->GetStorageShape().GetDimNum()!=1) return ge::GRAPH_FAILED;
    const int64_t n=cu?cu->GetStorageShape().GetDim(0)-1:b;
    if (b<=0 || n<=0 || tokens<=0 || hk<=0 || hv<=0 || hv%hk || q.GetDim(rank-1)!=128 ||
        v.GetDim(rank-1)!=128 || tokens!=v.GetDim(rank-3)) return ge::GRAPH_FAILED;
    auto *scale=ctx->GetAttrs()->GetAttrPointer<float>(0);
    if (!scale || !std::isfinite(*scale)) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC plat(ctx->GetPlatformInfo());
    FlashGdn::FlashGdnFwdTilingData t{};
    auto sys=plat.GetLibApiWorkSpaceSize();
    if (!flashgdn_detail::BuildPlan(t,b,tokens,n,hk,hv,cu!=nullptr,ctx->GetOptionalInputShape(6)!=nullptr,
                                   *scale,plat.GetCoreNumAic(),plat.GetCoreNumAiv(),sys,ctx->GetNodeName()))
        return ge::GRAPH_FAILED;
    auto *raw=ctx->GetRawTilingData();
    auto *ws=ctx->GetWorkspaceSizes(1);
    if (!ws || !raw || raw->GetCapacity()<sizeof(t) ||
        memcpy_s(raw->GetData(),raw->GetCapacity(),&t,sizeof(t))!=EOK) return ge::GRAPH_FAILED;
    raw->SetDataSize(sizeof(t)); ws[0]=sys+t.userWorkspaceBytes;
    ctx->SetBlockDim(t.cubeCores); ctx->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
}
IMPL_OP_OPTILING(FlashGdnFwd).Tiling(Tile).TilingParse<FlashGdnFwdCompileInfo>(Parse);
}
