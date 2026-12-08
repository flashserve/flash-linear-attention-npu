// SPDX-License-Identifier: BSD-3-Clause
#include "flash_gdn_fwd_plan.h"
#include "opdev/platform.h"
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
    if (!ctx) return ge::GRAPH_FAILED;
    if (!ctx->GetPlatformInfo() || !ctx->GetAttrs()) {
        OP_LOGE(ctx->GetNodeName(), "FlashGdnFwd missing platform=%p or attrs=%p",
                ctx->GetPlatformInfo(), ctx->GetAttrs());
        return ge::GRAPH_FAILED;
    }
    const auto *qs=ctx->GetInputShape(0), *vs=ctx->GetInputShape(2);
    if (!qs || !vs) {
        OP_LOGE(ctx->GetNodeName(), "FlashGdnFwd missing q shape=%p or v shape=%p", qs, vs);
        return ge::GRAPH_FAILED;
    }
    // Stable/ACL tensors may retain a flat storage shape for a contiguous ND view.
    // The kernel indexes the logical BSND/TND axes validated by the public API.
    const auto &q=qs->GetOriginShape(), &v=vs->GetOriginShape();
    const size_t rank=q.GetDimNum();
    const auto *cu=ctx->GetOptionalInputShape(5);
    if (rank!=(cu?3U:4U) || v.GetDimNum()!=rank) {
        OP_LOGE(ctx->GetNodeName(), "FlashGdnFwd invalid ranks q=%zu v=%zu cu=%p cuRank=%zu",
                rank, v.GetDimNum(), cu, cu ? cu->GetOriginShape().GetDimNum() : 0);
        return ge::GRAPH_FAILED;
    }
    const int64_t b=cu?1:q.GetDim(0), tokens=q.GetDim(rank-3), hk=q.GetDim(rank-2),hv=v.GetDim(rank-2);
    if (cu && cu->GetOriginShape().GetDimNum()!=1) {
        OP_LOGE(ctx->GetNodeName(), "FlashGdnFwd invalid cu rank=%zu", cu->GetOriginShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }
    const int64_t n=cu?cu->GetOriginShape().GetDim(0)-1:b;
    if (b<=0 || n<=0 || tokens<=0 || hk<=0 || hv<=0 || hv%hk || q.GetDim(rank-1)!=128 ||
        v.GetDim(rank-1)!=128 || tokens!=v.GetDim(rank-3)) {
        OP_LOGE(ctx->GetNodeName(), "FlashGdnFwd invalid dims B=%ld N=%ld T=%ld Hk=%ld Hv=%ld K=%ld V=%ld Tv=%ld",
                b, n, tokens, hk, hv, q.GetDim(rank-1), v.GetDim(rank-1), v.GetDim(rank-3));
        return ge::GRAPH_FAILED;
    }
    auto *scale=ctx->GetAttrs()->GetAttrPointer<float>(0);
    if (!scale || !std::isfinite(*scale)) {
        OP_LOGE(ctx->GetNodeName(), "FlashGdnFwd invalid scale pointer=%p value=%f", scale, scale ? *scale : 0.0f);
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC plat(ctx->GetPlatformInfo());
    FlashGdn::FlashGdnFwdTilingData t{};
    auto sys=plat.GetLibApiWorkSpaceSize();
    uint32_t cubes=plat.GetCoreNumAic(), vectors=plat.GetCoreNumAiv();
    if (!cubes || !vectors) {
        // Some ACLNN Mix contexts omit resource counts. Use this device's
        // effective runtime resources; a valid zero remains unavailable.
        const auto &runtime=op::GetCurrentPlatformInfo();
        if (runtime.Valid()) {
            if (!cubes) cubes=runtime.GetCubeCoreNum();
            if (!vectors) vectors=runtime.GetVectorCoreNum();
        } else {
            // Same fallback as ChunkKdaBwdRecompute: SDK resolves the actual SoC.
            auto *fallback=platform_ascendc::PlatformAscendCManager::GetInstance();
            if (fallback) {
                if (!cubes) cubes=fallback->GetCoreNumAic();
                if (!vectors) vectors=fallback->GetCoreNumAiv();
            }
        }
        OP_LOGI(ctx->GetNodeName(), "FlashGdnFwd resources context=%u/%u effective=%u/%u runtimeValid=%d",
                plat.GetCoreNumAic(),plat.GetCoreNumAiv(),cubes,vectors,runtime.Valid());
    }
    if (!flashgdn_detail::BuildPlan(t,b,tokens,n,hk,hv,cu!=nullptr,ctx->GetOptionalInputShape(6)!=nullptr,
                                   *scale,cubes,vectors,sys,ctx->GetNodeName())) {
        OP_LOGE(ctx->GetNodeName(), "FlashGdnFwd BuildPlan failed B=%ld N=%ld T=%ld Hk=%ld Hv=%ld cu=%p h0=%p "
                "aic=%u aiv=%u sys=%lu slots=%lu window=%lu workspace=%lu", b, n, tokens, hk, hv,
                cu, ctx->GetOptionalInputShape(6), cubes, vectors,
                sys, t.slots, t.windowTokens, t.userWorkspaceBytes);
        return ge::GRAPH_FAILED;
    }
    auto *raw=ctx->GetRawTilingData();
    auto *ws=ctx->GetWorkspaceSizes(1);
    if (!ws || !raw || raw->GetCapacity()<sizeof(t) ||
        memcpy_s(raw->GetData(),raw->GetCapacity(),&t,sizeof(t))!=EOK) {
        OP_LOGE(ctx->GetNodeName(), "FlashGdnFwd tiling buffer failed ws=%p raw=%p data=%p capacity=%zu required=%zu "
                "aic=%u aiv=%u sys=%lu", ws, raw, raw ? raw->GetData() : nullptr,
                raw ? raw->GetCapacity() : 0, sizeof(t), plat.GetCoreNumAic(), plat.GetCoreNumAiv(), sys);
        return ge::GRAPH_FAILED;
    }
    raw->SetDataSize(sizeof(t)); ws[0]=sys+t.userWorkspaceBytes;
    ctx->SetBlockDim(t.cubeCores); ctx->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
}
IMPL_OP_OPTILING(FlashGdnFwd).Tiling(Tile).TilingParse<FlashGdnFwdCompileInfo>(Parse);
}
