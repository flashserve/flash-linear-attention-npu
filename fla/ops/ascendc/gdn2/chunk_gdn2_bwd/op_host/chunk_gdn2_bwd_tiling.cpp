#include "../op_kernel/gdn2_workspace.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <limits>

namespace optiling {
namespace {
bool SetTensor(Gdn2::Tensor &t, const gert::StorageShape *shape, const gert::CompileTimeTensorDesc *desc) {
    if (!shape || !desc) return true;
    const auto &s = shape->GetStorageShape();
    const size_t rank = s.GetDimNum();
    if (rank == 0) return true;
    if (rank > 4) return false;
    const auto dt = desc->GetDataType();
    if (dt != ge::DT_FLOAT && dt != ge::DT_BF16 && dt != ge::DT_FLOAT16) return false;
    t.dtype = dt == ge::DT_FLOAT ? 0 : dt == ge::DT_BF16 ? 1 : 2;
    t.rank = rank;
    uint64_t stride = 1;
    for (size_t i=rank; i>0; --i) {
        const auto length=s.GetDim(i-1);
        if (length < 0) return false;
        t.strides[i-1]=stride;
        stride=Gdn2::times(stride, std::max<int64_t>(length,1));
    }
    return true;
}

ge::graphStatus Tile(gert::TilingContext *ctx) {
    using namespace Gdn2;
    auto *p=ctx->GetTilingData<Params>();
    auto *attrs=ctx->GetAttrs();
    if (!p || !attrs || !ctx->GetPlatformInfo()) return ge::GRAPH_FAILED;
    *p=Params{};
    const auto *scale=attrs->GetAttrPointer<float>(0);
    const auto *mode=attrs->GetAttrPointer<int64_t>(1);
    const auto *bound=attrs->GetAttrPointer<float>(2);
    if (!scale || !mode || !bound || *mode<0 || *mode>4) return ge::GRAPH_FAILED;
    const auto *chunkSize = attrs->GetAttrPointer<int64_t>(3);
    if (chunkSize && *chunkSize != 32 && *chunkSize != 64) return ge::GRAPH_FAILED;
    p->chunkSize = chunkSize ? static_cast<uint32_t>(*chunkSize) : 32;
    p->scale=*scale; p->lowerBound=*bound;
    p->gateMode=*mode>=2?2:static_cast<uint32_t>(*mode);
    p->safe=*mode==3?2:*mode==4?1:0;
    p->packed=1;
    const auto *q=ctx->GetRequiredInputShape(Q), *v=ctx->GetRequiredInputShape(V);
    const auto *a=ctx->GetRequiredInputShape(A), *meta=ctx->GetRequiredInputShape(INPUT_COUNT);
    if(!q || !v || !a || !meta) return ge::GRAPH_FAILED;
    const auto &qs=q->GetStorageShape(), &vs=v->GetStorageShape(), &ms=meta->GetStorageShape();
    if(qs.GetDimNum()!=3 || vs.GetDimNum()!=3 || a->GetStorageShape().GetDimNum()!=3 ||
       ms.GetDimNum()!=1 || ms.GetDim(0)<=0 || ms.GetDim(0)%4 || ms.GetDim(0)/4>UINT32_MAX ||
       qs.GetDim(0)<0 || qs.GetDim(1)<=0 || qs.GetDim(1)>UINT32_MAX ||
       qs.GetDim(2)<=0 || qs.GetDim(2)>256 || vs.GetDim(2)<=0 || vs.GetDim(2)>256)
        return ge::GRAPH_FAILED;
    const auto &matrix = a->GetStorageShape();
    if (matrix.GetDim(1) != p->chunkSize || matrix.GetDim(2) != p->chunkSize) return ge::GRAPH_FAILED;
    p->tokens=qs.GetDim(0); p->heads=qs.GetDim(1); p->keyDim=qs.GetDim(2); p->valueDim=vs.GetDim(2);
    p->sequences=ms.GetDim(0)/4; p->works=a->GetStorageShape().GetDim(0);
    const auto width=std::max(p->keyDim,p->valueDim);
    p->paddedDim=width<=64?64:width<=128?128:256;
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    // CANN 9 can omit the AIC count from a 950 mixed-kernel context.
    // A resident group uses one cube and two vector cores.
    uint32_t clusters = platform.GetCoreNumAic();
    const bool is950 = platform.GetCurNpuArch() == NpuArch::DAV_3510;
    if (clusters == 0 && is950) {
        clusters = platform.GetCoreNumAiv() / 2;
        if (clusters == 0) {
            auto *device = platform_ascendc::PlatformAscendCManager::GetInstance();
            clusters = device ? device->GetCoreNumAic() : 0;
        }
        clusters = std::max(clusters, 1U);
    }
    const auto chains = uint64_t(p->sequences) * p->heads;
    // Mode 4 events require both AIVs and their AIC to be co-resident.
    // The 950 functional model can advertise 36 groups but dispatch only
    // 32 together. Let Chains iterate the rest on the same resident groups.
    constexpr uint64_t maxResidentGroups950 = 32;
    const uint64_t groups = is950 ? std::min(chains, maxResidentGroups950) : std::max(p->works, chains);
    p->clusters = std::min<uint64_t>(clusters, groups);
    if(!p->clusters) return ge::GRAPH_FAILED;
    try {
        for(uint32_t i=0;i<INPUT_COUNT;++i)
            if(!SetTensor(p->input[i],ctx->GetOptionalInputShape(i),ctx->GetOptionalInputDesc(i)))return ge::GRAPH_FAILED;
        for(uint32_t i=0;i<=DH0;++i)
            if(!SetTensor(p->output[i],ctx->GetOutputShape(i),ctx->GetOutputDesc(i)))return ge::GRAPH_FAILED;
        p->output[DALOG] = p->input[ALOG];
        p->output[DBIAS] = p->input[BIAS];
        auto *sizes=ctx->GetWorkspaceSizes(1);
        if(!sizes) return ge::GRAPH_FAILED;
        sizes[0]=plus(platform.GetLibApiWorkSpaceSize(),workspace(*p,1));
    } catch(const std::overflow_error &) { return ge::GRAPH_FAILED; }
    ctx->SetBlockDim(p->clusters);
    ctx->SetTilingKey(0);
    ctx->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}
struct CompileInfo {};
ge::graphStatus Prepare(gert::TilingParseContext *) {
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_OPTILING(ChunkGdn2Bwd).Tiling(Tile).TilingParse<CompileInfo>(Prepare);
} // namespace optiling
