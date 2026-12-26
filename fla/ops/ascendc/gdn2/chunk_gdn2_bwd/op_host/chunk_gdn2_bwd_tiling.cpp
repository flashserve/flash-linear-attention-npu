#include "../op_kernel/gdn2_workspace.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cmath>
#include <initializer_list>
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

bool MatchesShape(const gert::StorageShape *shape, std::initializer_list<int64_t> dims)
{
    if (!shape || shape->GetStorageShape().GetDimNum() != dims.size()) return false;
    size_t index = 0;
    for (const int64_t dim : dims) {
        if (shape->GetStorageShape().GetDim(index++) != dim) return false;
    }
    return true;
}

// Graph launches can enter tiling directly. Validate the complete dense
// contract before computing offsets in the dedicated BF16 kernel.
bool NativeShapes(gert::TilingContext *ctx, const Gdn2::Params &p)
{
    using namespace Gdn2;
    const int64_t batch = p.sequences, heads = p.heads, tokens = p.tokens;
    const int64_t length = tokens / batch, states = p.works / p.heads;
    for (const auto i : {Q, K, V, B, WG, G, DO}) {
        if (!MatchesShape(ctx->GetOptionalInputShape(i), {tokens, heads, 128})) return false;
    }
    for (const auto i : {DQ, DK, DV, DB, DWG, DG}) {
        if (!MatchesShape(ctx->GetOutputShape(i), {tokens, heads, 128})) return false;
    }
    for (const auto i : {H0, DHT}) {
        if (p.input[i].rank && !MatchesShape(ctx->GetOptionalInputShape(i), {batch, heads, 128, 128})) return false;
    }
    if (!MatchesShape(ctx->GetOutputShape(DH0), {batch, heads, 128, 128})) return false;
    if (p.input[ALOG].rank && (!MatchesShape(ctx->GetOptionalInputShape(ALOG), {heads}) ||
                               !MatchesShape(ctx->GetOutputShape(DALOG), {heads}))) return false;
    if (p.input[BIAS].rank && (!MatchesShape(ctx->GetOptionalInputShape(BIAS), {heads * 128}) ||
                               !MatchesShape(ctx->GetOutputShape(DBIAS), {heads * 128}))) return false;
    if (!p.input[SAVED_W].rank && !p.input[SAVED_R].rank && !p.input[SAVED_H].rank) return true;
    return MatchesShape(ctx->GetOptionalInputShape(SAVED_W), {batch, heads, length, 128}) &&
           MatchesShape(ctx->GetOptionalInputShape(SAVED_R), {batch, heads, length, 128}) &&
           MatchesShape(ctx->GetOptionalInputShape(SAVED_H), {states, heads, 128, 128});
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
    const auto *gateDesc = ctx->GetOptionalInputDesc(B);
    const bool native = gateDesc && gateDesc->GetDataType() == ge::DT_BF16;
    if ((!native && matrix.GetDim(1) != p->chunkSize) || matrix.GetDim(2) != p->chunkSize)
        return ge::GRAPH_FAILED;
    p->tokens=qs.GetDim(0); p->heads=qs.GetDim(1); p->keyDim=qs.GetDim(2); p->valueDim=vs.GetDim(2);
    p->sequences=ms.GetDim(0)/4; p->works=a->GetStorageShape().GetDim(0);
    const auto width=std::max(p->keyDim,p->valueDim);
    p->paddedDim=width<=64?64:width<=128?128:256;
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    // CANN 9 can omit core counts on the first custom op in a process.
    // This also happens on A3 if no casts precede the kernel.
    // A resident group uses one cube and two vector cores.
    uint32_t clusters = platform.GetCoreNumAic();
    const bool is950 = platform.GetCurNpuArch() == NpuArch::DAV_3510;
    if (clusters == 0) {
        clusters = platform.GetCoreNumAiv() / 2;
        if (clusters == 0) {
            auto *device = platform_ascendc::PlatformAscendCManager::GetInstance();
            clusters = device ? device->GetCoreNumAic() : 0;
        }
        clusters = std::max(clusters, 1U);
    }
    const auto chains = uint64_t(p->sequences) * p->heads;
    if (native) {
        if (!p->tokens || p->tokens % p->sequences || chains > INT64_MAX) return ge::GRAPH_FAILED;
        const auto length=p->tokens/p->sequences;
        const auto chunks=(length-1)/C+1;
        const auto *aqk=ctx->GetRequiredInputShape(AQK);
        if (!aqk || chunks>UINT32_MAX || chains>INT64_MAX/chunks ||
            matrix.GetDim(0)!=static_cast<int64_t>(chains) || matrix.GetDim(1)!=static_cast<int64_t>(length))
            return ge::GRAPH_FAILED;
        const auto &scores=aqk->GetStorageShape();
        if (scores.GetDimNum()!=3 || scores.GetDim(0)!=matrix.GetDim(0) ||
            scores.GetDim(1)!=matrix.GetDim(1) || scores.GetDim(2)!=C) return ge::GRAPH_FAILED;
        p->works=chains*chunks;
    }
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
        if (native && (is950 || p->keyDim != 128 || p->valueDim != 128 || p->chunkSize != C ||
                       *mode != 4 || !std::isfinite(*scale) || !std::isfinite(*bound) || *bound < -5 ||
                       *bound >= 0 || p->input[QRSTD].rank || p->input[KRSTD].rank ||
                       p->heads > UINT32_MAX / 512 || !NativeShapes(ctx, *p))) return ge::GRAPH_FAILED;
        // Spread independent gradient tiles over all cores when
        // the chain count leaves idle cores in the last wave. Extra scratch
        // for X, Q0, dR and dS is bounded to 1 GiB for long sequences.
        const bool split = !is950 && p->keyDim == 128 && p->valueDim == 128 &&
                           chains % p->clusters != 0 && chains < 2ULL * p->clusters &&
                           (p->works <= (1ULL << 30) / ((4096 + 2 * 8192 + 16384) * sizeof(float)) ||
                            (native && chains <= 96));
        sizes[0]=plus(platform.GetLibApiWorkSpaceSize(),workspace(*p, split ? 0 : 1, native));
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
