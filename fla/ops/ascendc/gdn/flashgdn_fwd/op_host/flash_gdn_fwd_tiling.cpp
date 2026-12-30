// SPDX-License-Identifier: BSD-3-Clause
#include <initializer_list>
#include <string>
#include "securec.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "err/ops_err.h"
#include "flash_gdn_fwd_plan.h"
#include "../op_kernel/flashgdn_fwd_tiling_key.h"
#include "opdev/platform.h"
namespace optiling {
namespace {
struct FlashGdnFwdCompileInfo {};

const gert::Shape &LogicalShape(const gert::StorageShape &shape)
{
    const auto &origin = shape.GetOriginShape();
    const auto &storage = shape.GetStorageShape();
    return origin.GetDimNum() >= storage.GetDimNum() ? origin : storage;
}

bool HasShape(const gert::StorageShape *shape, std::initializer_list<int64_t> dims)
{
    if (!shape) return false;
    const auto &logical = LogicalShape(*shape);
    if (logical.GetDimNum() != dims.size()) return false;
    size_t axis = 0;
    for (int64_t dim : dims) {
        if (logical.GetDim(axis++) != dim) return false;
    }
    return true;
}

const gert::StorageShape *OptionalShape(gert::TilingContext *ctx, size_t slot)
{
    const auto *shape = ctx->GetOptionalInputShape(slot);
    if (!shape) return nullptr;
    const auto &dims = LogicalShape(*shape);
    return !dims.GetDimNum() || (dims.GetDimNum() == 1 && dims.GetDim(0) == 0) ? nullptr : shape;
}

bool CheckFeatureOutputs(gert::TilingContext *ctx, const FlashGdn::FlashGdnFwdTilingData &t)
{
    using namespace FlashGdn::Features;
    const int64_t b = t.batch, hv = t.valueHeads, hk = t.keyHeads, tokens = t.tokens;
    const int64_t nt = t.chunks, chunk = FlashGdn::kChunkSize;
    auto check = [ctx](size_t slot, bool enabled, ge::DataType type, std::initializer_list<int64_t> dims) {
        const auto *desc = ctx->GetOutputDesc(slot);
        const auto *shape = ctx->GetOutputShape(slot);
        return desc && desc->GetDataType() == type &&
            (enabled ? HasShape(shape, dims) : HasShape(shape, {1}));
    };
    const bool keep = t.features & kKeep;
    const bool hats = keep && (t.features & kNorm);
    return check(0, true, ge::DT_BF16, {b, tokens, hv, 128}) &&
           check(1, !(t.features & kNoFinal), t.features & kBf16State ? ge::DT_BF16 : ge::DT_FLOAT,
                 {static_cast<int64_t>(t.sequenceCount), hv, 128, 128}) &&
           check(2, keep, ge::DT_FLOAT, {b, tokens, hv}) &&
           check(3, keep, ge::DT_BF16, {b, hv, tokens, chunk}) &&
           check(4, t.features & kSigmoid, ge::DT_FLOAT, {b, tokens, hv}) &&
           check(5, t.features & kHistory, ge::DT_BF16, {b, nt, hv, 128, 128}) &&
           check(6, hats, ge::DT_BF16, {b, tokens, hk, 128}) &&
           check(7, hats, ge::DT_BF16, {b, tokens, hk, 128}) &&
           check(8, hats, ge::DT_FLOAT, {b, hk, tokens}) && check(9, hats, ge::DT_FLOAT, {b, hk, tokens});
}

ge::graphStatus Parse(gert::TilingParseContext *ctx)
{
    (void)ctx;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext *ctx)
{
    if (!ctx) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("FlashGdnFwd", "context", "must not be nullptr");
        return ge::GRAPH_FAILED;
    }
    if (!ctx->GetPlatformInfo() || !ctx->GetAttrs()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ctx->GetNodeName(), "platform/attrs",
                "platform and attrs must both be available");
        return ge::GRAPH_FAILED;
    }
    const auto *qs = ctx->GetInputShape(0), *vs = ctx->GetInputShape(2);
    if (!qs || !vs || LogicalShape(*qs).GetDimNum() != 4 || LogicalShape(*vs).GetDimNum() != 4) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(ctx->GetNodeName(), "q,v",
                (qs ? std::to_string(LogicalShape(*qs).GetDimNum()) : "missing") + "," +
                (vs ? std::to_string(LogicalShape(*vs).GetDimNum()) : "missing"),
                "expected two rank-4 head-major descriptors [B,H,T,128]");
        return ge::GRAPH_FAILED;
    }
    // L0 的逻辑形状固定为 BHTD；原始存储方向由 token_major_mask 逐输入指示。
    const auto &q = LogicalShape(*qs), &v = LogicalShape(*vs);
    const int64_t b = q.GetDim(0), tokens = q.GetDim(2), hk = q.GetDim(1), hv = v.GetDim(1);
    using namespace FlashGdn::Features;
    const auto *cu = OptionalShape(ctx, 5);
    const auto *initial = OptionalShape(ctx, 6);
    const auto *indices = OptionalShape(ctx, 7);
    const auto *aLog = OptionalShape(ctx, 8);
    const auto *dtBias = OptionalShape(ctx, 9);
    const auto *chunkAttr = ctx->GetAttrs()->GetAttrPointer<int64_t>(4);
    const auto *flagsAttr = ctx->GetAttrs()->GetAttrPointer<int64_t>(5);
    const int64_t chunk = chunkAttr ? *chunkAttr : 32;
    const uint64_t flags = flagsAttr ? static_cast<uint64_t>(*flagsAttr) : 0;
    if ((flags & ~kAll) || chunk != FlashGdn::kChunkSize ||
        ((flags & kAllowNeg) && !(flags & kSigmoid)) || ((flags & kBf16State) && !initial) ||
        ((flags & kGate) ? !HasShape(aLog, {hv}) : aLog != nullptr) ||
        ((flags & kBias) ? !HasShape(dtBias, {hv}) : dtBias != nullptr)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(ctx->GetNodeName(), "chunk_size,features",
                std::to_string(chunk) + "," + std::to_string(flags),
                "expected BT32, valid feature bits, compatible state and gate inputs of shape [Hv]");
        return ge::GRAPH_FAILED;
    }
    if ((cu != nullptr) != (indices != nullptr) ||
        (cu && (LogicalShape(*cu).GetDimNum() != 1 || LogicalShape(*cu).GetDim(0) < 2 || b != 1)) ||
        (indices && LogicalShape(*indices).GetDimNum() != 1)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ctx->GetNodeName(), "cu_seqlens/chunk_indices",
                "packed input requires B=1, cu[N+1] and flat int64 chunk metadata");
        return ge::GRAPH_FAILED;
    }
    const int64_t n = cu ? LogicalShape(*cu).GetDim(0) - 1 : b;
    const int64_t bases = cu && (flags & kHistory) ? n : 0;
    const int64_t indexSize = indices ? LogicalShape(*indices).GetDim(0) : 0;
    if (indices && (indexSize <= bases || (indexSize - bases) % 2)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ctx->GetNodeName(), "chunk_indices",
                "expected pairs for internal blocks followed by the optional sequence bases");
        return ge::GRAPH_FAILED;
    }
    if (b <= 0 || n <= 0 || tokens <= 0 || hk <= 0 || hv <= 0 || hv % hk || q.GetDim(3) != 128 ||
        !HasShape(ctx->GetInputShape(1), {b, hk, tokens, 128}) ||
        !HasShape(vs, {b, hv, tokens, 128}) || !HasShape(ctx->GetInputShape(3), {b, hv, tokens}) ||
        !HasShape(ctx->GetInputShape(4), {b, hv, tokens}) ||
        (initial && !HasShape(initial, {n, hv, 128, 128}))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ctx->GetNodeName(), "q/k/v/g/beta/output",
                "head-major shapes must match positive B/N/T/Hk/Hv, K=V=128 and Hv divisible by Hk");
        return ge::GRAPH_FAILED;
    }
    for (size_t input = 0; input < 10; ++input) {
        if (input >= 5 && !OptionalShape(ctx, input)) continue;
        const auto *desc = input < 5 ? ctx->GetInputDesc(input) : ctx->GetOptionalInputDesc(input);
        const auto expected = (input < 3 || (input == 6 && (flags & kBf16State))) ? ge::DT_BF16 :
            ((input == 5 || input == 7) ? ge::DT_INT64 : ge::DT_FLOAT);
        if (!desc || desc->GetDataType() != expected) {
            OP_LOGE_FOR_INVALID_DTYPE(ctx->GetNodeName(), "input[" + std::to_string(input) + "]",
                    desc ? std::to_string(desc->GetDataType()) : "missing", std::to_string(expected));
            return ge::GRAPH_FAILED;
        }
    }
    const auto *seqChunks = ctx->GetAttrs()->GetListInt(1);
    const size_t seqCount = seqChunks ? seqChunks->GetSize() : 0;
    if ((cu && seqCount != static_cast<uint64_t>(n)) || (!cu && seqCount != 0)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx->GetNodeName(), "seq_chunk_counts",
                std::to_string(seqCount),
                "packed input requires N entries and dense input requires an empty list");
        return ge::GRAPH_FAILED;
    }
    auto *scale=ctx->GetAttrs()->GetAttrPointer<float>(0);
    if (!scale || !std::isfinite(*scale)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx->GetNodeName(), "scale",
                scale ? std::to_string(*scale) : "missing",
                "scale must point to a finite FP32 value");
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC plat(ctx->GetPlatformInfo());
    FlashGdn::FlashGdnFwdTilingData t{};
    const uint64_t sys=plat.GetLibApiWorkSpaceSize();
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
    const auto *mask = ctx->GetAttrs()->GetAttrPointer<int64_t>(2);
    if (!flashgdn_detail::BuildPlan(t,b,tokens,n,hk,hv,cu!=nullptr,initial!=nullptr,
                                   *scale,cubes,vectors,sys,
                                   seqChunks ? seqChunks->GetData() : nullptr, static_cast<int64_t>(seqCount),
                                   static_cast<uint64_t>((indexSize - bases) / 2),
                                   mask ? static_cast<uint64_t>(*mask) : 0, chunk, flags)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ctx->GetNodeName(), "tiling",
                "BuildPlan: B,T,N,Hk,Hv=" + std::to_string(b) + "," + std::to_string(tokens) + "," +
                std::to_string(n) + "," + std::to_string(hk) + "," + std::to_string(hv) +
                "; mask=" + std::to_string(mask ? *mask : 0) + "; AIC/AIV=" + std::to_string(cubes) + "/" +
                std::to_string(vectors) + "; expected mask 0..31, at least 1 AIC/2 AIV, consistent BT32 counts, "
                "uint32 cursors and representable workspace");
        return ge::GRAPH_FAILED;
    }
    if (cu) {
        const auto *bounds = ctx->GetOptionalInputTensor(5);
        const auto *pairs = ctx->GetOptionalInputTensor(7);
        std::string reason;
        if (!flashgdn_detail::CheckPackedValues(t, bounds ? bounds->GetData<int64_t>() : nullptr,
                                               pairs ? pairs->GetData<int64_t>() : nullptr,
                                               seqChunks->GetData(), reason)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ctx->GetNodeName(), "cu_seqlens/chunk_indices", reason);
            return ge::GRAPH_FAILED;
        }
    }
    if (!CheckFeatureOutputs(ctx, t)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ctx->GetNodeName(), "outputs",
                "output shapes or dtypes disagree with chunk_size, state dtype or requested features");
        return ge::GRAPH_FAILED;
    }
    auto *raw=ctx->GetRawTilingData();
    auto *ws=ctx->GetWorkspaceSizes(1);
    if (!ws || !raw || !raw->GetData() || raw->GetCapacity()<sizeof(t) ||
        memcpy_s(raw->GetData(),raw->GetCapacity(),&t,sizeof(t))!=EOK) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ctx->GetNodeName(), "tiling_buffer",
                "raw tiling data or workspace output is missing or too small");
        return ge::GRAPH_FAILED;
    }
    raw->SetDataSize(sizeof(t)); ws[0]=sys+t.userWorkspaceBytes;
    ctx->SetBlockDim(t.cubeCores);
    using namespace FlashGdn;
    ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>((flags & kKeep) != 0)));
    return ge::GRAPH_SUCCESS;
}
}
IMPL_OP_OPTILING(FlashGdnFwd).Tiling(Tile).TilingParse<FlashGdnFwdCompileInfo>(Parse);
}
