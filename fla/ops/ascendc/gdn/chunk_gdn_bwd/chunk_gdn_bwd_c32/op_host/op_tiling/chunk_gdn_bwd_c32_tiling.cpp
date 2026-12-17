// Copyright (c) 2026 Tianjin University, Ltd.
// Licensed under the BSD 3-Clause License.
#include <algorithm>
#include <cmath>
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "../../op_kernel/chunk_gdn_bwd_c32_struct.h"

namespace optiling {
namespace {
struct C32CompileInfo {};
ge::graphStatus TileC32(gert::TilingContext *ctx)
{
    if (!ctx || !ctx->GetAttrs() || !ctx->GetPlatformInfo()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("ChunkGdnBwdC32", "tiling context",
                                                "context, attributes and platform must be present");
        return ge::GRAPH_FAILED;
    }
    auto *meta = ctx->GetTilingData<ChunkGdnBwdC32Tiling>();
    auto *work = ctx->GetWorkspaceSizes(1);
    const auto *scale = ctx->GetAttrs()->GetAttrPointer<double>(0);
    if (!meta || !work) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("ChunkGdnBwdC32", "tiling",
                                                "tiling data and workspace size slot are required");
        return ge::GRAPH_FAILED;
    }
    if (!scale || !std::isfinite(*scale)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("ChunkGdnBwdC32", "scale",
                                              scale ? std::to_string(*scale) : "null", "expected finite scale");
        return ge::GRAPH_FAILED;
    }
    for (int i = 0; i < 9; ++i) {
        if (!ctx->GetInputShape(i) || !ctx->GetInputDesc(i) ||
            ctx->GetInputDesc(i)->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("ChunkGdnBwdC32", "input", "requires nine FP32 tensors");
            return ge::GRAPH_FAILED;
        }
    }
    const auto &q = ctx->GetInputShape(0)->GetStorageShape();
    const auto &v = ctx->GetInputShape(2)->GetStorageShape();
    if (q.GetDimNum() != 4 || v.GetDimNum() != 4 || q.GetDim(3) != 32 || v.GetDim(3) != 32 ||
        q.GetDim(0) <= 0 || q.GetDim(1) <= 0 || q.GetDim(2) <= 0 || q.GetDim(2) > UINT32_MAX ||
        v.GetDim(0) != q.GetDim(0) || q.GetDim(2) != v.GetDim(2) || v.GetDim(1) <= 0 ||
        v.GetDim(1) % q.GetDim(1) || v.GetDim(1) / q.GetDim(1) > 16 ||
        q.GetDim(0) > UINT32_MAX / v.GetDim(1)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("ChunkGdnBwdC32", "q,v", "expected BNSD, D=32 and G in [1,16]");
        return ge::GRAPH_FAILED;
    }
    const auto &a = ctx->GetInputShape(5)->GetStorageShape();
    if (a.GetDimNum() != 4 || (a.GetDim(3) != 16 && a.GetDim(3) != 32)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("ChunkGdnBwdC32", "A", "expected [B,Hv,T,16 or 32]");
        return ge::GRAPH_FAILED;
    }
    meta->chunkSize = a.GetDim(3);
    const auto values = v.GetShapeSize();
    const auto states = v.GetDim(0) * v.GetDim(1) * 1024;
    const int64_t sizes[] = {q.GetShapeSize(), q.GetShapeSize(), values, values/32, values/32, values/32 * meta->chunkSize, values,
                              states, states};
    for (int i = 1; i < 9; ++i) {
        const auto size = ctx->GetInputShape(i)->GetStorageShape().GetShapeSize();
        if (size != sizes[i] && !(i >= 7 && size == 1)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("ChunkGdnBwdC32", "input elements", std::to_string(size),
                                                  std::to_string(sizes[i]));
            return ge::GRAPH_FAILED;
        }
    }
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    if (platform.GetCoreNumAic() == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("ChunkGdnBwdC32", "Cube cores", "0", "requires at least one Cube core");
        return ge::GRAPH_FAILED;
    }
    meta->tasks = q.GetDim(0) * q.GetDim(1);
    meta->tokens = q.GetDim(2);
    meta->group = v.GetDim(1) / q.GetDim(1);
    meta->cores = std::min<uint32_t>(platform.GetCoreNumAic(), meta->tasks);
    meta->scale = static_cast<float>(*scale);
    meta->hasInitial = ctx->GetInputShape(7)->GetStorageShape().GetShapeSize() != 1;
    meta->hasDht = ctx->GetInputShape(8)->GetStorageShape().GetShapeSize() != 1;
    // Keep only chunk boundaries and innovations, reusing the same arena across heads.
    const uint64_t chunks = (static_cast<uint64_t>(meta->tokens) + meta->chunkSize - 1) / meta->chunkSize;
    work[0] = platform.GetLibApiWorkSpaceSize() +
        meta->cores * (GDN_BWD32_TILES + 2 * chunks) * GDN_BWD32_TILE_BYTES;
    // Limit the parallel path to full tiles and bound its five panels per chunk.
    if (meta->group == 1 && meta->tasks <= 4 && meta->tokens >= 4096 && meta->tokens % meta->chunkSize == 0 &&
        chunks * meta->tasks <= 16384 && platform.GetCoreNumAic() >= 4 * meta->tasks) {
        meta->cores = platform.GetCoreNumAic();
        work[0] = platform.GetLibApiWorkSpaceSize() + GDN_BWD32_TILE_BYTES *
            (GDN_BWD32_TILES * meta->cores + meta->tasks * (5 * chunks + 2));
    }
    ctx->SetBlockDim(meta->cores);
    ctx->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
}
IMPL_OP_OPTILING(ChunkGdnBwdC32).Tiling(TileC32)
    .TilingParse<C32CompileInfo>([](gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; });
}
