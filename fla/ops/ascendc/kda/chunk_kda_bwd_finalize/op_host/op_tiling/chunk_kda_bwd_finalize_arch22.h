#ifndef KDA_FINALIZE_ARCH22_HOST_H
#define KDA_FINALIZE_ARCH22_HOST_H

#include <cstring>
#include <limits>
#include "chunk_kda_bwd_finalize_tiling_processor.h"

namespace optiling {
inline ge::graphStatus TilingFinalizeArch22(
    gert::TilingContext *context, const ChunkKdaBwdFinalizeTilingContext &ctx,
    const KDA::ChunkKdaBwdFinalizeTilingData &shape)
{
    auto *t = context->GetTilingData<KDA::Arch22::FinalizeTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, t);
    uint32_t tilingKey = 101U;
    uint32_t blockDim = 1U;
    size_t workspaceSize = 0;
    if (!BuildChunkKdaBwdFinalizeArch22Tiling(ctx, shape, *t, tilingKey, blockDim, workspaceSize)) {
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(blockDim);
    context->SetScheduleMode(1);
    context->GetWorkspaceSizes(1)[0] = workspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
#endif
