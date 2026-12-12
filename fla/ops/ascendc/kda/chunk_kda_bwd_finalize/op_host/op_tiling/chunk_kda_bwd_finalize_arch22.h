#ifndef KDA_FINALIZE_ARCH22_HOST_H
#define KDA_FINALIZE_ARCH22_HOST_H

#include <cstring>
#include <limits>
#include "../../op_kernel/arch22/chunk_kda_bwd_finalize_common.h"

namespace optiling {
inline ge::graphStatus TilingFinalizeArch22(
    gert::TilingContext *context, const ChunkKdaBwdFinalizeTilingContext &ctx,
    const KDA::ChunkKdaBwdFinalizeTilingData &shape)
{
    using namespace KDA::Arch22;
    auto fail = [&]() { return ge::GRAPH_FAILED; };
    if (shape.NQ != shape.NV) {
        auto *g = context->GetTilingData<GvaTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, g);
        *g = {};
        auto &t = g->base;
        t.batch=shape.B; t.heads=shape.NV; t.tokens=shape.T; t.chunks=shape.totalChunkNum;
        g->qkHeads=shape.NQ; g->headRatio=shape.NV/shape.NQ;
        const uint64_t tasks = static_cast<uint64_t>(shape.NQ)*t.chunks;
        t.usedCoreNum=static_cast<uint32_t>(std::min<uint64_t>(ctx.aicCoreNum,tasks));
        if (!t.usedCoreNum) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(ctx.nodeName, "aicCoreNum,groupTaskCount,usedCoreNum",
                std::to_string(ctx.aicCoreNum) + "," + std::to_string(tasks) + ",0",
                "GVA_ZERO_CORES: requires nonzero platform AIC count and group tasks");
            return ge::GRAPH_FAILED;
        }
        t.isVariable=shape.isVariable; t.outputTokenMajor=shape.outputTokenMajor;
        t.hasQkL2Norm=shape.hasQkL2Norm; t.betaMode=shape.betaMode;
        t.qkTokenMajor=shape.qkTokenMajor; t.vTokenMajor=shape.vTokenMajor;
        t.rawTokenMajor=shape.rawTokenMajor; t.gateOutputTokenMajor=shape.gateOutputTokenMajor;
        t.scale=static_cast<float>(ctx.scale); t.lowerBound=static_cast<float>(ctx.lowerBound);
        g->accumOffset=static_cast<uint64_t>(t.usedCoreNum)*WS_CORE_BYTES;
        t.partialOffset=g->accumOffset+static_cast<uint64_t>(t.usedCoreNum)*GVA_ACCUM_BYTES;
        const uint64_t limit = static_cast<uint64_t>(INT64_MAX);
        const unsigned __int128 required = static_cast<unsigned __int128>(ctx.sysWorkspaceSize) +
            t.partialOffset + static_cast<unsigned __int128>(t.chunks)*t.heads*PARTIAL_FLOATS*sizeof(float);
        if (required > limit) {
            // Decimal conversion preserves the exact required size even beyond uint64_t.
            auto n = required;
            std::string bytes;
            do { bytes.insert(bytes.begin(), static_cast<char>('0' + n % 10)); n /= 10; } while (n);
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(ctx.nodeName, "workspaceBytes,workspaceLimitBytes",
                bytes + "," + std::to_string(limit), "GVA_WORKSPACE_OVERFLOW: required bytes exceed supported limit");
            return ge::GRAPH_FAILED;
        }
        const uint64_t partialBytes=static_cast<uint64_t>(t.chunks)*t.heads*PARTIAL_FLOATS*sizeof(float);
        context->SetTilingKey(GVA_TILING_KEY);
        context->GetRawTilingData()->SetDataSize(sizeof(GvaTilingData));
        context->SetBlockDim(t.usedCoreNum); context->SetScheduleMode(1);
        context->GetWorkspaceSizes(1)[0]=ctx.sysWorkspaceSize+t.partialOffset+partialBytes;
        return ge::GRAPH_SUCCESS;
    }
    auto *t = context->GetTilingData<FinalizeTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, t);
    *t = {};
    t->batch = shape.B;
    t->heads = shape.NV;
    t->tokens = shape.T;
    t->chunks = shape.totalChunkNum;
    const uint64_t maxBytes = static_cast<uint64_t>(INT64_MAX) - ctx.sysWorkspaceSize;
    if (static_cast<uint64_t>(t->chunks) > maxBytes / t->heads / (PARTIAL_FLOATS * sizeof(float))) return fail();
    const uint64_t work = static_cast<uint64_t>(t->chunks) * ((t->heads + 1) / HEADS_PER_WORK);
    t->usedCoreNum = static_cast<uint32_t>(std::min<uint64_t>(ctx.aicCoreNum, work));
    if (!t->usedCoreNum) return fail();
    t->isVariable = shape.isVariable;
    t->outputTokenMajor = shape.outputTokenMajor;
    t->hasQkL2Norm = ctx.qRstd != nullptr;
    t->betaMode = shape.betaMode;
    t->qkTokenMajor = shape.qkTokenMajor;
    t->vTokenMajor = shape.vTokenMajor;
    t->rawTokenMajor = shape.rawTokenMajor;
    t->gateOutputTokenMajor = shape.gateOutputTokenMajor;

    t->scale = static_cast<float>(ctx.scale);
    t->lowerBound = static_cast<float>(ctx.lowerBound);
    t->partialOffset = static_cast<uint64_t>(t->usedCoreNum) * WS_CORE_BYTES;
    const uint64_t partialBytes = static_cast<uint64_t>(t->chunks) * t->heads * PARTIAL_FLOATS * sizeof(float);
    if (partialBytes > maxBytes - t->partialOffset) return fail();
    context->SetTilingKey(t->hasQkL2Norm ? 102 : 101);
    context->SetBlockDim(t->usedCoreNum);
    context->SetScheduleMode(1);
    context->GetWorkspaceSizes(1)[0] = ctx.sysWorkspaceSize + t->partialOffset + partialBytes;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
#endif
