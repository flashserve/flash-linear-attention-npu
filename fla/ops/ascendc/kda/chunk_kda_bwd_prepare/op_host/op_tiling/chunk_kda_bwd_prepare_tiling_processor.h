/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_BWD_PREPARE_TILING_PROCESSOR_H
#define CHUNK_KDA_BWD_PREPARE_TILING_PROCESSOR_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "../chunk_kda_bwd_prepare_validation.h"
#include "../../op_kernel/chunk_kda_bwd_prepare_struct.h"

namespace optiling {

enum class KdaBwdPrepareDataType : int32_t {
    BF16 = 0,
    OTHER = 99,
};

struct KdaBwdPrepareDims {
    size_t rank = 0;
    int64_t dims[6] = {0, 0, 0, 0, 0, 0};

    size_t GetDimNum() const { return rank; }
    int64_t GetDim(size_t i) const { return i < rank ? dims[i] : 0; }

    static KdaBwdPrepareDims Make1D(int64_t d0) { return KdaBwdPrepareDims{1, {d0, 0, 0, 0, 0, 0}}; }
    static KdaBwdPrepareDims Make3D(int64_t d0, int64_t d1, int64_t d2)
    {
        return KdaBwdPrepareDims{3, {d0, d1, d2, 0, 0, 0}};
    }
    static KdaBwdPrepareDims Make4D(int64_t d0, int64_t d1, int64_t d2, int64_t d3)
    {
        return KdaBwdPrepareDims{4, {d0, d1, d2, d3, 0, 0}};
    }
    static KdaBwdPrepareDims Make5D(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4)
    {
        return KdaBwdPrepareDims{5, {d0, d1, d2, d3, d4, 0}};
    }
};

struct ChunkKdaBwdPrepareTilingContext {
    const char *nodeName = "ChunkKdaBwdPrepare";
    const KdaBwdPrepareDims *aqkShape = nullptr;
    const KdaBwdPrepareDims *vNewShape = nullptr;
    const KdaBwdPrepareDims *dOShape = nullptr;
    const KdaBwdPrepareDims *hShape = nullptr;
    const KdaBwdPrepareDims *cuSeqlensShape = nullptr;
    const KdaBwdPrepareDims *chunkIndicesShape = nullptr;
    KdaBwdPrepareDataType aqkDataType = KdaBwdPrepareDataType::BF16;
    KdaBwdPrepareDataType vNewDataType = KdaBwdPrepareDataType::BF16;
    KdaBwdPrepareDataType dODataType = KdaBwdPrepareDataType::BF16;
    KdaBwdPrepareDataType hDataType = KdaBwdPrepareDataType::BF16;
    double scale = 1.0;
    int64_t chunkSize = 64;
    bool stateVFirst = false;
    const char *layout = "BNSD";
    uint32_t aicCoreNum = 0;
    size_t sysWorkspaceSize = 0;
    bool isA5 = false;
    bool doTokenMajor = false;
    bool isA6 = false;
};

class ChunkKdaBwdPrepareTilingProcessor {
public:
    ChunkKdaBwdPrepareTilingProcessor(ChunkKdaBwdPrepareTilingContext &ctx,
                                      KDA::ChunkKdaBwdPrepareTilingData &tiling)
        : ctx_(ctx), tiling_(tiling) {}

    bool Process()
    {
        if (!ctx_.aqkShape || !ctx_.vNewShape || !ctx_.dOShape || !ctx_.hShape) {
            return Fail("required input shape is null");
        }
        if (ctx_.aqkDataType != KdaBwdPrepareDataType::BF16 ||
            ctx_.vNewDataType != KdaBwdPrepareDataType::BF16 ||
            ctx_.dODataType != KdaBwdPrepareDataType::BF16 ||
            ctx_.hDataType != KdaBwdPrepareDataType::BF16) {
            return Fail("aqk,v_new,d_o,h must all be bfloat16");
        }
        if (ctx_.chunkSize != 64) {
            return Fail("chunkSize must be 64");
        }
        if (!std::isfinite(ctx_.scale) || !std::isfinite(static_cast<float>(ctx_.scale))) {
            return Fail("scale must be a finite float32 value");
        }
        if (!KDA::ParseLayout(ctx_.layout, tiling_.inputLayout)) {
            return Fail("layout must be one of BNSD, BSND, NTD or TND");
        }
        const bool rank3 = KDA::Rank3Layout(tiling_.inputLayout);
        const bool variable = ctx_.cuSeqlensShape != nullptr;
        if ((ctx_.chunkIndicesShape != nullptr) != variable) {
            return Fail("cu_seqlens and chunk_indices must appear together");
        }
        const auto &vNewShape = *ctx_.vNewShape;
        const auto &dOShape = *ctx_.dOShape;
        const size_t rank = vNewShape.GetDimNum();
        const size_t base = rank == 3 ? 0 : 1;
        const bool transposedNonSquare =
            (rank == 3 || rank == 4) && dOShape.GetDimNum() == rank &&
            (base == 0 || dOShape.GetDim(0) == vNewShape.GetDim(0)) &&
            dOShape.GetDim(base) == vNewShape.GetDim(base + 1) &&
            dOShape.GetDim(base + 1) == vNewShape.GetDim(base) &&
            dOShape.GetDim(base + 2) == vNewShape.GetDim(base + 2) &&
            vNewShape.GetDim(base) != vNewShape.GetDim(base + 1);
        ctx_.doTokenMajor = ctx_.isA5 && transposedNonSquare &&
            ((tiling_.inputLayout == KDA::BNSD && !variable) ||
             (tiling_.inputLayout == KDA::NTD && variable));
        KDA::TokenShape a, v, o;
        if (!KDA::ParseTokenShape(*ctx_.aqkShape, tiling_.inputLayout, a) ||
            !KDA::ParseTokenShape(vNewShape, tiling_.inputLayout, v)) {
            return Fail("aqk/v_new rank or layout parse failed");
        }
        if (ctx_.doTokenMajor) {
            o = v;
        } else if (!KDA::ParseTokenShape(dOShape, tiling_.inputLayout, o)) {
            return Fail("d_o rank or layout parse failed");
        }
        if (a.D != 64 || v.D != 128 || o.D != 128 || a.B != v.B || a.B != o.B ||
            a.H != v.H || a.H != o.H || a.T != v.T || a.T != o.T) {
            return Fail("token dims mismatch");
        }
        if (variable && a.B != 1) {
            return Fail("variable-length inputs require B=1");
        }
        if (ctx_.isA5 && (KDA::SequenceMajorLayout(tiling_.inputLayout) || variable != rank3)) {
            return Fail("A5 supports fixed BNSD or variable NTD only");
        }
        if (ctx_.isA5 && (KDA::SequenceMajorLayout(tiling_.inputLayout) || ctx_.doTokenMajor) &&
            a.H > static_cast<int64_t>(std::numeric_limits<uint32_t>::max() / 128)) {
            return Fail("token row stride exceeds uint32 range on A5");
        }
        const auto &h = *ctx_.hShape;
        if (h.GetDimNum() != (rank3 ? 4U : 5U)) {
            return Fail("h rank mismatch");
        }
        tiling_.B = a.B;
        tiling_.NV = a.H;
        tiling_.T = a.T;
        tiling_.K = 128;
        tiling_.V = 128;
        tiling_.chunkSize = 64;
        tiling_.isVariable = variable ? 1U : 0U;
        tiling_.stateVFirst = ctx_.stateVFirst ? 1U : 0U;
        tiling_.scale = static_cast<float>(ctx_.scale);
        tiling_.denseChunkNum = variable ? 0 : (a.T + 63) / 64;
        const int64_t chunks = h.GetDim(rank3 ? 0 : 1);
        const size_t stateBase = rank3 ? 1 : 2;
        if (chunks <= 0 || h.GetDim(stateBase) != a.H ||
            h.GetDim(stateBase + 1) != 128 || h.GetDim(stateBase + 2) != 128 ||
            (!rank3 && h.GetDim(0) != a.B) ||
            (!variable && chunks != tiling_.denseChunkNum)) {
            return Fail("h state shape must match chunk schedule");
        }
        if (chunks > std::numeric_limits<int64_t>::max() / a.B) {
            return Fail("chunk count overflow");
        }
        tiling_.totalChunkNum = chunks * a.B;
        tiling_.seqNum = a.B;
        if (variable) {
            const auto &cu = *ctx_.cuSeqlensShape;
            const auto &indices = *ctx_.chunkIndicesShape;
            if (cu.GetDimNum() != 1 || indices.GetDimNum() != 1 ||
                cu.GetDim(0) < 2 ||
                chunks > std::numeric_limits<int64_t>::max() / 2 ||
                indices.GetDim(0) != 2 * chunks) {
                return Fail("cu_seqlens/chunk_indices mismatch");
            }
            tiling_.seqNum = cu.GetDim(0) - 1;
        }
        tiling_.chunkTaskNum = tiling_.totalChunkNum;
        tiling_.headWindowNum = ctx_.isA6 ? a.H : a.H / 4 + (a.H % 4 != 0);
        if (tiling_.chunkTaskNum > std::numeric_limits<int64_t>::max() / tiling_.headWindowNum ||
            tiling_.totalChunkNum > std::numeric_limits<int64_t>::max() / a.H / (128 * 128 * 2)) {
            return Fail("tiling task count overflow");
        }
        tiling_.workTaskNum = tiling_.chunkTaskNum * tiling_.headWindowNum;
        if (ctx_.aicCoreNum == 0) {
            return Fail("platform must report at least one AIC core");
        }
        blockDim_ = static_cast<uint32_t>(std::min<int64_t>(ctx_.aicCoreNum, tiling_.workTaskNum));
        const size_t scratchSize = (ctx_.isA5 || ctx_.isA6) ? 0 : static_cast<size_t>(blockDim_) * 65536;
        workspaceSize_ = ctx_.sysWorkspaceSize + scratchSize;
        return true;
    }

    uint32_t GetBlockDim() const { return blockDim_; }
    size_t GetWorkspaceSize() const { return workspaceSize_; }
    bool GetDoTokenMajor() const { return ctx_.doTokenMajor; }
    const std::string &GetErrorMessage() const { return errorMsg_; }

private:
    bool Fail(const std::string &msg)
    {
        errorMsg_ = msg;
        return false;
    }

    ChunkKdaBwdPrepareTilingContext &ctx_;
    KDA::ChunkKdaBwdPrepareTilingData &tiling_;
    uint32_t blockDim_ = 0;
    size_t workspaceSize_ = 0;
    std::string errorMsg_;
};

struct ChunkKdaBwdPreparePlan {
    KDA::ChunkKdaBwdPrepareTilingData tiling{};
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    bool doTokenMajor = false;
};

inline bool BuildChunkKdaBwdPreparePlan(
    int64_t B, int64_t H, int64_t T, int64_t chunks,
    double scale, int64_t chunkSize, bool stateVFirst, const char *layout,
    bool isVariable, int64_t cuSeqlensLen, int64_t chunkIndicesLen,
    uint32_t aicCoreNum, size_t sysWorkspaceSize, bool isA5, bool isA6,
    ChunkKdaBwdPreparePlan &plan,
    bool doTokenMajorInput = false)
{
    uint32_t layoutCode = KDA::BNSD;
    if (!KDA::ParseLayout(layout, layoutCode)) {
        return false;
    }
    const bool rank3 = KDA::Rank3Layout(layoutCode);
    const bool seq = KDA::SequenceMajorLayout(layoutCode);
    auto makeTok = [&](int64_t D, bool tm) {
        if (rank3) {
            return tm ? KdaBwdPrepareDims::Make3D(T, H, D) : KdaBwdPrepareDims::Make3D(H, T, D);
        }
        return tm ? KdaBwdPrepareDims::Make4D(B, T, H, D) : KdaBwdPrepareDims::Make4D(B, H, T, D);
    };
    KdaBwdPrepareDims aqkDims = makeTok(64, seq);
    KdaBwdPrepareDims vNewDims = makeTok(128, seq);
    KdaBwdPrepareDims dODims = makeTok(128, doTokenMajorInput || seq);
    KdaBwdPrepareDims hDims = rank3
        ? KdaBwdPrepareDims::Make4D(chunks, H, 128, 128)
        : KdaBwdPrepareDims::Make5D(B, chunks, H, 128, 128);
    KdaBwdPrepareDims cuDims = KdaBwdPrepareDims::Make1D(cuSeqlensLen);
    KdaBwdPrepareDims idxDims = KdaBwdPrepareDims::Make1D(chunkIndicesLen);

    ChunkKdaBwdPrepareTilingContext ctx{};
    ctx.aqkShape = &aqkDims;
    ctx.vNewShape = &vNewDims;
    ctx.dOShape = &dODims;
    ctx.hShape = &hDims;
    ctx.cuSeqlensShape = isVariable ? &cuDims : nullptr;
    ctx.chunkIndicesShape = isVariable ? &idxDims : nullptr;
    ctx.scale = scale;
    ctx.chunkSize = chunkSize;
    ctx.stateVFirst = stateVFirst;
    ctx.layout = layout;
    ctx.aicCoreNum = aicCoreNum;
    ctx.sysWorkspaceSize = sysWorkspaceSize;
    ctx.isA5 = isA5;
    ctx.isA6 = isA6;

    plan = {};
    ChunkKdaBwdPrepareTilingProcessor proc(ctx, plan.tiling);
    if (!proc.Process()) {
        return false;
    }
    plan.blockDim = proc.GetBlockDim();
    plan.workspaceSize = proc.GetWorkspaceSize();
    plan.doTokenMajor = proc.GetDoTokenMajor();
    return true;
}

} // namespace optiling

#endif // CHUNK_KDA_BWD_PREPARE_TILING_PROCESSOR_H
