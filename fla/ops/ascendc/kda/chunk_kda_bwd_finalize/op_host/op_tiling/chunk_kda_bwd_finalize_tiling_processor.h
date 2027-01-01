/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_BWD_FINALIZE_TILING_PROCESSOR_H
#define CHUNK_KDA_BWD_FINALIZE_TILING_PROCESSOR_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include "../../op_kernel/chunk_kda_bwd_finalize_struct.h"
#include "../../op_kernel/arch22/chunk_kda_bwd_finalize_common.h"

namespace optiling {

struct KdaFinalizeDims {
    size_t rank = 0;
    int64_t dims[6] = {0, 0, 0, 0, 0, 0};

    size_t GetDimNum() const { return rank; }
    int64_t GetDim(size_t i) const { return i < rank ? dims[i] : 0; }

    static KdaFinalizeDims Make1D(int64_t d0) { return KdaFinalizeDims{1, {d0, 0, 0, 0, 0, 0}}; }
    static KdaFinalizeDims Make2D(int64_t d0, int64_t d1) { return KdaFinalizeDims{2, {d0, d1, 0, 0, 0, 0}}; }
    static KdaFinalizeDims Make3D(int64_t d0, int64_t d1, int64_t d2)
    {
        return KdaFinalizeDims{3, {d0, d1, d2, 0, 0, 0}};
    }
    static KdaFinalizeDims Make4D(int64_t d0, int64_t d1, int64_t d2, int64_t d3)
    {
        return KdaFinalizeDims{4, {d0, d1, d2, d3, 0, 0}};
    }
    static KdaFinalizeDims Make5D(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4)
    {
        return KdaFinalizeDims{5, {d0, d1, d2, d3, d4, 0}};
    }
};

struct ChunkKdaBwdFinalizeTilingContext {
    const char *nodeName = "ChunkKdaBwdFinalize";
    const KdaFinalizeDims *q = nullptr;
    const KdaFinalizeDims *k = nullptr;
    const KdaFinalizeDims *v = nullptr;
    const KdaFinalizeDims *gk = nullptr;
    const KdaFinalizeDims *beta = nullptr;
    const KdaFinalizeDims *akk = nullptr;
    const KdaFinalizeDims *h = nullptr;
    const KdaFinalizeDims *dh = nullptr;
    const KdaFinalizeDims *dvScan = nullptr;
    const KdaFinalizeDims *qRstd = nullptr;
    const KdaFinalizeDims *kRstd = nullptr;
    const KdaFinalizeDims *cuSeqlens = nullptr;
    const KdaFinalizeDims *chunkIndices = nullptr;
    double scale = 1.0;
    double lowerBound = -5.0;
    int64_t chunkSize = 64;
    bool safeGate = true;
    bool useGateInKernel = true;
    bool useExp2 = true;
    bool stateVFirst = false;
    uint32_t aicCoreNum = 0;
    size_t sysWorkspaceSize = 0;
    bool arch92 = false;
};

class ChunkKdaBwdFinalizeTilingProcessor {
public:
    ChunkKdaBwdFinalizeTilingProcessor(
        ChunkKdaBwdFinalizeTilingContext &ctx,
        KDA::ChunkKdaBwdFinalizeTilingData &tiling)
        : ctx_(ctx), tiling_(tiling) {}

    bool Process()
    {
        if (!ctx_.q || !ctx_.k || !ctx_.v || !ctx_.gk || !ctx_.beta ||
            !ctx_.akk || !ctx_.h || !ctx_.dh || !ctx_.dvScan) {
            return Fail("required input shape is null");
        }
        if (ctx_.chunkSize != 64 || !ctx_.safeGate || !ctx_.useGateInKernel ||
            !ctx_.useExp2 || ctx_.stateVFirst) {
            return Fail("Finalize requires chunkSize=64, safe_gate/use_gate/use_exp2=true, state_v_first=false");
        }
        const bool hasRstd = ctx_.qRstd != nullptr || ctx_.kRstd != nullptr;
        if ((ctx_.qRstd == nullptr) != (ctx_.kRstd == nullptr)) {
            return Fail("q_rstd and k_rstd must appear together");
        }
        const bool variable = ctx_.cuSeqlens != nullptr || ctx_.chunkIndices != nullptr;
        if ((ctx_.cuSeqlens == nullptr) != (ctx_.chunkIndices == nullptr)) {
            return Fail("cu_seqlens and chunk_indices must appear together");
        }

        const auto &q = *ctx_.q;
        const auto &k = *ctx_.k;
        const auto &v = *ctx_.v;
        const auto &gk = *ctx_.gk;
        const auto &beta = *ctx_.beta;
        const auto &akk = *ctx_.akk;
        const auto &h = *ctx_.h;
        const auto &dh = *ctx_.dh;
        const size_t tokenRank = q.GetDimNum();
        const size_t scalarRank = tokenRank - 1;
        const size_t stateRank = tokenRank + 1;
        if ((tokenRank != 3 && tokenRank != 4) || k.GetDimNum() != tokenRank ||
            v.GetDimNum() != tokenRank || gk.GetDimNum() != tokenRank ||
            akk.GetDimNum() != tokenRank || beta.GetDimNum() != scalarRank ||
            h.GetDimNum() != stateRank || dh.GetDimNum() != stateRank) {
            return Fail("dense/varlen rank mismatch");
        }

        const size_t base = tokenRank == 3 ? 0 : 1;
        tiling_.B = base == 0 ? 1 : k.GetDim(0);
        tiling_.NQ = q.GetDim(base);
        tiling_.NV = k.GetDim(base);
        tiling_.T = k.GetDim(base + 1);
        tiling_.K = k.GetDim(base + 2);
        tiling_.V = v.GetDim(base + 2);
        if (variable) {
            if (tiling_.B != 1) return Fail("varlen requires B=1");
            tiling_.denseChunkNum = 0;
            tiling_.totalChunkNum = h.GetDim(base);
            const auto &cu = *ctx_.cuSeqlens;
            const auto &indices = *ctx_.chunkIndices;
            if (cu.GetDimNum() != 1 || indices.GetDimNum() != 1 || cu.GetDim(0) < 2 ||
                indices.GetDim(0) != 2 * tiling_.totalChunkNum) {
                return Fail("invalid varlen metadata shape");
            }
            tiling_.seqNum = cu.GetDim(0) - 1;
        } else {
            tiling_.denseChunkNum = h.GetDim(base);
            tiling_.totalChunkNum = tiling_.B * tiling_.denseChunkNum;
            tiling_.seqNum = tiling_.B;
        }
        if (tiling_.B <= 0 || tiling_.NQ != tiling_.NV || tiling_.NV <= 0 ||
            tiling_.T <= 0 || tiling_.K != 128 || tiling_.V != 128 ||
            tiling_.totalChunkNum <= 0) {
            return Fail("Finalize requires NQ=NV, K=V=128 and nonempty tensors");
        }
        const int64_t chunks = variable ? tiling_.totalChunkNum : tiling_.denseChunkNum;
        const auto dvScan = ctx_.dvScan->GetStorageShape();
        tiling_.splitScan = dh.GetDim(base + 3) == 2 * tiling_.V;
        const bool validScan = dvScan.GetDimNum() == tokenRank &&
            dvScan.GetDim(base + 2) == dh.GetDim(base + 3) &&
            (!tiling_.splitScan || ((base == 0 || dvScan.GetDim(0) == tiling_.B) &&
                dvScan.GetDim(base) == tiling_.NV && dvScan.GetDim(base + 1) == tiling_.T));
        const bool validStates = validScan && (base == 0 || (h.GetDim(0) == tiling_.B && dh.GetDim(0) == tiling_.B)) &&
            h.GetDim(base + 1) == tiling_.NV && h.GetDim(base + 2) == tiling_.K &&
            h.GetDim(base + 3) == tiling_.V && dh.GetDim(base) == chunks &&
            dh.GetDim(base + 1) == tiling_.NV && dh.GetDim(base + 2) == tiling_.K &&
            (tiling_.splitScan || dh.GetDim(base + 3) == tiling_.V) &&
            (variable || chunks == (tiling_.T + ctx_.chunkSize - 1) / ctx_.chunkSize);
        if (!validStates) {
            return Fail("expected NT-first h and dh");
        }
        tiling_.chunkTaskNum = tiling_.totalChunkNum;
        tiling_.headWindowNum = ctx_.arch92 ? tiling_.NV : (tiling_.NV + 1) / 2;
        tiling_.workTaskNum = tiling_.headWindowNum * tiling_.chunkTaskNum;
        tiling_.chunkSize = ctx_.chunkSize;
        tiling_.isVariable = variable ? 1U : 0U;
        tiling_.hasQkL2Norm = hasRstd ? 1U : 0U;
        tiling_.safeGate = ctx_.safeGate ? 1U : 0U;
        tiling_.useGateInKernel = ctx_.useGateInKernel ? 1U : 0U;
        tiling_.useExp2 = ctx_.useExp2 ? 1U : 0U;
        tiling_.stateVFirst = ctx_.stateVFirst ? 1U : 0U;
        tiling_.scale = static_cast<float>(ctx_.scale);
        tiling_.lowerBound = static_cast<float>(ctx_.lowerBound);
        blockDim_ = static_cast<uint32_t>(std::min<int64_t>(
            ctx_.aicCoreNum == 0 ? 1U : ctx_.aicCoreNum, tiling_.workTaskNum));
        const size_t slotsPerCore = ctx_.arch92 ? 2U : 4U;
        const size_t slotBytes = static_cast<size_t>(blockDim_) * slotsPerCore * 160U * 1024U;
        const size_t taskHeads = static_cast<size_t>(tiling_.totalChunkNum * tiling_.NV);
        const size_t gateBytes = Align512(taskHeads * 32U);
        const size_t dtBytes = Align512(taskHeads * 128U * sizeof(float));
        tiling_.slotWorkspaceOffset = 0;
        tiling_.gatePartialOffset = slotBytes;
        tiling_.dtBiasPartialOffset = slotBytes + gateBytes;
        workspaceSize_ = ctx_.sysWorkspaceSize + slotBytes + gateBytes + dtBytes;
        tilingKey_ = (variable ? 2U : 1U) + (hasRstd ? 2U : 0U);
        return true;
    }

    uint32_t GetBlockDim() const { return blockDim_; }
    uint32_t GetTilingKey() const { return tilingKey_; }
    size_t GetWorkspaceSize() const { return workspaceSize_; }
    const std::string &GetErrorMessage() const { return errorMsg_; }

private:
    bool Fail(const std::string &msg) { errorMsg_ = msg; return false; }
    static size_t Align512(size_t value) { return (value + 511U) / 512U * 512U; }
    ChunkKdaBwdFinalizeTilingContext &ctx_;
    KDA::ChunkKdaBwdFinalizeTilingData &tiling_;
    uint32_t blockDim_ = 1;
    uint32_t tilingKey_ = 1;
    size_t workspaceSize_ = 0;
    std::string errorMsg_;
};

inline bool BuildChunkKdaBwdFinalizeArch22Tiling(
    const ChunkKdaBwdFinalizeTilingContext &ctx,
    const KDA::ChunkKdaBwdFinalizeTilingData &shape,
    KDA::Arch22::FinalizeTilingData &t,
    uint32_t &tilingKey, uint32_t &blockDim, size_t &workspaceSize)
{
    using namespace KDA::Arch22;
    t = {};
    t.batch = shape.B;
    t.heads = shape.NV;
    t.tokens = shape.T;
    t.chunks = shape.totalChunkNum;
    const uint64_t maxBytes = static_cast<uint64_t>(INT64_MAX) - ctx.sysWorkspaceSize;
    if (static_cast<uint64_t>(t.chunks) > maxBytes / t.heads / (PARTIAL_FLOATS * sizeof(float))) {
        return false;
    }
    const uint64_t work = static_cast<uint64_t>(t.chunks) * ((t.heads + 1) / HEADS_PER_WORK);
    t.usedCoreNum = static_cast<uint32_t>(std::min<uint64_t>(ctx.aicCoreNum, work));
    if (!t.usedCoreNum) {
        return false;
    }
    t.isVariable = shape.isVariable;
    t.outputTokenMajor = shape.outputTokenMajor;
    t.hasQkL2Norm = ctx.qRstd != nullptr ? 1U : 0U;
    t.betaMode = shape.betaMode;
    t.qkTokenMajor = shape.qkTokenMajor;
    t.vTokenMajor = shape.vTokenMajor;
    t.rawTokenMajor = shape.rawTokenMajor;
    t.gateOutputTokenMajor = shape.gateOutputTokenMajor;
    t.scale = static_cast<float>(ctx.scale);
    t.lowerBound = static_cast<float>(ctx.lowerBound);
    t.partialOffset = static_cast<uint64_t>(t.usedCoreNum) * WS_CORE_BYTES;
    const uint64_t partialBytes = static_cast<uint64_t>(t.chunks) * t.heads * PARTIAL_FLOATS * sizeof(float);
    if (partialBytes > maxBytes - t.partialOffset) {
        return false;
    }
    tilingKey = t.hasQkL2Norm ? 102U : 101U;
    blockDim = t.usedCoreNum;
    workspaceSize = ctx.sysWorkspaceSize + t.partialOffset + partialBytes;
    return true;
}

struct ChunkKdaBwdFinalizePlan {
    KDA::ChunkKdaBwdFinalizeTilingData tiling{};
    KDA::Arch22::FinalizeTilingData arch22Tiling{};
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    bool isArch22 = false;
};

inline bool BuildChunkKdaBwdFinalizePlan(
    int64_t B, int64_t H, int64_t T, int64_t chunks,
    double scale, double lowerBound, int64_t chunkSize,
    bool hasQkL2Norm, bool outputTokenMajor,
    bool isVariable, int64_t cuSeqlensLen, int64_t chunkIndicesLen,
    uint32_t aicCoreNum, size_t sysWorkspaceSize,
    bool isArch22, bool isArch92,
    ChunkKdaBwdFinalizePlan &plan,
    uint32_t betaMode = 0)
{
    KdaFinalizeDims tok = isVariable
        ? KdaFinalizeDims::Make3D(H, T, 128) : KdaFinalizeDims::Make4D(B, H, T, 128);
    KdaFinalizeDims akk = isVariable
        ? KdaFinalizeDims::Make3D(H, T, 64) : KdaFinalizeDims::Make4D(B, H, T, 64);
    KdaFinalizeDims sc = isVariable
        ? KdaFinalizeDims::Make2D(H, T) : KdaFinalizeDims::Make3D(B, H, T);
    KdaFinalizeDims st = isVariable
        ? KdaFinalizeDims::Make4D(chunks, H, 128, 128) : KdaFinalizeDims::Make5D(B, chunks, H, 128, 128);
    KdaFinalizeDims cu = KdaFinalizeDims::Make1D(cuSeqlensLen);
    KdaFinalizeDims idx = KdaFinalizeDims::Make1D(chunkIndicesLen);

    ChunkKdaBwdFinalizeTilingContext ctx{};
    ctx.q = &tok; ctx.k = &tok; ctx.v = &tok; ctx.gk = &tok;
    ctx.beta = &sc; ctx.akk = &akk; ctx.h = &st; ctx.dh = &st; ctx.dvScan = &tok;
    ctx.qRstd = hasQkL2Norm ? &sc : nullptr;
    ctx.kRstd = hasQkL2Norm ? &sc : nullptr;
    ctx.cuSeqlens = isVariable ? &cu : nullptr;
    ctx.chunkIndices = isVariable ? &idx : nullptr;
    ctx.scale = scale;
    ctx.lowerBound = lowerBound;
    ctx.chunkSize = chunkSize;
    ctx.aicCoreNum = aicCoreNum;
    ctx.sysWorkspaceSize = sysWorkspaceSize;
    ctx.arch92 = isArch92;

    plan = {};
    plan.isArch22 = isArch22;
    ChunkKdaBwdFinalizeTilingProcessor proc(ctx, plan.tiling);
    if (!proc.Process()) {
        return false;
    }
    plan.tiling.outputTokenMajor = outputTokenMajor ? 1U : 0U;
    plan.tiling.gateOutputTokenMajor = outputTokenMajor ? 1U : 0U;
    plan.tiling.betaMode = betaMode;
    if (isArch22) {
        uint32_t key = 0;
        return BuildChunkKdaBwdFinalizeArch22Tiling(
            ctx, plan.tiling, plan.arch22Tiling, key, plan.blockDim, plan.workspaceSize);
    }
    plan.blockDim = proc.GetBlockDim();
    plan.workspaceSize = proc.GetWorkspaceSize();
    return true;
}

} // namespace optiling

#endif // CHUNK_KDA_BWD_FINALIZE_TILING_PROCESSOR_H
