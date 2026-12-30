/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_BWD_RECOMPUTE_TILING_PROCESSOR_H
#define CHUNK_KDA_BWD_RECOMPUTE_TILING_PROCESSOR_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "../op_kernel/chunk_kda_bwd_recompute_struct.h"

namespace optiling {

using KDA::ChunkKdaBwdRecomputeTilingData;

constexpr size_t KDA_RECOMPUTE_Q_IDX = 0;
constexpr size_t KDA_RECOMPUTE_K_IDX = 1;
constexpr size_t KDA_RECOMPUTE_V_IDX = 2;
constexpr size_t KDA_RECOMPUTE_G_IDX = 3;
constexpr size_t KDA_RECOMPUTE_BETA_IDX = 4;
constexpr size_t KDA_RECOMPUTE_A_IDX = 5;
constexpr size_t KDA_RECOMPUTE_A_LOG_IDX = 6;
constexpr size_t KDA_RECOMPUTE_DT_BIAS_IDX = 7;
constexpr size_t KDA_RECOMPUTE_CU_SEQLENS_IDX = 8;
constexpr size_t KDA_RECOMPUTE_CHUNK_INDICES_IDX = 9;
constexpr size_t KDA_RECOMPUTE_GK_OUTPUT_IDX = 4;
constexpr size_t KDA_RECOMPUTE_CHUNK_SIZE_ATTR = 0;
constexpr size_t KDA_RECOMPUTE_USE_GATE_ATTR = 1;
constexpr size_t KDA_RECOMPUTE_USE_EXP2_ATTR = 2;
constexpr size_t KDA_RECOMPUTE_LOWER_BOUND_ATTR = 3;
constexpr size_t KDA_RECOMPUTE_INPUT_LAYOUT_ATTR = 4;

enum class KdaRecomputeDataType : int32_t {
    BF16 = 10,
    FP32 = 30,
    OTHER = 99,
};

struct KdaRecomputeDims {
    size_t rank = 0;
    int64_t dims[6] = {0, 0, 0, 0, 0, 0};

    size_t GetDimNum() const { return rank; }
    int64_t GetDim(size_t i) const { return i < rank ? dims[i] : 0; }

    static KdaRecomputeDims Make1D(int64_t d0) { return KdaRecomputeDims{1, {d0, 0, 0, 0, 0, 0}}; }
    static KdaRecomputeDims Make3D(int64_t d0, int64_t d1, int64_t d2)
    {
        return KdaRecomputeDims{3, {d0, d1, d2, 0, 0, 0}};
    }
    static KdaRecomputeDims Make4D(int64_t d0, int64_t d1, int64_t d2, int64_t d3)
    {
        return KdaRecomputeDims{4, {d0, d1, d2, d3, 0, 0}};
    }
};

struct ChunkKdaBwdRecomputeTilingContext {
    const char *nodeName = "ChunkKdaBwdRecompute";
    const KdaRecomputeDims *qShape = nullptr;
    const KdaRecomputeDims *kShape = nullptr;
    const KdaRecomputeDims *vShape = nullptr;
    const KdaRecomputeDims *gShape = nullptr;
    const KdaRecomputeDims *betaShape = nullptr;
    const KdaRecomputeDims *aShape = nullptr;
    const KdaRecomputeDims *aLogShape = nullptr;
    const KdaRecomputeDims *dtBiasShape = nullptr;
    const KdaRecomputeDims *cuSeqlensShape = nullptr;
    const KdaRecomputeDims *chunkIndicesShape = nullptr;
    const int64_t *cuSeqlensData = nullptr;
    const int64_t *chunkIndicesData = nullptr;
    KdaRecomputeDataType gateDtype = KdaRecomputeDataType::BF16;
    KdaRecomputeDataType betaDtype = KdaRecomputeDataType::FP32;
    int64_t chunkSize = 64;
    bool useGateInKernel = true;
    bool useExp2 = true;
    float lowerBound = -5.0f;
    uint64_t ubSize = 0;
    size_t sysWorkspaceSize = 0;
    bool enableCompactWorkspace = false;
    bool isAscend960 = false;
};

class ChunkKdaBwdRecomputeTilingProcessor {
public:
    ChunkKdaBwdRecomputeTilingProcessor(
        ChunkKdaBwdRecomputeTilingContext &ctx, ChunkKdaBwdRecomputeTilingData &tiling)
        : ctx_(ctx), tiling_(tiling)
    {
    }

    bool Process()
    {
        if (!CheckSpec() || !ComputeChunkNum() || !SetVecRow()) {
            return false;
        }
        return true;
    }

    size_t GetWorkspaceSize(uint32_t usedAic) const
    {
        return ctx_.sysWorkspaceSize + usedAic * workspaceBytesPerCore_;
    }

    uint64_t GetGateDtypeToken() const
    {
        return static_cast<uint64_t>(ctx_.gateDtype == KdaRecomputeDataType::FP32 ? 30 : 10);
    }

    uint64_t GetBetaDtypeToken() const
    {
        return static_cast<uint64_t>(ctx_.betaDtype == KdaRecomputeDataType::FP32 ? 30 : 10);
    }

    const std::string &GetErrorMessage() const { return errorMsg_; }

private:
    bool Fail(const std::string &msg)
    {
        errorMsg_ = msg;
        return false;
    }

    bool CheckSpec()
    {
        if (ctx_.chunkSize != 64) {
            return Fail("chunkSize must be 64");
        }
        if (!ctx_.qShape || !ctx_.kShape || !ctx_.vShape || !ctx_.gShape || !ctx_.betaShape || !ctx_.aShape) {
            return Fail("required input shape is null");
        }
        if (ctx_.qShape->GetDimNum() != 4) {
            return Fail("q must be rank-4 BNSD");
        }
        const auto &q = *ctx_.qShape;
        const auto &k = *ctx_.kShape;
        const auto &v = *ctx_.vShape;
        const auto &g = *ctx_.gShape;
        const auto &beta = *ctx_.betaShape;
        const auto &a = *ctx_.aShape;
        if (q.GetDim(3) != 128 || k.GetDim(3) != 128 || v.GetDim(3) != 128 || g.GetDim(3) != 128) {
            return Fail("K, V, and g head dim must be 128");
        }
        if (ctx_.gateDtype != KdaRecomputeDataType::BF16 && ctx_.gateDtype != KdaRecomputeDataType::FP32) {
            return Fail("g dtype must be BF16 or FP32");
        }
        if (ctx_.betaDtype != KdaRecomputeDataType::BF16 && ctx_.betaDtype != KdaRecomputeDataType::FP32) {
            return Fail("beta dtype must be BF16 or FP32");
        }
        tiling_.B = q.GetDim(0);
        tiling_.Hk = k.GetDim(1);
        tiling_.Hv = v.GetDim(1);
        if (tiling_.Hv <= 0 || tiling_.Hk <= 0 || tiling_.Hv % tiling_.Hk != 0) {
            return Fail("Hv must be positive and divisible by Hk");
        }
        tiling_.hvPerHk = tiling_.Hv / tiling_.Hk;
        tiling_.T = q.GetDim(2);
        tiling_.K = 128;
        tiling_.V = 128;
        tiling_.chunkSize = ctx_.chunkSize;
        tiling_.useGateInKernel = ctx_.useGateInKernel ? 1 : 0;
        tiling_.useExp2 = ctx_.useExp2 ? 1 : 0;
        tiling_.hasALog = ctx_.aLogShape != nullptr ? 1 : 0;
        tiling_.hasDtBias = ctx_.dtBiasShape != nullptr ? 1 : 0;
        uint32_t lowerBoundBits = 0;
        float lowerBound = ctx_.lowerBound;
        std::memcpy(&lowerBoundBits, &lowerBound, sizeof(lowerBoundBits));
        tiling_.lowerBoundBits = static_cast<int64_t>(lowerBoundBits);
        tiling_.isVariable = ctx_.cuSeqlensShape != nullptr ? 1 : 0;
        chunkSize_ = static_cast<uint64_t>(ctx_.chunkSize);

        if (v.GetDim(0) != q.GetDim(0) || v.GetDim(2) != q.GetDim(2)) {
            return Fail("q/k/v batch and T must match");
        }
        if (g.GetDim(0) != v.GetDim(0) || g.GetDim(1) != v.GetDim(1) || g.GetDim(2) != v.GetDim(2)) {
            return Fail("g shape must match v on B/H/T");
        }
        if (beta.GetDimNum() != 3) {
            return Fail("beta must be rank-3 BHT");
        }
        if (a.GetDim(1) != tiling_.Hv) {
            return Fail("A head dim must equal Hv");
        }
        return true;
    }

    bool ComputeChunkNum()
    {
        if (ctx_.cuSeqlensShape != nullptr) {
            if (ctx_.chunkIndicesShape == nullptr) {
                return Fail("chunk_indices required for varlen");
            }
            tiling_.chunkNum = ctx_.chunkIndicesShape->GetDim(0) / 2;
            tiling_.B = 1;
            return true;
        }
        const int64_t chunksPerSeq = (tiling_.T + tiling_.chunkSize - 1) / tiling_.chunkSize;
        tiling_.chunkNum = tiling_.B * chunksPerSeq;
        return true;
    }

    static uint64_t Align32(uint64_t bytes) { return (bytes + 31ULL) & ~31ULL; }

    bool SetVecRow()
    {
        if (ctx_.isAscend960) {
            using namespace KdaBwdRecomputeArch92;
            tiling_.vecRow = kRows;
            workspaceBytesPerCore_ = 0;
            return true;
        }
        constexpr uint64_t sizeofQk = 2;
        uint64_t sizeofGate = ctx_.gateDtype == KdaRecomputeDataType::FP32 ? 4 : 2;
        uint64_t sizeofBeta = ctx_.betaDtype == KdaRecomputeDataType::FP32 ? 4 : 2;
        const uint64_t kDim = static_cast<uint64_t>(tiling_.K);
        constexpr uint64_t kUbCap = 192 * 1024;
        const uint64_t ubLimit = ctx_.ubSize == 0 ? kUbCap : std::min(ctx_.ubSize, kUbCap);
        uint64_t rowNum = chunkSize_;

        while (rowNum >= 8) {
            uint64_t useUbSize = 0;
            useUbSize += Align32(rowNum * kDim * sizeofGate);
            useUbSize += 2 * Align32(rowNum * kDim * sizeofQk);
            useUbSize += Align32(rowNum * sizeofBeta);
            useUbSize += Align32(rowNum * kDim * sizeof(float));
            useUbSize += 3 * Align32(rowNum * kDim * sizeofQk);
            useUbSize += 6 * Align32(rowNum * kDim * sizeof(float));
            useUbSize += Align32(rowNum * sizeof(float));
            useUbSize += Align32(rowNum * 32);
            useUbSize += 3 * Align32(kDim * sizeof(float));
            useUbSize += Align32(32);
            useUbSize += 4096;
            if (useUbSize <= ubLimit) {
                break;
            }
            rowNum /= 2;
        }

        tiling_.vecRow = static_cast<int64_t>(rowNum);
        if (!ctx_.enableCompactWorkspace) {
            workspaceBytesPerCore_ = KDA::RECOMPUTE_PAGE_COUNT * KDA::RECOMPUTE_HEADS_PER_GROUP * chunkSize_ *
                (kDim + static_cast<uint64_t>(tiling_.V)) * sizeofQk;
        }
        return true;
    }

    ChunkKdaBwdRecomputeTilingContext &ctx_;
    ChunkKdaBwdRecomputeTilingData &tiling_;
    size_t workspaceBytesPerCore_ = 0;
    uint64_t chunkSize_ = 64;
    std::string errorMsg_;
};

struct ChunkKdaBwdRecomputePlan {
    ChunkKdaBwdRecomputeTilingData tiling{};
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
};

inline bool BuildChunkKdaBwdRecomputePlan(
    int64_t B, int64_t Hk, int64_t Hv, int64_t T,
    KdaRecomputeDataType gateDtype, KdaRecomputeDataType betaDtype,
    int64_t chunkSize, bool useGateInKernel, bool useExp2, float lowerBound,
    bool hasALog, bool hasDtBias,
    bool isVariable, int64_t cuSeqlensLen, int64_t chunkIndicesLen,
    uint64_t ubSize, uint32_t aicNum, size_t sysWorkspaceSize,
    bool isAscend950, bool isAscend960,
    ChunkKdaBwdRecomputePlan &plan,
    int64_t tokenMajorMask = 0)
{
    if (aicNum == 0) {
        return false;
    }
    KdaRecomputeDims qDims = KdaRecomputeDims::Make4D(B, Hk, T, 128);
    KdaRecomputeDims kDims = qDims;
    KdaRecomputeDims vDims = KdaRecomputeDims::Make4D(B, Hv, T, 128);
    KdaRecomputeDims gDims = vDims;
    KdaRecomputeDims betaDims = KdaRecomputeDims::Make3D(B, Hv, T);
    KdaRecomputeDims aDims = KdaRecomputeDims::Make4D(B, Hv, T, chunkSize);
    KdaRecomputeDims aLogDims = KdaRecomputeDims::Make1D(Hv);
    KdaRecomputeDims dtBiasDims = KdaRecomputeDims::Make1D(Hv * 128);
    KdaRecomputeDims cuDims = KdaRecomputeDims::Make1D(cuSeqlensLen);
    KdaRecomputeDims idxDims = KdaRecomputeDims::Make1D(chunkIndicesLen);

    ChunkKdaBwdRecomputeTilingContext ctx{};
    ctx.qShape = &qDims;
    ctx.kShape = &kDims;
    ctx.vShape = &vDims;
    ctx.gShape = &gDims;
    ctx.betaShape = &betaDims;
    ctx.aShape = &aDims;
    ctx.aLogShape = hasALog ? &aLogDims : nullptr;
    ctx.dtBiasShape = hasDtBias ? &dtBiasDims : nullptr;
    ctx.cuSeqlensShape = isVariable ? &cuDims : nullptr;
    ctx.chunkIndicesShape = isVariable ? &idxDims : nullptr;
    ctx.gateDtype = gateDtype;
    ctx.betaDtype = betaDtype;
    ctx.chunkSize = chunkSize;
    ctx.useGateInKernel = useGateInKernel;
    ctx.useExp2 = useExp2;
    ctx.lowerBound = lowerBound;
    ctx.ubSize = ubSize;
    ctx.sysWorkspaceSize = sysWorkspaceSize;
    ctx.enableCompactWorkspace = isAscend950 || isAscend960;
    ctx.isAscend960 = isAscend960;

    plan = {};
    ChunkKdaBwdRecomputeTilingProcessor proc(ctx, plan.tiling);
    if (!proc.Process()) {
        return false;
    }
    plan.tiling.reserved = tokenMajorMask;
    const int64_t headTasks = (isAscend950 || isAscend960) ? plan.tiling.Hv :
        (plan.tiling.Hv + KDA::RECOMPUTE_HEADS_PER_GROUP - 1) / KDA::RECOMPUTE_HEADS_PER_GROUP;
    const int64_t workUnits = plan.tiling.chunkNum * headTasks;
    uint32_t usedAic = static_cast<uint32_t>(
        std::max<int64_t>(1, std::min(static_cast<int64_t>(aicNum), workUnits)));
    if (isAscend960 && plan.tiling.chunkNum == 0) {
        usedAic = 0;
    }
    plan.tiling.usedAic = static_cast<int64_t>(usedAic);
    plan.blockDim = isAscend960 ? std::max(usedAic, 1U) : usedAic;
    plan.workspaceSize = proc.GetWorkspaceSize(usedAic);
    return true;
}

} // namespace optiling

#endif // CHUNK_KDA_BWD_RECOMPUTE_TILING_PROCESSOR_H
