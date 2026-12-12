/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_BWD_RECOMPUTE_TILING_PROCESSOR_H
#define CHUNK_KDA_BWD_RECOMPUTE_TILING_PROCESSOR_H

#include <algorithm>
#include <cstdint>
#include <register/op_impl_registry.h>
#include "tiling_base/tiling_templates_registry.h"

#include "chunk_kda_bwd_recompute_input_validation.h"
#include "../op_kernel/chunk_kda_bwd_recompute_tiling_key.h"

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

struct ChunkKdaBwdRecomputeTilingContext {
    ChunkKdaBwdRecomputeInputContext input;
    uint64_t ubSize;
    size_t sysWorkspaceSize;
    bool enableCompactWorkspace;
    bool isAscend960 = false;
};

class ChunkKdaBwdRecomputeTilingProcessor {
public:
    ChunkKdaBwdRecomputeTilingProcessor(
        ChunkKdaBwdRecomputeTilingContext &ctx, ChunkKdaBwdRecomputeTilingData &tiling)
        : ctx_(ctx), tiling_(tiling)
    {
    }

    ge::graphStatus Process()
    {
        ChunkKdaBwdRecomputeInputValidator validator(ctx_.input, tiling_);
        if (!validator.ValidateInputs()) {
            return ge::GRAPH_FAILED;
        }
        chunkSize_ = static_cast<uint64_t>(ctx_.input.chunkSize);
        if (SetVecRow() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        tilingKey_ = ComputeTilingKey();
        return ge::GRAPH_SUCCESS;
    }

    uint64_t GetTilingKey() const
    {
        return tilingKey_;
    }

    size_t GetWorkspaceSize(uint32_t usedAic) const
    {
        return ctx_.sysWorkspaceSize + usedAic * workspaceBytesPerCore_;
    }

private:
    static uint64_t Align32(uint64_t bytes)
    {
        return (bytes + 31ULL) & ~31ULL;
    }

    ge::graphStatus SetVecRow()
    {
        if (ctx_.isAscend960) {
            using namespace KdaBwdRecomputeArch92;
            tiling_.vecRow = kRows;
            workspaceBytesPerCore_ = 0;
            return ge::GRAPH_SUCCESS;
        }
        if (!ctx_.enableCompactWorkspace) {
            constexpr uint64_t requiredUb = 134400;
            if (ctx_.ubSize != 0 && ctx_.ubSize < requiredUb) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx_.input.nodeName, "UB", std::to_string(ctx_.ubSize),
                    "Recompute requires 134400 UB bytes per AIV.");
                return ge::GRAPH_FAILED;
            }
            tiling_.vecRow = 64;
            workspaceBytesPerCore_ = uint64_t(2) * tiling_.headGroup * 32768;
            return ge::GRAPH_SUCCESS;
        }
        constexpr uint64_t sizeofQk = 2;
        uint64_t sizeofGate = ctx_.input.gateDtype == ge::DT_FLOAT ? 4 : 2;
        uint64_t sizeofBeta = ctx_.input.betaDtype == ge::DT_FLOAT ? 4 : 2;
        const uint64_t kDim = static_cast<uint64_t>(tiling_.K);
        // A5 AIV UB is 256KiB. ProcessGateAndK keeps many TQue/TBuf live at once,
        // so cap well below the advertised size to leave TPipe metadata room.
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
        return ge::GRAPH_SUCCESS;
    }

    static uint64_t DtypeToTemplateToken(ge::DataType dtype)
    {
        return dtype == ge::DT_FLOAT ? CHUNK_KDA_BWD_RECOMPUTE_TPL_FP32 :
                                      CHUNK_KDA_BWD_RECOMPUTE_TPL_BF16;
    }

    uint64_t ComputeTilingKey() const
    {
        using namespace KDA;
        return GET_TPL_TILING_KEY(
            DtypeToTemplateToken(ctx_.input.gateDtype),
            DtypeToTemplateToken(ctx_.input.betaDtype),
            static_cast<uint64_t>(tiling_.K),
            static_cast<uint64_t>(tiling_.hvPerHk > 1));
    }

    ChunkKdaBwdRecomputeTilingContext &ctx_;
    ChunkKdaBwdRecomputeTilingData &tiling_;
    size_t workspaceBytesPerCore_ = 0;
    uint64_t tilingKey_ = 1;
    uint64_t chunkSize_ = 64;
};

} // namespace optiling

#endif // CHUNK_KDA_BWD_RECOMPUTE_TILING_PROCESSOR_H
