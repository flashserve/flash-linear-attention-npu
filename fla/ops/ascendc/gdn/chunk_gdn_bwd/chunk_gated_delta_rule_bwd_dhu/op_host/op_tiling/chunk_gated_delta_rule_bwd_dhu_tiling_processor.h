/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_gated_delta_rule_bwd_dhu_tiling_processor.h
 * \brief Pure C++ zero-GE tiling processor shared by aclnn and <<<>>> direct launch.
 */

#ifndef CHUNK_GATED_DELTA_RULE_BWD_DHU_TILING_PROCESSOR_H
#define CHUNK_GATED_DELTA_RULE_BWD_DHU_TILING_PROCESSOR_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "../../op_kernel/chunk_gated_delta_rule_bwd_dhu_struct.h"

using GDN::ChunkGatedDeltaRuleBwdDhuTilingData;

namespace optiling {

static constexpr const char *OP_NAME = "ChunkGatedDeltaRuleBwdDhu";

static constexpr size_t DIM_NUM_1 = 1;
static constexpr size_t DIM_NUM_3 = 3;
static constexpr size_t DIM_NUM_4 = 4;

static constexpr size_t DIM_0 = 0;
static constexpr size_t DIM_1 = 1;
static constexpr size_t DIM_2 = 2;
static constexpr size_t DIM_3 = 3;

static constexpr int64_t K_SIZE_128 = 128;
static constexpr int64_t V_SIZE_128 = 128;
static constexpr int64_t V_SIZE_256 = 256;
static constexpr int64_t CHUNK_SIZE_64 = 64;
static constexpr int64_t CHUNK_SIZE_128 = 128;
static constexpr int64_t CHUNK_INDICES_PAIR = 2;
static constexpr int64_t VAR_LEN_B = 1;
static constexpr int64_t HEADS_PER_TASK = 4;
static constexpr int64_t WORKSPACE_BUFFER_COUNT = 8;
static constexpr uint64_t VECTOR_SUB_BLOCK_NUM = 2;
static constexpr uint64_t DTYPE_SIZE_HALF = 2;
static constexpr uint64_t DTYPE_SIZE_FLOAT = 4;
static constexpr uint64_t ALIGN_BYTES_32 = 32;
static constexpr uint64_t ALIGN_BYTES_512 = 512;
static constexpr uint64_t UB_GUARD_BYTES = 16 * 1024;

static constexpr const char *const CGDR_BWD_DHU_INPUT_Q_NAME = "q";
static constexpr const char *const CGDR_BWD_DHU_INPUT_K_NAME = "k";
static constexpr const char *const CGDR_BWD_DHU_INPUT_W_NAME = "w";
static constexpr const char *const CGDR_BWD_DHU_INPUT_DO_NAME = "d_o";
static constexpr const char *const CGDR_BWD_DHU_INPUT_DV_NAME = "dv";
static constexpr const char *const CGDR_BWD_DHU_INPUT_G_NAME = "g";
static constexpr const char *const CGDR_BWD_DHU_INPUT_GK_NAME = "gk";
static constexpr const char *const CGDR_BWD_DHU_INPUT_SEQLENS_NAME = "cu_seqlens";
static constexpr const char *const CGDR_BWD_DHU_INPUT_CHUNK_INDICES_NAME = "chunk_indices";

enum class DhuDataType : int32_t {
    FP16 = 0,
    BF16 = 1,
    FP32 = 2,
    OTHER = 99,
};

struct DhuShapeDims {
    size_t rank = 0;
    int64_t dims[6] = {0, 0, 0, 0, 0, 0};

    size_t GetDimNum() const { return rank; }
    int64_t GetDim(size_t idx) const { return idx < rank ? dims[idx] : 0; }
    void SetDim(size_t idx, int64_t val) { if (idx < 6) { dims[idx] = val; } }

    static DhuShapeDims Make1D(int64_t d0) { return DhuShapeDims{1, {d0, 0, 0, 0, 0, 0}}; }
    static DhuShapeDims Make3D(int64_t d0, int64_t d1, int64_t d2)
    {
        return DhuShapeDims{3, {d0, d1, d2, 0, 0, 0}};
    }
    static DhuShapeDims Make4D(int64_t d0, int64_t d1, int64_t d2, int64_t d3)
    {
        return DhuShapeDims{4, {d0, d1, d2, d3, 0, 0}};
    }
};

struct ChunkGatedDeltaRuleBwdDhuTilingContext {
    const char *nodeName = "ChunkGatedDeltaRuleBwdDhu";
    const DhuShapeDims *qShape = nullptr;
    const DhuShapeDims *kShape = nullptr;
    const DhuShapeDims *wShape = nullptr;
    const DhuShapeDims *dOShape = nullptr;
    const DhuShapeDims *dvShape = nullptr;
    const DhuShapeDims *gShape = nullptr;
    const DhuShapeDims *gkShape = nullptr;
    const DhuShapeDims *cuSeqlensShape = nullptr;
    const DhuShapeDims *chunkIndicesShape = nullptr;
    DhuDataType qDataType = DhuDataType::BF16;
    DhuDataType gDataType = DhuDataType::FP32;
    bool hasG = true;
    bool hasGk = false;
    bool useExp2 = false;
    bool stateVFirst = false;
    int64_t layout = GDN::DhuLayout::BNSD;
    bool hasDh0 = false;
    bool isArch35 = false;
    bool stage0Debug = true;
    double scale = 1.0;
    int32_t chunkSize = 64;
    uint64_t ubSize = 0;
    uint32_t aicCoreNum = 0;
    size_t sysWorkspaceSize = 0;
    bool isArch92 = false;
};

class ChunkGatedDeltaRuleBwdDhuTilingProcessor {
public:
    explicit ChunkGatedDeltaRuleBwdDhuTilingProcessor(ChunkGatedDeltaRuleBwdDhuTilingContext &ctx,
                                                       ChunkGatedDeltaRuleBwdDhuTilingData &tiling)
        : ctx_(ctx), tiling_(tiling)
    {
    }

    size_t GetWorkspaceSize() const { return workspaceSize_; }
    uint32_t GetBlockDim() const { return blockDim_; }
    bool GetDoTokenMajor() const { return doTokenMajor_; }
    int GetQDataTypeKey() const { return DtypeKey(ctx_.qDataType); }
    int GetGDataTypeKey() const { return DtypeKey(ctx_.gDataType); }
    const std::string &GetErrorMessage() const { return errorMsg_; }

    bool IsVariableLength() const
    {
        return ctx_.cuSeqlensShape != nullptr || ctx_.chunkIndicesShape != nullptr;
    }

    bool Process()
    {
        if (!PreCheck()) {
            return false;
        }
        if (!CommonTiling()) {
            return false;
        }
        if (IsVariableLength()) {
            if (!VariableLenTiling()) {
                return false;
            }
            tiling_.isVariable = 1;
        } else {
            tiling_.isVariable = 0;
            tiling_.seqNum = tiling_.B;
            tiling_.chunkNumForT = CeilDiv(tiling_.T, tiling_.chunkSize);
            tiling_.totalChunkNum = tiling_.B * tiling_.chunkNumForT;
            tiling_.chunkTaskNum = tiling_.totalChunkNum;
        }
        if (!WorkspaceTiling()) {
            return false;
        }
        return true;
    }

private:
    bool Fail(const std::string &msg)
    {
        errorMsg_ = msg;
        return false;
    }

    bool RequiredInputDimNumCheck(const DhuShapeDims *curShape, size_t validDimNum, const char *inputName)
    {
        if (curShape == nullptr) {
            return Fail(std::string(inputName) + " must not be nullptr");
        }
        size_t dimNum = curShape->GetDimNum();
        if (dimNum != validDimNum) {
            return Fail(std::string(inputName) + " rank mismatch");
        }
        for (size_t dimIndex = 0; dimIndex < dimNum; ++dimIndex) {
            if (curShape->GetDim(dimIndex) <= 0) {
                return Fail(std::string(inputName) + " dim must be positive");
            }
        }
        return true;
    }

    bool CompareDim(const DhuShapeDims &shape1, const DhuShapeDims &shape2, const char *inputName1,
                    const char *inputName2, size_t dimIndex)
    {
        if (shape1.GetDim(dimIndex) != shape2.GetDim(dimIndex)) {
            return Fail(std::string(inputName1) + " vs " + inputName2 + " dim mismatch");
        }
        return true;
    }

    bool CompareShape(const DhuShapeDims &shape1, const DhuShapeDims &shape2, const char *inputName1,
                      const char *inputName2, size_t compareDimNum)
    {
        for (size_t dimIndex = 0; dimIndex < compareDimNum; ++dimIndex) {
            if (!CompareDim(shape1, shape2, inputName1, inputName2, dimIndex)) {
                return false;
            }
        }
        return true;
    }

    static int64_t CeilDiv(int64_t a, int64_t b)
    {
        if (b == 0) {
            return 0;
        }
        return (a + b - 1) / b;
    }

    static uint64_t DtypeSize(DhuDataType dtype)
    {
        return dtype == DhuDataType::FP32 ? DTYPE_SIZE_FLOAT : DTYPE_SIZE_HALF;
    }

    static uint64_t Align32(uint64_t bytes)
    {
        return (bytes + ALIGN_BYTES_32 - 1) / ALIGN_BYTES_32 * ALIGN_BYTES_32;
    }

    static uint64_t AlignDown(uint64_t bytes, uint64_t align)
    {
        return align == 0 ? bytes : bytes / align * align;
    }

    uint64_t VectorTileBytes(uint64_t row, uint64_t maxDim, uint64_t qSize, uint64_t slots) const
    {
        const uint64_t outputRows = std::max<uint64_t>(row, 16UL);
        uint64_t bytes = slots * Align32(row * maxDim * qSize) +
                         slots * Align32(outputRows * maxDim * qSize) +
                         2 * Align32(row * maxDim * DTYPE_SIZE_FLOAT);
        if (ctx_.qDataType == DhuDataType::BF16) {
            bytes += slots * Align32(row * static_cast<uint64_t>(tiling_.V) * qSize);
            if (ctx_.isArch92 && tiling_.headsPerTask == 1 && row == CHUNK_SIZE_64) {
                bytes += Align32((tiling_.K - row) * static_cast<uint64_t>(tiling_.V) * qSize);
            }
        }
        return bytes;
    }

    uint64_t StateTileBytes(uint64_t row, uint64_t slots) const
    {
        return slots * Align32(row * static_cast<uint64_t>(tiling_.V) * DTYPE_SIZE_FLOAT);
    }

    uint64_t ResidentStateBytes(uint64_t slots) const
    {
        return slots * Align32(static_cast<uint64_t>(tiling_.K) * static_cast<uint64_t>(tiling_.V) *
                               DTYPE_SIZE_FLOAT);
    }

    int64_t GetVecRow(uint64_t qSize, bool &stateResident) const
    {
        const uint64_t maxDim = static_cast<uint64_t>(std::max(tiling_.K, tiling_.V));
        const uint64_t gateElems = static_cast<uint64_t>(std::max(tiling_.K, tiling_.chunkSize));
        const uint64_t gateSize = DtypeSize(ctx_.gDataType);
        const uint64_t gateFactorResidentCount = ctx_.hasG ? 3UL : 1UL;
        const uint64_t maxRows = static_cast<uint64_t>(tiling_.K);
        const uint64_t slots = ctx_.isArch92 ? GDN::DhuArch92::SLOT_COUNT : 2U;
        const uint64_t gateHeads = ctx_.isArch92 ? GDN::DhuArch92::HEADS_PER_TASK : HEADS_PER_TASK;
        const uint64_t fixedBytes = slots * Align32(gateElems * gateSize) +
            gateFactorResidentCount * Align32(gateHeads * gateElems * DTYPE_SIZE_FLOAT);
        stateResident = false;
        const bool allowResident = (ctx_.isArch35 || ctx_.isArch92) &&
            (!ctx_.stateVFirst || ctx_.isArch92) &&
            maxRows * static_cast<uint64_t>(tiling_.V) <= 65535UL;
        if (ctx_.ubSize > UB_GUARD_BYTES) {
            if (allowResident) {
                const uint64_t stateSlots = ctx_.isArch92 ? static_cast<uint64_t>(tiling_.headsPerTask) : slots;
                const uint64_t residentBytes = ResidentStateBytes(stateSlots);
                uint64_t row = maxRows;
                while (row > 8) {
                    if (fixedBytes + VectorTileBytes(row, maxDim, qSize, slots) + residentBytes +
                            UB_GUARD_BYTES <= ctx_.ubSize) {
                        break;
                    }
                    row /= 2;
                }
                if (fixedBytes + VectorTileBytes(row, maxDim, qSize, slots) + residentBytes +
                        UB_GUARD_BYTES <= ctx_.ubSize) {
                    stateResident = true;
                    return static_cast<int64_t>(row);
                }
            }
            uint64_t row = maxRows;
            while (row > 8) {
                if (fixedBytes + VectorTileBytes(row, maxDim, qSize, slots) + StateTileBytes(row, slots) +
                        UB_GUARD_BYTES <= ctx_.ubSize) {
                    break;
                }
                row /= 2;
            }
            return static_cast<int64_t>(row);
        }
        return 8;
    }

    static int DtypeKey(DhuDataType dtype)
    {
        if (dtype == DhuDataType::BF16) {
            return TPL_BF16;
        }
        if (dtype == DhuDataType::FP32) {
            return TPL_FP32;
        }
        return TPL_FP16;
    }

    bool PreCheck()
    {
        if (!RequiredInputDimNumCheck(ctx_.qShape, DIM_NUM_4, CGDR_BWD_DHU_INPUT_Q_NAME) ||
            !RequiredInputDimNumCheck(ctx_.kShape, DIM_NUM_4, CGDR_BWD_DHU_INPUT_K_NAME) ||
            !RequiredInputDimNumCheck(ctx_.wShape, DIM_NUM_4, CGDR_BWD_DHU_INPUT_W_NAME) ||
            !RequiredInputDimNumCheck(ctx_.dOShape, DIM_NUM_4, CGDR_BWD_DHU_INPUT_DO_NAME) ||
            !RequiredInputDimNumCheck(ctx_.dvShape, DIM_NUM_4, CGDR_BWD_DHU_INPUT_DV_NAME)) {
            return false;
        }
        if (ctx_.hasG == ctx_.hasGk) {
            return Fail("exactly one of g and gk must be provided");
        }
        if (ctx_.gDataType != DhuDataType::FP32 && ctx_.gDataType != ctx_.qDataType) {
            return Fail("dtype of g or gk must be float32 or match q and k");
        }
        if (ctx_.hasG) {
            if (!RequiredInputDimNumCheck(ctx_.gShape, DIM_NUM_3, CGDR_BWD_DHU_INPUT_G_NAME)) {
                return false;
            }
        } else {
            if (!RequiredInputDimNumCheck(ctx_.gkShape, DIM_NUM_4, CGDR_BWD_DHU_INPUT_GK_NAME)) {
                return false;
            }
        }
        return true;
    }

    bool CommonTiling()
    {
        DhuShapeDims qShape = *ctx_.qShape;
        DhuShapeDims kShape = *ctx_.kShape;
        if (ctx_.layout == GDN::DhuLayout::BSND) {
            const int64_t tokens = qShape.GetDim(DIM_1);
            qShape.SetDim(DIM_1, qShape.GetDim(DIM_2));
            qShape.SetDim(DIM_2, tokens);
            const int64_t kTokens = kShape.GetDim(DIM_1);
            kShape.SetDim(DIM_1, kShape.GetDim(DIM_2));
            kShape.SetDim(DIM_2, kTokens);
        }
        const DhuShapeDims wShape = *ctx_.wShape;
        DhuShapeDims dOShape = *ctx_.dOShape;
        const DhuShapeDims dvShape = *ctx_.dvShape;
        const bool tokenMajorLayout = dOShape.GetDimNum() == DIM_NUM_4 &&
            dvShape.GetDimNum() == DIM_NUM_4 &&
            dOShape.GetDim(DIM_0) == dvShape.GetDim(DIM_0) &&
            dOShape.GetDim(DIM_1) == dvShape.GetDim(DIM_2) &&
            dOShape.GetDim(DIM_2) == dvShape.GetDim(DIM_1) &&
            dOShape.GetDim(DIM_3) == dvShape.GetDim(DIM_3) &&
            dvShape.GetDim(DIM_1) != dvShape.GetDim(DIM_2);
        if (ctx_.isArch92 && tokenMajorLayout) {
            return Fail("Ascend960DT requires matching non-token-major [B,HV,T,V] layouts");
        }
        doTokenMajor_ = ctx_.isArch35 && tokenMajorLayout;
        if (doTokenMajor_) {
            dOShape = dvShape;
        }

        if (!CompareShape(qShape, kShape, CGDR_BWD_DHU_INPUT_Q_NAME, CGDR_BWD_DHU_INPUT_K_NAME, DIM_NUM_4) ||
            !CompareShape(dOShape, dvShape, CGDR_BWD_DHU_INPUT_DO_NAME, CGDR_BWD_DHU_INPUT_DV_NAME, DIM_NUM_4)) {
            return false;
        }

        tiling_.layout = ctx_.layout;
        tiling_.B = qShape.GetDim(DIM_0);
        tiling_.HK = qShape.GetDim(DIM_1);
        tiling_.T = qShape.GetDim(DIM_2);
        tiling_.K = qShape.GetDim(DIM_3);
        tiling_.HV = dvShape.GetDim(DIM_1);
        tiling_.V = dvShape.GetDim(DIM_3);
        tiling_.scale = static_cast<float>(ctx_.scale);
        if (doTokenMajor_ && tiling_.V > 0 &&
            tiling_.HV > static_cast<int64_t>(std::numeric_limits<uint32_t>::max() / tiling_.V)) {
            return Fail("token-major row stride must fit in uint32_t (HV*V)");
        }

        if (!CompareDim(qShape, wShape, CGDR_BWD_DHU_INPUT_Q_NAME, CGDR_BWD_DHU_INPUT_W_NAME, DIM_0) ||
            !CompareDim(qShape, wShape, CGDR_BWD_DHU_INPUT_Q_NAME, CGDR_BWD_DHU_INPUT_W_NAME, DIM_2) ||
            !CompareDim(qShape, wShape, CGDR_BWD_DHU_INPUT_Q_NAME, CGDR_BWD_DHU_INPUT_W_NAME, DIM_3) ||
            wShape.GetDim(DIM_1) != tiling_.HV ||
            !CompareDim(qShape, dOShape, CGDR_BWD_DHU_INPUT_Q_NAME, CGDR_BWD_DHU_INPUT_DO_NAME, DIM_0) ||
            !CompareDim(qShape, dOShape, CGDR_BWD_DHU_INPUT_Q_NAME, CGDR_BWD_DHU_INPUT_DO_NAME, DIM_2)) {
            return Fail("input shapes mismatch");
        }
        if (ctx_.hasG) {
            if (!CompareShape(dOShape, *ctx_.gShape, CGDR_BWD_DHU_INPUT_DO_NAME,
                              CGDR_BWD_DHU_INPUT_G_NAME, DIM_NUM_3)) {
                return false;
            }
        } else {
            if (!CompareShape(dOShape, *ctx_.gkShape, CGDR_BWD_DHU_INPUT_DO_NAME,
                              CGDR_BWD_DHU_INPUT_GK_NAME, DIM_NUM_3) ||
                !CompareDim(qShape, *ctx_.gkShape, CGDR_BWD_DHU_INPUT_Q_NAME,
                            CGDR_BWD_DHU_INPUT_GK_NAME, DIM_3)) {
                return false;
            }
        }

        if (tiling_.HV % tiling_.HK != 0) {
            return Fail("HV must be divisible by HK");
        }
        tiling_.HRatio = tiling_.HV / tiling_.HK;
        tiling_.hasDh0 = ctx_.hasDh0 ? 1 : 0;
        tiling_.hasGk = ctx_.hasGk ? 1 : 0;
        if (ctx_.hasGk && !ctx_.useExp2) {
            return Fail("use_exp2 must be true when gk is provided");
        }
        tiling_.useExp2 = ctx_.useExp2 ? 1 : 0;
        tiling_.stateVFirst = ctx_.stateVFirst ? 1 : 0;

        if (tiling_.K != K_SIZE_128) {
            return Fail("K must be 128");
        }
        if (ctx_.isArch92 && tiling_.V != GDN::DhuArch92::VALUE_DIM) {
            return Fail("V must be 128 on DAV_9201");
        }
        if (tiling_.V != V_SIZE_128 && tiling_.V != V_SIZE_256) {
            return Fail("V must be 128 or 256");
        }

        const int64_t chunkSize = static_cast<int64_t>(ctx_.chunkSize);
        if (chunkSize != CHUNK_SIZE_64 && chunkSize != CHUNK_SIZE_128) {
            return Fail("chunkSize must be 64 or 128");
        }
        tiling_.chunkSize = chunkSize;
        return true;
    }

    bool VariableLenTiling()
    {
        if (ctx_.cuSeqlensShape == nullptr || ctx_.chunkIndicesShape == nullptr) {
            return Fail("varlen requires cu_seqlens and chunk_indices");
        }
        if (tiling_.B != VAR_LEN_B) {
            return Fail("varlen requires B=1");
        }
        if (!RequiredInputDimNumCheck(ctx_.cuSeqlensShape, DIM_NUM_1, CGDR_BWD_DHU_INPUT_SEQLENS_NAME) ||
            !RequiredInputDimNumCheck(ctx_.chunkIndicesShape, DIM_NUM_1, CGDR_BWD_DHU_INPUT_CHUNK_INDICES_NAME)) {
            return false;
        }
        const int64_t cuDim0 = ctx_.cuSeqlensShape->GetDim(DIM_0);
        const int64_t chunkIndicesDim0 = ctx_.chunkIndicesShape->GetDim(DIM_0);
        if (cuDim0 < 2 || chunkIndicesDim0 % CHUNK_INDICES_PAIR != 0) {
            return Fail("invalid varlen metadata shape");
        }
        tiling_.seqNum = cuDim0 - 1;
        tiling_.chunkNumForT = CeilDiv(tiling_.T, tiling_.chunkSize);
        tiling_.totalChunkNum = chunkIndicesDim0 / CHUNK_INDICES_PAIR;
        tiling_.chunkTaskNum = tiling_.totalChunkNum;
        return true;
    }

    bool WorkspaceTiling()
    {
        const uint32_t maxBlockDim = ctx_.aicCoreNum == 0 ? 1U : ctx_.aicCoreNum;
        const int64_t maxHeadsPerTask = ctx_.isArch92 ? GDN::DhuArch92::HEADS_PER_TASK : HEADS_PER_TASK;
        const int64_t maxHeads = std::min(maxHeadsPerTask, tiling_.HV);
        int64_t bestHeads = maxHeads;
        int64_t bestCost = std::numeric_limits<int64_t>::max();
        for (int64_t heads = 1; heads <= maxHeads; ++heads) {
            const int64_t taskNum = tiling_.seqNum * CeilDiv(tiling_.HV, heads);
            const int64_t rounds = CeilDiv(taskNum, std::min<int64_t>(maxBlockDim, taskNum));
            const int64_t aivChains = ctx_.isArch92 ? heads : (heads + 1) / 2;
            const int64_t cost = rounds * (std::max(20 * heads, 32 * aivChains) + 5);
            if (cost <= bestCost) {
                bestCost = cost;
                bestHeads = heads;
            }
        }
        tiling_.headsPerTask = bestHeads;
        tiling_.headWindowNum = CeilDiv(tiling_.HV, tiling_.headsPerTask);
        tiling_.taskNum = tiling_.seqNum * tiling_.headWindowNum;
        const uint64_t qSize = DtypeSize(ctx_.qDataType);
        bool stateResident = false;
        tiling_.vecRow = GetVecRow(qSize, stateResident);
        tiling_.stateResident = stateResident ? 1 : 0;

        constexpr int64_t VALUE_SPLITS = 2;
        constexpr int64_t MIN_CHUNKS_PER_SEQUENCE = 16;
        const bool localTermQ = ctx_.isArch92 && ctx_.qDataType == DhuDataType::BF16 && stateResident &&
            tiling_.headsPerTask == 1 && tiling_.vecRow == CHUNK_SIZE_64;
        if (localTermQ && tiling_.chunkSize == CHUNK_SIZE_64 &&
            tiling_.taskNum <= static_cast<int64_t>(maxBlockDim / VALUE_SPLITS) &&
            tiling_.chunkTaskNum >= MIN_CHUNKS_PER_SEQUENCE * tiling_.seqNum) {
            tiling_.taskNum *= VALUE_SPLITS;
        }
        blockDim_ = static_cast<uint32_t>(std::min<int64_t>(maxBlockDim, tiling_.taskNum));

        tiling_.dh0ClearCoreNum = 0;
        tiling_.dh0ClearElemsPerCore = 0;
        tiling_.dh0ClearTailElems = 0;
        if (ctx_.hasDh0 && !ctx_.isArch92) {
            const uint64_t dh0Elems =
                static_cast<uint64_t>(tiling_.seqNum) * static_cast<uint64_t>(tiling_.HV) *
                static_cast<uint64_t>(tiling_.K) * static_cast<uint64_t>(tiling_.V);
            const uint64_t dh0Bytes = dh0Elems * qSize;
            if (dh0Bytes > 0) {
                const uint64_t maxVecCoreNum =
                    static_cast<uint64_t>(blockDim_) * VECTOR_SUB_BLOCK_NUM;
                uint64_t clearCoreNum = dh0Bytes / ALIGN_BYTES_512;
                if (clearCoreNum == 0) {
                    clearCoreNum = 1;
                }
                clearCoreNum = std::min(clearCoreNum, maxVecCoreNum);
                uint64_t clearBytesPerCore = 0;
                if (clearCoreNum > 1) {
                    clearBytesPerCore = AlignDown(dh0Bytes / clearCoreNum, ALIGN_BYTES_512);
                    if (clearBytesPerCore == 0) {
                        clearCoreNum = 1;
                    }
                }
                const uint64_t clearTailBytes = dh0Bytes - clearBytesPerCore * (clearCoreNum - 1);
                tiling_.dh0ClearCoreNum = static_cast<int64_t>(clearCoreNum);
                tiling_.dh0ClearElemsPerCore = static_cast<int64_t>(clearBytesPerCore / qSize);
                tiling_.dh0ClearTailElems = static_cast<int64_t>(clearTailBytes / qSize);
            }
        }
        const int64_t matrixElems = localTermQ ? 0 : tiling_.K * tiling_.V;
        tiling_.qgWorkspaceElems = localTermQ ? 0 : tiling_.chunkSize * tiling_.K;
        tiling_.stateWorkspaceElems = static_cast<int64_t>(
            Align32(static_cast<uint64_t>(matrixElems) * DTYPE_SIZE_FLOAT) / qSize);
        tiling_.dvStateWorkspaceElems = localTermQ ? 0 : tiling_.chunkSize * tiling_.V;
        tiling_.termQWorkspaceElems = matrixElems;
        tiling_.dv2WorkspaceElems = 0;
        tiling_.termWWorkspaceElems = matrixElems;

        int64_t offset = 0;
        tiling_.qgWorkspaceOffset = offset;
        offset += tiling_.qgWorkspaceElems;
        offset = static_cast<int64_t>(Align32(static_cast<uint64_t>(offset) * qSize) / qSize);
        tiling_.stateWorkspaceOffset = offset;
        offset += tiling_.stateWorkspaceElems;
        tiling_.dvStateWorkspaceOffset = offset;
        offset += tiling_.dvStateWorkspaceElems;
        tiling_.termQWorkspaceOffset = offset;
        offset += tiling_.termQWorkspaceElems;
        tiling_.dv2WorkspaceOffset = offset;
        offset += tiling_.dv2WorkspaceElems;
        tiling_.termWWorkspaceOffset = offset;
        offset += tiling_.termWWorkspaceElems;
        tiling_.workspaceElemsPerSubBlock = offset;

        const uint64_t workspaceSlotNum = static_cast<uint64_t>(blockDim_) * WORKSPACE_BUFFER_COUNT;
        const uint64_t userWorkspaceBytes = localTermQ ? ALIGN_BYTES_512 :
            workspaceSlotNum * static_cast<uint64_t>(tiling_.workspaceElemsPerSubBlock) * qSize;
        workspaceSize_ = ctx_.sysWorkspaceSize + static_cast<size_t>(userWorkspaceBytes);
        return true;
    }

    ChunkGatedDeltaRuleBwdDhuTilingContext &ctx_;
    ChunkGatedDeltaRuleBwdDhuTilingData &tiling_;
    size_t workspaceSize_ = 0;
    uint32_t blockDim_ = 1;
    bool doTokenMajor_ = false;
    std::string errorMsg_;
};

struct ChunkGatedDeltaRuleBwdDhuPlan {
    ChunkGatedDeltaRuleBwdDhuTilingData tiling{};
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    bool doTokenMajor = false;
};

inline bool BuildChunkGatedDeltaRuleBwdDhuPlan(
    int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V,
    DhuDataType qDataType, DhuDataType gDataType,
    bool hasGk, bool useExp2, bool stateVFirst, int64_t layout, bool hasDh0,
    double scale, int32_t chunkSize,
    bool isVariable, int64_t cuSeqlensLen, int64_t chunkIndicesLen,
    uint64_t ubSize, uint32_t aicCoreNum, size_t sysWorkspaceSize,
    bool isArch35, bool isArch92,
    ChunkGatedDeltaRuleBwdDhuPlan &plan,
    bool doTokenMajorInput = false)
{
    DhuShapeDims qDims = (layout == GDN::DhuLayout::BSND)
        ? DhuShapeDims::Make4D(B, T, HK, K) : DhuShapeDims::Make4D(B, HK, T, K);
    DhuShapeDims kDims = qDims;
    DhuShapeDims wDims = DhuShapeDims::Make4D(B, HV, T, K);
    DhuShapeDims dvDims = DhuShapeDims::Make4D(B, HV, T, V);
    DhuShapeDims dODims = doTokenMajorInput
        ? DhuShapeDims::Make4D(B, T, HV, V) : DhuShapeDims::Make4D(B, HV, T, V);
    DhuShapeDims gDims = DhuShapeDims::Make3D(B, HV, T);
    DhuShapeDims gkDims = DhuShapeDims::Make4D(B, HV, T, K);
    DhuShapeDims cuDims = DhuShapeDims::Make1D(cuSeqlensLen);
    DhuShapeDims idxDims = DhuShapeDims::Make1D(chunkIndicesLen);

    ChunkGatedDeltaRuleBwdDhuTilingContext ctx{};
    ctx.qShape = &qDims;
    ctx.kShape = &kDims;
    ctx.wShape = &wDims;
    ctx.dOShape = &dODims;
    ctx.dvShape = &dvDims;
    ctx.gShape = hasGk ? nullptr : &gDims;
    ctx.gkShape = hasGk ? &gkDims : nullptr;
    ctx.cuSeqlensShape = isVariable ? &cuDims : nullptr;
    ctx.chunkIndicesShape = isVariable ? &idxDims : nullptr;
    ctx.qDataType = qDataType;
    ctx.gDataType = gDataType;
    ctx.hasG = !hasGk;
    ctx.hasGk = hasGk;
    ctx.useExp2 = useExp2;
    ctx.stateVFirst = stateVFirst;
    ctx.layout = layout;
    ctx.hasDh0 = hasDh0;
    ctx.isArch35 = isArch35;
    ctx.isArch92 = isArch92;
    ctx.scale = scale;
    ctx.chunkSize = chunkSize;
    ctx.ubSize = ubSize;
    ctx.aicCoreNum = aicCoreNum;
    ctx.sysWorkspaceSize = sysWorkspaceSize;

    plan = {};
    ChunkGatedDeltaRuleBwdDhuTilingProcessor proc(ctx, plan.tiling);
    if (!proc.Process()) {
        return false;
    }
    plan.blockDim = proc.GetBlockDim();
    plan.workspaceSize = proc.GetWorkspaceSize();
    plan.doTokenMajor = proc.GetDoTokenMajor();
    return true;
}

} // namespace optiling

#endif // CHUNK_GATED_DELTA_RULE_BWD_DHU_TILING_PROCESSOR_H
