/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_fwd_o_tiling_processor.h
 * \brief Pure C++ zero-GE tiling processor shared by aclnn and <<<>>> direct launch.
 */

#ifndef CHUNK_FWD_O_TILING_PROCESSOR_H
#define CHUNK_FWD_O_TILING_PROCESSOR_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "../op_kernel/chunk_fwd_o_struct.h"
#include "../op_kernel/chunk_fwd_o_a5_constants.h"

using GDN::ChunkFwdOTilingData;

namespace optiling {

static constexpr size_t CHUNK_FWD_O_INPUT_Q_IDX = 0;
static constexpr size_t CHUNK_FWD_O_INPUT_K_IDX = 1;
static constexpr size_t CHUNK_FWD_O_INPUT_V_IDX = 2;
static constexpr size_t CHUNK_FWD_O_INPUT_H_IDX = 3;
static constexpr size_t CHUNK_FWD_O_INPUT_G_IDX = 4;
static constexpr size_t CHUNK_FWD_O_INPUT_SEQLENS_IDX = 5;
static constexpr size_t CHUNK_FWD_O_INPUT_CHUNK_OFFSETS_IDX = 6;

static constexpr size_t CHUNK_FWD_O_ATTR_SCALE_IDX = 0;
static constexpr size_t CHUNK_FWD_O_ATTR_CHUNK_SIZE_IDX = 1;
static constexpr size_t CHUNK_FWD_O_ATTR_USE_EXP2_IDX = 2;
static constexpr size_t CHUNK_FWD_O_ATTR_STATE_V_FIRST_IDX = 3;
static constexpr size_t CHUNK_FWD_O_ATTR_OUTPUT_LAYOUT_IDX = 4;

static constexpr int64_t CHUNK_FWD_O_A5_BT = GDN::CHUNK_FWD_O_A5_BT;
static constexpr int64_t CHUNK_FWD_O_A5_K = GDN::CHUNK_FWD_O_A5_K;
static constexpr int64_t CHUNK_FWD_O_A5_V = GDN::CHUNK_FWD_O_A5_V;
static constexpr int64_t CHUNK_FWD_O_A5_MIN_GVA_RATIO = GDN::CHUNK_FWD_O_A5_MIN_GVA_RATIO;
static constexpr int64_t CHUNK_FWD_O_A5_MAX_GVA_RATIO = GDN::CHUNK_FWD_O_A5_MAX_GVA_RATIO;

static constexpr size_t CHUNK_FWD_O_QKV_DIM_NUM = 4;
static constexpr size_t CHUNK_FWD_O_H_DIM_NUM = 5;
static constexpr size_t CHUNK_FWD_O_G_DIM_NUM = 3;
static constexpr size_t CHUNK_FWD_O_SEQLENS_DIM_NUM = 1;
static constexpr size_t CHUNK_FWD_O_CHUNK_OFFSETS_DIM_NUM = 1;

static constexpr size_t CHUNK_FWD_O_DIM_BATCH = 0;
static constexpr size_t CHUNK_FWD_O_DIM_HEAD_NUM = 1;
static constexpr size_t CHUNK_FWD_O_DIM_SEQLEN = 2;
static constexpr size_t CHUNK_FWD_O_DIM_HEAD_DIM = 3;
static constexpr size_t CHUNK_FWD_O_H_DIM_CHUNKS = 1;
static constexpr size_t CHUNK_FWD_O_H_DIM_HEAD_NUM = 2;
static constexpr size_t CHUNK_FWD_O_H_DIM_K = 3;
static constexpr size_t CHUNK_FWD_O_H_DIM_V = 4;

static constexpr int64_t CHUNK_FWD_O_DTYPE_FP16 = 0;
static constexpr int64_t CHUNK_FWD_O_DTYPE_BF16 = 1;
static constexpr int64_t CHUNK_FWD_O_DTYPE_FP32 = 2;

static inline const char *ChunkFwdODtypeName(int64_t dtype)
{
    switch (dtype) {
        case CHUNK_FWD_O_DTYPE_FP16: return "FLOAT16";
        case CHUNK_FWD_O_DTYPE_BF16: return "BFLOAT16";
        case CHUNK_FWD_O_DTYPE_FP32: return "FLOAT";
        default: return "unknown";
    }
}

static constexpr size_t CHUNK_FWD_O_WORKSPACE_RSV_BYTE = 16 * 1024 * 1024;
static constexpr size_t CHUNK_FWD_O_GM_ALIGN = 512;
static constexpr int64_t CHUNK_FWD_O_PINGPONG_STAGES = 2;
static constexpr int64_t CHUNK_FWD_O_CHUNK_OFFSETS_PAIR_SIZE = 2;
static constexpr int64_t CHUNK_FWD_O_MAX_V_HEAD_DIM = 256;

static constexpr const char *const CHUNK_FWD_O_INPUT_Q_NAME = "q";
static constexpr const char *const CHUNK_FWD_O_INPUT_K_NAME = "k";
static constexpr const char *const CHUNK_FWD_O_INPUT_V_NAME = "v";
static constexpr const char *const CHUNK_FWD_O_INPUT_H_NAME = "h";
static constexpr const char *const CHUNK_FWD_O_INPUT_G_NAME = "g";
static constexpr const char *const CHUNK_FWD_O_INPUT_SEQLENS_NAME = "cu_seqlens";
static constexpr const char *const CHUNK_FWD_O_INPUT_CHUNK_OFFSETS_NAME = "chunk_offsets";

struct FwdOShapeDims {
    size_t rank = 0;
    int64_t dims[6] = {0, 0, 0, 0, 0, 0};

    size_t GetDimNum() const { return rank; }
    int64_t GetDim(size_t i) const { return i < rank ? dims[i] : 0; }

    static FwdOShapeDims Make1D(int64_t d0) { return FwdOShapeDims{1, {d0, 0, 0, 0, 0, 0}}; }
    static FwdOShapeDims Make3D(int64_t d0, int64_t d1, int64_t d2)
    {
        return FwdOShapeDims{3, {d0, d1, d2, 0, 0, 0}};
    }
    static FwdOShapeDims Make4D(int64_t d0, int64_t d1, int64_t d2, int64_t d3)
    {
        return FwdOShapeDims{4, {d0, d1, d2, d3, 0, 0}};
    }
    static FwdOShapeDims Make5D(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4)
    {
        return FwdOShapeDims{5, {d0, d1, d2, d3, d4, 0}};
    }
};

struct ChunkFwdOTilingContext {
    const char *nodeName = "ChunkFwdO";
    const FwdOShapeDims *qShape = nullptr;
    const FwdOShapeDims *kShape = nullptr;
    const FwdOShapeDims *vShape = nullptr;
    const FwdOShapeDims *hShape = nullptr;
    const FwdOShapeDims *gShape = nullptr;
    const FwdOShapeDims *cuSeqlensShape = nullptr;
    const FwdOShapeDims *chunkOffsetsShape = nullptr;
    double scale = 1.0;
    int64_t chunkSize = 64;
    int64_t dataType = CHUNK_FWD_O_DTYPE_BF16;
    int64_t gDataType = CHUNK_FWD_O_DTYPE_FP32;
    bool useExp2 = false;
    bool stateVFirst = false;
    const char *outputLayout = "BNSD";
    bool isA5 = false;
    uint32_t aicCoreNum = 0;
    size_t sysWorkspaceSize = 0;
    bool isA6 = false;
    bool isA2 = false;
};

class ChunkFwdOTilingProcessor {
    ChunkFwdOTilingContext &ctx_;
    ChunkFwdOTilingData &tiling_;
    size_t workspaceSize_ = 0;
    std::string errorMsg_;

    bool Fail(const std::string &msg)
    {
        errorMsg_ = msg;
        return false;
    }

public:
    explicit ChunkFwdOTilingProcessor(ChunkFwdOTilingContext &ctx, ChunkFwdOTilingData &tiling)
        : ctx_(ctx), tiling_(tiling)
    {
    }

    size_t GetWorkspaceSize() const { return workspaceSize_; }
    const std::string &GetErrorMessage() const { return errorMsg_; }

    uint64_t GetOutputTokenFirst() const
    {
        return static_cast<uint64_t>(tiling_.outputLayout == GDN::CHUNK_FWD_O_LAYOUT_BSND ||
                                     tiling_.outputLayout == GDN::CHUNK_FWD_O_LAYOUT_TND);
    }

    bool IsVariableLength() const
    {
        return ctx_.cuSeqlensShape != nullptr || ctx_.chunkOffsetsShape != nullptr;
    }

    bool RequiredInputDimNumCheck(const FwdOShapeDims *curShape, size_t validDimNum, const char *inputName)
    {
        if (curShape == nullptr) {
            return Fail(std::string(inputName) + " must not be nullptr");
        }
        if (curShape->GetDimNum() != validDimNum) {
            return Fail(std::string(inputName) + " rank mismatch");
        }
        for (size_t i = 0; i < validDimNum; ++i) {
            if (curShape->GetDim(i) <= 0) {
                return Fail(std::string(inputName) + " dims must be positive");
            }
        }
        return true;
    }

    bool PreCheck()
    {
        return RequiredInputDimNumCheck(ctx_.qShape, CHUNK_FWD_O_QKV_DIM_NUM, CHUNK_FWD_O_INPUT_Q_NAME) &&
               RequiredInputDimNumCheck(ctx_.kShape, CHUNK_FWD_O_QKV_DIM_NUM, CHUNK_FWD_O_INPUT_K_NAME) &&
               RequiredInputDimNumCheck(ctx_.vShape, CHUNK_FWD_O_QKV_DIM_NUM, CHUNK_FWD_O_INPUT_V_NAME) &&
               RequiredInputDimNumCheck(ctx_.hShape, CHUNK_FWD_O_H_DIM_NUM, CHUNK_FWD_O_INPUT_H_NAME) &&
               RequiredInputDimNumCheck(ctx_.gShape, CHUNK_FWD_O_G_DIM_NUM, CHUNK_FWD_O_INPUT_G_NAME);
    }

    bool ShapeCheck()
    {
        const FwdOShapeDims &qShape = *ctx_.qShape;
        const FwdOShapeDims &kShape = *ctx_.kShape;
        const FwdOShapeDims &vShape = *ctx_.vShape;
        const FwdOShapeDims &hShape = *ctx_.hShape;
        const FwdOShapeDims &gShape = *ctx_.gShape;

        if (qShape.GetDim(CHUNK_FWD_O_DIM_BATCH) != kShape.GetDim(CHUNK_FWD_O_DIM_BATCH) ||
            qShape.GetDim(CHUNK_FWD_O_DIM_HEAD_NUM) != kShape.GetDim(CHUNK_FWD_O_DIM_HEAD_NUM) ||
            qShape.GetDim(CHUNK_FWD_O_DIM_SEQLEN) != kShape.GetDim(CHUNK_FWD_O_DIM_SEQLEN) ||
            qShape.GetDim(CHUNK_FWD_O_DIM_HEAD_DIM) != kShape.GetDim(CHUNK_FWD_O_DIM_HEAD_DIM)) {
            return Fail("q and k must have the same shape");
        }
        if (qShape.GetDim(CHUNK_FWD_O_DIM_BATCH) != vShape.GetDim(CHUNK_FWD_O_DIM_BATCH) ||
            qShape.GetDim(CHUNK_FWD_O_DIM_SEQLEN) != vShape.GetDim(CHUNK_FWD_O_DIM_SEQLEN)) {
            return Fail("q and v must have the same batch and seqlen");
        }
        if (vShape.GetDim(CHUNK_FWD_O_DIM_BATCH) != gShape.GetDim(CHUNK_FWD_O_DIM_BATCH) ||
            vShape.GetDim(CHUNK_FWD_O_DIM_HEAD_NUM) != gShape.GetDim(CHUNK_FWD_O_DIM_HEAD_NUM) ||
            vShape.GetDim(CHUNK_FWD_O_DIM_SEQLEN) != gShape.GetDim(CHUNK_FWD_O_DIM_SEQLEN)) {
            return Fail("g must be [B, HV, T]");
        }
        const int64_t hK = hShape.GetDim(ctx_.stateVFirst ? CHUNK_FWD_O_H_DIM_V : CHUNK_FWD_O_H_DIM_K);
        const int64_t hV = hShape.GetDim(ctx_.stateVFirst ? CHUNK_FWD_O_H_DIM_K : CHUNK_FWD_O_H_DIM_V);
        if (hShape.GetDim(CHUNK_FWD_O_DIM_BATCH) != vShape.GetDim(CHUNK_FWD_O_DIM_BATCH) ||
            hShape.GetDim(CHUNK_FWD_O_H_DIM_HEAD_NUM) != vShape.GetDim(CHUNK_FWD_O_DIM_HEAD_NUM) ||
            hK != qShape.GetDim(CHUNK_FWD_O_DIM_HEAD_DIM) ||
            hV != vShape.GetDim(CHUNK_FWD_O_DIM_HEAD_DIM)) {
            return Fail("h shape mismatch");
        }
        if (vShape.GetDim(CHUNK_FWD_O_DIM_HEAD_NUM) % qShape.GetDim(CHUNK_FWD_O_DIM_HEAD_NUM) != 0) {
            return Fail("vNumHead must be divisible by kNumHead");
        }
        if (vShape.GetDim(CHUNK_FWD_O_DIM_HEAD_DIM) > CHUNK_FWD_O_MAX_V_HEAD_DIM) {
            return Fail("vHeadDim exceeds max supported size");
        }
        return true;
    }

    static size_t AlignWorkspaceSize(size_t value)
    {
        return (value + CHUNK_FWD_O_GM_ALIGN) / CHUNK_FWD_O_GM_ALIGN * CHUNK_FWD_O_GM_ALIGN;
    }

    bool CommonTiling()
    {
        const FwdOShapeDims &qShape = *ctx_.qShape;
        const FwdOShapeDims &vShape = *ctx_.vShape;

        tiling_.seqlen = qShape.GetDim(CHUNK_FWD_O_DIM_SEQLEN);
        tiling_.kNumHead = qShape.GetDim(CHUNK_FWD_O_DIM_HEAD_NUM);
        tiling_.vNumHead = vShape.GetDim(CHUNK_FWD_O_DIM_HEAD_NUM);
        tiling_.kHeadDim = qShape.GetDim(CHUNK_FWD_O_DIM_HEAD_DIM);
        tiling_.vHeadDim = vShape.GetDim(CHUNK_FWD_O_DIM_HEAD_DIM);
        tiling_.scale = static_cast<float>(ctx_.scale);
        tiling_.chunkSize = ctx_.chunkSize;
        tiling_.dataType = ctx_.dataType;
        tiling_.gDataType = ctx_.gDataType;

        if (tiling_.chunkSize <= 0) {
            return Fail("chunkSize must be positive");
        }
        if (IsVariableLength()) {
            if (!RequiredInputDimNumCheck(ctx_.cuSeqlensShape, CHUNK_FWD_O_SEQLENS_DIM_NUM,
                                          CHUNK_FWD_O_INPUT_SEQLENS_NAME) ||
                !RequiredInputDimNumCheck(ctx_.chunkOffsetsShape, CHUNK_FWD_O_CHUNK_OFFSETS_DIM_NUM,
                                          CHUNK_FWD_O_INPUT_CHUNK_OFFSETS_NAME)) {
                return false;
            }
            if (ctx_.chunkOffsetsShape->GetDim(CHUNK_FWD_O_DIM_BATCH) % CHUNK_FWD_O_CHUNK_OFFSETS_PAIR_SIZE != 0) {
                return Fail("chunk_offsets dim 0 must be divisible by 2");
            }
            tiling_.isVariedLen = 1;
            tiling_.shapeBatch = 1;
            tiling_.tokenBatch = ctx_.cuSeqlensShape->GetDim(CHUNK_FWD_O_DIM_BATCH) - 1;
            if (tiling_.tokenBatch <= 0) {
                return Fail("tokenBatch must be positive");
            }
        } else {
            tiling_.isVariedLen = 0;
            tiling_.shapeBatch = qShape.GetDim(CHUNK_FWD_O_DIM_BATCH);
            tiling_.tokenBatch = 1;
        }
        return true;
    }

    bool OptimizedShapeCheck(const char *arch)
    {
        if (tiling_.chunkSize != CHUNK_FWD_O_A5_BT) {
            return Fail(std::string(arch) + " requires chunkSize=64");
        }
        if (tiling_.kHeadDim != CHUNK_FWD_O_A5_K || tiling_.vHeadDim != CHUNK_FWD_O_A5_V) {
            return Fail(std::string(arch) + " requires K=V=128");
        }
        if (ctx_.dataType != CHUNK_FWD_O_DTYPE_BF16) {
            return Fail(std::string(arch) + " chunk_fwd_o requires q/k/v/h in bf16");
        }
        if (ctx_.gDataType != CHUNK_FWD_O_DTYPE_FP32 && ctx_.gDataType != CHUNK_FWD_O_DTYPE_BF16) {
            return Fail(std::string(arch) + " chunk_fwd_o requires g in fp32 or bf16");
        }
        const int64_t headRatio = tiling_.vNumHead / tiling_.kNumHead;
        if (headRatio < CHUNK_FWD_O_A5_MIN_GVA_RATIO || headRatio > CHUNK_FWD_O_A5_MAX_GVA_RATIO) {
            return Fail(std::string(arch) + " chunk_fwd_o requires HV/HK in [1,16]");
        }
        return true;
    }

    bool LayoutCheck()
    {
        const char *layout = ctx_.outputLayout == nullptr ? "BNSD" : ctx_.outputLayout;
        const bool fusedA2Bsnd = ctx_.isA2 && std::strcmp(layout, GDN::kFusedA2BsndOutput) == 0;
        if (std::strcmp(layout, "BNSD") == 0) {
            tiling_.outputLayout = GDN::CHUNK_FWD_O_LAYOUT_BNSD;
        } else if (std::strcmp(layout, "BSND") == 0 || fusedA2Bsnd) {
            tiling_.outputLayout = GDN::CHUNK_FWD_O_LAYOUT_BSND;
        } else if (std::strcmp(layout, "TND") == 0) {
            tiling_.outputLayout = GDN::CHUNK_FWD_O_LAYOUT_TND;
        } else if (std::strcmp(layout, "NTD") == 0) {
            tiling_.outputLayout = GDN::CHUNK_FWD_O_LAYOUT_NTD;
        } else {
            return Fail("output_layout must be one of BNSD, BSND, TND or NTD");
        }

        const bool tokenFirst = GetOutputTokenFirst() != 0;
        const bool useOptimizedLayout = tokenFirst && (ctx_.isA5 || ctx_.isA6);
        if (tokenFirst && !useOptimizedLayout && !fusedA2Bsnd) {
            return Fail("BSND/TND output requires A5/A6");
        }
        if (ctx_.useExp2 && !useOptimizedLayout) {
            return Fail("use_exp2=true requires A5/A6 BSND/TND optimized path");
        }
        if (ctx_.stateVFirst && !useOptimizedLayout) {
            return Fail("state_v_first=true requires A5/A6 BSND/TND optimized path");
        }
        return true;
    }

    static int64_t CeilDiv(int64_t a, int64_t b) { return b == 0 ? 0 : (a + b - 1) / b; }

    bool OptimizedChunkTiling()
    {
        if (IsVariableLength()) {
            tiling_.chunkNum =
                ctx_.chunkOffsetsShape->GetDim(CHUNK_FWD_O_DIM_BATCH) / CHUNK_FWD_O_CHUNK_OFFSETS_PAIR_SIZE;
            tiling_.numChunksPerBatch = 0;
        } else {
            tiling_.numChunksPerBatch = CeilDiv(tiling_.seqlen, tiling_.chunkSize);
            tiling_.chunkNum = tiling_.shapeBatch * tiling_.numChunksPerBatch;
        }
        tiling_.hvPerHk = tiling_.vNumHead / tiling_.kNumHead;
        return true;
    }

    bool WorkspaceTilingOptimized()
    {
        const size_t aPrimeBytes =
            static_cast<size_t>(ctx_.aicCoreNum) * static_cast<size_t>(GDN::CHUNK_FWD_O_APRIME_WORKSPACE_BYTES);
        tiling_.aPrimeWorkspaceOffset = 0;
        workspaceSize_ = ctx_.sysWorkspaceSize + aPrimeBytes;
        return true;
    }

    bool WorkspaceTiling()
    {
        size_t workspaceOffset = ctx_.sysWorkspaceSize;
        workspaceOffset += CHUNK_FWD_O_WORKSPACE_RSV_BYTE;

        tiling_.vWorkspaceOffset = static_cast<int64_t>(workspaceOffset);
        workspaceOffset += AlignWorkspaceSize(static_cast<size_t>(ctx_.aicCoreNum) * tiling_.chunkSize *
                                              tiling_.vHeadDim * sizeof(float) * CHUNK_FWD_O_PINGPONG_STAGES);

        tiling_.hWorkspaceOffset = static_cast<int64_t>(workspaceOffset);
        workspaceOffset += AlignWorkspaceSize(static_cast<size_t>(ctx_.aicCoreNum) * tiling_.chunkSize *
                                              tiling_.vHeadDim * sizeof(float) * CHUNK_FWD_O_PINGPONG_STAGES);

        tiling_.attnWorkspaceOffset = static_cast<int64_t>(workspaceOffset);
        workspaceOffset += AlignWorkspaceSize(static_cast<size_t>(ctx_.aicCoreNum) * tiling_.chunkSize *
                                              tiling_.chunkSize * sizeof(float) * CHUNK_FWD_O_PINGPONG_STAGES);

        tiling_.aftermaskWorkspaceOffset = static_cast<int64_t>(workspaceOffset);
        workspaceOffset += AlignWorkspaceSize(static_cast<size_t>(ctx_.aicCoreNum) * tiling_.chunkSize *
                                              tiling_.chunkSize * sizeof(float) * CHUNK_FWD_O_PINGPONG_STAGES);

        tiling_.maskWorkspaceOffset = static_cast<int64_t>(workspaceOffset);
        workspaceOffset += AlignWorkspaceSize(static_cast<size_t>(tiling_.chunkSize) * tiling_.chunkSize);

        workspaceOffset += CHUNK_FWD_O_WORKSPACE_RSV_BYTE;
        workspaceSize_ = workspaceOffset;
        return true;
    }

    bool Process()
    {
        if (!PreCheck() || !ShapeCheck() || !CommonTiling()) {
            return false;
        }
        tiling_.stateVFirst = ctx_.stateVFirst ? 1 : 0;
        if (!LayoutCheck()) {
            return false;
        }
        if (GetOutputTokenFirst() != 0 && (ctx_.isA5 || ctx_.isA6)) {
            if (ctx_.isA5) {
                if (!OptimizedShapeCheck("A5") || !OptimizedChunkTiling()) {
                    return false;
                }
                tiling_.taskGroupSize = tiling_.hvPerHk == 3 ? 3 : 4;
                return WorkspaceTilingOptimized();
            }
            if (!OptimizedShapeCheck("A6") || !OptimizedChunkTiling()) {
                return false;
            }
            tiling_.taskGroupSize = GDN::CHUNK_FWD_O_A6_HEAD_COUNT;
            return WorkspaceTilingOptimized();
        }
        return WorkspaceTiling();
    }
};

struct ChunkFwdOPlan {
    ChunkFwdOTilingData tiling{};
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    bool outputTokenFirst = false;
};

inline bool BuildChunkFwdOPlan(
    int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t chunkNum,
    int64_t dataType, int64_t gDataType,
    double scale, int64_t chunkSize, bool useExp2, bool stateVFirst, const char *outputLayout,
    bool isVariable, int64_t cuSeqlensLen, int64_t chunkOffsetsLen,
    uint32_t aicCoreNum, size_t sysWorkspaceSize, bool isA2, bool isA5, bool isA6,
    ChunkFwdOPlan &plan)
{
    if (aicCoreNum == 0) {
        return false;
    }
    FwdOShapeDims qDims = FwdOShapeDims::Make4D(B, HK, T, K);
    FwdOShapeDims kDims = qDims;
    FwdOShapeDims vDims = FwdOShapeDims::Make4D(B, HV, T, V);
    FwdOShapeDims hDims = stateVFirst
        ? FwdOShapeDims::Make5D(B, chunkNum, HV, V, K)
        : FwdOShapeDims::Make5D(B, chunkNum, HV, K, V);
    FwdOShapeDims gDims = FwdOShapeDims::Make3D(B, HV, T);
    FwdOShapeDims cuDims = FwdOShapeDims::Make1D(cuSeqlensLen);
    FwdOShapeDims offDims = FwdOShapeDims::Make1D(chunkOffsetsLen);

    ChunkFwdOTilingContext ctx{};
    ctx.qShape = &qDims;
    ctx.kShape = &kDims;
    ctx.vShape = &vDims;
    ctx.hShape = &hDims;
    ctx.gShape = &gDims;
    ctx.cuSeqlensShape = isVariable ? &cuDims : nullptr;
    ctx.chunkOffsetsShape = isVariable ? &offDims : nullptr;
    ctx.scale = scale;
    ctx.chunkSize = chunkSize;
    ctx.dataType = dataType;
    ctx.gDataType = gDataType;
    ctx.useExp2 = useExp2;
    ctx.stateVFirst = stateVFirst;
    ctx.outputLayout = outputLayout;
    ctx.isA5 = isA5;
    ctx.isA6 = isA6;
    ctx.isA2 = isA2;
    ctx.aicCoreNum = aicCoreNum;
    ctx.sysWorkspaceSize = sysWorkspaceSize;

    plan = {};
    ChunkFwdOTilingProcessor proc(ctx, plan.tiling);
    if (!proc.Process()) {
        return false;
    }
    plan.blockDim = aicCoreNum;
    plan.workspaceSize = proc.GetWorkspaceSize();
    plan.outputTokenFirst = proc.GetOutputTokenFirst() != 0;
    return true;
}

} // namespace optiling

#endif // CHUNK_FWD_O_TILING_PROCESSOR_H
