/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "op_common/log/log.h"

#include <cstring>

#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "chunk_fwd_h.h"

#include <initializer_list>
#include <vector>

#include "aclnn/acl_meta.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ChunkFwdH);

namespace {

op::Shape MakeShape(std::initializer_list<int64_t> dims)
{
    op::Shape shape;
    for (int64_t dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

} // namespace

const std::array<const aclTensor *, 3> ChunkFwdHWithCheckpoint(
    const aclTensor *k,
    const aclTensor *w,
    const aclTensor *u,
    const aclTensor *g,
    const aclTensor *gkOptional,
    const aclTensor *initialStateOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    bool outputFinalState,
    int64_t chunkSize,
    bool saveNewValue,
    bool useExp2,
    bool stateVFirst,
    const aclTensor *hOut,
    const aclTensor *vNewOut,
    const aclTensor *finalStateOut,
    const aclIntArray *checkpointOffsetsOptional,
    const aclTensor *checkpointStateOut,
    bool storeCheckpoint,
    aclOpExecutor *executor,
    const char *layout)
{
    if (layout == nullptr ||
        (std::strcmp(layout, "BNSD") != 0 && std::strcmp(layout, "BSND") != 0 &&
         std::strcmp(layout, "NTD") != 0 && std::strcmp(layout, "TND") != 0)) {
        OP_LOGE_WITH_INVALID_ATTR("ChunkFwdH", "layout", layout == nullptr ? "nullptr" : layout,
                                  "BNSD, BSND, NTD or TND");
        return {nullptr, nullptr, nullptr};
    }
    L0_DFX(ChunkFwdH, k, w, u, g, gkOptional, initialStateOptional, cuSeqlensOptional,
           chunkIndicesOptional, checkpointOffsetsOptional, outputFinalState, chunkSize,
           saveNewValue, useExp2, stateVFirst, storeCheckpoint, hOut, vNewOut, finalStateOut,
           checkpointStateOut, layout);

    const aclTensor *actualCuSeqlens = nullptr;
    if (cuSeqlensOptional) {
        actualCuSeqlens = executor->ConvertToTensor(cuSeqlensOptional, DataType::DT_INT64);
        if (actualCuSeqlens == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "ChunkFwdH", "Convert cuSeqlens to tensor",
                "internal stage execution failed");
                return {nullptr, nullptr, nullptr};
        }
        const_cast<aclTensor *>(actualCuSeqlens)->SetStorageFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCuSeqlens)->SetViewFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCuSeqlens)->SetOriginalFormat(Format::FORMAT_ND);
    } else {
        actualCuSeqlens = nullptr;
    }

    const aclTensor *actualChunkIndices = nullptr;
    if (chunkIndicesOptional) {
        actualChunkIndices = executor->ConvertToTensor(chunkIndicesOptional, DataType::DT_INT64);
        if (actualChunkIndices == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "ChunkFwdH", "Convert chunkIndices to tensor",
                "internal stage execution failed");
                return {nullptr, nullptr, nullptr};
        }
        const_cast<aclTensor *>(actualChunkIndices)->SetStorageFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualChunkIndices)->SetViewFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualChunkIndices)->SetOriginalFormat(Format::FORMAT_ND);
    } else {
        actualChunkIndices = nullptr;
    }

    const aclTensor *actualCheckpointOffsets = nullptr;
    if (storeCheckpoint && checkpointOffsetsOptional != nullptr) {
        actualCheckpointOffsets = executor->ConvertToTensor(checkpointOffsetsOptional, DataType::DT_INT64);
        if (actualCheckpointOffsets == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "ChunkFwdH", "Convert checkpointOffsets to tensor",
                "internal stage execution failed");
            return {nullptr, nullptr, nullptr};
        }
        const_cast<aclTensor *>(actualCheckpointOffsets)->SetStorageFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCheckpointOffsets)->SetViewFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCheckpointOffsets)->SetOriginalFormat(Format::FORMAT_ND);
    } else {
        actualCheckpointOffsets = nullptr;
    }

    const auto &kShape = k->GetViewShape();
    const auto &uShape = u->GetViewShape();
    const size_t headDim = (std::strcmp(layout, "BSND") == 0 || std::strcmp(layout, "TND") == 0) ? 2 : 1;
    const size_t sequenceDim = (std::strcmp(layout, "BSND") == 0 || std::strcmp(layout, "TND") == 0) ? 1 : 2;
    const int64_t logicalBatch = kShape.GetDim(0);
    const int64_t logicalKHeads = kShape.GetDim(headDim);
    const int64_t logicalSeqlen = kShape.GetDim(sequenceDim);
    const int64_t logicalKDim = kShape.GetDim(3);
    // u is an internal head-major [B,HV,T,V] tensor even when the public
    // q/k/v tensors are sequence-major; only k follows layout here.
    const int64_t logicalVHeads = uShape.GetDim(1);
    const int64_t logicalVDim = uShape.GetDim(3);
    const DataType stateType =
        initialStateOptional != nullptr ? initialStateOptional->GetDataType()
        : (finalStateOut != nullptr     ? finalStateOut->GetDataType()
        : (checkpointStateOut != nullptr ? checkpointStateOut->GetDataType()
                                         : DataType::DT_FLOAT));
    const aclTensor *finalStateOutKernel = finalStateOut;
    if (finalStateOutKernel == nullptr) {
        finalStateOutKernel = executor->AllocTensor(MakeShape({0}), stateType, Format::FORMAT_ND);
        if (finalStateOutKernel == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "ChunkFwdH", "finalStateOut",
                "tensor allocation failed");
            return {nullptr, nullptr, nullptr};
        }
    }
    const aclTensor *checkpointStateOutKernel = checkpointStateOut;
    if (checkpointStateOutKernel == nullptr) {
        checkpointStateOutKernel = executor->AllocTensor(MakeShape({0}), stateType, Format::FORMAT_ND);
        if (checkpointStateOutKernel == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "ChunkFwdH", "checkpointStateOut",
                "tensor allocation failed");
            return {nullptr, nullptr, nullptr};
        }
    }
    // P1 varlen balanced partition: cu_seqlens is host-readable here, so the
    // per-sequence chunk counts travel to the tiling function as a ListInt
    // attr (attr #11). Dense calls pass an empty list and the tiling keeps the
    // uniform head partition. The attr array is executor-owned (AllocIntArray)
    // and freed with the executor.
    std::vector<int64_t> seqChunkCounts;
    if (cuSeqlensOptional != nullptr) {
        seqChunkCounts.reserve(cuSeqlensOptional->Size());
        for (size_t seq = 0; seq + 1 < cuSeqlensOptional->Size(); ++seq) {
            const int64_t length = (*cuSeqlensOptional)[seq + 1] - (*cuSeqlensOptional)[seq];
            seqChunkCounts.push_back((length + chunkSize - 1) / chunkSize);
        }
    }
    int64_t emptySeqChunkCounts = 0;
    const aclIntArray *seqChunkCountsAttr = seqChunkCounts.empty()
        ? executor->AllocIntArray(&emptySeqChunkCounts, 0)
        : executor->AllocIntArray(seqChunkCounts.data(), seqChunkCounts.size());

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ChunkFwdH,
        OP_INPUT(k, w, u, g, gkOptional, initialStateOptional, actualCuSeqlens,
                 actualChunkIndices, actualCheckpointOffsets),
        OP_OUTPUT(hOut, vNewOut, finalStateOutKernel, checkpointStateOutKernel),
        OP_ATTR(outputFinalState, chunkSize, saveNewValue, useExp2, stateVFirst,
                logicalBatch, logicalSeqlen,
                logicalKHeads, logicalVHeads, logicalKDim, logicalVDim, seqChunkCountsAttr,
                layout, storeCheckpoint));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "ChunkFwdH", "Kernel Launch",
            "kernel launch failed");
        return {nullptr, nullptr, nullptr};
    }
    return {hOut, vNewOut, finalStateOut};
}

const std::array<const aclTensor *, 3> ChunkFwdH(
    const aclTensor *k,
    const aclTensor *w,
    const aclTensor *u,
    const aclTensor *g,
    const aclTensor *gkOptional,
    const aclTensor *initialStateOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    bool outputFinalState,
    int64_t chunkSize,
    bool saveNewValue,
    bool useExp2,
    bool stateVFirst,
    const aclTensor *hOut,
    const aclTensor *vNewOut,
    const aclTensor *finalStateOut,
    aclOpExecutor *executor,
    const char *layout)
{
    return ChunkFwdHWithCheckpoint(
        k, w, u, g, gkOptional, initialStateOptional, cuSeqlensOptional, chunkIndicesOptional,
        outputFinalState, chunkSize, saveNewValue, useExp2, stateVFirst, hOut, vNewOut,
        finalStateOut, nullptr, nullptr, false, executor, layout);
}

} // namespace l0op
