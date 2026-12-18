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
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "chunk_gated_delta_rule_fwd_h.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ChunkGatedDeltaRuleFwdH);

const std::array<const aclTensor *, 3> ChunkGatedDeltaRuleFwdH(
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
    const aclTensor *hOut,
    const aclTensor *vNewOut,
    const aclTensor *finalStateOut,
    aclOpExecutor *executor)
{
    L0_DFX(ChunkGatedDeltaRuleFwdH, k, w, u, g, gkOptional, initialStateOptional, cuSeqlensOptional,
           chunkIndicesOptional, outputFinalState, chunkSize, hOut, vNewOut, finalStateOut);

    const aclTensor *actualCuSeqlens = nullptr;
    if (cuSeqlensOptional) {
        actualCuSeqlens = executor->ConvertToTensor(cuSeqlensOptional, DataType::DT_INT64);
        const_cast<aclTensor *>(actualCuSeqlens)->SetStorageFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCuSeqlens)->SetViewFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCuSeqlens)->SetOriginalFormat(Format::FORMAT_ND);
    } else {
        actualCuSeqlens = nullptr;
    }

    const aclTensor *actualChunkIndices = nullptr;
    if (chunkIndicesOptional) {
        actualChunkIndices = executor->ConvertToTensor(chunkIndicesOptional, DataType::DT_INT64);
        const_cast<aclTensor *>(actualChunkIndices)->SetStorageFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualChunkIndices)->SetViewFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualChunkIndices)->SetOriginalFormat(Format::FORMAT_ND);
    } else {
        actualChunkIndices = nullptr;
    }

    const auto &kShape = k->GetViewShape();
    const auto &uShape = u->GetViewShape();
    const int64_t logicalBatch = kShape.GetDim(0);
    const int64_t logicalKHeads = kShape.GetDim(1);
    const int64_t logicalSeqlen = kShape.GetDim(2);
    const int64_t logicalKDim = kShape.GetDim(3);
    const int64_t logicalVHeads = uShape.GetDim(1);
    const int64_t logicalVDim = uShape.GetDim(3);
    const aclTensor *stateArg = finalStateOut;
    if (stateArg == nullptr && !outputFinalState &&
        GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510) {
        // Keep the optional output slot before workspace and tiling in the A5 launch ABI.
        op::Shape placeholderShape;
        placeholderShape.AppendDim(1);
        const auto dtype = initialStateOptional == nullptr ? DataType::DT_FLOAT : initialStateOptional->GetDataType();
        stateArg = executor->AllocTensor(placeholderShape, dtype, Format::FORMAT_ND);
        if (stateArg == nullptr) {
            return {nullptr, nullptr, nullptr};
        }
    }
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ChunkGatedDeltaRuleFwdH,
        OP_INPUT(k, w, u, g, gkOptional, initialStateOptional, actualCuSeqlens, actualChunkIndices),
        OP_OUTPUT(hOut, vNewOut, stateArg),
        OP_ATTR(outputFinalState, chunkSize, logicalBatch, logicalSeqlen,
                logicalKHeads, logicalVHeads, logicalKDim, logicalVDim));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "ChunkGatedDeltaRuleFwdH", "Kernel Launch",
            "kernel launch failed");
        return {nullptr, nullptr, nullptr};
    }
    return {hOut, vNewOut, finalStateOut};
}

} // namespace l0op
