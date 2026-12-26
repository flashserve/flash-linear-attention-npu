/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "op_common/log/log.h"
#include "chunk_kda_fwd_fused.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

// l0op::Exp 在 CANN libopapi.so 有导出符号，仓库 vendor 头未含 exp.h。
namespace l0op {
const aclTensor *Exp(const aclTensor *x, aclOpExecutor *executor);
}

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ChunkKdaFwdFused);

const aclTensor *KdaChunkForwardFused(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g,
    const aclTensor *beta, const aclTensor *aLog, const aclTensor *dtBias,
    const aclTensor *initialState, double scale, double lowerBound,
    const aclTensor *o, const aclTensor *finalState, const aclTensor *aqk, const aclTensor *akk,
    const aclTensor *gk, const aclTensor *qg, const aclTensor *kg, const aclTensor *vNew, const aclTensor *h,
    const aclTensor *qHat, const aclTensor *kHat, const aclTensor *qRstd, const aclTensor *kRstd,
    const aclTensor *betaEff, const aclIntArray *cuSeqlens, aclOpExecutor *executor, const char *layout)
{
    L0_DFX(KdaChunkForwardFused, q, k, v, g, beta, aLog, dtBias, initialState,
           scale, lowerBound, o, finalState, aqk, akk, gk, qg, kg, vNew, h,
           qHat, kHat, qRstd, kRstd, betaEff);

    const aclTensor *aLogExp = l0op::Exp(aLog, executor);
    if (aLogExp == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "ChunkKdaFwdFused", "Exp",
            "L0 interface execution failed");
            return nullptr;
    }
    const aclTensor *actualCuSeqlens = nullptr;
    if (cuSeqlens != nullptr) {
        actualCuSeqlens = executor->ConvertToTensor(cuSeqlens, DataType::DT_INT64);
        if (actualCuSeqlens == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "ChunkKdaFwdFused", "cu_seqlens to tensor",
                "internal stage execution failed");
                return nullptr;
        }
        const_cast<aclTensor *>(actualCuSeqlens)->SetStorageFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCuSeqlens)->SetViewFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCuSeqlens)->SetOriginalFormat(Format::FORMAT_ND);
    }

    // Akk 是可选公开输出，但 fused kernel 的计算流水仍会实际写出它。
    // 缺省时按 Aqk 的完整形状分配内部缓冲区，不能用 1 元素 dummy，否则越界。
    const aclTensor *akkCompute = akk;
    if (akkCompute == nullptr) {
        if (aqk == nullptr) {
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_NULLPTR,
                                   "KdaChunkForwardFused requires aqk to allocate internal Akk.");
            return nullptr;
        }
        akkCompute = executor->AllocTensor(aqk->GetViewShape(), aqk->GetDataType(), Format::FORMAT_ND);
        if (akkCompute == nullptr) {
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                                   "failed to allocate internal Akk output.");
            return nullptr;
        }
    }

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ChunkKdaFwdFused,
        OP_INPUT(q, k, v, g, beta, aLogExp, dtBias, initialState, actualCuSeqlens),
        OP_OUTPUT(o, finalState, aqk, akkCompute, gk, qg, kg, vNew, h,
                  qHat, kHat, qRstd, kRstd, betaEff),
        OP_ATTR(layout, scale, static_cast<float>(lowerBound)));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "ChunkKdaFwdFused", "Kernel Launch",
            "kernel launch failed");
        return nullptr;
    }
    return o;
}

} // namespace l0op
