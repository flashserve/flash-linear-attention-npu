/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#include "chunk_kda_fwd_prepare.h"

#include <cstdint>
#include <initializer_list>

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ChunkKdaFwdPrepare);

namespace {

op::Shape MakeShape(std::initializer_list<int64_t> dims)
{
    op::Shape shape;
    for (int64_t dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

const aclTensor *OutputOrEmptyDescriptor(const aclTensor *output,
                                         DataType dtype,
                                         aclOpExecutor *executor)
{
    if (output != nullptr) {
        return output;
    }
    return executor->AllocTensor(MakeShape({0}), dtype, Format::FORMAT_ND);
}

const aclTensor *ConvertIntArrayToTensor(const aclIntArray *array,
                                         aclOpExecutor *executor)
{
    if (array == nullptr) {
        return nullptr;
    }
    const aclTensor *tensor =
        executor->ConvertToTensor(array, DataType::DT_INT64);
    if (tensor == nullptr) {
        return nullptr;
    }
    auto *mutableTensor = const_cast<aclTensor *>(tensor);
    mutableTensor->SetStorageFormat(Format::FORMAT_ND);
    mutableTensor->SetViewFormat(Format::FORMAT_ND);
    mutableTensor->SetOriginalFormat(Format::FORMAT_ND);
    return tensor;
}

} // namespace

ChunkKdaFwdPrepareOutputs ChunkKdaFwdPrepare(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    const char *layout,
    double scale,
    int64_t chunkSize,
    double epsilon,
    bool useQkL2normInKernel,
    bool useGateInKernel,
    bool useBetaSigmoidInKernel,
    bool allowNegEigval,
    bool safeGate,
    double lowerBound,
    bool useExp2,
    const aclTensor *gkOut,
    const aclTensor *aqkOut,
    const aclTensor *akkOut,
    const aclTensor *wOut,
    const aclTensor *uOut,
    const aclTensor *qgOut,
    const aclTensor *kgOut,
    const aclTensor *qgScaledOut,
    const aclTensor *qHatOut,
    const aclTensor *kHatOut,
    const aclTensor *qRstdOut,
    const aclTensor *kRstdOut,
    const aclTensor *betaEffOut,
    int64_t outputMode,
    aclOpExecutor *executor)
{
    L0_DFX(ChunkKdaFwdPrepare, q, k, v, g, beta, aLogOptional,
           dtBiasOptional, cuSeqlensOptional, chunkIndicesOptional, layout,
           scale, chunkSize, epsilon, useQkL2normInKernel, useGateInKernel,
           useBetaSigmoidInKernel, allowNegEigval, safeGate, lowerBound,
           useExp2, gkOut, aqkOut, akkOut, wOut, uOut, qgOut, kgOut,
           qgScaledOut, qHatOut, kHatOut, qRstdOut, kRstdOut, betaEffOut,
           outputMode);

    const aclTensor *cuSeqlens =
        ConvertIntArrayToTensor(cuSeqlensOptional, executor);
    const aclTensor *chunkIndices =
        ConvertIntArrayToTensor(chunkIndicesOptional, executor);
    if ((cuSeqlensOptional != nullptr && cuSeqlens == nullptr) ||
        (chunkIndicesOptional != nullptr && chunkIndices == nullptr)) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR,
                "转换 cu_seqlens/chunk_indices 到 Tensor 失败。");
        return {};
    }

    const float scaleAttr = static_cast<float>(scale);
    const float epsilonAttr = static_cast<float>(epsilon);
    const float lowerBoundAttr = static_cast<float>(lowerBound);

    const auto &qShape = q->GetViewShape();
    const auto &vShape = v->GetViewShape();
    const bool generalPath = q->GetDataType() == DataType::DT_FLOAT16 ||
        q->GetDataType() == DataType::DT_FLOAT ||
        qShape.GetDim(qShape.GetDimNum()-1) != 128 || vShape.GetDim(vShape.GetDimNum()-1) != 128 ||
        (wOut && wOut->GetDataType()==DataType::DT_FLOAT);
    const auto keyShape = gkOut->GetViewShape();
    auto scalarShape = keyShape;
    scalarShape.SetDimNum(keyShape.GetDimNum()-1);
    // Missing public caches remain private executor tensors on the general path:
    // Prepare needs them between stages even when the caller does not retain them.
    const auto cache = [&](const aclTensor *output, const op::Shape &shape, DataType legacyType) {
        if (qShape.GetDim(qShape.GetDimNum() - 1) == 256)
            return OutputOrEmptyDescriptor(output, DataType::DT_FLOAT, executor);
        if (!generalPath) return OutputOrEmptyDescriptor(output, legacyType, executor);
        return output != nullptr ? output : executor->AllocTensor(shape, DataType::DT_FLOAT, Format::FORMAT_ND);
    };
    const aclTensor *akkForKernel = cache(akkOut, aqkOut->GetViewShape(), DataType::DT_BF16);
    const aclTensor *qgForKernel = cache(qgOut, keyShape, DataType::DT_BF16);
    const aclTensor *qHatForKernel = cache(qHatOut, keyShape, DataType::DT_BF16);
    const aclTensor *kHatForKernel = cache(kHatOut, keyShape, DataType::DT_BF16);
    const aclTensor *qRstdForKernel = cache(qRstdOut, scalarShape, DataType::DT_FLOAT);
    const aclTensor *kRstdForKernel = cache(kRstdOut, scalarShape, DataType::DT_FLOAT);
    const aclTensor *betaEffForKernel = cache(betaEffOut, scalarShape, DataType::DT_FLOAT);
    if (akkForKernel == nullptr || qgForKernel == nullptr ||
        qHatForKernel == nullptr || kHatForKernel == nullptr ||
        qRstdForKernel == nullptr || kRstdForKernel == nullptr ||
        betaEffForKernel == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "创建空输出 descriptor 失败。");
        return {};
    }

    const auto status = ADD_TO_LAUNCHER_LIST_AICORE(
        ChunkKdaFwdPrepare,
        OP_INPUT(q, k, v, g, beta, aLogOptional, dtBiasOptional,
                 cuSeqlens, chunkIndices),
        OP_OUTPUT(gkOut, aqkOut, akkForKernel, wOut, uOut, qgForKernel,
                  kgOut, qgScaledOut, qHatForKernel, kHatForKernel,
                  qRstdForKernel, kRstdForKernel, betaEffForKernel),
        OP_ATTR(layout, scaleAttr, chunkSize, epsilonAttr, useQkL2normInKernel,
                useGateInKernel, useBetaSigmoidInKernel, allowNegEigval,
                safeGate, lowerBoundAttr, useExp2, outputMode, generalPath));
    if (status != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "添加 ChunkKdaFwdPrepare AI Core 任务失败。");
        return {};
    }

    return {gkOut, aqkOut, akkOut, wOut, uOut, qgOut, kgOut, qgScaledOut,
            qHatOut, kHatOut, qRstdOut, kRstdOut, betaEffOut};
}

} // namespace l0op
