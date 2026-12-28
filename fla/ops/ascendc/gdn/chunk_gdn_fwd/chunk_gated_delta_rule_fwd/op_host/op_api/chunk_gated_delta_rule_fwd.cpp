/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "chunk_gated_delta_rule_fwd.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "op_common/log/log.h"
#include <string>

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ChunkGatedDeltaRuleFwd);

namespace {

const aclTensor *ConvertMetadata(const aclIntArray *values, aclOpExecutor *executor)
{
    if (values == nullptr) {
        return nullptr;
    }
    const aclTensor *tensor = executor->ConvertToTensor(values, DataType::DT_INT64);
    if (tensor != nullptr) {
        auto *mutableTensor = const_cast<aclTensor *>(tensor);
        mutableTensor->SetStorageFormat(Format::FORMAT_ND);
        mutableTensor->SetViewFormat(Format::FORMAT_ND);
        mutableTensor->SetOriginalFormat(Format::FORMAT_ND);
    }
    return tensor;
}

} // namespace

const std::array<const aclTensor *, 4> ChunkGatedDeltaRuleFwd(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *beta,
    const aclTensor *aStorage,
    const aclTensor *rawG,
    const aclTensor *gkOptional,
    const aclTensor *initialStateOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    bool outputFinalState,
    int64_t chunkSize,
    double scale,
    bool outputGCumsum,
    const aclTensor *oOut,
    const aclTensor *finalStateOut,
    const aclTensor *gCumsumBthOut,
    const aclTensor *aOut,
    int64_t rawGLayout,
    int64_t qkvLayout,
    int64_t oLayout,
    bool stateVFirst,
    bool allowNegEigval,
    const aclTensor *qHatOut,
    const aclTensor *kHatOut,
    const aclTensor *qRstdOut,
    const aclTensor *kRstdOut,
    bool isOutL2norm,
    const aclTensor *hOut,
    bool outputH,
    const aclTensor *betaEffOut,
    bool outputBetaEff,
    aclOpExecutor *executor)
{
    L0_DFX(ChunkGatedDeltaRuleFwd, q, k, v, beta, aStorage, rawG, gkOptional, initialStateOptional,
           cuSeqlensOptional, chunkIndicesOptional, outputFinalState, chunkSize, scale, outputGCumsum,
           oOut, finalStateOut, gCumsumBthOut, aOut, rawGLayout, qkvLayout, oLayout, stateVFirst,
           allowNegEigval, qHatOut, kHatOut, qRstdOut, kRstdOut, isOutL2norm, hOut, outputH,
           betaEffOut, outputBetaEff);
    const aclTensor *cuSeqlens = ConvertMetadata(cuSeqlensOptional, executor);
    const aclTensor *chunkIndices = ConvertMetadata(chunkIndicesOptional, executor);
    if ((cuSeqlensOptional != nullptr && cuSeqlens == nullptr) ||
        (chunkIndicesOptional != nullptr && chunkIndices == nullptr)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "ChunkGatedDeltaRuleFwd", "metadata", "failed to convert cu_seqlens or chunk_indices to tensors");
        return {nullptr, nullptr, nullptr, nullptr};
    }

    const aclError ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ChunkGatedDeltaRuleFwd,
        OP_INPUT(q, k, v, beta, aStorage, rawG, gkOptional, initialStateOptional,
                 cuSeqlens, chunkIndices),
        OP_OUTPUT(oOut, finalStateOut, gCumsumBthOut, aOut, qHatOut, kHatOut, qRstdOut, kRstdOut, hOut,
                  betaEffOut),
        OP_ATTR(outputFinalState, chunkSize, scale, outputGCumsum, rawGLayout, qkvLayout, oLayout,
                stateVFirst, allowNegEigval, isOutL2norm, outputH, outputBetaEff));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "ChunkGatedDeltaRuleFwd", "ADD_TO_LAUNCHER_LIST_AICORE",
            std::string("status=") + std::to_string(ret) + ", expected ACLNN_SUCCESS for chunk_size=" +
                std::to_string(chunkSize));
        return {nullptr, nullptr, nullptr, nullptr};
    }
    return {oOut, finalStateOut, gCumsumBthOut, aOut};
}

} // namespace l0op
