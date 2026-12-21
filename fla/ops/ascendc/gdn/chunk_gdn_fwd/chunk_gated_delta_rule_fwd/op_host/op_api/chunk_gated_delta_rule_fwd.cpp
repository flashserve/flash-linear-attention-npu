/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "op_common/log/log.h"
#include "chunk_gated_delta_rule_fwd.h"

#include <string>

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ChunkGatedDeltaRuleFwd);

namespace {

constexpr const char *OP_NAME = "ChunkGatedDeltaRuleFwd";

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

// Fused key64 L0 entry, used only by the Ascend950 Prepare path.
const std::array<const aclTensor *, 4> ChunkGatedDeltaRuleFwdFused(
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
    const aclTensor *hOut,
    const aclTensor *betaEffOut,
    bool outputA,
    bool outputH,
    bool isOutL2norm,
    bool useQkL2norm,
    aclOpExecutor *executor)
{
    L0_DFX(ChunkGatedDeltaRuleFwdFused, q, k, v, beta, aStorage, rawG, gkOptional, initialStateOptional,
           cuSeqlensOptional, chunkIndicesOptional, outputFinalState, chunkSize, scale, outputGCumsum,
           oOut, finalStateOut, gCumsumBthOut, aOut, rawGLayout, qkvLayout, oLayout, stateVFirst,
           allowNegEigval, qHatOut, kHatOut, qRstdOut, kRstdOut, hOut, betaEffOut,
           outputA, outputH, isOutL2norm, useQkL2norm);
    const aclTensor *cuSeqlens = ConvertMetadata(cuSeqlensOptional, executor);
    const aclTensor *chunkIndices = ConvertMetadata(chunkIndicesOptional, executor);
    if ((cuSeqlensOptional != nullptr && cuSeqlens == nullptr) ||
        (chunkIndicesOptional != nullptr && chunkIndices == nullptr)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "ConvertMetadata",
            "cu_seqlens/chunk_indices conversion returned null; expected valid metadata tensors");
        return {nullptr, nullptr, nullptr, nullptr};
    }

    // Save the output flag before null optional outputs are replaced by dummies.
    const bool outputBetaEff = betaEffOut != nullptr;
    // GE packs null optional outputs into earlier slots. Occupy every null
    // optional slot with a dummy so h/beta_eff remain at main indices 8/9.
    op::Shape dummyShape;
    dummyShape.SetDimNum(1);
    dummyShape.SetDim(0, 1);
    const DataType ioDtype = q->GetDataType();
    const aclTensor **slots[] = {&qHatOut, &kHatOut, &hOut};
    for (const aclTensor **slot : slots) {
        if (*slot == nullptr) {
            *slot = executor->AllocTensor(dummyShape, ioDtype, Format::FORMAT_ND);
        }
    }
    const aclTensor **fp32Slots[] = {&qRstdOut, &kRstdOut, &betaEffOut};
    for (const aclTensor **slot : fp32Slots) {
        if (*slot == nullptr) {
            *slot = executor->AllocTensor(dummyShape, DataType::DT_FLOAT, Format::FORMAT_ND);
        }
    }
    if (qHatOut == nullptr || kHatOut == nullptr || qRstdOut == nullptr || kRstdOut == nullptr ||
        betaEffOut == nullptr || hOut == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "optional output allocation",
            "AllocTensor returned null for q_hat/k_hat/q_rstd/k_rstd/beta_eff/h placeholder");
        return {nullptr, nullptr, nullptr, nullptr};
    }
    const aclError ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ChunkGatedDeltaRuleFwd,
        OP_INPUT(q, k, v, beta, aStorage, rawG, gkOptional, initialStateOptional,
                 cuSeqlens, chunkIndices),
        OP_OUTPUT(oOut, finalStateOut, gCumsumBthOut, aOut,
                  qHatOut, kHatOut, qRstdOut, kRstdOut, hOut, betaEffOut),
        OP_ATTR(outputFinalState, chunkSize, scale, outputGCumsum, rawGLayout, qkvLayout, oLayout,
                stateVFirst, allowNegEigval, isOutL2norm, outputH, outputBetaEff,
                true, outputA, useQkL2norm));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "ADD_TO_LAUNCHER_LIST_AICORE",
            ("actual status=" + std::to_string(ret) + "; expected ACLNN_SUCCESS").c_str());
        return {nullptr, nullptr, nullptr, nullptr};
    }
    return {oOut, finalStateOut, gCumsumBthOut, aOut};
}

// Main-shaped call used by the non-fused chunk32 and legacy Phase6 paths.
// fused_prepare stays false so the host dispatcher cannot select the sparse
// key64 tiling for these calls.
const std::array<const aclTensor *, 4> ChunkGatedDeltaRuleFwd(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *beta, const aclTensor *aStorage, const aclTensor *rawG,
    const aclTensor *gkOptional, const aclTensor *initialStateOptional,
    const aclIntArray *cuSeqlensOptional, const aclIntArray *chunkIndicesOptional,
    bool outputFinalState, int64_t chunkSize, double scale, bool outputGCumsum,
    const aclTensor *oOut, const aclTensor *finalStateOut,
    const aclTensor *gCumsumBthOut, const aclTensor *aOut,
    int64_t rawGLayout, int64_t qkvLayout, int64_t oLayout,
    bool stateVFirst, bool allowNegEigval,
    const aclTensor *qHatOut, const aclTensor *kHatOut,
    const aclTensor *qRstdOut, const aclTensor *kRstdOut,
    bool isOutL2norm, const aclTensor *hOut, bool outputH,
    const aclTensor *betaEffOut, bool outputBetaEff,
    aclOpExecutor *executor,
    const aclTensor *checkpointOffsets,
    const aclTensor *checkpointState)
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
            OP_NAME, "ConvertMetadata",
            "cu_seqlens/chunk_indices conversion returned null; expected valid metadata tensors");
        return {nullptr, nullptr, nullptr, nullptr};
    }
    // Hold both optional positions when the launcher packs null slots.
    // Aliasing the final output disables checkpoint I/O before any offset read.
    if (chunkSize == 32 && checkpointOffsets == nullptr) {
        op::Shape dummy;
        dummy.SetDimNum(1);
        dummy.SetDim(0, 1);
        checkpointOffsets = executor->AllocTensor(dummy, DataType::DT_INT32, Format::FORMAT_ND);
        if (checkpointOffsets == nullptr) {
            return {nullptr, nullptr, nullptr, nullptr};
        }
        checkpointState = finalStateOut;
    }
    const aclError ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ChunkGatedDeltaRuleFwd,
        OP_INPUT(q, k, v, beta, aStorage, rawG, gkOptional, initialStateOptional,
                 cuSeqlens, chunkIndices, checkpointOffsets),
        OP_OUTPUT(oOut, finalStateOut, gCumsumBthOut, aOut, qHatOut, kHatOut, qRstdOut, kRstdOut,
                  hOut, betaEffOut, checkpointState),
        OP_ATTR(outputFinalState, chunkSize, scale, outputGCumsum, rawGLayout, qkvLayout, oLayout,
                stateVFirst, allowNegEigval, isOutL2norm, outputH, outputBetaEff,
                false, false, false));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "ADD_TO_LAUNCHER_LIST_AICORE",
            ("actual status=" + std::to_string(ret) + "; expected ACLNN_SUCCESS").c_str());
        return {nullptr, nullptr, nullptr, nullptr};
    }
    return {oOut, finalStateOut, gCumsumBthOut, aOut};
}

} // namespace l0op
