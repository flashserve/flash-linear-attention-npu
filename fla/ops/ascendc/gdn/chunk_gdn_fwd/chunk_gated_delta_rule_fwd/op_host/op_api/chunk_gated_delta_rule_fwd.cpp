/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "../gdn_dfx_report.h"
#include "chunk_gated_delta_rule_fwd.h"

#include <string>

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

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
    aclOpExecutor *executor,
    const ChunkGatedDeltaRuleFwdPrepareArgs *prepare)
{
    L0_DFX(ChunkGatedDeltaRuleFwdFused, q, k, v, beta, aStorage, rawG, gkOptional, initialStateOptional,
           cuSeqlensOptional, chunkIndicesOptional, outputFinalState, chunkSize, scale, outputGCumsum,
           oOut, finalStateOut, gCumsumBthOut, aOut, rawGLayout, qkvLayout, oLayout, stateVFirst,
           allowNegEigval);
    const aclTensor *cuSeqlens = ConvertMetadata(cuSeqlensOptional, executor);
    const aclTensor *chunkIndices = ConvertMetadata(chunkIndicesOptional, executor);
    if ((cuSeqlensOptional != nullptr && cuSeqlens == nullptr) ||
        (chunkIndicesOptional != nullptr && chunkIndices == nullptr)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            GDN_OP_NAME, "ConvertMetadata",
            "cu_seqlens/chunk_indices conversion returned null; expected valid metadata tensors");
        return {nullptr, nullptr, nullptr, nullptr};
    }

    const bool fusedPrepare = prepare != nullptr;
    const bool useQkL2norm = fusedPrepare && prepare->useQkL2norm;
    const bool useExp2 = fusedPrepare && prepare->useExp2;
    const bool useBetaSigmoid = fusedPrepare && prepare->useBetaSigmoid;
    const bool outputA = fusedPrepare && prepare->outputA;
    const bool outputH = fusedPrepare && prepare->outputH;
    const aclTensor *aLog = fusedPrepare ? prepare->aLog : nullptr;
    const aclTensor *dtBias = fusedPrepare ? prepare->dtBias : nullptr;
    const aclTensor *qHat = fusedPrepare ? prepare->qHat : nullptr;
    const aclTensor *kHat = fusedPrepare ? prepare->kHat : nullptr;
    const aclTensor *qRstd = fusedPrepare ? prepare->qRstd : nullptr;
    const aclTensor *kRstd = fusedPrepare ? prepare->kRstd : nullptr;
    const aclTensor *betaEff = fusedPrepare ? prepare->betaEff : nullptr;
    const aclTensor *h = fusedPrepare ? prepare->h : nullptr;
    if (fusedPrepare) {
        // GE packs null optional outputs into earlier slots. Occupy every null
        // optional slot with a dummy so h/beta_eff remain at main indices 8/9.
        op::Shape dummyShape;
        dummyShape.SetDimNum(1);
        dummyShape.SetDim(0, 1);
        const DataType ioDtype = q->GetDataType();
        const aclTensor **slots[] = {&qHat, &kHat, &h};
        for (const aclTensor **slot : slots) {
            if (*slot == nullptr) {
                *slot = executor->AllocTensor(dummyShape, ioDtype, Format::FORMAT_ND);
            }
        }
        const aclTensor **fp32Slots[] = {&qRstd, &kRstd, &betaEff};
        for (const aclTensor **slot : fp32Slots) {
            if (*slot == nullptr) {
                *slot = executor->AllocTensor(dummyShape, DataType::DT_FLOAT, Format::FORMAT_ND);
            }
        }
        if (qHat == nullptr || kHat == nullptr || qRstd == nullptr || kRstd == nullptr ||
            betaEff == nullptr || h == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                GDN_OP_NAME, "optional output allocation",
                "AllocTensor returned null for q_hat/k_hat/q_rstd/k_rstd/beta_eff/h placeholder");
            return {nullptr, nullptr, nullptr, nullptr};
        }
    }
    const bool isOutL2norm = fusedPrepare && prepare->isOutL2norm;
    const bool outputBetaEff = fusedPrepare && prepare->betaEff != nullptr;
    const aclError ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ChunkGatedDeltaRuleFwd,
        OP_INPUT(q, k, v, beta, aStorage, rawG, gkOptional, initialStateOptional,
                 cuSeqlens, chunkIndices, aLog, dtBias),
        OP_OUTPUT(oOut, finalStateOut, gCumsumBthOut, aOut,
                  qHat, kHat, qRstd, kRstd, h, betaEff),
        OP_ATTR(outputFinalState, chunkSize, scale, outputGCumsum, rawGLayout, qkvLayout, oLayout,
                stateVFirst, allowNegEigval, isOutL2norm, outputH, outputBetaEff,
                fusedPrepare, useQkL2norm, useExp2, useBetaSigmoid, outputA));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            GDN_OP_NAME, "ADD_TO_LAUNCHER_LIST_AICORE",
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
            GDN_OP_NAME, "ConvertMetadata",
            "cu_seqlens/chunk_indices conversion returned null; expected valid metadata tensors");
        return {nullptr, nullptr, nullptr, nullptr};
    }
    const aclError ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ChunkGatedDeltaRuleFwd,
        OP_INPUT(q, k, v, beta, aStorage, rawG, gkOptional, initialStateOptional,
                 cuSeqlens, chunkIndices, nullptr, nullptr),
        OP_OUTPUT(oOut, finalStateOut, gCumsumBthOut, aOut, qHatOut, kHatOut, qRstdOut, kRstdOut,
                  hOut, betaEffOut),
        OP_ATTR(outputFinalState, chunkSize, scale, outputGCumsum, rawGLayout, qkvLayout, oLayout,
                stateVFirst, allowNegEigval, isOutL2norm, outputH, outputBetaEff,
                false, false, false, false, false));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            GDN_OP_NAME, "ADD_TO_LAUNCHER_LIST_AICORE",
            ("actual status=" + std::to_string(ret) + "; expected ACLNN_SUCCESS").c_str());
        return {nullptr, nullptr, nullptr, nullptr};
    }
    return {oOut, finalStateOut, gCumsumBthOut, aOut};
}

} // namespace l0op
