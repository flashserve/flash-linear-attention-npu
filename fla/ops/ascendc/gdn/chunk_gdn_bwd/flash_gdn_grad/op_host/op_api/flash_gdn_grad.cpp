/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "flash_gdn_grad.h"

#include <cstring>

#include "op_common/log/log.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(FlashGdnGrad);

namespace {
op::Shape MakeShape(std::initializer_list<int64_t> dims)
{
    op::Shape shape;
    for (int64_t dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

void SetNdFormat(const aclTensor *tensor)
{
    if (tensor == nullptr) {
        return;
    }
    auto *mutableTensor = const_cast<aclTensor *>(tensor);
    mutableTensor->SetStorageFormat(Format::FORMAT_ND);
    mutableTensor->SetViewFormat(Format::FORMAT_ND);
    mutableTensor->SetOriginalFormat(Format::FORMAT_ND);
}
}  // namespace

const std::array<const aclTensor *, 8> FlashGdnGrad(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *dO,
    const aclTensor *dht,
    const aclTensor *akk,
    const aclTensor *aqkOptional,
    const aclTensor *initialStateOptional,
    const aclTensor *chunkStatesOptional,
    const aclTensor *vNewOptional,
    const aclTensor *qgOptional,
    const aclTensor *kgOptional,
    const aclTensor *gCumsumOptional,
    const aclTensor *qRstdOptional,
    const aclTensor *kRstdOptional,
    const aclTensor *betaSigmoidOptional,
    const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional,
    const aclIntArray *seqMetaOptional,
    double scale,
    bool useQkL2normInKernel,
    bool useGateInKernel,
    bool useBetaSigmoidInKernel,
    bool allowNegEigval,
    bool disableRecompute,
    const char *layout,
    const aclTensor *dqOut,
    const aclTensor *dkOut,
    const aclTensor *dvOut,
    const aclTensor *dh0Out,
    const aclTensor *dgOut,
    const aclTensor *dbetaOut,
    const aclTensor *dALogOutOptional,
    const aclTensor *dDtBiasOutOptional,
    aclOpExecutor *executor)
{
    if (layout == nullptr ||
        (std::strcmp(layout, "BNSD") != 0 && std::strcmp(layout, "BSND") != 0 &&
         std::strcmp(layout, "TND") != 0)) {
        OP_LOGE_WITH_INVALID_ATTR("FlashGdnGrad", "layout",
                                  layout == nullptr ? "nullptr" : layout,
                                  "BNSD, BSND or TND");
        return {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    }

    L0_DFX(FlashGdnGrad, q, k, v, g, beta, dO, dht, akk, aqkOptional,
           initialStateOptional, chunkStatesOptional, vNewOptional, qgOptional,
           kgOptional, gCumsumOptional, qRstdOptional, kRstdOptional,
           betaSigmoidOptional, aLogOptional, dtBiasOptional, seqMetaOptional,
           scale, useQkL2normInKernel, useGateInKernel, useBetaSigmoidInKernel,
           allowNegEigval, disableRecompute, layout,
           dqOut, dkOut, dvOut, dh0Out, dgOut, dbetaOut,
           dALogOutOptional, dDtBiasOutOptional);

    const aclTensor *actualSeqMeta = nullptr;
    if (seqMetaOptional != nullptr) {
        actualSeqMeta = executor->ConvertToTensor(seqMetaOptional, DataType::DT_INT64);
        if (actualSeqMeta == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "FlashGdnGrad", "seq_meta", "ConvertToTensor failed");
            return {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        }
        SetNdFormat(actualSeqMeta);
    }

    const aclTensor *dALogKernel = dALogOutOptional;
    if (dALogKernel == nullptr) {
        dALogKernel = executor->AllocTensor(MakeShape({0}), DataType::DT_FLOAT, Format::FORMAT_ND);
        if (dALogKernel == nullptr) {
            return {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        }
    }
    const aclTensor *dDtBiasKernel = dDtBiasOutOptional;
    if (dDtBiasKernel == nullptr) {
        dDtBiasKernel = executor->AllocTensor(MakeShape({0}), DataType::DT_FLOAT, Format::FORMAT_ND);
        if (dDtBiasKernel == nullptr) {
            return {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        }
    }

    const float scaleF = static_cast<float>(scale);
    const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        FlashGdnGrad,
        OP_INPUT(q, k, v, g, beta, dO, dht, akk, aqkOptional,
                 initialStateOptional, chunkStatesOptional, vNewOptional,
                 qgOptional, kgOptional, gCumsumOptional, qRstdOptional,
                 kRstdOptional, betaSigmoidOptional, aLogOptional,
                 dtBiasOptional, actualSeqMeta),
        OP_OUTPUT(dqOut, dkOut, dvOut, dh0Out, dgOut, dbetaOut,
                  dALogKernel, dDtBiasKernel),
        OP_ATTR(scaleF, useQkL2normInKernel, useGateInKernel,
                useBetaSigmoidInKernel, allowNegEigval, disableRecompute, layout));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "FlashGdnGrad", "Kernel Launch", "kernel launch failed");
        return {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    }
    return {dqOut, dkOut, dvOut, dh0Out, dgOut, dbetaOut,
            dALogOutOptional, dDtBiasOutOptional};
}

}  // namespace l0op
