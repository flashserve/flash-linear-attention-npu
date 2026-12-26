/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "flash_gdn_grad.h"

#include "op_common/log/log.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(FlashGdnGrad);

aclnnStatus FlashGdnGrad(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *g, const aclTensor *beta, const aclTensor *dO,
    const aclTensor *dht, const aclTensor *aqk, const aclTensor *akk,
    const aclTensor *initialState, const aclTensor *chunkStates,
    const aclTensor *vNew, const aclTensor *qg, const aclTensor *kg,
    const aclTensor *gCumsum, const aclTensor *qRstd, const aclTensor *kRstd,
    const aclTensor *betaSigmoid, const aclTensor *aLog, const aclTensor *dtBias,
    const aclTensor *cuSeqlens,
    float scale, int64_t flags, int64_t layoutCode, const aclIntArray *qkvStrides,
    const aclTensor *dqOut, const aclTensor *dkOut, const aclTensor *dvOut,
    const aclTensor *dh0Out, const aclTensor *dgOut, const aclTensor *dbetaOut,
    const aclTensor *dALogOut, const aclTensor *dBiasOut,
    aclOpExecutor *executor)
{
    L0_DFX(FlashGdnGrad, q, k, v, g, beta, dO, dht, aqk, akk, initialState,
           chunkStates, vNew, qg, kg, gCumsum, qRstd, kRstd, betaSigmoid,
           aLog, dtBias, cuSeqlens, scale, flags, layoutCode, qkvStrides,
           dqOut, dkOut, dvOut, dh0Out, dgOut, dbetaOut, dALogOut, dBiasOut);

    const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        FlashGdnGrad,
        OP_INPUT(q, k, v, g, beta, dO, dht, aqk, akk, initialState,
                 chunkStates, vNew, qg, kg, gCumsum, qRstd, kRstd, betaSigmoid,
                 aLog, dtBias, cuSeqlens),
        OP_OUTPUT(dqOut, dkOut, dvOut, dh0Out, dgOut, dbetaOut, dALogOut, dBiasOut),
        OP_ATTR(scale, flags, layoutCode, qkvStrides));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "FlashGdnGrad", "Kernel Launch",
            "kernel launch failed");
        return ret;
    }
    return ACLNN_SUCCESS;
}

} // namespace l0op
