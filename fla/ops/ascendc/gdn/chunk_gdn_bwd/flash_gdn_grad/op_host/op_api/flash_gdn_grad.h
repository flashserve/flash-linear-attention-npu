/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef FLASH_GDN_GRAD_L0_H
#define FLASH_GDN_GRAD_L0_H

#include "opdev/op_executor.h"

namespace l0op {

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
    aclOpExecutor *executor);

} // namespace l0op

#endif // FLASH_GDN_GRAD_L0_H
