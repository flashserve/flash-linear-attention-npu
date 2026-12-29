/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef OP_API_INC_LEVEL0_OP_FLASH_GDN_GRAD_H_
#define OP_API_INC_LEVEL0_OP_FLASH_GDN_GRAD_H_

#include <array>

#include "opdev/op_executor.h"

namespace l0op {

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
    aclOpExecutor *executor);

}  // namespace l0op

#endif  // OP_API_INC_LEVEL0_OP_FLASH_GDN_GRAD_H_
