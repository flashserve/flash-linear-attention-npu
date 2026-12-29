/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef OP_API_INC_LEVEL2_ACLNN_FLASH_GDN_GRAD_H_
#define OP_API_INC_LEVEL2_ACLNN_FLASH_GDN_GRAD_H_

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) aclnnStatus aclnnFlashGdnGradGetWorkspaceSize(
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
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

__attribute__((visibility("default"))) aclnnStatus aclnnFlashGdnGrad(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_LEVEL2_ACLNN_FLASH_GDN_GRAD_H_
