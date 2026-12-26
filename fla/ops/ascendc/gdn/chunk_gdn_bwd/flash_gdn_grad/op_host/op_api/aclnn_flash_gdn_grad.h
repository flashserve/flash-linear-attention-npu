/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef ACLNN_FLASH_GDN_GRAD_H
#define ACLNN_FLASH_GDN_GRAD_H

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnFlashGdnGradGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *g, const aclTensor *beta, const aclTensor *dO,
    const aclTensor *dhtOptional, const aclTensor *aqkOptional,
    const aclTensor *akkOptional, const aclTensor *metadataOptional,
    const aclTensor *initialStateOptional, const aclTensor *chunkStatesOptional,
    const aclTensor *wOptional, const aclTensor *uOptional,
    const aclTensor *vNewOptional, const aclTensor *qgOptional,
    const aclTensor *kgOptional, const aclTensor *gCumsumOptional,
    const aclTensor *qRstdOptional, const aclTensor *kRstdOptional,
    const aclTensor *betaSigmoidOptional, const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional, const aclTensor *cuSeqlensOptional,
    const aclIntArray *cuSeqlensCpuOptional, const aclTensor *sequsedOptional,
    double scale, bool useScaleDefault,
    bool useQkL2normInKernel, bool useGateInKernel,
    bool useBetaSigmoidInKernel, bool allowNegEigval,
    bool disableRecompute, const char *layout,
    const aclTensor *dqOut, const aclTensor *dkOut, const aclTensor *dvOut,
    const aclTensor *dh0OutOptional, const aclTensor *dgOut,
    const aclTensor *dbetaOut, const aclTensor *dALogOutOptional,
    const aclTensor *dBiasOutOptional,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnFlashGdnGrad(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_FLASH_GDN_GRAD_H
