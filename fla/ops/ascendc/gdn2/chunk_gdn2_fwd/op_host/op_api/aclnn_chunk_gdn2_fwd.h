// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "aclnn_util.h"

#include <acl/acl.h>
#include <aclnn/aclnn_base.h>

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnChunkGdn2FwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *bGate,
    const aclTensor *wGate, const aclTensor *metadataOptional, const aclTensor *initialStateOptional,
    const aclTensor *aLogOptional, const aclTensor *dtBiasOptional, const aclTensor *cuSeqlensOptional,
    const aclIntArray *cuSeqlensCpuOptional, const aclTensor *sequsedOptional, double scale, bool useQkL2normInKernel,
    bool useGateInKernel, bool useBwSigmoidInKernel, bool allowNegEigval, bool hasLowerBound, double lowerBound,
    const char *layout, int64_t chunkSize, bool safeGate, bool stateVFirst, const aclTensor *out,
    const aclTensor *finalStateOutOptional, const aclTensor *chunkStatesOutOptional, uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnChunkGdn2Fwd(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

// Internal training entry. The caller owns the FP32 checkpoints.
aclnnStatus aclnnChunkGdn2FwdWithCacheGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *bGate,
    const aclTensor *wGate, const aclTensor *metadataOptional, const aclTensor *initialStateOptional,
    const aclTensor *aLogOptional, const aclTensor *dtBiasOptional, const aclTensor *cuSeqlensOptional,
    const aclIntArray *cuSeqlensCpuOptional, const aclTensor *sequsedOptional, double scale, bool useQkL2normInKernel,
    bool useGateInKernel, bool useBwSigmoidInKernel, bool allowNegEigval, bool hasLowerBound, double lowerBound,
    const char *layout, int64_t chunkSize, bool safeGate, bool stateVFirst, const aclTensor *out,
    const aclTensor *finalStateOutOptional, const aclTensor *chunkStatesOutOptional, const aclTensor *cacheOptional,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnChunkGdn2FwdWithCache(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                       aclrtStream stream);

#ifdef __cplusplus
}
#endif
