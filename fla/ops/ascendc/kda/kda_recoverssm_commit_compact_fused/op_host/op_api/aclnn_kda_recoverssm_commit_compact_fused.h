#pragma once

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) aclnnStatus aclnnKdaRecoverssmCommitCompactFusedGetWorkspaceSize(
    const aclTensor *stateBases, const aclTensor *correctionBases, const aclTensor *correctionBlockStrides,
    const aclTensor *convBases, const aclTensor *convBlockStrides, const aclTensor *convChannelStrides,
    const aclTensor *convTokenStrides, const aclTensor *initialStateRef, const aclTensor *correctionRef,
    const aclTensor *convStateRef, const aclTensor *k, const aclTensor *g, const aclTensor *stateIndices,
    const aclTensor *commitLens, const aclTensor *finalStateIndices, const aclTensor *boundaryStateIndices,
    const aclTensor *boundaryRecoveryLens, int64_t layers, int64_t blocks, int64_t heads, int64_t channels,
    int64_t history, int64_t cacheTokens, int64_t convLayout, const aclIntArray *layerDescriptors,
    const aclTensor *initialStateOut, const aclTensor *convStateOut, uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default"))) aclnnStatus aclnnKdaRecoverssmCommitCompactFused(void *workspace,
                                                                                        uint64_t workspaceSize,
                                                                                        aclOpExecutor *executor,
                                                                                        aclrtStream stream);

#ifdef __cplusplus
}
#endif
