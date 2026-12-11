#pragma once

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) aclnnStatus aclnnKdaRecoverssmCommitCompactFusedGetWorkspaceSize(
    const aclTensorList *conv, const aclTensorList *state, const aclTensorList *correction,
    const aclTensorList *normalizedKey, const aclTensorList *decay, const aclTensor *stateIndices,
    const aclTensor *commitLens, const aclTensor *finalStateIndices, const aclTensor *stateCommitLensOptional,
    const aclTensor *boundaryCommitLensOptional, const aclTensor *boundaryStateIndicesOptional,
    const aclTensor *boundaryRecoveryLensOptional, bool alignMode, int64_t nullBlockId,
    uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default"))) aclnnStatus aclnnKdaRecoverssmCommitCompactFused(void *workspace,
                                                                                        uint64_t workspaceSize,
                                                                                        aclOpExecutor *executor,
                                                                                        aclrtStream stream);

#ifdef __cplusplus
}
#endif
