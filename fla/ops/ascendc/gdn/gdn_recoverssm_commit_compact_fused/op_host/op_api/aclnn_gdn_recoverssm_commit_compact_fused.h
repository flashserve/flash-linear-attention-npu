// SPDX-License-Identifier: BSD-3-Clause
#ifndef ACLNN_GDN_RECOVERSSM_COMMIT_COMPACT_FUSED_H_
#define ACLNN_GDN_RECOVERSSM_COMMIT_COMPACT_FUSED_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default")))
aclnnStatus aclnnGdnRecoverssmCommitCompactFusedGetWorkspaceSize(
    aclTensorList *convstatesRef, aclTensorList *stateRef, const aclTensorList *correction,
    const aclTensorList *normalizedKey, const aclTensorList *decay, const aclTensor *stateIndices,
    const aclTensor *finalStateIndices, const aclTensor *stateCommitLens,
    const aclTensor *boundaryStateIndicesOptional, const aclTensor *boundaryRecoveryLensOptional,
    const aclTensor *boundaryCommitLensOptional, int64_t nullBlockId, bool alignMode, uint64_t *workspaceSize,
    aclOpExecutor **executor);

__attribute__((visibility("default")))
aclnnStatus aclnnGdnRecoverssmCommitCompactFused(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif
#endif
