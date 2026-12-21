// SPDX-License-Identifier: BSD-3-Clause
#ifndef OP_API_INC_ACLNN_VDN_FORWARD_H
#define OP_API_INC_ACLNN_VDN_FORWARD_H

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

// Q/K/V are BF16 [F,H,S,128] views of dense [F,S,H,128] storage. Beta is
// dense BF16 [F,H,S], bounds is dense INT64 [F,2], out is dense BF16 [F,H,S,128].
// Frame mean, down/up weights, dt bias and A log are each dense FP32 or BF16.
// Text K/V [L,H,128] and beta [H,L] accept strided BF16 views. Omit the
// entire group for L=0. Spatial and temporal weights for both K and V are
// dense BF16. Omit all four to disable convolution. A zero frameTile selects
// automatic panel sizing.
__attribute__((visibility("default"))) aclnnStatus aclnnVdnForwardGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *beta, const aclTensor *bounds,
    const aclTensor *frameMean, const aclTensor *downWeight, const aclTensor *upWeight, const aclTensor *dtBias,
    const aclTensor *aLog, const aclTensor *textKOptional, const aclTensor *textVOptional,
    const aclTensor *textBetaOptional, const aclTensor *kSpatialOptional, const aclTensor *kTemporalOptional,
    const aclTensor *vSpatialOptional, const aclTensor *vTemporalOptional, int64_t gridH, int64_t gridW,
    int64_t frameTile, const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default"))) aclnnStatus aclnnVdnForward(void *workspace, uint64_t workspaceSize,
                                                                   aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ACLNN_VDN_FORWARD_H
