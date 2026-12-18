#pragma once
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif
__attribute__((visibility("default")))
aclnnStatus aclnnChunkGdn2BwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *b, const aclTensor *wg, const aclTensor *g,
    const aclTensor *d_o, const aclTensor *akk, const aclTensor *aqk,
    const aclTensor *h0, const aclTensor *dht, const aclTensor *q_rstd,
    const aclTensor *k_rstd, const aclTensor *a_log, const aclTensor *dt_bias,
    const aclTensor *w_wy, const aclTensor *v_new, const aclTensor *h,
    const aclIntArray *lengths, double scale, int64_t gateMode, double lowerBound, int64_t chunkSize,
    const aclTensor *dq, const aclTensor *dk, const aclTensor *dv,
    const aclTensor *db, const aclTensor *dw, const aclTensor *dg,
    const aclTensor *dh0, const aclTensor *d_a_log, const aclTensor *d_dt_bias,
    uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default")))
aclnnStatus aclnnChunkGdn2Bwd(void *workspace, uint64_t workspaceSize,
                              aclOpExecutor *executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
