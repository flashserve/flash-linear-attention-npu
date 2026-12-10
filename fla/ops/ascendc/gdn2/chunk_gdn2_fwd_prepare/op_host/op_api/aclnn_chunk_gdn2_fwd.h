/** Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause */
#pragma once
#include "aclnn/aclnn_base.h"
#ifdef __cplusplus
extern "C" {
#endif
__attribute__((visibility("default")))
aclnnStatus aclnnChunkGdn2FwdGetWorkspaceSize(
 const aclTensor *q, const aclTensor *k, const aclTensor *v,
 const aclTensor *g, const aclTensor *bGate, const aclTensor *wGate,
 const aclTensor *aLog, const aclTensor *dtBias, const aclTensor *initialState,
 const aclIntArray *cuSeqlens, const aclIntArray *chunkIndices,
 const char *layout, double scale, int64_t chunkSize, bool safeGate,
 double lowerBound, bool useGateInKernel, bool stateVFirst, double epsilon,
 bool useQkL2normInKernel, bool useExp2,
 const aclTensor *attnOut, const aclTensor *finalStateOut,
 const aclTensor *gkOut, const aclTensor *aqkOut, const aclTensor *akkOut,
 const aclTensor *wOut, const aclTensor *uOut, const aclTensor *qgOut,
 const aclTensor *kgOut, const aclTensor *vNewOut, const aclTensor *hOut,
 const aclTensor *qHatOut, const aclTensor *kHatOut,
 const aclTensor *qRstdOut, const aclTensor *kRstdOut,
 uint64_t *workspaceSize, aclOpExecutor **executor);
__attribute__((visibility("default")))
aclnnStatus aclnnChunkGdn2Fwd(void *workspace, uint64_t workspaceSize,
 aclOpExecutor *executor, aclrtStream stream);
// Stable adapter entry for bounded raw g with safeGate disabled.
__attribute__((visibility("default")))
aclnnStatus aclnnChunkGdn2FwdV2GetWorkspaceSize(
 const aclTensor *q, const aclTensor *k, const aclTensor *v,
 const aclTensor *g, const aclTensor *bGate, const aclTensor *wGate,
 const aclTensor *aLog, const aclTensor *dtBias, const aclTensor *initialState,
 const aclIntArray *cuSeqlens, const aclIntArray *chunkIndices,
 const char *layout, double scale, int64_t chunkSize, bool safeGate,
 double lowerBound, bool useGateInKernel, bool stateVFirst, double epsilon,
 bool useQkL2normInKernel, bool useExp2,
 const aclTensor *attnOut, const aclTensor *finalStateOut,
 const aclTensor *gkOut, const aclTensor *aqkOut, const aclTensor *akkOut,
 const aclTensor *wOut, const aclTensor *uOut, const aclTensor *qgOut,
 const aclTensor *kgOut, const aclTensor *vNewOut, const aclTensor *hOut,
 const aclTensor *qHatOut, const aclTensor *kHatOut,
 const aclTensor *qRstdOut, const aclTensor *kRstdOut, bool useBoundedGate,
 uint64_t *workspaceSize, aclOpExecutor **executor);
__attribute__((visibility("default")))
aclnnStatus aclnnChunkGdn2FwdV2(void *workspace, uint64_t workspaceSize,
 aclOpExecutor *executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
