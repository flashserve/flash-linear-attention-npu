#pragma once

#include "aclnn/aclnn_base.h"

namespace l0op {
aclnnStatus KdaRecoverssmCommitCompactFused(
    const aclTensor *stateBases,
    const aclTensor *correctionBases, const aclTensor *correctionBlockStrides,
    const aclTensor *convBases, const aclTensor *convBlockStrides,
    const aclTensor *convChannelStrides, const aclTensor *convTokenStrides,
    const aclTensor *initialStateRef, const aclTensor *correctionRef,
    const aclTensor *convStateRef, const aclTensor *k, const aclTensor *g,
    const aclTensor *stateIndices, const aclTensor *commitLens,
    const aclTensor *finalStateIndices, const aclTensor *boundaryStateIndices,
    const aclTensor *boundaryRecoveryLens, const aclTensor *initialStateOut,
    const aclTensor *convStateOut, int64_t layers, int64_t blocks,
    int64_t heads, int64_t channels, int64_t history, int64_t cacheTokens,
    int64_t convLayout, aclOpExecutor *executor);
} // namespace l0op
