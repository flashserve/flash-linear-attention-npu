#pragma once
#include "aclnn/aclnn_base.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif
__attribute__((visibility("default"))) aclnnStatus aclnnGlmKdaRecoverSsmV2GetWorkspaceSize(
    const aclTensor *hiddenStates, const aclTensor *inProjWeight, const aclTensor *decayBWeight,
    const aclTensor *outputGateBWeight, const aclTensor *convWeight, const aclTensor *aLog, const aclTensor *dtBias,
    const aclTensor *normWeight, const aclTensor *outProjWeight, aclTensor *convState, aclTensor *checkpointState,
    aclTensor *correction, aclTensor *keyGate, const aclTensor *queryStartLoc, const aclTensor *stateIndices,
    const aclTensor *convNumAcceptedOptional, const aclTensor *recordRowsOptional, const aclTensor *pendingOptional,
    double lowerBound, double normEps, aclTensor *decayCacheOptional, aclTensor *normalizedKeyCacheOptional,
    bool storeRawGate, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default"))) aclnnStatus aclnnGlmKdaRecoverSsmV2(void *workspace, uint64_t workspaceSize,
                                                                         aclOpExecutor *executor, aclrtStream stream);
__attribute__((visibility("default"))) aclnnStatus aclnnGlmKdaRecoverSsmGetWorkspaceSize(
    const aclTensor *hiddenStates, const aclTensor *inProjWeight, const aclTensor *decayBWeight,
    const aclTensor *outputGateBWeight, const aclTensor *convWeight, const aclTensor *aLog, const aclTensor *dtBias,
    const aclTensor *normWeight, const aclTensor *outProjWeight, aclTensor *convState, aclTensor *checkpointState,
    aclTensor *correction, aclTensor *keyGate, const aclTensor *queryStartLoc, const aclTensor *stateIndices,
    const aclTensor *convNumAcceptedOptional, const aclTensor *recordRowsOptional, const aclTensor *pendingOptional,
    double lowerBound, double normEps, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default"))) aclnnStatus aclnnGlmKdaRecoverSsm(void *workspace, uint64_t workspaceSize,
                                                                         aclOpExecutor *executor, aclrtStream stream);
// Explicit PreparedV2 layout version 1; BOTH Wi and Wo are packed BF16.
// Wi: [256,1556,16,16], strides [398336,256,16,1].
// Wo: [512,256,16,16], strides [65536,256,16,1]. Axes K1,N1,N0,K0.
// Physical storage uses FORMAT_ND with a non-null 32-byte-aligned effective address.
// Only B1..5, T=6B, H4096/N64/D128/Q6, 32 blocks, FP32 Cw/state/norm,
// ordinary/unmapped Verify, both derived caches and storeRawGate=false.
// All general tensor/stride/finite-scalar checks of V2 still apply.
// Caller owns valid same-device packed allocations and keeps them immutable through
// all asynchronous launches and graph replays. After a weight update, complete old
// readers, explicitly repack and create new call/graph bindings before further use.
// This API does not cache ND weights, track versions, or implement model refit.
// Preparation/storage cost is separate; activation/state/output work stays in this op.
__attribute__((visibility("default"))) aclnnStatus aclnnGlmKdaRecoverSsmPreparedV2GetWorkspaceSize(
    const aclTensor *hiddenStates, const aclTensor *inProjWeightPreparedNz, const aclTensor *decayBWeight,
    const aclTensor *outputGateBWeight, const aclTensor *convWeight, const aclTensor *aLog, const aclTensor *dtBias,
    const aclTensor *normWeight, const aclTensor *outProjWeightPreparedNz, aclTensor *convState, aclTensor *checkpointState,
    aclTensor *correction, aclTensor *keyGate, const aclTensor *queryStartLoc, const aclTensor *stateIndices,
    const aclTensor *convNumAcceptedOptional, const aclTensor *recordRowsOptional, const aclTensor *pendingOptional,
    double lowerBound, double normEps, aclTensor *decayCacheOptional, aclTensor *normalizedKeyCacheOptional,
    bool storeRawGate, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default"))) aclnnStatus aclnnGlmKdaRecoverSsmPreparedV2(void *workspace, uint64_t workspaceSize,
                                                                         aclOpExecutor *executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
