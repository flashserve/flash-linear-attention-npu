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
#ifdef __cplusplus
}
#endif
