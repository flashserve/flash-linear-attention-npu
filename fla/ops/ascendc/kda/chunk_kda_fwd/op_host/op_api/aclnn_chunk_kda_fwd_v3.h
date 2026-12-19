/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */
#ifndef OP_API_INC_ACLNN_CHUNK_KDA_FWD_V3_H
#define OP_API_INC_ACLNN_CHUNK_KDA_FWD_V3_H

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ChunkKdaFwd V3 entry: extends aclnnChunkKdaFwdV2 with optional sparse
 * interior chunk-boundary FP32 state checkpoint export on the three-stage
 * path (ChunkKdaFwdPrepare -> ChunkFwdH -> ChunkKdaFwdFinalize).
 *
 * Relationship to aclnnChunkKdaFwd / aclnnChunkKdaFwdV2:
 *   - V1 and V2 signatures and ABI remain frozen and unchanged.
 *   - Trailing optional parameters checkpointOffsetsOptional and
 *     checkpointStateOut must either both be nullptr (bit-identical to V2)
 *     or both be non-null.
 *   - Sparse checkpoint export requires the three-stage scenario (BF16 q/k/v,
 *     K=V=128, chunkSize=64, contiguous outputs, strictly increasing cu_seqlens)
 *     and is rejected for chunkSize=32.
 *   - checkpointOffsetsOptional has length N (batch or num_seqs); each entry is
 *     0 (skip) or a multiple of 64 strictly inside (0, seq_len).
 *   - checkpointStateOut is a contiguous FP32 tensor of shape [N, HV, K, V]
 *     (or [N, HV, V, K] when stateVFirst=true).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnChunkKdaFwdV3GetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional,
    const aclTensor *initialStateOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    const char *layout,
    double scale,
    int64_t chunkSize,
    bool safeGate,
    double lowerBound,
    bool useGateInKernel,
    bool stateVFirst,
    double epsilon,
    bool useQkL2normInKernel,
    bool useBetaSigmoidInKernel,
    bool allowNegEigval,
    bool useExp2,
    const aclTensor *attnOut,
    const aclTensor *finalStateOut,
    const aclTensor *gkOut,
    const aclTensor *aqkOut,
    const aclTensor *akkOut,
    const aclTensor *wOut,
    const aclTensor *uOut,
    const aclTensor *qgOut,
    const aclTensor *kgOut,
    const aclTensor *vNewOut,
    const aclTensor *hOut,
    const aclTensor *qHatOut,
    const aclTensor *kHatOut,
    const aclTensor *qRstdOut,
    const aclTensor *kRstdOut,
    const aclTensor *betaEffOut,
    const aclIntArray *checkpointOffsetsOptional,
    const aclTensor *checkpointStateOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

__attribute__((visibility("default")))
aclnnStatus aclnnChunkKdaFwdV3(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ACLNN_CHUNK_KDA_FWD_V3_H
