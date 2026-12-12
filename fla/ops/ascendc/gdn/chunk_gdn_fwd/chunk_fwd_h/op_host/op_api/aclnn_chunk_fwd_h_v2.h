/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_ACLNN_CHUNK_FWD_H_V2_H
#define OP_API_INC_ACLNN_CHUNK_FWD_H_V2_H
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ChunkFwdH V2 entry: extends aclnnChunkFwdH with optional sparse interior
 * chunk-boundary checkpoint export without modifying the V1 ABI.
 *
 * Relationship to aclnnChunkFwdH:
 *   - aclnnChunkFwdHGetWorkspaceSize / aclnnChunkFwdH remain frozen and unchanged.
 *   - When checkpointOffsetsOptional and checkpointStateOut are both nullptr,
 *     behavior is bit-identical to aclnnChunkFwdH.
 *   - When provided, both checkpointOffsetsOptional and checkpointStateOut must
 *     be non-null:
 *       * checkpointOffsetsOptional: int64 array of length N (batch or num_seqs).
 *         Each entry must be 0 (skip sequence) or a multiple of chunkSize strictly
 *         within (0, seq_len).
 *       * checkpointStateOut: contiguous ND tensor of shape [N, HV, K, V] when
 *         stateVFirst=false or [N, HV, V, K] when stateVFirst=true, using the
 *         same dtype (BF16 or FP32) as initial/final state (default FP32).
 *         For each sequence with offset = c * chunkSize > 0, exports the exact
 *         recurrent state at the start of chunk c (after chunk c - 1 finishes).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnChunkFwdHV2GetWorkspaceSize(
    const aclTensor *k,
    const aclTensor *w,
    const aclTensor *u,
    const aclTensor *gOptional,
    const aclTensor *gkOptional,
    const aclTensor *initialStateOptional,
    bool outputFinalState,
    int64_t chunkSize,
    bool saveNewValue,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    bool useExp2,
    bool stateVFirst,
    const aclTensor *hOut,
    const aclTensor *vNewOut,
    const aclTensor *finalStateOut,
    const aclIntArray *checkpointOffsetsOptional,
    const aclTensor *checkpointStateOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

__attribute__((visibility("default")))
aclnnStatus aclnnChunkFwdHV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
