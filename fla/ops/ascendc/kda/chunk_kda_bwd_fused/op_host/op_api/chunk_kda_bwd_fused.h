#ifndef OP_API_INC_LEVEL0_OP_CHUNK_KDA_BWD_FUSED_H
#define OP_API_INC_LEVEL0_OP_CHUNK_KDA_BWD_FUSED_H

#include <array>
#include "opdev/op_executor.h"

namespace l0op {

using ChunkKdaBwdFusedOutputs = std::array<const aclTensor *, 7>;

ChunkKdaBwdFusedOutputs ChunkKdaBwdFused(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *beta, const aclTensor *gk,
    const aclTensor *aqk, const aclTensor *akk,
    const aclTensor *qg, const aclTensor *kg,
    const aclTensor *vNew, const aclTensor *h, const aclTensor *dO,
    const aclTensor *rawG, const aclTensor *aLog, const aclTensor *dtBias,
    const aclTensor *qRstd, const aclTensor *kRstd,
    double scale, int64_t chunkSize, double lowerBound,
    const aclTensor *dq, const aclTensor *dk, const aclTensor *dv,
    const aclTensor *db, const aclTensor *dg,
    const aclTensor *dA, const aclTensor *dBias,
    aclOpExecutor *executor, const char *layout = "BNSD", bool useBetaSigmoid = false, bool useL2Norm = false);

} // namespace l0op

#endif
