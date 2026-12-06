#include "chunk_kda_bwd_fused.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ChunkKdaBwdFused);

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
    aclOpExecutor *executor, const char *layout, bool useBetaSigmoid, bool useL2Norm)
{
    L0_DFX(ChunkKdaBwdFused, q, k, v, beta, gk, aqk, akk, qg, kg,
           vNew, h, dO, rawG, aLog, dtBias, qRstd, kRstd, scale, chunkSize, lowerBound,
           dq, dk, dv, db, dg, dA, dBias);

    const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ChunkKdaBwdFused,
        OP_INPUT(q, k, v, beta, gk, aqk, akk, qg, kg, vNew, h, dO,
                 rawG, aLog, dtBias, qRstd, kRstd),
        OP_OUTPUT(dq, dk, dv, db, dg, dA, dBias),
        OP_ATTR(layout, scale, chunkSize, static_cast<float>(lowerBound),
                static_cast<int64_t>(useBetaSigmoid), static_cast<int64_t>(useL2Norm)));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "ADD_TO_LAUNCHER_LIST_AICORE ChunkKdaBwdFused failed.");
        return {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    }
    return {dq, dk, dv, db, dg, dA, dBias};
}

} // namespace l0op
