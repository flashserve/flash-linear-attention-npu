// SPDX-License-Identifier: BSD-3-Clause
#include "op_common/log/log.h"
#include "vdn_forward.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(VdnForward);

const aclTensor *VdnForward(const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *beta,
                            const aclTensor *bounds, const aclTensor *frameMean, const aclTensor *downWeight,
                            const aclTensor *upWeight, const aclTensor *dtBias, const aclTensor *aLog,
                            const aclTensor *textKOptional, const aclTensor *textVOptional,
                            const aclTensor *textBetaOptional, const aclTensor *kSpatialOptional,
                            const aclTensor *kTemporalOptional, const aclTensor *vSpatialOptional,
                            const aclTensor *vTemporalOptional, int64_t gridH, int64_t gridW, int64_t frameTile,
                            const aclTensor *out, aclOpExecutor *executor)
{
    L0_DFX(VdnForward, q, k, v, beta, bounds, frameMean, downWeight, upWeight, dtBias, aLog, textKOptional,
           textVOptional, textBetaOptional, kSpatialOptional, kTemporalOptional, vSpatialOptional, vTemporalOptional,
           gridH, gridW, frameTile, out);
    const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        VdnForward,
        OP_INPUT(q, k, v, beta, bounds, frameMean, downWeight, upWeight, dtBias, aLog, textKOptional, textVOptional,
                 textBetaOptional, kSpatialOptional, kTemporalOptional, vSpatialOptional, vTemporalOptional),
        OP_OUTPUT(out), OP_ATTR(gridH, gridW, frameTile));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("VdnForward", "executor", "failed to enqueue VdnForward");
        return nullptr;
    }
    return out;
}

} // namespace l0op
