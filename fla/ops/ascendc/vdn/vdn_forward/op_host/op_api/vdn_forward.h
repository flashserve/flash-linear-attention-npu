// SPDX-License-Identifier: BSD-3-Clause
#ifndef OP_API_INC_LEVEL0_VDN_FORWARD_H
#define OP_API_INC_LEVEL0_VDN_FORWARD_H

#include <cstdint>
#include "opdev/op_executor.h"

namespace l0op {

const aclTensor *VdnForward(const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *beta,
                            const aclTensor *bounds, const aclTensor *frameMean, const aclTensor *downWeight,
                            const aclTensor *upWeight, const aclTensor *dtBias, const aclTensor *aLog,
                            const aclTensor *textKOptional, const aclTensor *textVOptional,
                            const aclTensor *textBetaOptional, const aclTensor *kSpatialOptional,
                            const aclTensor *kTemporalOptional, const aclTensor *vSpatialOptional,
                            const aclTensor *vTemporalOptional, int64_t gridH, int64_t gridW, int64_t frameTile,
                            const aclTensor *out, aclOpExecutor *executor);

} // namespace l0op
#endif // OP_API_INC_LEVEL0_VDN_FORWARD_H
