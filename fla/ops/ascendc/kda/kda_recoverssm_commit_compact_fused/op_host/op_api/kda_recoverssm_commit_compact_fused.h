#pragma once

#include "aclnn/aclnn_base.h"

namespace l0op
{
aclnnStatus KdaRecoverssmCommitCompactFused(
    const aclTensorList *state, const aclTensorList *correction, const aclTensorList *conv,
    const aclTensorList *key, const aclTensorList *decay, const aclTensor *const *requests, bool alignMode,
    int64_t nullBlockId, aclOpExecutor *executor);
} // namespace l0op
