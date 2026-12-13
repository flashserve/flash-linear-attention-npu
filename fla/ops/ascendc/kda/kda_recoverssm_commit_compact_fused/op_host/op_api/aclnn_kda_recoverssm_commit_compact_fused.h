// 声明融合提交和卷积历史压缩的两阶段 ACLNN 公开入口。

#pragma once

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

// 校验输入张量，构造执行器并返回以字节计的 workspace 大小。
__attribute__((visibility("default"))) aclnnStatus aclnnKdaRecoverssmCommitCompactFusedGetWorkspaceSize(
    const aclTensorList *conv, const aclTensorList *state, const aclTensorList *correction,
    const aclTensorList *normalizedKey, const aclTensorList *decay, const aclTensor *stateIndices,
    const aclTensor *commitLens, const aclTensor *finalStateIndices, const aclTensor *stateCommitLensOptional,
    const aclTensor *boundaryCommitLensOptional, const aclTensor *boundaryStateIndicesOptional,
    const aclTensor *boundaryRecoveryLensOptional, bool alignMode, int64_t nullBlockId,
    uint64_t *workspaceSize, aclOpExecutor **executor);

// 用传入的 workspace 在调用方设备流上提交已准备好的执行器。
__attribute__((visibility("default"))) aclnnStatus aclnnKdaRecoverssmCommitCompactFused(void *workspace,
                                                                                        uint64_t workspaceSize,
                                                                                        aclOpExecutor *executor,
                                                                                        aclrtStream stream);

#ifdef __cplusplus
}
#endif
