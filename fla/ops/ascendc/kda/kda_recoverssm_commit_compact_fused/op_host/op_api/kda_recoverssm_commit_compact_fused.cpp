// 为执行器绑定输入张量视图，并将原地执行的 AIV kernel 加入启动队列。

#include "kda_recoverssm_commit_compact_fused.h"

#include "../../op_kernel/kda_recoverssm_commit_compact_fused_tiling.h"
#include <string>
#include <vector>
#include "op_common/log/log.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op
{
OP_TYPE_REGISTER(KdaRecoverssmCommitCompactFused);

// 保留逻辑形状、步长和存储偏移，并以逻辑形状作为 GE 看到的原始形状。
static const aclTensor *ExecutorView(const aclTensor *input, aclOpExecutor *executor)
{
    auto *view = executor->CreateView(input, input->GetViewShape(), input->GetStorageShape(),
                                      input->GetViewStrides(), input->GetViewOffset());
    if (view) {
        view->SetOriginalShape(view->GetViewShape());
    } else {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaRecoverssmCommitCompactFused", "executor",
            "Tensor view creation failed.");
    }
    return view;
}

// 由执行器持有输入描述符，State 和 Conv 的输出与输入共享存储。
aclnnStatus KdaRecoverssmCommitCompactFused(
    const aclTensorList *state, const aclTensorList *correction, const aclTensorList *conv,
    const aclTensorList *key, const aclTensorList *decay, const aclTensor *const *requests, bool alignMode,
    int64_t nullBlockId, aclOpExecutor *executor)
{
    L0_DFX(KdaRecoverssmCommitCompactFused, state, correction, conv, key, decay, alignMode, nullBlockId);
    const aclTensorList *groups[] = {state, correction, conv, key, decay};
    for (auto &group : groups) {
        std::vector<const aclTensor *> views;
        views.reserve(group->Size());
        for (size_t layer = 0; layer < group->Size(); ++layer) {
            const auto *view = ExecutorView((*group)[layer], executor);
            if (!view) {
                return ACLNN_ERR_INNER_NULLPTR;
            }
            views.push_back(view);
        }
        group = executor->AllocTensorList(views.data(), views.size());
        if (!group) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaRecoverssmCommitCompactFused", "executor",
                "Tensor list allocation failed.");
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    const aclTensor *plan[KdaRecoverssm::PlanVectors];
    for (size_t i = 0; i < KdaRecoverssm::PlanVectors; ++i) {
        plan[i] = ExecutorView(requests[i], executor);
        if (!plan[i]) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    const auto status = ADD_TO_LAUNCHER_LIST_AICORE(KdaRecoverssmCommitCompactFused,
        OP_INPUT(groups[0], groups[1], groups[2], groups[3], groups[4], plan[0], plan[1], plan[2], plan[3],
                 plan[4], plan[5], plan[6]),
        OP_OUTPUT(groups[0], groups[2]), OP_ATTR(alignMode, nullBlockId));
    if (status != ACLNN_SUCCESS) {
        const std::string reason = "AiCore launcher failed to enqueue the fused kernel: expected " +
            std::to_string(ACLNN_SUCCESS) + ", got " + std::to_string(status);
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaRecoverssmCommitCompactFused", "Kernel Launch", reason);
    }
    return status;
}
} // 命名空间 l0op
