#include "aclnn_mega_recurrent_kda_metadata.h"
#include "opdev/aicpu/aicpu_task.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/platform.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "op_common/log/log.h"
#include "opdev/tensor_view_utils.h"
#include <string>

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(MegaRecurrentKdaMetadata);

aclnnStatus LaunchSequencePlan(const aclTensor *prefix, const aclTensor *plan, aclOpExecutor *executor)
{
    static internal::AicpuTaskSpace space("MegaRecurrentKdaMetadata");
    return ADD_TO_LAUNCHER_LIST_AICPU(MegaRecurrentKdaMetadata, OP_ATTR_NAMES({}), OP_INPUT(prefix), OP_OUTPUT(plan),
                                      OP_ATTR());
}
} // namespace l0op

extern "C" aclnnStatus aclnnMegaRecurrentKdaMetadataGetWorkspaceSize(const aclTensor *cuSeqlens, int64_t tokens,
                                                                     const aclTensor *plan, uint64_t *workspaceSize,
                                                                     aclOpExecutor **executor)
{
    if (!cuSeqlens) {
        OP_LOGE_WITH_INVALID_INPUT("aclnnMegaRecurrentKdaMetadata", "cuSeqlens");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!plan) {
        OP_LOGE_WITH_INVALID_INPUT("aclnnMegaRecurrentKdaMetadata", "plan");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!workspaceSize) {
        OP_LOGE_WITH_INVALID_INPUT("aclnnMegaRecurrentKdaMetadata", "workspaceSize");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!executor) {
        OP_LOGE_WITH_INVALID_INPUT("aclnnMegaRecurrentKdaMetadata", "executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto dtype = cuSeqlens->GetDataType();
    const auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (arch != NpuArch::DAV_3510 && arch != NpuArch::DAV_2201) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKdaMetadata", "soc",
            "unsupported NPU architecture for MegaRecurrentKdaMetadata");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (tokens < 1 || tokens > 384) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKdaMetadata", "tokens",
            "tokens=" + std::to_string(tokens) + " is out of supported range [1, 384]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (cuSeqlens->GetViewShape().GetDimNum() != 1 || cuSeqlens->Numel() < 2 ||
        cuSeqlens->GetViewStrides()[0] != 1 || (dtype != DataType::DT_INT32 && dtype != DataType::DT_INT64) ||
        plan->GetViewShape().GetDimNum() != 1 || plan->Numel() != 2 + (tokens + 15) / 16 ||
        plan->GetDataType() != DataType::DT_INT32 || plan->GetViewStrides()[0] != 1) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKdaMetadata", "cu_seqlens/plan",
            "invalid cu_seqlens (requires 1D contiguous INT32/INT64 with length B+1 >= 2) or plan tensor");
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto holder = CREATE_EXECUTOR();
    if (!holder.get()) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto status = l0op::LaunchSequencePlan(cuSeqlens, plan, holder.get());
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    *workspaceSize = holder->GetWorkspaceSize();
    holder.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnMegaRecurrentKdaMetadata(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                                     aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
