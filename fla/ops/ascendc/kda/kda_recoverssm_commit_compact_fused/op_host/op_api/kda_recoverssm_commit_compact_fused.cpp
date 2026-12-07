#include "kda_recoverssm_commit_compact_fused.h"

#include <string>
#include "op_common/log/log.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op
{
OP_TYPE_REGISTER(KdaRecoverssmCommitCompactFused);

aclnnStatus KdaRecoverssmCommitCompactFused(
    const aclTensor *stateBases, const aclTensor *correctionBases, const aclTensor *correctionBlockStrides,
    const aclTensor *convBases, const aclTensor *convBlockStrides, const aclTensor *convChannelStrides,
    const aclTensor *convTokenStrides, const aclTensor *initialStateRef, const aclTensor *correctionRef,
    const aclTensor *convStateRef, const aclTensor *k, const aclTensor *g, const aclTensor *stateIndices,
    const aclTensor *commitLens, const aclTensor *finalStateIndices, const aclTensor *boundaryStateIndices,
    const aclTensor *boundaryRecoveryLens, const aclTensor *initialStateOut, const aclTensor *convStateOut,
    int64_t layers, int64_t blocks, int64_t heads, int64_t channels, int64_t history, int64_t cacheTokens,
    int64_t convLayout, aclOpExecutor *executor)
{
    L0_DFX(KdaRecoverssmCommitCompactFused, initialStateRef, correctionRef, convStateRef, k, g, stateIndices,
           commitLens, finalStateIndices, boundaryStateIndices, boundaryRecoveryLens, layers, blocks, heads, channels,
           history, cacheTokens, convLayout, initialStateOut, convStateOut);
    struct InputView {
        const char *name;
        const aclTensor **tensor;
    };
    const InputView inputs[] = {{"stateBases", &stateBases},
                                {"correctionBases", &correctionBases},
                                {"correctionBlockStrides", &correctionBlockStrides},
                                {"convBases", &convBases},
                                {"convBlockStrides", &convBlockStrides},
                                {"convChannelStrides", &convChannelStrides},
                                {"convTokenStrides", &convTokenStrides},
                                {"initialStateRef", &initialStateRef},
                                {"correctionRef", &correctionRef},
                                {"convStateRef", &convStateRef},
                                {"k", &k},
                                {"g", &g},
                                {"stateIndices", &stateIndices},
                                {"commitLens", &commitLens},
                                {"finalStateIndices", &finalStateIndices},
                                {"boundaryStateIndices", &boundaryStateIndices},
                                {"boundaryRecoveryLens", &boundaryRecoveryLens}};
    for (const auto &arg : inputs) {
        const auto *input = *arg.tensor;
        auto *view = executor->CreateView(input, input->GetViewShape(), input->GetStorageShape(),
                                          input->GetViewStrides(), input->GetViewOffset());
        if (view == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "KdaRecoverssmCommitCompactFused", arg.name,
                "CreateView returned null; expected an executor view preserving the input offset and strides.");
            return ACLNN_ERR_INNER_NULLPTR;
        }
        view->SetOriginalShape(view->GetViewShape());
        *arg.tensor = view;
    }
    initialStateOut->SetOriginalShape(initialStateOut->GetViewShape());
    convStateOut->SetOriginalShape(convStateOut->GetViewShape());
    const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        KdaRecoverssmCommitCompactFused,
        OP_INPUT(stateBases, correctionBases, correctionBlockStrides, convBases, convBlockStrides, convChannelStrides,
                 convTokenStrides, initialStateRef, correctionRef, convStateRef, k, g, stateIndices, commitLens,
                 finalStateIndices, boundaryStateIndices, boundaryRecoveryLens),
        OP_OUTPUT(initialStateOut, convStateOut),
        OP_ATTR(layers, blocks, heads, channels, history, cacheTokens, convLayout));
    if (ret != ACLNN_SUCCESS) {
        const auto reason = std::string("AiCore launcher returned ") + std::to_string(ret) +
                            ", expected ACLNN_SUCCESS when enqueuing the fused kernel.";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaRecoverssmCommitCompactFused", "ADD_TO_LAUNCHER_LIST_AICORE",
                                                 reason);
    }
    return ret;
}
} // namespace l0op
