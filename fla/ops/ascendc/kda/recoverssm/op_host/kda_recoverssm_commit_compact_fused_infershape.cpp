#include "kda_layer_tables.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

namespace ops
{
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto *state = context->GetInputShape(KdaRecoverssm::StateRefInput);
    const auto *conv = context->GetInputShape(KdaRecoverssm::ConvRefInput);
    auto *stateOut = context->GetOutputShape(0);
    auto *convOut = context->GetOutputShape(1);
    if (state == nullptr || conv == nullptr || stateOut == nullptr || convOut == nullptr) {
        const char *name = !state      ? "initialStateRef"
                           : !conv     ? "convStateRef"
                           : !stateOut ? "initialStateOut"
                                       : "convStateOut";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), name,
            "InferShape received a null shape pointer, expected an input or writable output shape.");
        return ge::GRAPH_FAILED;
    }
    *stateOut = *state;
    *convOut = *conv;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(KdaRecoverssm::StateRefInput));
    context->SetOutputDataType(1, context->GetInputDataType(KdaRecoverssm::ConvRefInput));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(KdaRecoverssmCommitCompactFused).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops
