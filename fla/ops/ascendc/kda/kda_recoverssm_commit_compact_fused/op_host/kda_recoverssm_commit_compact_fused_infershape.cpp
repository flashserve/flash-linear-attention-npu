#include "kda_layer_tables.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

namespace ops
{
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    size_t output = 0;
    for (const auto group : {KdaRecoverssm::StateRefInput, KdaRecoverssm::ConvRefInput}) {
        const auto *info = context->GetIrInputInstanceInfo(group);
        if (!info) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "pages", "Missing dynamic input group.");
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < info->GetInstanceNum(); ++i) {
            const auto *in = context->GetDynamicInputShape(group, i);
            auto *out = context->GetOutputShape(output++);
            if (!in || !out) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "pages", "Missing layer shape.");
                return ge::GRAPH_FAILED;
            }
            *out = *in;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    size_t output = 0;
    for (const auto group : {KdaRecoverssm::StateRefInput, KdaRecoverssm::ConvRefInput}) {
        const auto *info = context->GetIrInputInstanceInfo(group);
        if (!info) {
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < info->GetInstanceNum(); ++i) {
            if (context->SetOutputDataType(output++, context->GetDynamicInputDataType(group, i)) != ge::GRAPH_SUCCESS) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(KdaRecoverssmCommitCompactFused).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops
