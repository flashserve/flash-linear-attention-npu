#include "kda_layer_tables.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

namespace ops
{
static const char *PageGroupName(size_t group)
{
    return group == KdaRecoverssm::StateRefInput ? "state" : "conv";
}

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    size_t output = 0;
    for (const auto group : {KdaRecoverssm::StateRefInput, KdaRecoverssm::ConvRefInput}) {
        const auto *info = context->GetIrInputInstanceInfo(group);
        if (!info) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context->GetNodeName(), PageGroupName(group), "Expected a dynamic input group, got no group.");
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < info->GetInstanceNum(); ++i) {
            const auto *in = context->GetDynamicInputShape(group, i);
            auto *out = context->GetOutputShape(output++);
            if (!in || !out) {
                const std::string reason = "Expected input and output shapes at layer " + std::to_string(i) +
                    ", got no " + (in == nullptr ? "input" : "output") + " shape.";
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), PageGroupName(group), reason.c_str());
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
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context->GetNodeName(), PageGroupName(group), "Expected a dynamic input group, got no group.");
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < info->GetInstanceNum(); ++i) {
            const auto status = context->SetOutputDataType(output++, context->GetDynamicInputDataType(group, i));
            if (status != ge::GRAPH_SUCCESS) {
                const std::string reason = "Setting the output dtype at layer " + std::to_string(i) +
                    " failed: expected GRAPH_SUCCESS, got " + std::to_string(status) + ".";
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), PageGroupName(group), reason.c_str());
                return ge::GRAPH_FAILED;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(KdaRecoverssmCommitCompactFused).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops
