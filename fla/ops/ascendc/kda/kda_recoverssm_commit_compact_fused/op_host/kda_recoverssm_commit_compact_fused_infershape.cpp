// 根据 State 和 Conv 输入列表推导动态输出描述符。

#include "op_api/kda_recoverssm_commit_compact_fused.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

namespace ops
{
// 获取两个可写输入列表在错误信息中使用的名称。
static const char *PageGroupName(size_t group)
{
    return group == KdaRecoverssm::StateRefInput ? "state" : "conv";
}

// 按 GE 输出顺序逐层复制可写输入的形状，先 State 后 Conv。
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

// 将对应输入的数据类型传给每个原地输出描述符。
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
} // 命名空间 ops
