#include "register/op_impl_registry.h"
namespace {
ge::graphStatus Infer(gert::InferShapeContext *ctx)
{
    *ctx->GetOutputShape(0) = *ctx->GetInputShape(3);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Types(gert::InferDataTypeContext *ctx)
{
    ctx->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_INFERSHAPE(GlmKdaPdVerify).InferShape(Infer).InferDataType(Types);
