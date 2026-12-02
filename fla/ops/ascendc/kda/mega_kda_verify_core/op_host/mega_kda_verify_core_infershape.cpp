#include "register/op_impl_registry.h"
namespace {
ge::graphStatus Infer(gert::InferShapeContext *ctx)
{
    *ctx->GetOutputShape(0) = *ctx->GetInputShape(0);
    *ctx->GetOutputShape(1) = *ctx->GetInputShape(0);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Types(gert::InferDataTypeContext *ctx)
{
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    ctx->SetOutputDataType(1, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
}
IMPL_OP_INFERSHAPE(MegaKdaVerifyCore).InferShape(Infer).InferDataType(Types);
