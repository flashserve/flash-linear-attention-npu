// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "flash_kda_fwd_c32_host_validation.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    if(context==nullptr)return ge::GRAPH_FAILED;
    if(!FlashKdaC32Host::Attributes(context))return ge::GRAPH_FAILED;
    const auto* q=context->GetInputShape(0);auto* output=context->GetOutputShape(0);
    if(q==nullptr || output==nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),"q/attn_out shape");return ge::GRAPH_FAILED;
    }
    if(!FlashKdaC32Contract::QueryShape(*q)) {
        OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(),"q","unsupported","[1,T,H,128],T=1..131072,H=4/8");return ge::GRAPH_FAILED;
    }
    for(size_t i=1;i<7;++i) {
        const auto* shape=context->GetInputShape(i);
        if(shape==nullptr || !FlashKdaC32Contract::DataShape(*shape,i,q->GetDim(1),q->GetDim(2))) {
            OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(),FlashKdaC32Host::Names[i],"mismatch","contract BSND shape");return ge::GRAPH_FAILED;
        }
    }
    int64_t sequences=1;
    if(const auto* cu=context->GetOptionalInputShape(8)) {
        if(cu->GetDimNum()!=1 || (cu->GetDim(0)<2 || cu->GetDim(0)>q->GetDim(1)+1))return ge::GRAPH_FAILED;
        sequences=cu->GetDim(0)-1;
    }
    const auto validState=[&](const gert::Shape* state) {
        return state!=nullptr && state->GetDimNum()==4 && state->GetDim(0)==sequences &&
            state->GetDim(1)==q->GetDim(2) && state->GetDim(2)==128 && state->GetDim(3)==128;
    };
    if(const auto* state=context->GetOptionalInputShape(7))if(!validState(state)) {
        OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(),"initial_state","mismatch","[Nseq,H,128,128]");return ge::GRAPH_FAILED;
    }
    const auto* exportState=context->GetAttrs()->GetAttrPointer<bool>(12);
    if(exportState==nullptr)return ge::GRAPH_FAILED;
    if(*exportState) {
        auto* state=context->GetOutputShape(1);
        if(state==nullptr)return ge::GRAPH_FAILED;
        state->SetDimNum(4);state->SetDim(0,sequences);state->SetDim(1,q->GetDim(2));state->SetDim(2,128);state->SetDim(3,128);
    }
    *output=*q;return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferType(gert::InferDataTypeContext* context) {
    if(context==nullptr)return ge::GRAPH_FAILED;
    for(size_t i=0;i<7;++i) {
        if(context->GetInputDataType(i)!=(i<3 ? ge::DT_BF16:ge::DT_FLOAT)) {
            OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(),FlashKdaC32Host::Names[i],"unsupported",i<3 ? "BF16":"FP32");return ge::GRAPH_FAILED;
        }
    }
    context->SetOutputDataType(0,ge::DT_BF16);context->SetOutputDataType(1,ge::DT_FLOAT);return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(FlashKdaFwdC32).InferShape(InferShape).InferDataType(InferType);
} // namespace ops
