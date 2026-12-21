// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "flash_kda_fwd_c32.h"
#include "../flash_kda_fwd_c32_contract.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
using namespace op;
namespace l0op {
OP_TYPE_REGISTER(FlashKdaFwdC32);
aclnnStatus FlashKdaFwdC32(const aclTensor* q,const aclTensor* k,const aclTensor* v,
    const aclTensor* g,const aclTensor* beta,const aclTensor* aLog,const aclTensor* dt,const aclTensor* initial,
    const aclIntArray* cu,const aclIntArray* indices,const aclTensor* output,const aclTensor* final,bool stateVFirst,bool outputFinalState,float lower,aclOpExecutor* executor)
{
    // Host-only metadata conversion is executor-owned; all numerical data stay on device.
    const auto* cuTensor=cu==nullptr ? nullptr:executor->ConvertToTensor(cu,DataType::DT_INT64);
    const auto* indexTensor=indices==nullptr ? nullptr:executor->ConvertToTensor(indices,DataType::DT_INT64);
    if((cu!=nullptr && cuTensor==nullptr) || (indices!=nullptr && indexTensor==nullptr))return ACLNN_ERR_INNER_NULLPTR;
    // Own descriptor views: do not normalize caller metadata in place. InferShape
    // consumes logical shapes; restore the true physical extent before launch.
    const aclTensor* originals[]={q,k,v,g,beta,aLog,dt,output,initial,final};
    aclTensor* views[10]={};
    for(size_t i=0;i<10;++i) {
        const auto* source=originals[i];if(source==nullptr)continue;
        views[i]=executor->CreateView(source,source->GetViewShape(),source->GetStorageShape(),
            source->GetViewStrides(),source->GetViewOffset());
        if(views[i]==nullptr)return ACLNN_ERR_INNER_NULLPTR;
        // CreateView validates offset against the real allocation first. The
        // following temporary metadata are only for shape inference; no data
        // are read until the exact storage extent/offset are restored below.
        views[i]->SetStorageShape(source->GetViewShape());
        views[i]->SetViewOffset(0);
        views[i]->SetOriginalShape(source->GetViewShape());
        views[i]->SetStorageFormat(Format::FORMAT_ND);
        views[i]->SetViewFormat(Format::FORMAT_ND);
        views[i]->SetOriginalFormat(Format::FORMAT_ND);
    }
    q=views[0];k=views[1];v=views[2];g=views[3];beta=views[4];aLog=views[5];dt=views[6];
    auto* out=views[7];
    constexpr float scale=FlashKdaC32Contract::Scale,epsilon=1e-6F;
    const char* layout="BSND";
    constexpr int64_t policy=FlashKdaC32Contract::PolicyIdentity;
    initial=views[8];auto* finalView=views[9];
    // SDK InferShape updates every declared output descriptor, including
    // optional ones. Keep a real executor-owned empty descriptor when no
    // final state is requested; this allocates no state buffer and the
    // kernel's export flag remains false.
    if(finalView==nullptr) {
        op::Shape empty;empty.AppendDim(0);
        finalView=executor->AllocTensor(empty,DataType::DT_FLOAT,Format::FORMAT_ND);
        if(finalView==nullptr)return ACLNN_ERR_INNER_NULLPTR;
    }
    auto status=INFER_SHAPE(FlashKdaFwdC32,
        OP_INPUT(q,k,v,g,beta,aLog,dt,initial,cuTensor,indexTensor),OP_OUTPUT(out,finalView),
        OP_ATTR(layout,scale,true,lower,true,stateVFirst,epsilon,true,true,false,true,policy,outputFinalState));
    if(status!=ACLNN_SUCCESS)return status;
    for(size_t i=0;i<10;++i) {
        const auto* source=originals[i];if(source==nullptr)continue;
        views[i]->SetViewShape(source->GetViewShape());
        views[i]->SetViewStrides(source->GetViewStrides());
        views[i]->SetViewOffset(source->GetViewOffset());
        views[i]->SetStorageShape(source->GetStorageShape());
        views[i]->SetOriginalShape(source->GetViewShape());
    }
    return ADD_TO_LAUNCHER_LIST_AICORE(FlashKdaFwdC32,
        OP_INPUT(q,k,v,g,beta,aLog,dt,initial,cuTensor,indexTensor),OP_OUTPUT(out,finalView),
        OP_ATTR(layout,scale,true,lower,true,stateVFirst,epsilon,true,true,false,true,policy,outputFinalState));
}
} // namespace l0op
