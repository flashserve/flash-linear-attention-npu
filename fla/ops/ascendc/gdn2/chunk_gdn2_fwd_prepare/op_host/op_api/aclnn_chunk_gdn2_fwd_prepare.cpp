/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "aclnn_chunk_gdn2_fwd_prepare.h"
#include "chunk_gdn2_fwd_prepare.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/tensor_view_utils.h"
#include <cmath>
#include <cstring>
#include <initializer_list>
using namespace op;
namespace {
bool Same(const aclTensor *t,std::initializer_list<int64_t> shape) {
 if(!t || t->GetViewShape().GetDimNum()!=shape.size()) return false;
 size_t i=0; for(auto d:shape) if(t->GetViewShape().GetDim(i++)!=d) return false;
 return true;
}
}
extern "C" aclnnStatus aclnnChunkGdn2FwdPrepareGetWorkspaceSize(
    const aclTensor * q,
    const aclTensor * k,
    const aclTensor * v,
    const aclTensor * g,
    const aclTensor * bGate,
    const aclTensor * wGate,
    const aclTensor * aLogOptional,
    const aclTensor * dtBiasOptional,
    const aclIntArray * cuSeqlensOptional,
    const aclIntArray * chunkIndicesOptional,
    const char * layout,
    double scale,
    int64_t chunkSize,
    double epsilon,
    bool useQkL2normInKernel,
    bool useGateInKernel,
    bool safeGate,
    double lowerBound,
    bool useExp2,
    const aclTensor * gkOut,
    const aclTensor * aqkOut,
    const aclTensor * akkOut,
    const aclTensor * wOut,
    const aclTensor * uOut,
    const aclTensor * qgOut,
    const aclTensor * kgOut,
    const aclTensor * qgScaledOut,
    const aclTensor * qHatOut,
    const aclTensor * kHatOut,
    const aclTensor * qRstdOut,
    const aclTensor * kRstdOut,
    int64_t stopStage, uint64_t *workspaceSize, aclOpExecutor **executor) {
 L2_DFX_PHASE_1(aclnnChunkGdn2FwdPrepare, DFX_IN(q,k,v,g,bGate,wGate,layout,stopStage), DFX_OUT(gkOut,aqkOut,akkOut,wOut,uOut,qgOut,kgOut,qgScaledOut,qHatOut,kHatOut,qRstdOut,kRstdOut));
 if(!workspaceSize||!executor||!q||!k||!v||!g||!bGate||!wGate) return ACLNN_ERR_PARAM_NULLPTR;
 if(!layout||std::strcmp(layout,"BNSD") || chunkSize!=64 || (stopStage<0||stopStage>8||stopStage==4) ||
    !std::isfinite(scale)||!std::isfinite(epsilon)||epsilon<=0 || !std::isfinite(lowerBound) ||
    (useGateInKernel&&safeGate&&(lowerBound < -5 || lowerBound >=0))) return ACLNN_ERR_PARAM_INVALID;
 if(q->GetViewShape().GetDimNum()!=4 || v->GetViewShape().GetDimNum()!=4) return ACLNN_ERR_PARAM_INVALID;
 const int64_t D=q->GetViewShape().GetDim(3);
 const int64_t B=q->GetViewShape().GetDim(0),H=q->GetViewShape().GetDim(1),S=q->GetViewShape().GetDim(2),N=v->GetViewShape().GetDim(1);
 if((D!=64&&D!=128)||B<=0||S<=0||H<=0||N<H||N%H|| !Same(q,{B,H,S,D})||!Same(k,{B,H,S,D})||!Same(v,{B,N,S,D})) return ACLNN_ERR_PARAM_INVALID;
 const auto dtype=q->GetDataType();
 if(dtype!=DataType::DT_BF16 && dtype!=DataType::DT_FLOAT16) return ACLNN_ERR_PARAM_INVALID;
 for(auto *t:{q,k,v}) if(t->GetDataType()!=dtype) return ACLNN_ERR_PARAM_INVALID;
 for(auto *t:{g,bGate,wGate}) if(t->GetDataType()!=DataType::DT_FLOAT || !Same(t,{B,N,S,D})) return ACLNN_ERR_PARAM_INVALID;
 if(useGateInKernel && (!aLogOptional||aLogOptional->GetDataType()!=DataType::DT_FLOAT||!Same(aLogOptional,{N}))) return ACLNN_ERR_PARAM_INVALID;
 if(useGateInKernel&&dtBiasOptional && (dtBiasOptional->GetDataType()!=DataType::DT_FLOAT||!Same(dtBiasOptional,{N*D}))) return ACLNN_ERR_PARAM_INVALID;
 const aclTensor *outs[]={gkOut, aqkOut, akkOut, wOut, uOut, qgOut, kgOut, qgScaledOut, qHatOut, kHatOut, qRstdOut, kRstdOut};
 for(size_t i=0;i<12;++i) {
  auto *t=outs[i];if(!t) return ACLNN_ERR_PARAM_NULLPTR;
  if(!IsContiguous(t)||t->GetDataType()!=(i==0||i>=10?DataType::DT_FLOAT:dtype)) return ACLNN_ERR_PARAM_INVALID;
  bool ok=i<8?Same(t,{B,N,S,i==1||i==2?64:D}):i<10?Same(t,{B,H,S,D}):Same(t,{B,H,S});
  if(!ok) return ACLNN_ERR_PARAM_INVALID;
 }
 auto unique=CREATE_EXECUTOR(); if(unique.get()==nullptr) return ACLNN_ERR_INNER_CREATE_EXECUTOR;
 for(auto **t:{&q,&k,&v,&g,&bGate,&wGate,&aLogOptional,&dtBiasOptional}) if(*t) {
  *t=l0op::Contiguous(*t,unique.get());if(!*t) return ACLNN_ERR_INNER_NULLPTR;
 }
 auto result=l0op::ChunkGdn2FwdPrepare(q, k, v, g, bGate, wGate, aLogOptional, dtBiasOptional, cuSeqlensOptional, chunkIndicesOptional, layout, scale, chunkSize, epsilon, useQkL2normInKernel, useGateInKernel, safeGate, lowerBound, useExp2, gkOut, aqkOut, akkOut, wOut, uOut, qgOut, kgOut, qgScaledOut, qHatOut, kHatOut, qRstdOut, kRstdOut, stopStage,unique.get());
 if(!result[0]) return ACLNN_ERR_INNER_NULLPTR;
 *workspaceSize=unique->GetWorkspaceSize();unique.ReleaseTo(executor);return ACLNN_SUCCESS;
}
extern "C" aclnnStatus aclnnChunkGdn2FwdPrepare(void *workspace,uint64_t workspaceSize,aclOpExecutor *executor,aclrtStream stream) {
 L2_DFX_PHASE_2(aclnnChunkGdn2FwdPrepare);
 return CommonOpExecutorRun(workspace,workspaceSize,executor,stream);
}
