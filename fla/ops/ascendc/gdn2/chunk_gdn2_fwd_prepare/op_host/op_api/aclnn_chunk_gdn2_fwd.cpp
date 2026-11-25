/** Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause */
#include "aclnn_chunk_gdn2_fwd.h"
#include "acl/acl.h"
#include "chunk_gdn2_fwd_prepare.h"
#include "../chunk_gdn2_fwd_prepare_output_mask.h"
#include "../../../chunk_gdn2_fwd/op_host/op_api/chunk_gdn2_fwd.h"
#include "../../../../kda/chunk_kda_fwd_finalize/op_host/op_api/chunk_kda_fwd_finalize.h"
#include "../../../../gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/op_api/chunk_fwd_h.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transpose.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <vector>
using namespace op;
namespace {
op::Shape MakeShape(std::initializer_list<int64_t> dims) {
 op::Shape s; for(auto x:dims) s.AppendDim(x); return s;
}
bool HasShape(const aclTensor *t,const op::Shape &shape) {
 return t && t->GetViewShape()==shape;
}
void Normalize(const aclTensor *t) {
 if(!t) return;
 auto *m=const_cast<aclTensor *>(t);
 m->SetStorageShape(t->GetViewShape());m->SetOriginalShape(t->GetViewShape());
 m->SetStorageFormat(Format::FORMAT_ND);m->SetViewFormat(Format::FORMAT_ND);
 m->SetOriginalFormat(Format::FORMAT_ND);
}
const aclTensor *Allocate(aclOpExecutor *e,const op::Shape &s,DataType type) {
 auto *t=e->AllocTensor(s,type,Format::FORMAT_ND);Normalize(t);return t;
}
const aclTensor *Reshape(const aclTensor *t,const op::Shape &s,aclOpExecutor *e) {
 if(!t) return nullptr;
 auto *result=l0op::Reshape(t,s,e);Normalize(result);return result;
}
const aclTensor *HeadMajor(const aclTensor *t,int layout,int64_t b,int64_t h,int64_t s,
                          bool gate,aclOpExecutor *e) {
 t=l0op::Contiguous(t,e);if(!t)return nullptr;
 if(layout==0 || layout==2) {
  const int64_t perm4[]={0,2,1,3},perm3[]={1,0,2};
  auto *perm=e->AllocIntArray(layout==0?perm4:perm3,layout==0?4:3);
  if(!perm)return nullptr;
  t=l0op::Transpose(t,perm,e);if(!t)return nullptr;
  t=l0op::Contiguous(t,e);if(!t)return nullptr;
 }
 if(gate && t->GetDataType()!=DataType::DT_FLOAT) {
  t=l0op::Cast(t,DataType::DT_FLOAT,e);if(!t)return nullptr;
 }
 return Reshape(t,MakeShape({b,h,s,t->GetViewShape().GetDim(t->GetViewShape().GetDimNum()-1)}),e);
}
const aclTensor *Matrix(const aclTensor *out,const op::Shape &internal,DataType type,
                        aclOpExecutor *e) {
 return out?Reshape(out,internal,e):Allocate(e,internal,type);
}
bool ValidOutput(const aclTensor *t,const op::Shape &shape,DataType type,bool required=false) {
 return t?(HasShape(t,shape)&&t->GetDataType()==type&&IsContiguous(t)):!required;
}
}
extern "C" aclnnStatus aclnnChunkGdn2FwdGetWorkspaceSize(
 const aclTensor *q,const aclTensor *k,const aclTensor *v,
 const aclTensor *g,const aclTensor *bGate,const aclTensor *wGate,
 const aclTensor *aLog,const aclTensor *dtBias,const aclTensor *initialState,
 const aclIntArray *cuSeqlens,const aclIntArray *chunkIndices,
 const char *layout,double scale,int64_t chunkSize,bool safeGate,
 double lowerBound,bool useGateInKernel,bool stateVFirst,double epsilon,
 bool useQkL2normInKernel,bool useExp2,
 const aclTensor *attnOut,const aclTensor *finalStateOut,
 const aclTensor *gkOut,const aclTensor *aqkOut,const aclTensor *akkOut,
 const aclTensor *wOut,const aclTensor *uOut,const aclTensor *qgOut,
 const aclTensor *kgOut,const aclTensor *vNewOut,const aclTensor *hOut,
 const aclTensor *qHatOut,const aclTensor *kHatOut,
 const aclTensor *qRstdOut,const aclTensor *kRstdOut,
 uint64_t *workspaceSize,aclOpExecutor **executor) {
 L2_DFX_PHASE_1(aclnnChunkGdn2Fwd,DFX_IN(q,k,v,g,bGate,wGate,layout,cuSeqlens),DFX_OUT(attnOut,finalStateOut));
 CHECK_COND(workspaceSize&&executor&&q&&k&&v&&g&&bGate&&wGate&&attnOut&&aqkOut,
  ACLNN_ERR_PARAM_NULLPTR,"GDN2 requires q/k/v/g/b_gate/w_gate, attnOut and aqkOut.");
 *workspaceSize=0;*executor=nullptr;
 for(auto *t:{q,k,v,g,bGate,wGate,initialState,attnOut,finalStateOut,gkOut,aqkOut,akkOut,
              wOut,uOut,qgOut,kgOut,vNewOut,hOut,qHatOut,kHatOut,qRstdOut,kRstdOut})if(t)
  CHECK_COND(t->GetStorageFormat()==Format::FORMAT_ND&&t->GetViewFormat()==Format::FORMAT_ND,
   ACLNN_ERR_PARAM_INVALID,"GDN2 requires non-private ND tensor descriptors.");
 const char *names[]={"BSND","BNSD","TND","NTD"};int code=-1;
 if(layout)for(int i=0;i<4;++i)if(std::strcmp(layout,names[i])==0)code=i;
 CHECK_COND(code>=0,ACLNN_ERR_PARAM_INVALID,"GDN2 layout must be BSND/BNSD/TND/NTD.");
 const bool packed=code>=2,seqMajor=code==0||code==2;
 const auto &qs=q->GetViewShape(),&vs=v->GetViewShape();
 CHECK_COND(qs.GetDimNum()==(packed?3:4)&&vs.GetDimNum()==qs.GetDimNum(),
  ACLNN_ERR_PARAM_INVALID,"GDN2 qkv rank does not match layout.");
 const int sa=packed?(seqMajor?0:1):(seqMajor?1:2);
 const int ha=packed?(seqMajor?1:0):(seqMajor?2:1);
 const int64_t B=packed?1:qs.GetDim(0),S=qs.GetDim(sa),HK=qs.GetDim(ha),HV=vs.GetDim(ha);
 CHECK_COND(B>0&&S>0&&B<=UINT32_MAX&&S<=UINT32_MAX&&HK>0&&HV>=HK&&HV%HK==0&&HV<=128,
  ACLNN_ERR_PARAM_INVALID,"GDN2 invalid B/S/HK/HV or GVA ratio.");
 const int64_t D=qs.GetDim(qs.GetDimNum()-1);
 const auto dataType=q->GetDataType();
 // Never execute the unmodified KDA scalar-beta frontend.
 CHECK_COND((dataType==DataType::DT_BF16||dataType==DataType::DT_FLOAT16)&&k->GetDataType()==dataType&&
  v->GetDataType()==dataType&&(D==64||D==128)&&
  vs.GetDim(vs.GetDimNum()-1)==D&&chunkSize==64,
  ACLNN_ERR_PARAM_INVALID,"GDN2 current implementation requires BF16/FP16, K=V=64/128, C=64.");
 CHECK_COND(HasShape(k,qs)&&vs.GetDim(sa)==S&&(packed||vs.GetDim(0)==B),
  ACLNN_ERR_PARAM_INVALID,"GDN2 q/k/v logical dimensions mismatch.");
 CHECK_COND(std::isfinite(static_cast<float>(scale))&&std::isfinite(static_cast<float>(epsilon))&&
  static_cast<float>(epsilon)>0&&std::isfinite(lowerBound)&&
  (!useGateInKernel||!safeGate||(lowerBound>=-5&&lowerBound<0)),
  ACLNN_ERR_PARAM_INVALID,"GDN2 invalid scale/epsilon/lower_bound.");
 bool strictCu=true;
 int64_t sequences=B,chunks=(S+63)/64;
 if(cuSeqlens) {
  CHECK_COND(B==1&&cuSeqlens->Size()>=2&&(*cuSeqlens)[0]==0&&
   (*cuSeqlens)[cuSeqlens->Size()-1]==S,ACLNN_ERR_PARAM_INVALID,
   "GDN2 cu_seqlens requires packed B=1, first=0, last=T.");
  sequences=cuSeqlens->Size()-1;chunks=0;
  for(size_t i=0;i+1<cuSeqlens->Size();++i) {
   const int64_t lo=(*cuSeqlens)[i],hi=(*cuSeqlens)[i+1];
   CHECK_COND(lo>=0&&hi>=lo&&hi<=S,ACLNN_ERR_PARAM_INVALID,
    "GDN2 cu_seqlens must be nondecreasing.");
   strictCu &= hi>lo;
   chunks+=(hi-lo+63)/64;
  }
 }
 CHECK_COND(sequences<=UINT32_MAX&&chunks<=UINT32_MAX&&
  static_cast<uint64_t>(B)*chunks<=UINT32_MAX/static_cast<uint64_t>((HV+1)/2),
  ACLNN_ERR_PARAM_INVALID,"GDN2 task count exceeds uint32.");
 if(chunkIndices) {
  CHECK_COND(cuSeqlens&&chunkIndices->Size()==static_cast<uint64_t>(2*chunks),
   ACLNN_ERR_PARAM_INVALID,"GDN2 chunk_indices requires cu and canonical pairs.");
  size_t z=0;
  for(int64_t i=0;i<sequences;++i)for(int64_t j=0;j<((*cuSeqlens)[i+1]-(*cuSeqlens)[i]+63)/64;++j,++z)
   CHECK_COND((*chunkIndices)[2*z]==i&&(*chunkIndices)[2*z+1]==j,
    ACLNN_ERR_PARAM_INVALID,"GDN2 chunk_indices is not canonical.");
 }
 const auto gateShape=cuSeqlens?MakeShape({S,HV,D}):MakeShape({B,S,HV,D});
 for(auto *t:{g,bGate,wGate}) {
  CHECK_COND(HasShape(t,gateShape)&&(t->GetDataType()==DataType::DT_BF16||t->GetDataType()==DataType::DT_FLOAT),
   ACLNN_ERR_PARAM_INVALID,"GDN2 g/b_gate/w_gate must be BF16/FP32 and use BSND without cu, TND with cu.");
 }
 if(useGateInKernel) {
  CHECK_COND(HasShape(aLog,MakeShape({HV}))&&aLog->GetDataType()==DataType::DT_FLOAT&&
   (!dtBias||(HasShape(dtBias,MakeShape({HV*D}))&&dtBias->GetDataType()==DataType::DT_FLOAT)),
   ACLNN_ERR_PARAM_INVALID,"GDN2 raw-g requires FP32 A_log[HV] and optional dt_bias[HV*D].");
 }
 const auto stateShape=MakeShape({sequences,HV,D,D});
 CHECK_COND(!initialState||(HasShape(initialState,stateShape)&&initialState->GetDataType()==DataType::DT_FLOAT),
  ACLNN_ERR_PARAM_INVALID,"GDN2 initial_state must be FP32 [Nseq,HV,K,V] (or V,K).");
 auto matrixShape=[&](int64_t heads,int64_t columns) {
  return packed?MakeShape({heads,S,columns}):MakeShape({B,heads,S,columns});
 };
 auto scalarShape=packed?MakeShape({HK,S}):MakeShape({B,HK,S});
 CHECK_COND(ValidOutput(attnOut,packed?MakeShape({S,HV,D}):MakeShape({B,S,HV,D}),dataType,true)&&
  ValidOutput(finalStateOut,stateShape,DataType::DT_FLOAT)&&
  ValidOutput(gkOut,matrixShape(HV,D),DataType::DT_FLOAT)&&
  ValidOutput(aqkOut,matrixShape(HV,64),dataType,true)&&
  ValidOutput(akkOut,matrixShape(HV,64),dataType),
  ACLNN_ERR_PARAM_INVALID,"GDN2 output shape/dtype/continuity mismatch.");
 for(auto *t:{wOut,uOut,qgOut,kgOut,vNewOut})
  CHECK_COND(ValidOutput(t,matrixShape(HV,D),dataType),ACLNN_ERR_PARAM_INVALID,"GDN2 saved matrix mismatch.");
 auto publicH=packed?MakeShape({chunks,HV,D,D}):MakeShape({B,chunks,HV,D,D});
 CHECK_COND(ValidOutput(hOut,publicH,dataType)&&
  ValidOutput(qHatOut,matrixShape(HK,D),dataType)&&
  ValidOutput(kHatOut,matrixShape(HK,D),dataType)&&
  ValidOutput(qRstdOut,scalarShape,DataType::DT_FLOAT)&&ValidOutput(kRstdOut,scalarShape,DataType::DT_FLOAT),
  ACLNN_ERR_PARAM_INVALID,"GDN2 saved H/norm output mismatch.");
 const bool extraOptions=useQkL2normInKernel||epsilon!=1e-6||!useExp2;
 const bool composeCapable=dataType==DataType::DT_BF16&&D==128&&strictCu;
 CHECK_COND(!extraOptions||composeCapable,ACLNN_ERR_PARAM_INVALID,
  "GDN2 nondefault norm/epsilon/use_exp2 requires BF16 D128 without empty sequences, as KDA.");
 const uint64_t work=static_cast<uint64_t>(B)*chunks*HV;
 const char *socName=aclrtGetSocName();
 constexpr char a3SocPrefix[]="Ascend910_93";
 const bool isA3=socName&&std::strncmp(socName,a3SocPrefix,sizeof(a3SocPrefix)-1)==0;
 const bool isA5=socName&&std::strstr(socName,"Ascend950");
 // A5 dense/full-chunk needs independent launches across the FwdH boundary.
 const bool a5DenseOutputBoundary=isA5&&!cuSeqlens&&S%64==0;
 const bool compose=composeCapable&&(extraOptions||work>=4096||a5DenseOutputBoundary);
 const bool forwardOnly=isA5&&compose&&!qgOut&&!qHatOut&&!kHatOut&&!qRstdOut&&!kRstdOut;
 // The arch22 and arch35 Prepare readers both support fixed-stride input rows.
 bool sequenceMajorPrepare=(isA3||isA5)&&compose&&seqMajor&&packed==(cuSeqlens!=nullptr)&&
  g->GetDataType()==DataType::DT_FLOAT&&bGate->GetDataType()==DataType::DT_FLOAT&&
  wGate->GetDataType()==DataType::DT_FLOAT;
 for(const auto *tensor:{q,k,v,g,bGate,wGate}) {
  sequenceMajorPrepare=sequenceMajorPrepare&&IsContiguous(tensor);
 }
 auto unique=CREATE_EXECUTOR();auto *e=unique.get();
 CHECK_COND(e,ACLNN_ERR_INNER_CREATE_EXECUTOR,"GDN2 executor allocation failed.");
 if(sequenceMajorPrepare) {
  // Packed TND differs from the Prepare BSND view by a batch dimension
  // of one. Contiguous inputs can share storage for this view.
  q=Reshape(q,MakeShape({B,S,HK,D}),e);k=Reshape(k,MakeShape({B,S,HK,D}),e);
  v=Reshape(v,MakeShape({B,S,HV,D}),e);g=Reshape(g,MakeShape({B,S,HV,D}),e);
  bGate=Reshape(bGate,MakeShape({B,S,HV,D}),e);wGate=Reshape(wGate,MakeShape({B,S,HV,D}),e);
 } else {
  q=HeadMajor(q,code,B,HK,S,false,e);k=HeadMajor(k,code,B,HK,S,false,e);
  v=HeadMajor(v,code,B,HV,S,false,e);
  const int gateCode=cuSeqlens?2:0;
  g=HeadMajor(g,gateCode,B,HV,S,true,e);bGate=HeadMajor(bGate,gateCode,B,HV,S,true,e);
  wGate=HeadMajor(wGate,gateCode,B,HV,S,true,e);
 }
 if(!useGateInKernel){aLog=nullptr;dtBias=nullptr;}
 for(auto **t:{&initialState,&aLog,&dtBias})if(*t){*t=l0op::Contiguous(*t,e);CHECK_COND(*t,ACLNN_ERR_INNER_NULLPTR,"GDN2 optional input continuous conversion failed.");Normalize(*t);}
 CHECK_COND(q&&k&&v&&g&&bGate&&wGate,ACLNN_ERR_INNER_NULLPTR,"GDN2 input layout conversion failed.");
 using namespace optiling;
 const aclTensor *native[PREPARE_OUTPUT_COUNT]={};
 const aclTensor *publicOut[]={gkOut,aqkOut,akkOut,wOut,uOut,qgOut,kgOut,nullptr,qHatOut,kHatOut,qRstdOut,kRstdOut};
 for(size_t i=0;i<PREPARE_OUTPUT_COUNT;++i) {
  const auto dtype=i==PREPARE_OUTPUT_GK||i>=PREPARE_OUTPUT_Q_RSTD?DataType::DT_FLOAT:dataType;
  if(forwardOnly&&(i==PREPARE_OUTPUT_QG||i>=PREPARE_OUTPUT_Q_HAT)) {
   // The private kernel keeps all argument slots. Its Forward mode skips
   // binding and writing these five buffers.
   native[i]=Allocate(e,MakeShape({0}),dtype);
   CHECK_COND(native[i],ACLNN_ERR_INNER_NULLPTR,"GDN2 empty Prepare output descriptor failed.");
   continue;
  }
  const auto shape=i<8?MakeShape({B,HV,S,i==1||i==2?64:D}):i<10?MakeShape({B,HK,S,D}):MakeShape({B,HK,S});
  native[i]=Matrix(publicOut[i],shape,dtype,e);
  CHECK_COND(native[i],ACLNN_ERR_INNER_NULLPTR,"GDN2 Prepare output allocation failed.");
 }
 const auto *h=Matrix(hOut,MakeShape({B,chunks,HV,D,D}),dataType,e);
 const auto *vNew=Matrix(vNewOut,MakeShape({B,HV,S,D}),dataType,e);
 CHECK_COND(h&&vNew,ACLNN_ERR_INNER_NULLPTR,"GDN2 state output allocation failed.");
 if(!compose) {
  auto transposeLast=[&](const aclTensor *t)->const aclTensor * {
   std::vector<int64_t> axes(t->GetViewShape().GetDimNum());
   for(size_t i=0;i<axes.size();++i)axes[i]=i;
   std::swap(axes[axes.size()-1],axes[axes.size()-2]);
   auto *perm=e->AllocIntArray(axes.data(),axes.size());if(!perm)return nullptr;
   const auto *r=l0op::Transpose(t,perm,e);if(!r)return nullptr;
   r=l0op::Contiguous(r,e);Normalize(r);return r;
  };
  if(stateVFirst&&initialState) {
   initialState=transposeLast(initialState);
   CHECK_COND(initialState,ACLNN_ERR_INNER_NULLPTR,"GDN2 initial_state transpose failed.");
  }
  const auto *internalH=stateVFirst?Allocate(e,MakeShape({B,chunks,HV,D,D}),dataType):h;
  const auto *internalState=stateVFirst||!finalStateOut?Allocate(e,stateShape,DataType::DT_FLOAT):finalStateOut;
  CHECK_COND(internalH&&internalState,ACLNN_ERR_INNER_NULLPTR,"GDN2 fused state allocation failed.");
  const auto result=l0op::ChunkGdn2Fwd(q,k,v,g,bGate,wGate,aLog,dtBias,cuSeqlens,chunkIndices,
   initialState,"BNSD",scale,64,epsilon,useQkL2normInKernel,useGateInKernel,safeGate,lowerBound,useExp2,
   native[0],native[1],native[2],native[3],native[4],native[5],native[6],native[7],native[8],native[9],native[10],native[11],
   attnOut,internalState,vNew,internalH,11,e);
  CHECK_COND(result[0],ACLNN_ERR_INNER_NULLPTR,"GDN2 fused submission failed.");
  if(stateVFirst) {
   if(finalStateOut) {const auto *r=transposeLast(internalState);CHECK_COND(r&&l0op::ViewCopy(r,finalStateOut,e),ACLNN_ERR_INNER_NULLPTR,"GDN2 final_state transpose failed.");}
   if(hOut) {const auto *r=transposeLast(internalH);CHECK_COND(r&&l0op::ViewCopy(r,h,e),ACLNN_ERR_INNER_NULLPTR,"GDN2 H transpose failed.");}
  }
  *workspaceSize=e->GetWorkspaceSize();unique.ReleaseTo(executor);return ACLNN_SUCCESS;
 }
 const auto prep=l0op::ChunkGdn2FwdPrepare(q,k,v,g,bGate,wGate,aLog,dtBias,cuSeqlens,chunkIndices,
  sequenceMajorPrepare?"BSND":"BNSD",scale,64,epsilon,useQkL2normInKernel,useGateInKernel,safeGate,lowerBound,useExp2,
  native[0],native[1],native[2],native[3],native[4],native[5],native[6],native[7],native[8],native[9],native[10],native[11],7,e,forwardOnly);
 for(auto *t:prep)CHECK_COND(t,ACLNN_ERR_INNER_NULLPTR,"GDN2 Prepare submission failed.");
 Normalize(finalStateOut);Normalize(attnOut);
 const auto state=l0op::ChunkFwdH(native[6],native[3],native[4],nullptr,native[0],initialState,
  cuSeqlens,chunkIndices,finalStateOut!=nullptr,64,true,useExp2,stateVFirst,h,vNew,finalStateOut,e);
 CHECK_COND(state[0]&&state[1]&&(!finalStateOut||state[2]),ACLNN_ERR_INNER_NULLPTR,"GDN2 ChunkFwdH submission failed.");
 const auto *qgScaled=packed?Reshape(native[7],MakeShape({HV,S,D}),e):native[7];
 const auto *aqk=packed?Reshape(native[1],MakeShape({HV,S,64}),e):native[1];
 CHECK_COND(qgScaled&&aqk&&l0op::ChunkKdaFwdFinalize(qgScaled,aqk,vNew,h,cuSeqlens,chunkIndices,
  packed?"TND":"BSND",stateVFirst,attnOut,e),ACLNN_ERR_INNER_NULLPTR,"GDN2 Finalize submission failed.");
 *workspaceSize=e->GetWorkspaceSize();unique.ReleaseTo(executor);return ACLNN_SUCCESS;
}
extern "C" aclnnStatus aclnnChunkGdn2Fwd(void *workspace,uint64_t workspaceSize,
 aclOpExecutor *executor,aclrtStream stream) {
 L2_DFX_PHASE_2(aclnnChunkGdn2Fwd);
 return CommonOpExecutorRun(workspace,workspaceSize,executor,stream);
}
