/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "chunk_gdn2_fwd_tiling.h"
#include "../op_kernel/chunk_gdn2_fwd_tiling_key.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <cmath>
#include <cstring>
#include <limits>
namespace optiling {
namespace {
bool Eq(const gert::Shape &a, const gert::Shape &b) {
 if(a.GetDimNum()!=b.GetDimNum()) return false;
 for(size_t i=0;i<a.GetDimNum();++i) if(a.GetDim(i)!=b.GetDim(i)) return false;
 return true;
}
}
ge::graphStatus Tiling4ChunkGdn2Fwd(gert::TilingContext *c) {
 const auto *attrs=c->GetAttrs();
 if(!attrs || !attrs->GetStr(PREPARE_ATTR_LAYOUT) ||
    std::strcmp(attrs->GetStr(PREPARE_ATTR_LAYOUT),"BNSD")!=0) return ge::GRAPH_FAILED;
 const auto *qs=c->GetInputShape(0), *ks=c->GetInputShape(1), *vs=c->GetInputShape(2);
 if(!qs||!ks||!vs) return ge::GRAPH_FAILED;
 const auto &q=qs->GetStorageShape(), &k=ks->GetStorageShape(), &v=vs->GetStorageShape();
 if(q.GetDimNum()!=4 || v.GetDimNum()!=4 || !Eq(q,k)) return ge::GRAPH_FAILED;
 const int64_t b=q.GetDim(0), hk=q.GetDim(1), s=q.GetDim(2), hv=v.GetDim(1), dim=q.GetDim(3);
 if(b<=0 || s<=0 || hk<=0 || hv<hk || hv%hk || (dim!=64&&dim!=128) ||
    v.GetDim(0)!=b || v.GetDim(2)!=s || v.GetDim(3)!=dim ||
    static_cast<uint64_t>(b)>UINT32_MAX || static_cast<uint64_t>(s)>UINT32_MAX ||
    static_cast<uint64_t>(hv)>UINT32_MAX) return ge::GRAPH_FAILED;
 const auto *qDesc=c->GetInputDesc(0);
 if(!qDesc || (qDesc->GetDataType()!=ge::DT_BF16 && qDesc->GetDataType()!=ge::DT_FLOAT16)) return ge::GRAPH_FAILED;
 const auto dataType=qDesc->GetDataType();
 for(size_t i=0;i<6;++i) {
  auto *desc=c->GetInputDesc(i); auto *shape=c->GetInputShape(i);
  if(!desc || !shape || desc->GetDataType()!=(i<3?dataType:ge::DT_FLOAT) ||
      (i>=3 && !Eq(shape->GetStorageShape(),v))) return ge::GRAPH_FAILED;
 }
 auto chunk=attrs->GetAttrPointer<int64_t>(PREPARE_ATTR_CHUNK_SIZE);
 auto stop=attrs->GetAttrPointer<int64_t>(PREPARE_ATTR_STOP_STAGE);
 auto mode=attrs->GetAttrPointer<int64_t>(PREPARE_ATTR_OUTPUT_MODE);
 auto eps=attrs->GetAttrPointer<float>(PREPARE_ATTR_EPSILON);
 auto scale=attrs->GetAttrPointer<float>(PREPARE_ATTR_SCALE);
 auto lower=attrs->GetAttrPointer<float>(PREPARE_ATTR_LOWER_BOUND);
 auto norm=attrs->GetAttrPointer<bool>(PREPARE_ATTR_USE_QK_L2NORM);
 auto gate=attrs->GetAttrPointer<bool>(PREPARE_ATTR_USE_GATE);
 auto safe=attrs->GetAttrPointer<bool>(PREPARE_ATTR_SAFE_GATE);
 auto exp=attrs->GetAttrPointer<bool>(PREPARE_ATTR_USE_EXP2);
 // Development stops cover implemented GDN2 stages; C4/C5 are tested as a pair.
 if(!chunk||*chunk!=64 || !stop||(*stop<9||*stop>11) || !mode||*mode!=2 ||
    !eps||!std::isfinite(*eps)||*eps<=0 || !scale||!std::isfinite(*scale) ||
    !lower||!std::isfinite(*lower)||!norm||!gate||!safe||!exp ||
    (*gate&&*safe&&(*lower < -5 || *lower >= 0))) return ge::GRAPH_FAILED;
 uint64_t seq=b, chunks=(s+63)/64; bool varlen=false;
 const auto *cu=c->GetOptionalInputTensor(PREPARE_INPUT_CU_SEQLENS);
 if(cu && cu->GetStorageShape().GetShapeSize()>0) {
  const int64_t n=cu->GetStorageShape().GetShapeSize();
  const auto *data=cu->GetData<int64_t>();
  if(b!=1 || n<2 || !data || data[0]!=0 || data[n-1]!=s) return ge::GRAPH_FAILED;
  varlen=true; seq=n-1; chunks=0;
  for(int64_t i=0;i<n-1;++i) {
   if(data[i+1]<data[i] || data[i]<0) return ge::GRAPH_FAILED;
   chunks+=(data[i+1]-data[i]+63)/64;
  }
 }
 const auto *ci=c->GetOptionalInputTensor(PREPARE_INPUT_CHUNK_INDICES);
 if(ci && ci->GetStorageShape().GetShapeSize()>0) {
  const auto &shape=ci->GetStorageShape(); const auto *data=ci->GetData<int64_t>();
  const auto *bounds=cu?cu->GetData<int64_t>():nullptr;
  const bool flat=shape.GetDimNum()==1 && shape.GetDim(0)==static_cast<int64_t>(2*chunks);
  const bool pairs=shape.GetDimNum()==2 && shape.GetDim(0)==static_cast<int64_t>(chunks) && shape.GetDim(1)==2;
  if(!varlen || (!flat&&!pairs) || !data||!bounds) return ge::GRAPH_FAILED;
  uint64_t j=0;
  for(uint64_t i=0;i<seq;++i) for(int64_t z=0;z<(bounds[i+1]-bounds[i]+63)/64;++z,++j)
   if(data[2*j]!=static_cast<int64_t>(i)||data[2*j+1]!=z) return ge::GRAPH_FAILED;
 }
 if(seq>UINT32_MAX || chunks>UINT32_MAX) return ge::GRAPH_FAILED;
 bool hasDt=false;
 if(*gate) {
  auto *ad=c->GetOptionalInputDesc(PREPARE_INPUT_A_LOG);
  auto *as=c->GetOptionalInputShape(PREPARE_INPUT_A_LOG);
  if(!ad||!as||ad->GetDataType()!=ge::DT_FLOAT || as->GetStorageShape().GetDimNum()!=1 ||
      as->GetStorageShape().GetDim(0)!=hv) return ge::GRAPH_FAILED;
  auto *ds=c->GetOptionalInputShape(PREPARE_INPUT_DT_BIAS);
  if(ds && ds->GetStorageShape().GetShapeSize()>0) {
   const auto &d=ds->GetStorageShape(); auto *dd=c->GetOptionalInputDesc(PREPARE_INPUT_DT_BIAS);
   if(!dd||dd->GetDataType()!=ge::DT_FLOAT || d.GetDimNum()!=1||d.GetDim(0)!=hv*dim)
    return ge::GRAPH_FAILED;
   hasDt=true;
  }
 }
 platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
 const uint64_t work=(varlen?chunks:static_cast<uint64_t>(b)*chunks)*((hv+1)/2);
 const uint32_t cores=static_cast<uint32_t>(std::min<uint64_t>(platform.GetCoreNumAic(),work));
 if(work>UINT32_MAX || cores==0) return ge::GRAPH_FAILED;
 const bool a5=platform.GetCurNpuArch()==NpuArch::DAV_3510;
 // All platforms use the FP32 score/inverse/RHS GM relay contract.
 uint64_t cursor=static_cast<uint64_t>(cores)*2*0x45400;
 auto alloc=[&](uint64_t bytes){cursor=(cursor+511)/512*512;auto offset=cursor;cursor+=bytes;return offset;};
 const auto fwdBase=alloc(0);cursor=0;
 const uint64_t tileBytes=static_cast<uint64_t>(cores)*2*64*dim*sizeof(float);
 const auto vWork=alloc(tileBytes),vUpdate=alloc(tileBytes),kDecay=alloc(tileBytes);
 const auto hWork=alloc(static_cast<uint64_t>(cores)*2*dim*dim*sizeof(float));
 const auto numSeq=alloc(((varlen?seq:1)+1)*sizeof(int64_t));
 const auto numChunks=alloc(((varlen?seq:1)+1)*sizeof(int64_t));
 cursor=fwdBase+(cursor+511)/512*512;
 const auto outputScratch=alloc(2*static_cast<uint64_t>(b)*hv*s*dim*sizeof(float));
 const auto userBytes=(cursor+511)/512*512;
 // FwdH uses uint32 workspace offsets internally.
 if(userBytes>UINT32_MAX) return ge::GRAPH_FAILED;
 const uint64_t ws=platform.GetLibApiWorkSpaceSize()+userBytes;
 ChunkGdn2FwdTilingData t;
 t.set_batch(b);t.set_seqNum(seq);t.set_seqLen(s);t.set_qkHeadNum(hk);t.set_valueHeadNum(hv);t.set_headDim(dim);
 t.set_totalChunks(chunks);t.set_usedCoreNum(cores);t.set_headsPerPartition(2);
 const auto *initial=c->GetOptionalInputShape(10);
 t.set_hasInitialState(initial&&initial->GetStorageShape().GetShapeSize()>0);
 t.set_fwdHBase(fwdBase);t.set_vWork(vWork);t.set_vUpdate(vUpdate);t.set_kDecay(kDecay);t.set_hWork(hWork);
 t.set_numSeq(numSeq);t.set_numChunks(numChunks);t.set_outputScratch(outputScratch);t.set_userBytes(userBytes);
 t.set_stopStage(*stop);t.set_epsilon(*eps);t.set_lowerBound(*lower);t.set_scale(*scale);
 t.set_isVarLen(varlen);t.set_inputSequenceMajor(false);t.set_hasDtBias(hasDt);
 using namespace Gdn2Prepare;
 c->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(*norm),static_cast<uint64_t>(*gate?(*safe?2:1):0),static_cast<uint64_t>(*exp),static_cast<uint64_t>(dataType==ge::DT_FLOAT16)));
 c->SetBlockDim(cores);
 if(c->SetScheduleMode(1)!=ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
 c->GetWorkspaceSizes(1)[0]=ws;
 t.SaveToBuffer(c->GetRawTilingData()->GetData(),c->GetRawTilingData()->GetCapacity());
 c->GetRawTilingData()->SetDataSize(t.GetDataSize());
 return ge::GRAPH_SUCCESS;
}
static ge::graphStatus ParseGdn2Fused(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(ChunkGdn2Fwd).Tiling(Tiling4ChunkGdn2Fwd)
 .TilingParse<ChunkGdn2FwdCompileInfo>(ParseGdn2Fused);
}
