/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "chunk_gdn2_fwd_prepare_tiling.h"
#include "../op_kernel/standalone/chunk_gdn2_fwd_prepare_tiling_key.h"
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
ge::graphStatus Tiling4ChunkGdn2FwdPrepare(gert::TilingContext *c) {
 const auto *attrs=c->GetAttrs();
 const char *layout=attrs?attrs->GetStr(PREPARE_ATTR_LAYOUT):nullptr;
 if(!layout) return ge::GRAPH_FAILED;
 const bool sequenceMajor=std::strcmp(layout,"BSND")==0;
 if(!sequenceMajor&&std::strcmp(layout,"BNSD")!=0) return ge::GRAPH_FAILED;
 const auto *qs=c->GetInputShape(0), *ks=c->GetInputShape(1), *vs=c->GetInputShape(2);
 if(!qs||!ks||!vs) return ge::GRAPH_FAILED;
 const auto &q=qs->GetStorageShape(), &k=ks->GetStorageShape(), &v=vs->GetStorageShape();
 if(q.GetDimNum()!=4 || v.GetDimNum()!=4 || !Eq(q,k)) return ge::GRAPH_FAILED;
 const size_t headAxis=sequenceMajor?2:1, tokenAxis=sequenceMajor?1:2;
 const int64_t b=q.GetDim(0), hk=q.GetDim(headAxis), s=q.GetDim(tokenAxis),
  hv=v.GetDim(headAxis), dim=q.GetDim(3);
 if(b<=0 || s<=0 || hk<=0 || hv<hk || hv%hk || (dim!=64&&dim!=128) ||
    v.GetDim(0)!=b || v.GetDim(tokenAxis)!=s || v.GetDim(3)!=dim ||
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
 const auto *useBounded=attrs->GetAttrPointer<bool>(PREPARE_ATTR_USE_BOUNDED_GATE);
 const bool bounded=(safe&&*safe)||(useBounded&&*useBounded);
 auto exp=attrs->GetAttrPointer<bool>(PREPARE_ATTR_USE_EXP2);
 // Development stops cover implemented GDN2 stages; C4/C5 are tested as a pair.
 const bool forwardOnly=mode&&*mode==CHUNK_GDN2_FWD_PREPARE_OUTPUT_FORWARD;
 if(!chunk||*chunk!=64 || !stop||(*stop<0||*stop>8||*stop==4) ||
    !mode||(*mode!=CHUNK_GDN2_FWD_PREPARE_OUTPUT_SAVE&&(!forwardOnly||*stop!=7)) ||
    !eps||!std::isfinite(*eps)||*eps<=0 || !scale||!std::isfinite(*scale) ||
    !lower||!std::isfinite(*lower)||!norm||!gate||!safe||!exp ||
    (*gate&&*safe&&(*lower < -5 || *lower >= 0))) return ge::GRAPH_FAILED;
 uint64_t seq=b, chunks=(s+63)/64; bool varlen=false;
 bool fullChunks=s%Gdn2Prepare::Shape::kChunkRows==0;
 const auto *cu=c->GetOptionalInputTensor(PREPARE_INPUT_CU_SEQLENS);
 if(cu && cu->GetStorageShape().GetShapeSize()>0) {
  const int64_t n=cu->GetStorageShape().GetShapeSize();
  const auto *data=cu->GetData<int64_t>();
  if(b!=1 || n<2 || !data || data[0]!=0 || data[n-1]!=s) return ge::GRAPH_FAILED;
  varlen=true; seq=n-1; chunks=0;
  for(int64_t i=0;i<n-1;++i) {
   if(data[i+1]<data[i] || data[i]<0) return ge::GRAPH_FAILED;
   const uint64_t length=static_cast<uint64_t>(data[i+1]-data[i]);
   chunks+=(length+Gdn2Prepare::Shape::kChunkRows-1)/Gdn2Prepare::Shape::kChunkRows;
   fullChunks=fullChunks&&length%Gdn2Prepare::Shape::kChunkRows==0;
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
  const bool hasALog=as&&as->GetStorageShape().GetShapeSize()>0;
  if((!hasALog&&!bounded)||(hasALog&&(!ad||ad->GetDataType()!=ge::DT_FLOAT ||
      as->GetStorageShape().GetDimNum()!=1||as->GetStorageShape().GetDim(0)!=hv))) return ge::GRAPH_FAILED;
  auto *ds=c->GetOptionalInputShape(PREPARE_INPUT_DT_BIAS);
  if(ds && ds->GetStorageShape().GetShapeSize()>0) {
   const auto &d=ds->GetStorageShape(); auto *dd=c->GetOptionalInputDesc(PREPARE_INPUT_DT_BIAS);
   if(!dd||dd->GetDataType()!=ge::DT_FLOAT || d.GetDimNum()!=1||d.GetDim(0)!=hv*dim)
    return ge::GRAPH_FAILED;
   hasDt=true;
  }
 }
 platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
 const bool a5=platform.GetCurNpuArch()==NpuArch::DAV_3510;
 const uint64_t chunkWork=varlen?chunks:static_cast<uint64_t>(b)*chunks;
 constexpr uint32_t cg4=Gdn2Prepare::Shape::kA5FourHeadGroup;
 // A full dense pair can use the existing packed inverse / BF16 WY body.
 // Allocate the full physical stride for PrepareSlotBase. HeadRange caps the
 // logical work at hv; no extra head reads or phantom SlotFree handshakes.
 const bool completePair=!varlen&&fullChunks&&hv==Gdn2Prepare::Shape::kHeadsPerGroup;
 const bool fourHeads=a5&&forwardOnly&&dataType==ge::DT_BF16&&
  dim==Gdn2Prepare::Shape::kHeadDim&&((hv>=cg4&&hv%cg4==0)||completePair)&&hv==hk&&
  *gate&&*safe&&*lower>=-5.0F&&*lower<0.0F&&!*norm&&*exp;
 // The two AIV slots share resetRisk_. Under this exact safe-gate specialization
 // V0 cannot mark either slot as a reset risk; all other modes retain CG2.
 const uint32_t groupWidth=fourHeads?cg4:Gdn2Prepare::Shape::kHeadsPerGroup;
 const uint64_t work=chunkWork*((hv+groupWidth-1)/groupWidth);
 const uint32_t cores=static_cast<uint32_t>(std::min<uint64_t>(platform.GetCoreNumAic(),work));
 if(work>UINT32_MAX || cores==0) return ge::GRAPH_FAILED;
 // All platforms use the FP32 score/inverse/RHS GM relay contract.
 const uint64_t traceBytes=*stop!=7?work*(512+(*stop>=1?2*0x24000:0)+(*stop>=2?2*0x5000:0)+(*stop>=3?2*0x7000:0)+(*stop>=5?2*0x1000:0)+(*stop>=6?2*0x10000:0)):0;
 const uint64_t ws=platform.GetLibApiWorkSpaceSize()+
  static_cast<uint64_t>(cores)*groupWidth*Gdn2Prepare::Workspace::kArch22SlotStride+traceBytes;
 ChunkGdn2FwdPrepareTilingData t;
 t.set_batch(b);t.set_seqNum(seq);t.set_seqLen(s);t.set_qkHeadNum(hk);t.set_valueHeadNum(hv);t.set_headDim(dim);
 t.set_totalChunks(chunks);t.set_usedCoreNum(cores);t.set_headsPerPartition(groupWidth);
 t.set_stopStage(*stop);t.set_epsilon(*eps);t.set_lowerBound(*lower);t.set_scale(*scale);
 t.set_isVarLen(varlen);t.set_inputSequenceMajor(sequenceMajor);t.set_hasDtBias(hasDt);
 t.set_forwardOnly(forwardOnly);
 using namespace Gdn2Prepare;
 c->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(*norm),static_cast<uint64_t>(*gate?(bounded?2:1):0),static_cast<uint64_t>(*exp),static_cast<uint64_t>(dataType==ge::DT_FLOAT16)));
 c->SetBlockDim(cores);
 if(c->SetScheduleMode(1)!=ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
 c->GetWorkspaceSizes(1)[0]=ws;
 t.SaveToBuffer(c->GetRawTilingData()->GetData(),c->GetRawTilingData()->GetCapacity());
 c->GetRawTilingData()->SetDataSize(t.GetDataSize());
 return ge::GRAPH_SUCCESS;
}
ge::graphStatus Parse(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(ChunkGdn2FwdPrepare).Tiling(Tiling4ChunkGdn2FwdPrepare)
 .TilingParse<ChunkGdn2FwdPrepareCompileInfo>(Parse);
}
