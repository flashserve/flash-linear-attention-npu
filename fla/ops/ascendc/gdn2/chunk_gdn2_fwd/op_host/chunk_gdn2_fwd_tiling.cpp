/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "chunk_gdn2_fwd_tiling.h"
#include "chunk_gdn2_fwd_balance.h"
#include "../op_kernel/chunk_gdn2_fwd_tiling_key.h"
#include "../op_kernel/chunk_gdn2_fwd_generic_plan.h"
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
 const char *layout=attrs?attrs->GetStr(PREPARE_ATTR_LAYOUT):nullptr;
 if(!layout) return ge::GRAPH_FAILED;
 const bool sequenceMajor=std::strcmp(layout,"BSND")==0;
 if(!sequenceMajor&&std::strcmp(layout,"BNSD")!=0) return ge::GRAPH_FAILED;
 const size_t ha=sequenceMajor?2:1,sa=sequenceMajor?1:2;
 const auto *qs=c->GetInputShape(0), *ks=c->GetInputShape(1), *vs=c->GetInputShape(2);
 if(!qs||!ks||!vs) return ge::GRAPH_FAILED;
 const auto &q=qs->GetStorageShape(), &k=ks->GetStorageShape(), &v=vs->GetStorageShape();
 if(q.GetDimNum()!=4 || v.GetDimNum()!=4 || !Eq(q,k)) return ge::GRAPH_FAILED;
 const int64_t b=q.GetDim(0), hk=q.GetDim(ha), s=q.GetDim(sa), hv=v.GetDim(ha);
 const int64_t dim=q.GetDim(3), vd=v.GetDim(3);
 const auto *stop=attrs->GetAttrPointer<int64_t>(PREPARE_ATTR_STOP_STAGE);
 const bool generic=stop&&*stop==Gdn2Forward::kGenericStage;
 if(b<=0 || s<0 || hk<=0 || hv<hk || hv%hk ||
    (generic?(!Gdn2Forward::ValidWidth(dim)||!Gdn2Forward::ValidWidth(vd)):
             (s==0||dim!=128||vd!=dim)) ||
    v.GetDim(0)!=b || v.GetDim(sa)!=s ||
    static_cast<uint64_t>(b)>UINT32_MAX || static_cast<uint64_t>(s)>UINT32_MAX ||
    static_cast<uint64_t>(hv)>UINT32_MAX) return ge::GRAPH_FAILED;
 const auto *qDesc=c->GetInputDesc(0);
 if(!qDesc || (qDesc->GetDataType()!=ge::DT_BF16 && qDesc->GetDataType()!=ge::DT_FLOAT16 &&
     (!generic||qDesc->GetDataType()!=ge::DT_FLOAT))) return ge::GRAPH_FAILED;
 const auto dataType=qDesc->GetDataType();
 for(size_t i=0;i<6;++i) {
  auto *desc=c->GetInputDesc(i); auto *shape=c->GetInputShape(i);
  if(!desc || !shape || desc->GetDataType()!=(i<3?dataType:ge::DT_FLOAT))
   return ge::GRAPH_FAILED;
  if(i>=3) {
   const auto &g=shape->GetStorageShape();
   if(g.GetDimNum()!=4||g.GetDim(0)!=b||g.GetDim(ha)!=hv||g.GetDim(sa)!=s||
      g.GetDim(3)!=(i==5?vd:dim)) return ge::GRAPH_FAILED;
  }
 }
 auto chunk=attrs->GetAttrPointer<int64_t>(PREPARE_ATTR_CHUNK_SIZE);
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
 if(!chunk||*chunk!=64 || !stop||(*stop<9||*stop>Gdn2Forward::kGenericStage) || !mode||(*mode!=2&&(generic||*mode!=4)) ||
    !eps||!std::isfinite(*eps)||*eps<=0 || !scale||!std::isfinite(*scale) ||
    !lower||!std::isfinite(*lower)||!norm||!gate||!safe||!exp ||
    (*gate&&*safe&&(*lower < -5 || *lower >= 0))) return ge::GRAPH_FAILED;
 uint64_t seq=b, chunks=(s+63)/64; bool varlen=false;
 const auto *cu=c->GetOptionalInputTensor(PREPARE_INPUT_CU_SEQLENS);
 if(cu && cu->GetStorageShape().GetShapeSize()>0) {
  const int64_t n=cu->GetStorageShape().GetShapeSize();
  const auto *data=cu->GetData<int64_t>();
  if(b!=1 || n<2 || !data || data[0]!=0 || (generic?data[n-1]>s:data[n-1]!=s)) return ge::GRAPH_FAILED;
  varlen=true; seq=n-1; chunks=0;
  for(int64_t i=0;i<n-1;++i) {
   if((generic?data[i+1]<data[i]:data[i+1]<=data[i]) || data[i]<0) return ge::GRAPH_FAILED;
   chunks+=(data[i+1]-data[i]+63)/64;
  }
 }
 const auto *ci=c->GetOptionalInputTensor(PREPARE_INPUT_CHUNK_INDICES);
 if(generic&&varlen) {
  const auto *bounds=cu->GetData<int64_t>();
  const auto *data=ci?ci->GetData<int64_t>():nullptr;
  if(!data||ci->GetStorageShape().GetShapeSize()!=seq+1||data[0]!=0) return ge::GRAPH_FAILED;
  for(uint64_t i=0;i<seq;++i)
   if(data[i+1]!=data[i]+(bounds[i+1]-bounds[i]+63)/64) return ge::GRAPH_FAILED;
 } else if(ci && ci->GetStorageShape().GetShapeSize()>0) {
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
 if(s==0&&!varlen) return ge::GRAPH_FAILED;
 bool hasDt=false, hasALog=false;
 if(*gate) {
  auto *ad=c->GetOptionalInputDesc(PREPARE_INPUT_A_LOG);
  auto *as=c->GetOptionalInputShape(PREPARE_INPUT_A_LOG);
  hasALog=as&&as->GetStorageShape().GetShapeSize()>0;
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
 if(generic) {
  const uint64_t work=seq*hv;
  const uint32_t cores=static_cast<uint32_t>(std::min<uint64_t>(platform.GetCoreNumAiv(),work));
  if(cores==0) return ge::GRAPH_FAILED;
  const uint64_t userBytes=cores*Gdn2Forward::GenericWorkFloats(dim,vd)*sizeof(float);
  uint32_t outputMask=0;
  for(uint32_t i=0;i<16;++i) {
   const auto *shape=c->GetOutputShape(i);
   if(shape&&shape->GetStorageShape().GetShapeSize()>0) outputMask|=1U<<i;
  }
  ChunkGdn2FwdTilingData t{};
  t.set_batch(b);t.set_seqNum(seq);t.set_seqLen(s);
  t.set_qkHeadNum(hk);t.set_valueHeadNum(hv);t.set_headDim(dim);t.set_valueDim(vd);
  t.set_totalChunks(chunks);t.set_usedCoreNum(cores);t.set_outputMask(outputMask);
  t.set_hasDtBias(hasDt);t.set_hasALog(hasALog);t.set_isVarLen(varlen);
  const auto *initial=c->GetOptionalInputShape(10);
  t.set_hasInitialState(initial&&initial->GetStorageShape().GetShapeSize()>0);
  t.set_epsilon(*eps);t.set_scale(*scale);t.set_lowerBound(*lower);
  t.set_inputSequenceMajor(sequenceMajor);
  t.set_gateMode(*gate?(bounded?2:1):0);t.set_normalizeQk(*norm);t.set_useExp2(*exp);
  using namespace Gdn2Prepare;
  c->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(dataType==ge::DT_FLOAT),3ULL,0ULL,
                                     static_cast<uint64_t>(dataType==ge::DT_FLOAT16)));
  c->SetBlockDim(cores);
  c->GetWorkspaceSizes(1)[0]=platform.GetLibApiWorkSpaceSize()+userBytes;
  t.SaveToBuffer(c->GetRawTilingData()->GetData(),c->GetRawTilingData()->GetCapacity());
  c->GetRawTilingData()->SetDataSize(t.GetDataSize());
  return ge::GRAPH_SUCCESS;
 }
#if defined(GDN2_ENABLE_A3_MIXED)
 const bool a5=platform.GetCurNpuArch()==NpuArch::DAV_3510;
 const bool a3=platform.GetCurNpuArch()==NpuArch::DAV_2201;
 if(dataType!=ge::DT_BF16||(!a5&&!a3)||
    (a3&&(hv!=hk||!*gate||!*safe||*norm||!*exp||!hasALog||!hasDt))||
#else
 if(dataType!=ge::DT_BF16||platform.GetCurNpuArch()!=NpuArch::DAV_3510||
#endif
    seq*static_cast<uint64_t>(hv)>UINT32_MAX) return ge::GRAPH_FAILED;
 const auto present=[&](size_t i) {
  const auto *out=c->GetOutputShape(i);
  return out&&out->GetStorageShape().GetShapeSize()>0;
 };
 const bool forwardOnly=!present(5)&&!present(8)&&!present(9)&&!present(10)&&!present(11);
 const bool completePair=!varlen&&s%64==0&&hv==2;
#if defined(GDN2_ENABLE_A3_MIXED)
 const bool fourHeads=a5&&forwardOnly&&((hv>=4&&hv%4==0)||completePair)&&hv==hk&&
#else
 const bool fourHeads=forwardOnly&&((hv>=4&&hv%4==0)||completePair)&&hv==hk&&
#endif
  *gate&&*safe&&*lower>=-5.0F&&*lower<0.0F&&!*norm&&*exp;
 const uint32_t groupWidth=fourHeads?Gdn2Prepare::Shape::kA5FourHeadGroup:2;
 const uint64_t chunkWork=varlen?chunks:static_cast<uint64_t>(b)*chunks;
 const uint64_t work=chunkWork*((hv+groupWidth-1)/groupWidth);
 // All three phases use the same block count. A block without work in
 // one phase must still reach both grid barriers.
 const uint32_t cores=static_cast<uint32_t>(std::min<uint64_t>(
   platform.GetCoreNumAic(),std::max<uint64_t>(work,seq*hv)));
 if(work>UINT32_MAX || cores==0) return ge::GRAPH_FAILED;
 // The first grid barrier ends the lifetime of all Prepare private slots.
 // FwdH uses four BF16 right-hand slots and four FP32 state slots per core.
 // The direct Finalize writes O from L0C and needs no FP32 output scratch.
 const uint64_t prepareBytes=static_cast<uint64_t>(cores)*groupWidth*
                              Gdn2Prepare::Workspace::kArch22SlotStride;
 const uint64_t stateSlots=static_cast<uint64_t>(cores)*4;
#if defined(GDN2_ENABLE_A3_MIXED)
 // Reuse the same allocation across the grid barrier. FwdH arch22
 // uses four non-overlapping P, right, K-decay and D regions per core,
 // unlike arch35 which only needs the middle two. No output-sized scratch.
 const uint64_t vUpdate=a3?stateSlots*64*128*sizeof(float):0;
 const uint64_t kDecay=vUpdate+stateSlots*64*128*sizeof(uint16_t);
 const uint64_t tileBytes=stateSlots*128*128*sizeof(float);
 const uint64_t hWork=a3?kDecay+tileBytes:0;
 // The second Prepare bank is used only on repeated, bounded safe-gate
 // work. The first grid barrier makes the entire allocation free to FwdH.
 const bool dualBank=a3&&forwardOnly&&work>cores&&*stop==11&&*lower>=-5.0F&&*lower<0.0F;
 const uint64_t allPrepareBytes=prepareBytes*(dualBank?2U:1U);
 const uint64_t userBytes=std::max<uint64_t>(allPrepareBytes,(a3?hWork:kDecay)+tileBytes);
#else
 const uint64_t kDecay=stateSlots*64*128*sizeof(uint16_t);
 const uint64_t userBytes=std::max<uint64_t>(prepareBytes,kDecay+stateSlots*128*128*sizeof(float));
#endif
 const uint64_t ws=platform.GetLibApiWorkSpaceSize()+userBytes;
 ChunkGdn2FwdTilingData t{};
 t.set_batch(b);t.set_seqNum(seq);t.set_seqLen(s);t.set_qkHeadNum(hk);t.set_valueHeadNum(hv);t.set_headDim(dim);
 t.set_totalChunks(chunks);t.set_usedCoreNum(cores);t.set_headsPerPartition(groupWidth);
 const auto *initial=c->GetOptionalInputShape(10);
 t.set_hasInitialState(initial&&initial->GetStorageShape().GetShapeSize()>0);
 int64_t ends[32]{};
 const bool balanced=varlen&&Gdn2Forward::PlanPackedHeads(cu->GetData<int64_t>(),seq,hv,cores,ends);
 t.set_coreBoundCount(balanced?cores:0);
 t.set_coreTaskBounds(ends);
#if defined(GDN2_ENABLE_A3_MIXED)
 t.set_vWork(0);t.set_vUpdate(vUpdate);t.set_kDecay(kDecay);t.set_hWork(hWork);t.set_userBytes(userBytes);
#else
 t.set_vUpdate(0);t.set_kDecay(kDecay);t.set_userBytes(userBytes);
#endif
#if defined(GDN2_ENABLE_A3_MIXED)
 t.set_outputMask((forwardOnly?1U:0U)|(present(13)?2U:0U)|(*mode==4?4U:0U)|(dualBank?8U:0U));
#else
 t.set_outputMask((forwardOnly?1U:0U)|(present(13)?2U:0U)|(*mode==4?4U:0U));
#endif
 t.set_stopStage(*stop);t.set_epsilon(*eps);t.set_lowerBound(*lower);t.set_scale(*scale);
 t.set_isVarLen(varlen);t.set_inputSequenceMajor(sequenceMajor);t.set_hasDtBias(hasDt);
 using namespace Gdn2Prepare;
 c->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(*norm),static_cast<uint64_t>(*gate?(bounded?2:1):0),static_cast<uint64_t>(*exp),static_cast<uint64_t>(dataType==ge::DT_FLOAT16)));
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
