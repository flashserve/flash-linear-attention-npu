#pragma once
#include "gdn2_types.h"
#ifndef CATLASS_ARCH
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#define CATLASS_ARCH 3510
#else
#define CATLASS_ARCH 2201
#endif
#endif
#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#if CATLASS_ARCH == 3510
#include "gdn2_ascend950.h"
#endif

namespace Gdn2 {
using namespace AscendC;
#if CATLASS_ARCH == 3510
using Arch = Catlass::Arch::Ascend950;
#else
using Arch=Catlass::Arch::AtlasA2;
#endif
using RM=Catlass::layout::RowMajor;
using CM=Catlass::layout::ColumnMajor;

template<uint32_t D> class Kernel {
 using Tile=BankLayout<D>;
public:
 using Params=Gdn2::Params;
 CATLASS_DEVICE void operator()(Params const &params) {
  p=params;
  ws.SetGlobalBuffer((__gm__ float*)p.workspace);
  meta.SetGlobalBuffer((__gm__ uint64_t*)p.metadata);
  if ASCEND_IS_AIC { cluster=GetBlockIdx(); SetHF32Mode(false); }
  if ASCEND_IS_AIV { cluster=GetBlockIdx()/GetSubBlockNum(); sub=GetSubBlockIdx(); }
#if CATLASS_ARCH == 3510
  // A sequence/head stays on its resident group for both traversals.
  // Empty chains must not enter a device barrier while other groups are
  // still exchanging per-chunk notifications.
  if (!p.input[SAVED_W].address) {
   Chains(0, false);
   Chains(1, false);
  }
  Chains(5, true);
  if (p.gateMode == 2) SyncAll<false>();
#else
  if(p.input[SAVED_W].address){
   if ASCEND_IS_AIV { LoadSavedStates(); }
   SyncAll<false>();
  }else{
   Independent(0); SyncAll<false>();
   Chains(1,false); SyncAll<false>();
  }
  if(p.strategy==0) {
   Independent(2); SyncAll<false>();
   Chains(3,true); SyncAll<false>();
   Independent(4); SyncAll<false>();
  } else {
   Chains(5,true); SyncAll<false>();
  }
#endif
  if ASCEND_IS_AIV { EmptyStates(); if(p.gateMode==2) RawReduce(); }
  PipeBarrier<PIPE_ALL>();
 }
protected:
 Params p;
 Catlass::Arch::Resource<Arch> resource;
 GlobalTensor<float> ws;
 GlobalTensor<uint64_t> meta;
 uint32_t cluster=0,sub=0;
 CATLASS_DEVICE LocalTensor<float> T(uint32_t i) {return resource.ubBuf.GetBufferByByte<float>(128*1024+i*D*sizeof(float));}
 CATLASS_DEVICE LocalTensor<float> Scan() {return resource.ubBuf.GetBufferByByte<float>(64*1024);}
 CATLASS_DEVICE void VB(){PipeBarrier<PIPE_V>();}
 CATLASS_DEVICE void ScalarReady(){SetFlag<HardEvent::V_S>(EVENT_ID6);WaitFlag<HardEvent::V_S>(EVENT_ID6);}
 CATLASS_DEVICE void Zero(LocalTensor<float> a,uint32_t n=D){Duplicate(a,0.0f,n);VB();}
 CATLASS_DEVICE void Copy(LocalTensor<float> a,LocalTensor<float> b,uint32_t n=D){Adds(a,b,0.0f,n);VB();}
 CATLASS_DEVICE uint64_t Bank(uint32_t slot){return p.banks+(uint64_t(cluster)*2+slot)*Tile::size;}
 CATLASS_DEVICE uint64_t X(Work w,uint64_t b){return p.strategy?b+Tile::XLOCAL:p.x+w.id*4096;}
 CATLASS_DEVICE uint64_t Q0(Work w,uint64_t b){return p.strategy?b+Tile::Q0LOCAL:p.q0+w.id*Tile::token;}
 CATLASS_DEVICE uint64_t DR(Work w,uint64_t b){return p.strategy?b+Tile::DRLOCAL:p.dr+w.id*Tile::token;}
 CATLASS_DEVICE uint64_t DS(Work w,uint64_t b){return p.strategy?b+Tile::DSLOCAL:p.ds+w.id*Tile::state;}
 CATLASS_DEVICE Work At(uint64_t id) {
  uint32_t lo=0,hi=p.sequences;
  while(lo<hi){uint32_t mid=(lo+hi)/2;if(meta.GetValue(uint64_t(mid)*4+2)<=id)lo=mid+1;else hi=mid;}
  uint32_t seq=lo-1;
  uint64_t n=meta.GetValue(uint64_t(seq)*4+3), base=meta.GetValue(uint64_t(seq)*4+2), rel=id-base;
  Work w;w.id=id;w.seq=seq;w.head=rel/n;w.chunk=rel%n;w.chunks=n;
  w.first=base+uint64_t(w.head)*n;
  const uint64_t offset = uint64_t(w.chunk) * p.chunkSize;
  w.start = (p.packed ? meta.GetValue(uint64_t(seq)*4) : 0) + offset;
  const uint64_t left = meta.GetValue(uint64_t(seq)*4+1) - offset;
  w.rows = left < p.chunkSize ? left : p.chunkSize;
  return w;
 }
 CATLASS_DEVICE uint64_t TokenOffset(Tensor t,Work w,uint32_t row) {
  return p.packed?(w.start+row)*t.strides[0]+w.head*t.strides[1]:
   w.seq*t.strides[0]+(w.start+row)*t.strides[1]+w.head*t.strides[2];
 }
 CATLASS_DEVICE uint64_t StateOffset(Tensor t,Work w,uint32_t row){return w.seq*t.strides[0]+w.head*t.strides[1]+row*t.strides[2];}
 template<class DType>
 CATLASS_DEVICE void LoadNarrow(LocalTensor<float> dst,Tensor t,uint64_t offset,uint32_t n) {
  GlobalTensor<DType> src;src.SetGlobalBuffer((__gm__ DType*)t.address);
  auto cast=resource.ubBuf.GetBufferByByte<DType>(128*1024+47*D*sizeof(float));
  DataCopyPad(cast,src[offset],DataCopyExtParams{1,n*2,0,0,0},
              DataCopyPadExtParams<DType>{true,0,uint8_t((16-n%16)%16),0});
  SetFlag<HardEvent::MTE2_V>(EVENT_ID6);WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
  Cast(dst,cast,RoundMode::CAST_NONE,n);VB();
  SetFlag<HardEvent::V_MTE2>(EVENT_ID6);WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
 }
 CATLASS_DEVICE void Load(LocalTensor<float> dst,Tensor t,uint64_t offset,uint32_t n=D) {
  if(!t.address){Zero(dst,n);return;}
  SetFlag<HardEvent::V_MTE2>(EVENT_ID6);WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
  if(t.dtype==0){
   GlobalTensor<float> src;src.SetGlobalBuffer((__gm__ float*)t.address);
   // GM-to-UB copies round to 32 bytes. Zero the rounded lanes before
   // padded matrix products and channel reductions consume them.
   DataCopyPad(dst,src[offset],DataCopyExtParams{1,n*4,0,0,0},
               DataCopyPadExtParams<float>{true,0,uint8_t((8-n%8)%8),0});
  }else if(t.dtype==1)LoadNarrow<bfloat16_t>(dst,t,offset,n);
  else LoadNarrow<half>(dst,t,offset,n);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID6);WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID6);WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
 }
 CATLASS_DEVICE void In(LocalTensor<float> dst,uint32_t input,Work w,uint32_t row){
  const uint32_t n=(input==V||input==WG||input==DO||input==SAVED_R)?p.valueDim:p.keyDim;
  if(n<D)Zero(dst);
  Load(dst,p.input[input],TokenOffset(p.input[input],w,row),n);
 }
 CATLASS_DEVICE void LoadWs(LocalTensor<float> dst,uint64_t offset,uint32_t n=D){
  SetFlag<HardEvent::V_MTE2>(EVENT_ID6);WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
  DataCopy(dst,ws[offset],n);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID6);WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID6);WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
 }
 CATLASS_DEVICE void StoreWs(uint64_t offset,LocalTensor<float> src,uint32_t n=D){
  SetFlag<HardEvent::V_MTE3>(EVENT_ID6);WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
  DataCopy(ws[offset],src,n);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID6);WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);
 }
 template<class DType>
 CATLASS_DEVICE void StoreNarrow(Tensor t,uint64_t offset,LocalTensor<float> src,uint32_t n){
  GlobalTensor<DType> dst;dst.SetGlobalBuffer((__gm__ DType*)t.address);
  auto cast=resource.ubBuf.GetBufferByByte<DType>(128*1024+47*D*sizeof(float));
  Cast(cast,src,RoundMode::CAST_RINT,n);VB();
  SetFlag<HardEvent::V_MTE3>(EVENT_ID6);WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
  DataCopyPad(dst[offset],cast,DataCopyExtParams{1,n*2,0,0,0});
 }
 CATLASS_DEVICE void Store(Tensor t,uint64_t offset,LocalTensor<float> src,uint32_t n=D){
  if(!t.address)return;
  if(t.dtype==0){
   GlobalTensor<float> dst;dst.SetGlobalBuffer((__gm__ float*)t.address);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID6);WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
   DataCopyPad(dst[offset],src,DataCopyExtParams{1,n*4,0,0,0});
  }else if(t.dtype==1)StoreNarrow<bfloat16_t>(t,offset,src,n);
  else StoreNarrow<half>(t,offset,src,n);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID6);WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
 }
 CATLASS_DEVICE void Out(uint32_t output,Work w,uint32_t row,LocalTensor<float> src){
  const uint32_t n=(output==DV||output==DWG)?p.valueDim:p.keyDim;
  Store(p.output[output],TokenOffset(p.output[output],w,row),src,n);
 }
 CATLASS_DEVICE void ReadState(LocalTensor<float> dst,Tensor t,Work w,uint32_t row){
  if(row>=p.keyDim){Zero(dst);return;}
  if(p.valueDim<D)Zero(dst);
  Load(dst,t,StateOffset(t,w,row),p.valueDim);
 }
 CATLASS_DEVICE void WriteState(Tensor t,Work w,uint32_t row,LocalTensor<float> src){
  if(row<p.keyDim)Store(t,StateOffset(t,w,row),src,p.valueDim);
 }
 CATLASS_DEVICE void Sigmoid(LocalTensor<float> dst,LocalTensor<float> x){
#if CATLASS_ARCH == 3510
  asc_vf_call<Sigmoid950<D>>(reinterpret_cast<__ubuf__ float *>(dst.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ float *>(x.GetPhyAddr()));
#else
  Abs(T(44),x,D);VB();Muls(T(44),T(44),-1.0f,D);VB();Exp(T(44),T(44),D);VB();Adds(T(44),T(44),1.0f,D);VB();
  Mins(T(45),x,0.0f,D);VB();Exp(T(45),T(45),D);VB();Div(dst,T(45),T(44),D);VB();
#endif
 }
 CATLASS_DEVICE void RawStep(LocalTensor<float> dst,Work w,uint32_t row){
  In(T(34),G,w,row);
  if(p.input[BIAS].address){
   const auto bias=p.input[BIAS];
   Zero(T(42));Load(T(42),bias,uint64_t(w.head)*(bias.rank==1?p.keyDim:bias.strides[0]),p.keyDim);
   Add(T(34),T(34),T(42),D);VB();
  }
  Load(T(35),p.input[ALOG],w.head*p.input[ALOG].strides[0],1);ScalarReady();
  float al=T(35).GetValue(0);Duplicate(T(35),al,D);VB();Exp(T(35),T(35),D);VB();
  if(p.safe){Mul(T(42),T(34),T(35),D);VB();Sigmoid(dst,T(42));Muls(dst,dst,p.lowerBound,D);VB();}
  else{
   Abs(T(44),T(34),D);VB();Muls(T(44),T(44),-1.0f,D);VB();Exp(T(44),T(44),D);VB();Adds(T(44),T(44),1.0f,D);VB();Ln(T(44),T(44),D);VB();
   Maxs(T(45),T(34),0.0f,D);VB();Add(dst,T(44),T(45),D);VB();Mul(dst,dst,T(35),D);VB();Muls(dst,dst,-1.0f,D);VB();
  }
 }
 CATLASS_DEVICE void BuildG(Work w,uint64_t bank){
  auto scan=Scan();Zero(scan,Tile::token);Zero(T(0));
  for(uint32_t row=0;row<w.rows;++row){
   if(p.gateMode==2)RawStep(T(1),w,row);else In(T(1),G,w,row);
   if(p.gateMode==1)Copy(T(0),T(1));else{Add(T(0),T(0),T(1),D);VB();}
   Copy(scan[row*D],T(0));
  }
  StoreWs(bank+Tile::GPREFIX+sub*(Tile::token/2),scan[sub*(Tile::token/2)],Tile::token/2);
 }
 // The input has compact chunkSize x chunkSize blocks. Zero unused rows
 // and columns in the shared 64 x 64 tile before either matrix product.
 CATLASS_DEVICE void PackMatrixRow(Tensor matrix, Work w, uint64_t bank, uint32_t row) {
  if (w.rows < C) Zero(T(0), C);
  if (row < w.rows) {
   Load(T(0), matrix, w.id * matrix.strides[0] + row * matrix.strides[1], w.rows);
  }
  StoreWs(bank + Tile::A32 + row * C, T(0), C);
 }
 CATLASS_DEVICE void Pack(Work w,uint64_t bank){ // S0 and S14
  BuildG(w,bank);
  for(uint32_t row=sub*32;row<(sub+1)*32;++row){
   if(row<w.rows){
    In(T(0),K,w,row);In(T(1),B,w,row);Mul(T(2),T(0),T(1),D);VB();Exp(T(3),Scan()[row*D],D);VB();Mul(T(2),T(2),T(3),D);VB();
    StoreWs(bank+Tile::E+row*D,T(2));
    In(T(0),V,w,row);In(T(1),WG,w,row);Mul(T(2),T(0),T(1),D);VB();StoreWs(bank+Tile::Z+row*D,T(2));
   }else{Zero(T(2));StoreWs(bank+Tile::E+row*D,T(2));StoreWs(bank+Tile::Z+row*D,T(2));}
   PackMatrixRow(p.input[A], w, bank, row);
  }
 }
 CATLASS_DEVICE void PrepState(Work w,uint64_t bank,bool backward){ // S2/S9
  BuildG(w,bank);
  auto scan=Scan();Copy(T(27),scan[(w.rows-1)*D]);
  for(uint32_t row=sub*32;row<(sub+1)*32;++row){
   if(row<w.rows){
    Sub(T(2),T(27),scan[row*D],D);VB();Exp(T(2),T(2),D);VB();In(T(0),K,w,row);Mul(T(2),T(2),T(0),D);VB();StoreWs(bank+Tile::KT+row*D,T(2));
    if(backward){
     Exp(T(2),scan[row*D],D);VB();In(T(0),Q,w,row);Mul(T(2),T(2),T(0),D);VB();Muls(T(2),T(2),p.scale,D);VB();StoreWs(bank+Tile::QG+row*D,T(2));
     In(T(0),DO,w,row);StoreWs(bank+Tile::DO32+row*D,T(0));
    }
   }else{Zero(T(0));StoreWs(bank+Tile::KT+row*D,T(0));if(backward){StoreWs(bank+Tile::QG+row*D,T(0));StoreWs(bank+Tile::DO32+row*D,T(0));}}
  }
  for(uint32_t row=sub*(D/2);row<(sub+1)*(D/2);++row){
   if(backward){
    if(w.chunk+1==w.chunks)ReadState(T(0),p.input[DHT],w,row);else LoadWs(T(0),bank+Tile::STATE_BASE+row*D);
    StoreWs(DS(w,bank)+row*D,T(0));
   }else if(w.chunk==0){ReadState(T(0),p.input[H0],w,row);StoreWs(p.s+w.id*Tile::state+row*D,T(0));}
  }
 }
 CATLASS_DEVICE void StateVector(uint32_t stage,Work w,uint64_t bank){
  if(stage==4||stage==13){LoadWs(T(27),bank+Tile::GPREFIX+(w.rows-1)*D);Exp(T(28),T(27),D);VB();ScalarReady();}
  if(stage==4||stage==11)for(uint32_t row=sub*32;row<(sub+1)*32;++row){
   uint64_t dst=(stage==4?p.r+w.id*Tile::token:DR(w,bank))+row*D;
   LoadWs(T(0),dst);LoadWs(T(1),bank+(stage==4?Tile::RS:Tile::INTER_R)+row*D);
   if(stage==4)Sub(T(2),T(0),T(1),D);else Add(T(2),T(0),T(1),D);VB();StoreWs(dst,T(2));
  }
  if(stage==4||stage==6||stage==13)for(uint32_t row=sub*(D/2);row<(sub+1)*(D/2);++row){
   if(stage==4){
    LoadWs(T(0),p.s+w.id*Tile::state+row*D);Muls(T(0),T(0),T(28).GetValue(row),D);VB();StoreWs(bank+Tile::STATE_BASE+row*D,T(0));
   }else if(stage==6){
    if(w.chunk+1<w.chunks){LoadWs(T(0),bank+Tile::STATE_BASE+row*D);LoadWs(T(1),bank+Tile::STATE_UPDATE+row*D);Add(T(2),T(0),T(1),D);VB();StoreWs(p.s+(w.id+1)*Tile::state+row*D,T(2));}
   }else{
    LoadWs(T(0),DS(w,bank)+row*D);Muls(T(0),T(0),T(28).GetValue(row),D);VB();
    LoadWs(T(1),bank+Tile::QSTATE+row*D);Add(T(0),T(0),T(1),D);VB();LoadWs(T(1),bank+Tile::YSTATE+row*D);Sub(T(0),T(0),T(1),D);VB();StoreWs(bank+Tile::STATE_BASE+row*D,T(0));
    if(w.chunk==0)WriteState(p.output[DH0],w,row,T(0));
   }
  }
 }
 CATLASS_DEVICE void PrepareOutput(Work w,uint64_t bank){ // S7
#if CATLASS_ARCH == 3510
  if (p.input[SAVED_W].address) LoadSavedChunk(w);
#endif
  for(uint32_t row=sub*32;row<(sub+1)*32;++row){
   if(row<w.rows)In(T(0),DO,w,row);else Zero(T(0));StoreWs(bank+Tile::DO32+row*D,T(0));
   PackMatrixRow(p.input[AQK], w, bank, row);
  }
 }
 CATLASS_DEVICE void Vector(uint32_t stage,Work w,uint64_t bank){
#if CATLASS_ARCH == 2201
  if constexpr (D == 128) {
   if (Tiled()) return VectorRows(stage, w, bank);
  }
#endif
  if(stage==0||stage==14)Pack(w,bank);
  else if(stage==2||stage==9)PrepState(w,bank,stage==9);
  else if(stage==4||stage==6||stage==11||stage==13)StateVector(stage,w,bank);
  else if(stage==7)PrepareOutput(w,bank);
  else if(stage==16)for(uint32_t row=sub*32;row<(sub+1)*32;++row){LoadWs(T(0),bank+Tile::DY+row*D);Muls(T(0),T(0),-1.0f,D);VB();StoreWs(bank+Tile::DY+row*D,T(0));}
  else if(stage==18)for(uint32_t row=sub*32;row<(sub+1)*32;++row){LoadWs(T(0),bank+Tile::DAWRITE+row*64,64);LoadWs(T(1),bank+Tile::DAERASE+row*64,64);Add(T(0),T(0),T(1),64);VB();StoreWs(bank+Tile::DA+row*64,T(0),64);}
  else if(stage==21)Local(w,bank);
 }
 template<class LA,class LB> CATLASS_DEVICE void Gemm(uint64_t a,uint64_t b,uint64_t c,uint32_t m,uint32_t n,uint32_t k,uint32_t lda,uint32_t ldb,uint32_t ldc){
#if CATLASS_ARCH == 3510
  Gemm950<LA, LB>(resource, ws[a], ws[b], ws[c], m, n, k, lda, ldb, ldc);
#else
  if constexpr (D == 128) {
   using MM=Catlass::Gemm::Block::BlockMmad<Catlass::Gemm::MmadAtlasA2Pingpong<true>,
    Catlass::GemmShape<128,128,128>,Catlass::GemmShape<128,128,64>,
    Catlass::Gemm::GemmType<float,LA>,Catlass::Gemm::GemmType<float,LB>,Catlass::Gemm::GemmType<float,RM>>;
   MM mm(resource);
   mm(ws[a], LA(m,k,lda), ws[b], LB(k,n,ldb), ws[c], RM(m,n,ldc), Catlass::GemmCoord(m,n,k));
  } else {
  using MM=Catlass::Gemm::Block::BlockMmad<Catlass::Gemm::MmadAtlasA2Pingpong<true>,
   Catlass::GemmShape<64,64,64>,Catlass::GemmShape<64,64,32>,
   Catlass::Gemm::GemmType<float,LA>,Catlass::Gemm::GemmType<float,LB>,Catlass::Gemm::GemmType<float,RM>>;
  MM mm(resource);
  LA la(m,k,lda);LB lb(k,n,ldb);RM lc(m,n,ldc);
  for(uint32_t i=0;i<m;i+=64)for(uint32_t j=0;j<n;j+=64)
   mm(ws[a+la.GetOffset(Catlass::MatrixCoord(i,0))],la.GetTileLayout(Catlass::MatrixCoord(64,k)),
      ws[b+lb.GetOffset(Catlass::MatrixCoord(0,j))],lb.GetTileLayout(Catlass::MatrixCoord(k,64)),
      ws[c+i*ldc+j],RM(64,64,ldc),Catlass::GemmCoord(64,64,k));
  }
#endif
  PipeBarrier<PIPE_ALL>();
 }
 // A3 can start the local residual update as soon as KT @ dS is ready.
 // The following QG.T @ dO only feeds stage 13, after stage 12's fence.
 CATLASS_DEVICE bool OverlapScan() {
#if CATLASS_ARCH == 2201
  return Tiled();
#else
  return false;
#endif
 }
 CATLASS_DEVICE void Cube(uint32_t stage,Work w,uint64_t bank){
  uint64_t y=p.y+w.id*Tile::token,r=p.r+w.id*Tile::token,s=p.s+w.id*Tile::state;
  uint64_t x=X(w,bank),q0=Q0(w,bank),dr=DR(w,bank),ds=DS(w,bank);
  if(stage==1){Gemm<RM,RM>(bank+Tile::A32,bank+Tile::E,y,64,D,64,64,D,D);Gemm<RM,RM>(bank+Tile::A32,bank+Tile::Z,r,64,D,64,64,D,D);}
  else if(stage==3)Gemm<RM,RM>(y,s,bank+Tile::RS,64,D,D,D,D,D);
  else if(stage==5)Gemm<CM,RM>(bank+Tile::KT,r,bank+Tile::STATE_UPDATE,D,D,64,D,D,D);
  else if(stage==8){Gemm<RM,CM>(bank+Tile::DO32,r,x,64,64,D,D,D,64);Gemm<CM,RM>(bank+Tile::A32,bank+Tile::DO32,dr,64,D,64,64,D,D);Gemm<RM,CM>(bank+Tile::DO32,s,q0,64,D,D,D,D,D);}
  else if(stage==10){Gemm<RM,RM>(bank+Tile::KT,ds,bank+Tile::INTER_R,64,D,D,D,D,D);if(!OverlapScan()) Gemm<CM,RM>(bank+Tile::QG,bank+Tile::DO32,bank+Tile::QSTATE,D,D,64,D,D,D);}
  else if(stage==12)Gemm<CM,RM>(y,dr,bank+Tile::YSTATE,D,D,64,D,D,D);
  else if(stage==15){Gemm<RM,CM>(dr,s,bank+Tile::DY,64,D,D,D,D,D);Gemm<CM,RM>(bank+Tile::A32,dr,bank+Tile::DZ,64,D,64,64,D,D);Gemm<RM,CM>(dr,bank+Tile::Z,bank+Tile::DAWRITE,64,64,D,D,D,64);Gemm<RM,CM>(r,ds,bank+Tile::F,64,D,D,D,D,D);}
  else if(stage==17){Gemm<CM,RM>(bank+Tile::A32,bank+Tile::DY,bank+Tile::E0,64,D,64,64,D,D);Gemm<RM,CM>(bank+Tile::DY,bank+Tile::E,bank+Tile::DAERASE,64,64,D,D,D,64);}
  else if(stage==19)Gemm<RM,CM>(bank+Tile::DA,bank+Tile::A32,bank+Tile::J,64,64,64,64,64,64);
  else if(stage==20)Gemm<CM,RM>(bank+Tile::A32,bank+Tile::J,bank+Tile::DMAT,64,64,64,64,64,64);
 }
 CATLASS_DEVICE bool IsCube(uint32_t s){return s==1||s==3||s==5||s==8||s==10||s==12||s==15||s==17||s==19||s==20;}
 CATLASS_DEVICE uint32_t Stage(uint32_t phase,uint32_t i){
  if(phase==0)return i;
  if(phase==1)return i+2;
  if(phase==2)return i+7;
  if(phase==3)return i+9;
  if(phase==4)return i+14;
  return i+7;
 }
 // On 950 each AIV has a distinct intra-block event lane. AIC sees the
 // second lane at id + 16. Keep device-wide events for global reductions.
 CATLASS_DEVICE void WaitVectors(uint16_t id) {
#if CATLASS_ARCH == 3510
  CrossCoreWaitFlag<4, PIPE_S>(id);
  CrossCoreWaitFlag<4, PIPE_S>(id + 16);
#else
  CrossCoreWaitFlag(id);
#endif
 }
 CATLASS_DEVICE void NotifyVectors(uint16_t id) {
#if CATLASS_ARCH == 3510
  CrossCoreSetFlag<4, PIPE_FIX>(id);
  CrossCoreSetFlag<4, PIPE_FIX>(id + 16);
#else
  CrossCoreSetFlag<2, PIPE_FIX>(id);
#endif
 }
 CATLASS_DEVICE void NotifyCube(uint16_t id) {
#if CATLASS_ARCH == 3510
  CrossCoreSetFlag<4, PIPE_MTE3>(id);
#else
  CrossCoreSetFlag<2, PIPE_MTE3>(id);
#endif
 }
 CATLASS_DEVICE void WaitCube(uint16_t id) {
#if CATLASS_ARCH == 3510
  CrossCoreWaitFlag<4, PIPE_S>(id);
#else
  CrossCoreWaitFlag(id);
#endif
 }
 CATLASS_DEVICE void Batch(uint32_t phase,Work w0,Work w1,bool v0,bool v1){
  uint32_t count=phase==0||phase==2?2:phase==1||phase==3?5:phase==4?8:15;
  for(uint32_t i=0;i<count;++i){
   uint32_t stage=Stage(phase,i);
#if CATLASS_ARCH == 2201
   if constexpr (D == 128) {
    if (stage == 16 && TileGradients()) continue;
   }
#endif
   bool cube=IsCube(stage),prev=i>0&&IsCube(Stage(phase,i-1));
   bool next=i+1<count&&IsCube(Stage(phase,i+1));
#if CATLASS_ARCH == 2201
   if constexpr (D == 128) {
    if (stage == 15 && TileGradients()) next = true;
    if (stage == 17 && TileGradients()) prev = true;
   }
#endif
   for(uint32_t slot=0;slot<2;++slot){
    if(!(slot==0?v0:v1))continue;
    Work w=slot==0?w0:w1;uint64_t bank=Bank(slot);
    if ASCEND_IS_AIC {
     if (cube) {
      if (i > 0 && !prev) WaitVectors(slot);
      Cube(stage, w, bank);
      if (i + 1 == count || !next) NotifyVectors(2 + slot);
      if (stage == 10 && OverlapScan())
       Gemm<CM,RM>(bank+Tile::QG,bank+Tile::DO32,bank+Tile::QSTATE,D,D,64,D,D,D);
     }
#if CATLASS_ARCH == 2201
     if constexpr (D == 128) {
      if (stage == 21 && HasBands()) BandCube(bank);
     }
#elif CATLASS_ARCH == 3510
     if (stage == 21) {
      WaitVectors(6);
      NotifyVectors(7);
     }
#endif
    }
    if ASCEND_IS_AIV {
     if (!cube) {
      if (i > 0 && prev) WaitCube(2 + slot);
      Vector(stage, w, bank);
      if (i + 1 < count && next) NotifyCube(slot);
     }
    }
   }
  }
  // Vector-ending phases publish the next operands before the first cube
  // of the next iteration. Phase boundaries still use the global barrier.
  if (OverlapScan() && phase != 0 && phase != 2) return;
  for(uint32_t slot=0;slot<2;++slot){if(!(slot==0?v0:v1))continue;
   if ASCEND_IS_AIC {
    WaitVectors(4 + slot);
   }
   if ASCEND_IS_AIV {
    if (IsCube(Stage(phase, count - 1))) WaitCube(2 + slot);
    PipeBarrier<PIPE_ALL>();
    NotifyCube(4 + slot);
   }
  }
  PipeBarrier<PIPE_ALL>();
 }
 CATLASS_DEVICE void Independent(uint32_t phase){
  for(uint64_t id=cluster;id<p.works;id+=uint64_t(p.clusters)*2){
   Work w0=At(id),w1;bool valid=id+p.clusters<p.works;if(valid)w1=At(id+p.clusters);
   Batch(phase,w0,w1,true,valid);
  }
 }
 CATLASS_DEVICE void Chains(uint32_t phase,bool reverse){
  uint64_t chains=uint64_t(p.sequences)*p.heads;
  for(uint64_t chain=cluster;chain<chains;chain+=uint64_t(p.clusters)*2){
   uint32_t seq0=chain/p.heads,head0=chain%p.heads;
   uint64_t n0=meta.GetValue(uint64_t(seq0)*4+3),n1=0,first0=meta.GetValue(uint64_t(seq0)*4+2)+head0*n0,first1=0;
   if(chain+p.clusters<chains){uint64_t other=chain+p.clusters;uint32_t seq=other/p.heads; n1=meta.GetValue(uint64_t(seq)*4+3);first1=meta.GetValue(uint64_t(seq)*4+2)+(other%p.heads)*n1;}
   for(uint64_t j=0;j<(n0>n1?n0:n1);++j){
    Work a,b;bool va=j<n0,vb=j<n1;
    if(va)a=At(first0+(reverse?n0-1-j:j));if(vb)b=At(first1+(reverse?n1-1-j:j));
    Batch(phase,a,b,va,vb);
   }
  }
 }
 // Preserve the forward rounding of the saved WY rows, residuals and pre-chunk state.
 CATLASS_DEVICE void LoadSavedStates(){
  for (uint64_t id = cluster; id < p.works; id += p.clusters) LoadSavedChunk(At(id));
 }
 CATLASS_DEVICE void LoadSavedChunk(Work w){
#if CATLASS_ARCH == 2201
  if constexpr (D == 128) {
   if (Tiled()) return SavedRows(w);
  }
#endif
   const auto states=p.input[SAVED_H];
   const uint64_t id=w.id;
   for(uint32_t row=sub*(C/2);row<(sub+1)*(C/2);++row){
    if(row<w.rows){In(T(0),SAVED_W,w,row);In(T(1),SAVED_R,w,row);}
    else{Zero(T(0));Zero(T(1));}
    StoreWs(p.y+id*Tile::token+row*D,T(0));
    StoreWs(p.r+id*Tile::token+row*D,T(1));
   }
   for(uint32_t row=sub*(D/2);row<(sub+1)*(D/2);++row){
    Zero(T(0));
    if(row<p.keyDim)Load(T(0),states,id*states.strides[0]+row*states.strides[1],p.valueDim);
    StoreWs(p.s+id*Tile::state+row*D,T(0));
   }
 }
 CATLASS_DEVICE void EmptyStates(){
  for(uint64_t chain=cluster;chain<uint64_t(p.sequences)*p.heads;chain+=p.clusters){
   Work w;w.seq=chain/p.heads;w.head=chain%p.heads;
   if(meta.GetValue(uint64_t(w.seq)*4+3)!=0)continue;
   for(uint32_t row=sub*(D/2);row<(sub+1)*(D/2);++row){ReadState(T(0),p.input[DHT],w,row);WriteState(p.output[DH0],w,row,T(0));}
  }
 }
#if CATLASS_ARCH == 2201
 #include "gdn2_tile_a3.h"
#endif
 CATLASS_DEVICE void Local(Work w,uint64_t bank);
 CATLASS_DEVICE void RawReduce();
};

#include "gdn2_local.h"

} // namespace Gdn2
