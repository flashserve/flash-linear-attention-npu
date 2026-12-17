// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "finalize_pair.h"
namespace KDA::Arch22::Pipeline64 {
__aicore__ inline Matrix View(GM_ADDR p,uint64_t elements,uint32_t pitch,uint32_t bytes=4) {
    return {reinterpret_cast<uint64_t>(p)+elements*bytes,pitch,1};
}
// Canonical general inputs. Packed metadata is immutable for the full launch
// and each participating AIC/AIV lane resolves the same chunk coordinates.
template<class InputT,class GateT,class BetaT>
__aicore__ inline void RunPublicFixedLane(const GeneralBwdFinalizeBuffers &b,
    GM_ADDR cu,GM_ADDR indices,GM_ADDR paOut,GM_ADDR pbOut,GM_ADDR workspace,
    const FinalizeTilingData &t,Cube *cubeContext,MatrixVector *vectorContext,
    AscendC::LocalTensor<float> scratch) {
    using namespace AscendC;
    const auto &l=t.pipeline;
    uint32_t block=GetBlockIdx();
    if ASCEND_IS_AIV {block/=2;}
    GM_ADDR group=workspace+uint64_t(block)*l.groupBytes;
    const uint64_t base=reinterpret_cast<uint64_t>(group);
    const uint64_t chunksPerBatch=(t.tokens+63)/64;
    const uint64_t headGroups=(t.heads+l.cg-1)/l.cg;
    const uint64_t hgStep=(l.blocks>=headGroups && l.blocks%headGroups==0)?(l.blocks/headGroups):1ULL;
    GlobalTensor<int64_t> cuMeta,indexMeta;
    if(t.isVariable) {
      cuMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cu));
      indexMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(indices));
    }
    uint64_t iteration=0;
    uint32_t carriedPrecomputed=0;
    for(uint64_t work=block;work<uint64_t(t.chunks)*headGroups;work+=l.blocks,++iteration) {
      const uint64_t chunk=work/headGroups;
      const uint64_t firstHead=(((work%headGroups)+(chunk/hgStep))%headGroups)*l.cg;
      const uint32_t heads=t.heads-firstHead<l.cg?t.heads-firstHead:l.cg;
      uint64_t begin=(chunk%chunksPerBatch)*64,end=t.tokens;
      if(t.isVariable) {
        const int64_t seq=indexMeta.GetValue(chunk*2);
        const int64_t local=indexMeta.GetValue(chunk*2+1);
        const int64_t start=cuMeta.GetValue(seq);
        const int64_t stop=cuMeta.GetValue(seq+1);
        begin=static_cast<uint64_t>(start+local*64);end=static_cast<uint64_t>(stop);
      }
      const uint32_t rows=end-begin<64?end-begin:64;
      const uint32_t bandRows=(t.gateMode==0 && l.vp>=64)?64:16;
      // The compact KV256 band slots stay in the same owner record. Tiny tails
      // retain the legacy borrowed-record fallback and therefore use gen 0.
      const uint32_t generation=(l.k==256 && l.v==256 && l.cg==2)
          ? (CacheScoreScalars(l,rows)?uint32_t(iteration%l.depth):0)
          : (rows<=bandRows?uint32_t(iteration%l.depth):0);
      FinalizeWorkInputs inputs[2];
      for(uint32_t owner=0;owner<heads;++owner) {
        const uint64_t head=firstHead+owner,task=chunk*t.heads+head,batch=t.isVariable?0:chunk/chunksPerBatch;
        // K256 parameter partial has 257 floats: reserve the final scalar too.
        const uint64_t betaPartial=base+l.exchange+
            (generation*l.cg+owner)*ExchangeStride(l);
        const uint64_t exchange=betaPartial+512,parameterPartial=betaPartial+1024;
        const uint64_t token=(batch*t.heads+head)*t.tokens+begin;
        const uint64_t tokenTm=(batch*t.tokens+begin)*t.heads+head;
        const uint64_t ko=token*l.k,vo=token*l.v,so=task*l.k*l.v;
        const uint32_t kStrideTm=static_cast<uint32_t>(t.heads*l.k);
        const uint32_t vStrideTm=static_cast<uint32_t>(t.heads*l.v);
        auto stateH=View(b.h,so,l.v),stateDh=View(b.dh,so,l.v);
        if(t.stateVFirst) {stateH.rowStride=stateDh.rowStride=1;stateH.colStride=stateDh.colStride=l.k;}
        const auto vView=t.vTokenMajor?View(b.v,tokenTm*l.v,vStrideTm,sizeof(InputT)):View(b.v,vo,l.v,sizeof(InputT));
        const auto rawView=t.rawTokenMajor?View(b.rawGate,tokenTm*l.k,kStrideTm,sizeof(GateT)):View(b.rawGate,ko,l.k,sizeof(GateT));
        const auto dqView=t.outputTokenMajor?View(b.dq,tokenTm*l.k,kStrideTm,sizeof(InputT)):View(b.dq,ko,l.k,sizeof(InputT));
        const auto dkView=t.outputTokenMajor?View(b.dk,tokenTm*l.k,kStrideTm,sizeof(InputT)):View(b.dk,ko,l.k,sizeof(InputT));
        const auto dvView=t.outputTokenMajor?View(b.dv,tokenTm*l.v,vStrideTm,sizeof(InputT)):View(b.dv,vo,l.v,sizeof(InputT));
        const auto dgView=t.gateOutputTokenMajor?View(b.dg,tokenTm*l.k,kStrideTm,sizeof(GateT)):View(b.dg,ko,l.k,sizeof(GateT));
        FinalizeWorkInputs x{};
        x.products={View(b.dvScan,vo,l.v),stateH,stateDh,View(b.vNew,vo,l.v),View(b.akk,token*64,64)};
        x.direct={View(b.qHat,ko,l.k),View(b.kHat,ko,l.k),View(b.gk,ko,l.k),View(b.dqRaw,ko,l.k),
            vView,stateH,stateDh,dvView,
            View(b.betaEff,token,1).address,betaPartial,rows,t.scale,t.useExp2?.6931471805599453f:1.f};
        x.tail={x.direct.q,x.direct.k,x.direct.g,rawView,
            View(b.betaEff,token,1),View(b.qRstd,token,1),View(b.kRstd,token,1),
            dqView,dkView,dgView,View(b.dbeta,token,1,sizeof(BetaT)),
            b.bias?View(b.bias,head*l.k,l.k).address:0,b.aLog?View(b.aLog,head,1).address:0,
            betaPartial,exchange,parameterPartial,rows,t.hasQkL2Norm,t.gateMode,t.betaMode,t.useExp2,t.lowerBound};
        x.ds=View(b.dAqk,token*64,64);
        inputs[owner]=x;
      }
      FinalizeWorkInputs future[2]{};
      uint32_t futureHeads=0,futureGeneration=0;
      // All three participants resolve the same immutable future metadata.
      // AIVs prepare its F0 while the AIC computes a current native stage.
      {
        const uint64_t nextWork=work+l.blocks;
        if(l.k==256 && l.v==256 && l.cg==2 && rows==64 &&
           inputs[0].tail.normalize &&
           nextWork<uint64_t(t.chunks)*headGroups) {
          const uint64_t nextChunk=nextWork/headGroups;
          const uint32_t nextFirstHead=uint32_t((((nextWork%headGroups)+(nextChunk/hgStep))%headGroups)*l.cg);
          uint64_t nextBegin=(nextChunk%chunksPerBatch)*64,nextEnd=t.tokens;
          if(t.isVariable) {
            const int64_t seq=indexMeta.GetValue(nextChunk*2);
            const int64_t local=indexMeta.GetValue(nextChunk*2+1);
            nextBegin=static_cast<uint64_t>(cuMeta.GetValue(seq)+local*64);
            nextEnd=static_cast<uint64_t>(cuMeta.GetValue(seq+1));
          }
          const uint32_t nextRows=nextEnd-nextBegin<64?nextEnd-nextBegin:64;
          futureGeneration=CacheScoreScalars(l,nextRows)?uint32_t((iteration+1)%l.depth):0;
          if(nextRows==64 && futureGeneration!=generation) {
            futureHeads=t.heads-nextFirstHead<l.cg?t.heads-nextFirstHead:l.cg;
            for(uint32_t owner=0;owner<futureHeads;++owner) {
              const uint64_t head=nextFirstHead+owner;
              const uint64_t task=nextChunk*t.heads+head;
              const uint64_t batch=t.isVariable?0:nextChunk/chunksPerBatch;
              const uint64_t token=(batch*t.heads+head)*t.tokens+nextBegin;
              const uint64_t tokenTm=(batch*t.tokens+nextBegin)*t.heads+head;
              const uint64_t ko=token*l.k,vo=token*l.v,so=task*l.k*l.v;
              const uint32_t vStrideTm=static_cast<uint32_t>(t.heads*l.v);
              auto stateH=View(b.h,so,l.v),stateDh=View(b.dh,so,l.v);
              if(t.stateVFirst) {
                stateH.rowStride=stateDh.rowStride=1;
                stateH.colStride=stateDh.colStride=l.k;
              }
              future[owner].products={View(b.dvScan,vo,l.v),stateH,stateDh,
                  View(b.vNew,vo,l.v),View(b.akk,token*64,64)};
              future[owner].direct.k=View(b.kHat,ko,l.k);
              future[owner].direct.g=View(b.gk,ko,l.k);
              future[owner].direct.value=t.vTokenMajor?View(b.v,tokenTm*l.v,vStrideTm,sizeof(InputT)):View(b.v,vo,l.v,sizeof(InputT));
              future[owner].direct.beta=View(b.betaEff,token,1).address;
              future[owner].direct.rows=nextRows;
              future[owner].tail.useExp2=t.useExp2;
              future[owner].tail.exchange=base+l.exchange+
                  (futureGeneration*l.cg+owner)*ExchangeStride(l)+512;
            }
          }
        }
      }
      uint32_t nextPrecomputed=0;
      RunFinalizeHeads<InputT,GateT,BetaT>(group,l,inputs,heads,generation,
          cubeContext,vectorContext,scratch,futureHeads?future:nullptr,
          futureHeads,futureGeneration,carriedPrecomputed,&nextPrecomputed);
      carriedPrecomputed=nextPrecomputed;
        if ASCEND_IS_AIV {
            const bool kv256=(l.k==256 && l.v==256);
            if(!kv256 || t.gateMode) {
            // Publish the existing independent Finalize API's partial outputs.
            // The next work cannot consume this private arena before this AIV
            // reaches F0's two-participant publication barrier.
            auto local=scratch;GlobalTensor<float> src,a,d;
          for(uint32_t owner=0;owner<heads;++owner) {
            const uint64_t task=chunk*t.heads+firstHead+owner;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs[owner].tail.parameterPartial));
            a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(paOut));
            d.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pbOut));
            const uint32_t start=GetSubBlockIdx()*(l.kp/2),n=l.k-start<l.kp/2?l.k-start:l.kp/2;
            DataCopyExtParams cp{1,n*4,0,0,0};DataCopyPadExtParams<float> pad{true,0,0,0.f};
            DataCopyPad(local,src[start],cp,pad);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(d[task*l.k+start],local,cp);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if(GetSubBlockIdx()==0) {
                cp.blockLen=4;DataCopyPad(local,src[l.kp],cp,pad);
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                DataCopyPad(a[task],local,cp);
            }
            PipeBarrier<PIPE_ALL>();
          }
            }
        }
    }
}
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(ASCENDC_CPU_DEBUG)
// Share code across keys, but keep AIC and AIV symbols distinct at link time.
template <class InputT, class GateT, class BetaT, int32_t CoreType = g_coreType>
__aicore__ __attribute__((noinline))
#else
template <class InputT, class GateT, class BetaT>
__aicore__ inline
#endif
void RunPublicFixed(const GeneralBwdFinalizeBuffers &b,
    GM_ADDR cu,GM_ADDR indices,GM_ADDR paOut,GM_ADDR pbOut,GM_ADDR workspace,
    const FinalizeTilingData &t) {
    using namespace AscendC;
    const auto &l=t.pipeline;
    uint32_t block=GetBlockIdx();
    if ASCEND_IS_AIV block/=2;
    GM_ADDR group=workspace+uint64_t(block)*l.groupBytes;
    if ASCEND_IS_AIC {
        Cube cube;cube.Init(group+l.inputs,group+l.results,0,0,true,l.k==256 && l.v==256);
        RunPublicFixedLane<InputT,GateT,BetaT>(b,cu,indices,paOut,pbOut,workspace,t,
                                               &cube,nullptr,LocalTensor<float>{});
        cube.End();
    }
    if ASCEND_IS_AIV {
        MatrixVector vector;vector.Init(group+l.inputs,group+l.results,0,true,l.k==256 && l.v==256);
        TBuf<TPosition::VECCALC> arena;
        vector.Pipe().InitBuffer(arena,(DirectContributions::FLOATS+128)*4);
        auto scratch=arena.Get<float>();
        RunPublicFixedLane<InputT,GateT,BetaT>(b,cu,indices,paOut,pbOut,workspace,t,
                                               nullptr,&vector,scratch);
        vector.End();
    }
}
} // namespace KDA::Arch22::Pipeline64
