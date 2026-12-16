// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_bwd_recompute_general.h"
#include "chunk_kda_bwd_recompute_kv256.h"
#include "../../../chunk_kda_bwd_finalize/op_kernel/arch22/bwd_general_math.h"
#include "../../../chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/cube_recompute_v40.h"
namespace KDA::Arch22 {
// Use the existing K128 recompute page-ready/free flag pair and pipe stages.
// The same core pair consumes each generation before W/U storage is reused.
constexpr uint16_t RECOMPUTE_OPERANDS_READY=4,RECOMPUTE_PRODUCTS_READY=6;
__aicore__ inline void RecomputeCoordinates(const KDA::ChunkKdaBwdRecomputeTilingData &t,
    GM_ADDR cu,GM_ADDR indices,uint64_t chunk,uint64_t &begin,uint64_t &end,uint64_t &batch) {
    const uint64_t perBatch=(t.T+63)/64;
    batch=t.isVariable?0:chunk/perBatch;
    begin=(t.isVariable?chunk:chunk%perBatch)*64;end=t.T;
    if(t.isVariable) {
        AscendC::GlobalTensor<int64_t> ix,seq;
        ix.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(indices));
        seq.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cu));
        const int64_t s=ix.GetValue(chunk*2),local=ix.GetValue(chunk*2+1);
        begin=seq.GetValue(s)+local*64;end=seq.GetValue(s+1);
    }
}
template<class ValueT,class GateT>
__aicore__ inline void RunGeneralRecompute(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR a,
    GM_ADDR aLog,GM_ADDR bias,GM_ADDR cu,GM_ADDR indices,GM_ADDR w,GM_ADDR u,GM_ADDR qg,GM_ADDR kg,GM_ADDR gk,
    GM_ADDR workspace,const KDA::ChunkKdaBwdRecomputeTilingData &t){
    if(t.K==256 && t.V==256) {
        RunRecomputeKv256<ValueT,GateT>(q,k,v,g,beta,a,aLog,bias,cu,indices,w,u,qg,kg,gk,workspace,t);
        return;
    }
    if((t.K==60 || t.K==64 || t.K==100 || t.K==128) && (t.V==32 || t.V==60 || t.V==64 || t.V==100 || t.V==128)) {
        RunRecomputeSmallCube<ValueT,GateT>(q,k,v,g,beta,a,aLog,bias,cu,indices,w,u,qg,kg,gk,workspace,t);
        return;
    }
    uint32_t core=AscendC::GetBlockIdx();
    // The 1:2 cross-core flag waits for both Vector participants. Keep both
    // lanes in this first correctness path; pane ownership replaces duplicate
    // preparation only after the full RK/RV contract is validated.
    if ASCEND_IS_AIV {
        const uint32_t aivIdx=AscendC::GetBlockIdx();
        const uint32_t aivStride=static_cast<uint32_t>(t.usedAic)*AscendC::GetSubBlockNum();
        AscendC::TPipe pipe;
        GeneralRecompute<ValueT,GateT> op;
        op.Init(pipe);
        for(uint64_t task=aivIdx;task<static_cast<uint64_t>(t.chunkNum*t.Hv);task+=aivStride){
            uint64_t chunk=task/t.Hv,head=task%t.Hv,batch=t.isVariable?0:chunk/((t.T+63)/64);
            uint64_t begin,end;RecomputeCoordinates(t,cu,indices,chunk,begin,end,batch);
            uint64_t token=(batch*t.Hv+head)*t.T+begin,tm=(batch*t.T+begin)*t.Hv+head;
            const bool valueTm=t.reserved&4,gateTm=(t.reserved&1) && t.useGateInKernel;
            KdaPrepare::Arch22::GeneralPrepareChunk c{};
            c.rows=end-begin<64?end-begin:64;c.keyDim=t.K;c.valueDim=t.V;
            c.keyOffset=(gateTm?tm:token)*t.K;c.keyStride=(gateTm?t.Hv:1)*t.K;
            c.valueOffset=(valueTm?tm:token)*t.V;c.valueStride=(valueTm?t.Hv:1)*t.V;
            c.cacheKeyOffset=token*t.K;c.cacheValueOffset=token*t.V;c.cacheScalarOffset=token;c.scoreOffset=token*64;
            c.scale=1.0F;c.useExp2=t.useExp2;
            uint32_t bits=t.lowerBoundBits;c.lowerBound=*reinterpret_cast<float *>(&bits);
            // Mode 3 consumes the supplied cumulative gate. Raw inputs use
            // the existing stable softplus (1) or bounded sigmoid (2).
            c.gateMode = !t.useGateInKernel ? 3 : (c.lowerBound == 0.0F ? 1 : 2);
            KdaPrepare::Arch22::GeneralPrepareBuffers b{};
            b.v=v;b.gate=g;b.aLog=t.hasALog?aLog+head*4:nullptr;b.bias=t.hasDtBias?bias+head*t.K*4:nullptr;
            b.qHat=q;b.kHat=k;b.betaEff=beta;b.akk=a;b.gk=gk;b.w=w;b.u=u;b.qg=qg;b.kg=kg;
            const bool cubeMain=t.K==256 && t.V==256 && c.rows==64;
            if(cubeMain) {
                op.RecomputeCubeOperands(b,c);
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(RECOMPUTE_OPERANDS_READY);
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE3>(RECOMPUTE_PRODUCTS_READY);
            } else op.Recompute(b,c);
        }
    }
    if ASCEND_IS_AIC {
        for(uint64_t task=core;task<static_cast<uint64_t>(t.chunkNum*t.Hv);task+=t.usedAic){
            uint64_t chunk=task/t.Hv,head=task%t.Hv,batch,begin,end;
            RecomputeCoordinates(t,cu,indices,chunk,begin,end,batch);
            const bool cubeMain=t.K==256 && t.V==256 && end-begin>=64;
            if(cubeMain) {
                const uint64_t token=(batch*t.Hv+head)*t.T+begin;
                const uint64_t cacheKeyOffset=token*t.K;
                const uint64_t cacheValueOffset=token*t.V;
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(RECOMPUTE_OPERANDS_READY);
                using namespace KDA::Arch22::Pipeline64;
                const uint64_t score=token*64;
                for(uint32_t col=0;col<256;col+=64) {
                    Cube cube;
                    cube.Init(nullptr,nullptr,0,0,true);
                    cube.UseEagerFix();
                    Product pu{{reinterpret_cast<uint64_t>(a)+score*4,64,1},
                        {reinterpret_cast<uint64_t>(u)+cacheValueOffset*4,256,1},
                        {reinterpret_cast<uint64_t>(u)+cacheValueOffset*4,256,1},64,256,64,Epilogue::Assign};
                    Product pw{{reinterpret_cast<uint64_t>(a)+score*4,64,1},
                        {reinterpret_cast<uint64_t>(w)+cacheKeyOffset*4,256,1},
                        {reinterpret_cast<uint64_t>(w)+cacheKeyOffset*4,256,1},64,256,64,Epilogue::Assign};
                    cube.Multiply(64,64,64,false,false,&pu,0,col,true);
                    cube.Multiply(64,64,64,false,false,&pw,0,col,true);
                    cube.End();
                }
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE2>(RECOMPUTE_PRODUCTS_READY);
            }
        }
    }
}
}
