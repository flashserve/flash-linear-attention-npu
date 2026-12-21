#pragma once
// Native A5 T01 scan/prefix. FP32 objects are represented by two BF16
// components at each Cube boundary; no whole-object BF16 approximation.
#include "../chunk_fwd_h_cp_plan.h"
#include "chunk_fwd_h_cube.h"
#include "chunk_fwd_h_vec.h"
namespace GDN {
template<AscendC::HardEvent E> __aicore__ inline void CpSync() {
    AscendC::SetFlag<E>(0); AscendC::WaitFlag<E>(0);
}
template<class T> __aicore__ inline AscendC::LocalTensor<T> CpUb(uint32_t offset) {
    return AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC,0,248*1024)[offset].template ReinterpretCast<T>();
}
template<class T> __aicore__ inline AscendC::GlobalTensor<T> CpGm(GM_ADDR address) {
    AscendC::GlobalTensor<T> t; t.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
    t.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    return t;
}
template<class T,class U> __aicore__ inline void CpCast(AscendC::LocalTensor<T> d,AscendC::LocalTensor<U> s,AscendC::RoundMode r,uint32_t n) { AscendC::Cast(d,s,r,n); AscendC::PipeBarrier<PIPE_V>(); }
__aicore__ inline void CpDuplicate(AscendC::LocalTensor<float> d,float v,uint32_t n) { AscendC::Duplicate(d,v,n); AscendC::PipeBarrier<PIPE_V>(); }
__aicore__ inline void CpMuls(AscendC::LocalTensor<float> d,AscendC::LocalTensor<float> s,float v,uint32_t n) { AscendC::Muls(d,s,v,n); AscendC::PipeBarrier<PIPE_V>(); }
__aicore__ inline void CpAdds(AscendC::LocalTensor<float> d,AscendC::LocalTensor<float> s,float v,uint32_t n) { AscendC::Adds(d,s,v,n); AscendC::PipeBarrier<PIPE_V>(); }
__aicore__ inline void CpExp(AscendC::LocalTensor<float> d,AscendC::LocalTensor<float> s,uint32_t n) { AscendC::Exp(d,s,n); AscendC::PipeBarrier<PIPE_V>(); }
__aicore__ inline void CpAdd(AscendC::LocalTensor<float> d,AscendC::LocalTensor<float> a,AscendC::LocalTensor<float> b,uint32_t n) { AscendC::Add(d,a,b,n); AscendC::PipeBarrier<PIPE_V>(); }
__aicore__ inline void CpSub(AscendC::LocalTensor<float> d,AscendC::LocalTensor<float> a,AscendC::LocalTensor<float> b,uint32_t n) { AscendC::Sub(d,a,b,n); AscendC::PipeBarrier<PIPE_V>(); }
__simd_vf__ inline void CpSplitVf(__ubuf__ float *src,__ubuf__ bfloat16_t *hi,
                                   __ubuf__ bfloat16_t *lo,uint16_t blocks) {
    MaskReg m16=CreateMask<bfloat16_t,MaskPattern::ALL>();
    MaskReg m32=CreateMask<float,MaskPattern::ALL>();
    for(uint16_t b=0;b<blocks;++b) {
        RegTensor<float> x0,x1,h0,h1;
        RegTensor<bfloat16_t> high,low;
        FwdHLoadFloatPair(x0,x1,src+b*128);
        CastFloat2Half<bfloat16_t>(high,x0,x1,m32);
        StoreAlign(hi+b*128,high,m16);
        CastHalf2Float<bfloat16_t>(h0,h1,high,m16);
        Sub(x0,x0,h0,m32); Sub(x1,x1,h1,m32);
        CastFloat2Half<bfloat16_t>(low,x0,x1,m32);
        StoreAlign(lo+b*128,low,m16);
    }
}
// Each command owns one result slot and its per-core GM component slots.
// INPUT_READY is published after all MTE3 writes. RESULT_READY follows Fixpipe.
// The next INPUT_READY also releases the previous UB result and GM inputs.
template<class LA=Catlass::layout::RowMajor>
__aicore__ inline void CpCube(GM_ADDR a,GM_ADDR b,uint32_t m,uint32_t n,uint32_t k,
                             uint32_t lda,uint32_t ldb,uint32_t partsA,uint32_t partsB,
                             uint32_t strideA,uint32_t strideB) {
    using Arch=Catlass::Arch::Ascend950;
    using LB=Catlass::layout::RowMajor;
    using Tile=Common::Tile::PackedTileCopyTlaToUB<Arch,bfloat16_t,LA,bfloat16_t,LB,float,LB>;
    using Mmad=Catlass::Gemm::Tile::TileMmadTla<Arch,bfloat16_t,typename Tile::LayoutTagL1A>;
    auto l1=AscendC::LocalTensor<uint8_t>(AscendC::TPosition::A1,0,Arch::L1_SIZE);
    auto l0a=AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A2,0,32768);
    auto l0b=AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::B2,0,32768);
    auto l0c=AscendC::LocalTensor<float>(AscendC::TPosition::CO1,0,16384);
    auto ca=tla::MakeTensor(l0a,tla::MakeLayout<bfloat16_t,typename Tile::LayoutTagL0A>(m,k),Catlass::Arch::PositionL0A{});
    auto cb=tla::MakeTensor(l0b,tla::MakeLayout<bfloat16_t,typename Tile::LayoutTagL0B>(k,n),Catlass::Arch::PositionL0B{});
    auto cc=tla::MakeTensor(l0c,tla::MakeLayoutL0C(m,n),Catlass::Arch::PositionL0C{});
    auto aa=tla::MakeTensor(l1.template ReinterpretCast<bfloat16_t>(),tla::MakeLayout<bfloat16_t,typename Tile::LayoutTagL1A>(m,k),Catlass::Arch::PositionL1{});
    auto bb=tla::MakeTensor(l1[65536].template ReinterpretCast<bfloat16_t>(),tla::MakeLayout<bfloat16_t,typename Tile::LayoutTagL1B>(k,n),Catlass::Arch::PositionL1{});
    AscendC::CrossCoreWaitFlag<0x4,PIPE_MTE2>(4);
    for(uint32_t x=0;x<partsA;++x) for(uint32_t y=0;y<partsB;++y) {
        auto ga=CpGm<bfloat16_t>(a+x*strideA);
        auto gb=CpGm<bfloat16_t>(b+y*strideB);
        auto at=tla::MakeTensor(ga,tla::MakeLayout<bfloat16_t,LA>(std::is_same_v<LA,LB> ? m : lda,
                                   std::is_same_v<LA,LB> ? lda : k),Catlass::Arch::PositionGM{});
        auto bt=tla::MakeTensor(gb,tla::MakeLayout<bfloat16_t,LB>(k,ldb),Catlass::Arch::PositionGM{});
        auto ab=tla::GetTile(at,tla::MakeCoord(0,0),tla::MakeShape(m,k));
        auto bblock=tla::GetTile(bt,tla::MakeCoord(0,0),tla::MakeShape(k,n));
        typename Tile::template CopyGmToL1A<decltype(ab)> loadA;
        typename Tile::template CopyGmToL1B<decltype(bblock)> loadB;
        loadA(aa,ab); loadB(bb,bblock); CpSync<AscendC::HardEvent::MTE2_MTE1>();
        typename Tile::CopyL1ToL0A load0A; typename Tile::CopyL1ToL0B load0B;
        load0A(ca,tla::GetTile(aa,tla::MakeCoord(0,0),tla::MakeShape(m,k)));
        load0B(cb,tla::GetTile(bb,tla::MakeCoord(0,0),tla::MakeShape(k,n))); CpSync<AscendC::HardEvent::MTE1_M>();
        Mmad mm; mm(cc,ca,cb,x==0 && y==0,0);
        CpSync<AscendC::HardEvent::M_MTE1>(); CpSync<AscendC::HardEvent::MTE1_MTE2>();
    }
    CpSync<AscendC::HardEvent::M_FIX>();
    auto dst=tla::MakeTensor(CpUb<float>(0),tla::MakeLayout<float,LB>(m,n),Catlass::Arch::PositionUB{});
    auto tileDst=tla::GetTile(dst,tla::MakeCoord(0,0),tla::MakeShape(m,n));
    typename Tile::template CopyL0CToDst<decltype(tileDst)> tileStore;
    tileStore(tileDst,cc,0,0);
    AscendC::CrossCoreSetFlag<0x4,PIPE_FIX>(0);
    CpSync<AscendC::HardEvent::FIX_M>();
}

template<class GateT,class StateT>
class FwdHCpScanPrefix {
public:
    __aicore__ inline FwdHCpScanPrefix(const FwdHKernelArgs &args,GM_ADDR scratch,const FwdHCpPlan &p)
      : a(args),scratch(scratch),p(p) {
        if ASCEND_IS_AIC { core=AscendC::GetBlockIdx(); }
        if ASCEND_IS_AIV { core=AscendC::GetBlockIdx()/AscendC::GetSubBlockNum(); }
        temp=scratch+p.guardOffset+core*131072;
    }
    __aicore__ inline void Process() {
        if ASCEND_IS_AIV { if(AscendC::GetSubBlockIdx()!=0) return; }
        uint32_t tasks=p.stage==1 ? (p.segments-1)*p.heads*8 : p.heads*4;
        uint32_t P=AscendC::GetBlockNum();

        for(uint32_t task=core*tasks/P;task<(core+1)*tasks/P;++task) {
            if(p.stage==1) Scan(task); else Prefix(task);
        }
        if ASCEND_IS_AIV { CpSync<AscendC::HardEvent::MTE3_S>(); }
    }
private:
    __aicore__ inline float ExpScalar(float value) {
        auto t=CpUb<float>(230400); CpDuplicate(t,0.0f,8); CpSync<AscendC::HardEvent::V_S>(); t.SetValue(0,value*(p.useExp2 ? FWD_H_LN2 : 1.0f));
        CpSync<AscendC::HardEvent::S_V>(); CpExp(t,t,8);
        CpSync<AscendC::HardEvent::V_S>(); return t.GetValue(0);
    }
    __aicore__ inline void Split(AscendC::LocalTensor<float> src,uint32_t elements,GM_ADDR target) {
        AscendC::PipeBarrier<PIPE_V>();
        auto hi=CpUb<bfloat16_t>(98304),lo=CpUb<bfloat16_t>(131072);
        AscendC::VF_CALL<CpSplitVf>((__ubuf__ float *)src.GetPhyAddr(),
            (__ubuf__ bfloat16_t *)hi.GetPhyAddr(),(__ubuf__ bfloat16_t *)lo.GetPhyAddr(),uint16_t(elements/128));
        CpSync<AscendC::HardEvent::V_MTE3>();
        auto gm=CpGm<bfloat16_t>(target);
        AscendC::DataCopy(gm,hi,elements); AscendC::DataCopy(gm[elements],lo,elements);
        CpSync<AscendC::HardEvent::MTE3_V>();
    }
    __aicore__ inline void Publish() { AscendC::CrossCoreSetFlag<0x4,PIPE_MTE3>(4); }
    __aicore__ inline void Receive() { AscendC::CrossCoreWaitFlag<0x4,PIPE_V>(0); }
    __aicore__ inline uint64_t WOffset(uint32_t hv,uint32_t token) {
        return ((uint64_t(p.physicalBatch)*a.tiling.vNumHead+hv)*a.tiling.seqlen+token)*128;
    }
    __aicore__ inline uint64_t KOffset(uint32_t hv,uint32_t token) {
        uint32_t kh=p.useGk ? hv : hv/(a.tiling.vNumHead/a.tiling.kNumHead);
        return ((uint64_t(p.physicalBatch)*a.tiling.kNumHead+kh)*a.tiling.seqlen+token)*128;
    }
    __aicore__ inline void LoadGate(uint32_t hv,uint32_t token,float &decay) {
        AscendC::PipeBarrier<PIPE_ALL>();
        auto raw=CpUb<GateT>(231424); auto gate=CpUb<float>(232448);
        const auto source=CpGm<GateT>(p.useGk ? a.gk : a.g);
        uint64_t offset=(uint64_t(p.physicalBatch)*a.tiling.vNumHead+hv)*a.tiling.seqlen;
        if(p.useGk) {
            AscendC::DataCopy(raw,source[(offset+token+63)*128],128);
            CpSync<AscendC::HardEvent::MTE2_V>();
            if constexpr(std::is_same_v<GateT,float>) AscendC::DataCopy(gate,raw,128);
            else CpCast(gate,raw,AscendC::RoundMode::CAST_NONE,128);
            if(p.useExp2) CpMuls(gate,gate,FWD_H_LN2,128);
            CpExp(gate,gate,128); CpSync<AscendC::HardEvent::V_S>();
            decay=0;
        } else {
            AscendC::DataCopy(raw,source[offset+token],64); CpSync<AscendC::HardEvent::MTE2_V>();
            auto alpha=CpUb<float>(230400);
            if(p.useExp2) AscendC::VF_CALL<FwdHPrepareScalarGateArch35Vf<true,GateT>>(
                (__ubuf__ float *)gate.GetPhyAddr(),(__ubuf__ GateT *)raw.GetPhyAddr(),
                (__ubuf__ float *)alpha.GetPhyAddr(),uint16_t(64));
            else AscendC::VF_CALL<FwdHPrepareScalarGateArch35Vf<false,GateT>>(
                (__ubuf__ float *)gate.GetPhyAddr(),(__ubuf__ GateT *)raw.GetPhyAddr(),
                (__ubuf__ float *)alpha.GetPhyAddr(),uint16_t(64));
            CpSync<AscendC::HardEvent::V_S>();
            decay=alpha.GetValue(0);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Scan(uint32_t task) {
        uint32_t col=(task%4)*32,kind=(task/4)%2;
        uint32_t hv=p.headBegin+(task/8)%p.heads,j=task/(8*p.heads);
        uint32_t begin=j*p.chunks/p.segments,end=(j+1)*p.chunks/p.segments;
        auto state=CpUb<float>(32768),work=CpUb<float>(49152); auto raw=CpUb<bfloat16_t>(65536);
        if ASCEND_IS_AIV {
            CpDuplicate(state,0.0f,4096); CpSync<AscendC::HardEvent::V_S>();
            if(kind==0) for(uint32_t i=0;i<32;++i) state.SetValue((col+i)*32+i,1.0f);
            CpSync<AscendC::HardEvent::S_V>();
        }
        for(uint32_t c=begin;c<end;++c) {
            uint32_t token=p.bos+c*64;
            if ASCEND_IS_AIV { Split(state,4096,temp); Publish(); }
            if ASCEND_IS_AIC { CpCube(a.w+WOffset(hv,token)*2,temp,64,32,128,128,32,1,2,0,8192); }
            if ASCEND_IS_AIV {
                Receive(); float decay; LoadGate(hv,token,decay); 
                if(kind==1) {
                    auto u=CpGm<bfloat16_t>(a.u);
                    AscendC::DataCopyParams copy{64,2,6,0};
                    AscendC::DataCopy(raw,u[WOffset(hv,token)+col],copy);
                    CpSync<AscendC::HardEvent::MTE2_V>();
                    CpCast(work,raw,AscendC::RoundMode::CAST_NONE,2048);
                    CpSub(work,work,CpUb<float>(0),2048);
                } else CpMuls(work,CpUb<float>(0),-1.0f,2048);
                if(!p.useGk) for(uint32_t row=0;row<64;++row)
                    CpMuls(work[row*32],work[row*32],CpUb<float>(232448).GetValue(row),32);
                Split(work,2048,temp+16384); Publish(); 
            }
            if ASCEND_IS_AIC { CpCube<Catlass::layout::ColumnMajor>(a.k+KOffset(hv,token)*2,temp+16384,128,32,64,128,32,1,2,0,4096); }
            if ASCEND_IS_AIV {
                Receive(); float decay; LoadGate(hv,token,decay);
                if(p.useGk) for(uint32_t row=0;row<128;++row)
                    CpMuls(state[row*32],state[row*32],CpUb<float>(232448).GetValue(row),32);
                else CpMuls(state,state,decay,4096);
                CpAdd(state,state,CpUb<float>(0),4096);
            }
        }
        if ASCEND_IS_AIV {
            auto gm=CpGm<float>(scratch);
            uint64_t base=((uint64_t(j)*p.heads+hv-p.headBegin)*2+kind)*16384+col;
            CpSync<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopyParams copy{128,4,0,12}; AscendC::DataCopy(gm[base],state,copy);
            CpSync<AscendC::HardEvent::MTE3_V>();
        }
    }
    template<class T> __aicore__ inline void LoadInitial(uint32_t hv,uint32_t col) {
        auto state=CpUb<float>(32768); auto raw=CpUb<T>(65536),trans=CpUb<T>(98304);
        auto gm=CpGm<T>(a.initialState); uint64_t base=(uint64_t(p.sequence)*a.tiling.vNumHead+hv)*16384;
        if(p.stateVFirst) {
            AscendC::DataCopy(raw,gm[base+col*128],4096); CpSync<AscendC::HardEvent::MTE2_S>();
            for(uint32_t k=0;k<128;++k) for(uint32_t v=0;v<32;++v)
                trans.SetValue(k*32+v,raw.GetValue(v*128+k));
            CpSync<AscendC::HardEvent::S_V>();
        } else {
            AscendC::DataCopyParams copy{128,uint16_t(32*sizeof(T)/32),uint16_t(96*sizeof(T)/32),0};
            AscendC::DataCopy(trans,gm[base+col],copy); CpSync<AscendC::HardEvent::MTE2_V>();
        }
        if constexpr(std::is_same_v<T,float>) AscendC::DataCopy(state,trans,4096);
        else CpCast(state,trans,AscendC::RoundMode::CAST_NONE,4096);
    }
    __aicore__ inline void StoreInitial(uint32_t j,uint32_t hv,uint32_t col) {
        auto state=CpUb<float>(32768); auto converted=CpUb<StateT>(65536),trans=CpUb<StateT>(98304);
        if constexpr(std::is_same_v<StateT,float>) AscendC::DataCopy(converted,state,4096);
        else CpCast(converted,state,AscendC::RoundMode::CAST_RINT,4096);
        CpSync<AscendC::HardEvent::V_S>();
        auto gm=CpGm<StateT>(scratch+p.initOffset+((uint64_t(j)*p.heads+hv-p.headBegin)*65536));
        if(p.stateVFirst) {
            for(uint32_t v=0;v<32;++v) for(uint32_t k=0;k<128;++k)
                trans.SetValue(v*128+k,converted.GetValue(k*32+v));
            CpSync<AscendC::HardEvent::S_MTE3>(); AscendC::DataCopy(gm[col*128],trans,4096);
        } else {
            CpSync<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopyParams copy{128,uint16_t(32*sizeof(StateT)/32),0,uint16_t(96*sizeof(StateT)/32)};
            AscendC::DataCopy(gm[col],converted,copy);
        }
        CpSync<AscendC::HardEvent::MTE3_V>();
    }
    __aicore__ inline void Prefix(uint32_t task) {
        uint32_t hv=p.headBegin+task/4,col=(task%4)*32;
        auto state=CpUb<float>(32768),matrix=CpUb<float>(163840),right=CpUb<float>(49152);
        if ASCEND_IS_AIV {
            if(p.hasInitial) LoadInitial<StateT>(hv,col);
            else CpDuplicate(state,0.0f,4096);
        }
        for(uint32_t j=0;j<uint32_t(p.segments-1);++j) {
            uint64_t base=(uint64_t(j)*p.heads+hv-p.headBegin)*32768;
            if ASCEND_IS_AIV {
                AscendC::DataCopy(matrix,CpGm<float>(scratch)[base],16384);
                CpSync<AscendC::HardEvent::MTE2_V>();
                Split(matrix,16384,temp); Split(state,4096,temp+65536); Publish();
            }
            if ASCEND_IS_AIC { CpCube(temp,temp+65536,128,32,128,128,32,2,2,32768,8192); }
            if ASCEND_IS_AIV {
                Receive(); AscendC::DataCopyParams copy{128,4,12,0};
                AscendC::DataCopy(right,CpGm<float>(scratch)[base+16384+col],copy);
                CpSync<AscendC::HardEvent::MTE2_V>(); CpAdd(state,CpUb<float>(0),right,4096);
                StoreInitial(j,hv,col);
            }
        }
    }
    FwdHKernelArgs a; GM_ADDR scratch; GM_ADDR temp; FwdHCpPlan p; uint32_t core;
};
// Replay dispatch is defined below after the type-independent metadata reader.
template<class GateT,bool USE_GK,bool USE_EXP2,bool STATE_FP32,bool VF>
__aicore__ inline void CpReplayTyped(FwdHKernelArgs args,GM_ADDR scratch,const FwdHCpPlan &plan) {
    using Policy=FwdHCompilePolicy<USE_GK ? FwdHGateMode::KEY_GK : FwdHGateMode::SCALAR_G,
                                 USE_EXP2,STATE_FP32,false,false>;
    args.workspace=scratch;
    args.tiling.cpReplay=true; args.tiling.cpPlan=plan;
    args.tiling.cpInitial=scratch+plan.initOffset;
    args.tiling.vUpdateWorkspaceOffset=plan.guardOffset;
    args.tiling.kDecayWorkspaceOffset=plan.guardOffset+plan.aic*4*64*128*2;
    if ASCEND_IS_AIC {
        if(!args.tiling.useInitialState && !args.tiling.storeFinalState && args.tiling.seqlen<=64) return;
        ChunkFwdHCubeArch35<Policy,VF> cube; cube.Init(args); cube.Process();
    }
    if ASCEND_IS_AIV { ChunkFwdHVecArch35<GateT,Policy,VF> vec; vec.Init(args); vec.Process(); }
}
template<class GateT,bool GK,bool EX,bool FP,bool VF>
__aicore__ inline void CpTyped(FwdHKernelArgs args,GM_ADDR scratch,const FwdHCpPlan &p) {
    if(p.stage==3) CpReplayTyped<GateT,GK,EX,FP,VF>(args,scratch,p);
    else { FwdHCpScanPrefix<GateT,std::conditional_t<FP,float,bfloat16_t>> op(args,scratch,p); op.Process(); }
}
template<class GateT,bool GK,bool EX,bool FP>
__aicore__ inline void CpLayout(FwdHKernelArgs a,GM_ADDR w,const FwdHCpPlan &p) {
    if(p.stateVFirst) CpTyped<GateT,GK,EX,FP,true>(a,w,p); else CpTyped<GateT,GK,EX,FP,false>(a,w,p);
}
template<class GateT,bool GK,bool EX>
__aicore__ inline void CpState(FwdHKernelArgs a,GM_ADDR w,const FwdHCpPlan &p) {
    if(p.stateFp32) CpLayout<GateT,GK,EX,true>(a,w,p); else CpLayout<GateT,GK,EX,false>(a,w,p);
}
template<class GateT,bool GK>
__aicore__ inline void CpExp(FwdHKernelArgs a,GM_ADDR w,const FwdHCpPlan &p) {
    if(p.useExp2) CpState<GateT,GK,true>(a,w,p); else CpState<GateT,GK,false>(a,w,p);
}
template<class GateT>
__aicore__ inline void CpGate(FwdHKernelArgs a,GM_ADDR w,const FwdHCpPlan &p) {
    if(p.useGk) CpExp<GateT,true>(a,w,p); else CpExp<GateT,false>(a,w,p);
}
__aicore__ inline void RunFwdHCp(FwdHKernelArgs a,GM_ADDR w,const __gm__ int64_t *raw) {
    FwdHCpPlan p; auto *values=reinterpret_cast<int64_t *>(&p);
    for(uint32_t i=0;i<24;++i) values[i]=raw[i];
    if(p.gateFp32) CpGate<float>(a,w,p); else CpGate<bfloat16_t>(a,w,p);
}
}
