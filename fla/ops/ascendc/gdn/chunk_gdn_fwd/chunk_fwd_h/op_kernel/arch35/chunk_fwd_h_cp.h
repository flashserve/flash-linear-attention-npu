#pragma once
#include "../chunk_fwd_h_cp_plan.h"
#include "chunk_fwd_h_cube.h"
#include "chunk_fwd_h_vec.h"

namespace GDN {
template<AscendC::HardEvent EVENT> __aicore__ inline void CpSync() {
    AscendC::SetFlag<EVENT>(0); AscendC::WaitFlag<EVENT>(0);
}
template<class Element> __aicore__ inline AscendC::LocalTensor<Element> CpUb(uint32_t offset) {
    return AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC,0,248*1024)[offset].template ReinterpretCast<Element>();
}
template<class Element> __aicore__ inline AscendC::GlobalTensor<Element> CpGm(GM_ADDR address) {
    AscendC::GlobalTensor<Element> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(address));
    tensor.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    return tensor;
}
__simd_vf__ inline void CpSplitVf(__ubuf__ float *source,__ubuf__ bfloat16_t *high,
    __ubuf__ bfloat16_t *low,uint16_t blocks) {
    MaskReg mask16=CreateMask<bfloat16_t,MaskPattern::ALL>();
    MaskReg mask32=CreateMask<float,MaskPattern::ALL>();
    for(uint16_t block=0;block<blocks;++block) {
        RegTensor<float> source0,source1,rounded0,rounded1;
        RegTensor<bfloat16_t> highReg,lowReg;
        FwdHLoadFloatPair(source0,source1,source+block*128);
        CastFloat2Half<bfloat16_t>(highReg,source0,source1,mask32);
        StoreAlign(high+block*128,highReg,mask16);
        CastHalf2Float<bfloat16_t>(rounded0,rounded1,highReg,mask16);
        Sub(source0,source0,rounded0,mask32); Sub(source1,source1,rounded1,mask32);
        CastFloat2Half<bfloat16_t>(lowReg,source0,source1,mask32);
        StoreAlign(low+block*128,lowReg,mask16);
    }
}
template<class Element,bool LOAD>
__simd_vf__ inline void CpConvertTileVf(__ubuf__ float *state,__ubuf__ Element *raw) {
    MaskReg mask16=CreateMask<bfloat16_t,MaskPattern::ALL>();
    MaskReg mask32=CreateMask<float,MaskPattern::ALL>();
    for(uint16_t block=0;block<32;++block) {
        RegTensor<float> value0,value1;
        if constexpr(LOAD) {
            if constexpr(std::is_same_v<Element,float>) FwdHLoadFloatPair(value0,value1,raw+block*128);
            else FwdHLoadAsFloat<Element>(value0,value1,raw+block*128,mask16);
            FwdHStoreFloatPair(state+block*128,value0,value1,mask32);
        } else {
            FwdHLoadFloatPair(value0,value1,state+block*128);
            if constexpr(std::is_same_v<Element,float>) FwdHStoreFloatPair(raw+block*128,value0,value1,mask32);
            else FwdHStoreBf16(raw+block*128,value0,value1,mask32,mask16);
        }
    }
}
__simd_vf__ inline void CpAddTileVf(__ubuf__ float *state,__ubuf__ float *product,__ubuf__ float *response) {
    MaskReg mask=CreateMask<float,MaskPattern::ALL>();
    for(uint16_t block=0;block<32;++block) {
        RegTensor<float> product0,product1,response0,response1;
        FwdHLoadFloatPair(product0,product1,product+block*128);
        FwdHLoadFloatPair(response0,response1,response+block*128);
        Add(product0,product0,response0,mask); Add(product1,product1,response1,mask);
        FwdHStoreFloatPair(state+block*128,product0,product1,mask);
    }
}
__aicore__ inline void CpCube(GM_ADDR left,GM_ADDR right,uint32_t rows,uint32_t columns,
    uint32_t inner,uint32_t leadingLeft,uint32_t leadingRight,uint32_t strideLeft,uint32_t strideRight) {
    using Arch=Catlass::Arch::Ascend950;
    using Layout=Catlass::layout::RowMajor;
    using Tile=Common::Tile::PackedTileCopyTlaToUB<Arch,bfloat16_t,Layout,bfloat16_t,Layout,float,Layout>;
    using Mmad=Catlass::Gemm::Tile::TileMmadTla<Arch,bfloat16_t,typename Tile::LayoutTagL1A>;
    auto l1=AscendC::LocalTensor<uint8_t>(AscendC::TPosition::A1,0,Arch::L1_SIZE);
    auto l0a=AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A2,0,32768);
    auto l0b=AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::B2,0,32768);
    auto l0c=AscendC::LocalTensor<float>(AscendC::TPosition::CO1,0,16384);
    auto tensorA=tla::MakeTensor(l0a,tla::MakeLayout<bfloat16_t,typename Tile::LayoutTagL0A>(rows,inner),Catlass::Arch::PositionL0A{});
    auto tensorB=tla::MakeTensor(l0b,tla::MakeLayout<bfloat16_t,typename Tile::LayoutTagL0B>(inner,columns),Catlass::Arch::PositionL0B{});
    auto tensorC=tla::MakeTensor(l0c,tla::MakeLayoutL0C(rows,columns),Catlass::Arch::PositionL0C{});
    auto localA=tla::MakeTensor(l1.template ReinterpretCast<bfloat16_t>(),tla::MakeLayout<bfloat16_t,typename Tile::LayoutTagL1A>(rows,inner),Catlass::Arch::PositionL1{});
    auto localB=tla::MakeTensor(l1[65536].template ReinterpretCast<bfloat16_t>(),tla::MakeLayout<bfloat16_t,typename Tile::LayoutTagL1B>(inner,columns),Catlass::Arch::PositionL1{});
    AscendC::CrossCoreWaitFlag<0x4,PIPE_MTE2>(4);
    for(uint32_t partLeft=0;partLeft<2;++partLeft) for(uint32_t partRight=0;partRight<2;++partRight) {
        auto globalA=tla::MakeTensor(CpGm<bfloat16_t>(left+partLeft*strideLeft),tla::MakeLayout<bfloat16_t,Layout>(rows,leadingLeft),Catlass::Arch::PositionGM{});
        auto globalB=tla::MakeTensor(CpGm<bfloat16_t>(right+partRight*strideRight),tla::MakeLayout<bfloat16_t,Layout>(inner,leadingRight),Catlass::Arch::PositionGM{});
        auto tileA=tla::GetTile(globalA,tla::MakeCoord(0,0),tla::MakeShape(rows,inner));
        auto tileB=tla::GetTile(globalB,tla::MakeCoord(0,0),tla::MakeShape(inner,columns));
        typename Tile::template CopyGmToL1A<decltype(tileA)> loadA;
        typename Tile::template CopyGmToL1B<decltype(tileB)> loadB;
        loadA(localA,tileA); loadB(localB,tileB); CpSync<AscendC::HardEvent::MTE2_MTE1>();
        typename Tile::CopyL1ToL0A load0A; typename Tile::CopyL1ToL0B load0B;
        load0A(tensorA,tla::GetTile(localA,tla::MakeCoord(0,0),tla::MakeShape(rows,inner)));
        load0B(tensorB,tla::GetTile(localB,tla::MakeCoord(0,0),tla::MakeShape(inner,columns)));
        CpSync<AscendC::HardEvent::MTE1_M>();
        Mmad multiply; multiply(tensorC,tensorA,tensorB,partLeft==0 && partRight==0,0);
        CpSync<AscendC::HardEvent::M_MTE1>(); CpSync<AscendC::HardEvent::MTE1_MTE2>();
    }
    CpSync<AscendC::HardEvent::M_FIX>();
    auto destination=tla::MakeTensor(CpUb<float>(0),tla::MakeLayout<float,Layout>(rows,columns),Catlass::Arch::PositionUB{});
    auto destinationTile=tla::GetTile(destination,tla::MakeCoord(0,0),tla::MakeShape(rows,columns));
    typename Tile::template CopyL0CToDst<decltype(destinationTile)> store;
    store(destinationTile,tensorC,0,0);
    AscendC::CrossCoreSetFlag<0x4,PIPE_FIX>(0); CpSync<AscendC::HardEvent::FIX_M>();
}
template<class StateT>
class FwdHCpPrefix {
public:
    __aicore__ inline FwdHCpPrefix(GM_ADDR scratch,const FwdHCpPlan &plan) : scratch_(scratch),plan_(plan) {}
    __aicore__ inline void Process() {
        uint32_t core=AscendC::GetBlockIdx();
        if ASCEND_IS_AIV {
            if(AscendC::GetSubBlockIdx()!=0) return;
            core/=AscendC::GetSubBlockNum();
        }
        const uint32_t cores=AscendC::GetBlockNum(),tasks=plan_.heads*4;
        temporary_=scratch_+plan_.guardOffset+core*131072;
        for(uint32_t task=core*tasks/cores;task<(core+1)*tasks/cores;++task) Prefix(task);
        if ASCEND_IS_AIV { CpSync<AscendC::HardEvent::MTE3_S>(); }
    }
private:
    __aicore__ inline void Split(AscendC::LocalTensor<float> source,uint32_t elements,GM_ADDR target) {
        auto high=CpUb<bfloat16_t>(98304),low=CpUb<bfloat16_t>(131072);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::VF_CALL<CpSplitVf>((__ubuf__ float *)source.GetPhyAddr(),(__ubuf__ bfloat16_t *)high.GetPhyAddr(),
            (__ubuf__ bfloat16_t *)low.GetPhyAddr(),uint16_t(elements/128));
        CpSync<AscendC::HardEvent::V_MTE3>();
        auto global=CpGm<bfloat16_t>(target);
        AscendC::DataCopy(global,high,elements); AscendC::DataCopy(global[elements],low,elements);
        CpSync<AscendC::HardEvent::MTE3_V>();
    }
    template<class Element>
    __aicore__ inline void LoadTile(AscendC::LocalTensor<Element> local,GM_ADDR address,uint32_t column) {
        CpSync<AscendC::HardEvent::V_MTE2>();
        CpSync<AscendC::HardEvent::MTE3_MTE2>();
        auto global=CpGm<Element>(address);
        if(plan_.stateVFirst) AscendC::DataCopy(local,global[column*128],4096);
        else {
            AscendC::DataCopyParams copy{128,uint16_t(32*sizeof(Element)/32),uint16_t(96*sizeof(Element)/32),0};
            AscendC::DataCopy(local,global[column],copy);
        }
        CpSync<AscendC::HardEvent::MTE2_V>();
    }
    __aicore__ inline void StoreSeed(uint32_t segment,uint32_t head,uint32_t column) {
        auto raw=CpUb<StateT>(65536);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::VF_CALL<CpConvertTileVf<StateT,false>>((__ubuf__ float *)CpUb<float>(32768).GetPhyAddr(),(__ubuf__ StateT *)raw.GetPhyAddr());
        CpSync<AscendC::HardEvent::V_MTE3>();
        auto global=CpGm<StateT>(scratch_+plan_.initOffset+(uint64_t(segment)*plan_.heads+head)*65536);
        if(plan_.stateVFirst) AscendC::DataCopy(global[column*128],raw,4096);
        else {
            AscendC::DataCopyParams copy{128,uint16_t(32*sizeof(StateT)/32),0,uint16_t(96*sizeof(StateT)/32)};
            AscendC::DataCopy(global[column],raw,copy);
        }
        CpSync<AscendC::HardEvent::MTE3_V>();
        CpSync<AscendC::HardEvent::MTE3_S>();
    }
    __aicore__ inline void Prefix(uint32_t task) {
        const uint32_t head=task/4,column=(task%4)*32;
        auto state=CpUb<float>(32768),matrix=CpUb<float>(163840),response=CpUb<float>(49152);
        if ASCEND_IS_AIV {
            auto raw=CpUb<StateT>(65536);
            LoadTile(raw,scratch_+plan_.initOffset+uint64_t(head)*65536,column);
            AscendC::VF_CALL<CpConvertTileVf<StateT,true>>((__ubuf__ float *)state.GetPhyAddr(),(__ubuf__ StateT *)raw.GetPhyAddr());
        }
        for(uint32_t segment=1;segment+1<uint32_t(plan_.segments);++segment) {
            const uint64_t base=(uint64_t(segment-1)*plan_.heads+head)*131072;
            if ASCEND_IS_AIV {
                CpSync<AscendC::HardEvent::V_MTE2>();
                AscendC::DataCopy(matrix,CpGm<float>(scratch_+base),16384); CpSync<AscendC::HardEvent::MTE2_V>();
                Split(matrix,16384,temporary_); Split(state,4096,temporary_+65536);
                AscendC::CrossCoreSetFlag<0x4,PIPE_MTE3>(4);
            }
            if ASCEND_IS_AIC {
                if(plan_.stateVFirst) CpCube(temporary_+65536,temporary_,32,128,128,128,128,8192,32768);
                else CpCube(temporary_,temporary_+65536,128,32,128,128,32,32768,8192);
            }
            if ASCEND_IS_AIV {
                AscendC::CrossCoreWaitFlag<0x4,PIPE_V>(0);
                LoadTile(response,scratch_+base+65536,column);
                AscendC::VF_CALL<CpAddTileVf>((__ubuf__ float *)state.GetPhyAddr(),(__ubuf__ float *)CpUb<float>(0).GetPhyAddr(),(__ubuf__ float *)response.GetPhyAddr());
                StoreSeed(segment,head,column);
            }
        }
    }
    GM_ADDR scratch_;
    GM_ADDR temporary_;
    FwdHCpPlan plan_;
};
template<class GateT,bool GK,bool EX,bool FP,bool VF>
__aicore__ inline void CpRecur(FwdHKernelArgs args,GM_ADDR scratch,const FwdHCpPlan &plan) {
    using Policy=FwdHCompilePolicy<GK ? FwdHGateMode::KEY_GK : FwdHGateMode::SCALAR_G,EX,FP,false,false>;
    args.workspace=scratch; args.tiling.cpReplay=true; args.tiling.cpPlan=plan;
    args.tiling.cpInitial=scratch+plan.initOffset;
    args.tiling.vUpdateWorkspaceOffset=plan.guardOffset;
    args.tiling.kDecayWorkspaceOffset=plan.guardOffset+plan.aic*4*64*128*2;
    if(plan.stage==1) args.tiling.storeFinalState=true;
    if ASCEND_IS_AIC {
        if(!args.tiling.useInitialState && !args.tiling.storeFinalState && args.tiling.seqlen<=64) return;
        ChunkFwdHCubeArch35<Policy,VF> cube; cube.Init(args); cube.Process();
    }
    if ASCEND_IS_AIV { ChunkFwdHVecArch35<GateT,Policy,VF> vector; vector.Init(args); vector.Process(); }
}
template<class GateT,bool GK,bool EX,bool FP,bool VF>
__aicore__ inline void CpTyped(FwdHKernelArgs args,GM_ADDR scratch,const FwdHCpPlan &plan) {
    if(plan.stage==2) {
        FwdHCpPrefix<std::conditional_t<FP,float,bfloat16_t>> prefix(scratch,plan); prefix.Process();
    } else CpRecur<GateT,GK,EX,FP,VF>(args,scratch,plan);
}
template<class GateT,bool GK,bool EX,bool FP>
__aicore__ inline void CpLayout(FwdHKernelArgs args,GM_ADDR scratch,const FwdHCpPlan &plan) {
    if(plan.stateVFirst) CpTyped<GateT,GK,EX,FP,true>(args,scratch,plan);
    else CpTyped<GateT,GK,EX,FP,false>(args,scratch,plan);
}
template<class GateT,bool GK,bool EX>
__aicore__ inline void CpState(FwdHKernelArgs args,GM_ADDR scratch,const FwdHCpPlan &plan) {
    if(plan.stateFp32) CpLayout<GateT,GK,EX,true>(args,scratch,plan);
    else CpLayout<GateT,GK,EX,false>(args,scratch,plan);
}
template<class GateT,bool GK>
__aicore__ inline void CpExp(FwdHKernelArgs args,GM_ADDR scratch,const FwdHCpPlan &plan) {
    if(plan.useExp2) CpState<GateT,GK,true>(args,scratch,plan);
    else CpState<GateT,GK,false>(args,scratch,plan);
}
template<class GateT>
__aicore__ inline void CpGate(FwdHKernelArgs args,GM_ADDR scratch,const FwdHCpPlan &plan) {
    if(plan.useGk) CpExp<GateT,true>(args,scratch,plan); else CpExp<GateT,false>(args,scratch,plan);
}
__aicore__ inline void RunFwdHCp(FwdHKernelArgs args,GM_ADDR scratch,const __gm__ int64_t *raw) {
    FwdHCpPlan plan;
    auto *values=reinterpret_cast<int64_t *>(&plan);
    for(uint32_t index=0;index<FWD_H_CP_PLAN_WORDS;++index) values[index]=raw[index];
    if(plan.stage==1) {
        uint32_t core=AscendC::GetBlockIdx();
        if ASCEND_IS_AIV { core/=AscendC::GetSubBlockNum(); }
        const auto work=FwdHCpResolveWork(plan,core,AscendC::GetBlockNum(),false);
        if(work.segment>0) plan.stateFp32=1;
    }
    if(plan.gateFp32) CpGate<float>(args,scratch,plan); else CpGate<bfloat16_t>(args,scratch,plan);
}
}
