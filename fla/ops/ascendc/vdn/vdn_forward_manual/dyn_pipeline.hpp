#pragma once
#include "dyn_conv.hpp"
struct DynamicGeometry {
    int s,height,width,tile;
    float twiceScale,negativeScaleSquared;
};
__aicore__ inline void DynamicFeatures(Addresses g, DynamicGeometry shape,int first,int count) {
    const int s=shape.s,h=g.h;
    const int64_t row=int64_t(first)*h*s;
    auto beta=g.p[Beta]+row*2;
#if defined(__DAV_VEC__)
    const int workers=GetBlockNum()*GetSubBlockNum(),id=GetBlockIdx();
    if(g.conv){
        const int left=first>2?first-2:0;
        const int right=first+count+2<g.f?first+count+2:g.f;
        for(int v=0;v<2;++v){
            DynConv::Prepare(g,v,s,shape.height,shape.width,left,right-left);
            SyncAll<true>();
            if(v) JyValue(0,nullptr,nullptr,g.p[Panel],g.p[VTime],g.p[Value],beta,h,s,first-left,right-left,count,workers,1,1,id);
            else JyKey(0,nullptr,nullptr,g.p[Panel],g.p[KTime],g.p[Key],g.p[Key],h,s,first-left,right-left,count,workers,1,1,id);
            SyncAll<true>();
        }
    }else{
        JyKV(0,nullptr,nullptr,g.p[K]+row*256,g.p[V]+row*256,beta,g.p[Key],g.p[Value],count,h,s,workers,1,1,id);
    }
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Addresses local=g;local.f=count;local.p[Beta]=beta;
    Front::CastKeys(local,s);
#else
    VdnDynamic::Gram<bfloat16_t>(g.p[Value],g.p[Key],g.p[B16],count*h,s);
#endif
    SyncAll<false>();
#if defined(__DAV_CUBE__)
#ifdef VDN_FRONTEND
    if (g.p[GramAT] && count == (g.f-1)%shape.tile+1) {
        TextA::Run(g.p[WK32], g.p[K32], g.p[GramA], g.p[GramAT]);
    } else
#endif
    {
        VdnDynamic::Gram<float>(g.p[WK32],g.p[K32],g.p[GramA],count*h,s);
    }
#else
    Front::CastB(local);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    JyInitDynamic(0,nullptr,nullptr,g.p[GramA],g.p[NegativeMatrix],g.p[First],count*h,workers,1,1,id,shape.twiceScale,shape.negativeScaleSquared);
#endif
    SyncAll<false>();
}
#ifdef VDN_FRONTEND
__aicore__ inline void DynamicPrelude(Addresses g) {
    Prelude::CastAlphaInputs(g);
#if defined(__DAV_CUBE__)
    VdnDynamic::Matrix<float,false,true>(g.extra[0],g.extra[1],g.p[Trans],1,g.f,128,g.width);
#endif
    SyncAll<false>();
#if defined(__DAV_CUBE__)
    VdnDynamic::Matrix<float,false,true>(g.p[Trans],g.extra[2],g.p[Prefix],1,g.f,g.h*128,128);
#endif
    SyncAll<false>();
#if defined(__DAV_VEC__)
    Prelude::Gate(g,g.p[Prefix]);
#endif
    SyncAll<false>();
    for(int head=0;g.length && head<g.h;++head){
        Addresses t=g;t.h=1;t.f=1;
        t.extra[5]+=int64_t(head)*g.textStride[1]*2;
        t.extra[6]+=int64_t(head)*g.textStride[3]*2;
        t.extra[7]+=int64_t(head)*g.textStride[4]*2;
        t.p[Y]=g.p[Packed];
#if defined(__DAV_VEC__)
        const auto k=Prelude::PackText(t,5,0,t.p[Query]);
        const auto v=Prelude::PackText(t,6,2,t.p[WK32]);
        t.p[Beta]=Prelude::PackBeta(t);
        SyncAll<true>();
        JyKV(0,nullptr,nullptr,k,v,t.p[Beta],t.p[Key],t.p[Value],1,1,t.length,GetBlockNum()*GetSubBlockNum(),1,1,GetBlockIdx());
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        Front::CastKeys(t,t.length);
#else
        VdnDynamic::Gram<bfloat16_t>(t.p[Value],t.p[Key],t.p[B16],1,t.length);
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        VdnDynamic::Gram<float>(t.p[WK32],t.p[K32],t.p[GramA],1,t.length);
#else
        Front::CastB(t);t.seed=0;Front::SeedBanks(t);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        JyInit(0,nullptr,nullptr,t.p[GramA],t.p[NegativeMatrix],t.p[First],1,GetBlockNum()*GetSubBlockNum(),1,1,GetBlockIdx());
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        if(GetBlockIdx()==0){
            GlobalTensor<float> eye,x;eye.SetGlobalBuffer((__gm__ float*)t.p[Eye]);x.SetGlobalBuffer((__gm__ float*)t.p[First]);
            LocalTensor<float> u(TPosition::VECCALC,0,16384);DataCopy(u,eye,16384);PipeBarrier<PIPE_ALL>();
            Muls(u,u,t.textScale,16384);PipeBarrier<PIPE_ALL>();DataCopy(x,u,16384);PipeBarrier<PIPE_ALL>();
        }
#endif
        SyncAll<false>();
        JyShallowNewton::Params p{t.p[NegativeMatrix],t.p[First],t.p[TwoEye],t.p[Work],t.p[Inv],nullptr,nullptr,1,(uint32_t)t.textSteps,0.f};
        JyShallowNewton::RunFour(p);SyncAll<false>();
        if(t.length>4096) VdnDynamic::Refine(t.p[NegativeMatrix],t.p[Inv],t.p[Work],t.p[GramA],1);
#if defined(__DAV_CUBE__)
        VdnDynamic::Matrix<float,false,false>(t.p[B32],t.p[Inv],t.p[Trans],1,128,128,128);
        if(t.length>4096) VdnDynamic::Matrix<float,false,false>(t.p[B32],t.p[GramA],t.p[First],1,128,128,128);
#endif
        SyncAll<false>();
#if defined(__DAV_VEC__)
        GlobalTensor<float> hi,lo,dest;hi.SetGlobalBuffer((__gm__ float*)t.p[Trans]);lo.SetGlobalBuffer((__gm__ float*)t.p[First]);dest.SetGlobalBuffer((__gm__ float*)g.p[Seed]+head*16384);
        LocalTensor<float> u(TPosition::VECCALC,0,2048);
        for(int off=GetBlockIdx()*1024;off<16384;off+=GetBlockNum()*GetSubBlockNum()*1024){
            DataCopy(u,hi[off],1024);PipeBarrier<PIPE_ALL>();
            if(t.length>4096){DataCopy(u[1024],lo[off],1024);PipeBarrier<PIPE_ALL>();Add(u,u,u[1024],1024);PipeBarrier<PIPE_V>();}
            Muls(u,u,0.5f,1024);PipeBarrier<PIPE_ALL>();DataCopy(dest[off],u,1024);PipeBarrier<PIPE_ALL>();
        }
#endif
        SyncAll<false>();
    }
}
#endif
template<bool frontend>
__global__ __aicore__ __mix__(1,2) void VdnDynamicForward(Addresses g,DynamicGeometry shape){
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef VDN_FRONTEND
    if constexpr(frontend) DynamicPrelude(g);
#endif
#if defined(__DAV_VEC__)
    Front::SeedBanks(g);
#endif
    SyncAll<false>();
    for(int start=0;start<g.f;start+=shape.tile){
        const int count=shape.tile<g.f-start?shape.tile:g.f-start;
        DynamicFeatures(g,shape,start,count);
        const int64_t j=int64_t(start)*g.h;
        Addresses t=g;t.f=count;t.p[Alpha]+=j*128*4;
        t.p[Trans]+=j*16384*4;t.p[Prefix]+=j*16384*4;t.p[Suffix]+=j*16384*4;
        FactorTile<true>(t,shape.s);
    }
    int frames=g.f,heads=g.h;
    auto prefix=g.p[Prefix],suffix=g.p[Suffix],bounds=g.p[Bounds],logs=g.p[Logs];
#if defined(__DAV_CUBE__)
    VdnScanTilingData scan{frames,heads};
    Vdn::Scan<128>((__gm__ float*)g.p[Trans],(__gm__ float*)prefix,(__gm__ float*)suffix,scan);
#else
    LogPrefix(g);
#endif

    SyncAll<false>();
    for(int first=0;first<frames;first+=shape.tile){
        const int count=shape.tile<frames-first?shape.tile:frames-first;
        const int64_t bytes=int64_t(first)*heads*shape.s*256;
#if defined(__DAV_VEC__)
        VdnBridgeKernel::VdnBridgeTilingData bt{frames,heads,first,count};
        VdnBridgeKernel::Gather<bfloat16_t>(prefix,suffix,bounds,logs,g.p[State],bt);
        PipeBarrier<PIPE_ALL>();
        JyQuery(0,nullptr,nullptr,g.p[Q]+bytes,g.p[Query],count,heads,shape.s,GetBlockNum()*GetSubBlockNum(),1,1,GetBlockIdx());
#endif
        SyncAll<false>();
#if defined(__DAV_CUBE__)
        JyReadout::Project<bfloat16_t>(g.p[Query],g.p[State],g.p[Y]+bytes,count*heads,shape.s);
#endif
        SyncAll<false>();
    }
}
extern "C" void vdn_dynamic_forward(void** buf,void** ext,int f,int h,int tile,int steps,int conv,int seed,
        int gh,int gw,float twiceScale,float negativeScaleSquared,int width,int length,int textSteps,float textScale,
        aclrtStream stream,int cores,const int* strides,int alphaBf16) {
    Addresses g{};
    for(int i=0;i<BufferCount;++i) g.p[i]=(GM_ADDR)buf[i];
    g.f=f;g.h=h;g.steps=steps;g.conv=conv;g.seed=seed;g.width=width;g.length=length;g.textSteps=textSteps;g.textScale=textScale;
    DynamicGeometry shape{gh*gw,gh,gw,tile,twiceScale,negativeScaleSquared};
#ifdef VDN_FRONTEND
    if(ext){
        for(int j=0;j<11;++j) g.extra[j]=(GM_ADDR)ext[j];
        for(int j=0;j<6;++j) g.textStride[j]=strides[j];
        g.alphaBf16=alphaBf16;
        VdnDynamicForward<true><<<cores,nullptr,stream>>>(g,shape);
        return;
    }
#endif
    VdnDynamicForward<false><<<cores,nullptr,stream>>>(g,shape);
}
