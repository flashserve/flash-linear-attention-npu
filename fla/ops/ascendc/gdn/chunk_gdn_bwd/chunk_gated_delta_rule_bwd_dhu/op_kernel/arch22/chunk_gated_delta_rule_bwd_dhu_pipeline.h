// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#if __has_include("../../../../../kda/chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/dhu_work.h")
#include "../../../../../kda/chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/dhu_work.h"
#include "../../../../../kda/chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/dhu_kv256.h"
#else
#include "../../../chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/dhu_work.h"
#include "../../../chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/dhu_kv256.h"
#endif
namespace GDN::Arch22 {
template<class GradT>
__aicore__ inline void RunPipelineDhu(const GeneralDhuBuffers &b,GM_ADDR cu,GM_ADDR workspace,
                                     const GDN::ChunkGatedDeltaRuleBwdDhuTilingData &t) {
    using namespace AscendC;using namespace KDA::Arch22::Pipeline64;
    const auto &l=t.pipeline;uint32_t block=GetBlockIdx();if ASCEND_IS_AIV {block/=2;}
    const bool fastKv256=(t.K==256 && t.V==256 && (t.vecRow==32 || t.vecRow==64 || t.vecRow==128));
    const uint32_t sliceW=fastKv256?static_cast<uint32_t>(t.vecRow):64U;
    const uint32_t slices=(t.V+sliceW-1)/sliceW;
    GlobalTensor<int64_t> cuMeta;
    if(t.isVariable)cuMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cu));
    if(fastKv256) {
        if ASCEND_IS_AIV {
            TPipe pipe;
            TBuf<TPosition::VECCALC> stateBuf, tmp1Buf, tmp2Buf, rawBuf, decayBuf, brcbBuf;
            pipe.InitBuffer(stateBuf, 256 * 64 * 4);
            pipe.InitBuffer(tmp1Buf, 64 * 64 * 4);
            pipe.InitBuffer(tmp2Buf, 64 * 64 * 4);
            pipe.InitBuffer(rawBuf, 64 * 64 * 4);
            pipe.InitBuffer(decayBuf, 256 * 4);
            pipe.InitBuffer(brcbBuf, 256 * 8 * 4);
            const event_t evMte2V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
            const event_t evVMte2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
            const event_t evVMte3 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
            const event_t evMte3V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
            const event_t evMte3Mte2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_MTE2>());
            for(uint64_t task=block;task<uint64_t(t.taskNum);task+=l.blocks) {
                const uint32_t tile=task%slices,head=(task/slices)%t.HV,seq=task/(slices*t.HV);
                uint64_t begin=0,end=t.T,first=uint64_t(seq)*t.chunkNumForT;
                if(t.isVariable) {
                    begin=static_cast<uint64_t>(cuMeta.GetValue(seq));
                    end=static_cast<uint64_t>(cuMeta.GetValue(seq+1));
                    first=0;
                    for(uint32_t s=0;s<seq;++s) {
                        const uint64_t a=static_cast<uint64_t>(cuMeta.GetValue(s));
                        const uint64_t z=static_cast<uint64_t>(cuMeta.GetValue(s+1));
                        first+=(z-a+63)/64;
                    }
                }
                const uint64_t token=(uint64_t(t.isVariable?0:seq)*t.HV+head)*t.T+begin;
                const uint64_t so=(uint64_t(seq)*t.HV+head)*t.K*t.V;
                const uint64_t snapshot=(first*t.HV+head)*t.K*t.V;
                const uint32_t start=tile*sliceW,count=t.V-start<sliceW?t.V-start:sliceW;
                DhuSequence x{{reinterpret_cast<uint64_t>(b.qg)+token*t.K*4,l.k,1},
                    {reinterpret_cast<uint64_t>(b.kg)+token*t.K*4,l.k,1},
                    {reinterpret_cast<uint64_t>(b.w)+token*t.K*4,l.k,1},
                    {reinterpret_cast<uint64_t>(b.gk)+token*t.K*4,l.k,1},
                    {reinterpret_cast<uint64_t>(b.dO)+token*t.V*sizeof(GradT),l.v,1},
                    {reinterpret_cast<uint64_t>(b.dvLocal)+token*t.V*4,l.v,1},
                    {reinterpret_cast<uint64_t>(b.dv)+token*t.V*4,l.v,1},
                    b.dht?reinterpret_cast<uint64_t>(b.dht)+so*4:0,
                    b.dh0?reinterpret_cast<uint64_t>(b.dh0)+so*4:0,
                    reinterpret_cast<uint64_t>(b.dh)+snapshot*4,uint64_t(t.HV)*t.K*t.V*4,
                    uint32_t(end-begin),start,count,t.scale,bool(t.useExp2)};
                RunDhuKv256<GradT>(workspace+uint64_t(block)*l.groupBytes,l,x,&pipe,nullptr,
                    stateBuf.Get<float>(),tmp1Buf.Get<float>(),tmp2Buf.Get<float>(),
                    rawBuf.Get<float>(),decayBuf.Get<float>(),brcbBuf.Get<float>(),
                    evMte2V,evVMte2,evVMte3,evMte3V,evMte3Mte2);
            }
            pipe.ReleaseEventID<HardEvent::MTE2_V>(evMte2V);
            pipe.ReleaseEventID<HardEvent::V_MTE2>(evVMte2);
            pipe.ReleaseEventID<HardEvent::V_MTE3>(evVMte3);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(evMte3V);
            pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(evMte3Mte2);
        }
        if ASCEND_IS_AIC {
            FastCube cube;
            cube.Init();
            for(uint64_t task=block;task<uint64_t(t.taskNum);task+=l.blocks) {
                const uint32_t tile=task%slices,head=(task/slices)%t.HV,seq=task/(slices*t.HV);
                uint64_t begin=0,end=t.T,first=uint64_t(seq)*t.chunkNumForT;
                if(t.isVariable) {
                    begin=static_cast<uint64_t>(cuMeta.GetValue(seq));
                    end=static_cast<uint64_t>(cuMeta.GetValue(seq+1));
                    first=0;
                    for(uint32_t s=0;s<seq;++s) {
                        const uint64_t a=static_cast<uint64_t>(cuMeta.GetValue(s));
                        const uint64_t z=static_cast<uint64_t>(cuMeta.GetValue(s+1));
                        first+=(z-a+63)/64;
                    }
                }
                const uint64_t token=(uint64_t(t.isVariable?0:seq)*t.HV+head)*t.T+begin;
                const uint64_t so=(uint64_t(seq)*t.HV+head)*t.K*t.V;
                const uint64_t snapshot=(first*t.HV+head)*t.K*t.V;
                const uint32_t start=tile*sliceW,count=t.V-start<sliceW?t.V-start:sliceW;
                DhuSequence x{{reinterpret_cast<uint64_t>(b.qg)+token*t.K*4,l.k,1},
                    {reinterpret_cast<uint64_t>(b.kg)+token*t.K*4,l.k,1},
                    {reinterpret_cast<uint64_t>(b.w)+token*t.K*4,l.k,1},
                    {reinterpret_cast<uint64_t>(b.gk)+token*t.K*4,l.k,1},
                    {reinterpret_cast<uint64_t>(b.dO)+token*t.V*sizeof(GradT),l.v,1},
                    {reinterpret_cast<uint64_t>(b.dvLocal)+token*t.V*4,l.v,1},
                    {reinterpret_cast<uint64_t>(b.dv)+token*t.V*4,l.v,1},
                    b.dht?reinterpret_cast<uint64_t>(b.dht)+so*4:0,
                    b.dh0?reinterpret_cast<uint64_t>(b.dh0)+so*4:0,
                    reinterpret_cast<uint64_t>(b.dh)+snapshot*4,uint64_t(t.HV)*t.K*t.V*4,
                    uint32_t(end-begin),start,count,t.scale,bool(t.useExp2)};
                RunDhuKv256<GradT>(workspace+uint64_t(block)*l.groupBytes,l,x,nullptr,&cube,
                    LocalTensor<float>{},LocalTensor<float>{},LocalTensor<float>{},
                    LocalTensor<float>{},LocalTensor<float>{},LocalTensor<float>{},
                    EVENT_ID0,EVENT_ID0,EVENT_ID0,EVENT_ID0,EVENT_ID0);
            }
            cube.End();
        }
        return;
    }
    for(uint64_t task=block;task<uint64_t(t.taskNum);task+=l.blocks) {
        const uint32_t tile=task%slices,head=(task/slices)%t.HV,seq=task/(slices*t.HV);
        uint64_t begin=0,end=t.T,first=uint64_t(seq)*t.chunkNumForT;
        if(t.isVariable) {
            begin=static_cast<uint64_t>(cuMeta.GetValue(seq));
            end=static_cast<uint64_t>(cuMeta.GetValue(seq+1));
            first=0;
            for(uint32_t s=0;s<seq;++s) {
                const uint64_t a=static_cast<uint64_t>(cuMeta.GetValue(s));
                const uint64_t z=static_cast<uint64_t>(cuMeta.GetValue(s+1));
                first+=(z-a+63)/64;
            }
        }
        const uint64_t token=(uint64_t(t.isVariable?0:seq)*t.HV+head)*t.T+begin;
        const uint64_t so=(uint64_t(seq)*t.HV+head)*t.K*t.V;
        const uint64_t snapshot=(first*t.HV+head)*t.K*t.V;
        const uint32_t start=tile*sliceW,count=t.V-start<sliceW?t.V-start:sliceW;
        DhuSequence x{{reinterpret_cast<uint64_t>(b.qg)+token*t.K*4,l.k,1},
            {reinterpret_cast<uint64_t>(b.kg)+token*t.K*4,l.k,1},
            {reinterpret_cast<uint64_t>(b.w)+token*t.K*4,l.k,1},
            {reinterpret_cast<uint64_t>(b.gk)+token*t.K*4,l.k,1},
            {reinterpret_cast<uint64_t>(b.dO)+token*t.V*sizeof(GradT),l.v,1},
            {reinterpret_cast<uint64_t>(b.dvLocal)+token*t.V*4,l.v,1},
            {reinterpret_cast<uint64_t>(b.dv)+token*t.V*4,l.v,1},
            b.dht?reinterpret_cast<uint64_t>(b.dht)+so*4:0,
            b.dh0?reinterpret_cast<uint64_t>(b.dh0)+so*4:0,
            reinterpret_cast<uint64_t>(b.dh)+snapshot*4,uint64_t(t.HV)*t.K*t.V*4,
            uint32_t(end-begin),start,count,t.scale,bool(t.useExp2)};
        RunDhuSequence<GradT>(workspace+uint64_t(block)*l.groupBytes,l,x);
    }
}
} // namespace GDN::Arch22
