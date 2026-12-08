#pragma once
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cmath>
#include <limits>
#include "securec.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/flashgdn_fwd_tiling_data.h"
#include "../../chunk_gdn_fwd/chunk_fwd_o/op_host/chunk_fwd_o_tiling_processor.h"
#include "../../chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling_processor.h"
#include "../../chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_kernel/arch22/chunk_gated_delta_rule_fwd_prepare_standalone_tiling.h"

namespace optiling {
namespace flashgdn_detail {
using FlashGdn::FlashGdnFwdTilingData;
constexpr uint64_t kBudget = 200000000; // 含系统区，字节
using GdnUnifiedPrepare::StandaloneMul;

inline bool PlanWindow(FlashGdnFwdTilingData &t, uint64_t sys, float scale, const char *name)
{
    const int64_t w=t.windowTokens, s=t.slots;
    // 两个整除关系保证每个局部组不跨原 key head 或 sequence；尾 wave 也保完整组。
    uint64_t group=t.valueHeads/t.keyHeads, divisor=t.slots;
    while (divisor) {const uint64_t remainder=group%divisor; group=divisor; divisor=remainder;}
    t.keySlots=t.slots/group;
    const int64_t ks=t.keySlots;
    const int64_t nt=w/64;
    GdnUnifiedPrepare::StandaloneTiling prep{};
    if (!GdnUnifiedPrepare::MakeStandalonePlan(1,ks,s,w,64,128,nt,false,t.cubeCores,
                                              t.cubeCores*2,true,prep)) return false;
    size_t hScratch=0;
    uint32_t blocks=0;
    ChunkFwdHTilingContext hc{};
    hc.seqlen=w; hc.kNumHead=ks; hc.vNumHead=s; hc.kHeadDim=hc.vHeadDim=128; hc.shapeBatchDim=1;
    hc.useInitialState=hc.storeFinalState=true; hc.chunkSize=64; hc.aicCoreNum=t.cubeCores;
    hc.layout=GDN::FwdHLayout::BNSD;
    // 新入口仅实例化 DAV_2201 的 scalar-g，遵从实际 ChunkFwdH 的同源 gated 决策。
    hc.gatedEligible=true; hc.spreadChainsAllowed=true;
    ChunkFwdHTilingProcessor(hc).Process(t.hTiling,blocks,hScratch);
    if (blocks!=t.cubeCores) return false;
    const gert::StorageShape q({1,ks,w,128},{1,ks,w,128}), v({1,s,w,128},{1,s,w,128}),
                             h({1,nt,s,128,128},{1,nt,s,128,128}),
                             g({1,s,w},{1,s,w});
    ChunkFwdOTilingContext oc{name,&q,&q,&v,&h,&g,nullptr,nullptr,scale,64,CHUNK_FWD_O_DTYPE_BF16,
                                CHUNK_FWD_O_DTYPE_FP32,false,false,"BNSD",false,blocks,0,false,true};
    ChunkFwdOTilingProcessor op(oc,t.oTiling);
    if (op.Process()!=ge::GRAPH_SUCCESS) return false;
    t.scratchBytes=std::max<uint64_t>({prep.scratchBytes,hScratch,op.GetWorkspaceSize()});
    const uint64_t rows=t.slots*t.windowTokens, vec=rows*128*2, gate=rows*4;
    const uint64_t keyVec=t.keySlots*t.windowTokens*128*2;
    uint64_t end=0;
    auto region=[&end](uint64_t &offset, uint64_t bytes) {
        offset=end; end+=GdnUnifiedPrepare::Align512(bytes);
    };
    region(t.qOffset,keyVec); region(t.kOffset,keyVec); region(t.vOffset,vec);
    region(t.rawGOffset,gate); region(t.betaOffset,gate); region(t.gCumsumOffset,gate);
    region(t.aOffset,rows*64*2); region(t.wOffset,vec); region(t.uOffset,vec);
    region(t.hOffset,(rows/64)*128*128*2); region(t.vNewOffset,vec); region(t.oOffset,0);
    region(t.state0Offset,t.slots*128*128*4); region(t.state1Offset,t.slots*128*128*4);
    region(t.scratchOffset,t.scratchBytes); t.userWorkspaceBytes=end;
    return sys<=kBudget && end<=kBudget-sys;
}

inline bool BuildPlan(FlashGdnFwdTilingData &t, int64_t b, int64_t tokens, int64_t n,
                      int64_t hk, int64_t hv, bool packed, bool hasInitial, float scale,
                      uint32_t cubes, uint32_t vectors, uint64_t sys, const char *name)
{
    if (b<=0 || tokens<=0 || n<=0 || hk<=0 || hv<=0 || hv%hk ||
        (packed ? b!=1 : n!=b) || !std::isfinite(scale)) return false;
    t = {};
    t.abiVersion=FlashGdn::kAbiVersion; t.isVarlen=packed; t.hasInitialState=hasInitial;
    t.batch=b; t.tokens=tokens; t.sequenceCount=n; t.keyHeads=hk; t.valueHeads=hv; t.cuSeqlensStride=1;
    uint64_t chains=0, count=0;
    if (!StandaloneMul(n,hv,chains) || !StandaloneMul(chains,128*128*4,count) ||
        !StandaloneMul(b,tokens,count) || !StandaloneMul(count,hv,count) || !StandaloneMul(count,128*2,count))
        return false;
    auto stride=[&](uint64_t heads,uint64_t d) {
        return FlashGdn::InputStrides{packed?0:t.tokens*heads*d,heads*d,d};
    };
    t.qStrides=t.kStrides=stride(hk,128); t.vStrides=stride(hv,128); t.gStrides=t.betaStrides=stride(hv,1);
    t.cubeCores=std::min<uint64_t>({chains,cubes,vectors/2});
    if (!t.cubeCores) return false;
    t.slots=std::min<uint64_t>(chains,2*t.cubeCores);
    const uint64_t originalGroup=t.valueHeads/t.keyHeads;
    if (t.slots>=originalGroup) t.slots-=t.slots%originalGroup;
    // 初始窗口上界由剩余字节和每行最小占用推得，按实际三段 tiling 缩小。
    if (sys>=kBudget) return false;
    uint64_t maxChunks=std::min<uint64_t>(GdnUnifiedPrepare::CeilDiv(tokens,64),
                                      std::max<uint64_t>(1,(kBudget-sys)/(t.slots*64*7*128*2)));
    for (;;) {
        t.windowTokens=64*maxChunks;
        if (PlanWindow(t,sys,scale,name)) break;
        if (maxChunks>1) {maxChunks=(maxChunks+1)/2; continue;}
        if (t.slots==1) return false;
        t.slots=(t.slots+1)/2;
        if (t.slots>=originalGroup) t.slots-=t.slots%originalGroup;
        t.cubeCores=std::min(t.cubeCores,t.slots);
    }
    if (!packed) {
        // 保持窗口个数，用相同容量内的均匀窗口减少末窗中性填充。
        const uint64_t chunks=GdnUnifiedPrepare::CeilDiv(t.tokens,64);
        const uint64_t windows=GdnUnifiedPrepare::CeilDiv(chunks,maxChunks);
        const uint64_t balancedChunks=GdnUnifiedPrepare::CeilDiv(chunks,windows);
        if (balancedChunks<maxChunks) {
            auto balanced=t;
            balanced.windowTokens=balancedChunks*64;
            if (PlanWindow(balanced,sys,scale,name)) t=balanced;
        }
    }
    return true;
}
} // namespace flashgdn_detail
} // namespace optiling
