// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cmath>
#include <limits>
#include "securec.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/flashgdn_fwd_tiling_data.h"
#include "../../chunk_gdn_fwd/chunk_fwd_o/op_host/chunk_fwd_o_tiling_processor.h"
#include "../../chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_host/chunk_gated_delta_rule_fwd_h_tiling_processor.h"
#include "../../chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_kernel/arch22/chunk_gated_delta_rule_fwd_prepare_standalone_tiling.h"

namespace optiling {
namespace {
using FlashGdn::FlashGdnFwdTilingData;
constexpr uint64_t kBudget = 200000000; // 含系统区，字节
using GdnUnifiedPrepare::StandaloneMul;

bool PlanWindow(FlashGdnFwdTilingData &t, uint64_t sys, float scale, const char *name)
{
    const int64_t w=t.windowTokens, s=t.slots;
    const int64_t nt=w/64;
    GdnUnifiedPrepare::StandaloneTiling prep{};
    if (!GdnUnifiedPrepare::MakeStandalonePlan(1,s,s,w,64,128,nt,false,t.cubeCores,
                                              t.cubeCores*2,true,prep)) return false;
    size_t hScratch=0;
    uint32_t blocks=0;
    ChunkGatedDeltaRuleFwdHTilingContext hc{};
    hc.seqlen=w; hc.kNumHead=hc.vNumHead=s; hc.kHeadDim=hc.vHeadDim=128; hc.shapeBatchDim=1;
    hc.dataType=GDN_FWD_H_DTYPE_BF16; hc.gDataType=hc.stateDataType=GDN_FWD_H_DTYPE_FP32;
    hc.useInitialState=hc.storeFinalState=hc.useG=true; hc.chunkSize=64; hc.aicCoreNum=t.cubeCores;
    ChunkGatedDeltaRuleFwdHTilingProcessor(hc).Process(t.hTiling,blocks,hScratch);
    const gert::StorageShape q({1,s,w,128},{1,s,w,128}), h({1,nt,s,128,128},{1,nt,s,128,128}),
                             g({1,s,w},{1,s,w});
    ChunkFwdOTilingContext oc{name,&q,&q,&q,&h,&g,nullptr,nullptr,scale,64,CHUNK_FWD_O_DTYPE_BF16,
                                CHUNK_FWD_O_DTYPE_FP32,false,false,"BNSD",false,blocks,0,false,true};
    ChunkFwdOTilingProcessor op(oc,t.oTiling);
    if (op.Process()!=ge::GRAPH_SUCCESS) return false;
    t.scratchBytes=std::max<uint64_t>({prep.scratchBytes,hScratch,op.GetWorkspaceSize()});
    const uint64_t rows=t.slots*t.windowTokens, vec=rows*128*2, gate=rows*4;
    uint64_t end=0;
    auto region=[&end](uint64_t &offset, uint64_t bytes) {
        offset=end; end+=GdnUnifiedPrepare::Align512(bytes);
    };
    region(t.qOffset,vec); region(t.kOffset,vec); region(t.vOffset,vec);
    region(t.rawGOffset,gate); region(t.betaOffset,gate); region(t.gCumsumOffset,gate);
    region(t.aOffset,rows*64*2); region(t.wOffset,vec); region(t.uOffset,vec);
    region(t.hOffset,(rows/64)*128*128*2); region(t.vNewOffset,vec); region(t.oOffset,vec);
    region(t.state0Offset,t.slots*128*128*4); region(t.state1Offset,t.slots*128*128*4);
    region(t.scratchOffset,t.scratchBytes); t.userWorkspaceBytes=end;
    return sys<=kBudget && end<=kBudget-sys;
}
ge::graphStatus Tile(gert::TilingContext *ctx)
{
    if (!ctx || !ctx->GetPlatformInfo() || !ctx->GetAttrs()) return ge::GRAPH_FAILED;
    const auto *qs=ctx->GetInputShape(0), *vs=ctx->GetInputShape(2);
    if (!qs || !vs) return ge::GRAPH_FAILED;
    const auto &q=qs->GetStorageShape(), &v=vs->GetStorageShape();
    const size_t rank=q.GetDimNum();
    const auto *cu=ctx->GetOptionalInputShape(5);
    if (rank!=(cu?3U:4U) || v.GetDimNum()!=rank) return ge::GRAPH_FAILED;
    const int64_t b=cu?1:q.GetDim(0), tokens=q.GetDim(rank-3), hk=q.GetDim(rank-2),hv=v.GetDim(rank-2);
    if (cu && cu->GetStorageShape().GetDimNum()!=1) return ge::GRAPH_FAILED;
    const int64_t n=cu?cu->GetStorageShape().GetDim(0)-1:b;
    if (b<=0 || n<=0 || tokens<=0 || hk<=0 || hv<=0 || hv%hk || q.GetDim(rank-1)!=128 ||
        v.GetDim(rank-1)!=128 || tokens!=v.GetDim(rank-3)) return ge::GRAPH_FAILED;
    auto *scale=ctx->GetAttrs()->GetAttrPointer<float>(0);
    if (!scale || !std::isfinite(*scale)) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC plat(ctx->GetPlatformInfo());
    FlashGdnFwdTilingData t{};
    t.abiVersion=FlashGdn::kAbiVersion; t.isVarlen=cu!=nullptr; t.hasInitialState=ctx->GetOptionalInputShape(6)!=nullptr;
    t.batch=b; t.tokens=tokens; t.sequenceCount=n; t.keyHeads=hk; t.valueHeads=hv; t.cuSeqlensStride=1;
    uint64_t chains=0, count=0;
    if (!StandaloneMul(n,hv,chains) || !StandaloneMul(chains,128*128*4,count) ||
        !StandaloneMul(b,tokens,count) || !StandaloneMul(count,hv,count) || !StandaloneMul(count,128*2,count))
        return ge::GRAPH_FAILED;
    auto stride=[&](uint64_t heads,uint64_t d) {
        return FlashGdn::InputStrides{cu?0:t.tokens*heads*d,heads*d,d};
    };
    t.qStrides=t.kStrides=stride(hk,128); t.vStrides=stride(hv,128); t.gStrides=t.betaStrides=stride(hv,1);
    t.cubeCores=std::min<uint64_t>({chains,plat.GetCoreNumAic(),plat.GetCoreNumAiv()/2});
    if (!t.cubeCores) return ge::GRAPH_FAILED;
    t.slots=std::min<uint64_t>(chains,2*t.cubeCores);
    auto sys=plat.GetLibApiWorkSpaceSize();
    // 初始窗口上界由剩余字节和每行最小占用推得，按实际三段 tiling 缩小。
    if (sys>=kBudget) return ge::GRAPH_FAILED;
    uint64_t maxChunks=std::min<uint64_t>(GdnUnifiedPrepare::CeilDiv(tokens,64),
                                      std::max<uint64_t>(1,(kBudget-sys)/(t.slots*64*7*128*2)));
    for (;;) {
        t.windowTokens=64*maxChunks;
        if (PlanWindow(t,sys,*scale,ctx->GetNodeName())) break;
        if (maxChunks>1) {maxChunks=(maxChunks+1)/2; continue;}
        if (t.slots==1) return ge::GRAPH_FAILED;
        t.slots=(t.slots+1)/2; t.cubeCores=std::min(t.cubeCores,t.slots);
    }
    auto *raw=ctx->GetRawTilingData();
    auto *ws=ctx->GetWorkspaceSizes(1);
    if (!ws || !raw || raw->GetCapacity()<sizeof(t) ||
        memcpy_s(raw->GetData(),raw->GetCapacity(),&t,sizeof(t))!=EOK) return ge::GRAPH_FAILED;
    raw->SetDataSize(sizeof(t)); ws[0]=sys+t.userWorkspaceBytes;
    ctx->SetBlockDim(t.cubeCores); ctx->SetTilingKey(1);
    return ge::GRAPH_SUCCESS;
}
}
IMPL_OP_OPTILING(FlashGdnFwd).Tiling(Tile);
}
