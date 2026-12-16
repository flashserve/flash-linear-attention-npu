// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
namespace l0op {
const aclTensor *Mul(const aclTensor *, const aclTensor *, aclOpExecutor *);
const aclTensor *Sub(const aclTensor *, const aclTensor *, aclOpExecutor *);
const aclTensor *BroadcastTo(const aclTensor *, const aclIntArray *, aclOpExecutor *);
const aclTensor *ReduceSumOp(const aclTensor *, const aclIntArray *, bool, aclOpExecutor *);
}

#include "chunk_kda_bwd_c32.h"

namespace {
// In head-major storage each contiguous (batch, HK) row owns a full
// sequence. Replicate rows, never tokens, for consecutive value heads.
const aclTensor *GroupHeads(const aclTensor *x, const op::Shape &output, int64_t groups,
                            int64_t rows, bool reduce, aclOpExecutor *ex)
{
    if (!x || groups == 1) return x;
    const auto &shape = reduce ? output : x->GetViewShape();
    const int64_t cols = shape.GetShapeSize() / rows;
    const auto *view = l0op::Reshape(x, MakeShape({rows, reduce ? groups : 1, cols}), ex);
    if (!view) return nullptr;
    const int64_t sizes[] = {rows, groups, cols};
    const int64_t axis[] = {1};
    const auto *dims = reduce ? ex->AllocIntArray(axis, 1) : ex->AllocIntArray(sizes, 3);
    if (!dims) return nullptr;
    const auto *value = reduce ? l0op::ReduceSumOp(view, dims, false, ex) : l0op::BroadcastTo(view, dims, ex);
    return value ? l0op::Reshape(value, output, ex) : nullptr;
}

// The L2-normalization Jacobian belongs to the shared input. Apply it
// after summing the individual value heads, while gradients are FP32.
const aclTensor *ApplyNormGradient(const aclTensor *grad, const aclTensor *hat,
                                   const aclTensor *rstd, aclOpExecutor *ex)
{
    if (!grad || !hat || !rstd) return nullptr;
    const int64_t axis = static_cast<int64_t>(hat->GetViewShape().GetDimNum()) - 1;
    const auto *axes = ex->AllocIntArray(&axis, 1);
    const auto *product = l0op::Mul(grad, hat, ex);
    const auto *dot = axes && product ? l0op::ReduceSumOp(product, axes, true, ex) : nullptr;
    if (!dot) return nullptr;
    const auto *inv = l0op::Reshape(rstd, dot->GetViewShape(), ex);
    const auto *parallel = l0op::Mul(dot, hat, ex);
    const auto *tangent = parallel ? l0op::Sub(grad, parallel, ex) : nullptr;
    return tangent && inv ? l0op::Mul(tangent, inv, ex) : nullptr;
}

bool IsSmallKdaShape(int64_t k, int64_t v)
{
    return (k == v && (k == 60 || k == 100)) || (k == 64 && v == 32);
}

const aclTensor *SwapStateAxes(const aclTensor *x, aclOpExecutor *ex)
{
    if (!x) return nullptr;
    const auto rank = x->GetViewShape().GetDimNum();
    std::vector<int64_t> perm;
    for (size_t i = 0; i < rank; ++i) perm.push_back(i);
    std::swap(perm[rank - 2], perm[rank - 1]);
    const auto *axes = ex->AllocIntArray(perm.data(), perm.size());
    const auto *result = axes ? l0op::Transpose(x, axes, ex) : nullptr;
    return result ? l0op::Contiguous(result, ex) : nullptr;
}
} // namespace

static aclnnStatus GeneralChunkKdaBwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *beta, const aclTensor *gk,
    const aclTensor *aqk, const aclTensor *akk,
    const aclTensor *wOptional, const aclTensor *qgOptional,
    const aclTensor *kgOptional, const aclTensor *vNewOptional,
    const aclTensor *hOptional, const aclTensor *dO,
    const aclTensor *rawGOptional, const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional, const aclTensor *initialStateOptional,
    const aclTensor *dhtOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    double scale, int64_t chunkSize, bool safeGate,
    bool useGateInKernel, double lowerBound,
    bool disableRecompute, bool useExp2, bool stateVFirst,
    const aclTensor *qRstdOptional, const aclTensor *kRstdOptional,
    const aclTensor *betaEffOptional, const char *layout,
    bool useBetaSigmoidInKernel, bool allowNegEigval,
    const aclTensor *dqOut, const aclTensor *dkOut,
    const aclTensor *dvOut, const aclTensor *dbOut,
    const aclTensor *dgOut, const aclTensor *dh0OutOptional,
    const aclTensor *dAOutOptional, const aclTensor *dBiasOutOptional,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    auto invalid=[&](const char *name,const char *why){
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME,name,why);return ACLNN_ERR_PARAM_INVALID;
    };
    if(GetCurrentPlatformInfo().GetCurNpuArch()!=NpuArch::DAV_2201)return invalid("soc","FP32 cache backward requires A2/A3");
    if(chunkSize==32){
        return RunKdaFused32Backward(q,k,v,beta,gk,aqk,akk,wOptional,qgOptional,kgOptional,vNewOptional,hOptional,dO,
            rawGOptional,aLogOptional,dtBiasOptional,initialStateOptional,dhtOptional,cuSeqlensOptional,chunkIndicesOptional,
            scale,safeGate,useGateInKernel,lowerBound,disableRecompute,useExp2,stateVFirst,qRstdOptional,kRstdOptional,
            betaEffOptional,layout,useBetaSigmoidInKernel,allowNegEigval,dqOut,dkOut,dvOut,dbOut,dgOut,dh0OutOptional,
            dAOutOptional,dBiasOutOptional,workspaceSize,executor);
    }
    if(chunkSize!=64)return invalid("chunk_size","general backward requires C32 or C64");
    if(allowNegEigval && !useBetaSigmoidInKernel)
        return invalid("flags","negative eigval requires sigmoid");
    if(!std::isfinite(static_cast<float>(scale)) || !std::isfinite(static_cast<float>(lowerBound)))return invalid("scale/lower_bound","must be finite");
    if(!useGateInKernel && (rawGOptional || aLogOptional || dtBiasOptional || dAOutOptional || dBiasOutOptional))
        return invalid("gate","raw_g/a_log/dt_bias/dA/dbias require use_gate_in_kernel=true");
    if(!layout)return invalid("layout","missing");
    const bool packed=std::strcmp(layout,"NTD")==0 || std::strcmp(layout,"TND")==0;
    const bool tm=std::strcmp(layout,"BSND")==0 || std::strcmp(layout,"TND")==0;
    if(!packed && std::strcmp(layout,"BNSD") && std::strcmp(layout,"BSND"))return invalid("layout","unsupported");
    const auto &vs=v->GetViewShape();const size_t rank=packed?3:4,base=packed?0:1;
    if(vs.GetDimNum()!=rank || q->GetViewShape().GetDimNum()!=rank || (packed && !cuSeqlensOptional))return invalid("rank","layout mismatch");
    const int64_t B=packed?1:vs.GetDim(0),H=vs.GetDim(base+(tm?1:0)),T=vs.GetDim(base+(tm?0:1));
    const int64_t K=q->GetViewShape().GetDim(rank-1),V=vs.GetDim(rank-1);
    const bool directKv256=(K==256 && V==256);
    const bool savedQ = qRstdOptional != nullptr;
    const int64_t hk = q->GetViewShape().GetDim(base + (tm && !savedQ ? 1 : 0));
    if (hk <= 0 || H < hk || H % hk || (directKv256 && H != hk))
        return invalid("heads","HV must be a positive multiple of HK; KV256 requires equal heads");
    const int64_t groups = H / hk;
    if(B<=0 || H<=0 || T<=0 || !(directKv256 || IsSmallKdaShape(K,V) || (K==V && (K==64 || K==128))))
        return invalid("dimensions","unsupported C64 K/V or empty token dimensions");
    const bool convertExpBase=(!directKv256 && !useExp2);
    const bool effectiveUseExp2=convertExpBase?true:useExp2;
    if(!directKv256 && useGateInKernel && safeGate && !(lowerBound>=-5.0 && static_cast<float>(lowerBound)<0.0F))
        return invalid("lower_bound","safe gate requires -5 <= lower_bound < 0");
    if(directKv256 && useGateInKernel && safeGate && !(lowerBound<0.0))
        return invalid("lower_bound","safe gate requires lower_bound < 0");
    if(directKv256 && !disableRecompute && useGateInKernel && !safeGate)
        return invalid("safe_gate","raw-gate recompute requires safe_gate=true");
    if(directKv256 && stateVFirst && !disableRecompute)
        return invalid("state_v_first","KV256 recompute requires K-first state");
    if(T>INT64_MAX/B/H/256/16)return invalid("size","workspace size overflow");
    const auto data=v->GetDataType();
    if (data != DataType::DT_FLOAT16 && data != DataType::DT_BF16 && data != DataType::DT_FLOAT)
        return invalid("v","C64 requires FP16, BF16 or FP32");
    // V2 exports FP32 caches for extended C64 calls, even with low-precision
    // tokens. V1 and BF16 KV128 may still export model-dtype matrices.
    const auto cacheType = aqk->GetDataType();
    if (cacheType != DataType::DT_FLOAT && (directKv256 || cacheType != data))
        return invalid("Aqk","expected matching forward cache dtype");
    const auto key=packed?MakeShape({H,T,K}):MakeShape({B,H,T,K});
    const auto val=packed?MakeShape({H,T,V}):MakeShape({B,H,T,V});
    const auto scalar=packed?MakeShape({H,T}):MakeShape({B,H,T});
    const auto matrix=packed?MakeShape({H,T,64}):MakeShape({B,H,T,64});
    const auto keyTM=packed?MakeShape({T,H,K}):MakeShape({B,T,H,K});
    const auto valTM=packed?MakeShape({T,H,V}):MakeShape({B,T,H,V});
    const auto scalarTM=packed?MakeShape({T,H}):MakeShape({B,T,H});
    // Forward-exported hats are identified by the rstd cache. Raw FP32 q/k
    // have the same dtype, so dtype alone cannot select their layout.
    const auto sharedKey = packed ? MakeShape({hk,T,K}) : MakeShape({B,hk,T,K});
    const auto sharedTM = packed ? MakeShape({T,hk,K}) : MakeShape({B,T,hk,K});
    const auto sharedScalar = packed ? MakeShape({hk,T}) : MakeShape({B,hk,T});
    const auto &inputKey = tm ? sharedTM : sharedKey;
    if(!MatchesTensor(q,savedQ?sharedKey:inputKey,savedQ?cacheType:data) ||
       !MatchesTensor(k,savedQ?sharedKey:inputKey,savedQ?cacheType:data) ||
       !MatchesTensor(v,tm?valTM:val,data) || !MatchesTensor(dO,valTM,data) ||
       !MatchesTensor(aqk,matrix,cacheType) || !MatchesTensor(akk,matrix,cacheType))
        return invalid("inputs","q/k saved hats or original data, v/dO original dtype, Aqk/Akk head-major forward cache dtype");
    const auto betaType=beta->GetDataType();
    if(!(betaType==DataType::DT_FLOAT16 || betaType==DataType::DT_BF16 || betaType==DataType::DT_FLOAT) ||
       !MatchesTensor(beta,scalarTM,betaType))
        return invalid("beta","token-major FP16/BF16/FP32 required");
    if(qRstdOptional && (!MatchesTensor(qRstdOptional,sharedScalar,DataType::DT_FLOAT) || !MatchesTensor(kRstdOptional,sharedScalar,DataType::DT_FLOAT)))
        return invalid("rstd","normalization requires saved qhat/khat and matching FP32 rstd");
    if(useBetaSigmoidInKernel && !MatchesTensor(betaEffOptional,scalar,DataType::DT_FLOAT))return invalid("beta_eff","sigmoid requires saved FP32 effective beta");
    if(!useBetaSigmoidInKernel && betaEffOptional)return invalid("beta_eff","beta_eff requires use_beta_sigmoid_in_kernel=true");
    const auto gateType=rawGOptional?rawGOptional->GetDataType():DataType::DT_FLOAT;
    if(rawGOptional && (!(gateType==DataType::DT_FLOAT16 || gateType==DataType::DT_BF16 || gateType==DataType::DT_FLOAT) || !MatchesTensor(rawGOptional,keyTM,gateType)))
        return invalid("raw_g","token-major FP16/BF16/FP32 gate shape/dtype mismatch");
    if(useGateInKernel && !rawGOptional)return invalid("raw_g","raw gate requires original logits");
    if(aLogOptional && !MatchesTensor(aLogOptional,MakeShape({H}),DataType::DT_FLOAT))return invalid("a_log","requires contiguous FP32 [H]");
    if(dtBiasOptional && (dtBiasOptional->GetDataType()!=DataType::DT_FLOAT || !IsContiguous(dtBiasOptional) || dtBiasOptional->GetViewShape().GetShapeSize()!=H*K))return invalid("dt_bias","requires contiguous FP32 H*K");
    if(!MatchesTensor(dqOut,inputKey,data) || !MatchesTensor(dkOut,inputKey,data) || !MatchesTensor(dvOut,tm?valTM:val,data) ||
       !MatchesTensor(dbOut,scalarTM,beta->GetDataType()) || !MatchesTensor(dgOut,keyTM,gateType))return invalid("outputs","output shape/dtype mismatch");
    if(dAOutOptional && (!aLogOptional || !MatchesTensor(dAOutOptional,MakeShape({H}),DataType::DT_FLOAT)))return invalid("dA","requires FP32 H and a_log");
    if(dBiasOutOptional && (!dtBiasOptional || dBiasOutOptional->GetDataType()!=DataType::DT_FLOAT || !IsContiguous(dBiasOutOptional) || dBiasOutOptional->GetViewShape().GetShapeSize()!=H*K))return invalid("dbias","requires FP32 H*K and dt_bias");
    int64_t nc=(T+63)/64;std::vector<int64_t> generated;
    if(cuSeqlensOptional){
        const auto *cu=cuSeqlensOptional;const size_t n=cu->Size();
        if(B!=1 || n<2 || (*cu)[0]!=0 || (*cu)[n-1]!=T)return invalid("cu_seqlens","requires B=1 and boundaries from 0 to T");
        nc=0;
        for(size_t seq=0;seq+1<n;++seq){
            if((*cu)[seq]<0 || (*cu)[seq+1]<(*cu)[seq] || (*cu)[seq+1]>T)return invalid("cu_seqlens","must be nondecreasing within T");
            for(int64_t c=0;c<((*cu)[seq+1]-(*cu)[seq]+63)/64;++c,++nc){generated.push_back(seq);generated.push_back(c);}
        }
        if(chunkIndicesOptional){
            if(chunkIndicesOptional->Size()!=generated.size())return invalid("chunk_indices","incorrect count");
            for(size_t i=0;i<generated.size();++i)if((*chunkIndicesOptional)[i]!=generated[i])return invalid("chunk_indices","must be canonical sequence-major pairs");
        }
    }else if(chunkIndicesOptional)return invalid("chunk_indices","requires cu_seqlens");
    const int64_t stateRows=stateVFirst?V:K,stateCols=stateVFirst?K:V;
    auto state=packed?MakeShape({nc,H,stateRows,stateCols}):MakeShape({B,nc,H,stateRows,stateCols});
    const auto boundary=MakeShape({cuSeqlensOptional?int64_t(cuSeqlensOptional->Size()-1):B,H,stateRows,stateCols});
    for(auto *x:{initialStateOptional,dhtOptional,dh0OutOptional})
        if(x && !MatchesTensor(x,boundary,DataType::DT_FLOAT))return invalid("state","requires contiguous FP32 [S,H,K,V] or [S,H,V,K]");
    if(dh0OutOptional && !initialStateOptional)return invalid("dh0","requires initial_state");
    for(auto *x:{initialStateOptional,dhtOptional})
        if(x && dh0OutOptional && x->GetStorageAddr()==dh0OutOptional->GetStorageAddr())return invalid("dh0","must not alias input states");
    if(disableRecompute){
        for(auto *t:{wOptional,qgOptional,kgOptional})if(!MatchesTensor(t,key,cacheType))return invalid("saved cache","w/qg/kg head-major cache dtype mismatch");
        if(!MatchesTensor(vNewOptional,val,cacheType) || !MatchesTensor(hOptional,state,cacheType) || !MatchesTensor(gk,key,DataType::DT_FLOAT))return invalid("saved state","v_new/h/gk cache shapes/dtypes mismatch");
    }else{
        if(wOptional || qgOptional || kgOptional || vNewOptional || hOptional)return invalid("saved cache","recompute requires w/qg/kg/v_new/h to be absent");
        if(useGateInKernel && gk)return invalid("gk","raw-gate recompute requires gk to be absent");
        if(!useGateInKernel && !MatchesTensor(gk,key,DataType::DT_FLOAT))return invalid("gk","preactivated recompute requires saved cumulative G");
    }
    auto uniqueExecutor=CREATE_EXECUTOR();if(!uniqueExecutor.get())return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    auto *ex=uniqueExecutor.get();
    NormalizeOriginalShapes({initialStateOptional,dhtOptional,dh0OutOptional,q,k,v,beta,gk,aqk,akk,wOptional,qgOptional,kgOptional,vNewOptional,hOptional,dO,rawGOptional,aLogOptional,dtBiasOptional,qRstdOptional,kRstdOptional,betaEffOptional,dqOut,dkOut,dvOut,dbOut,dgOut,dAOutOptional,dBiasOutOptional});
    auto alloc=[&](const op::Shape &s,DataType type){return ex->AllocTensor(s,type,Format::FORMAT_ND);};
    auto fp32=[&](const aclTensor *x){return x && x->GetDataType()!=DataType::DT_FLOAT?l0op::Cast(x,DataType::DT_FLOAT,ex):x;};
    auto castData=[&](const aclTensor *x){return x && x->GetDataType()!=data?l0op::Cast(x,data,ex):x;};
    if(cuSeqlensOptional && !chunkIndicesOptional)chunkIndicesOptional=ex->AllocIntArray(generated.data(),generated.size());
    // Canonicalize once at the C64 boundary so both layouts take the same
    // scan and score paths, including the FP32 single-chunk shortcut.
    const auto *externalDh0 = dh0OutOptional;
    const bool transposeState = stateVFirst && !directKv256;
    if (transposeState) {
        state.SetDim(rank - 1, K);
        state.SetDim(rank, V);
        auto internalBoundary = boundary;
        internalBoundary.SetDim(2, K);
        internalBoundary.SetDim(3, V);
        if (initialStateOptional && !(initialStateOptional = SwapStateAxes(initialStateOptional, ex)))
            return ACLNN_ERR_INNER_NULLPTR;
        if (dhtOptional && !(dhtOptional = SwapStateAxes(dhtOptional, ex)))
            return ACLNN_ERR_INNER_NULLPTR;
        if (hOptional && !(hOptional = SwapStateAxes(hOptional, ex)))
            return ACLNN_ERR_INNER_NULLPTR;
        if (externalDh0 && !(dh0OutOptional = alloc(internalBoundary, DataType::DT_FLOAT)))
            return ACLNN_ERR_INNER_NULLPTR;
        stateVFirst = false;
    }
    const auto *aqkF=fp32(aqk);
    const auto *akkF=fp32(akk);
    const auto *sharedQ = fp32(savedQ || !tm ? q : SwapHeadToken(q,packed,ex));
    const auto *sharedK = fp32(savedQ || !tm ? k : SwapHeadToken(k,packed,ex));
    const auto *qh = GroupHeads(sharedQ, key, groups, B*hk, false, ex);
    const auto *kh = GroupHeads(sharedK, key, groups, B*hk, false, ex);
    const auto *vh=(tm && !directKv256)?SwapHeadToken(v,packed,ex):v;
    const auto *doh=SwapHeadToken(dO,packed,ex);
    const auto *bh=useBetaSigmoidInKernel?betaEffOptional:fp32(SwapHeadToken(beta,packed,ex));
    const bool nativeGateRow=(gateType==data || gateType==DataType::DT_FLOAT);
    const DataType kernelGateType=nativeGateRow?gateType:DataType::DT_FLOAT;
    const auto *raw=directKv256?(rawGOptional?(nativeGateRow?rawGOptional:fp32(rawGOptional)):dgOut)
                               :(rawGOptional?(nativeGateRow?SwapHeadToken(rawGOptional,packed,ex):fp32(SwapHeadToken(rawGOptional,packed,ex))):gk);
    const aclTensor *log=aLogOptional,*bias=dtBiasOptional;
    if(!log){std::vector<float> z(H,0);log=ex->ConvertToTensor(z.data(),z.size(),DataType::DT_FLOAT);}
    if(!bias){std::vector<float> z(H*K,0);bias=ex->ConvertToTensor(z.data(),z.size(),DataType::DT_FLOAT);}
    bias=l0op::Reshape(bias,MakeShape({H,K}),ex);
    if(!aqkF || !akkF || !qh || !kh || !vh || !doh || !bh || !log || !bias)return ACLNN_ERR_INNER_NULLPTR;
    const aclTensor *w=disableRecompute?fp32(wOptional):nullptr;
    const aclTensor *qg=disableRecompute?fp32(qgOptional):nullptr;
    const aclTensor *kg=disableRecompute?fp32(kgOptional):nullptr;
    const aclTensor *vn=disableRecompute?fp32(vNewOptional):nullptr;
    const aclTensor *h=disableRecompute?fp32(hOptional):nullptr;
    const aclTensor *G=gk;
    if(convertExpBase && G){
        const float rcpLn2=1.4426950408889634F;
        const aclTensor *scaleT=ex->ConvertToTensor(&rcpLn2,1,DataType::DT_FLOAT);
        G=scaleT?l0op::Mul(G,scaleT,ex):nullptr;
        if(!G)return ACLNN_ERR_INNER_NULLPTR;
    }
    if(disableRecompute && (!w || !qg || !kg || !vn || !h || !G))return ACLNN_ERR_INNER_NULLPTR;
    if(!disableRecompute){
        w=alloc(key,DataType::DT_FLOAT);qg=alloc(key,DataType::DT_FLOAT);kg=alloc(key,DataType::DT_FLOAT);
        vn=alloc(val,DataType::DT_FLOAT);h=alloc(state,DataType::DT_FLOAT);
        const aclTensor *gIn=G;
        G=alloc(key,DataType::DT_FLOAT);
        const auto *u=alloc(val,DataType::DT_FLOAT);
        if(!w || !qg || !kg || !vn || !h || !G || !u)return ACLNN_ERR_INNER_NULLPTR;
        // The private FP32-Q/K recompute path reserves zero for softplus.
        // A validated safe gate always has a strictly negative FP32 bound.
        const double gateBound = useGateInKernel && !safeGate ? 0.0 : lowerBound;
        const aclTensor *gateInput = useGateInKernel ? raw : gIn;
        const auto recompute=l0op::ChunkKdaBwdRecompute(BatchView(qh,packed,ex),BatchView(kh,packed,ex),BatchView(vh,packed,ex),
            BatchView(gateInput,packed,ex),BatchView(bh,packed,ex),BatchView(akkF,packed,ex),log,bias,
            cuSeqlensOptional,chunkIndicesOptional,64,useGateInKernel,effectiveUseExp2,gateBound,"BNSD",
            BatchView(w,packed,ex),BatchView(u,packed,ex),BatchView(qg,packed,ex),BatchView(kg,packed,ex),BatchView(G,packed,ex),ex,
            directKv256?layout:"",true);
        for(auto *x:recompute)if(!x)return ACLNN_ERR_INNER_NULLPTR;
        // The C64 forward supplies a native FP32 state scan at logical K,V.
        // Preserve the established model-dtype scan for legacy square caches.
        if (cacheType == DataType::DT_FLOAT || IsSmallKdaShape(K, V)) {
            const auto fwd=l0op::ChunkFwdH(BatchView(kg,packed,ex),BatchView(w,packed,ex),BatchView(u,packed,ex),nullptr,
                BatchView(G,packed,ex),initialStateOptional,cuSeqlensOptional,chunkIndicesOptional,false,64,true,useExp2,stateVFirst,
                BatchView(h,packed,ex),BatchView(vn,packed,ex),nullptr,ex);
            if(!fwd[0] || !fwd[1])return ACLNN_ERR_INNER_NULLPTR;
        }else{
            // Reuse existing ChunkGatedDeltaRuleFwdH in native input dtype (BF16/FP16)
            // without touching any forward operator: kGated expects kg = k*exp2(g_last-G)
            // and base-2 G directly; outputFinalState=true keeps FP32 inter-chunk recurrence.
            const auto *kgLow=castData(kg);
            const auto *wLow=castData(w);
            const auto *uLow=castData(u);
            const auto *hLow=alloc(state,data);
            const auto *vnLow=alloc(val,data);
            const int64_t seqCount=cuSeqlensOptional?static_cast<int64_t>(cuSeqlensOptional->Size())-1:B;
            const auto *unusedFinal=alloc(MakeShape({seqCount,H,K,V}),DataType::DT_FLOAT);
            if(!kgLow || !wLow || !uLow || !hLow || !vnLow || !unusedFinal)return ACLNN_ERR_INNER_NULLPTR;
            const auto fwd=l0op::ChunkGatedDeltaRuleFwdH(
                BatchView(kgLow,packed,ex),BatchView(wLow,packed,ex),BatchView(uLow,packed,ex),
                nullptr,BatchView(G,packed,ex),initialStateOptional,
                cuSeqlensOptional,chunkIndicesOptional,true,64,
                BatchView(hLow,packed,ex),BatchView(vnLow,packed,ex),unusedFinal,ex);
            if(!fwd[0] || !fwd[1])return ACLNN_ERR_INNER_NULLPTR;
            h=fp32(hLow);vn=fp32(vnLow);
            if(!h || !vn)return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    // Preserve exact FP32 initial_state when every sequence has a single chunk,
    // avoiding BF16/FP16 quantization loss from hOptional or ChunkGatedDeltaRuleFwdH.
    if(!directKv256 && initialStateOptional){
        bool oneToOne=!cuSeqlensOptional ? (nc==1) : (static_cast<int64_t>(cuSeqlensOptional->Size()-1)==nc);
        if(cuSeqlensOptional && oneToOne){
            const size_t seqNum=cuSeqlensOptional->Size()-1;
            for(size_t s=0;s<seqNum;++s){
                const int64_t sc=((*cuSeqlensOptional)[s+1]-(*cuSeqlensOptional)[s]+63)/64;
                if(sc!=1){oneToOne=false;break;}
            }
        }
        if(oneToOne){
            h=l0op::Reshape(initialStateOptional,state,ex);
            if(!h)return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    if(!raw)raw=G;
    const auto *da=alloc(matrix,DataType::DT_FLOAT),*dv0=alloc(val,DataType::DT_FLOAT),*dqraw=alloc(key,DataType::DT_FLOAT);
    const auto *dh=alloc(state,DataType::DT_FLOAT),*dvscan=alloc(val,DataType::DT_FLOAT);
    if(!da || !dv0 || !dqraw || !dh || !dvscan)return ACLNN_ERR_INNER_NULLPTR;
    auto prepare=l0op::ChunkKdaBwdPrepare(aqkF,vn,doh,h,cuSeqlensOptional,chunkIndicesOptional,packed?"NTD":"BNSD",scale,64,stateVFirst,da,dv0,dqraw,ex);
    for(auto *x:prepare)if(!x)return ACLNN_ERR_INNER_NULLPTR;
    auto scan=l0op::ChunkGatedDeltaRuleBwdDhu(BatchView(qg,packed,ex),BatchView(kg,packed,ex),BatchView(w,packed,ex),
        BatchView(doh,packed,ex),BatchView(dv0,packed,ex),nullptr,BatchView(G,packed,ex),initialStateOptional,dhtOptional,
        cuSeqlensOptional,chunkIndicesOptional,scale,64,effectiveUseExp2,stateVFirst,BatchView(dh,packed,ex),dh0OutOptional,BatchView(dvscan,packed,ex),ex);
    if(!scan[0] || !scan[2])return ACLNN_ERR_INNER_NULLPTR;
    if (transposeState && externalDh0 && !CopyGradient(SwapStateAxes(dh0OutOptional, ex), externalDh0, ex))
        return ACLNN_ERR_INNER_NULLPTR;
    // Finalize uses V's dtype for all three model gradients. Keep each
    // value head's contribution in FP32 until after the shared reduction.
    const bool project = savedQ && !directKv256;
    const bool promote = groups > 1 || project;
    const auto gradType = promote ? DataType::DT_FLOAT : data;
    const auto *dq=directKv256?dqOut:alloc(key,gradType);
    const auto *dk=directKv256?dkOut:alloc(key,gradType);
    const auto *dv=directKv256?dvOut:alloc(val,gradType);
    const auto *db=alloc(scalar,DataType::DT_FLOAT);
    const auto *dg=(directKv256 && nativeGateRow)?dgOut:alloc(directKv256?keyTM:key,promote ? DataType::DT_FLOAT : kernelGateType);
    const auto *dA=alloc(MakeShape({H}),DataType::DT_FLOAT),*dbias=alloc(MakeShape({H,K}),DataType::DT_FLOAT);
    if(!dq || !dk || !dv || !db || !dg || !dA || !dbias)return ACLNN_ERR_INNER_NULLPTR;
    const auto *finalV = promote ? fp32(vh) : vh;
    const auto *finalRaw = promote ? fp32(raw) : raw;
    if (!finalV || !finalRaw) return ACLNN_ERR_INNER_NULLPTR;
    const auto result=l0op::ChunkKdaBwdFinalize(qh,kh,finalV,G,finalRaw,bh,aLogOptional,dtBiasOptional?bias:nullptr,akkF,vn,h,dh,dvscan,da,dqraw,
        project ? nullptr : qRstdOptional, project ? nullptr : kRstdOptional,
        cuSeqlensOptional,chunkIndicesOptional,scale,lowerBound,64,safeGate,useGateInKernel,effectiveUseExp2,stateVFirst,
        useBetaSigmoidInKernel,allowNegEigval,directKv256?layout:(packed?"NTD":"BNSD"),dq,dk,dv,db,dg,dA,dbias,ex,directKv256?layout:"");
    for(auto *x:result)if(!x)return ACLNN_ERR_INNER_NULLPTR;
    if (groups > 1) {
        dq = GroupHeads(dq, sharedKey, groups, B*hk, true, ex);
        dk = GroupHeads(dk, sharedKey, groups, B*hk, true, ex);
        if (!dq || !dk) return ACLNN_ERR_INNER_NULLPTR;
    }
    if (project) {
        dq = ApplyNormGradient(dq, sharedQ, qRstdOptional, ex);
        dk = ApplyNormGradient(dk, sharedK, kRstdOptional, ex);
        if (!dq || !dk) return ACLNN_ERR_INNER_NULLPTR;
    }
    if (promote && gateType != DataType::DT_FLOAT) {
        dg = l0op::Cast(dg, gateType, ex);
        if (!dg) return ACLNN_ERR_INNER_NULLPTR;
    }
    if(!directKv256 && (!CopyGradient(tm?SwapHeadToken(dq,packed,ex):dq,dqOut,ex) ||
       !CopyGradient(tm?SwapHeadToken(dk,packed,ex):dk,dkOut,ex) ||
       !CopyGradient(tm?SwapHeadToken(dv,packed,ex):dv,dvOut,ex) ||
       !CopyGradient(SwapHeadToken(dg,packed,ex),dgOut,ex)))return ACLNN_ERR_INNER_NULLPTR;
    if(directKv256 && !nativeGateRow && !CopyGradient(dg,dgOut,ex))return ACLNN_ERR_INNER_NULLPTR;
    if(!CopyGradient(SwapHeadToken(db,packed,ex),dbOut,ex) ||
       (dAOutOptional && !CopyGradient(dA,dAOutOptional,ex)) || (dBiasOutOptional && !CopyGradient(dbias,dBiasOutOptional,ex)))return ACLNN_ERR_INNER_NULLPTR;
    *workspaceSize=uniqueExecutor->GetWorkspaceSize();uniqueExecutor.ReleaseTo(executor);return ACLNN_SUCCESS;
}
