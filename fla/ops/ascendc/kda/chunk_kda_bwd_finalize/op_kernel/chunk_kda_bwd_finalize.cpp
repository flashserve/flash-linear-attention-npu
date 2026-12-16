/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "kernel_operator.h"
// CANN uses this declaration in the generated MIX wrapper.
#include "lib/matmul_intf.h"

#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 3510)
#include "arch22/chunk_kda_bwd_finalize.h"
#include "arch22/chunk_kda_bwd_finalize_general_launch.h"
#include "arch22/pipeline64/public_launch.h"

extern "C" __global__ __aicore__ void chunk_kda_bwd_finalize(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk,
    GM_ADDR rawG, GM_ADDR beta, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR akk, GM_ADDR vNew, GM_ADDR h, GM_ADDR dh,
    GM_ADDR dvScan, GM_ADDR dAqk, GM_ADDR dqRaw,
    GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR partialA, GM_ADDR partialBias,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dBeta,
    GM_ADDR dG, GM_ADDR dALog, GM_ADDR dDtBias, GM_ADDR partialAOut, GM_ADDR partialBiasOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(KDA::Arch22::FinalizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(KDA::Arch22::FinalizeTilingData, t, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_Q) || ORIG_DTYPE_Q == DT_FLOAT
    KERNEL_TASK_TYPE(201,KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(202,KERNEL_TYPE_AIV_ONLY);
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201
    KERNEL_TASK_TYPE(203,KERNEL_TYPE_MIX_AIC_1_2);
#endif
    KERNEL_TASK_TYPE(302,KERNEL_TYPE_MIX_AIC_1_2);
    if (TILING_KEY_IS(201) || TILING_KEY_IS(202) ||
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201
        TILING_KEY_IS(203) ||
#endif
        TILING_KEY_IS(301) || TILING_KEY_IS(302)) {
        KDA::Arch22::GeneralBwdFinalizeBuffers b{};
        b.qHat=q;b.kHat=k;b.v=v;b.gk=gk;b.betaEff=beta;b.akk=akk;b.vNew=vNew;b.h=h;b.dh=dh;
        b.dvScan=dvScan;b.dAqk=dAqk;b.dqRaw=dqRaw;b.qRstd=qRstd;b.kRstd=kRstd;
        b.rawGate=rawG;b.aLog=aLog;b.bias=dtBias;b.dq=dq;b.dk=dk;b.dv=dv;b.dg=dG;b.dbeta=dBeta;
        if(TILING_KEY_IS(301) || TILING_KEY_IS(302)) {
            KDA::Arch22::Pipeline64::RunPublicFixed<DTYPE_V,DTYPE_RAW_G,DTYPE_BETA>(
                b,cuSeqlens,chunkIndices,partialAOut,partialBiasOut,userWorkspace,t);
            const bool kv256=(t.keyDim==256 && t.valueDim==256);
            if(!kv256 || t.gateMode) {
                // All producer groups publish their unique partials before any
                // AIV begins the per-head reduction. Batch scheduling is set by
                // the tiling callback; every AIC and AIV enters this barrier.
                AscendC::SyncAll<false>();
                if ASCEND_IS_AIV {
                    AscendC::TPipe reducePipe;
                    KDA::Arch22::GeneralBwdFinalize<DTYPE_V,DTYPE_RAW_G,DTYPE_BETA> reducer;
                    reducer.Init(reducePipe);
                    for(uint32_t head=AscendC::GetBlockIdx();head<t.heads;head+=2*t.pipeline.blocks)
                        reducer.ReduceParameters(t.chunks,t.heads,head,t.keyDim,
                            partialAOut,partialBiasOut,dALog,dDtBias);
                }
            } else if ASCEND_IS_AIV {
                AscendC::TPipe zeroPipe;
                AscendC::TBuf<AscendC::TPosition::VECCALC> zBuf;
                zeroPipe.InitBuffer(zBuf,1024);
                auto z=zBuf.Get<float>();
                AscendC::Duplicate(z,0.f,256);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::GlobalTensor<float> daGm,dbGm;
                daGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dALog));
                dbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dDtBias));
                AscendC::DataCopyExtParams cpBias{1,t.keyDim*4,0,0,0};
                for(uint32_t head=AscendC::GetBlockIdx();head<t.heads;head+=2*t.pipeline.blocks) {
                    AscendC::DataCopyPad(dbGm[uint64_t(head)*t.keyDim],z,cpBias);
                }
                if(AscendC::GetBlockIdx()==0) {
                    for(uint32_t h0=0;h0<t.heads;h0+=256) {
                        const uint32_t n=t.heads-h0<256?t.heads-h0:256;
                        AscendC::DataCopyExtParams cpA{1,n*4,0,0,0};
                        AscendC::DataCopyPad(daGm[h0],z,cpA);
                    }
                }
            }
            return;
        }
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201
        if(TILING_KEY_IS(203)) {
            if ASCEND_IS_AIV {
                KDA::Arch22::RunGeneralBwdFinalize<DTYPE_V,DTYPE_RAW_G,DTYPE_BETA>(
                    b,cuSeqlens,chunkIndices,partialA,partialBias,partialAOut,partialBiasOut,
                    dALog,dDtBias,userWorkspace,t,false,
                    AscendC::GetBlockIdx(),t.usedCoreNum*2);
            }
            // The producer AIVs and their paired AIC all enter the same
            // proven MIX barrier before any parameter partial is consumed.
            AscendC::SyncAll<false>();
            if ASCEND_IS_AIV {
                AscendC::TPipe reducePipe;
                KDA::Arch22::GeneralBwdFinalize<DTYPE_V,DTYPE_RAW_G,DTYPE_BETA> reducer;
                reducer.Init(reducePipe);
                for(uint32_t head=AscendC::GetBlockIdx();
                    head<t.heads;head+=t.usedCoreNum*2)
                    reducer.ReduceParameters(t.chunks,t.heads,head,t.keyDim,
                        partialAOut,partialBiasOut,dALog,dDtBias);
            }
            return;
        }
#endif
        KDA::Arch22::RunGeneralBwdFinalize<DTYPE_V,DTYPE_RAW_G,DTYPE_BETA>(b,cuSeqlens,chunkIndices,
            partialA,partialBias,partialAOut,partialBiasOut,dALog,dDtBias,userWorkspace,t,TILING_KEY_IS(202));return;
    }

#endif
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_Q) || ORIG_DTYPE_Q != DT_FLOAT
    KDA::Arch22::FinalizeTailArgs tail{
        reinterpret_cast<uint64_t>(rawG), reinterpret_cast<uint64_t>(aLog),
        reinterpret_cast<uint64_t>(dtBias), reinterpret_cast<uint64_t>(kRstd),
        reinterpret_cast<uint64_t>(dk), reinterpret_cast<uint64_t>(dG),
        reinterpret_cast<uint64_t>(dBeta), reinterpret_cast<uint64_t>(userWorkspace + t.partialOffset),
        reinterpret_cast<uint64_t>(dALog), reinterpret_cast<uint64_t>(dDtBias),
        t.lowerBound, t.betaMode};
    if (TILING_KEY_IS(101)) {
        KDA::Arch22::RunFinalize<false, DTYPE_BETA>(
            k, v, gk, akk, vNew, h, dh, dvScan, beta, dv, q, dqRaw,
            t.scale, dAqk, dq, qRstd, cuSeqlens, chunkIndices,
            userWorkspace, nullptr, nullptr, t, tail);
    } else if (TILING_KEY_IS(102)) {
        KDA::Arch22::RunFinalize<true, DTYPE_BETA>(
            k, v, gk, akk, vNew, h, dh, dvScan, beta, dv, q, dqRaw,
            t.scale, dAqk, dq, qRstd, cuSeqlens, chunkIndices,
            userWorkspace, nullptr, nullptr, t, tail);
    }
#endif
}
#else

#include "chunk_kda_bwd_finalize_struct.h"
#include "arch35/chunk_kda_bwd_finalize_cube.h"
#include "arch35/chunk_kda_bwd_finalize_vector.h"

namespace KDA {

__aicore__ inline void ChunkKdaBwdFinalizeImpl(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR beta, GM_ADDR akk,
    GM_ADDR vNew, GM_ADDR h, GM_ADDR dh, GM_ADDR dvScan,
    GM_ADDR dAqk, GM_ADDR dqRaw, GM_ADDR qRstd, GM_ADDR dq, GM_ADDR dv,
    GM_ADDR kRstd, GM_ADDR dk, GM_ADDR dBeta,
    GM_ADDR rawG, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR dG,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR workspace,
    const ChunkKdaBwdFinalizeTilingData *tiling)
{
    if ASCEND_IS_AIC {
        ChunkKdaBwdFinalizeCubeStage10 cube;
        cube.Init(v, akk, vNew, h, dh, dvScan, cuSeqlens, chunkIndices,
                  workspace, tiling);
        cube.Process();
    }
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        ChunkKdaBwdFinalizeVectorStage12 vector;
        vector.Init(q, k, v, gk, beta, h, dh, dAqk, dqRaw, qRstd, dq, dv,
                    kRstd, dk, dBeta,
                    rawG, aLog, dtBias, dG,
                    cuSeqlens, chunkIndices,
                    workspace, tiling, &pipe);
        vector.Process();
    }
}

} // namespace KDA

extern "C" __global__ __aicore__ void chunk_kda_bwd_finalize(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk,
    GM_ADDR rawG, GM_ADDR beta, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR akk, GM_ADDR vNew, GM_ADDR h, GM_ADDR dh,
    GM_ADDR dvScan, GM_ADDR dAqk, GM_ADDR dqRaw,
    GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR partialA, GM_ADDR partialBias,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dBeta,
    GM_ADDR dG, GM_ADDR dALog, GM_ADDR dDtBias, GM_ADDR partialAOut, GM_ADDR partialBiasOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(KDA::ChunkKdaBwdFinalizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(KDA::ChunkKdaBwdFinalizeTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (TILING_KEY_IS(1) || TILING_KEY_IS(2) ||
        TILING_KEY_IS(3) || TILING_KEY_IS(4)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
        GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
        KDA::ChunkKdaBwdFinalizeImpl(
            q, k, v, gk, beta, akk, vNew, h, dh, dvScan,
            dAqk, dqRaw, qRstd, dq, dv, kRstd, dk, dBeta,
            rawG, aLog, dtBias, dG,
            cuSeqlens, chunkIndices, userWorkspace, &tilingData);
        // Only AIVs produce the partials. AIV-only SyncAll uses flag 14,
        // which no earlier AIC->AIV handoff uses. MIX SyncAll uses 12/13
        // and would consume the final, unspent ZB_FREE credits instead.
        AscendC::SyncAll<true>();
        if ASCEND_IS_AIV {
            KDA::FinalizeStage12(userWorkspace, dALog, dDtBias, tilingData);
        }
    }
}

#endif
