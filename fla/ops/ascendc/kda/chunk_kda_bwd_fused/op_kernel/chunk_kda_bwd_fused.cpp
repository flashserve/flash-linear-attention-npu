#include "common_headers.h"

#if KDA_BWD_FUSED_COMPILE
#include "arch35/sequence.h"
#include "arch35/cube_schedule.h"
#include "arch35/vector_schedule.h"

namespace {
using namespace KdaBackward;

// Reuse the fixed channels only after both sides have drained the previous task.
__aicore__ inline void FinishTask()
{
    AscendC::PipeBarrier<PIPE_ALL>();
    if ASCEND_IS_AIC {
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(MTE3toMTE1_UBRelease);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(MTE3toMTE1_UBRelease + 16);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::CrossCoreSetFlag<4, PIPE_FIX>(FIXtoMTE3_UBReady);
        AscendC::CrossCoreSetFlag<4, PIPE_FIX>(FIXtoMTE3_UBReady + 16);
    }
    if ASCEND_IS_AIV {
        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(MTE3toMTE1_UBRelease);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(FIXtoMTE3_UBReady);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Stage just the final short tile. Both AIVs and Cube consume the padded tile.
template <bool Wide, class KernelT>
__aicore__ inline void StageTail(KernelT &k)
{
    auto &seq = k.seq;
    if ASCEND_IS_AIV {
        if (AscendC::GetSubBlockIdx() == 0) {
            seq.template Pad<bfloat16_t>(k.q_gm, Q, 128);
            seq.template Pad<bfloat16_t>(k.k_gm, K, 128);
            seq.template Pad<bfloat16_t>(k.v_gm, V, 128);
            seq.template Pad<bfloat16_t>(k.qg_scaled_gm, QG, 128);
            seq.template Pad<bfloat16_t>(k.kg_gm, KG, 128);
            seq.template Pad<bfloat16_t>(k.vNew_gm, VN, 128);
            seq.template Pad<bfloat16_t>(k.aqk_gm, AQK, 32);
            seq.template Pad<bfloat16_t>(k.akk_gm, AKK, 32);
            seq.template Pad<bfloat16_t>(k.dO_gm, DO, 128, k.headNum);
            seq.template Pad<float>(k.gk_gm, G, 128);
            seq.template Pad<float>(k.beta_gm, BETA, 1);
            seq.template Pad<float>(k.q_rstd_gm, QR, 1);
            seq.template Pad<float>(k.k_rstd_gm, KR, 1);
            using Gate = typename std::conditional<Wide, float, bfloat16_t>::type;
            seq.template Pad<Gate>(k.rawG_gm, RAW, 128, k.headNum);
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(0);
        } else {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(16);
        }
    }
    if ASCEND_IS_AIC {
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(0);
        AscendC::CrossCoreSetFlag<4, PIPE_MTE2>(16);
    }
}

template <bool Wide>
__aicore__ inline void RunTask(uint64_t task, const __gm__ ChunkKdaBwdFusedTilingData *td,
                              GM_ADDR ranges, GM_ADDR workspace, GM_ADDR q, GM_ADDR k, GM_ADDR v,
                              GM_ADDR beta, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR qgScaled,
                              GM_ADDR kg, GM_ADDR vNew, GM_ADDR h, GM_ADDR dO, GM_ADDR rawG,
                              GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR qRstd, GM_ADDR kRstd,
                              GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR db, GM_ADDR dg, GM_ADDR dA, GM_ADDR dBias)
{
#ifdef __DAV_C310_VEC__
    Vector<Wide> kernel;
#else
    Cube<Wide> kernel;
#endif
    kernel.seqlen = td->seqLen;
    kernel.headNum = td->headNum;
    const uint64_t scaleBits = td->scale;
    const uint64_t lowerBoundBits = td->lowerBound;
    kernel.scale = *reinterpret_cast<const float *>(&scaleBits);
    kernel.lowerBound = *reinterpret_cast<const float *>(&lowerBoundBits);
    kernel.aqk_gm = reinterpret_cast<uint64_t>(aqk);
    kernel.vNew_gm = reinterpret_cast<uint64_t>(vNew);
    kernel.dO_gm = reinterpret_cast<uint64_t>(dO);
    kernel.h_gm = reinterpret_cast<uint64_t>(h);
    kernel.qg_scaled_gm = reinterpret_cast<uint64_t>(qgScaled);
    kernel.kg_gm = reinterpret_cast<uint64_t>(kg);
    kernel.gk_gm = reinterpret_cast<uint64_t>(gk);
    kernel.q_gm = reinterpret_cast<uint64_t>(q);
    kernel.k_gm = reinterpret_cast<uint64_t>(k);
    kernel.v_gm = reinterpret_cast<uint64_t>(v);
    kernel.akk_gm = reinterpret_cast<uint64_t>(akk);
    kernel.rawG_gm = reinterpret_cast<uint64_t>(rawG);
    kernel.beta_gm = reinterpret_cast<uint64_t>(beta);
    kernel.aLog_gm = reinterpret_cast<uint64_t>(aLog);
    kernel.dtBias_gm = reinterpret_cast<uint64_t>(dtBias);
    kernel.q_rstd_gm = reinterpret_cast<uint64_t>(qRstd);
    kernel.k_rstd_gm = reinterpret_cast<uint64_t>(kRstd);
    kernel.dq_gm = reinterpret_cast<uint64_t>(dq);
    kernel.dk_gm = reinterpret_cast<uint64_t>(dk);
    kernel.dv_gm = reinterpret_cast<uint64_t>(dv);
    kernel.db_gm = reinterpret_cast<uint64_t>(db);
    kernel.dg_gm = reinterpret_cast<uint64_t>(dg);
    GM_ADDR tail = workspace;
    if (td->taskCount > td->headNum)
        tail += td->taskCount * 2 * GateWidth * sizeof(float);
    kernel.seq.Init(task, kernel.headNum, kernel.seqlen, ranges, tail);
    kernel.chunkNum = ranges ? (kernel.seq.length + 31) / 32 : td->chunkNum;
    if (kernel.chunkNum == 0) return;
    if (kernel.seq.tail)
        StageTail<Wide>(kernel);
#ifdef __DAV_C310_VEC__
    if (td->taskCount == td->headNum) {
        kernel.dA_gm = reinterpret_cast<uint64_t>(dA);
        kernel.dBias_gm = reinterpret_cast<uint64_t>(dBias);
    } else {
        const uint64_t sequences = td->taskCount / td->headNum;
        const uint64_t slot = kernel.seq.head * sequences + task / td->headNum;
        kernel.gatePartial = reinterpret_cast<__gm__ float *>(workspace) + slot * 2 * GateWidth;
    }
    AscendC::Duplicate(kernel.GateSum(kernel.fin_vec_in), 0.0f, 72);
    AscendC::Duplicate(kernel.GateSum(kernel.fin_vec_in_u1), 0.0f, 64);
    // Zero the persistent dH once per head before the reverse scan.
    AscendC::Duplicate(kernel.template KdaUB<float>(30, 32 * 1024), 0.0f, 8192);
    AscendC::Duplicate(kernel.template KdaUB<bfloat16_t>(kernel.dhu_state, 16 * 1024), static_cast<bfloat16_t>(0),
                       8192);
    if (kernel.dhu_state_u1 != kernel.dhu_state) {
        AscendC::Duplicate(kernel.template KdaUB<bfloat16_t>(kernel.dhu_state_u1, 16 * 1024),
                           static_cast<bfloat16_t>(0), 8192);
    }
    AscendC::Duplicate(kernel.template KdaUB<float>(kernel.gate_suffix_vec, 512), 0.0f, 128);
    AscendC::Duplicate(kernel.template KdaUB<float>(kernel.gate_suffix_vec_u1, 512), 0.0f, 128);
#endif
    kernel.Process((kernel.chunkNum + 1) / 2);
}

#ifdef __DAV_C310_VEC__
// One writer per head, always reducing in (sequence, subblock) order.
__aicore__ inline void ReduceGate(GM_ADDR partials, GM_ADDR dA, GM_ADDR dBias,
                                  const __gm__ ChunkKdaBwdFusedTilingData *td)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<true>();
    AscendC::GlobalTensor<float> src, da, bias;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partials));
    da.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dA));
    bias.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dBias));
    constexpr uint32_t tile = 64;
    AscendC::LocalTensor<float> sum(AscendC::TPosition::VECCALC, 0, GateWidth);
    AscendC::LocalTensor<float> buf(AscendC::TPosition::VECCALC, 1024, tile * GateWidth);
    const uint64_t rows = 2 * (td->taskCount / td->headNum);
    for (uint64_t h = AscendC::GetBlockIdx(); h < td->headNum; h += 2 * td->blockNum) {
        AscendC::Duplicate(sum, 0.0f, GateWidth);
        for (uint64_t start = 0; start < rows; start += tile) {
            const uint32_t n = rows - start < tile ? rows - start : tile;
            AscendC::DataCopy(buf, src[(h * rows + start) * GateWidth], n * GateWidth);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t i = 0; i < n; ++i) {
                AscendC::Add(sum, sum, buf[i * GateWidth], GateWidth);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopyPad(da[h], sum, AscendC::DataCopyExtParams{1, sizeof(float), 0, 0, 0});
        AscendC::DataCopy(bias[h * 128], sum[16], 128);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}
#endif
} // namespace
#endif

extern "C" __global__ __aicore__ void
chunk_kda_bwd_fused(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR qg,
                    GM_ADDR kg, GM_ADDR vNew, GM_ADDR h, GM_ADDR dO, GM_ADDR rawG, GM_ADDR aLog, GM_ADDR dtBias,
                    GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR ranges, GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR db,
                    GM_ADDR dg, GM_ADDR dA, GM_ADDR dBias, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::AscendCUtils::SetOverflow(1);
#ifndef __DAV_C310_VEC__
    AscendC::SetMMLayoutTransform(true);
#endif

    REGISTER_TILING_DEFAULT(ChunkKdaBwdFusedTilingData);
#if KDA_BWD_FUSED_COMPILE
    const auto *tilingData = reinterpret_cast<const __gm__ ChunkKdaBwdFusedTilingData *>(tiling);
    GM_ADDR scratch = nullptr;
    if (workspace != nullptr) {
        AscendC::SetSysWorkspace(workspace);
        scratch = AscendC::GetUserWorkspace(workspace);
    }
    uint64_t block = AscendC::GetBlockIdx();
    if ASCEND_IS_AIV {
        block /= AscendC::GetSubBlockNum();
    }
    for (uint64_t task = block; task < tilingData->taskCount; task += tilingData->blockNum) {
        if (task != block) FinishTask();
        if (TILING_KEY_IS(0)) {
            RunTask<false>(task, tilingData, ranges, scratch, q, k, v, beta, gk, aqk, akk, qg, kg, vNew,
                            h, dO, rawG, aLog, dtBias, qRstd, kRstd, dq, dk, dv, db, dg, dA, dBias);
        } else if (TILING_KEY_IS(1)) {
            RunTask<true>(task, tilingData, ranges, scratch, q, k, v, beta, gk, aqk, akk, qg, kg, vNew,
                           h, dO, rawG, aLog, dtBias, qRstd, kRstd, dq, dk, dv, db, dg, dA, dBias);
        }
    }
#ifdef __DAV_C310_VEC__
    if (tilingData->taskCount > tilingData->headNum) {
        ReduceGate(scratch, dA, dBias, tilingData);
    }
#endif
#else
    (void)tiling;
#endif
}

#undef KDA_BWD_FUSED_COMPILE
