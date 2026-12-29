/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_CHUNK32_DIRECT_H
#define CHUNK_GATED_DELTA_RULE_FWD_CHUNK32_DIRECT_H

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#ifndef FLA_DIRECT_LAUNCH
#define FLA_DIRECT_LAUNCH 1
#endif
#include "op_host/op_tiling/arch35/chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_chunk32_tiling_processor.h"

#if !defined(__NPU_ARCH__)
#include "platform/platform_ascendc.h"
#endif

namespace fla::direct {

using ChunkGatedDeltaRuleFwdChunk32Plan = optiling::ChunkGatedDeltaRuleFwdChunk32Plan;

inline bool MakeChunkGatedDeltaRuleFwdChunk32Plan(
    int64_t batch, int64_t keyHeads, int64_t valueHeads, int64_t tokens,
    float scale, bool hasInitial, bool initialFp32, bool finalFp32,
    bool stateVFirst, bool allowNegEigval,
    bool exportL2, bool exportGCumsum, bool exportH, bool exportBetaEff,
    bool isVarlen, int64_t seqCount,
    ChunkGatedDeltaRuleFwdChunk32Plan &plan)
{
#if defined(__NPU_ARCH__)
    (void)batch; (void)keyHeads; (void)valueHeads; (void)tokens; (void)scale;
    (void)hasInitial; (void)initialFp32; (void)finalFp32; (void)stateVFirst;
    (void)allowNegEigval; (void)exportL2; (void)exportGCumsum; (void)exportH;
    (void)exportBetaEff; (void)isVarlen; (void)seqCount; (void)plan;
    return false;
#else
    const char *socName = aclrtGetSocName();
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    if (platform == nullptr || platform->GetCurNpuArch() != NpuArch::DAV_3510) {
        return false;
    }
    return optiling::BuildChunkGatedDeltaRuleFwdChunk32Plan(
        batch, keyHeads, valueHeads, tokens, scale, hasInitial, initialFp32, finalFp32,
        stateVFirst, allowNegEigval, exportL2, exportGCumsum, exportH, exportBetaEff,
        isVarlen, seqCount,
        static_cast<uint32_t>(platform->GetCoreNumAic()),
        static_cast<size_t>(platform->GetLibApiWorkSpaceSize()), plan);
#endif
}

} // namespace fla::direct

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "kernel_operator.h"
#include "op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32.h"
#endif

template <bool FAST_INFER = true>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_gated_delta_rule_fwd_chunk32_direct(
    __gm__ uint8_t *q, __gm__ uint8_t *k, __gm__ uint8_t *v,
    __gm__ uint8_t *raw_g, __gm__ uint8_t *beta_bf16, __gm__ uint8_t *initial_state,
    __gm__ uint8_t *cu_seqlens, __gm__ uint8_t *o, __gm__ uint8_t *final_state,
    __gm__ uint8_t *g_cumsum_bth, __gm__ uint8_t *A,
    __gm__ uint8_t *q_hat, __gm__ uint8_t *k_hat, __gm__ uint8_t *q_rstd, __gm__ uint8_t *k_rstd,
    __gm__ uint8_t *h, __gm__ uint8_t *beta_eff,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::SetSysWorkspaceForce(workspace);
    ChunkGatedDeltaRuleFwd32TilingData td{};
    AscendC::GlobalTensor<uint32_t> in;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tiling));
    auto *dst = reinterpret_cast<uint8_t *>(&td);
    constexpr uint32_t words = sizeof(ChunkGatedDeltaRuleFwd32TilingData) / 4U;
    for (uint32_t i = 0; i < words; ++i) {
        const uint32_t w = in.GetValue(i);
        __builtin_memcpy(dst + i * 4U, &w, 4U);
    }
    GdnFwd32::Kernel<FAST_INFER> op;
    op.Init(q, k, v, raw_g, beta_bf16, initial_state, cu_seqlens,
            o, final_state, g_cumsum_bth, A, q_hat, k_hat, q_rstd, k_rstd, h, beta_eff, td);
    op.Process();
#else
    (void)q; (void)k; (void)v; (void)raw_g; (void)beta_bf16; (void)initial_state;
    (void)cu_seqlens; (void)o; (void)final_state; (void)g_cumsum_bth; (void)A;
    (void)q_hat; (void)k_hat; (void)q_rstd; (void)k_rstd; (void)h; (void)beta_eff;
    (void)workspace; (void)tiling;
#endif
}

#endif // CHUNK_GATED_DELTA_RULE_FWD_CHUNK32_DIRECT_H
