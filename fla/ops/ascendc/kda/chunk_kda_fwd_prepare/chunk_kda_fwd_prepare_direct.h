// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
#pragma once

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "op_host/chunk_kda_fwd_prepare_tiling_processor.h"
#include "op_kernel/chunk_kda_fwd_prepare_tiling_fields.h"

#if defined(__NPU_ARCH__)
#include "kernel_operator.h"
#ifndef ASCENDC_TPL_KERNEL
#define ASCENDC_TPL_KERNEL
#endif
using AscendC::DT_FLOAT; using AscendC::DT_FLOAT16; using AscendC::DT_INT8;
using AscendC::DT_INT32; using AscendC::DT_UINT8; using AscendC::DT_INT16;
using AscendC::DT_UINT16; using AscendC::DT_INT64; using AscendC::DT_UINT32;
using AscendC::DT_UINT64; using AscendC::DT_DOUBLE; using AscendC::DT_BOOL;
using AscendC::DT_BF16; using AscendC::DT_INT4; using AscendC::DT_UINT1;
using AscendC::DT_INT2; using AscendC::DT_COMPLEX32; using AscendC::DT_COMPLEX64;
using AscendC::DT_HIFLOAT8; using AscendC::DT_FLOAT8_E5M2; using AscendC::DT_FLOAT8_E4M3FN;
using AscendC::DT_FLOAT4_E2M1; using AscendC::DT_FLOAT4_E1M2;
#if (__NPU_ARCH__ == 2201)
#define CHUNK_KDA_PREPARE_RUNTIME_KEYS 1
#endif
#define FLA_DIRECT_LAUNCH 1
#include "op_kernel/chunk_kda_fwd_prepare.cpp"
#undef FLA_DIRECT_LAUNCH

#if (__NPU_ARCH__ == 9201)
#define FLA_KDA_PREP_MIX __mix__(1, 1)
#else
#define FLA_KDA_PREP_MIX __mix__(1, 2)
#endif

template <int D_T_GATE, int D_T_BETA, uint32_t NORM_MODE, uint32_t BETA_MODE,
          uint32_t GATE_MODE, bool USE_EXP2 = true, bool SAFE_GATE = false, uint32_t OUTPUT_MODE = 3U>
__global__ FLA_KDA_PREP_MIX __schedmode__(1) __aicore__ void chunk_kda_fwd_prepare_direct(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR w, GM_ADDR u, GM_ADDR qg,
    GM_ADDR kg, GM_ADDR qg_scaled, GM_ADDR q_hat, GM_ADDR k_hat,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_eff, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::SetSysWorkspaceForce(workspace);
    KdaPrepare::PrepareTilingWire wire{};
    KdaPrepare::LoadPrepareWireFromGm(tiling, wire);
    KdaPrepare::PrepareKernelArgs args{};
    if (!KdaPrepare::UnpackPrepareArgs(args, q, k, v, g, beta, a_log, dt_bias, cu_seqlens,
                                       chunk_indices, gk, aqk, akk, w, u, qg, kg, qg_scaled,
                                       q_hat, k_hat, q_rstd, k_rstd, beta_eff, workspace, wire)) {
        return;
    }
#if (__NPU_ARCH__ == 2201)
    using GateT = typename std::conditional<(D_T_GATE == 30), float, bfloat16_t>::type;
    using BetaT = typename std::conditional<(D_T_BETA == 30), float, bfloat16_t>::type;
    KdaPrepare::Arch22::Run<NORM_MODE, GATE_MODE, GateT, BetaT>(args);
#else
    using Policy = KdaPrepare::PrepareCompilePolicy<
        static_cast<KdaPrepare::QkNormMode>(NORM_MODE),
        static_cast<KdaPrepare::BetaMode>(BETA_MODE),
        static_cast<KdaPrepare::GateMode>(GATE_MODE), USE_EXP2, SAFE_GATE,
        static_cast<KdaPrepare::OutputMode>(OUTPUT_MODE)>;
    using GateT = typename KdaPrepare::PrepareStorageType<D_T_GATE>::type;
    using BetaT = typename KdaPrepare::PrepareStorageType<D_T_BETA>::type;
    KdaPrepare::RunPrepare<GateT, BetaT, Policy>(args);
#endif
}
#else
#include "platform/platform_ascendc.h"
#ifndef GM_ADDR
#define GM_ADDR __gm__ uint8_t *
#endif

template <int D_T_GATE, int D_T_BETA, uint32_t NORM_MODE, uint32_t BETA_MODE,
          uint32_t GATE_MODE, bool USE_EXP2 = true, bool SAFE_GATE = false, uint32_t OUTPUT_MODE = 3U>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_kda_fwd_prepare_direct(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR) {}
#endif

namespace fla_direct {

constexpr int kKdaPrepTplBf16 = 10;
constexpr int kKdaPrepTplFp32 = 30;

inline bool MakeChunkKdaFwdPreparePlan(
    const optiling::ChunkKdaFwdPreparePlanInput &in,
    optiling::ChunkKdaFwdPreparePlan &plan,
    const char *socName = nullptr)
{
#if defined(__NPU_ARCH__)
    (void)in; (void)plan; (void)socName;
    return false;
#else
    const char *soc = (socName != nullptr) ? socName : aclrtGetSocName();
    auto *plat = platform_ascendc::PlatformAscendCManager::GetInstance(soc);
    if (plat == nullptr) {
        return false;
    }
    optiling::ChunkKdaFwdPreparePlanInput req = in;
    req.aicCoreNum = plat->GetCoreNumAic();
    req.libApiWorkspaceBytes = plat->GetLibApiWorkSpaceSize();
    req.isArch22 = (plat->GetCurNpuArch() == NpuArch::DAV_2201);
    req.isArch92 = (plat->GetCurNpuArch() == NpuArch::DAV_9201);
    return optiling::BuildChunkKdaFwdPreparePlan(req, plan);
#endif
}

} // namespace fla_direct
