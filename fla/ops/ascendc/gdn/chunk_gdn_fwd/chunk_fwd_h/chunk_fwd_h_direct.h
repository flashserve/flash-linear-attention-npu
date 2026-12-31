// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
#pragma once

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "op_host/chunk_fwd_h_tiling_processor.h"
#include "op_kernel/chunk_fwd_h_struct.h"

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
#define FLA_DIRECT_LAUNCH 1
#include "op_kernel/chunk_fwd_h.cpp"
#undef FLA_DIRECT_LAUNCH

#if (__NPU_ARCH__ == 9201)
#define FLA_CHUNK_FWD_H_MIX __mix__(1, 1)
#else
#define FLA_CHUNK_FWD_H_MIX __mix__(1, 2)
#endif

template <int D_T_G, int V_DIM, bool USE_GK, bool USE_EXP2, bool STATE_FP32,
          bool STATE_V_FIRST, bool STORE_FINAL, bool DENSE_T16 = false, bool USE_CP = false>
__global__ FLA_CHUNK_FWD_H_MIX __schedmode__(0) __aicore__ void chunk_fwd_h_direct(
    GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk, GM_ADDR initial_state,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
    GM_ADDR final_state, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::SetSysWorkspaceForce(workspace);
    GDN::FwdHKernelArgs args{};
    GDN::UnpackChunkFwdHArgs<ChunkFwdHPlainTilingData, USE_CP>(
        args, k, w, u, g, gk, initial_state, cu_seqlens, chunk_indices,
        h, v_new, final_state, workspace, tiling);
    using Traits = GDN::FwdHKernelTraits<
        D_T_G, V_DIM, USE_GK, USE_EXP2, STATE_FP32, STATE_V_FIRST, STORE_FINAL, DENSE_T16>;
    GDN::RunFwdHTyped<typename Traits::GateT, typename Traits::CompilePolicy,
                      Traits::STATE_V_FIRST_VALUE, USE_CP>(args);
}

template <int D_T_G, int V_DIM, bool USE_GK, bool USE_EXP2, bool STATE_FP32,
          bool STATE_V_FIRST, bool STORE_FINAL = true, bool DENSE_T16 = STATE_FP32>
__global__ FLA_CHUNK_FWD_H_MIX __schedmode__(1) __aicore__ void chunk_fwd_h_cp_direct(
    GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk, GM_ADDR initial_state,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
    GM_ADDR final_state, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::SetSysWorkspaceForce(workspace);
    GDN::FwdHKernelArgs args{};
    GDN::UnpackChunkFwdHArgs<ChunkFwdHPlainTilingData, true>(
        args, k, w, u, g, gk, initial_state, cu_seqlens, chunk_indices,
        h, v_new, final_state, workspace, tiling);
    using Traits = GDN::FwdHKernelTraits<
        D_T_G, V_DIM, USE_GK, USE_EXP2, STATE_FP32, STATE_V_FIRST, STORE_FINAL, DENSE_T16>;
    GDN::RunFwdHTyped<typename Traits::GateT, typename Traits::CompilePolicy,
                      Traits::STATE_V_FIRST_VALUE, true>(args);
}
#else
#include "platform/platform_ascendc.h"
#ifndef GM_ADDR
#define GM_ADDR __gm__ uint8_t *
#endif

template <int D_T_G, int V_DIM, bool USE_GK, bool USE_EXP2, bool STATE_FP32,
          bool STATE_V_FIRST, bool STORE_FINAL, bool DENSE_T16 = false, bool USE_CP = false>
__global__ __mix__(1, 2) __schedmode__(0) __aicore__ void chunk_fwd_h_direct(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR) {}

template <int D_T_G, int V_DIM, bool USE_GK, bool USE_EXP2, bool STATE_FP32,
          bool STATE_V_FIRST, bool STORE_FINAL = true, bool DENSE_T16 = STATE_FP32>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_fwd_h_cp_direct(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR) {}
#endif

namespace fla_direct {

constexpr int kChunkFwdHTplBf16 = 10;
constexpr int kChunkFwdHTplFp32 = 30;

inline bool MakeChunkFwdHPlan(
    const optiling::ChunkFwdHTilingContext &inCtx,
    bool useG,
    bool stateFp32,
    optiling::ChunkFwdHPlan &plan,
    const char *socName = nullptr)
{
#if defined(__NPU_ARCH__)
    (void)inCtx; (void)useG; (void)stateFp32; (void)plan; (void)socName;
    return false;
#else
    const char *soc = (socName != nullptr) ? socName : aclrtGetSocName();
    auto *plat = platform_ascendc::PlatformAscendCManager::GetInstance(soc);
    if (plat == nullptr) {
        return false;
    }
    optiling::ChunkFwdHTilingContext ctx = inCtx;
    ctx.aicCoreNum = plat->GetCoreNumAic();
    ctx.libApiWorkSpaceSize = plat->GetLibApiWorkSpaceSize();
    const bool isArch22 = (plat->GetCurNpuArch() == NpuArch::DAV_2201);
    return optiling::BuildChunkFwdHPlan(ctx, isArch22, useG, stateFp32, /*saveNewValue=*/true, plan);
#endif
}

} // namespace fla_direct
