// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
#pragma once

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "op_host/chunk_kda_fwd_finalize_tiling_processor.h"
#include "op_kernel/chunk_kda_fwd_finalize_struct.h"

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
#include "op_kernel/chunk_kda_fwd_finalize.cpp"
#undef FLA_DIRECT_LAUNCH

template <bool USE_AIV_INPUT_MOVER = false>
__global__ __aicore__ void chunk_kda_fwd_finalize_direct(
    GM_ADDR qg_scaled, GM_ADDR aqk, GM_ADDR v_new, GM_ADDR h,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR attn_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KdaFinalize::ChunkKdaFwdFinalizeTilingData td{};
    KdaFinalize::LoadFinalizeTilingFromGm(tiling, td);
    KdaFinalize::FinalizeArgs args{};
    KdaFinalize::UnpackFinalizeArgs(args, qg_scaled, aqk, v_new, h, cu_seqlens, chunk_indices, attn_out, td);
    constexpr bool kUseAivInputMover =
#if (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
        USE_AIV_INPUT_MOVER;
#else
        false;
#endif
    KdaFinalize::DispatchFinalize<kUseAivInputMover>(args);
}
#else
#include "platform/platform_ascendc.h"
#ifndef GM_ADDR
#define GM_ADDR __gm__ uint8_t *
#endif

template <bool USE_AIV_INPUT_MOVER = false>
__global__ __aicore__ void chunk_kda_fwd_finalize_direct(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR) {}
#endif

namespace fla_direct {

inline bool MakeChunkKdaFwdFinalizePlan(
    const optiling::ChunkKdaFwdFinalizePlanInput &in,
    optiling::ChunkKdaFwdFinalizePlan &plan,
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
    optiling::ChunkKdaFwdFinalizePlanInput req = in;
    req.aicCoreNum = plat->GetCoreNumAic();
    req.libApiWorkspaceBytes = plat->GetLibApiWorkSpaceSize();
    req.isNonArch22 = (plat->GetCurNpuArch() == NpuArch::DAV_3510 ||
                       plat->GetCurNpuArch() == NpuArch::DAV_9201);
    return optiling::BuildChunkKdaFwdFinalizePlan(req, plan);
#endif
}

} // namespace fla_direct
