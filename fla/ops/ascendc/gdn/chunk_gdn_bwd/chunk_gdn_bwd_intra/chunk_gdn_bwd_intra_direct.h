// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "op_host/chunk_gdn_bwd_intra_tiling_processor.h"
#include "op_kernel/chunk_gdn_bwd_intra_struct.h"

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
#include "op_kernel/chunk_gdn_bwd_intra.cpp"
#undef FLA_DIRECT_LAUNCH

#if (__NPU_ARCH__ == 9201)
#define FLA_INTRA_MIX __mix__(1, 1)
#else
#define FLA_INTRA_MIX __mix__(1, 2)
#endif

template <uint32_t STRATEGY_KEY, uint32_t G_KEY,
          uint32_t MAIN_KEY, uint32_t GATE_KEY, uint32_t BETA_KEY>
__global__ FLA_INTRA_MIX __schedmode__(1) __aicore__ void chunk_gdn_bwd_intra_direct(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR a,
    GM_ADDR dO, GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR w, GM_ADDR u,
    GM_ADDR dvLocal, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)STRATEGY_KEY;
    AscendC::SetSysWorkspaceForce(workspace);
    GDN::ChunkGdnBwdIntraTilingData tilingData{};
    GDN::LoadChunkGdnBwdIntraTiling(tiling, tilingData);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    GDN::DispatchKernel<G_KEY, MAIN_KEY, GATE_KEY, BETA_KEY>(
        q, k, v, g, beta, a, dO, cuSeqlens, chunkIndices, w, u, dvLocal,
        userWorkspace, &tilingData);
}
#else
#include "platform/platform_ascendc.h"
#ifndef GM_ADDR
#define GM_ADDR __gm__ uint8_t *
#endif

template <uint32_t STRATEGY_KEY, uint32_t G_KEY,
          uint32_t MAIN_KEY, uint32_t GATE_KEY, uint32_t BETA_KEY>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_gdn_bwd_intra_direct(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR) {}
#endif

namespace fla_direct {

constexpr uint32_t kIntraDtypeBf16 = 0U;
constexpr uint32_t kIntraDtypeFp32 = 1U;

inline bool MakeChunkGdnBwdIntraPlan(
    const optiling::ChunkGdnBwdIntraPlanInput &in,
    optiling::ChunkGdnBwdIntraPlan &plan,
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
    optiling::ChunkGdnBwdIntraPlanInput req = in;
    req.cores = std::min<uint32_t>(plat->GetCoreNumAic(), plat->GetCoreNumAiv());
    req.libApiWorkspaceBytes = plat->GetLibApiWorkSpaceSize();
    req.isArch22 = (plat->GetCurNpuArch() == NpuArch::DAV_2201);
    req.isArch92 = (plat->GetCurNpuArch() == NpuArch::DAV_9201);
    return optiling::BuildChunkGdnBwdIntraPlan(req, plan);
#endif
}

} // namespace fla_direct
