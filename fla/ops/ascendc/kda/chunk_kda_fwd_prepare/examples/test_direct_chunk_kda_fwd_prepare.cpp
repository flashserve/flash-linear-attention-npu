// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
// Pure C++/ACL direct launch example for chunk_kda_fwd_prepare (zero GE, zero Python).

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_kda_fwd_prepare_direct.h"

#define CHECK_ACL(expr) do {     aclError _e = (expr);     if (_e != ACL_SUCCESS) { std::fprintf(stderr, "ACL error %d at %s:%d\n", _e, __FILE__, __LINE__); std::exit(1); } } while (0)

static uint8_t *AllocZeroDev(size_t bytes)
{
    void *p = nullptr;
    CHECK_ACL(aclrtMalloc(&p, bytes > 0 ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(p, bytes > 0 ? bytes : 64, 0, bytes > 0 ? bytes : 64));
    return static_cast<uint8_t *>(p);
}

static bool RunPrepareDense(aclrtStream stream)
{
    constexpr uint32_t B = 1, HK = 4, HV = 8, T = 256, D = 128, BT = 64, NT = T / BT;
    optiling::ChunkKdaFwdPreparePlanInput in{};
    in.batch = B; in.seqNum = B; in.seqLen = T; in.qkHeadNum = HK; in.valueHeadNum = HV;
    in.totalChunks = NT; in.scale = 1.0F / std::sqrt(static_cast<float>(D));
    in.normMode = 0U; in.betaMode = 0U; in.gateMode = 0U; in.outputMode = 3U; in.useExp2 = true;
    optiling::ChunkKdaFwdPreparePlan plan{};
    if (!fla_direct::MakeChunkKdaFwdPreparePlan(in, plan)) return false;

    uint8_t *q = AllocZeroDev(B * HK * T * D * 2), *k = AllocZeroDev(B * HK * T * D * 2);
    uint8_t *v = AllocZeroDev(B * HV * T * D * 2), *g = AllocZeroDev(B * HV * T * D * 4);
    uint8_t *beta = AllocZeroDev(B * HV * T * 4);
    uint8_t *gk = AllocZeroDev(B * HV * T * D * 4), *aqk = AllocZeroDev(B * HV * T * BT * 2);
    uint8_t *akk = AllocZeroDev(B * HV * T * BT * 2), *w = AllocZeroDev(B * HV * T * D * 2);
    uint8_t *u = AllocZeroDev(B * HV * T * D * 2), *qg = AllocZeroDev(B * HV * T * D * 2);
    uint8_t *kg = AllocZeroDev(B * HV * T * D * 2), *qgS = AllocZeroDev(B * HV * T * D * 2);
    uint8_t *ws = AllocZeroDev(plan.workspaceBytes), *tilingDev = AllocZeroDev(sizeof(plan.tiling));
    CHECK_ACL(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));
    chunk_kda_fwd_prepare_direct<fla_direct::kKdaPrepTplFp32, fla_direct::kKdaPrepTplFp32,
                                 0U, 0U, 0U, true, false, 3U>
        <<<plan.blockDim, nullptr, stream>>>(
            q, k, v, g, beta, nullptr, nullptr, nullptr, nullptr,
            gk, aqk, akk, w, u, qg, kg, qgS,
            nullptr, nullptr, nullptr, nullptr, nullptr, ws, tilingDev);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    for (uint8_t *p : {q, k, v, g, beta, gk, aqk, akk, w, u, qg, kg, qgS, ws, tilingDev}) aclrtFree(p);
    std::printf("[PASS] chunk_kda_fwd_prepare dense (blocks=%u, ws=%zu)\n", plan.blockDim, plan.workspaceBytes);
    return true;
}

int main()
{
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));
    const bool ok = RunPrepareDense(stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
