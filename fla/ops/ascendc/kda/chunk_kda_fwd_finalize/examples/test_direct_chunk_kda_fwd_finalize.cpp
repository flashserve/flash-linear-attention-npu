// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
// Pure C++/ACL direct launch example for chunk_kda_fwd_finalize (zero GE, zero Python).

#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_kda_fwd_finalize_direct.h"

#define CHECK_ACL(expr) do {     aclError _e = (expr);     if (_e != ACL_SUCCESS) { std::fprintf(stderr, "ACL error %d at %s:%d\n", _e, __FILE__, __LINE__); std::exit(1); } } while (0)

static uint8_t *AllocZeroDev(size_t bytes)
{
    void *p = nullptr;
    CHECK_ACL(aclrtMalloc(&p, bytes > 0 ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(p, bytes > 0 ? bytes : 64, 0, bytes > 0 ? bytes : 64));
    return static_cast<uint8_t *>(p);
}

static bool RunFinalizeDense(aclrtStream stream)
{
    constexpr uint32_t B = 1, HV = 8, T = 256, D = 128, BT = 64, NT = T / BT;
    optiling::ChunkKdaFwdFinalizePlanInput in{};
    in.batch = B; in.seqNum = B; in.seqLen = T; in.valueHeadNum = HV; in.totalChunks = NT;
    optiling::ChunkKdaFwdFinalizePlan plan{};
    if (!fla_direct::MakeChunkKdaFwdFinalizePlan(in, plan)) return false;

    uint8_t *qgS = AllocZeroDev(B * HV * T * D * 2), *aqk = AllocZeroDev(B * HV * T * BT * 2);
    uint8_t *vNew = AllocZeroDev(B * HV * T * D * 2), *h = AllocZeroDev(B * NT * HV * D * D * 2);
    uint8_t *out = AllocZeroDev(B * T * HV * D * 2), *ws = AllocZeroDev(plan.workspaceBytes);
    uint8_t *tilingDev = AllocZeroDev(sizeof(plan.tiling));
    CHECK_ACL(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));
    chunk_kda_fwd_finalize_direct<false><<<plan.blockDim, nullptr, stream>>>(
        qgS, aqk, vNew, h, nullptr, nullptr, out, ws, tilingDev);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    for (uint8_t *p : {qgS, aqk, vNew, h, out, ws, tilingDev}) aclrtFree(p);
    std::printf("[PASS] chunk_kda_fwd_finalize dense (blocks=%u, ws=%zu)\n", plan.blockDim, plan.workspaceBytes);
    return true;
}

int main()
{
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));
    const bool ok = RunFinalizeDense(stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
