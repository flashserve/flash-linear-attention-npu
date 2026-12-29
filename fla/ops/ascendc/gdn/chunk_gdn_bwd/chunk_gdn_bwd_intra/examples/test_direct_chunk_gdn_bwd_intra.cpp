// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
// Pure C++/ACL direct launch example for chunk_gdn_bwd_intra (zero GE, zero Python).

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_gdn_bwd_intra_direct.h"

#define CHECK_ACL(expr) do {     aclError _e = (expr);     if (_e != ACL_SUCCESS) { std::fprintf(stderr, "ACL error %d at %s:%d\n", _e, __FILE__, __LINE__); std::exit(1); } } while (0)

static uint8_t *AllocZeroDev(size_t bytes)
{
    void *p = nullptr;
    CHECK_ACL(aclrtMalloc(&p, bytes > 0 ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(p, bytes > 0 ? bytes : 64, 0, bytes > 0 ? bytes : 64));
    return static_cast<uint8_t *>(p);
}

// Scenario: GDN bwd intra dense BNSD, GVA ratio 2 (HK=4, HV=8), q/k/v/dO=bf16, g=fp32, beta=bf16
static bool RunIntraGva2(aclrtStream stream)
{
    constexpr int64_t B = 1, HK = 4, HV = 8, T = 256, K = 128, V = 128, BT = 64;
    optiling::ChunkGdnBwdIntraPlanInput in{};
    in.batch = B; in.qkHeads = HK; in.valueHeads = HV; in.seqlen = T;
    in.keyDim = K; in.valueDim = V; in.chunkSize = BT;
    in.layout = GDN::IntraLayout::BNSD; in.scale = 1.0F / std::sqrt(static_cast<float>(K));
    optiling::ChunkGdnBwdIntraPlan plan{};
    if (!fla_direct::MakeChunkGdnBwdIntraPlan(in, plan)) return false;

    uint8_t *q = AllocZeroDev(B * HK * T * K * 2), *k = AllocZeroDev(B * HK * T * K * 2);
    uint8_t *v = AllocZeroDev(B * HV * T * V * 2), *g = AllocZeroDev(B * HV * T * 4);
    uint8_t *beta = AllocZeroDev(B * HV * T * 2), *a = AllocZeroDev(B * HV * T * BT * 2);
    uint8_t *dO = AllocZeroDev(B * HV * T * V * 2);
    uint8_t *w = AllocZeroDev(B * HV * T * K * 2), *u = AllocZeroDev(B * HV * T * V * 2);
    uint8_t *dvLocal = AllocZeroDev(B * HV * T * V * 2);
    uint8_t *ws = AllocZeroDev(plan.workspaceBytes), *tilingDev = AllocZeroDev(sizeof(plan.tiling));
    CHECK_ACL(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));
    chunk_gdn_bwd_intra_direct<0U, 2U, fla_direct::kIntraDtypeBf16,
                               fla_direct::kIntraDtypeFp32, fla_direct::kIntraDtypeBf16>
        <<<plan.blockDim, nullptr, stream>>>(
            q, k, v, g, beta, a, dO, nullptr, nullptr, w, u, dvLocal, ws, tilingDev);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    for (uint8_t *p : {q, k, v, g, beta, a, dO, w, u, dvLocal, ws, tilingDev}) aclrtFree(p);
    std::printf("[PASS] chunk_gdn_bwd_intra GVA2 (blocks=%u, ws=%zu)\n", plan.blockDim, plan.workspaceBytes);
    return true;
}

int main()
{
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));
    const bool ok = RunIntraGva2(stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
