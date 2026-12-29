/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_gated_delta_rule_bwd_finalize_direct.h"

#define ACL_CHECK(expr)                                                               \
    do {                                                                              \
        aclError _err = (expr);                                                       \
        if (_err != ACL_SUCCESS) {                                                    \
            std::fprintf(stderr, "ACL error %d at %s:%d\n", _err, __FILE__, __LINE__); \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

int main()
{
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    constexpr int64_t B = 1, HK = 2, HV = 4, T = 128, K = 128, V = 128, BT = 64;
    constexpr int64_t NT = (T + BT - 1) / BT;
    fla::direct::ChunkGatedDeltaRuleBwdFinalizePlan plan{};
    if (!fla::direct::MakeChunkGatedDeltaRuleBwdFinalizePlan(
            B, HK, HV, T, K, V, BT, /*isVariable=*/false, B, NT,
            /*stateVFirst=*/false, GDN::FinalizeLayout::BNSD, 0.0883883476f,
            /*gIsFp32=*/true, plan)) {
        std::fprintf(stderr, "MakeChunkGatedDeltaRuleBwdFinalizePlan failed\n");
        return 1;
    }

    auto alloc = [](size_t bytes) {
        void *p = nullptr;
        ACL_CHECK(aclrtMalloc(&p, bytes > 0 ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemset(p, bytes > 0 ? bytes : 64, 0, bytes > 0 ? bytes : 64));
        return static_cast<uint8_t *>(p);
    };

    uint8_t *q = alloc(B * HK * T * K * 2);
    uint8_t *k = alloc(B * HK * T * K * 2);
    uint8_t *v = alloc(B * HV * T * V * 2);
    uint8_t *vNew = alloc(B * HV * T * V * 2);
    uint8_t *dO = alloc(B * HV * T * V * 2);
    uint8_t *du = alloc(B * HV * T * V * 2);
    uint8_t *g = alloc(B * HV * T * 4);
    uint8_t *beta = alloc(B * HV * T * 4);
    uint8_t *h = alloc(B * NT * HV * K * V * 2);
    uint8_t *dh = alloc(B * NT * HV * K * V * 2);
    uint8_t *A = alloc(B * HV * T * BT * 2);
    uint8_t *dq = alloc(B * HK * T * K * 2);
    uint8_t *dk = alloc(B * HK * T * K * 2);
    uint8_t *dv = alloc(B * HV * T * V * 2);
    uint8_t *dbeta = alloc(B * HV * T * 4);
    uint8_t *dg = alloc(B * HV * T * 4);
    uint8_t *ws = alloc(plan.workspaceSize);
    uint8_t *tilingDev = alloc(sizeof(plan.tiling));
    ACL_CHECK(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));

    chunk_gated_delta_rule_bwd_finalize_direct<TPL_BF16, TPL_FP32, false, false, true, false><<<plan.blockDim, nullptr, stream>>>(
        q, k, v, vNew, dO, du, g, beta, h, dh, A, nullptr, nullptr, nullptr, nullptr, nullptr,
        dq, dk, dv, dbeta, dg, ws, tilingDev);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] chunk_gated_delta_rule_bwd_finalize GVA2 (blocks=%u, ws=%zu)\n",
                plan.blockDim, plan.workspaceSize);

    aclrtFree(q); aclrtFree(k); aclrtFree(v); aclrtFree(vNew); aclrtFree(dO); aclrtFree(du);
    aclrtFree(g); aclrtFree(beta); aclrtFree(h); aclrtFree(dh); aclrtFree(A);
    aclrtFree(dq); aclrtFree(dk); aclrtFree(dv); aclrtFree(dbeta); aclrtFree(dg);
    aclrtFree(ws); aclrtFree(tilingDev);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
