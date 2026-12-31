/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_kda_bwd_recompute_direct.h"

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

    constexpr int64_t B = 1, Hk = 4, Hv = 4, T = 128, K = 128, V = 128, BT = 64;
    fla::direct::ChunkKdaBwdRecomputePlan plan{};
    if (!fla::direct::MakeChunkKdaBwdRecomputePlan(
            B, Hk, Hv, T,
            fla::direct::KdaRecomputeDataType::BF16,
            fla::direct::KdaRecomputeDataType::FP32,
            BT, /*useGateInKernel=*/true, /*useExp2=*/true, /*lowerBound=*/-5.0f,
            /*hasALog=*/true, /*hasDtBias=*/true,
            /*isVariable=*/false, 0, 0, plan)) {
        std::fprintf(stderr, "MakeChunkKdaBwdRecomputePlan failed\n");
        return 1;
    }

    auto alloc = [](size_t bytes) {
        void *p = nullptr;
        ACL_CHECK(aclrtMalloc(&p, bytes > 0 ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemset(p, bytes > 0 ? bytes : 64, 0, bytes > 0 ? bytes : 64));
        return static_cast<uint8_t *>(p);
    };

    uint8_t *q = alloc(B * Hk * T * K * 2);
    uint8_t *k = alloc(B * Hk * T * K * 2);
    uint8_t *v = alloc(B * Hv * T * V * 2);
    uint8_t *g = alloc(B * Hv * T * K * 2);
    uint8_t *beta = alloc(B * Hv * T * 4);
    uint8_t *a = alloc(B * Hv * T * BT * 2);
    uint8_t *aLog = alloc(Hv * 4);
    uint8_t *dtBias = alloc(Hv * K * 4);
    uint8_t *w = alloc(B * Hv * T * K * 2);
    uint8_t *u = alloc(B * Hv * T * V * 2);
    uint8_t *qg = alloc(B * Hv * T * K * 2);
    uint8_t *kg = alloc(B * Hv * T * K * 2);
    uint8_t *gk = alloc(B * Hv * T * K * 4);
    uint8_t *ws = alloc(plan.workspaceSize);
    uint8_t *tilingDev = alloc(sizeof(plan.tiling));
    ACL_CHECK(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));

    chunk_kda_bwd_recompute_direct<10, 30, 128><<<plan.blockDim, nullptr, stream>>>(
        q, k, v, g, beta, a, aLog, dtBias, nullptr, nullptr, w, u, qg, kg, gk, ws, tilingDev);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] chunk_kda_bwd_recompute dense BF16/FP32 (blocks=%u, ws=%zu)\n",
                plan.blockDim, plan.workspaceSize);

    aclrtFree(q); aclrtFree(k); aclrtFree(v); aclrtFree(g); aclrtFree(beta); aclrtFree(a);
    aclrtFree(aLog); aclrtFree(dtBias); aclrtFree(w); aclrtFree(u);
    aclrtFree(qg); aclrtFree(kg); aclrtFree(gk); aclrtFree(ws); aclrtFree(tilingDev);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
